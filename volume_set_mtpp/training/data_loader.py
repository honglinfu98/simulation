"""
Data loader for BFNX event sequences.
Loads processed JSONL event files and prepares tensorized sliding windows for training.
"""

import glob
import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


K_LEVELS = 10
LEGACY_EVENT_TYPES = 6 * K_LEVELS + 2            # 62: LO/CO/IS x side x level 1..K, MO x side
TOTAL_EVENT_TYPES = LEGACY_EVENT_TYPES + 6       # 68: + LO/CO/IS x side beyond K
OUT_LEVEL = K_LEVELS + 1                         # level the constructor writes for LO/CO beyond K
OUT_CLASSES = ("LO", "CO", "IS")                 # classes with an out-of-K type (MO is always L1)
EVENT_SCHEMA_ENV = "BFNX_EVENT_SCHEMA"
_DEFAULT_EVENT_SCHEMA: Optional[int] = None      # process default, see set_default_event_schema()


def resolve_event_schema(schema=None) -> int:
    """Number of types of the event vocabulary in use: 68 (default) or 62.

    68: the 62 types below plus one out-of-K type per class (LO, CO, IS) and
        side, for events beyond the K-th level.
    62: the vocabulary of the datasets built before the out-of-K types
        existed.  LO/CO beyond the K-th level are discarded as if the
        constructor had never written them, and an IS improvement of more than
        K ticks sets no mark (its record stays an untyped arrival).

    Order of precedence: the argument, the process default set by
    set_default_event_schema() (an evaluator sets it from its checkpoint), the
    BFNX_EVENT_SCHEMA environment variable, 68.  A checkpoint must be
    evaluated on the vocabulary it was trained on: resolve_split() and
    use_checkpoint_event_schema() read it from the checkpoint.
    """
    if schema is None or schema == "":
        schema = _DEFAULT_EVENT_SCHEMA or os.environ.get(EVENT_SCHEMA_ENV) or TOTAL_EVENT_TYPES
    schema = int(schema)
    if schema not in (LEGACY_EVENT_TYPES, TOTAL_EVENT_TYPES):
        raise ValueError(f"event schema must be {LEGACY_EVENT_TYPES} or {TOTAL_EVENT_TYPES}, got {schema}")
    return schema


def set_default_event_schema(schema) -> Optional[int]:
    """Make ``schema`` the vocabulary of every loader call in this process that
    does not name one (None clears the process default).  Returns it."""
    global _DEFAULT_EVENT_SCHEMA
    _DEFAULT_EVENT_SCHEMA = None if schema is None else resolve_event_schema(schema)
    return _DEFAULT_EVENT_SCHEMA


def checkpoint_event_schema(checkpoint) -> int:
    """Vocabulary size of a checkpoint (a loaded dict, or a path): the size of
    its stored event mapping, else config['event_schema'], else 62 (a
    checkpoint that records neither predates the 68-type vocabulary)."""
    if isinstance(checkpoint, (str, os.PathLike)):
        try:
            checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except TypeError:  # Older torch without weights_only
            checkpoint = torch.load(checkpoint, map_location="cpu")
    mapping = checkpoint.get("event_mapping")
    if mapping is not None:
        return resolve_event_schema(int(mapping.num_events))
    return resolve_event_schema((checkpoint.get("config") or {}).get("event_schema") or LEGACY_EVENT_TYPES)


def use_checkpoint_event_schema(checkpoint) -> int:
    """Evaluators: load the data in the vocabulary of ``checkpoint`` (dict or
    path) for the rest of the process."""
    schema = set_default_event_schema(checkpoint_event_schema(checkpoint))
    print(f"EVENT_SCHEMA {schema} types (from checkpoint)", flush=True)
    return schema


def _fixed_bfnx_event_names(schema=None) -> List[str]:
    """Canonical LOB event vocabulary, 68 types (62 with schema=62).

    Layout:
      - LO bid/ask levels 1..10: 20 channels   (indices  0..19)
      - CO bid/ask levels 1..10: 20 channels   (indices 20..39)
      - MO bid/ask level 1:      2 channels    (indices 40..41)
      - IS bid/ask levels 1..10: 20 channels   (indices 42..61)
      - LO, CO, IS bid/ask out-of-K: 6 channels (indices 62..67), 68-type only

    The out-of-K types come last, so the first 62 indices are those of the
    62-type vocabulary, and an arrival that carries a top-K type is scored on
    it (the scored type is the first active one in this order).

    The JSONL files may not observe every canonical channel in a short date
    range.  We still keep the zero columns so model checkpoints and metrics
    share one schema rather than a dynamic observed-only mapping.
    """
    schema = resolve_event_schema(schema)
    names: List[str] = []
    for event_type in ("LO", "CO"):
        for side in ("b", "a"):
            for level in range(1, K_LEVELS + 1):
                names.append(f"{event_type}_{side}_L{level}")
    for side in ("b", "a"):
        names.append(f"MO_{side}_L1")
    for side in ("b", "a"):
        for level in range(1, K_LEVELS + 1):
            names.append(f"IS_{side}_L{level}")
    if schema == TOTAL_EVENT_TYPES:
        for event_type in OUT_CLASSES:
            for side in ("b", "a"):
                names.append(f"{event_type}_{side}_OUT")
    assert len(names) == schema, len(names)
    return names


@dataclass
class EventMapping:
    """Mapping between event types and indices"""
    event_to_idx: Dict[str, int]
    idx_to_event: Dict[int, str]
    num_events: int


def create_event_mapping(event_types: Optional[Set[str]] = None, fixed: bool = True,
                         schema=None) -> EventMapping:
    """Create bidirectional mapping for event types.

    By default the fixed vocabulary of ``schema`` (68 or 62 types) is used for
    publication-quality comparisons.  Dynamic observed-only mappings
    (fixed=False) can hide absent channels and make runs across date ranges
    incomparable.
    """
    sorted_events = _fixed_bfnx_event_names(schema) if fixed else sorted(event_types or ())
    event_to_idx = {event: idx for idx, event in enumerate(sorted_events)}
    idx_to_event = {idx: event for event, idx in event_to_idx.items()}
    return EventMapping(event_to_idx, idx_to_event, len(sorted_events))


_UNTYPED = -1   # the event sets no mark; its record still counts as an arrival
_IGNORED = -2   # the event is removed before the record is tested for emptiness


class EventColumns:
    """Event record of the JSONL files -> mark column of one vocabulary.

    column(event) returns the column index, or
      _UNTYPED  the type is not in the vocabulary (62-type: IS deeper than K
                ticks); the record stays an arrival without that mark,
      _IGNORED  62-type only: LO/CO beyond the K-th level.  The constructor
                of the 62-type datasets did not write these events, so they
                are removed before the record is tested for emptiness and a
                record that holds nothing else is not an arrival.  The 62-type
                view of a file built with out-of-K events is therefore the
                stream the old constructor produced.
    """

    def __init__(self, schema=None):
        self.schema = resolve_event_schema(schema)
        self.mapping = create_event_mapping(schema=self.schema)
        self._direct: Dict[str, int] = dict(self.mapping.event_to_idx)
        self._out: Dict[Tuple[str, str], int] = {}
        if self.schema == TOTAL_EVENT_TYPES:
            for event_type in OUT_CLASSES:
                for side in ("b", "a"):
                    col = self._direct[f"{event_type}_{side}_OUT"]
                    self._out[(event_type, side)] = col
                    # the level the constructor writes for LO/CO beyond K
                    self._direct[f"{event_type}_{side}_L{OUT_LEVEL}"] = col

    def column(self, event: dict) -> int:
        col = self._direct.get(f"{event['event_type']}_{event['side']}_L{event['level']}")
        if col is not None:
            return col
        event_type = event["event_type"]
        if event_type in OUT_CLASSES and int(event["level"]) > K_LEVELS:
            if self._out:
                return self._out.get((event_type, event["side"]), _UNTYPED)
            return _UNTYPED if event_type == "IS" else _IGNORED
        return _UNTYPED

    def name(self, event: dict) -> Optional[str]:
        """Vocabulary name of an event record, None when it sets no mark."""
        col = self.column(event)
        return self.mapping.idx_to_event[col] if col >= 0 else None



def _selected_jsonl_files(data_dir: str, max_files: Optional[int] = None) -> List[str]:
    files = sorted(glob.glob(os.path.join(data_dir, "*.jsonl")) +
                   glob.glob(os.path.join(data_dir, "*.jsonl.gz")))
    if max_files:
        files = files[:max_files]
    if not files:
        raise ValueError(f"No JSONL files found in {data_dir}")
    return files


def _open_jsonl(path: str):
    if path.endswith(".gz"):
        import gzip
        return gzip.open(path, "rt")
    return open(path, "r")


LOB_FEATURE_DIM = 6


def _lob_features_from_state(ls: dict) -> List[float]:
    """Continuous book features from the constructor's lob_state.

    [imbalance, log1p(bid depth sum), log1p(ask depth sum),
     log1p(best-bid vol), log1p(best-ask vol), spread in bps of mid]
    All reproducible from a replayed book at simulation time, which is what
    allows closed-loop state conditioning.  Old-format files (no ladders)
    yield zeros except the scalar imbalance.
    """
    import math as _math
    bids = ls.get("bids") or []
    asks = ls.get("asks") or []
    imb = float(ls.get("imbalance", 0.0))
    if not bids or not asks:
        return [imb, 0.0, 0.0, 0.0, 0.0, 0.0]
    bid_sum = sum(v for _, v in bids)
    ask_sum = sum(v for _, v in asks)
    b1p, b1v = bids[0]
    a1p, a1v = asks[0]
    mid = ls.get("mid") or (0.5 * (b1p + a1p))
    spread_bps = ((a1p - b1p) / mid * 1e4) if mid else 0.0
    return [imb, _math.log1p(bid_sum), _math.log1p(ask_sum),
            _math.log1p(b1v), _math.log1p(a1v), float(spread_bps)]


def _cache_path(data_dir: str, files: List[str], max_files: Optional[int], cache_dir: Optional[str],
                schema=None) -> str:
    """Build a cache filename that changes when selected files change.

    The 62-type name is the one the caches built before the 68-type vocabulary
    carry, so those caches stay valid for schema=62; any other vocabulary
    enters the hash and gets its own file.
    """
    schema = resolve_event_schema(schema)
    if cache_dir is None:
        cache_dir = os.path.join(data_dir, ".tensor_cache")
    os.makedirs(cache_dir, exist_ok=True)

    h = hashlib.sha1()
    h.update(os.path.abspath(data_dir).encode())
    h.update(str(max_files).encode())
    for path in files:
        st = os.stat(path)
        h.update(os.path.basename(path).encode())
        h.update(str(st.st_size).encode())
        h.update(str(int(st.st_mtime_ns)).encode())
    if schema != LEGACY_EVENT_TYPES:
        h.update(f"schema{schema}".encode())
    return os.path.join(cache_dir, f"bfnx_tensor_cache_{h.hexdigest()[:16]}.pt")


def _warn_no_out_of_k(schema: int, files: List[str]) -> None:
    """68-type vocabulary on files with no LO/CO beyond the K-th level.  The
    usual cause is a file built before the out-of-K constructor: four of the
    six new types then stay empty until the events are rebuilt.  A book that
    never holds more than K levels per side gives the same picture."""
    if schema == TOTAL_EVENT_TYPES and files:
        shown = ", ".join(os.path.basename(f) for f in files[:3]) + (" ..." if len(files) > 3 else "")
        print(f"WARNING: {len(files)} event file(s) hold no LO/CO event beyond level {K_LEVELS} ({shown}): "
              f"the LO_*_OUT and CO_*_OUT types are empty. Unless the book never has more than "
              f"{K_LEVELS} levels per side, the files were built without out-of-K events "
              f"(constructor out_of_k=False, or a build that predates them). Rebuild the events, or "
              f"use the 62-type vocabulary (--event-schema {LEGACY_EVENT_TYPES} / "
              f"{EVENT_SCHEMA_ENV}={LEGACY_EVENT_TYPES}).", flush=True)


def _parse_bfnx_jsonl(files: List[str], schema=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, EventMapping, np.ndarray]:
    """Parse JSONL once into contiguous per-timestamp tensors.

    Returns:
        time_deltas: [N] float32 seconds
        marks: [N, C] float32 multi-hot labels
        volumes: [N, C] float32 log1p volumes
        lob_states: [N] int64 state ids
        lob_features: [N, LOB_FEATURE_DIM] float32
        event_mapping
        file_lengths: [num_files] int64 events per source file (segment lengths)

    A record is an arrival when at least one of its events survives the
    vocabulary's filter (see EventColumns).  Volume per (record, type): the
    last event of that type in file order for the 62 top-K types, the SUM
    over the record's events for an out-of-K type, which pools every price
    beyond the K-th level.
    """
    columns = EventColumns(schema)
    all_timestamps: List[float] = []
    all_events: List[List[Tuple[int, float]]] = []
    seen_columns: Set[int] = set()
    untyped_names: Set[str] = set()
    no_out_of_k: List[str] = []
    all_lob_states: List[int] = []
    all_lob_features: List[List[float]] = []
    file_lengths: List[int] = []

    print(f"Loading {len(files)} BFNX event files from JSONL...")
    for file_path in tqdm(files, desc="Loading JSONL"):
        n_before = len(all_timestamps)
        n_deep = 0
        with _open_jsonl(file_path) as f:
            for line in f:
                data = json.loads(line)
                timestamp_events = []
                for event in data["events"]:
                    col = columns.column(event)
                    if col == _IGNORED:                 # 62-type: LO/CO beyond level K
                        n_deep += 1
                        continue
                    if col < 0:
                        untyped_names.add(f"{event['event_type']}_{event['side']}_L{event['level']}")
                    else:
                        seen_columns.add(col)
                        if col >= LEGACY_EVENT_TYPES and event["event_type"] != "IS":
                            n_deep += 1                 # 68-type: LO/CO beyond level K
                    timestamp_events.append((col, event["volume"]))

                if timestamp_events:
                    all_timestamps.append(data["timestamp"] / 1e9)
                    all_events.append(timestamp_events)
                    lob = data.get("lob_state", {})
                    all_lob_states.append(int(lob.get("state", 1)))
                    all_lob_features.append(_lob_features_from_state(lob))
        file_lengths.append(len(all_timestamps) - n_before)
        if n_deep == 0:
            no_out_of_k.append(file_path)

    event_mapping = columns.mapping
    n_missing = event_mapping.num_events - len(seen_columns)
    out_of_schema = sorted(untyped_names)
    if n_missing:
        print(f"Fixed {columns.schema}-channel schema: {n_missing} canonical channels absent in selected data")
    if out_of_schema:
        print(f"Fixed {columns.schema}-channel schema: skipping {len(out_of_schema)} out-of-schema observed event types: {out_of_schema[:20]}")
    _warn_no_out_of_k(columns.schema, no_out_of_k)
    n = len(all_timestamps)
    c = event_mapping.num_events

    timestamps = np.asarray(all_timestamps, dtype=np.float64)
    # Per-file deltas: never difference across file/asset boundaries (the old
    # global np.diff produced negative deltas at btc->eth->sol transitions and
    # spurious day gaps).  First event of every file gets dt = 0.
    time_deltas = np.zeros(n, dtype=np.float32)
    pos = 0
    for fl in file_lengths:
        if fl > 1:
            time_deltas[pos + 1: pos + fl] = np.diff(timestamps[pos: pos + fl]).astype(np.float32)
        pos += fl
    time_deltas = np.clip(time_deltas, 0.0, None)
    marks = np.zeros((n, c), dtype=np.float32)
    volumes = np.zeros((n, c), dtype=np.float32)

    for row_idx, events in enumerate(tqdm(all_events, desc="Tensorizing marks/volumes")):
        pooled: Optional[Dict[int, float]] = None
        for col_idx, volume in events:
            if col_idx < 0:
                continue
            marks[row_idx, col_idx] = 1.0
            if col_idx >= LEGACY_EVENT_TYPES:       # out-of-K type: sum over its prices
                if pooled is None:
                    pooled = {}
                pooled[col_idx] = pooled.get(col_idx, 0.0) + float(volume)
            else:
                volumes[row_idx, col_idx] = np.log1p(float(volume))
        if pooled:
            for col_idx, volume in pooled.items():
                volumes[row_idx, col_idx] = np.log1p(volume)

    lob_states = np.asarray(all_lob_states, dtype=np.int64)
    lob_features = np.asarray(all_lob_features, dtype=np.float32)
    file_lengths_np = np.asarray(file_lengths, dtype=np.int64)
    print(f"Loaded {n} timestamps with {c} unique event types")
    return time_deltas, marks, volumes, lob_states, lob_features, event_mapping, file_lengths_np


def load_bfnx_tensors(
    data_dir: str,
    max_files: Optional[int] = None,
    cache_dir: Optional[str] = None,
    rebuild_cache: bool = False,
    event_schema=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, EventMapping, torch.Tensor]:
    """Load BFNX data as contiguous tensors, using an on-disk cache when possible.

    Returns (time_deltas, marks, volumes, lob_states, lob_features,
    event_mapping, file_lengths).  ``file_lengths`` is an int64 tensor with the
    number of events contributed by each source file; old caches without the
    key fall back to a single segment covering the full stream.

    event_schema: 68 or 62 types, see resolve_event_schema().  A cache named
    by BFNX_CACHE_FILE carries its own vocabulary; it is used as it is when
    event_schema is None and must match when event_schema is given.
    """
    # Escape hatch: load a known-good tensor cache directly, bypassing the
    # source-file stat used for cache keying.  Needed when the source JSONL
    # files have been compressed/archived (e.g. gzip cleanup on /SAN) but the
    # tensor cache itself is intact.
    override = os.environ.get("BFNX_CACHE_FILE")
    if override and os.path.exists(override) and not rebuild_cache:
        start = time.time()
        print(f"Loading tensorized BFNX cache (BFNX_CACHE_FILE override): {override}")
        try:
            payload = torch.load(override, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(override, map_location="cpu")
        n_types = int(payload["event_mapping"].num_events)
        print(f"Loaded tensor cache in {time.time() - start:.2f}s ({n_types} event types)")
        if event_schema is not None and n_types != resolve_event_schema(event_schema):
            raise ValueError(f"BFNX_CACHE_FILE holds {n_types} event types, "
                             f"event_schema={resolve_event_schema(event_schema)} was asked for")
        lf = payload.get("lob_features")
        if lf is None:
            lf = torch.zeros(payload["time_deltas"].shape[0], LOB_FEATURE_DIM)
        fl = payload.get("file_lengths")
        if fl is None:
            # Old cache without per-file segment info: single segment = [N].
            fl = torch.tensor([int(payload["time_deltas"].shape[0])], dtype=torch.long)
        return (
            payload["time_deltas"],
            payload["marks"],
            payload["volumes"],
            payload["lob_states"],
            lf,
            payload["event_mapping"],
            fl,
        )

    schema = resolve_event_schema(event_schema)
    files = _selected_jsonl_files(data_dir, max_files)
    cache_file = _cache_path(data_dir, files, max_files, cache_dir, schema)

    if os.path.exists(cache_file) and not rebuild_cache:
        start = time.time()
        print(f"Loading tensorized BFNX cache: {cache_file}")
        try:
            payload = torch.load(cache_file, map_location="cpu", weights_only=False)
        except TypeError:  # Older torch without weights_only
            payload = torch.load(cache_file, map_location="cpu")
        print(f"Loaded tensor cache in {time.time() - start:.2f}s")
        if int(payload["event_mapping"].num_events) != schema:
            raise ValueError(f"tensor cache {cache_file} holds {payload['event_mapping'].num_events} "
                             f"event types, expected {schema}; rebuild it (--rebuild-cache)")
        lf = payload.get("lob_features")
        if lf is None:
            lf = torch.zeros(payload["time_deltas"].shape[0], LOB_FEATURE_DIM)
        fl = payload.get("file_lengths")
        if fl is None:
            # Old cache without per-file segment info: single segment = [N].
            fl = torch.tensor([int(payload["time_deltas"].shape[0])], dtype=torch.long)
        return (
            payload["time_deltas"],
            payload["marks"],
            payload["volumes"],
            payload["lob_states"],
            lf,
            payload["event_mapping"],
            fl,
        )

    start = time.time()
    time_deltas_np, marks_np, volumes_np, lob_states_np, lob_features_np, event_mapping, file_lengths_np = _parse_bfnx_jsonl(files, schema)
    payload = {
        "time_deltas": torch.from_numpy(time_deltas_np),
        "marks": torch.from_numpy(marks_np),
        "volumes": torch.from_numpy(volumes_np),
        "lob_states": torch.from_numpy(lob_states_np),
        "lob_features": torch.from_numpy(lob_features_np),
        "event_mapping": event_mapping,
        "source_files": [os.path.basename(f) for f in files],
        "file_lengths": torch.from_numpy(file_lengths_np),
    }
    # Unique tmp per writer: concurrent builders (e.g. 7 array tasks sharing one
    # cache dir) each write their own file, then atomically publish via
    # os.replace -- last writer wins with identical content. A fixed .tmp name
    # would interleave concurrent writers into one corrupt file.
    tmp_file = f"{cache_file}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        torch.save(payload, tmp_file)
        os.replace(tmp_file, cache_file)
    finally:
        if os.path.exists(tmp_file):  # only on failure; replace consumes it on success
            os.remove(tmp_file)
    print(f"Built tensor cache in {time.time() - start:.2f}s: {cache_file}")
    return (payload["time_deltas"], payload["marks"], payload["volumes"], payload["lob_states"],
            payload["lob_features"], event_mapping, payload["file_lengths"])


def load_bfnx_events(
    data_dir: str,
    max_files: Optional[int] = None,
    event_schema=None,
) -> Tuple[List[float], List[List[Tuple[int, float]]], EventMapping, List[int]]:
    """Backward-compatible loader returning Python lists.

    New training should use load_bfnx_tensors/create_bfnx_dataloaders, which avoid
    repeated per-sample Python tensor construction.
    """
    files = _selected_jsonl_files(data_dir, max_files)
    time_deltas, marks, volumes, lob_states, _lob_features, event_mapping, _file_lengths = load_bfnx_tensors(
        data_dir=data_dir, max_files=max_files, event_schema=event_schema
    )
    marks_with_volumes: List[List[Tuple[int, float]]] = []
    active_rows = marks.nonzero(as_tuple=False)
    row_to_items: Dict[int, List[Tuple[int, float]]] = {}
    for row, col in active_rows.tolist():
        # expm1 reverses cached log1p volume for callers expecting raw volume.
        row_to_items.setdefault(row, []).append((col, float(torch.expm1(volumes[row, col]))))
    for row in range(marks.shape[0]):
        marks_with_volumes.append(row_to_items.get(row, []))
    return time_deltas.tolist(), marks_with_volumes, event_mapping, lob_states.tolist()


class TensorBFNXEventDataset(Dataset):
    """Sliding-window BFNX dataset backed by contiguous tensors.

    __getitem__ is only tensor slicing, avoiding the previous Python loop that
    allocated zero vectors and re-log-transformed volumes for every sample.

    Splitting: when ``file_lengths`` is given, EACH file segment is split
    chronologically 70/15/15 with a gap of (sequence_length + 1) events skipped
    between partitions, so no window straddles a partition (or file) boundary
    and no event is shared between splits.  Tensors stay global; only the
    window start indices are restricted to the requested split's zones.  When
    ``file_lengths`` is None, the whole stream is treated as one segment.
    """

    def __init__(
        self,
        time_deltas: torch.Tensor,
        marks: torch.Tensor,
        volumes: torch.Tensor,
        lob_states: torch.Tensor,
        lob_features: torch.Tensor,
        event_mapping: EventMapping,
        sequence_length: int = 50,
        stride: int = 10,
        split: str = "train",
        split_ratio: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        file_lengths=None,
    ):
        self.sequence_length = int(sequence_length)
        self.stride = int(stride)
        self.num_channels = event_mapping.num_events
        self.event_mapping = event_mapping

        n_total = int(time_deltas.shape[0])

        # Keep tensors GLOBAL (no physical slicing); window start indices below
        # are global indices restricted to the requested split's zones.
        self.time_deltas = time_deltas.contiguous().float()
        self.marks = marks.contiguous().float()
        self.volumes = volumes.contiguous().float()
        self.lob_states = lob_states.contiguous().long()
        feats = lob_features.contiguous().float()
        # Book BEFORE event i conditions event i (constructor: row t's book
        # is the context for the event set at row t+1).  NOTE: the one-step
        # shift is GLOBAL, so the first row of each file segment receives the
        # previous file's last post-event features (row 0 of the stream is
        # clamped to itself).  This affects only one event per file and is an
        # accepted approximation of "clamp at segment starts".
        self.lob_features = torch.cat([feats[:1], feats[:-1]], dim=0)
        self.lob_features_post = feats

        if file_lengths is None:
            segments = [n_total]
        else:
            if torch.is_tensor(file_lengths):
                segments = [int(x) for x in file_lengths.tolist()]
            else:
                segments = [int(x) for x in np.asarray(file_lengths).reshape(-1).tolist()]
            if sum(segments) != n_total:
                raise ValueError(
                    f"file_lengths sum {sum(segments)} != number of events {n_total}"
                )

        gap = self.sequence_length + 1  # events skipped between partitions
        starts_chunks: List[torch.Tensor] = []
        self.zones: List[Tuple[int, int]] = []   # this split's [lo, hi) event ranges
        seg_start = 0
        for seg_len in segments:
            seg_end = seg_start + seg_len
            train_end = seg_start + int(seg_len * split_ratio[0])
            val_end = seg_start + int(seg_len * (split_ratio[0] + split_ratio[1]))
            if split == "train":
                zone_lo, zone_hi = seg_start, train_end
            elif split == "val":
                zone_lo, zone_hi = min(train_end + gap, seg_end), val_end
            else:
                zone_lo, zone_hi = min(val_end + gap, seg_end), seg_end
            if zone_hi > zone_lo:
                self.zones.append((int(zone_lo), int(zone_hi)))
            # Window [s, s + seq_length] (target at s + seq_length) must lie
            # fully inside [zone_lo, zone_hi).
            last_valid_start = zone_hi - self.sequence_length - 1
            if last_valid_start >= zone_lo:
                starts_chunks.append(
                    torch.arange(zone_lo, last_valid_start + 1, self.stride, dtype=torch.long)
                )
            seg_start = seg_end

        if starts_chunks:
            self.starts = torch.cat(starts_chunks)
        else:
            self.starts = torch.empty(0, dtype=torch.long)
        print(f"Created {len(self.starts)} {split} sequences")

    def split_rate(self) -> float:
        """Mean event rate (events/s) of THIS split's zones -- e.g. a train-only
        target-rate estimate with no val/test leakage."""
        n_ev, t_tot = 0, 0.0
        for lo, hi in self.zones:
            n_ev += hi - lo
            # first event's dt belongs to the pre-zone gap; exclude it
            t_tot += float(self.time_deltas[lo + 1:hi].sum())
        return n_ev / max(t_tot, 1e-9)

    def __len__(self):
        return int(self.starts.numel())

    def __getitem__(self, idx):
        start = int(self.starts[idx])
        end = start + self.sequence_length
        target = end
        return {
            "input_times": self.time_deltas[start:end],
            "input_marks": self.marks[start:end],
            "input_volumes": self.volumes[start:end],
            "input_state": self.lob_states[start:end],
            "input_lob_features": self.lob_features[start:end],
            "target_lob_features": self.lob_features_post[end - 1],
            "target_time": self.time_deltas[target],
            "target_marks": self.marks[target],
            "target_volumes": self.volumes[target],
        }


# Preserve the original class name for external imports.
BFNXEventDataset = TensorBFNXEventDataset


class StatefulBFNXLoader:
    """Stream-order lane batching for TBPTT training.

    The dataset's window starts are already ordered (zones in order, stride
    steps within a zone).  This loader splits that ordered list into
    ``batch_size`` contiguous LANES; batch t stacks the t-th window of every
    lane, so each batch lane walks its own contiguous stretch of the stream in
    order and the caller can carry decoder state across batches.

    Each batch dict additionally carries ``reset_mask`` [B] bool: True where
    the lane's state must be re-initialised (first batch, or the lane's next
    window is NOT stream-contiguous with the previous one -- a zone/file
    boundary).  Contiguity means start_{t+1} - start_t == sequence_length,
    i.e. TBPTT requires stride == sequence_length (non-overlapping windows;
    the end-state of window t is exactly the start-state of window t+1).
    """

    def __init__(self, dataset: TensorBFNXEventDataset, batch_size: int):
        if dataset.stride != dataset.sequence_length:
            raise ValueError(
                f"TBPTT needs stride == sequence_length (non-overlapping windows); "
                f"got stride={dataset.stride}, seq={dataset.sequence_length}")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        starts = dataset.starts.tolist()
        if len(starts) < self.batch_size:
            raise ValueError(f"only {len(starts)} windows for {self.batch_size} lanes")
        per_lane = len(starts) // self.batch_size          # equal-length lanes (tail dropped)
        self.per_lane = per_lane
        self.lanes = [starts[b * per_lane:(b + 1) * per_lane] for b in range(self.batch_size)]

    def __len__(self):
        return self.per_lane

    def __iter__(self):
        seq = self.dataset.sequence_length
        idx_of = {int(s): i for i, s in enumerate(self.dataset.starts.tolist())}
        for t in range(self.per_lane):
            items, resets = [], []
            for b in range(self.batch_size):
                s = self.lanes[b][t]
                items.append(self.dataset[idx_of[s]])
                contiguous = t > 0 and (s - self.lanes[b][t - 1] == seq)
                resets.append(not contiguous)
            batch = {k: torch.stack([it[k] for it in items]) for k in items[0]}
            batch["reset_mask"] = torch.tensor(resets, dtype=torch.bool)
            yield batch


class ZoneStreamLoader:
    """One lane per split zone, walked in stream order (stateful evaluation).

    A zone is one contiguous stretch of the split (the validation slice of one
    day, for instance).  Step t yields the t-th window of every zone that
    still has one, so the caller can carry decoder state across steps and the
    only cold starts are the zone beginnings.  Zones differ in length, so the
    batch shrinks as short zones run out; ``lane_ids`` [b] says which zone
    each row belongs to and ``reset_mask`` [b] is True on a zone's first
    window.  Windows are the dataset's own (stride == sequence_length), so
    the last window's target event is the next window's first input.
    """

    def __init__(self, dataset):
        seq = int(dataset.sequence_length)
        if int(dataset.stride) != seq:
            raise ValueError(f"stateful evaluation needs stride == sequence_length; "
                             f"got stride={dataset.stride}, seq={seq}")
        self.dataset = dataset
        self.lanes: List[List[int]] = []
        for lo, hi in dataset.zones:
            last = hi - seq - 1
            self.lanes.append(list(range(int(lo), int(last) + 1, seq)) if last >= lo else [])
        self.n_steps = max((len(l) for l in self.lanes), default=0)
        self.n_windows = sum(len(l) for l in self.lanes)
        if self.n_windows == 0:
            raise ValueError("no complete window in any zone of this split")

    def __len__(self):
        return self.n_steps

    def __iter__(self):
        idx_of = {int(s): i for i, s in enumerate(self.dataset.starts.tolist())}
        for t in range(self.n_steps):
            lane_ids = [z for z, lane in enumerate(self.lanes) if t < len(lane)]
            items = [self.dataset[idx_of[self.lanes[z][t]]] for z in lane_ids]
            batch = {k: torch.stack([it[k] for it in items]) for k in items[0]}
            batch["lane_ids"] = torch.tensor(lane_ids, dtype=torch.long)
            batch["reset_mask"] = torch.full((len(lane_ids),), t == 0, dtype=torch.bool)
            yield batch


def scored_type_fraction(dataset, type_mask: torch.Tensor, chunk: int = 1_000_000) -> float:
    """Fraction of the split's arrivals whose SCORED type (first active type in
    vocabulary order, i.e. marks.argmax) has type_mask set.  Untyped arrivals
    count in the denominator."""
    type_mask = type_mask.bool()
    n_all = n_hit = 0
    for lo, hi in dataset.zones:
        for a in range(int(lo), int(hi), chunk):
            b = min(a + chunk, int(hi))
            m = dataset.marks[a:b]
            typed = m.sum(dim=-1) > 0
            hit = type_mask[m.argmax(dim=-1)] & typed
            n_all += b - a
            n_hit += int(hit.sum())
    return n_hit / max(n_all, 1)


def scored_type_counts(dataset, n_types: int, chunk: int = 1_000_000):
    """Number of arrivals of every SCORED type (first active type in vocabulary
    order, i.e. marks.argmax) in the split's zones.  Returns (counts [n_types],
    number of arrivals including untyped ones)."""
    counts = torch.zeros(int(n_types), dtype=torch.float64)
    n_all = 0
    for lo, hi in dataset.zones:
        for a in range(int(lo), int(hi), chunk):
            b = min(a + chunk, int(hi))
            m = dataset.marks[a:b]
            typed = m.sum(dim=-1) > 0
            counts += torch.bincount(m.argmax(dim=-1)[typed], minlength=int(n_types)).to(torch.float64)
            n_all += b - a
    return counts, n_all


# ---------------------------------------------------------------------------
# Compact per-day store and whole-day (day-blocked) splits
# ---------------------------------------------------------------------------
# The dense loader above keeps marks and volumes as float32 [N, C] and parses
# every file into Python lists first.  That is ~0.5 kB per event row, which is
# fine for a week and impossible for 45 days of BTC (110M rows).  The compact
# store keeps one bit per (row, channel) and the volumes of the set bits only
# (~50 B per row, most of it the six book features), is built one source file
# at a time, and materializes dense float windows on access.  Batches are
# value-identical to the dense loader's (tests/test_event_schema.py).
#
# Mark bits are held as packed bytes, uint8 [N, ceil(C / 8)]: channel c is bit
# c % 8 of byte c // 8.  Day caches of the 62-type vocabulary (version 1) store
# one little-endian int64 word per row, which is the same layout in 8 bytes;
# the 68-type vocabulary needs 9 bytes and has its own cache version and
# directory, so the two never overwrite each other.
#
# split_mode="day" assigns WHOLE source files (one UTC day each) to a split in
# chronological order: the first n_train files train, the next n_val validate,
# the last n_test test.  No day contributes to more than one split, and every
# training event precedes every validation event, which precedes every test
# event.

DAY_CACHE_VERSION = 1          # 62-type vocabulary: mark_bits int64 [N]
DAY_CACHE_VERSION_BYTES = 2    # any other vocabulary: mark_bytes uint8 [N, ceil(C / 8)]


def _day_cache_version(schema: int) -> int:
    return DAY_CACHE_VERSION if schema == LEGACY_EVENT_TYPES else DAY_CACHE_VERSION_BYTES


def parse_split_days(spec) -> Optional[Tuple[int, int, int]]:
    """'31,7,7' -> (31, 7, 7); '' / None -> None."""
    if spec is None or spec == "":
        return None
    if isinstance(spec, (tuple, list)):
        parts = [int(x) for x in spec]
    else:
        parts = [int(x) for x in str(spec).replace("/", ",").split(",")]
    if len(parts) != 3 or min(parts) < 1:
        raise ValueError(f"split days must be three positive counts 'train,val,test'; got {spec!r}")
    return parts[0], parts[1], parts[2]


def resolve_split(ckpt_config: dict, split_mode=None, split_days=None) -> Dict[str, object]:
    """Loader kwargs an evaluator must share with the checkpoint.

    Split: the checkpoint's training split unless the caller names one, and
    never a different one from the checkpoint's -- scoring a model on days it
    was trained on must not happen by a forgotten flag.

    Event vocabulary: the one the checkpoint was trained on.  train.py records
    it as config['event_schema']; a checkpoint without the key predates the
    68-type vocabulary and has 62 types."""
    ck_mode = ckpt_config.get("split_mode", "intraday")
    ck_days = parse_split_days(ckpt_config.get("split_days", ""))
    mode = split_mode or ck_mode
    days = parse_split_days(split_days) if split_days else (ck_days if mode == "day" else None)
    if mode != ck_mode or (mode == "day" and days != ck_days):
        raise SystemExit(f"SPLIT_MISMATCH checkpoint was trained with split_mode={ck_mode} "
                         f"split_days={ck_days}; evaluation asked for {mode} {days}")
    schema = resolve_event_schema(ckpt_config.get("event_schema") or LEGACY_EVENT_TYPES)
    print(f"SPLIT mode={mode} days={days} event_schema={schema}", flush=True)
    return {"split_mode": mode, "split_days": days, "event_schema": schema}


def day_cache_path(file_path: str, cache_dir: str, schema=None) -> str:
    version = _day_cache_version(resolve_event_schema(schema))
    return os.path.join(cache_dir, f"day_v{version}", os.path.basename(file_path) + ".npz")


def build_day_cache(file_path: str, out_path: str, schema=None) -> Dict[str, int]:
    """Parse ONE event file into compact arrays and publish them atomically.

    Row semantics are those of _parse_bfnx_jsonl: a row is kept when at least
    one of its events survives the vocabulary's filter (EventColumns); an
    untyped event sets no bit; a top-K channel that occurs twice in a row keeps
    the last volume and an out-of-K channel the sum; time deltas are
    differences of float64 seconds within the file, first row 0.
    """
    from array import array

    columns = EventColumns(schema)
    legacy = columns.schema == LEGACY_EVENT_TYPES
    n_bytes = (columns.schema + 7) // 8
    ts_ns = array("q")
    bits_b = bytearray()
    nnz_a = array("B")
    vols = array("d")
    states = array("h")
    feats = array("f")
    n_out = 0      # untyped events (62-type: IS deeper than K ticks)
    n_deep = 0     # LO/CO beyond level K (62-type: discarded)
    with _open_jsonl(file_path) as f:
        for line in f:
            data = json.loads(line)
            evs = data["events"]
            if not evs:
                continue
            bits = 0
            if len(evs) == 1:
                e = evs[0]
                col = columns.column(e)
                if col == _IGNORED:
                    n_deep += 1
                    continue
                if col < 0:
                    n_out += 1
                    k = 0
                else:
                    if col >= LEGACY_EVENT_TYPES and e["event_type"] != "IS":
                        n_deep += 1
                    bits = 1 << col
                    vols.append(float(e["volume"]))
                    k = 1
            else:
                per_col: Dict[int, float] = {}
                kept = 0
                for e in evs:
                    col = columns.column(e)
                    if col == _IGNORED:
                        n_deep += 1
                        continue
                    kept += 1
                    if col < 0:
                        n_out += 1
                    elif col >= LEGACY_EVENT_TYPES:       # out-of-K type: sum over its prices
                        if e["event_type"] != "IS":
                            n_deep += 1
                        per_col[col] = per_col.get(col, 0.0) + float(e["volume"])
                    else:
                        per_col[col] = float(e["volume"])
                if not kept:
                    continue
                for col in sorted(per_col):
                    bits |= 1 << col
                    vols.append(per_col[col])
                k = len(per_col)
            ts_ns.append(int(data["timestamp"]))
            bits_b += bits.to_bytes(n_bytes, "little")
            nnz_a.append(k)
            lob = data.get("lob_state", {})
            states.append(int(lob.get("state", 1)))
            feats.extend(_lob_features_from_state(lob))

    n = len(ts_ns)
    ts = np.frombuffer(ts_ns, dtype=np.int64) / 1e9 if n else np.zeros(0, dtype=np.float64)
    dt = np.zeros(n, dtype=np.float32)
    if n > 1:
        dt[1:] = np.diff(ts).astype(np.float32)
    dt = np.clip(dt, 0.0, None)
    st = os.stat(file_path)
    version = _day_cache_version(columns.schema)
    if legacy:   # version 1 layout, readable by code that predates the 68-type vocabulary
        bits_payload = {"mark_bits": (np.frombuffer(bytes(bits_b), dtype="<u8").astype(np.int64)
                                      if n else np.zeros(0, np.int64))}
    else:
        bits_payload = {"mark_bytes": (np.frombuffer(bytes(bits_b), dtype=np.uint8).reshape(n, n_bytes).copy()
                                       if n else np.zeros((0, n_bytes), np.uint8))}
    payload = dict(
        time_deltas=dt,
        **bits_payload,
        nnz=np.frombuffer(nnz_a, dtype=np.uint8).copy() if n else np.zeros(0, np.uint8),
        vol_vals=np.log1p(np.frombuffer(vols, dtype=np.float64)).astype(np.float32) if len(vols) else np.zeros(0, np.float32),
        lob_states=np.frombuffer(states, dtype=np.int16).copy() if n else np.zeros(0, np.int16),
        lob_features=(np.frombuffer(feats, dtype=np.float32).reshape(n, LOB_FEATURE_DIM).copy()
                      if n else np.zeros((0, LOB_FEATURE_DIM), np.float32)),
        first_ts_ns=np.int64(ts_ns[0] if n else 0),
        last_ts_ns=np.int64(ts_ns[-1] if n else 0),
        meta=np.array(json.dumps({
            "version": version, "schema": int(columns.schema), "source": os.path.basename(file_path),
            "source_size": int(st.st_size), "source_mtime_ns": int(st.st_mtime_ns),
            "rows": int(n), "out_of_schema_events": int(n_out), "out_of_k_orders": int(n_deep),
        })),
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = f"{out_path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}.npz"
    try:
        np.savez(tmp, **payload)
        os.replace(tmp, out_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return {"rows": int(n), "out_of_schema_events": int(n_out), "out_of_k_orders": int(n_deep)}


def _day_cache_valid(file_path: str, cache_path: str, schema=None) -> bool:
    schema = resolve_event_schema(schema)
    if not os.path.exists(cache_path):
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
    except Exception:
        return False
    st = os.stat(file_path)
    # version 1 files written before the 68-type vocabulary carry no "schema" key
    return (meta.get("version") == _day_cache_version(schema)
            and meta.get("schema", LEGACY_EVENT_TYPES) == schema
            and meta.get("source_size") == int(st.st_size)
            and meta.get("source_mtime_ns") == int(st.st_mtime_ns))


class _LazyDense:
    """Read-only [N, C] float32 view over a CompactEventStore (marks or
    volumes).  Supports the accesses the evaluators make: .shape, len(), a
    contiguous slice, or one row."""

    def __init__(self, store: "CompactEventStore", kind: str):
        self._store, self._kind = store, kind

    @property
    def shape(self):
        return (self._store.n, self._store.num_channels)

    def __len__(self):
        return self._store.n

    def __getitem__(self, idx):
        s = self._store
        if isinstance(idx, slice):
            lo, hi, step = idx.indices(s.n)
            if step != 1:
                raise TypeError("compact store supports contiguous slices only")
            return s.dense(self._kind, lo, max(hi, lo))
        if isinstance(idx, (int, np.integer)):
            i = int(idx) + (s.n if int(idx) < 0 else 0)
            return s.dense(self._kind, i, i + 1)[0]
        raise TypeError(f"unsupported index for compact store: {type(idx).__name__}")


class CompactEventStore:
    """All selected files as contiguous compact tensors (see section header)."""

    _CHUNK = 1 << 18   # rows per materialization step for large slices

    def __init__(self, time_deltas, mark_bits, nnz, vol_vals, lob_states, lob_features,
                 event_mapping: EventMapping, file_lengths, source_files: List[str],
                 file_spans: Optional[List[Tuple[int, int]]] = None):
        """mark_bits: packed marks, uint8 [N, ceil(C / 8)] (channel c = bit c % 8
        of byte c // 8), or the version-1 layout int64 [N] (channel c = bit c of
        the word, C <= 63), which is converted here."""
        self.time_deltas = torch.as_tensor(time_deltas, dtype=torch.float32)
        self.vol_vals = torch.as_tensor(vol_vals, dtype=torch.float32)
        self.lob_states = torch.as_tensor(lob_states)
        self.lob_features = torch.as_tensor(lob_features, dtype=torch.float32)
        self.event_mapping = event_mapping
        self.num_channels = int(event_mapping.num_events)
        n_bytes = (self.num_channels + 7) // 8
        mb = np.asarray(mark_bits)
        if mb.ndim == 1:
            if self.num_channels > 63:
                raise ValueError("one int64 word per row holds at most 63 channels")
            # little-endian word -> its 8 bytes: bit c lands in byte c // 8, bit c % 8
            mb = np.ascontiguousarray(mb.astype("<i8", copy=False)).view(np.uint8).reshape(-1, 8)
        mb = np.ascontiguousarray(mb, dtype=np.uint8)
        if mb.ndim != 2 or mb.shape[1] != n_bytes:
            raise ValueError(f"packed marks have shape {tuple(mb.shape)}; "
                             f"{self.num_channels} channels need [N, {n_bytes}]")
        self.mark_bytes = torch.from_numpy(mb)
        self.file_lengths = [int(x) for x in np.asarray(file_lengths).reshape(-1).tolist()]
        self.source_files = list(source_files)
        self.file_spans = list(file_spans) if file_spans is not None else None
        self.n = int(self.time_deltas.shape[0])
        if int(self.mark_bytes.shape[0]) != self.n:
            raise ValueError(f"packed marks have {int(self.mark_bytes.shape[0])} rows, expected {self.n}")
        if sum(self.file_lengths) != self.n:
            raise ValueError(f"file_lengths sum {sum(self.file_lengths)} != number of events {self.n}")
        ptr = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(np.asarray(nnz, dtype=np.int64), out=ptr[1:])
        if int(ptr[-1]) != int(self.vol_vals.shape[0]):
            raise ValueError("volume value count does not match the set mark bits")
        self.vol_ptr = torch.from_numpy(ptr)
        self._bit_shifts = torch.arange(8, dtype=torch.uint8)

    def _mask(self, lo: int, hi: int) -> torch.Tensor:
        """bool [hi - lo, C]: the set marks of rows lo..hi-1."""
        b = self.mark_bytes[lo:hi]
        bits = (b.unsqueeze(-1) >> self._bit_shifts) & 1          # [n, n_bytes, 8]
        return bits.reshape(b.shape[0], -1)[:, :self.num_channels].bool()

    def dense(self, kind: str, lo: int, hi: int) -> torch.Tensor:
        """float32 [hi - lo, C]: multi-hot marks, or log1p volumes at the set bits."""
        n = hi - lo
        out = torch.zeros(n, self.num_channels, dtype=torch.float32)
        for a in range(lo, hi, self._CHUNK):
            b = min(a + self._CHUNK, hi)
            m = self._mask(a, b)
            if kind == "marks":
                out[a - lo:b - lo] = m
            else:
                out[a - lo:b - lo][m] = self.vol_vals[int(self.vol_ptr[a]):int(self.vol_ptr[b])]
        return out

    def count_genuine(self, lo: int, hi: int) -> int:
        """Rows in [lo, hi) with at least one in-schema event."""
        return int((self.mark_bytes[lo:hi] != 0).any(dim=1).sum())


def load_compact_store(
    data_dir: str,
    max_files: Optional[int] = None,
    cache_dir: Optional[str] = None,
    rebuild_cache: bool = False,
    event_schema=None,
) -> CompactEventStore:
    """Load (building where missing or stale) the per-day compact caches of the
    selected files and concatenate them in file order."""
    schema = resolve_event_schema(event_schema)
    files = _selected_jsonl_files(data_dir, max_files)
    if cache_dir is None:
        cache_dir = os.path.join(data_dir, ".tensor_cache")
    start = time.time()
    bits_key = "mark_bits" if schema == LEGACY_EVENT_TYPES else "mark_bytes"
    parts: Dict[str, list] = {k: [] for k in
                              ("time_deltas", bits_key, "nnz", "vol_vals", "lob_states", "lob_features")}
    file_lengths: List[int] = []
    spans: List[Tuple[int, int]] = []
    no_out_of_k: List[str] = []
    built = 0
    for fp in files:
        cp = day_cache_path(fp, cache_dir, schema)
        if rebuild_cache or not _day_cache_valid(fp, cp, schema):
            t0 = time.time()
            info = build_day_cache(fp, cp, schema)
            built += 1
            print(f"Built day cache {os.path.basename(cp)}: {info['rows']} rows in {time.time() - t0:.0f}s", flush=True)
        with np.load(cp, allow_pickle=False) as z:
            for k in parts:
                parts[k].append(z[k])
            file_lengths.append(int(z["time_deltas"].shape[0]))
            spans.append((int(z["first_ts_ns"]), int(z["last_ts_ns"])))
            if json.loads(str(z["meta"])).get("out_of_k_orders", 0) == 0:
                no_out_of_k.append(fp)
    _warn_no_out_of_k(schema, no_out_of_k)
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    del parts
    store = CompactEventStore(
        cat["time_deltas"], cat[bits_key], cat["nnz"], cat["vol_vals"], cat["lob_states"],
        cat["lob_features"], create_event_mapping(schema=schema), file_lengths,
        [os.path.basename(f) for f in files], spans)
    print(f"Loaded compact store: {store.n} rows, {store.num_channels} event types, from {len(files)} files "
          f"({built} day caches built) in {time.time() - start:.1f}s", flush=True)
    return store


class CompactBFNXEventDataset(Dataset):
    """Sliding windows over a CompactEventStore; same batch contract as
    TensorBFNXEventDataset.

    split_mode="intraday": each file is cut 70/15/15 with a gap of
    (sequence_length + 1) events between partitions (the original protocol).
    split_mode="day": whole files per split, chronological; split_days =
    (n_train, n_val, n_test) must add up to the number of files.  Every file
    of the split is one zone, so no window crosses a day boundary and state is
    cold-started once per day in streaming evaluation and TBPTT.
    """

    def __init__(
        self,
        store: CompactEventStore,
        sequence_length: int = 50,
        stride: int = 10,
        split: str = "train",
        split_mode: str = "day",
        split_days: Optional[Tuple[int, int, int]] = None,
        split_ratio: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    ):
        if split not in ("train", "val", "test"):
            raise ValueError(f"unknown split {split!r}")
        self.store = store
        self.sequence_length = int(sequence_length)
        self.stride = int(stride)
        self.num_channels = store.num_channels
        self.event_mapping = store.event_mapping
        self.split, self.split_mode = split, split_mode
        self.time_deltas = store.time_deltas
        self.lob_states = store.lob_states
        self.marks = _LazyDense(store, "marks")
        self.volumes = _LazyDense(store, "volumes")

        segments = store.file_lengths
        bounds: List[Tuple[int, int]] = []
        pos = 0
        for seg_len in segments:
            bounds.append((pos, pos + seg_len))
            pos += seg_len

        self.zones: List[Tuple[int, int]] = []
        self.zone_files: List[str] = []
        if split_mode == "day":
            if split_days is None:
                raise ValueError("split_mode='day' needs split_days=(n_train, n_val, n_test)")
            n_tr, n_va, n_te = (int(x) for x in split_days)
            if n_tr + n_va + n_te != len(segments):
                raise ValueError(f"split days {n_tr}+{n_va}+{n_te} != {len(segments)} files selected")
            sel = {"train": range(0, n_tr), "val": range(n_tr, n_tr + n_va),
                   "test": range(n_tr + n_va, len(segments))}[split]
            for i in sel:
                lo, hi = bounds[i]
                if hi > lo:
                    self.zones.append((lo, hi))
                    self.zone_files.append(store.source_files[i])
        elif split_mode == "intraday":
            gap = self.sequence_length + 1
            for i, (seg_start, seg_end) in enumerate(bounds):
                seg_len = seg_end - seg_start
                train_end = seg_start + int(seg_len * split_ratio[0])
                val_end = seg_start + int(seg_len * (split_ratio[0] + split_ratio[1]))
                if split == "train":
                    lo, hi = seg_start, train_end
                elif split == "val":
                    lo, hi = min(train_end + gap, seg_end), val_end
                else:
                    lo, hi = min(val_end + gap, seg_end), seg_end
                if hi > lo:
                    self.zones.append((int(lo), int(hi)))
                    self.zone_files.append(store.source_files[i])
        else:
            raise ValueError(f"unknown split_mode {split_mode!r}")

        chunks = []
        for lo, hi in self.zones:
            last_valid_start = hi - self.sequence_length - 1
            if last_valid_start >= lo:
                chunks.append(torch.arange(lo, last_valid_start + 1, self.stride, dtype=torch.long))
        self.starts = torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.long)
        n_ev = sum(hi - lo for lo, hi in self.zones)
        print(f"Created {len(self.starts)} {split} sequences "
              f"[{split_mode} split: {len(self.zones)} zones, {n_ev} events]")
        if split_mode == "day" and self.zone_files:
            print(f"  {split} days: {self.zone_files[0]} .. {self.zone_files[-1]}")

    def split_rate(self) -> float:
        n_ev, t_tot = 0, 0.0
        for lo, hi in self.zones:
            n_ev += hi - lo
            t_tot += float(self.time_deltas[lo + 1:hi].sum(dtype=torch.float64))
        return n_ev / max(t_tot, 1e-9)

    def count_genuine(self, lo: int, hi: int) -> int:
        return self.store.count_genuine(lo, hi)

    def __len__(self):
        return int(self.starts.numel())

    def __getitem__(self, idx):
        s = self.store
        start = int(self.starts[idx])
        end = start + self.sequence_length
        marks = s.dense("marks", start, end + 1)
        volumes = s.dense("volumes", start, end + 1)
        feats = s.lob_features
        # book BEFORE event i conditions event i: one-step global shift, row 0
        # clamped to itself (same rule as TensorBFNXEventDataset)
        if start > 0:
            pre = feats[start - 1:end - 1]
        else:
            pre = torch.cat([feats[:1], feats[:end - 1]], dim=0)
        return {
            "input_times": self.time_deltas[start:end],
            "input_marks": marks[:-1],
            "input_volumes": volumes[:-1],
            "input_state": self.lob_states[start:end].long(),
            "input_lob_features": pre,
            "target_lob_features": feats[end - 1],
            "target_time": self.time_deltas[end],
            "target_marks": marks[-1],
            "target_volumes": volumes[-1],
        }


def create_bfnx_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    sequence_length: int = 50,
    stride: int = 10,
    max_files: Optional[int] = None,
    num_workers: int = 0,
    cache_dir: Optional[str] = None,
    rebuild_cache: bool = False,
    stateful_train: bool = False,
    split_mode: str = "intraday",
    split_days=None,
    event_schema=None,
) -> Tuple[DataLoader, DataLoader, DataLoader, EventMapping]:
    """
    Create train, validation, and test dataloaders for BFNX data.

    stateful_train: return a StatefulBFNXLoader (stream-order lane batching +
    reset masks, for TBPTT) as the train loader instead of a shuffled
    DataLoader.  Val/test loaders are unchanged either way.

    split_mode: "intraday" (default; every file cut 70/15/15, dense tensors)
    or "day" (whole files per split in chronological order, compact per-day
    store; needs split_days = (n_train, n_val, n_test) or "31,7,7").

    event_schema: 68 (default) or 62 event types; None reads the
    BFNX_EVENT_SCHEMA environment variable (see resolve_event_schema).
    """
    if split_mode == "day":
        split_days = parse_split_days(split_days)
        store = load_compact_store(data_dir, max_files, cache_dir, rebuild_cache, event_schema)
        event_mapping = store.event_mapping
        train_dataset, val_dataset, test_dataset = (
            CompactBFNXEventDataset(store, sequence_length, stride, split=s,
                                    split_mode="day", split_days=split_days)
            for s in ("train", "val", "test"))
        for a, b in ((train_dataset, val_dataset), (val_dataset, test_dataset)):
            if a.zones and b.zones and a.zones[-1][1] > b.zones[0][0]:
                raise RuntimeError("day split is not chronological")
    elif split_mode == "intraday":
        time_deltas, marks, volumes, lob_states, lob_features, event_mapping, file_lengths = load_bfnx_tensors(
            data_dir=data_dir,
            max_files=max_files,
            cache_dir=cache_dir,
            rebuild_cache=rebuild_cache,
            event_schema=event_schema,
        )

        train_dataset = TensorBFNXEventDataset(
            time_deltas, marks, volumes, lob_states, lob_features, event_mapping,
            sequence_length, stride, split="train", file_lengths=file_lengths
        )
        val_dataset = TensorBFNXEventDataset(
            time_deltas, marks, volumes, lob_states, lob_features, event_mapping,
            sequence_length, stride, split="val", file_lengths=file_lengths
        )
        test_dataset = TensorBFNXEventDataset(
            time_deltas, marks, volumes, lob_states, lob_features, event_mapping,
            sequence_length, stride, split="test", file_lengths=file_lengths
        )
    else:
        raise ValueError(f"unknown split_mode {split_mode!r} (intraday|day)")

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs.update({
            "persistent_workers": True,
            "prefetch_factor": 4,
        })

    if stateful_train:
        train_loader = StatefulBFNXLoader(train_dataset, batch_size)
    else:
        # drop_last: the TBPTT lane loader floors windows/batch_size, so the
        # standard loader drops its partial final batch too -- gradient-step
        # counts are then EXACTLY equal across stateful and shuffled training.
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, drop_last=True,
            **loader_kwargs
        )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        **loader_kwargs
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        **loader_kwargs
    )

    return train_loader, val_loader, test_loader, event_mapping


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = "data/events/bfnx"

    print(f"Testing BFNX data loader with directory: {data_dir}")
    train_loader, val_loader, test_loader, event_mapping = create_bfnx_dataloaders(
        data_dir=data_dir,
        batch_size=32,
        sequence_length=50,
        stride=10,
        max_files=2,
        num_workers=0,
    )

    print("\nDataset sizes:")
    print(f"  Train: {len(train_loader.dataset)} sequences")
    print(f"  Val: {len(val_loader.dataset)} sequences")
    print(f"  Test: {len(test_loader.dataset)} sequences")
    print(f"  Number of event types: {event_mapping.num_events}")

    batch = next(iter(train_loader))
    print("\nBatch shapes:")
    print(f"  input_times: {batch['input_times'].shape}")
    print(f"  input_marks: {batch['input_marks'].shape}")
    print(f"  input_volumes: {batch['input_volumes'].shape}")
    print(f"  input_state: {batch['input_state'].shape}")
    print(f"  target_time: {batch['target_time'].shape}")
    print(f"  target_marks: {batch['target_marks'].shape}")
    print(f"  target_volumes: {batch['target_volumes'].shape}")
