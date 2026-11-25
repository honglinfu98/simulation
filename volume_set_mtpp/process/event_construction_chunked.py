"""
Event construction from LOB and trade data - CHUNKED HPC VERSION.

CANONICAL SOURCE: github.com/honglinfu98/simulation
    volume_set_mtpp/process/event_construction_chunked.py
This is the single source of truth for event construction. Do NOT fork or copy this
file into other trees -- deploy this repo and import it. (Older forks under the
`volume-set-mtpp` repo, e.g. event_construction{,_fixed,_new,_production}.py, are
deprecated and used by nothing in this package.)

This module processes limit order book (LOB) snapshots and trade prints to construct
event sequences for market microstructure analysis.

KEY FEATURES:
1. Chunked reading to prevent OOM on HPC
2. Prevents "revealed depth" bug by tracking full orderbook state
3. Correct tick-based IS level calculation
4. Parse cache for performance
5. JSONL streaming to prevent memory issues and handle partial outputs

EVENT VOCABULARY (k = k_levels, 10 by default): 6k + 2 + 6 = 68 types.
  LO / CO  bid / ask  level 1..k   rank of the price in the updated book
  MO       bid / ask  level 1      one per trade, on the side it consumed
  IS       bid / ask  level 1..k   ticks of improvement over the previous best
  LO / CO  bid / ask  out-of-k     the price rests beyond the k-th level of the
                                   updated book; written with level = k + 1
  IS       bid / ask  out-of-k     improvement of more than k ticks at a top-k
                                   price; written with its tick count (level > k)
The loader (training/data_loader.py) maps every level > k to the out-of-k type
of its class and side.  A change that empties a level has no rank in the
updated book and yields no event, inside or beyond the top k.  With
out_of_k=False the constructor drops every LO / CO beyond the top k, which is
the construction behind the 62-type datasets.

RULE SETS (rules=...).  "paper" (default) is the construction above, the one
behind every dataset built before 2026-11-25.  "book" changes four rules so
that the events are a complete account of the book: applied to the book the
way an exchange applies orders (LO / IS add their volume at their price, CO
and MO remove theirs), they reproduce it.
  1. A change that empties a level is a CO.  Its level is the rank the price
     had BEFORE the record (k + 1 beyond the k-th level); its volume is the
     size that was resting, less the trades attached at that price.
  2. Rows that share a timestamp are one record: the events are the net change
     of each price over the timestamp.
  3. Identical trades are kept: every trade print is one MO event.
  4. A trade is attached to the first record at or after its stamp in which
     some row shows a decrease at its price on the side it consumed, and
     netted there: the record's other event at that price is its net change
     plus the trade volume netted (a CO if negative, an LO / IS if positive).
     Trades are netted for at most the decrease the rows show; what is left
     of a larger trade is netted against the later decreases at its price,
     for as long as the wait below.  A trade that finds no decrease within
     attach_wait_ms (10 ms) is written, without netting, in the first record
     after the wait; a snapshot record and the last record of the file write
     the trades still waiting.
Also under "book": nothing is written before the first snapshot row of the
file (until then the book holds only the prices touched since the file began),
and an IS price off the tick grid is kept with its rounded tick count.  The
vocabulary is unchanged: an emptied level maps to the CO type of its rank.
"""

import bisect
import gzip
import heapq
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple, TextIO
import pandas as pd


class EventType(Enum):
    """Types of order book events."""
    MO = "MO"  # Market Order
    CO = "CO"  # Cancel Order
    LO = "LO"  # Limit Order
    IS = "IS"  # Inside-Spread Order


class Side(Enum):
    """Order side."""
    BID = "b"
    ASK = "a"


_TYPE_PRIORITY = {EventType.MO: 0, EventType.CO: 1, EventType.LO: 2, EventType.IS: 3}

RULE_SETS = ("paper", "book")   # see the module docstring

# Counters of a "book" build (EventConstructor.book_stats, printed as BOOK_STATS).
BOOK_STAT_KEYS = (
    "rows", "rows_before_first_snapshot", "rows_merged", "rows_unknown_type", "rows_unparsed",
    "snapshot_rows", "timestamps", "timestamps_backwards", "records", "events",
    "MO", "CO_top", "CO_out", "LO_top", "LO_out", "IS_top", "IS_out",
    "CO_emptied_top", "CO_emptied_out", "is_off_grid",
    "trades_in_file", "trades_before_first_snapshot", "trades", "trades_attached",
    "trades_unattached", "trades_at_snapshot", "trades_identical", "trades_after_last_row",
    "trades_exceeding_decrease", "trades_netted_later",
)


@dataclass(frozen=True)
class Event:
    """Represents a single order book event."""
    event_type: EventType
    side: Side
    # LO/CO: rank of the price in the updated book (1 = best quote), k + 1 when
    # the price rests beyond the k-th level.  IS: ticks of improvement over the
    # previous best quote, uncapped.  MO: always 1.
    level: int
    volume: float
    price: float
    timestamp: int

    def sort_key(self) -> Tuple[int, int, int, float, float]:
        """Market-impact priority (type, bid before ask, level), then price and
        volume.  The last two make the order total: several events of one
        record can share type, side and level (trades at one touch, updates
        beyond the k-th level), and without a tie-break their order would
        follow the hash order of the event set, which changes between runs."""
        return (_TYPE_PRIORITY[self.event_type], 0 if self.side == Side.BID else 1,
                self.level, self.price, self.volume)

    def __lt__(self, other):
        return self.sort_key() < other.sort_key()


class LOBSnapshot:
    """Represents a limit order book snapshot at a given time."""

    def __init__(self, timestamp: int, bids: List[Tuple[float, float]], asks: List[Tuple[float, float]]):
        """
        Initialize LOB snapshot.

        Args:
            timestamp: Timestamp in nanoseconds
            bids: List of (price, volume) tuples sorted by price descending
            asks: List of (price, volume) tuples sorted by price ascending
        """
        self.timestamp = timestamp
        self.bids = bids
        self.asks = asks

    def get_best_bid(self) -> Optional[Tuple[float, float]]:
        """Get best bid (price, volume) or None if no bids."""
        return self.bids[0] if self.bids else None

    def get_best_ask(self) -> Optional[Tuple[float, float]]:
        """Get best ask (price, volume) or None if no asks."""
        return self.asks[0] if self.asks else None

    def get_spread(self) -> Optional[float]:
        """Get bid-ask spread or None if either side is empty."""
        best_bid = self.get_best_bid()
        best_ask = self.get_best_ask()
        if best_bid and best_ask:
            return best_ask[0] - best_bid[0]
        return None

    def get_top_k_levels(self, side: Side, k: int) -> Dict[float, float]:
        """Get top k price levels for a given side as price->volume dict."""
        if side == Side.BID:
            levels = self.bids[:k]
        else:
            levels = self.asks[:k]
        return {price: volume for price, volume in levels}


class EventConstructor:
    """Constructs events from LOB updates and trades with chunked processing."""

    def __init__(self, k_levels: int = 10, fast_mode: bool = False, tick_size: Optional[float] = None,
                 out_of_k: bool = True, rules: str = "paper", attach_wait_ms: float = 10.0):
        if rules not in RULE_SETS:
            raise ValueError(f"rules must be one of {RULE_SETS}, got {rules!r}")
        self.k_levels = k_levels
        self.fast_mode = fast_mode
        self.tick_size = tick_size
        # out_of_k=True: an LO/CO at a price beyond the k-th level of the
        # updated book is an event with level k + 1.  False drops it (the
        # construction of the 62-type datasets).
        self.out_of_k = out_of_k
        self.out_level = k_levels + 1
        # Rule set, see the module docstring.  "book" state lives in _bk_* / _g_*.
        self.rules = rules
        self.attach_wait_ns = int(round(attach_wait_ms * 1_000_000))
        self.book_stats: Dict[str, int] = {}
        # Cached top-k levels per side, as sorted [(price, volume), ...] (bids
        # descending, asks ascending). Maintained incrementally across rows so we
        # avoid re-sorting the full (thousands-deep) book on every update; only
        # recomputed when an update touches the top-k band. See _refresh_side_topk.
        self._topk_bids: List[Tuple[float, float]] = []
        self._topk_asks: List[Tuple[float, float]] = []

    @staticmethod
    def detect_tick_size(trade_prices: List[float]) -> float:
        if not trade_prices:
            return 0.00001
        tick_candidates = []
        for price in trade_prices:
            price_str = f"{price:.10f}".rstrip("0")
            if "." in price_str:
                dec = price_str.split(".")[1]
                if dec:
                    tick_candidates.append(10 ** (-len(dec)))
        return min(tick_candidates) if tick_candidates else 1.0

    def parse_trades_data(self, df: pd.DataFrame) -> Dict[int, List[Dict]]:
        trades_by_time = defaultdict(list)
        dates = df["date"].values
        prices = df["price"].values
        amounts = df["amount"].values
        sells = df["sell"].values

        for i in range(len(df)):
            ts_ns = int(dates[i]) * 1_000_000  # ms -> ns
            trades_by_time[ts_ns].append(
                {
                    "price": float(prices[i]),
                    "volume": float(amounts[i]),
                    "side": Side.ASK if sells[i] else Side.BID,  # sell=True means hitting bids
                    "timestamp": ts_ns,
                }
            )
        return dict(trades_by_time)

    def _apply_side_updates_return_deltas(
        self,
        book: Dict[float, float],
        updates: List[Tuple],
    ) -> Dict[float, float]:
        """
        Apply updates (price, volume) to a full-book dict and return exact deltas per price.
        This prevents the "revealed depth" bug (e.g., level 12 -> level 9) being misread as a new LO.
        """
        deltas: Dict[float, float] = {}
        for p_str, v_str in updates:
            price = float(p_str)
            new_vol = float(v_str)
            old_vol = float(book.get(price, 0.0))

            if new_vol == 0.0:
                if price in book:
                    book.pop(price, None)
                # delta is -old_vol (if it existed), else 0
                if old_vol != 0.0:
                    deltas[price] = deltas.get(price, 0.0) - old_vol
            else:
                book[price] = new_vol
                dv = new_vol - old_vol
                if abs(dv) > 1e-12:
                    deltas[price] = deltas.get(price, 0.0) + dv

        return deltas

    def _top_k_snapshot_from_full_books(
        self,
        timestamp: int,
        bids_full: Dict[float, float],
        asks_full: Dict[float, float],
    ) -> LOBSnapshot:
        """
        Build a snapshot that only contains TOP-K levels on each side, derived from full dict state.
        Full dict state is maintained separately for correctness.
        """
        # sort prices only (values fetched from dict) and slice top-k
        bid_prices = sorted(bids_full.keys(), reverse=True)[: self.k_levels]
        ask_prices = sorted(asks_full.keys())[: self.k_levels]

        bids = [(p, float(bids_full[p])) for p in bid_prices]
        asks = [(p, float(asks_full[p])) for p in ask_prices]
        return LOBSnapshot(timestamp, bids, asks)

    def _refresh_side_topk(
        self,
        book: Dict[float, float],
        deltas: Dict[float, float],
        cached: List[Tuple[float, float]],
        reverse: bool,
        force: bool,
    ) -> List[Tuple[float, float]]:
        """Return the up-to-date top-k [(price, volume), ...] for one side.

        Equivalent to ``sorted(book.keys(), reverse=reverse)[:k]`` paired with the
        current volumes, but skips the sort when the top-k provably cannot have
        changed. The top-k is unchanged iff (deep book) none of the updated prices
        falls in the top-k band: for bids the band is ``price >= kth``, for asks
        ``price <= kth``, where ``kth`` is the worst price currently in the top-k.
        Any price addition/removal/value-change inside the band, a full reset
        (``force``), or a book with <= k levels triggers a recompute.
        """
        k = self.k_levels
        if not force:
            if not deltas:
                return cached
            if len(book) > k and len(cached) == k:
                kth = cached[-1][0]
                if reverse:
                    if not any(p >= kth for p in deltas):
                        return cached
                else:
                    if not any(p <= kth for p in deltas):
                        return cached
        prices = heapq.nlargest(k, book.keys()) if reverse else heapq.nsmallest(k, book.keys())
        return [(p, book[p]) for p in prices]

    def classify_events_from_deltas(
        self,
        prev_snapshot: LOBSnapshot,
        curr_snapshot: LOBSnapshot,
        trades: List[Dict],
        bid_deltas: Dict[float, float],
        ask_deltas: Dict[float, float],
        bid_book: Optional[Dict[float, float]] = None,
        ask_book: Optional[Dict[float, float]] = None,
    ) -> List[Event]:
        """
        Same intent as your classify_events(), but LO/CO/IS come from deltas of UPDATED PRICES only.
        FIXED: Now uses correct tick-based IS level calculation.

        bid_book / ask_book are the full-depth books AFTER the update.  They
        separate the two ways an updated price can be missing from the top k:
        the update emptied the level (the price has left the book), or the
        price rests beyond the k-th level.  Without them every such update is
        dropped, as with out_of_k=False.
        """
        if prev_snapshot.timestamp == curr_snapshot.timestamp:
            return []

        events: List[Event] = []
        timestamp = curr_snapshot.timestamp

        # ---- Step 1: MO directly from trades (your approach) ----
        trade_volumes_by_price_and_side = defaultdict(float)

        for trade in trades:
            price = float(trade["price"])
            volume = float(trade["volume"])

            # sell=True => trade.side==ASK => hit bids
            if trade["side"] == Side.ASK:
                hit_side = Side.BID
            else:
                hit_side = Side.ASK

            events.append(
                Event(
                    event_type=EventType.MO,
                    side=hit_side,
                    level=1,
                    volume=volume,
                    price=price,
                    timestamp=timestamp,
                )
            )
            trade_volumes_by_price_and_side[(price, hit_side)] += volume

        # ---- Spread info for IS detection ----
        prev_best_bid = prev_snapshot.get_best_bid()
        prev_best_ask = prev_snapshot.get_best_ask()
        has_prev_spread = bool(prev_best_bid and prev_best_ask)
        prev_bid_price = prev_best_bid[0] if prev_best_bid else 0.0
        prev_ask_price = prev_best_ask[0] if prev_best_ask else float("inf")

        # ---- Step 2: LO/CO/IS from UPDATED prices only ----
        for side, deltas, book in [(Side.BID, bid_deltas, bid_book), (Side.ASK, ask_deltas, ask_book)]:
            if not deltas:
                continue

            # Build price->level mapping from *current* TOP-K snapshot only.
            curr_levels = curr_snapshot.get_top_k_levels(side, self.k_levels)
            if side == Side.BID:
                sorted_prices = sorted(curr_levels.keys(), reverse=True)
            else:
                sorted_prices = sorted(curr_levels.keys())
            price_to_level = {p: i + 1 for i, p in enumerate(sorted_prices)}

            for price, dv in deltas.items():
                level = price_to_level.get(price)
                if level is None:
                    # Not among the top-k prices of the updated book.  Either
                    # the update emptied the level (the price has left the
                    # book, so it has no rank and yields no event), or the
                    # price rests beyond the k-th level: an out-of-k event.
                    if not self.out_of_k or book is None or price not in book:
                        continue
                    level = self.out_level

                if dv < 0:
                    # reduction: trade-part vs cancel-part
                    abs_reduction = -dv
                    trade_vol_at_price = trade_volumes_by_price_and_side.get((price, side), 0.0)
                    remaining = abs_reduction - trade_vol_at_price

                    if remaining > 1e-12:
                        events.append(
                            Event(
                                event_type=EventType.CO,
                                side=side,
                                level=level,
                                volume=float(remaining),
                                price=float(price),
                                timestamp=timestamp,
                            )
                        )

                elif dv > 0:
                    # addition: IS vs LO.  The rank decides first: an addition
                    # that rests beyond the k-th level is an out-of-k LO even if
                    # its price lies inside the previous spread (more than k
                    # prices inserted there at once), so IS is always a top-k
                    # price and dropping the out-of-k LO/CO leaves exactly the
                    # events of out_of_k=False.
                    if (not self.fast_mode) and level != self.out_level and has_prev_spread \
                            and (prev_bid_price < price < prev_ask_price):
                        # FIXED: Use tick-based IS level calculation
                        if self.tick_size and self.tick_size > 0:
                            if side == Side.BID:
                                # For bids: measure ticks from best bid
                                ticks_from_best = (price - prev_bid_price) / self.tick_size
                            else:
                                # For asks: measure ticks from best ask
                                ticks_from_best = (prev_ask_price - price) / self.tick_size

                            # IS level is the number of ticks from best price
                            is_level = max(1, int(round(ticks_from_best)))

                            # Validate tick alignment (use relative tolerance for large tick counts)
                            tick_frac = abs(ticks_from_best - round(ticks_from_best))
                            if tick_frac > 0.4:
                                raise ValueError(
                                    f"Price {price} not multiple of tick {self.tick_size}. ticks={ticks_from_best}"
                                )
                        else:
                            # Fallback if no tick size
                            is_level = 1

                        events.append(
                            Event(
                                event_type=EventType.IS,
                                side=side,
                                level=is_level,
                                volume=float(dv),
                                price=float(price),
                                timestamp=timestamp,
                            )
                        )
                    else:
                        events.append(
                            Event(
                                event_type=EventType.LO,
                                side=side,
                                level=level,
                                volume=float(dv),
                                price=float(price),
                                timestamp=timestamp,
                            )
                        )

        return sorted(events, key=Event.sort_key)

    def _write_event_record(self, stream_output: TextIO, curr_snapshot: LOBSnapshot,
                            ordered_events: List[Event], jsonl_mode: bool, written_sets: int,
                            write_interval: int) -> int:
        """Write one record (the events of a timestamp, in order, and the top-k
        book after it) and return the new number of records written."""
        # JSONL format - one complete JSON object per line
        event_data = {
            'timestamp': int(curr_snapshot.timestamp),  # Convert numpy int64 to int
            'event_count': len(ordered_events),
            'events': []
        }

        for event in ordered_events:
            event_data['events'].append({
                'event_type': event.event_type.value,
                'side': event.side.value,
                'level': int(event.level),  # Convert to int
                'volume': float(event.volume),  # Convert to float
                'price': float(event.price),  # Convert to float
                'timestamp': int(event.timestamp)  # Convert to int
            })

        # LOB state: top-k book AFTER applying this update. Row t's book is
        # the conditioning context for generating the event set at row t+1
        # (MarS-style: order tokens conditioned on k-level LOB volumes + mid).
        # Reuse the top-k already maintained for curr_snapshot (bids
        # descending, asks ascending) instead of re-sorting the full book.
        cb = curr_snapshot.bids
        ca = curr_snapshot.asks
        total_bid = sum(v for _, v in cb)
        total_ask = sum(v for _, v in ca)
        if total_bid + total_ask > 0:
            imbalance = float((total_ask - total_bid) / (total_ask + total_bid))
        else:
            imbalance = 0.0
        if imbalance < -0.4:
            lob_discrete_state = 0
        elif imbalance > 0.4:
            lob_discrete_state = 2
        else:
            lob_discrete_state = 1
        if cb and ca:
            mid = round((cb[0][0] + ca[0][0]) / 2.0, 10)
        else:
            mid = None
        event_data['lob_state'] = {
            'imbalance': round(imbalance, 6),
            'state': lob_discrete_state,
            'mid': mid,
            'bids': [[p, round(float(v), 8)] for p, v in cb],
            'asks': [[p, round(float(v), 8)] for p, v in ca],
        }

        if jsonl_mode:
            # Write as single line JSON (JSONL format)
            stream_output.write(json.dumps(event_data) + '\n')
        else:
            # Legacy format (single large JSON array)
            if written_sets == 0:
                stream_output.write('{"events": [\n')
            else:
                stream_output.write(',\n')
            stream_output.write(json.dumps(event_data['events']))

        written_sets += 1

        # Flush based on written_sets counter
        if written_sets % write_interval == 0:
            stream_output.flush()
            print(f"  Flushed after {written_sets} event sets")
        return written_sets

    def process_orderbook_chunk(
        self,
        chunk: pd.DataFrame,
        trades_by_time: Dict[int, List[Dict]],
        current_bids: Dict[float, float],
        current_asks: Dict[float, float],
        prev_snapshot: Optional[LOBSnapshot],
        first_update: bool,
        parse_cache: Dict,
        stream_output: Optional[TextIO],
        write_interval: int,
        jsonl_mode: bool,
        written_sets: int,
        events_created: int,
        skipped_identical: int,
        rows_processed: int
    ) -> Tuple[Optional[LOBSnapshot], bool, int, int, int, int]:
        """
        Process a chunk of orderbook data.

        Returns:
            Tuple of (prev_snapshot, first_update, written_sets, events_created, skipped_identical, rows_processed)
        """
        MAX_CACHE_SIZE = 10000
        trade_times = sorted(trades_by_time.keys())

        # Convert to numpy arrays for faster iteration
        timestamps = chunk['timestamp'].values
        types = chunk['type'].values
        asks_data = chunk['asks'].values
        bids_data = chunk['bids'].values

        for idx in range(len(chunk)):
            ts = timestamps[idx]
            update_type = types[idx]
            asks_str = asks_data[idx]
            bids_str = bids_data[idx]
            rows_processed += 1

            # Parse with cache
            if asks_str in parse_cache:
                asks_updates = parse_cache[asks_str]
            else:
                try:
                    asks_updates = json.loads(asks_str) if asks_str != '[]' else []
                    if len(parse_cache) < MAX_CACHE_SIZE:
                        parse_cache[asks_str] = asks_updates
                except:
                    asks_updates = []

            if bids_str in parse_cache:
                bids_updates = parse_cache[bids_str]
            else:
                try:
                    bids_updates = json.loads(bids_str) if bids_str != '[]' else []
                    if len(parse_cache) < MAX_CACHE_SIZE:
                        parse_cache[bids_str] = bids_updates
                except:
                    bids_updates = []

            # Apply updates and get deltas
            bid_deltas: Dict[float, float] = {}
            ask_deltas: Dict[float, float] = {}

            did_reset = False
            if update_type == 'u' and not first_update:
                # incremental update
                bid_deltas = self._apply_side_updates_return_deltas(current_bids, bids_updates)
                ask_deltas = self._apply_side_updates_return_deltas(current_asks, asks_updates)

            elif update_type == 's' or first_update:
                # snapshot boundary: full replace
                current_bids.clear()
                current_asks.clear()
                current_bids.update({float(p): float(v) for p, v in bids_updates if float(v) > 0})
                current_asks.update({float(p): float(v) for p, v in asks_updates if float(v) > 0})
                bid_deltas, ask_deltas = {}, {}
                did_reset = True
                if first_update:
                    first_update = False

            # Maintain TOP-K incrementally (recompute only when the top-k band is
            # touched), then build the snapshot from the cached top-k. Equivalent
            # to sorting the full book every row, but avoids the O(N log N) sort.
            self._topk_bids = self._refresh_side_topk(current_bids, bid_deltas, self._topk_bids, True, did_reset)
            self._topk_asks = self._refresh_side_topk(current_asks, ask_deltas, self._topk_asks, False, did_reset)
            curr_snapshot = LOBSnapshot(ts, self._topk_bids, self._topk_asks)

            if prev_snapshot is None:
                prev_snapshot = curr_snapshot
                continue

            if prev_snapshot.timestamp == curr_snapshot.timestamp:
                skipped_identical += 1
                prev_snapshot = curr_snapshot
                continue

            # Get trades in (prev_ts, curr_ts]. Exact-timestamp matching loses
            # almost all MOs: Kaiko trade timestamps (arbitrary ms) rarely
            # coincide with ~100ms-spaced book update timestamps, so trade
            # volume was being misclassified as cancels.
            lo = bisect.bisect_right(trade_times, prev_snapshot.timestamp)
            hi = bisect.bisect_right(trade_times, curr_snapshot.timestamp)
            trades = [t for k in trade_times[lo:hi] for t in trades_by_time[k]]

            # Classify events
            try:
                events = self.classify_events_from_deltas(
                    prev_snapshot=prev_snapshot,
                    curr_snapshot=curr_snapshot,
                    trades=trades,
                    bid_deltas=bid_deltas,
                    ask_deltas=ask_deltas,
                    bid_book=current_bids,
                    ask_book=current_asks,
                )
            except ValueError as e:
                if "tick size" in str(e).lower():
                    prev_snapshot = curr_snapshot
                    continue
                raise

            if events:
                event_set = set(events)
                events_created += len(events)

                if stream_output:
                    written_sets = self._write_event_record(
                        stream_output, curr_snapshot, sorted(event_set, key=Event.sort_key),
                        jsonl_mode, written_sets, write_interval)

            prev_snapshot = curr_snapshot

            # Clear cache based on rows_processed counter
            if rows_processed % 10000 == 0 and len(parse_cache) >= MAX_CACHE_SIZE:
                parse_cache.clear()
                print(f"  Cleared cache after {rows_processed} rows")

            if rows_processed % 5000 == 0:
                print(f"  Processed {rows_processed} rows... events={events_created}")
                if rows_processed % 50000 == 0:
                    print(f"    Cache size: {len(parse_cache)}, Bids: {len(current_bids)}, Asks: {len(current_asks)}")

        return prev_snapshot, first_update, written_sets, events_created, skipped_identical, rows_processed

    # ------------------------------------------------------------------
    # Rule set "book" (see the module docstring): every change of the book
    # is exactly one event, so the events replay to the book.
    # ------------------------------------------------------------------

    def _book_begin(self, trades_by_time: Dict[int, List[Dict]]) -> None:
        """State of the "book" rule set for one file."""
        # every print, in stamp order (file order within a millisecond)
        self._bk_trades: List[Dict] = [t for key in sorted(trades_by_time) for t in trades_by_time[key]]
        self._bk_ti = 0                                # next trade not yet taken
        self._bk_pending: List[Dict] = []              # trades waiting for the record that shows their decrease
        # written trades larger than the decrease of their record: [side, price, volume left, stamp]
        self._bk_carry: List[List] = []
        self._bk_started = False                       # a snapshot row has been seen
        self._bk_prev: Optional[LOBSnapshot] = None    # top-k after the previous record
        self._bk_last_ts: Optional[int] = None
        self._g_ts: Optional[int] = None               # timestamp of the rows being collected
        self._g_prev: Optional[LOBSnapshot] = None     # top-k before the changes collected below
        self._g_bid: Dict[float, List[float]] = {}     # price -> [size before the timestamp, size now, fall]
        self._g_ask: Dict[float, List[float]] = {}
        self._g_reset = False                          # the timestamp holds a snapshot row
        self._g_rows = 0
        self.book_stats = {key: 0 for key in BOOK_STAT_KEYS}

    @staticmethod
    def _parse_side(text, parse_cache: Dict, max_cache: int, stats: Dict[str, int]) -> List:
        if text in parse_cache:
            return parse_cache[text]
        try:
            updates = json.loads(text) if text != '[]' else []
        except Exception:
            stats["rows_unparsed"] += 1
            return []
        if len(parse_cache) < max_cache:
            parse_cache[text] = updates
        return updates

    @staticmethod
    def _apply_updates_book(book: Dict[float, float], updates: List, grp: Dict[float, List[float]]) -> None:
        """Apply (price, size) updates to a full-book dict and keep, per price,
        [size before the timestamp, size now, fall]: fall is the sum of the
        decreases the rows of the timestamp show at the price (the size can
        fall in one row and rise in another)."""
        for p_str, v_str in updates:
            price = float(p_str)
            new_vol = float(v_str)
            g = grp.get(price)
            if g is None:
                old_vol = float(book.get(price, 0.0))
                grp[price] = [old_vol, new_vol, old_vol - new_vol if new_vol < old_vol else 0.0]
            else:
                if new_vol < g[1]:
                    g[2] += g[1] - new_vol
                g[1] = new_vol
            if new_vol == 0.0:
                book.pop(price, None)
            else:
                book[price] = new_vol

    def _process_chunk_book(
        self,
        chunk: pd.DataFrame,
        current_bids: Dict[float, float],
        current_asks: Dict[float, float],
        parse_cache: Dict,
        stream_output: Optional[TextIO],
        write_interval: int,
        jsonl_mode: bool,
        written_sets: int,
        events_created: int,
        rows_processed: int,
    ) -> Tuple[int, int, int]:
        """Rule set "book": collect the rows of one timestamp, then write its record."""
        MAX_CACHE_SIZE = 10000
        st = self.book_stats
        timestamps = chunk['timestamp'].values
        types = chunk['type'].values
        asks_data = chunk['asks'].values
        bids_data = chunk['bids'].values

        for idx in range(len(chunk)):
            ts = int(timestamps[idx])
            update_type = types[idx]
            rows_processed += 1
            st["rows"] += 1
            if rows_processed % 10000 == 0 and len(parse_cache) >= MAX_CACHE_SIZE:
                parse_cache.clear()
            if rows_processed % 500000 == 0:
                print(f"  Processed {rows_processed} rows... records={written_sets} events={events_created}")

            # Until the first snapshot the book holds only the prices touched
            # since the file began: nothing is written from it.
            if not self._bk_started and update_type != 's':
                st["rows_before_first_snapshot"] += 1
                continue

            asks_updates = self._parse_side(asks_data[idx], parse_cache, MAX_CACHE_SIZE, st)
            bids_updates = self._parse_side(bids_data[idx], parse_cache, MAX_CACHE_SIZE, st)

            if self._g_ts is not None and ts != self._g_ts:
                written_sets, events_created = self._finalize_group_book(
                    current_bids, current_asks, stream_output, write_interval, jsonl_mode,
                    written_sets, events_created)
            if self._g_ts is None:
                self._g_ts = ts
                self._g_prev = self._bk_prev
                self._g_bid, self._g_ask = {}, {}
                self._g_reset = False
                self._g_rows = 0
                st["timestamps"] += 1
                if self._bk_last_ts is not None and ts < self._bk_last_ts:
                    st["timestamps_backwards"] += 1
            self._g_rows += 1
            if self._g_rows > 1:
                st["rows_merged"] += 1

            if update_type == 's':
                # Snapshot: full replace.  Changes of this timestamp that came
                # before it are superseded; rows of the same timestamp after it
                # are changes relative to the snapshot.
                st["snapshot_rows"] += 1
                current_bids.clear()
                current_asks.clear()
                current_bids.update({float(p): float(v) for p, v in bids_updates if float(v) > 0})
                current_asks.update({float(p): float(v) for p, v in asks_updates if float(v) > 0})
                self._topk_bids = self._refresh_side_topk(current_bids, {}, self._topk_bids, True, True)
                self._topk_asks = self._refresh_side_topk(current_asks, {}, self._topk_asks, False, True)
                self._g_prev = LOBSnapshot(ts, self._topk_bids, self._topk_asks)
                self._g_bid, self._g_ask = {}, {}
                self._g_reset = True
                if not self._bk_started:
                    self._bk_started = True
                    # trades up to the first snapshot belong to a book that is not known
                    first = self._bk_ti
                    while self._bk_ti < len(self._bk_trades) and self._bk_trades[self._bk_ti]["timestamp"] <= ts:
                        self._bk_ti += 1
                    st["trades_before_first_snapshot"] += self._bk_ti - first
            elif update_type == 'u':
                self._apply_updates_book(current_bids, bids_updates, self._g_bid)
                self._apply_updates_book(current_asks, asks_updates, self._g_ask)
            else:
                st["rows_unknown_type"] += 1

        return written_sets, events_created, rows_processed

    def _finalize_group_book(
        self,
        current_bids: Dict[float, float],
        current_asks: Dict[float, float],
        stream_output: Optional[TextIO],
        write_interval: int,
        jsonl_mode: bool,
        written_sets: int,
        events_created: int,
        final: bool = False,
    ) -> Tuple[int, int]:
        """Write the record of the timestamp collected in _g_* (rule set "book")."""
        st = self.book_stats
        ts = self._g_ts
        k = self.k_levels
        self._topk_bids = self._refresh_side_topk(current_bids, self._g_bid, self._topk_bids, True, False)
        self._topk_asks = self._refresh_side_topk(current_asks, self._g_ask, self._topk_asks, False, False)
        curr = LOBSnapshot(ts, self._topk_bids, self._topk_asks)
        prev = self._g_prev if self._g_prev is not None else curr
        events: List[Event] = []

        # ---- Trades: the prints stamped up to this timestamp join the ones
        # still waiting.  A trade is netted in the first record that shows a
        # decrease at its price on the side it consumed.
        trades = self._bk_trades
        while self._bk_ti < len(trades) and trades[self._bk_ti]["timestamp"] <= ts:
            self._bk_pending.append(trades[self._bk_ti])
            self._bk_ti += 1
            st["trades"] += 1
        used: Dict[Tuple[Side, float], float] = {}     # trade volume netted in this record, per price
        if self._bk_carry:
            # A written trade that was larger than the decrease of its record
            # nets what is left of it against the later decreases at its price.
            left: List[List] = []
            for entry in self._bk_carry:
                hit, price, rest, stamp = entry
                if self._g_reset or ts - stamp > self.attach_wait_ns:
                    continue
                g = (self._g_bid if hit == Side.BID else self._g_ask).get(price)
                room = g[2] - used.get((hit, price), 0.0) if g is not None else 0.0
                if room > 1e-12:
                    take = rest if rest < room else room
                    used[(hit, price)] = used.get((hit, price), 0.0) + take
                    entry[2] = rest - take
                    st["trades_netted_later"] += entry[2] <= 1e-12
                if entry[2] > 1e-12:
                    left.append(entry)
            self._bk_carry = left
        if self._bk_pending:
            keep: List[Dict] = []
            seen: Set[Tuple[Side, float, float]] = set()
            for tr in self._bk_pending:
                price = float(tr["price"])
                volume = float(tr["volume"])
                # sell=True => trade.side==ASK => the bids were hit
                if tr["side"] == Side.ASK:
                    hit, grp = Side.BID, self._g_bid
                else:
                    hit, grp = Side.ASK, self._g_ask
                g = grp.get(price)
                room = g[2] - used.get((hit, price), 0.0) if g is not None else 0.0
                if room > 1e-12:
                    take = volume if volume < room else room
                    used[(hit, price)] = used.get((hit, price), 0.0) + take
                    st["trades_attached"] += 1
                    if volume - take > 1e-12:
                        st["trades_exceeding_decrease"] += 1
                        self._bk_carry.append([hit, price, volume - take, tr["timestamp"]])
                elif self._g_reset:
                    st["trades_at_snapshot"] += 1
                elif final or ts - tr["timestamp"] > self.attach_wait_ns:
                    st["trades_unattached"] += 1
                else:
                    keep.append(tr)
                    continue
                if (hit, price, volume) in seen:
                    st["trades_identical"] += 1
                seen.add((hit, price, volume))
                events.append(Event(EventType.MO, hit, 1, volume, price, ts))
            self._bk_pending = keep

        # ---- Book changes: the net change of each price over the timestamp.
        prev_best_bid = prev.get_best_bid()
        prev_best_ask = prev.get_best_ask()
        has_prev_spread = bool(prev_best_bid and prev_best_ask)
        prev_bid_price = prev_best_bid[0] if prev_best_bid else 0.0
        prev_ask_price = prev_best_ask[0] if prev_best_ask else float("inf")

        for side, grp, now_top, before_top in ((Side.BID, self._g_bid, curr.bids, prev.bids),
                                               (Side.ASK, self._g_ask, curr.asks, prev.asks)):
            if not grp:
                continue
            level_now = {p: i + 1 for i, (p, _) in enumerate(now_top[:k])}
            level_before: Optional[Dict[float, int]] = None
            for price, (old, new, fall) in grp.items():
                # The change the trades netted here do not explain (they never
                # exceed the decrease the rows show, fall).
                change = (new - old) + used.get((side, price), 0.0)
                if abs(change) <= 1e-12:
                    continue
                if new == 0.0:
                    # The level is empty after the record.  It has no rank in the
                    # updated book: its level is the rank it had before the record
                    # (for a price that was absent before as well, added and
                    # consumed within the timestamp, the rank it would have had).
                    if level_before is None:
                        level_before = {p: i + 1 for i, (p, _) in enumerate(before_top[:k])}
                    level = level_before.get(price)
                    if level is None and old == 0.0:
                        if side == Side.BID:
                            level = 1 + sum(1 for p, _ in before_top[:k] if p > price)
                        else:
                            level = 1 + sum(1 for p, _ in before_top[:k] if p < price)
                        if level > k:
                            level = None
                else:
                    level = level_now.get(price)
                if level is None:
                    # beyond the k-th level
                    if not self.out_of_k:
                        continue
                    level = self.out_level

                if change < 0:
                    events.append(Event(EventType.CO, side, level, float(-change), float(price), ts))
                    if new == 0.0:
                        st["CO_emptied_top" if level <= k else "CO_emptied_out"] += 1
                elif (not self.fast_mode) and level != self.out_level and has_prev_spread \
                        and (prev_bid_price < price < prev_ask_price):
                    is_level = 1
                    if self.tick_size and self.tick_size > 0:
                        if side == Side.BID:
                            ticks_from_best = (price - prev_bid_price) / self.tick_size
                        else:
                            ticks_from_best = (prev_ask_price - price) / self.tick_size
                        is_level = max(1, int(round(ticks_from_best)))
                        if abs(ticks_from_best - round(ticks_from_best)) > 0.4:
                            st["is_off_grid"] += 1
                    events.append(Event(EventType.IS, side, is_level, float(change), float(price), ts))
                else:
                    events.append(Event(EventType.LO, side, level, float(change), float(price), ts))

        if events:
            events.sort(key=Event.sort_key)
            events_created += len(events)
            st["records"] += 1
            st["events"] += len(events)
            for e in events:
                if e.event_type == EventType.MO:
                    st["MO"] += 1
                else:
                    st[f"{e.event_type.value}_{'top' if e.level <= k else 'out'}"] += 1
            if stream_output:
                written_sets = self._write_event_record(stream_output, curr, events, jsonl_mode,
                                                        written_sets, write_interval)

        self._bk_prev = curr
        self._bk_last_ts = ts
        self._g_ts = None
        return written_sets, events_created

    def _finish_book(
        self,
        current_bids: Dict[float, float],
        current_asks: Dict[float, float],
        stream_output: Optional[TextIO],
        write_interval: int,
        jsonl_mode: bool,
        written_sets: int,
        events_created: int,
    ) -> Tuple[int, int]:
        """End of the file (rule set "book"): write the last timestamp, with
        every trade still waiting, and print the counters."""
        st = self.book_stats
        if self._g_ts is not None:
            written_sets, events_created = self._finalize_group_book(
                current_bids, current_asks, stream_output, write_interval, jsonl_mode,
                written_sets, events_created, final=True)
        st["trades_after_last_row"] = len(self._bk_trades) - self._bk_ti
        st["trades_in_file"] = len(self._bk_trades)
        if not self._bk_started:
            print("WARNING: the file holds no snapshot row, so the \"book\" rule set wrote nothing")
        print("BOOK_STATS " + json.dumps(st, sort_keys=True))
        return written_sets, events_created

    def construct_events_chunked(
        self,
        orderbook_file: str,
        trades_df: pd.DataFrame,
        chunksize: int = 10000,
        max_rows: Optional[int] = None,
        stream_output: Optional[TextIO] = None,
        write_interval: int = 1000,
        jsonl_mode: bool = True
    ) -> None:
        """
        CHUNKED VERSION for HPC - processes orderbook in chunks to prevent OOM.

        Args:
            orderbook_file: Path to orderbook CSV file
            trades_df: Trades dataframe (still loaded in memory - usually much smaller)
            chunksize: Number of rows to process at once
            max_rows: Limit total rows for testing
            stream_output: Optional file handle for streaming output
            write_interval: Flush to disk every N event sets
            jsonl_mode: If True, write JSONL format (recommended for HPC)
        """
        print(f"Processing orderbook in chunks of {chunksize} rows")
        if max_rows:
            print(f"Limiting to {max_rows} total rows for testing")

        # Parse trades (these are typically much smaller)
        trades_by_time = self.parse_trades_data(trades_df)

        # Detect tick if needed
        if self.tick_size is None:
            all_prices = list(trades_df['price'].values) if len(trades_df) > 0 else []
            self.tick_size = self.detect_tick_size(all_prices)
            print(f"Detected tick size: {self.tick_size}")

        # State that persists across chunks
        current_bids: Dict[float, float] = {}
        current_asks: Dict[float, float] = {}
        first_update = True
        prev_snapshot = None
        parse_cache = {}

        # Counters
        written_sets = 0
        events_created = 0
        skipped_identical = 0
        rows_processed = 0

        book_rules = self.rules == "book"
        if book_rules:
            self._book_begin(trades_by_time)

        # Process orderbook in chunks
        compression = 'gzip' if orderbook_file.endswith('.gz') else None

        chunk_iterator = pd.read_csv(
            orderbook_file,
            compression=compression,
            sep=';',
            chunksize=chunksize,
            nrows=max_rows  # This limits total rows if specified
        )

        for chunk_idx, chunk in enumerate(chunk_iterator):
            print(f"Processing chunk {chunk_idx + 1} ({len(chunk)} rows)...")

            # Process this chunk
            if book_rules:
                written_sets, events_created, rows_processed = self._process_chunk_book(
                    chunk=chunk,
                    current_bids=current_bids,
                    current_asks=current_asks,
                    parse_cache=parse_cache,
                    stream_output=stream_output,
                    write_interval=write_interval,
                    jsonl_mode=jsonl_mode,
                    written_sets=written_sets,
                    events_created=events_created,
                    rows_processed=rows_processed,
                )
                if max_rows and rows_processed >= max_rows:
                    print(f"Reached max_rows limit ({max_rows})")
                    break
                continue
            prev_snapshot, first_update, written_sets, events_created, skipped_identical, rows_processed = \
                self.process_orderbook_chunk(
                    chunk=chunk,
                    trades_by_time=trades_by_time,
                    current_bids=current_bids,
                    current_asks=current_asks,
                    prev_snapshot=prev_snapshot,
                    first_update=first_update,
                    parse_cache=parse_cache,
                    stream_output=stream_output,
                    write_interval=write_interval,
                    jsonl_mode=jsonl_mode,
                    written_sets=written_sets,
                    events_created=events_created,
                    skipped_identical=skipped_identical,
                    rows_processed=rows_processed
                )

            # Check if we've hit the max_rows limit
            if max_rows and rows_processed >= max_rows:
                print(f"Reached max_rows limit ({max_rows})")
                break

        if book_rules:
            written_sets, events_created = self._finish_book(
                current_bids, current_asks, stream_output, write_interval, jsonl_mode,
                written_sets, events_created)
            skipped_identical = self.book_stats["rows_merged"]

        # Close JSON if using legacy format
        if stream_output and not jsonl_mode:
            stream_output.write(f'\n], "metadata": {{"total_events": {events_created}, "skipped_identical": {skipped_identical}}}}}\n')

        if stream_output:
            stream_output.flush()
            print(f"Stream complete: {written_sets} event sets written")

        print("Finished constructing events:")
        print(f"  Total events created: {events_created}")
        print(f"  Total rows processed: {rows_processed}")
        if book_rules:
            print(f"  Rows merged into the record of their timestamp: {skipped_identical}")
        else:
            print(f"  Skipped identical timestamps: {skipped_identical}")


def process_data_files_chunked(
    orderbook_file: str,
    trades_file: str,
    k_levels: int = 10,
    chunksize: int = 10000,
    max_rows: Optional[int] = None,
    tick_size: Optional[float] = None,
    output_file: Optional[str] = None,
    jsonl_format: bool = True,
    out_of_k: bool = True,
    rules: str = "paper",
    attach_wait_ms: float = 10.0
) -> Dict[str, int]:
    """
    Process orderbook and trade files using chunked reading for HPC.

    Args:
        orderbook_file: Path to orderbook CSV file
        trades_file: Path to trades CSV file
        k_levels: Number of price levels to track
        chunksize: Number of orderbook rows to process at once
        max_rows: Optional limit on total rows to process (for testing)
        tick_size: Optional tick size (will be detected if None)
        output_file: Output file for streaming mode
        jsonl_format: If True, use JSONL format (recommended for HPC)
        out_of_k: If True (default), LO/CO beyond the k-th level are events with
            level k_levels + 1 (68-type vocabulary). False drops them (the
            construction of the 62-type datasets).
        rules: "paper" (default) or "book", see the module docstring.
        attach_wait_ms: rule set "book" only; how long a trade waits for the
            record that shows its decrease.

    Returns the counters of a "book" build (empty for "paper").
    """
    print(f"Processing files (chunked mode):")
    print(f"  Orderbook: {orderbook_file}")
    print(f"  Trades: {trades_file}")
    print(f"  Chunk size: {chunksize} rows")
    print(f"  Levels: k={k_levels}, out-of-k LO/CO events: {'kept (level ' + str(k_levels + 1) + ')' if out_of_k else 'dropped'}")
    if rules != "paper":
        print(f"  Rule set: {rules} (trades wait up to {attach_wait_ms} ms for their decrease)")
    format_type = "JSONL" if jsonl_format else "JSON"
    print(f"  Output: {output_file} (format: {format_type})")

    # Read trades data (typically much smaller than orderbook)
    print("Reading trades data...")
    trades_df = pd.read_csv(trades_file, compression='gzip' if trades_file.endswith('.gz') else None)
    print(f"  Loaded {len(trades_df)} trades")

    # Construct events with chunked processing
    print("Constructing events (chunked processing)...")
    constructor = EventConstructor(k_levels=k_levels, fast_mode=False, tick_size=tick_size,
                                   out_of_k=out_of_k, rules=rules, attach_wait_ms=attach_wait_ms)

    # Stream to file (gzip-compressed if the filename says so — uncompressed
    # event JSONL is ~9x the size of the gzipped raw input)
    os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
    # compresslevel=6: ~same ratio as the default 9 but markedly faster compress;
    # the decompressed JSONL bytes are identical regardless of level.
    _opener = (lambda p: gzip.open(p, 'wt', compresslevel=6)) if output_file.endswith('.gz') else (lambda p: open(p, 'w'))
    with _opener(output_file) as f:
        constructor.construct_events_chunked(
            orderbook_file=orderbook_file,
            trades_df=trades_df,
            chunksize=chunksize,
            max_rows=max_rows,
            stream_output=f,
            jsonl_mode=jsonl_format
        )

    print(f"Events streamed to: {output_file}")
    return dict(constructor.book_stats)


def test_chunked_processing():
    """Test chunked processing for HPC."""

    orderbook_file = '/Users/honglinfu/ucl/volume-set-mtpp/data/orderbook/gmni/spot/ethusdt/full_order_book_gmni_spot_ethusdt_2026-01-02.csv.gz'
    trades_file = '/Users/honglinfu/ucl/volume-set-mtpp/data/trades/gmni/spot/ethusdt/trades_gmni_spot_ethusdt_2026-01-02.csv.gz'

    print("=" * 70)
    print("TESTING CHUNKED EVENT CONSTRUCTION FOR HPC")
    print("=" * 70)

    # Test with small chunks to verify chunking works
    print("\n1. Small chunk test (1000 rows per chunk, 5000 total):")
    output_file = '/Users/honglinfu/ucl/volume-set-mtpp/test_events_chunked.jsonl'

    process_data_files_chunked(
        orderbook_file=orderbook_file,
        trades_file=trades_file,
        k_levels=10,
        chunksize=1000,  # Small chunks for testing
        max_rows=5000,    # Limit total for test
        output_file=output_file,
        jsonl_format=True
    )

    # Verify output
    if os.path.exists(output_file):
        with open(output_file, 'r') as f:
            lines = f.readlines()
            print(f"\nJSONL file has {len(lines)} event sets")
            if lines:
                first_line = json.loads(lines[0])
                print(f"First event set: timestamp={first_line['timestamp']}, "
                      f"events={first_line['event_count']}")
                last_line = json.loads(lines[-1])
                print(f"Last event set: timestamp={last_line['timestamp']}, "
                      f"events={last_line['event_count']}")

    print("\n" + "=" * 70)
    print("✅ Chunked processing test completed successfully!")
    print("This approach prevents OOM on HPC by processing orderbook in chunks")
    print("=" * 70)


if __name__ == "__main__":
    test_chunked_processing()