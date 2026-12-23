"""
Training script for Volume-Set MTPP model on BFNX data.
Supports both Mac (CPU/MPS) and CUDA devices.
"""

import os
import sys
import json
import math
import argparse
import time
import csv
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np

# Make tensorboard optional
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    print("Warning: Tensorboard not available. Install with: pip install tensorboard")
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

from volume_set_mtpp.models.volume_set_mtpp import VolumeSetMTPP, create_volume_set_mtpp
from volume_set_mtpp.training.data_loader import (
    create_bfnx_dataloaders, ZoneStreamLoader, scored_type_fraction, scored_type_counts)


def get_device(device_type: str = 'auto') -> torch.device:
    """
    Get the appropriate device for training.

    Args:
        device_type: 'auto', 'cuda', 'mps', or 'cpu'

    Returns:
        torch.device object
    """
    if device_type == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"Using CUDA device: {torch.cuda.get_device_name()}")
        elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
            device = torch.device('mps')
            print("Using Apple Metal Performance Shaders (MPS)")
        else:
            device = torch.device('cpu')
            print("Using CPU")
    else:
        device = torch.device(device_type)
        print(f"Using specified device: {device_type}")

    return device


def create_model(num_channels: int, config: dict, device: torch.device) -> VolumeSetMTPP:
    """
    Create Volume-Set MTPP model.

    Args:
        num_channels: Number of event types
        config: Model configuration
        device: Device to place model on

    Returns:
        VolumeSetMTPP instance
    """
    # Use the factory function from volume_set_mtpp module
    model = create_volume_set_mtpp(
        num_channels=num_channels,
        config=config,
        device=device,
        use_volume=config.get('use_volume', True),
        intensity_type=config.get('intensity_type', 'dynamic')
    )

    return model


def compute_loss(model, batch, device):
    """
    Compute negative log-likelihood loss for a batch.

    Args:
        model: VolumeSetMTPP instance
        batch: Dictionary containing batch data
        device: Device to run on

    Returns:
        loss tensor
    """
    # Use the model's built-in compute_loss method
    loss, metrics = model.compute_loss(batch, device)
    return loss


def train_epoch(model, train_loader, optimizer, device, epoch, writer=None, loss_writer=None):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")

    for batch_idx, batch in enumerate(pbar):
        optimizer.zero_grad()

        # STRICT: any batch failure or non-finite value aborts the run with a
        # nonzero exit -- a silently skipped batch or a truncated epoch must
        # never masquerade as a successful training run.
        loss = compute_loss(model, batch, device)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch} batch {batch_idx}: {loss.item()}")

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad norm at epoch {epoch} batch {batch_idx}: {grad_norm}")
        optimizer.step()
        _pr = getattr(model, '_lgm_project_rho', 0.0)
        if _pr > 0 and hasattr(model.decoder, 'project_subcritical'):
            model.decoder.project_subcritical(_pr)
        # matrix analogue: hard-project the K x K routing so rho(T) <= rho_max.
        # Applied AFTER the optimizer step, exactly like project_subcritical.
        _rm = getattr(model, '_pct_rho_max', 0.0)
        if _rm > 0 and hasattr(model.decoder, 'project_spectral'):
            model.decoder.project_spectral(_rm)

        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})

        global_step = epoch * len(train_loader) + batch_idx
        if writer:
            writer.add_scalar('Train/Loss', loss.item(), global_step)
        if loss_writer:
            loss_writer.writerow({'split': 'train', 'epoch': epoch, 'batch': batch_idx, 'global_step': global_step, 'loss': float(loss.item())})

    avg_loss = total_loss / len(train_loader)
    return avg_loss


def train_epoch_tbptt(model, train_loader, optimizer, device, epoch, writer=None, loss_writer=None):
    """One epoch of TBPTT training: batches arrive in stream order (lane
    batching, StatefulBFNXLoader) and the decoder state is CARRIED across
    batches -- detached, so gradients truncate at window boundaries while the
    state values flow from the start of each lane's stream. Lanes flagged in
    reset_mask (lane start / zone boundary) restart from the decoder's learned
    init_state instead of a mid-stream carried state."""
    model.train()
    dec = model.decoder
    L, H = dec.num_layers, dec.recurrent_hidden_size
    init = dec.init_state.detach()                        # [L, H] learned cold-start state
    # decoders with extra recurrent state after the layer states (the
    # interference channel's [Z | D]) carry it too; it cold-starts at zero.
    E = int(getattr(dec, 'carry_extra_dim', 0))
    carried = None                                        # [B, L, H]
    total_loss = 0.0
    n_batches = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train TBPTT]", total=len(train_loader))

    for batch_idx, batch in enumerate(pbar):
        reset = batch.pop("reset_mask").to(device)
        b = int(reset.shape[0])
        if E > 0:
            init_row = torch.cat([init.reshape(-1), init.new_zeros(E)]).to(device)     # [L*H + E]
            if carried is None:
                carried = init_row.unsqueeze(0).expand(b, -1).clone()
            old = carried.clone()
            old[reset] = init_row
        elif getattr(dec, 'is_lgm', False):
            # ground resets to its STATIONARY MEAN, not zero (recomputed per
            # batch: the learned decays drift during training)
            init_row = torch.cat([init.reshape(-1),
                                  dec.stationary_ground().to(init.dtype)]).to(device)  # [L*H + M]
            if carried is None:
                carried = init_row.unsqueeze(0).expand(b, -1).clone()
            old = carried.clone()
            old[reset] = init_row
        else:
            if carried is None:
                carried = init.unsqueeze(0).expand(b, -1, -1).clone().to(device)
            old = carried.clone()
            old[reset] = init.to(device)
        loss, _ = model.compute_loss(batch, device, old_states=old)

        # STRICT: non-finite values abort with nonzero exit (see train_epoch).
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch} batch {batch_idx}: {loss.item()}")
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad norm at epoch {epoch} batch {batch_idx}: {grad_norm}")
        optimizer.step()
        _pr = getattr(model, '_lgm_project_rho', 0.0)
        if _pr > 0 and hasattr(model.decoder, 'project_subcritical'):
            model.decoder.project_subcritical(_pr)
        # matrix analogue: hard-project the K x K routing so rho(T) <= rho_max.
        # Applied AFTER the optimizer step, exactly like project_subcritical.
        _rm = getattr(model, '_pct_rho_max', 0.0)
        if _rm > 0 and hasattr(model.decoder, 'project_spectral'):
            model.decoder.project_spectral(_rm)

        # hand-off: packed [B, D*] -> layer states [B, L, H] (held anchors are
        # recomputed by the next window's event pass; see ARCHITECTURE.md).
        # LGM additionally carries its M ground accumulators: [B, L*H + M].
        packed = model._last_final_state
        if E > 0:
            # mimic6_v4: the stored emitters follow the learned gain, so the width may have changed
            E = int(getattr(dec, 'carry_extra_dim', E))
            carried = torch.cat([packed[:, :L * H], packed[:, -E:]], dim=1)
        elif getattr(dec, 'is_lgm', False):
            carried = torch.cat([packed[:, :L * H], packed[:, -dec.M:]], dim=1)
        else:
            carried = packed[:, :L * H].reshape(b, L, H)

        total_loss += loss.item()
        n_batches += 1
        pbar.set_postfix({'loss': loss.item()})
        global_step = epoch * len(train_loader) + batch_idx
        if writer:
            writer.add_scalar('Train/Loss', loss.item(), global_step)
        if loss_writer:
            loss_writer.writerow({'split': 'train', 'epoch': epoch, 'batch': batch_idx, 'global_step': global_step, 'loss': float(loss.item())})

    return total_loss / max(n_batches, 1)


def evaluate(model, val_loader, device, epoch, writer=None, loss_writer=None):
    """Evaluate model on validation set"""
    model.eval()
    total_loss = 0

    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")
        for batch_idx, batch in enumerate(pbar):
            # STRICT: validation failures abort too -- a val loss averaged over
            # a silently reduced batch set corrupts model selection.
            loss = compute_loss(model, batch, device)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite val loss at epoch {epoch} batch {batch_idx}")
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            if loss_writer:
                loss_writer.writerow({'split': 'val_batch', 'epoch': epoch, 'batch': batch_idx, 'global_step': epoch * len(val_loader) + batch_idx, 'loss': float(loss.item())})

    avg_loss = total_loss / len(val_loader)

    if writer:
        writer.add_scalar('Val/Loss', avg_loss, epoch)

    return avg_loss


def evaluate_stateful(model, stream_loader, device, epoch, writer=None, loss_writer=None, tag='Val'):
    """Validation with CARRIED state: one lane per split zone, walked in
    stream order, so the only cold starts are the zone beginnings.

    Cold-starting every ~25 s window (the plain `evaluate`) never lets state
    with a memory of tens or hundreds of seconds fill, so it scores a
    different model from the one that is simulated and biases checkpoint
    selection against slow memory.  Returns the mean per-window loss (same
    quantity as the TBPTT training loss).  For the interference decoder it
    also prints the channel diagnostics on this split.
    """
    model.eval()
    dec = model.decoder
    if getattr(dec, 'is_lgm', False) or not hasattr(dec, 'init_state'):
        raise SystemExit('--stateful-val supports the S2P2 / SS2P2 family only')
    L, H = dec.num_layers, dec.recurrent_hidden_size
    E = int(getattr(dec, 'carry_extra_dim', 0))
    init = dec.init_state.detach().reshape(-1)
    init_row = torch.cat([init, init.new_zeros(E)]).to(device)            # [L*H + E]
    carried = init_row.unsqueeze(0).repeat(len(stream_loader.lanes), 1)   # one row per zone
    collect = hasattr(dec, 'reset_stats')
    if collect:
        dec.reset_stats()
        dec.collect_stats = True
    total, n_win = 0.0, 0
    try:
        with torch.no_grad():
            for batch_idx, batch in enumerate(stream_loader):
                lanes = batch.pop('lane_ids').to(device)
                reset = batch.pop('reset_mask').to(device)
                old = carried[lanes].clone()
                old[reset] = init_row
                loss, _ = model.compute_loss(
                    batch, device, old_states=(old if E > 0 else old.reshape(-1, L, H)))
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite {tag} loss at epoch {epoch} batch {batch_idx}")
                packed = model._last_final_state
                carried[lanes] = (torch.cat([packed[:, :L * H], packed[:, -E:]], dim=1)
                                  if E > 0 else packed[:, :L * H])
                if collect:
                    dec.accumulate_head_stats(model._last_event_states)
                total += float(loss.item()) * int(lanes.numel())
                n_win += int(lanes.numel())
                if loss_writer:
                    loss_writer.writerow({'split': f'{tag.lower()}_batch', 'epoch': epoch, 'batch': batch_idx,
                                          'global_step': epoch * len(stream_loader) + batch_idx,
                                          'loss': float(loss.item())})
    finally:
        if collect:
            dec.collect_stats = False
    avg_loss = total / max(n_win, 1)
    if writer:
        writer.add_scalar(f'{tag}/Loss', avg_loss, epoch)
    if collect:
        print(f"CHANNEL[{tag} epoch {epoch}] " + json.dumps(_round_floats(dec.stats_summary())), flush=True)
    return avg_loss


def _round_floats(obj, nd=5):
    if isinstance(obj, float):
        return float(f"{obj:.{nd}g}")
    if isinstance(obj, dict):
        return {k: _round_floats(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_floats(v, nd) for v in obj]
    return obj


# Arguments whose default depends on the decoder; the parser leaves them at None.
INTF_DEFAULTS = {'compensator': 'quadrature', 'count_untyped': True, 'ss2p2_wnorm_cap': 14.0}
BASE_DEFAULTS = {'compensator': 'endpoint', 'count_untyped': False, 'ss2p2_wnorm_cap': 6.0}
# mimic2: the compensator is the decoder's closed form; the cap argument is unused.
MIMIC2_DEFAULTS = {'compensator': 'closed', 'count_untyped': True, 'ss2p2_wnorm_cap': 6.0}
# mimic4 (the user's name, 2026-12-05): one emitter and one detector per event type
# (mimic4_decoder.py).  A decoder of its own: decoder_type = model_name = 'mimic4'.  Like
# mimic2 its compensator is a closed form and every arrival is scored.
# mimic6 (the user's name, 2026-12-14): colour = type, one light of 68 colours behind a prism
# (mimic6_decoder.py).  A decoder of its own: decoder_type = model_name = 'mimic6'; closed-form
# compensator, every arrival scored.
# mimic6_exact (the user's name, 2026-12-16): mimic6 as a whole number of emitters that each
# keep their own state; an arrival is the click of one of them (mimic6_exact_decoder.py).  A
# decoder of its own: decoder_type = model_name = 'mimic6_exact'; closed-form compensator, every
# arrival scored.  It reads the --mimic6-* options (the click cannot be switched off).
# mimic6_v4 (the user's name, 2026-12-17): mimic6_exact with the kick as a drive pulse (a
# rotation, the one operation a controller can apply), several paths of clicked emitters in
# the streaming evaluator, and a LEARNED number of emitters: the gain s of mimic6 is a
# parameter again, round(s) emitters are stored and each carries the weight s / round(s)
# (mimic6_v4_decoder.py).  decoder_type = model_name = 'mimic6_v4'.
DECODER_DEFAULTS = {'ss2p2i': INTF_DEFAULTS, 'mimic2': MIMIC2_DEFAULTS, 'mimic4': MIMIC2_DEFAULTS,
                    'mimic6': MIMIC2_DEFAULTS, 'mimic6_exact': MIMIC2_DEFAULTS, 'mimic6_v4': MIMIC2_DEFAULTS}
ENSEMBLE_DECODERS = ('mimic6_exact', 'mimic6_v4')      # one state per emitter (mimic6_exact_decoder.py)
# mimic3 (the user's name, 2026-12-03): the mimic2 decoder with centred jumps in every mode
# (M6c), the reference amplitude in the type rates (M3h) and the state after a click of
# homodyne counting (M6h).  It is a name for one setting of that decoder: the configuration
# stores decoder_type = 'mimic2' with the options on, and model_name = 'mimic3', so every
# script that loads a checkpoint works unchanged.
# mimic5 (the user's name, 2026-12-11): mimic3 with the sorter tied to the two sides of the
# book (S1-S4 of mimic2_decoder.py): every mode even or odd under the exchange of bid and ask,
# an even and an odd mode per memory (twice the modes), one reference amplitude per bid / ask
# pair.  Stored as decoder_type = 'mimic2' with the options on, mimic2_sorter = 'sides' and
# model_name = 'mimic5'.
MODEL_ALIASES = {'mimic3': ('mimic2', {'mimic2_bg_centre': True, 'mimic2_reference': True}),
                 'mimic5': ('mimic2', {'mimic2_bg_centre': True, 'mimic2_reference': True,
                                       'mimic2_sorter': 'sides'})}


def resolve_model_name(args):
    """Resolve a model name given as --decoder-type (mimic3, mimic5) to its decoder and
    options, and set args.model_name.  mimic2 with the three options of mimic3 on is named
    mimic3 as well, and mimic5 when the sorter is 'sides' too.  Calling it again changes
    nothing."""
    name = args.decoder_type
    if name in MODEL_ALIASES:
        if getattr(args, 'mimic2_no_backaction', False):
            raise SystemExit(f'--decoder-type {name} applies the click (M6h); '
                             '--mimic2-no-backaction contradicts it')
        if name == 'mimic3' and getattr(args, 'mimic2_sorter', 'free') == 'sides':
            raise SystemExit("--decoder-type mimic3 has the free sorter; with --mimic2-sorter sides "
                             "the model is mimic5 (--decoder-type mimic5)")
        args.decoder_type, options = MODEL_ALIASES[name]
        for key, value in options.items():
            setattr(args, key, value)
    sides = getattr(args, 'mimic2_sorter', 'free') == 'sides'
    if args.decoder_type == 'mimic2' and sides and not getattr(args, 'mimic2_reference', False):
        raise SystemExit('--mimic2-sorter sides needs --mimic2-reference: a bid / ask pair of '
                         'detectors shares one reference amplitude')
    if (args.decoder_type == 'mimic2' and getattr(args, 'mimic2_bg_centre', False)
            and getattr(args, 'mimic2_reference', False)
            and not getattr(args, 'mimic2_no_backaction', False)):
        name = 'mimic5' if sides else 'mimic3'
    args.model_name = name
    return name


def resolve_decoder_defaults(args):
    """Fill the arguments whose default depends on the decoder.

    --decoder-type ss2p2i takes the likelihood and the cap of the interference
    method: per-gap quadrature compensator, log lambda summed over every
    arrival (typed or not), z_max = 14.  Every other decoder keeps the endpoint
    rule, typed arrivals only and cap 6.0.  A value given on the command line
    is kept.  With --mc-compensator the per-gap rule is not switched on (the
    two cannot be combined).

    Returns the names of the arguments that were filled.
    """
    resolve_model_name(args)      # mimic3, mimic5 -> the mimic2 decoder with their options
    # mimic2: its closed-form compensator and every arrival
    table = dict(DECODER_DEFAULTS.get(args.decoder_type, BASE_DEFAULTS))
    if getattr(args, 'mc_compensator', False):
        table['compensator'] = 'endpoint'
    filled = []
    for name, value in table.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)
            filled.append(name)
    return filled


def build_parser():
    parser = argparse.ArgumentParser(description='Train Volume-Set MTPP on BFNX data')

    # Data arguments
    parser.add_argument('--data-dir', type=str, default='data/events/bfnx',
                        help='Directory containing BFNX event files')
    parser.add_argument('--max-files', type=int, default=None,
                        help='Maximum number of files to load (for testing)')
    parser.add_argument('--cache-dir', type=str, default=None,
                        help='Directory for tensorized BFNX cache; default is DATA_DIR/.tensor_cache')
    parser.add_argument('--rebuild-cache', action='store_true',
                        help='Force rebuild of tensorized BFNX cache from JSONL')
    parser.add_argument('--split-mode', choices=['intraday', 'day'], default='intraday',
                        help='intraday = every file cut 70/15/15 (original protocol); '
                             'day = whole files (UTC days) per split in chronological order')
    parser.add_argument('--split-days', type=str, default='',
                        help="for --split-mode day: 'n_train,n_val,n_test' whole days, e.g. 31,7,7; "
                             'must add up to the number of files selected')
    parser.add_argument('--event-schema', type=int, choices=[62, 68], default=None,
                        help='event vocabulary: 68 = top-10 types plus LO/CO/IS out-of-K per side '
                             '(needs events built with out-of-K LO/CO); 62 = top-10 types only. '
                             'Default: $BFNX_EVENT_SCHEMA, else 68')

    # Model arguments
    parser.add_argument('--channel-emb-size', type=int, default=64,
                        help='Channel embedding size')
    parser.add_argument('--time-emb-size', type=int, default=128,
                        help='Time embedding size (must equal recurrent hidden size for HawkesDecoder)')
    parser.add_argument('--recurrent-hidden', type=int, default=128,
                        help='Recurrent hidden size')
    parser.add_argument('--dominating-rate', type=float, default=100.0,
                        help='Dominating rate for thinning algorithm')
    parser.add_argument('--time-loss-weight', type=float, default=1.0,
                        help='Weight for ground time negative log-likelihood')
    parser.add_argument('--set-loss-weight', type=float, default=1.0,
                        help='Weight for Bernoulli event-set negative log-likelihood')
    parser.add_argument('--lob-state-input', action='store_true',
                        help='condition heads on continuous LOB book features from the data')
    parser.add_argument('--volume-head', action='store_true',
                        help='enable the explicit per-channel log-volume prediction head')
    parser.add_argument('--no-volume-input-scaling', action='store_true',
                        help='Disable the legacy volume-intensity input scaling '
                             '(sets config use_volume=False instead of the hardcoded True)')
    parser.add_argument('--volume-loss-weight', type=float, default=1.0,
                        help='weight of the log-volume NLL term when --volume-head is set')
    parser.add_argument('--volume-head-detach', action='store_true',
                        help='stop-gradient between the volume head and the recurrent state: '
                             'volumes are predicted but their loss cannot reshape the dynamics')
    parser.add_argument('--subcritical-weight', type=float, default=0.0,
                        help='>0 enables the Hawkes-subcriticality penalty on the s2p2 decoder')
    parser.add_argument('--subcritical-rho-max', type=float, default=0.0,
                        help='threshold on the decoder branching proxy for the subcriticality penalty')
    parser.add_argument('--intensity-link', choices=['softplus', 'sigmoid'], default='softplus',
                        help='sigmoid = bounded intensity lambda_max*sigma(z): smooth rate '
                             'saturation with a global subcriticality bound')
    parser.add_argument('--lambda-max', type=float, default=0.0,
                        help='intensity ceiling (events/s) for --intensity-link sigmoid')
    parser.add_argument('--mark-head', choices=['bernoulli', 'categorical'], default='bernoulli',
                        help='categorical = single-mark softmax for event-driven data (drops the set condition)')
    parser.add_argument('--mc-compensator', action='store_true',
                        help='unbiased Monte-Carlo compensator (uniform samples over the window, '
                             'Mei & Eisner style) instead of the biased endpoint rule lambda(t_i^-)*dt_i')
    parser.add_argument('--mc-samples', type=int, default=32,
                        help='MC sample count per sequence for --mc-compensator')
    parser.add_argument('--potential-head', action='store_true',
                        help='2-D (activity, imbalance) potential-flow feedback head: '
                             'local-supercritical/global-stable bursts, momentum mean-reversion, asymmetry')
    parser.add_argument('--trust-region-cap', action='store_true',
                        help='radial cap on the readout state: identity inside the trained '
                             'envelope, clipped outside (closed-loop saturation)')
    parser.add_argument('--trust-region-k', type=float, default=1.0,
                        help='cap radius multiplier on the tracked envelope')
    parser.add_argument('--subcritical-closed', action='store_true',
                        help='exact closed-form branching ratio on the s2p2 query path '
                             '(top-layer kick x readout / decay); gauge-free, no quadrature')
    parser.add_argument('--subcritical-empirical', action='store_true',
                        help='measure the branching ratio on the intensity function (impulse response) '
                             'instead of weight norms; immune to reparameterization gaming')
    parser.add_argument('--subcritical-horizon', type=float, default=20.0,
                        help='integration horizon (s) for the empirical branching ratio')
    parser.add_argument('--subcritical-nseq', type=int, default=4,
                        help='batch subsample size for the empirical branching ratio')
    parser.add_argument('--subcritical-detach', action='store_true',
                        help='representation-safe penalty: trunk states detached, hinge tunes only the intensity head')
    parser.add_argument('--threes-weight', type=float, default=0.0,
                        help='weight of the 3S/PIT level-calibration term (compensator moments -> Exp(1))')
    parser.add_argument('--set-loss-reduction', choices=['sum', 'mean-labels'], default='sum',
                        help='sum = paper Bernoulli likelihood; mean-labels = average BCE over labels for balancing')
    parser.add_argument('--tbptt', action='store_true',
                        help='Stateful (TBPTT) training: batches walk the stream in order and the '
                             'decoder state is carried across windows (detached at boundaries). '
                             'Forces stride = seq-length; S2P2-family decoders only.')
    parser.add_argument('--pct-tower-dim', type=int, default=8,
                        help='PCT-S2P2 per-tower residual stream dim H')
    parser.add_argument('--pct-state-dim', type=int, default=8,
                        help='PCT-S2P2 complex state per (layer, tower) P')
    parser.add_argument('--pct-layers', type=int, default=2,
                        help='PCT-S2P2 layers L (>=2; mixing is BETWEEN layers)')
    parser.add_argument('--pct-impulse-mode', choices=['all', 'own', 'matrix'], default='all',
                        help="'all': every event jumps every tower (mutual excitation); "
                             "'own': tower k sees only type-k impulses (mixer-only cross-talk)")
    parser.add_argument('--pct-per-tower-head', action='store_true',
                        help='each tower gets its OWN SS2P2 decoupled head (mex-s2p2)')
    parser.add_argument('--pct-rho-max', type=float, default=0.0,
                        help='hard-project the K x K routing to rho(T) <= this (0 = off)')
    parser.add_argument('--pct-spectral-weight', type=float, default=0.0,
                        help='weight on the differentiable relu(sigma_max(T) - rho_max)^2 penalty')
    parser.add_argument('--pct-c-max', type=float, default=2.0,
                        help='ceiling on the per-source impulse budget c_j')
    parser.add_argument('--pct-c-init', type=float, default=1.0,
                        help='initial c_j (set from measured net offspring)')
    parser.add_argument('--pct-no-trans-normalize', action='store_true',
                        help='disable column-L1 normalisation of T')
    parser.add_argument('--pct-rate-cap', type=float, default=6.0,
                        help='PCT-S2P2 z-ceiling c; lambda_k <= s_k*softplus(c)')
    parser.add_argument('--pct-block-diag-mixers', action='store_true',
                        help='mask mixers to their K diagonal HxH blocks (independent-tower baseline)')
    parser.add_argument('--ptp-dim', type=int, default=8,
                        help='Per-type latent dim d for the per-type s2p2 baseline (pct-lstm)')
    parser.add_argument('--target-rate', type=float, default=1.8, dest='target_rate',
                        help='Target mean event rate (events/s); initializes the SS2P2 rate-head '
                             'scale. -1 = measure it from the TRAIN split only (no val/test '
                             'leakage into the initialization)')
    parser.add_argument('--lgm-project-rho', type=float, default=0.0,
                        help='If >0, hard-project the LGM ground branching ratio n to this '
                             'value after every optimizer step (certificate; Fano dial)')
    parser.add_argument('--disp-loss-weight', type=float, default=0.0,
                        help='Weight of the dispersion-matching auxiliary loss: match model-implied '
                             'Fano (1 + Var(Lam)/E[Lam] over lin-log buckets) to the batch-empirical '
                             'Fano, teacher-forced (ss2p2-disp arm)')
    parser.add_argument('--disp-scales', type=str, default='0.5,2,8',
                        help='Comma-separated bucket widths (s) for the dispersion-matching loss')
    parser.add_argument('--ss2p2-freeze-spectrum', action='store_true',
                        help='Freeze the S2P2 base decay spectrum at its log-spaced init '
                             '([0.02s, 60s] timescales); only the mixing/readout weights train')
    parser.add_argument('--lgm-timescales', type=int, default=4,
                        help='Number of ground kernel timescales (M != 4 -> log-spaced 100..0.02/s bank)')
    parser.add_argument('--lgm-gate-max', type=float, default=0.0,
                        help='TL-SSM: bounded mean-one gate g(u) on the ground (0 = off); '
                             'the time likelihood then trains the backbone through g')
    parser.add_argument('--lgm-ground-file', type=str, default='',
                        help='JSON from kirchner_fit_lgm.py: initialize the ground (a, betas) from it')
    parser.add_argument('--lgm-freeze-ground', action='store_true',
                        help='Freeze the ground kernel parameters (a_raw, log_delta_g)')
    parser.add_argument('--lgm-typed-kicks', action='store_true',
                        help='Per-channel ground kick weights w_k (Konark-style typed excitation); '
                             'n = E[w] sum a/beta under the running mark frequencies')
    parser.add_argument('--intf-mode', choices=['full', 'self'], default='full',
                        help='--decoder-type ss2p2i: full = the rate reads ||Z||^2 (self + cross '
                             'terms); self = the twin, self terms only (sum_r D_r)')
    parser.add_argument('--intf-memories', type=str, default='2,20,200',
                        help='--decoder-type ss2p2i: channel memories 1/omega_r in seconds (fixed)')
    parser.add_argument('--intf-q0', type=float, default=0.06,
                        help='--decoder-type ss2p2i: starting size E[q] of the channel (Eq. 12)')
    parser.add_argument('--compensator', choices=['endpoint', 'quadrature', 'closed'], default=None,
                        help='endpoint = lambda(t_i^-) * dt_i (original); quadrature = per-gap '
                             'Gauss-Legendre on log-spaced nodes (SS2P2 family); closed = the '
                             'closed form of mimic2 (the only choice for it). '
                             'Default: quadrature for ss2p2i, closed for mimic2, endpoint otherwise')
    parser.add_argument('--mimic2-memories', type=str, default='1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1,10,100',
                        help='--decoder-type mimic2: memories 1/omega of the channel modes, seconds (fixed)')
    parser.add_argument('--mimic2-bg-memories', type=str, default='',
                        help='--decoder-type mimic2: memories of the background modes; empty = the '
                             'channel memories')
    parser.add_argument('--mimic2-branch-channel', type=float, default=0.1,
                        help='--decoder-type mimic2: starting branching ratio of the channel jumps')
    parser.add_argument('--mimic2-branch-background', type=float, default=0.3,
                        help='--decoder-type mimic2: starting branching ratio of the background kicks')
    parser.add_argument('--mimic2-fill', type=float, default=0.1,
                        help='--decoder-type mimic2: starting share of the gain that the stored '
                             'arrivals take (sets the initial gain)')
    parser.add_argument('--mimic2-bg-centre', action='store_true',
                        help='--decoder-type mimic2: centred background kicks (M6c), '
                             '(c_e - cbar) * V g(t-) with mean zero given the past, in place of V g(t+)')
    parser.add_argument('--mimic2-reference', action='store_true',
                        help='--decoder-type mimic2: reference amplitude in the type rates (M3h), '
                             'rate_e = s[((l_e.psi)^2 + 2 beta_e l_e.psi)/(1+|psi|^2) + beta_e^2] with '
                             'sum_e beta_e l_e = 0; the dark counts are then beta_e^2.  Since 2026-12-03 '
                             'this also switches on the state after a click of homodyne counting (M6h), '
                             'psi <- psi / (1 + l_e.psi / beta_e) before the jump')
    parser.add_argument('--mimic2-no-backaction', action='store_true',
                        help='--decoder-type mimic2 --mimic2-reference: leave the field in place at an '
                             'arrival and add the jump only (the rule before M6h), for comparisons')
    parser.add_argument('--mimic2-sorter', choices=['free', 'sides'], default='free',
                        help='--decoder-type mimic2 --mimic2-reference: free = a free orthonormal frame Q '
                             '[K, n] (mimic2, mimic3); sides = the frame tied to the two sides of the '
                             'book (mimic5): every mode even or odd under the exchange of bid and ask, '
                             'an even and an odd mode per memory given (twice the modes), one reference '
                             'amplitude per bid / ask pair')
    parser.add_argument('--mimic4-memory-range', type=str, default='1e-6,100',
                        help='--decoder-type mimic4: smallest and largest memory of an emitter, seconds '
                             '(each emitter learns its own memory inside this range)')
    parser.add_argument('--mimic4-memory-start', type=float, default=0.0,
                        help='--decoder-type mimic4: memory every emitter starts from, seconds; 0 (default) = '
                             'the mean time between two arrivals of its type on the training split')
    parser.add_argument('--mimic4-branch-table', type=float, default=0.1,
                        help='--decoder-type mimic4: starting branching ratio of the kicks of the table a')
    parser.add_argument('--mimic4-branch-network', type=float, default=0.3,
                        help='--decoder-type mimic4: starting branching ratio of the kicks sized by the backbone')
    parser.add_argument('--mimic4-time-quantum', type=float, default=1e-6,
                        help='--decoder-type mimic4: clock tick of the feed in seconds; observed gaps '
                             'are rounded to it (0 = off)')
    parser.add_argument('--mimic2-time-quantum', type=float, default=1e-6,
                        help='--decoder-type mimic2: clock tick of the feed in seconds; observed gaps '
                             'are rounded to it (0 = off)')
    parser.add_argument('--mimic6-memories', type=str, default='1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1,10,100',
                        help='--decoder-type mimic6: the memories every colour has, seconds (fixed; the '
                             'nine of mimic3 by default).  One value = one memory per colour')
    parser.add_argument('--mimic6-branch-table', type=float, default=0.1,
                        help='--decoder-type mimic6: starting branching ratio of the kicks of the table a')
    parser.add_argument('--mimic6-branch-network', type=float, default=0.3,
                        help='--decoder-type mimic6: starting branching ratio of the kicks sized by the backbone')
    parser.add_argument('--mimic6-fill', type=float, default=0.1,
                        help='--decoder-type mimic6: starting share of the gain that the stored arrivals '
                             'take (sets the initial gain, as --mimic2-fill)')
    parser.add_argument('--mimic6-no-click', action='store_true',
                        help='--decoder-type mimic6: leave the field in place at an arrival and add the '
                             'kicks only (no state after a click, rule C6), for comparisons')
    parser.add_argument('--mimic6-time-quantum', type=float, default=1e-6,
                        help='--decoder-type mimic6: clock tick of the feed in seconds; observed gaps '
                             'are rounded to it (0 = off)')
    parser.add_argument('--mimic6-emitters', type=int, default=0,
                        help='--decoder-type mimic6_v4: where the learned gain starts.  '
                             '--decoder-type mimic6_exact: the number of emitters (fixed, not learned). '
                             '0 = the starting gain of mimic6 for this data (--mimic6-fill), rounded')
    parser.add_argument('--mimic6-ens-double', action='store_true',
                        help='--decoder-type mimic6_exact: keep the amplitudes of the emitters in float64 '
                             '(default float32; the rates and compensators are float64 either way)')
    parser.add_argument('--mimic6-ckpt', type=int, default=32,
                        help='--decoder-type mimic6_exact: arrivals between two saved states of the backward '
                             'sweep (memory against recomputation; the result does not depend on it)')
    parser.add_argument('--mimic6-state-gb', type=float, default=6.0,
                        help='--decoder-type mimic6_exact: memory in GB that the saved states of the lanes '
                             'swept together may take (fewer lanes at a time when they would not fit)')
    parser.add_argument('--mimic6-gain-cap', type=float, default=4.0,
                        help='--decoder-type mimic6_v4: the learned gain s sets the number of stored emitters, '
                             'round(s); this is the largest count as a multiple of the starting count (memory '
                             'and time grow with the count).  Beyond it the gain keeps moving and a stored '
                             'emitter carries a weight above 1.')
    parser.add_argument('--mimic6-paths', type=int, default=8,
                        help='--decoder-type mimic6_v4: paths of clicked emitters the streaming evaluator '
                             'follows side by side (a particle filter; training follows one path)')
    parser.add_argument('--quad-nodes', type=int, default=8,
                        help='quadrature nodes per gap in training')
    parser.add_argument('--quad-nodes-eval', type=int, default=32,
                        help='quadrature nodes per gap in evaluation (model.eval())')
    parser.add_argument('--consistent-query', action='store_true',
                        help='S2P2 family: between events, drive upper layers with the fresh lower '
                             'output (the event-time semantics) instead of the hold from the last '
                             'event. Always on for ss2p2i.')
    parser.add_argument('--stateful-val', action='store_true',
                        help='validate and test with carried state: one lane per split zone, cold '
                             'starts only at zone beginnings (needs --tbptt windows, stride = seq)')
    parser.add_argument('--count-untyped', dest='count_untyped', action='store_true', default=None,
                        help='sum log lambda over every arrival, including records with no in-'
                             'vocabulary event. Default: on for ss2p2i, off otherwise')
    parser.add_argument('--no-count-untyped', dest='count_untyped', action='store_false', default=None,
                        help='sum log lambda over typed arrivals only')
    parser.add_argument('--decoder-type',
                        choices=['hawkes', 'rmtpp', 's2p2', 'ss2p2', 'ss2p2i', 'mimic2', 'mimic3', 'mimic4', 'mimic5', 'mimic6', 'mimic6_exact', 'mimic6_v4', 'lgm', 'lstm', 'sahp', 'ct-lstm', 'pct-lstm', 'pct-s2p2', 'dec-s2p2', 'mex-s2p2', 'ptp-s2p2', 's2p2-pub'],
                        default='hawkes',
                        help='Decoder/backbone: SS2P2 (ours), or baselines: S2P2 diagonal SSM, '
                             'faithful published S2P2 (s2p2-pub: complex DPLR, per-type '
                             'ScaledSoftplus head), Neural Hawkes CT-LSTM (hawkes/ct-lstm), '
                             'RMTPP LSTM, plain LSTM, SAHP causal attention, per-type '
                             'parallel CT-LSTM (pct-lstm).  mimic3 = mimic2 with --mimic2-bg-centre '
                             '--mimic2-reference and the click (M6h); stored as decoder_type mimic2, '
                             'model_name mimic3.  mimic4 = one emitter and one detector per event type '
                             '(mimic4_decoder.py).  mimic5 = mimic3 with --mimic2-sorter sides (every mode '
                             'even or odd under the exchange of bid and ask, twice the modes); stored as '
                             'decoder_type mimic2, model_name mimic5.  mimic6 = colour = type: one light of '
                             '68 colours behind a prism, a reference amplitude per colour, the memories of '
                             'mimic3 for every colour (mimic6_decoder.py).  mimic6_exact = mimic6 as a whole '
                             'number of emitters that each keep their own state, an arrival being the click '
                             'of one of them (mimic6_exact_decoder.py).  mimic6_v4 = mimic6_exact with '
                             'the kick as a drive pulse (a rotation) and several paths of clicked emitters '
                             'in the evaluator (mimic6_v4_decoder.py)')
    parser.add_argument('--pub-state-dim', type=int, default=64,
                        help='Complex state dim P per layer for --decoder-type s2p2-pub')
    parser.add_argument('--pub-layers', type=int, default=2,
                        help='Number of LLH layers for --decoder-type s2p2-pub')
    parser.add_argument('--sahp-heads', type=int, default=4,
                        help='Number of attention heads for --decoder-type sahp')
    parser.add_argument('--sahp-layers', type=int, default=2,
                        help='Number of transformer encoder layers for --decoder-type sahp')
    parser.add_argument('--s2p2-readout', choices=['state', 'output'], default='state',
                        help="output = paper-faithful: heads read the LayerNorm'd stack output "
                             "(rate-bounded); queries evolve all layers. state = legacy raw top state.")
    parser.add_argument('--s2p2-layers', type=int, default=2,
                        help='Number of stacked latent linear Hawkes/SSM layers for --decoder-type s2p2')
    parser.add_argument('--s2p2-scan', action='store_true', default=True,
                        help='parallel prefix-scan state computation for the '
                             'S2P2/SS2P2 decoders (O(log N) depth instead of a '
                             'sequential per-event loop; numerically equivalent). '
                             'ON by default; --no-s2p2-scan restores the loop.')
    parser.add_argument('--no-s2p2-scan', dest='s2p2_scan', action='store_false',
                        help='sequential per-event loop (legacy; ~184x slower on GPU)')
    parser.add_argument('--s2p2-dropout', type=float, default=0.0,
                        help='Dropout in S2P2 residual blocks')
    parser.add_argument('--no-s2p2-input-dependent-dynamics', action='store_true',
                        help='Disable input-dependent S2P2 decay gates')
    parser.add_argument('--ss2p2-wnorm-cap', type=float, default=None,
                        help='SS2P2 G1 rate: l1 cap on the readout weight ||w||_1; '
                             'sets the two-sided bound lambda in (softplus(b-cap), softplus(b+cap)). '
                             'Default: 14.0 for ss2p2i, 6.0 otherwise')
    parser.add_argument('--ss2p2-mark-hidden', type=int, default=0,
                        help='SS2P2 rate-neutral mark MLP hidden size (0 = recurrent hidden)')

    # Training arguments
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'mps', 'cpu'],
                        help='Device to use for training')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--seq-length', type=int, default=50,
                        help='Sequence length')
    parser.add_argument('--stride', type=int, default=10,
                        help='Stride for sliding window')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='DataLoader workers; default is 2 on GPU/MPS, 0 on CPU')
    parser.add_argument('--skip-test', action='store_true',
                        help='Skip final test-set evaluation for faster tuning runs')
    parser.add_argument('--no-checkpoint', action='store_true',
                        help='Disable best/checkpoint .pt writes for speed sweeps')
    parser.add_argument('--allow-tf32', action='store_true',
                        help='Enable TF32 matmul/cuDNN on CUDA GPUs for faster A100/H100 training')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducible train/val/test split order and model init')

    # Output arguments
    parser.add_argument('--output-dir', type=str, default='experiments/bfnx',
                        help='Output directory for checkpoints')
    parser.add_argument('--save-every', type=int, default=5,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--log-dir', type=str, default='logs/bfnx',
                        help='Tensorboard log directory')

    return parser


def main():
    args = build_parser().parse_args()
    filled = resolve_decoder_defaults(args)
    if args.decoder_type == 'ss2p2i':
        print(f"ss2p2i settings: compensator={args.compensator}, count_untyped={args.count_untyped}, "
              f"z_max={args.ss2p2_wnorm_cap} (decoder defaults used for: {', '.join(filled) or 'none'})")
    if args.decoder_type == 'mimic2':
        if args.compensator != 'closed':
            raise SystemExit('--decoder-type mimic2 has a closed-form compensator; --compensator must be closed')
        print(f"mimic2 settings: model name={args.model_name}, compensator={args.compensator}, "
              f"count_untyped={args.count_untyped}, "
              f"memories={args.mimic2_memories} s, time quantum {args.mimic2_time_quantum} s, "
              f"sorter={args.mimic2_sorter} "
              f"(decoder defaults used for: {', '.join(filled) or 'none'})")
    elif args.decoder_type == 'mimic4':
        if args.compensator != 'closed':
            raise SystemExit('--decoder-type mimic4 has a closed-form compensator; --compensator must be closed')
        print(f"mimic4 settings: model name={args.model_name}, compensator={args.compensator}, "
              f"count_untyped={args.count_untyped}, one emitter and one detector per event type, "
              f"memory range={args.mimic4_memory_range} s, memory start={args.mimic4_memory_start} s (0 = per type), "
              f"time quantum {args.mimic4_time_quantum} s "
              f"(decoder defaults used for: {', '.join(filled) or 'none'})")
    elif args.decoder_type == 'mimic6':
        if args.compensator != 'closed':
            raise SystemExit('--decoder-type mimic6 has a closed-form compensator; --compensator must be closed')
        print(f"mimic6 settings: model name={args.model_name}, compensator={args.compensator}, "
              f"count_untyped={args.count_untyped}, colour = type (one light, a prism, one detector and one "
              f"reference amplitude per colour), memories of every colour={args.mimic6_memories} s, "
              f"state after a click={'C6' if not args.mimic6_no_click else 'none (kicks only)'}, "
              f"time quantum {args.mimic6_time_quantum} s "
              f"(decoder defaults used for: {', '.join(filled) or 'none'})")
    elif args.decoder_type in ENSEMBLE_DECODERS:
        dt_name = args.decoder_type
        if args.compensator != 'closed':
            raise SystemExit(f'--decoder-type {dt_name} has a closed-form compensator; --compensator must be closed')
        if args.mimic6_no_click:
            raise SystemExit(f'--decoder-type {dt_name} applies the click to one emitter; --mimic6-no-click '
                             'contradicts it (the arm without a click is --decoder-type mimic6 --mimic6-no-click)')
        if dt_name == 'mimic6_v4' and int(args.mimic6_paths) < 1:
            raise SystemExit('--mimic6-paths must be at least 1')
        if dt_name == 'mimic6_v4' and float(args.mimic6_gain_cap) < 1.0:
            raise SystemExit('--mimic6-gain-cap must be at least 1')
        kick_txt = ('the kick is a drive pulse on every emitter (a rotation), the evaluator follows '
                    f'{int(args.mimic6_paths)} paths of clicked emitters, the gain s is LEARNED and round(s) '
                    f'emitters are stored (at most {float(args.mimic6_gain_cap):g} times the starting count), each '
                    'with the weight s / round(s)' if dt_name == 'mimic6_v4' else 'the kick goes to all')
        print(f"{dt_name} settings: model name={args.model_name}, compensator={args.compensator}, "
              f"count_untyped={args.count_untyped}, mimic6 as an ensemble (every emitter keeps its state, an "
              f"arrival is the click of one emitter, {kick_txt}), emitters="
              f"{args.mimic6_emitters or 'the starting gain of mimic6'}, memories of every colour="
              f"{args.mimic6_memories} s, amplitudes in {'float64' if args.mimic6_ens_double else 'float32'}, "
              f"saved state every {args.mimic6_ckpt} arrivals, time quantum {args.mimic6_time_quantum} s "
              f"(decoder defaults used for: {', '.join(filled) or 'none'})")
    elif args.compensator == 'closed':
        raise SystemExit('--compensator closed needs --decoder-type mimic2, mimic4, mimic6, mimic6_exact or mimic6_v4')

    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print(f'Using random seed: {args.seed}')

    # Setup device
    device = get_device(args.device)
    if args.allow_tf32 and device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print('Enabled CUDA TF32 matmul/cuDNN fast path')

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # Save configuration
    config = {
        'channel_embedding_size': args.channel_emb_size,
        'time_embedding_size': args.time_emb_size,
        'recurrent_hidden_size': args.recurrent_hidden,
        'dominating_rate': args.dominating_rate,
        'dyn_dom_buffer': 4,
        'use_volume': (not args.no_volume_input_scaling),
        'intensity_type': 'dynamic',
        'time_loss_weight': args.time_loss_weight,
        'set_loss_weight': args.set_loss_weight,
        'set_loss_reduction': args.set_loss_reduction,
        'decoder_type': args.decoder_type,
        'model_name': args.model_name,       # 'mimic3' for mimic2 with M6c + M3h + M6h, 'mimic5' with the sorter 'sides' too, else the decoder type
        'pct_tower_dim': args.pct_tower_dim,
        'pct_state_dim': args.pct_state_dim,
        'pct_layers': args.pct_layers,
        'pct_impulse_mode': args.pct_impulse_mode,
        'pct_rate_cap': args.pct_rate_cap,
        'pct_per_tower_head': args.pct_per_tower_head,
        'pct_rho_max': args.pct_rho_max,
        'pct_spectral_weight': args.pct_spectral_weight,
        'pct_c_max': args.pct_c_max,
        'pct_c_init': args.pct_c_init,
        'pct_trans_normalize': (not args.pct_no_trans_normalize),
        'pct_block_diag_mixers': args.pct_block_diag_mixers,
        'ptp_dim': args.ptp_dim,
        'pub_state_dim': args.pub_state_dim,
        'pub_layers': args.pub_layers,
        'pub_use_scan': bool(args.s2p2_scan),
        'target_rate': args.target_rate,
        'lgm_timescales': args.lgm_timescales,
        'lgm_typed_kicks': args.lgm_typed_kicks,
        'lgm_gate_max': args.lgm_gate_max,
        'tbptt': args.tbptt,
        'split_mode': args.split_mode,
        'split_days': args.split_days,
        's2p2_readout': args.s2p2_readout,
        's2p2_layers': args.s2p2_layers,
        's2p2_dropout': args.s2p2_dropout,
        's2p2_scan': bool(args.s2p2_scan),
        's2p2_input_dependent_dynamics': (not args.no_s2p2_input_dependent_dynamics),
        'ss2p2_wnorm_cap': args.ss2p2_wnorm_cap,
        'ss2p2_mark_hidden': (args.ss2p2_mark_hidden or None),
        'sahp_heads': args.sahp_heads,
        'sahp_layers': args.sahp_layers,
        'volume_head': args.volume_head,
        'volume_loss_weight': args.volume_loss_weight,
        'volume_head_detach': args.volume_head_detach,
        'subcritical_weight': args.subcritical_weight,
        'subcritical_rho_max': args.subcritical_rho_max,
        'intensity_link': args.intensity_link,
        'lambda_max': args.lambda_max,
        'mark_head': args.mark_head,
        'mc_compensator': args.mc_compensator,
        'mc_samples': args.mc_samples,
        'quad_compensator': (args.compensator in ('quadrature', 'closed')),
        'compensator': args.compensator,
        'quad_nodes': args.quad_nodes,
        'quad_nodes_eval': args.quad_nodes_eval,
        's2p2_consistent_query': bool(args.consistent_query or args.decoder_type in ('ss2p2i', 'mimic2', 'mimic4', 'mimic6', 'mimic6_exact', 'mimic6_v4')),
        'stateful_val': args.stateful_val,
        'count_untyped_arrivals': args.count_untyped,
        'intf_mode': args.intf_mode,
        'intf_memories': [float(x) for x in str(args.intf_memories).split(',')],
        'intf_q0': args.intf_q0,
        'mimic2_memories': [float(x) for x in str(args.mimic2_memories).split(',')],
        'mimic2_bg_memories': [float(x) for x in str(args.mimic2_bg_memories).split(',') if x.strip()] or None,
        'mimic2_branch_channel': args.mimic2_branch_channel,
        'mimic2_branch_background': args.mimic2_branch_background,
        'mimic2_fill': args.mimic2_fill,
        'mimic2_time_quantum': args.mimic2_time_quantum,
        'mimic2_bg_centre': bool(args.mimic2_bg_centre),
        'mimic2_reference': bool(args.mimic2_reference),
        'mimic2_backaction': bool(args.mimic2_reference) and not bool(args.mimic2_no_backaction),
        'mimic2_sorter': args.mimic2_sorter,      # 'sides': S1-S4 of mimic2_decoder.py (mimic5)
        'mimic4_memory_range': [float(x) for x in str(args.mimic4_memory_range).split(',')],
        'mimic4_memory_start': args.mimic4_memory_start,
        'mimic4_branch_table': args.mimic4_branch_table,
        'mimic4_branch_network': args.mimic4_branch_network,
        'mimic4_time_quantum': args.mimic4_time_quantum,
        'mimic6_memories': [float(x) for x in str(args.mimic6_memories).split(',')],
        'mimic6_branch_table': args.mimic6_branch_table,
        'mimic6_branch_network': args.mimic6_branch_network,
        'mimic6_fill': args.mimic6_fill,
        'mimic6_click': not bool(args.mimic6_no_click),     # C6 of mimic6_decoder.py
        'mimic6_time_quantum': args.mimic6_time_quantum,
        'mimic6_emitters': int(args.mimic6_emitters),        # mimic6_exact; 0 is replaced by the count below
        'mimic6_ens_single': not bool(args.mimic6_ens_double),
        'mimic6_ckpt': int(args.mimic6_ckpt),
        'mimic6_state_bytes': float(args.mimic6_state_gb) * 1e9,
        'mimic6_paths': int(args.mimic6_paths),              # mimic6_v4: paths in the streaming evaluator
        'mimic6_gain_cap': float(args.mimic6_gain_cap),      # mimic6_v4: largest stored count over the starting count
        'potential_head': args.potential_head,
        'trust_region_cap': args.trust_region_cap,
        'trust_region_k': args.trust_region_k,
        'subcritical_closed': args.subcritical_closed,
        'subcritical_empirical': args.subcritical_empirical,
        'subcritical_horizon': args.subcritical_horizon,
        'subcritical_nseq': args.subcritical_nseq,
        'subcritical_detach': args.subcritical_detach,
        'threes_weight': args.threes_weight,
        'lob_state_input': args.lob_state_input,
        'lob_state_dim': 6,
        'seed': args.seed
    }

    config_path = os.path.join(args.output_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    print(f"Configuration saved to {config_path}")

    # Create dataloaders
    print("\nLoading BFNX data...")
    if args.tbptt and args.stride != args.seq_length:
        print(f"TBPTT: forcing stride {args.stride} -> {args.seq_length} (non-overlapping windows; "
              "end-state of window t = start-state of window t+1)")
        args.stride = args.seq_length
        config['stride'] = args.seq_length
    train_loader, val_loader, test_loader, event_mapping = create_bfnx_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        sequence_length=args.seq_length,
        stride=args.stride,
        max_files=args.max_files,
        num_workers=(args.num_workers if args.num_workers is not None else (2 if device.type != 'cpu' else 0)),
        cache_dir=args.cache_dir,
        rebuild_cache=args.rebuild_cache,
        stateful_train=args.tbptt,
        split_mode=args.split_mode,
        split_days=args.split_days,
        event_schema=args.event_schema,
    )
    # The vocabulary the data came in (68 or 62 types).  Evaluators read it
    # from the checkpoint config (resolve_split) to load the same one.
    config['event_schema'] = int(event_mapping.num_events)
    with open(config_path, 'w') as f:      # re-save: config.json was written pre-loaders
        json.dump(config, f, indent=2)

    print(f"\nDataset Statistics:")
    print(f"  Number of event types: {event_mapping.num_events}")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")

    # Train-split-only target rate (no leakage into the rate-head init)
    if args.target_rate is not None and args.target_rate < 0:
        ds = getattr(train_loader, 'dataset', None)
        if ds is None or not hasattr(ds, 'split_rate'):
            raise SystemExit('--target-rate -1 needs the train dataset to expose split_rate()')
        args.target_rate = float(ds.split_rate())
        config['target_rate'] = args.target_rate
        with open(config_path, 'w') as f:      # re-save: config.json was written pre-loaders
            json.dump(config, f, indent=2)
        print(f"Target rate measured from TRAIN split: {args.target_rate:.4f} ev/s")

    # Interference channel: type signs from the vocabulary, and the fraction of
    # TRAIN arrivals whose scored type is signed (rho in Eq. 12) -- both fix
    # the amplitude scale alpha_r, and both are saved with the checkpoint.
    if args.decoder_type in ('ss2p2i', 'mimic2'):
        from volume_set_mtpp.models.ss2p2i_decoder import price_direction_signs, init_amplitude_scale
        names = [event_mapping.idx_to_event[i] for i in range(event_mapping.num_events)]
        signs = price_direction_signs(names)
        ds = getattr(train_loader, 'dataset', None)
        if ds is None or not hasattr(ds, 'zones'):
            raise SystemExit(f'--decoder-type {args.decoder_type} needs the train dataset to expose its zones')
        rho = scored_type_fraction(ds, signs != 0)
        if rho <= 0:
            raise SystemExit('no signed (MO / IS) scored type in the train split; cannot scale the channel')
        config['intf_type_signs'] = signs.tolist()
        config['intf_signed_fraction'] = rho
        if args.decoder_type == 'ss2p2i':
            alpha = init_amplitude_scale(config['intf_memories'], args.intf_q0, rho, args.target_rate)
            config['intf_alpha_init'] = alpha.tolist()
            print(f"Interference channel: mode={args.intf_mode} memories={config['intf_memories']} s "
                  f"q0={args.intf_q0} signed scored fraction rho={rho:.4f} (TRAIN split) "
                  f"alpha={[round(a, 5) for a in alpha.tolist()]}")
        else:
            from volume_set_mtpp.models.mimic2_decoder import mimic2_init_scales, mimic2_mode_layout, side_pairs
            # the modes as the decoder lays them out: one per memory, or an even and an odd one
            # per memory with the sorter 'sides' (the starting sizes are shared among all of them)
            ch, bg, parity = mimic2_mode_layout(config['mimic2_memories'], config['mimic2_bg_memories'],
                                                args.mimic2_sorter)
            sc = mimic2_init_scales(ch, bg, args.target_rate, rho,
                                    args.mimic2_branch_channel, args.mimic2_branch_background,
                                    args.mimic2_fill, centred_background=bool(args.mimic2_bg_centre))
            config['mimic2_init_scales'] = sc
            if args.mimic2_sorter == 'sides':
                # the bid / ask pairs of the vocabulary the data came in, saved with the checkpoint
                config['mimic2_type_pairs'] = [list(p) for p in side_pairs(names)]
                print(f"mimic2 sorter: sides, {len(config['mimic2_type_pairs'])} bid / ask pairs, "
                      f"{len(ch)} channel + {len(bg)} background modes = {len(parity)} "
                      f"({sum(1 for x in parity if x > 0)} even, {sum(1 for x in parity if x < 0)} odd), "
                      f"layout [channel even | channel odd | background even | background odd], "
                      f"one reference amplitude per pair")
            print(f"mimic2 field: channel memories={ch} s background memories={bg} s "
                  f"signed scored fraction rho={rho:.4f} (TRAIN split) init gain={sc['gain']:.5g} "
                  f"alpha={sc['alpha']:.5g} beta={[float(f'{b:.3g}') for b in sc['beta']]} "
                  f"dark rate={sc['gain'] * sc['dark']:.5g}/s "
                  f"type rates={'M3h (reference amplitude, dark counts beta_e^2)' if args.mimic2_reference else 'M3 (dark counts d_e)'} "
                  f"state after an arrival={'M6h (click (L_e + beta_e) Psi, then the jump)' if config['mimic2_backaction'] else 'the jump only'}")
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

    # mimic4: one emitter per type.  Its starting memories and reference rates come from
    # the rate of every scored type on the TRAIN split (no leakage); saved with the checkpoint.
    if args.decoder_type == 'mimic4':
        from volume_set_mtpp.models.mimic4_decoder import mimic4_init_scales
        ds = getattr(train_loader, 'dataset', None)
        if ds is None or not hasattr(ds, 'zones'):
            raise SystemExit('--decoder-type mimic4 needs the train dataset to expose its zones')
        counts, n_all = scored_type_counts(ds, event_mapping.num_events)
        split_rate = float(ds.split_rate()) if hasattr(ds, 'split_rate') else float(args.target_rate)
        seconds = n_all / max(split_rate, 1e-9)                       # arrivals / (arrivals per second) of the split
        type_rates = (counts / max(seconds, 1e-9)).tolist()
        if len(config['mimic4_memory_range']) != 2:
            raise SystemExit('--mimic4-memory-range takes two values: min,max')
        config['mimic4_type_rates'] = type_rates
        sc = mimic4_init_scales(type_rates, args.target_rate, event_mapping.num_events,
                                config['mimic4_memory_range'], args.mimic4_branch_table, args.mimic4_branch_network,
                                hidden=args.recurrent_hidden, memory_start=args.mimic4_memory_start)
        config['mimic4_init_scales'] = sc
        taus = sorted(sc['memories'])
        print(f"mimic4 emitters: {event_mapping.num_events} (one per type), typed share of the TRAIN arrivals "
              f"{float(counts.sum()) / max(n_all, 1):.4f}, types absent from the TRAIN split {int((counts == 0).sum())}, "
              f"starting memories {taus[0]:.3g} .. {taus[len(taus) // 2]:.3g} (median) .. {taus[-1]:.3g} s "
              f"({'the same for every emitter' if args.mimic4_memory_start > 0 else 'mean time between two arrivals of the type'}), "
              f"starting reference rate {sum(sc['reference_rates']):.5g}/s "
              f"(share {sc['reference_share']:.4f} of each type's rate, starting branching ratio {sc['branching_start']:.4f}), "
              f"table units alpha {min(sc['alpha']):.3g} .. {max(sc['alpha']):.3g}, "
              f"kick units {min(sc['kick_unit']):.3g} .. {max(sc['kick_unit']):.3g}")
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

    # mimic6: colour = type.  The starting reference rate and kick unit of every colour come
    # from the rate of its type on the TRAIN split (no leakage); saved with the checkpoint.
    if args.decoder_type in ('mimic6',) + ENSEMBLE_DECODERS:
        from volume_set_mtpp.models.mimic6_decoder import mimic6_init_scales
        ds = getattr(train_loader, 'dataset', None)
        if ds is None or not hasattr(ds, 'zones'):
            raise SystemExit(f'--decoder-type {args.decoder_type} needs the train dataset to expose its zones')
        counts, n_all = scored_type_counts(ds, event_mapping.num_events)
        split_rate = float(ds.split_rate()) if hasattr(ds, 'split_rate') else float(args.target_rate)
        seconds = n_all / max(split_rate, 1e-9)                       # arrivals / (arrivals per second) of the split
        type_rates = (counts / max(seconds, 1e-9)).tolist()
        config['mimic6_type_rates'] = type_rates
        sc = mimic6_init_scales(type_rates, args.target_rate, event_mapping.num_events,
                                config['mimic6_memories'], args.mimic6_branch_table, args.mimic6_branch_network,
                                args.mimic6_fill, hidden=args.recurrent_hidden)
        config['mimic6_init_scales'] = sc
        n_mem = len(config['mimic6_memories'])
        print(f"mimic6 colours: {event_mapping.num_events} (one per type), {n_mem} memories each = "
              f"{event_mapping.num_events * n_mem} modes, typed share of the TRAIN arrivals "
              f"{float(counts.sum()) / max(n_all, 1):.4f}, types absent from the TRAIN split {int((counts == 0).sum())}, "
              f"init gain={sc['gain']:.5g}, starting reference rate {sum(sc['reference_rates']):.5g}/s "
              f"(share {sc['reference_share']:.4f} of each type's rate, starting branching ratio {sc['branching_start']:.4f}), "
              f"table units alpha {min(sc['alpha']):.3g} .. {max(sc['alpha']):.3g}, "
              f"kick units {min(sc['kick_unit']):.3g} .. {max(sc['kick_unit']):.3g}")
        if args.decoder_type in ENSEMBLE_DECODERS:
            # the count the decoder will take: the one given, or the starting gain of mimic6, rounded
            emit = int(args.mimic6_emitters) if int(args.mimic6_emitters) > 0 else max(1, int(round(sc['gain'])))
            config['mimic6_emitters'] = emit
            learned = args.decoder_type == 'mimic6_v4'
            how = (f"the START of the learned gain; round(gain) emitters are stored, at most "
                   f"{int(math.ceil(float(args.mimic6_gain_cap) * emit))}; " if learned else "fixed; ")
            print(f"{args.decoder_type} emitters: {emit} ({how}"
                  f"{'given' if int(args.mimic6_emitters) > 0 else 'the init gain above, rounded'}), "
                  f"one state of {1 + event_mapping.num_events * n_mem} amplitudes each, "
                  f"{emit * (1 + event_mapping.num_events * n_mem)} numbers per lane; the table and kick units "
                  f"above are multiplied by {(sc['gain'] / emit) ** 0.5:.4g}")
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

    # Create model
    print("\nCreating model...")
    model = create_model(event_mapping.num_events, config, device)
    model._lgm_project_rho = float(getattr(args, 'lgm_project_rho', 0.0) or 0.0)
    model._pct_rho_max = float(getattr(args, 'pct_rho_max', 0.0) or 0.0)
    model._pct_spectral_weight = float(getattr(args, 'pct_spectral_weight', 0.0) or 0.0)
    if model._pct_rho_max > 0 and hasattr(model.decoder, 'spectral_radius'):
        print(f'PCT spectral control: rho_max={model._pct_rho_max} '
              f'penalty_w={model._pct_spectral_weight} '
              f'rho(T)@init={model.decoder.spectral_radius():.4f}')
    model._disp_loss_weight = float(getattr(args, 'disp_loss_weight', 0.0) or 0.0)
    model._disp_scales = tuple(float(x) for x in str(getattr(args, 'disp_scales', '0.5,2,8')).split(','))
    if getattr(args, 'lgm_ground_file', ''):
        import json as _json
        _fit = _json.load(open(args.lgm_ground_file))
        _a = torch.tensor(_fit['a']).clamp_min(1e-9)
        _b = torch.tensor(_fit['betas'])
        d = model.decoder
        assert d.M == len(_b), f'--lgm-timescales must equal ground file bank size {len(_b)}'
        with torch.no_grad():
            _dd = (_b - d.min_decay).clamp_min(1e-3)
            d.log_delta_g.copy_((_dd + torch.log(-torch.expm1(-_dd))).to(d.log_delta_g.dtype))
            d.a_raw.copy_(torch.log(torch.expm1(_a)).to(d.a_raw.dtype))
        print(f'LGM ground initialized from {args.lgm_ground_file}: n={d.closed_form_rho():.4f}')
    if getattr(args, 'lgm_freeze_ground', False):
        model.decoder.a_raw.requires_grad_(False)
        model.decoder.log_delta_g.requires_grad_(False)
        print('LGM ground FROZEN')
    if getattr(args, 'ss2p2_freeze_spectrum', False):
        if hasattr(model.decoder, 'log_decay'):
            model.decoder.log_decay.requires_grad_(False)
            print('S2P2 base decay spectrum FROZEN at log-spaced init')
        else:
            raise SystemExit('--ss2p2-freeze-spectrum requires an S2P2-family decoder')
    if args.tbptt and not (hasattr(model.decoder, 'init_state')
                           and hasattr(model.decoder, '_initial_layer_states')):
        raise SystemExit(f"--tbptt requires an S2P2-family decoder (state hand-off via "
                         f"old_states); decoder_type={args.decoder_type!r} is unsupported")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Create scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # Create tensorboard writer if available
    writer = None
    if TENSORBOARD_AVAILABLE:
        writer = SummaryWriter(args.log_dir)
        print(f"Tensorboard logging to: {args.log_dir}")
    else:
        print("Tensorboard not available - continuing without logging")

    # CSV loss history. TensorBoard is optional on the cluster, so keep a lightweight artifact that can always be plotted.
    loss_history_path = os.path.join(args.output_dir, 'loss_history.csv')
    loss_history_file = open(loss_history_path, 'w', newline='')
    loss_writer = csv.DictWriter(loss_history_file, fieldnames=['split', 'epoch', 'batch', 'global_step', 'loss'])
    loss_writer.writeheader()

    # Stateful validation / test: one lane per split zone, state carried.
    val_stream = test_stream = None
    if args.stateful_val:
        if not args.tbptt:
            raise SystemExit('--stateful-val needs --tbptt (non-overlapping windows, stride = seq-length)')
        val_stream = ZoneStreamLoader(val_loader.dataset)
        test_stream = ZoneStreamLoader(test_loader.dataset)
        print(f"Stateful validation: {len(val_stream.lanes)} zones, {val_stream.n_windows} windows, "
              f"{len(val_stream)} steps (test: {test_stream.n_windows} windows)")
    if hasattr(model.decoder, 'closed_gap_compensators'):
        lo_b, hi_b = model.decoder.rate_bounds()
        print(f"Compensator: closed form (decay tied to the rate), no quadrature; "
              f"dark rate at init {lo_b:.3f} ev/s, ceiling of the rate = {hi_b:.4g} ev/s")
    elif getattr(model, 'quad_compensator', False):
        print(f"Compensator: per-gap quadrature, {model.quad_nodes} log-spaced Gauss-Legendre nodes "
              f"in training, {model.quad_nodes_eval} in evaluation")
    if hasattr(model.decoder, 'rate_bounds') and not getattr(model.decoder, 'is_lgm', False) \
            and not getattr(model.decoder, 'closed_compensator', False):
        print(f"Rate ceiling at init: {model.decoder.rate_bounds()[1]:.2f} ev/s "
              f"(z_max={getattr(model.decoder, 'wnorm_cap', float('nan'))}, "
              f"consistent query path={bool(getattr(model.decoder, 'consistent_query_path', False))})")

    # Training loop
    print("\nStarting training...")
    best_val_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'=' * 50}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'=' * 50}")

        # Train
        t_epoch = time.time()
        train_fn = train_epoch_tbptt if args.tbptt else train_epoch
        train_loss = train_fn(model, train_loader, optimizer, device, epoch, writer, loss_writer)
        loss_writer.writerow({'split': 'train_epoch', 'epoch': epoch, 'batch': -1, 'global_step': epoch, 'loss': float(train_loss)})
        loss_history_file.flush()
        print(f"Average train loss: {train_loss:.4f}  ({time.time() - t_epoch:.0f}s, "
              f"{(time.time() - t_epoch) / max(len(train_loader), 1):.2f}s/step)", flush=True)

        # Validate
        t_val = time.time()
        if val_stream is not None:
            val_loss = evaluate_stateful(model, val_stream, device, epoch, writer, loss_writer, tag='Val')
            print(f"Stateful validation took {time.time() - t_val:.0f}s", flush=True)
        else:
            val_loss = evaluate(model, val_loader, device, epoch, writer, loss_writer)
        loss_writer.writerow({'split': 'val_epoch', 'epoch': epoch, 'batch': -1, 'global_step': epoch, 'loss': float(val_loss)})
        loss_history_file.flush()
        print(f"Average validation loss: {val_loss:.4f}")

        # Update scheduler
        scheduler.step(val_loss)

        # Save best model unless this is a speed-only sweep
        if (not args.no_checkpoint) and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(args.output_dir, 'best_model.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': config,
                'event_mapping': event_mapping
            }, best_path)
            print(f"Saved best model with val loss: {val_loss:.4f}")
        elif args.no_checkpoint and val_loss < best_val_loss:
            best_val_loss = val_loss

        # Save checkpoint
        if (not args.no_checkpoint) and epoch % args.save_every == 0:
            checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch}.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': config,
                'event_mapping': event_mapping
            }, checkpoint_path)
            print(f"Saved checkpoint at epoch {epoch}")

    # Test evaluation
    test_loss = None
    if args.skip_test:
        print("\nSkipping final test evaluation (--skip-test).")
    else:
        print("\n" + "=" * 50)
        print("Final Test Evaluation")
        print("=" * 50)

        if args.no_checkpoint:
            print('Skipping final test evaluation because --no-checkpoint leaves no best_model.pt to reload.')
        else:
            # Load best model
            checkpoint = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])

            if test_stream is not None:
                test_loss = evaluate_stateful(model, test_stream, device, epoch=0,
                                              loss_writer=loss_writer, tag='Test')
            else:
                test_loss = evaluate(model, test_loader, device, epoch=0, loss_writer=loss_writer)
            loss_history_file.flush()
            print(f"Test loss: {test_loss:.4f}")

    # Save test results
    results = {
        'test_loss': test_loss,
        'best_val_loss': best_val_loss,
        'final_epoch': args.epochs,
        'config': config,
        'skip_test': args.skip_test
    }

    results_path = os.path.join(args.output_dir, 'test_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nTraining complete! Results saved to {args.output_dir}")
    if writer is not None:
        writer.close()
    loss_history_file.close()


if __name__ == "__main__":
    main()