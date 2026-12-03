"""Figure 6 | Task-specific functional contributions of structural motifs.

Uses the 20 fixed-order Figure-1 RNN checkpoints without retraining or changing
the frozen S1-S3 structural motifs. Figure-2 dynamical motif labels remain frozen.

A. 5 (task family) x 3 (structural motif) repeated-measures interaction in
   motif-specific correct-class margin impairment across 20 independent RNNs.
B. Family-specific paired motif contrasts (Holm corrected).
C. Within-family association between task loading and motif-specific impairment.
D. Family x motif interactions in dynamical state displacement, subspace and velocity.
A descriptive task-level Fig.1-vs-Fig.6 motif-preference comparison is also exported.

The independent inferential unit is the RNN (n=20), not individual tasks or
task-by-motif cells.

Run:
  python new_fig6_task_specific_contributions.py

Dependencies: torch, numpy, scipy, matplotlib.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import t as student_t
from scipy.integrate import trapezoid


# -----------------------------------------------------------------------------
# Fixed project definitions copied from the finalized Fig.1/Fig.2 pipeline
# -----------------------------------------------------------------------------
ROOT = Path(r"D:\vscode_python\RNN_multitask_modelling_NMI")
FIG1_DIR = ROOT / "new_fig1_structural_motifs"
FIG2_DIR = ROOT / "new_fig2_structural_dynamical_motifs_correlation"
OUT_DIR = ROOT / "new_fig6_task_specific_noise_robustness"

TASKS = [
    "Go", "RT Go", "Dly Go", "Anti", "RT Anti", "Dly Anti",
    "DM1", "DM2", "Ctx DM1", "Ctx DM2", "Multi DM",
    "Dly DM1", "Dly DM2", "Ctx Dly DM1", "Ctx Dly DM2", "Multi Dly DM",
    "DMS", "DNMS", "DMC", "DNMC",
]
FAMILIES = np.repeat(np.arange(5), [3, 3, 5, 5, 4])
FAMILY_NAMES = ["Go", "Anti", "Decision", "Delayed decision", "Matching"]
N_TASK = len(TASKS)
ORDER = list(range(N_TASK))
PHASES = ["Cue", "Stimulus 1", "Delay", "Stimulus 2", "Response"]
SHORT_PHASES = ["Cue", "S1", "Delay", "S2", "Resp"]
SCRIPT_VERSION = "fig6_final_v6"


@dataclass
class Config:
    seed: int = 42
    hidden: int = 128
    directions: int = 8
    T: int = 24
    batch: int = 96
    min_steps: int = 400
    max_steps: int = 1600
    check_every: int = 200
    lr: float = 0.001
    replay_fraction: float = 0.5
    target_new: float = 0.85
    target_old_mean: float = 0.80
    target_old_min: float = 0.65
    val_n: int = 192
    test_n: int = 256
    sensitivity_batches: int = 16
    sensitivity_n: int = 64
    motifs: int = 6
    min_motifs: int = 2
    max_motifs: int = 12
    nmf_iter: int = 600
    doses: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    null_repeats: int = 12
    strength_bins: int = 10
    alpha: float = 0.4
    noise: float = 0.035
    eval_chunk: int = 512


def trials(task, n, rng, c, return_meta=False):
    """Exact Figure-2 task generator; called with c.noise=0 before noise injection."""
    D, T = c.directions, c.T
    x = np.zeros((n, T, 1 + 2 * D + N_TASK), np.float32)
    x[:, :, 1 + 2 * D + task] = 1
    y = np.zeros((n, T), np.int64)
    mask = np.zeros((n, T), bool)
    d1 = rng.integers(D, size=n)
    d2 = (d1 + rng.integers(1, D, size=n)) % D
    angles = np.arange(D) * 2 * np.pi / D
    ring = np.exp(2.5 * (np.cos(angles[:, None] - angles[None, :]) - 1)).astype(np.float32)

    def stim(d, strength, mod, start, end):
        mod = np.broadcast_to(mod, (n,))
        strength = np.broadcast_to(strength, (n,)).astype(np.float32)
        for m in (0, 1):
            sel = np.flatnonzero(mod == m)
            if len(sel):
                x[sel, start:end, 1 + m * D:1 + (m + 1) * D] += (
                    ring[d[sel]] * strength[sel, None]
                )[:, None, :]

    fix_end = 16
    response_start = 16
    start = int(rng.integers(3, 6))
    if task < 6:
        anti = task >= 3
        typ = task % 3
        mod = rng.integers(2, size=n)
        if typ == 0:
            stim(d1, 1.0, mod, start, T)
        elif typ == 1:
            response_start = start
            fix_end = T
            stim(d1, 1.0, mod, start, T)
        else:
            stim(d1, 1.0, mod, start, start + 4)
        target = (d1 + D // 2 if anti else d1) % D + 1
    elif task < 16:
        delayed = task >= 11
        subtype = (task - 6) % 5
        diff = rng.choice([-1.0, 1.0], size=(n, 2)) * rng.uniform(0.18, 0.8, size=(n, 2))
        if subtype == 4:
            bad = np.abs(diff.sum(axis=1)) < 0.18
            while bad.any():
                diff[bad] = rng.choice([-1.0, 1.0], size=(bad.sum(), 2)) * rng.uniform(0.18, 0.8, size=(bad.sum(), 2))
                bad = np.abs(diff.sum(axis=1)) < 0.18
        base = rng.uniform(0.85, 1.15, size=(n, 2))
        s1 = base + diff / 2
        s2 = base - diff / 2
        modalities = [subtype] if subtype < 2 else [0, 1]
        for m in modalities:
            if delayed:
                stim(d1, s1[:, m], m, start, start + 4)
                stim(d2, s2[:, m], m, 12, 16)
            else:
                stim(d1, s1[:, m], m, start, 16)
                stim(d2, s2[:, m], m, start, 16)
        evidence = diff[:, subtype % 2] if subtype < 4 else diff.sum(axis=1)
        target = np.where(evidence > 0, d1, d2) + 1
    else:
        match = np.arange(n) % 2 == 0
        rng.shuffle(match)
        if task in (16, 17):
            d2 = np.where(match, d1, d2)
        else:
            half = D // 2
            cat = d1 // half
            cat2 = np.where(match, cat, 1 - cat)
            d2 = cat2 * half + rng.integers(half, size=n)
        stim(d1, 1.0, rng.integers(2, size=n), start, start + 4)
        response_start = 16
        fix_end = T
        stim(d2, 1.0, rng.integers(2, size=n), response_start, T)
        go = match if task in (16, 18) else ~match
        target = np.where(go, d2 + 1, 0)

    x[:, :fix_end, 0] = 1
    y[:, response_start:] = target[:, None]
    mask[:, response_start + 2:] = True
    # Preserve the original generator's RNG consumption; sensory noise is added later.
    x[:, :, 1:1 + 2 * D] += rng.normal(0, c.noise, (n, T, 2 * D)).astype(np.float32)
    if return_meta:
        phase = np.full(T, 4, dtype=int)
        phase[:start] = 0
        if response_start > start:
            phase[start:response_start] = 1
            if task in (2, 5) or task >= 16:
                phase[start + 4:response_start] = 2
            elif 11 <= task < 16:
                phase[start + 4:12] = 2
                phase[12:16] = 3
        meta = dict(phase=phase, d1=d1.copy(), d2=d2.copy(), target=target.copy(),
                    start=start, response_start=response_start)
        if task >= 16:
            meta["match"] = match.copy()
        return x, y, mask, target.astype(np.int64), meta
    return x, y, mask, target.astype(np.int64)


class RateRNN(nn.Module):
    """h(t+1)=(1-alpha)h(t)+alpha*tanh(Wrec h(t)+Win x(t)+b)."""
    def __init__(self, c):
        super().__init__()
        self.alpha = c.alpha
        self.hidden = c.hidden
        self.inp = nn.Linear(1 + 2 * c.directions + N_TASK, c.hidden)
        self.Wrec = nn.Parameter(torch.empty(c.hidden, c.hidden))
        nn.init.orthogonal_(self.Wrec, gain=0.95)
        self.brec = nn.Parameter(torch.zeros(c.hidden))
        self.out = nn.Linear(c.hidden, c.directions + 1)

    def forward(self, x, W=None, return_states=False):
        W = self.Wrec if W is None else W
        u = self.inp(x)
        h = x.new_zeros((x.shape[0], self.hidden))
        states = []
        for t in range(x.shape[1]):
            h = (1 - self.alpha) * h + self.alpha * torch.tanh(F.linear(h, W, self.brec) + u[:, t])
            if return_states:
                states.append(h)
        if return_states:
            return self.out(torch.stack(states, dim=1)), torch.stack(states, dim=1)
        return self.out(h), h


def as_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def load_model_and_motifs(path, device):
    """Load one finalized Fig.1 checkpoint and validate its frozen S1-S3 solution."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if list(ck.get("task_order", [])) != ORDER or list(ck.get("task_names", TASKS)) != TASKS:
        raise ValueError(f"{path}: task order/names do not match the fixed Figure-1 curriculum")
    if ck.get("analysis_version") != "commonK_v2_all_tasks" or int(ck.get("common_K", -1)) != 3:
        raise ValueError(
            f"{path}: expected finalized Figure-1 commonK_v2_all_tasks checkpoint with K=3. "
            "Do not use pilot/quick or older K-variable checkpoints."
        )
    if not ck.get("analysis_complete") or "group_alignment" not in ck or "analysis" not in ck:
        raise ValueError(f"{path}: Figure-1 group alignment/analysis is missing")

    ga = ck["group_alignment"]
    if int(ga.get("n_models", -1)) != 20 or int(ga.get("common_K", -1)) != 3:
        raise ValueError(f"{path}: checkpoint is not part of the finalized 20-RNN common-K=3 solution")
    q = as_np(ga.get("permutation", [])).astype(int).ravel()
    if sorted(q.tolist()) != [0, 1, 2]:
        raise ValueError(f"{path}: invalid group motif permutation")

    c = Config(**{k: v for k, v in ck["training_config"].items()
                  if k in {f.name for f in fields(Config)}})
    c.noise = 0.0
    model = RateRNN(c).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()

    analysis = ck["analysis"]
    required = {"load", "masks", "M"}
    if not required.issubset(analysis):
        raise ValueError(f"{path}: Fig.1 analysis is missing {sorted(required - set(analysis))}")
    load = as_np(analysis["load"]).astype(float)[:, q]
    masks = as_np(analysis["masks"]).astype(float)[q]
    M = as_np(analysis["M"]).astype(float)[q]
    W = as_np(ck["model_state_dict"]["Wrec"]).astype(np.float64)

    if load.shape != (N_TASK, 3) or masks.shape != (3, c.hidden, c.hidden) or M.shape != masks.shape:
        raise ValueError(f"{path}: unexpected loading/motif dimensions")
    if W.shape != (c.hidden, c.hidden):
        raise ValueError(f"{path}: recurrent-weight shape does not match the saved model configuration")
    if not all(np.isfinite(a).all() for a in (load, masks, M, W)):
        raise ValueError(f"{path}: non-finite loading, mask, motif, or recurrent-weight values")
    if np.any(masks < -1e-8) or np.any(masks > 1.0 + 2e-4):
        raise ValueError(f"{path}: structural motif masks must be non-negative and bounded by one")

    # Exact additive motif decomposition check; do not silently alter the masks.
    if not np.allclose(M, masks * W[None], rtol=2e-5, atol=2e-7):
        raise ValueError(f"{path}: M != masks * Wrec; checkpoint is not the expected Fig.1 result")
    edge_mass = masks.sum(0)
    active_edges = edge_mass > 1e-10
    if (not active_edges.any() or np.any(edge_mass > 1.0 + 2e-4)
            or not np.allclose(edge_mass[active_edges], 1.0, atol=2e-4)):
        raise ValueError(f"{path}: motif masks fail the active-edge sum-to-one QC")
    return c, model, W, masks, M, load, ck


def epoch_keys():
    keys = []
    for task in ORDER:
        phases = [0, 4] if task in (1, 4) else [0, 1, 4]
        if task in (2, 5) or task >= 16:
            phases = [0, 1, 2, 4]
        if 11 <= task < 16:
            phases = [0, 1, 2, 3, 4]
        keys.extend((task, p) for p in phases)
    return np.asarray(keys, dtype=int)


def load_fig2_reference(fig2_dir, fig1_dir):
    """Read and validate the frozen Fig.2 epoch memberships and S-D co-recruitment."""
    path = fig2_dir / "Figure_2_group_results.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run the finalized Figure-2 analysis first.")

    with np.load(path, allow_pickle=False) as z:
        fields = set(z.files)
        legacy = {"keys", "dynamical_labels", "dynamical_K", "structural_K", "E_mapping"}
        if legacy.issubset(fields):
            keys = np.asarray(z["keys"], dtype=int)
            labels = np.asarray(z["dynamical_labels"], dtype=int)
            D = int(z["dynamical_K"])
            K = int(z["structural_K"])
            mapping = np.asarray(z["E_mapping"], dtype=float)
            expected = epoch_keys()
            if not np.array_equal(keys, expected):
                raise ValueError("Legacy Fig.2 epoch keys do not match the fixed task/phase definitions.")
            if labels.shape != (20, len(keys)) or mapping.shape != (20, D, K):
                raise ValueError(f"Unexpected legacy Fig.2 shapes: labels={labels.shape}, mapping={mapping.shape}")
            if K != 3 or D < 2:
                raise ValueError(f"Expected K=3 structural motifs and D>=2 dynamical motifs; found K={K}, D={D}")
            if not np.isfinite(mapping).all() or np.any(mapping < -1e-8):
                raise ValueError("Legacy Fig.2 S-D mapping contains non-finite or negative values.")
            if np.any((labels < 0) | (labels >= D)):
                raise ValueError("Legacy Fig.2 dynamical labels fall outside the saved D1-DK range.")
            return keys, labels, mapping

        required = {"epochs", "epoch_loadings", "task_loadings", "K"}
        missing = sorted(required - fields)
        if missing:
            raise ValueError(
                "Fig.2 file is neither the current conditional-manifold schema nor the supported legacy schema. "
                f"Missing fields: {missing}. Available fields: {sorted(fields)}"
            )
        keys = np.asarray(z["epochs"], dtype=int)
        epoch_memberships = np.asarray(z["epoch_loadings"], dtype=float)
        task_memberships = np.asarray(z["task_loadings"], dtype=float)
        D = int(z["K"])

    if keys.ndim != 2 or keys.shape[1] != 2:
        raise ValueError(f"Fig.2 epochs must have shape [n_epoch,2], got {keys.shape}")
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError("Fig.2 epochs contain duplicate task-phase pairs.")
    if np.any((keys[:, 0] < 0) | (keys[:, 0] >= N_TASK)):
        raise ValueError("Fig.2 epochs contain invalid task indices.")
    if np.any((keys[:, 1] < 1) | (keys[:, 1] > 4)):
        raise ValueError("Current conditional-manifold Fig.2 should contain phases 1-4 only.")
    if D < 2:
        raise ValueError(f"Fig.2 selected K={D}; at least two dynamical motifs are required.")
    if epoch_memberships.shape != (20, N_TASK, 5, D):
        raise ValueError(
            f"Unexpected epoch_loadings shape {epoch_memberships.shape}; expected {(20, N_TASK, 5, D)}"
        )
    if task_memberships.shape != (20, N_TASK, D):
        raise ValueError(
            f"Unexpected task_loadings shape {task_memberships.shape}; expected {(20, N_TASK, D)}"
        )
    # IMPORTANT: epoch_loadings intentionally contains NaN in phase slots that
    # do not exist for a task (and in the unanalysed preparation/Cue slot).
    # Validate only the task-phase entries listed in `keys`; never reject the
    # full padded [RNN, task, phase, motif] array for those expected NaNs.
    P = np.stack([epoch_memberships[:, int(t), int(p), :] for t, p in keys], axis=1)

    if not np.isfinite(P).all():
        n_bad = int((~np.isfinite(P)).sum())
        raise ValueError(
            f"Fig.2 contains {n_bad} non-finite values in analyzed task-phase memberships. "
            "Check the saved epoch_loadings for the listed epochs."
        )
    if np.any(P < -1e-7):
        min_value = float(np.min(P))
        raise ValueError(
            f"Fig.2 analyzed task-phase memberships contain negative values (minimum={min_value:.6g})."
        )
    if (not np.isfinite(task_memberships).all()
            or np.any(task_memberships < -1e-7)):
        raise ValueError("Fig.2 task-level memberships contain non-finite or negative values.")

    if not np.allclose(P.sum(axis=-1), 1.0, atol=2e-3):
        max_dev = float(np.max(np.abs(P.sum(axis=-1) - 1.0)))
        raise ValueError(
            f"Fig.2 analyzed epoch memberships do not sum to one (maximum deviation={max_dev:.6g})."
        )
    if not np.allclose(task_memberships.sum(axis=-1), 1.0, atol=2e-3):
        max_dev = float(np.max(np.abs(task_memberships.sum(axis=-1) - 1.0)))
        raise ValueError(
            f"Fig.2 task memberships do not sum to one (maximum deviation={max_dev:.6g})."
        )

    # Cross-check task-level loadings against the mean of the saved epoch memberships.
    for task in range(N_TASK):
        ix = np.flatnonzero(keys[:, 0] == task)
        if len(ix) == 0:
            raise ValueError(f"Fig.2 contains no epoch memberships for task {TASKS[task]}.")
        reconstructed = P[:, ix, :].mean(axis=1)
        if not np.allclose(reconstructed, task_memberships[:, task, :], rtol=2e-3, atol=2e-3):
            raise ValueError(f"Fig.2 task_loadings do not match epoch_loadings for {TASKS[task]}.")

    # Read Fig.1 task loadings after applying each checkpoint's saved common-K alignment.
    structural_loadings = []
    for i in range(1, 21):
        ck_path = fig1_dir / f"RNN_{i:02d}.pt"
        if not ck_path.is_file():
            raise FileNotFoundError(f"Missing fixed-order Fig.1 checkpoint: {ck_path}")
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        if (list(ck.get("task_order", [])) != ORDER
                or list(ck.get("task_names", TASKS)) != TASKS
                or ck.get("analysis_version") != "commonK_v2_all_tasks"
                or int(ck.get("common_K", -1)) != 3
                or "group_alignment" not in ck or "analysis" not in ck
                or "load" not in ck["analysis"]):
            raise ValueError(f"{ck_path}: expected finalized Fig.1 commonK_v2_all_tasks K=3 checkpoint.")
        ga = ck["group_alignment"]
        if int(ga.get("n_models", -1)) != 20 or int(ga.get("common_K", -1)) != 3:
            raise ValueError(f"{ck_path}: group alignment is not the finalized 20-RNN solution.")
        q = as_np(ga["permutation"]).astype(int).ravel()
        if sorted(q.tolist()) != [0, 1, 2]:
            raise ValueError(f"{ck_path}: invalid Fig.1 group-alignment permutation.")
        L = as_np(ck["analysis"]["load"]).astype(float)[:, q]
        if L.shape != (N_TASK, 3) or not np.isfinite(L).all():
            raise ValueError(f"{ck_path}: invalid aligned Fig.1 task-loading matrix.")
        structural_loadings.append(L)
        del ck
    structural_loadings = np.stack(structural_loadings, axis=0)

    # Fig.2 motif labels are already cross-RNN aligned; no reclustering in Fig.6.
    labels = np.argmax(P, axis=-1).astype(int)

    # Task-balanced S-D co-recruitment: each task contributes once, regardless of phase count.
    mapping = np.zeros((20, D, 3), dtype=float)
    n_phase = np.bincount(keys[:, 0], minlength=N_TASK)
    for r in range(20):
        for s_idx in range(3):
            w = structural_loadings[r, keys[:, 0], s_idx] / n_phase[keys[:, 0]]
            joint = np.sum(P[r] * w[:, None], axis=0)
            total = joint.sum()
            if not np.isfinite(total) or total <= 1e-12:
                raise ValueError(f"Could not derive S{s_idx+1}-D co-recruitment for RNN {r+1:02d}.")
            mapping[r, :, s_idx] = joint / total
    if not np.allclose(mapping.sum(axis=1), 1.0, atol=2e-5):
        raise ValueError("Derived S-D co-recruitment columns do not sum to one.")
    return keys, labels, mapping


# -----------------------------------------------------------------------------
# Paired trial banks: same stimuli and same noise realization in every condition
# -----------------------------------------------------------------------------
def make_trial_banks(c, n_trials, seed):
    if n_trials < 32 or n_trials % 4:
        raise ValueError("n_trials must be >=32 and divisible by 4")
    c0 = Config(**{f.name: getattr(c, f.name) for f in fields(Config)})
    c0.noise = 0.0
    out = {}
    n_each = n_trials // 4
    for task in ORDER:
        batches = []
        for b in range(4):
            # Same four onset/condition pools as Figure 2.
            rng = np.random.default_rng(seed + 104729 * b)
            x, y, mask, target, meta = trials(task, n_each, rng, c0, return_meta=True)
            sensory = x[:, :, 1:1 + 2 * c.directions]
            active = np.any(np.abs(sensory) > 1e-9, axis=2)
            nrng = np.random.default_rng(seed + 1000003 * (task + 1) + 7919 * (b + 1))
            # Draw one fixed noise vector per contiguous stimulus event/trial.
            # The same stimulus persisting across adjacent phases keeps the same
            # noise; a blank interval or changed sensory vector starts a new draw.
            eps = np.zeros((n_each, c.T, 2 * c.directions), dtype=np.float32)
            for tr in range(n_each):
                previous_active = False
                previous_signal = None
                current_noise = None
                for tt in range(c.T):
                    if not active[tr, tt]:
                        previous_active = False
                        previous_signal = None
                        current_noise = None
                        continue
                    signal = sensory[tr, tt]
                    changed = (not previous_active) or (previous_signal is None) or not np.allclose(signal, previous_signal, atol=1e-7)
                    if changed:
                        current_noise = nrng.normal(0, 1, size=(2 * c.directions,)).astype(np.float32)
                    eps[tr, tt] = current_noise
                    previous_active = True
                    previous_signal = signal.copy()
            batches.append(dict(x0=x, y=y, mask=mask, target=target, phase=meta["phase"],
                                d1=meta["d1"], active=active, eps=eps))
        out[task] = batches
    return out


def noisy_input(batch, sigma, c):
    x = batch["x0"].copy()
    x[:, :, 1:1 + 2 * c.directions] += (
        float(sigma) * batch["eps"] * batch["active"][:, :, None]
    ).astype(np.float32)
    return x


def concat_behavior_batch(batches, sigma, c, device):
    xs, masks, targets = [], [], []
    for b in batches:
        xs.append(noisy_input(b, sigma, c))
        masks.append(b["mask"])
        targets.append(b["target"])
    x = torch.as_tensor(np.concatenate(xs), device=device)
    mask = torch.as_tensor(np.concatenate(masks), device=device)
    target = torch.as_tensor(np.concatenate(targets), device=device, dtype=torch.long)
    return x, mask, target


# -----------------------------------------------------------------------------
# Behavioural evaluation with multiple recurrent matrices in parallel
# -----------------------------------------------------------------------------
@torch.no_grad()
def evaluate_weight_variants(model, batch, Ws, c, chunk=64):
    """Evaluate [variant,H,H] recurrent matrices on exactly the same trials."""
    x, mask, target = batch
    Wt = torch.as_tensor(Ws, device=x.device, dtype=x.dtype).transpose(1, 2).contiguous()
    n_var = Wt.shape[0]
    acc_sum = torch.zeros(n_var, device=x.device, dtype=x.dtype)
    margin_sum = torch.zeros(n_var, device=x.device, dtype=x.dtype)
    valid_all = torch.ones(n_var, device=x.device, dtype=torch.bool)
    n_seen = 0
    for first in range(0, len(x), chunk):
        xx = x[first:first + chunk]
        mm = mask[first:first + chunk]
        tt = target[first:first + chunk]
        u = model.inp(xx)
        h = xx.new_zeros((n_var, len(xx), model.hidden))
        total = torch.zeros_like(h)
        for t in range(xx.shape[1]):
            h = (1 - model.alpha) * h + model.alpha * torch.tanh(
                torch.bmm(h, Wt) + model.brec[None, None, :] + u[:, t][None]
            )
            total += h * mm[None, :, t, None]
        denom = mm.sum(1).clamp_min(1)[None, :, None]
        logits = model.out(total / denom)
        finite = torch.isfinite(logits).reshape(logits.shape[0], -1).all(dim=1)
        valid_all &= finite
        pred = logits.argmax(dim=-1)
        correct = (pred == tt[None]).float().mean(1)
        true = logits.gather(2, tt[None, :, None].expand(n_var, -1, 1)).squeeze(-1)
        alt = logits.clone()
        alt.scatter_(2, tt[None, :, None].expand(n_var, -1, 1), -torch.inf)
        margin = (true - torch.logsumexp(alt, dim=2)).mean(1)
        correct[~finite] = torch.nan
        margin[~finite] = torch.nan
        acc_sum += torch.nan_to_num(correct, nan=0.0) * len(xx)
        margin_sum += torch.nan_to_num(margin, nan=0.0) * len(xx)
        n_seen += len(xx)
    acc_out = (acc_sum / max(n_seen, 1)).cpu().numpy()
    margin_out = (margin_sum / max(n_seen, 1)).cpu().numpy()
    valid_np = valid_all.cpu().numpy()
    acc_out[~valid_np] = np.nan
    margin_out[~valid_np] = np.nan
    return acc_out, margin_out


# -----------------------------------------------------------------------------
# Norm-matched random perturbations: exact Figure-1 sign/magnitude/diagonal bins
# -----------------------------------------------------------------------------
def weight_bins(W, n_bins=10):
    flat = W.ravel()
    diag = np.eye(W.shape[0], dtype=bool).ravel()
    bins = []
    for isdiag in (False, True):
        for positive in (False, True):
            ids = np.flatnonzero((diag == isdiag) & ((flat >= 0) == positive))
            ids = ids[np.argsort(np.abs(flat[ids]))]
            bins.extend(q for q in np.array_split(ids, n_bins) if len(q))
    return bins


def shuffle_mask(mask, bins, rng):
    a = mask.ravel()
    b = a.copy()
    for ids in bins:
        b[ids] = a[rng.permutation(ids)]
    return b.reshape(mask.shape)


def make_null_deltas(W, mask, target_norm, n_null, seed):
    bins = weight_bins(W, 10)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_null):
        d = W * shuffle_mask(mask, bins, rng)
        dn = np.linalg.norm(d)
        if dn <= 1e-15:
            raise RuntimeError("A shuffled null perturbation has zero norm")
        d *= target_norm / dn
        out.append(d)
    return np.stack(out)


# -----------------------------------------------------------------------------
# Dynamical trajectory summaries anchored to the original Figure-2 D1-DK labels
# -----------------------------------------------------------------------------
def interpolate(a, L=4):
    t = np.linspace(0, a.shape[1] - 1, L)
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, a.shape[1] - 1)
    f = (t - lo)[None, :, None]
    return a[:, lo] * (1 - f) + a[:, hi] * f


def state_basis(h, dim=5):
    x = h.reshape(-1, h.shape[-1]).astype(float)
    x = x - x.mean(0)
    cov = x.T @ x
    e, v = np.linalg.eigh(cov)
    e = np.maximum(e, 0)
    good = np.flatnonzero(e > max(e[-1] * 1e-8, 1e-12))[-dim:]
    return v[:, good]


def subspace_similarity(a, b):
    if a.shape[1] == 0 or b.shape[1] == 0:
        return np.nan
    return float(np.linalg.norm(a.T @ b) ** 2 / np.sqrt(a.shape[1] * b.shape[1]))


def direction_velocity(v, d1, D):
    out = np.zeros((D, v.shape[1], v.shape[2]), float)
    for d in range(D):
        sel = d1 == d
        out[d] = v[sel].mean(0) if sel.any() else v.mean(0)
    return out


def cosine_flat(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 1e-12 else np.nan


@torch.no_grad()
def forward_pre_post(model, x, W):
    u = model.inp(x)
    h = x.new_zeros((x.shape[0], model.hidden))
    pre, post = [], []
    for t in range(x.shape[1]):
        pre.append(h)
        h = (1 - model.alpha) * h + model.alpha * torch.tanh(F.linear(h, W, model.brec) + u[:, t])
        post.append(h)
    return torch.stack(pre, dim=1), torch.stack(post, dim=1)


@torch.no_grad()
def collect_epoch_trajectories(model, c, task_banks, W, sigma, keys):
    """Same four-batch phase-resolved trajectory collection used in Figure 2."""
    accum = {tuple(k): {"h": [], "v": [], "d1": []} for k in keys}
    for task in ORDER:
        for b in task_banks[task]:
            x_np = noisy_input(b, sigma, c)
            x = torch.as_tensor(x_np, device=next(model.parameters()).device)
            pre, post = forward_pre_post(model, x, torch.as_tensor(W, device=x.device, dtype=x.dtype))
            vel = post - pre
            phase = b["phase"]
            for p in np.unique(phase):
                key = (task, int(p))
                if key not in accum:
                    continue
                ids = np.flatnonzero(phase == p)
                h_np = pre[:, ids].cpu().numpy()
                v_np = vel[:, ids].cpu().numpy()
                accum[key]["h"].append(interpolate(h_np, 4))
                accum[key]["v"].append(interpolate(v_np, 4))
                accum[key]["d1"].append(b["d1"].copy())
    out = {}
    for key, val in accum.items():
        if not val["h"]:
            raise RuntimeError(f"Missing task-phase trajectory {key}")
        out[key] = dict(h=np.concatenate(val["h"], axis=0),
                        v=np.concatenate(val["v"], axis=0),
                        d1=np.concatenate(val["d1"], axis=0))
    return out


def trajectory_deviation(reference, condition, D):
    """Metrics relative to the paired intact-clean trajectory for one task-phase."""
    h0, h1 = reference["h"], condition["h"]
    v0, v1 = reference["v"], condition["v"]
    if h0.shape != h1.shape or v0.shape != v1.shape:
        raise ValueError("Paired trajectory arrays differ in shape")
    rms0 = np.sqrt(np.mean(h0 ** 2))
    displacement = np.sqrt(np.mean((h1 - h0) ** 2)) / max(rms0, 1e-8)
    b0, b1 = state_basis(h0), state_basis(h1)
    sub_sim = subspace_similarity(b0, b1)
    vv0 = direction_velocity(v0, reference["d1"], D)
    vv1 = direction_velocity(v1, condition["d1"], D)
    vel_sim = cosine_flat(vv0, vv1)
    return np.array([displacement, 1 - sub_sim if np.isfinite(sub_sim) else np.nan,
                     1 - vel_sim if np.isfinite(vel_sim) else np.nan], float)


# -----------------------------------------------------------------------------
# Statistics and output helpers
# -----------------------------------------------------------------------------
def save_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def mean_sem(x, axis=0):
    x = np.asarray(x, float)
    n = np.isfinite(x).sum(axis=axis)
    m = np.nanmean(x, axis=axis)
    sd = np.nanstd(x, axis=axis, ddof=1)
    se = np.divide(sd, np.sqrt(n), out=np.full_like(m, np.nan, dtype=float), where=n > 1)
    return m, se


def _mean_ci(x):
    """Mean, SEM and 95% t interval; descriptive helper with no hypothesis test."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        return dict(n=0, mean=np.nan, sem=np.nan, lo=np.nan, hi=np.nan)
    mean = float(np.mean(x))
    if n < 2:
        return dict(n=n, mean=mean, sem=np.nan, lo=np.nan, hi=np.nan)
    sem = float(np.std(x, ddof=1) / np.sqrt(n))
    half = float(student_t.ppf(.975, n - 1) * sem)
    return dict(n=n, mean=mean, sem=sem, lo=mean-half, hi=mean+half)


def _save_figure(fig, stem, dpi=300):
    """Save raster and editable vector versions, then close the figure."""
    stem = Path(stem)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, facecolor="white", bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    plt.close(fig)


def cache_digest(path, settings):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return hashlib.sha256((h.hexdigest() + json.dumps(settings, sort_keys=True)).encode()).hexdigest()


# -----------------------------------------------------------------------------
# One RNN: all behaviour conditions + dynamical mechanism conditions
# -----------------------------------------------------------------------------
def analyse_one_rnn(i, path, device, args, keys, dyn_labels, sd_mapping,
                    behaviour_banks, dynamic_banks, settings):
    cache_path = args.output_dir / "analysis_cache" / f"RNN_{i:02d}_fig6.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    digest = cache_digest(path, settings)
    required_cache = {
        "load", "acc_base", "margin_base", "acc_motif", "margin_motif",
        "acc_null", "margin_null", "v_motif", "v_null", "v_specific",
        "v_margin_specific", "v_primary", "dyn_motif_did", "dyn_null_did",
        "dyn_did", "dyn_task", "dyn_D", "sd_mapping", "d_labels"
    }
    if cache_path.is_file() and not args.force:
        with np.load(cache_path, allow_pickle=False) as z:
            if str(z["cache_digest"]) == digest and required_cache.issubset(z.files):
                cached = {k: z[k] for k in z.files if k != "cache_digest"}
                if (cached["load"].shape == (N_TASK, 3)
                        and cached["margin_motif"].shape == (N_TASK, len(args.noise_levels), 3)
                        and cached["dyn_task"].shape == (3, N_TASK, 3)):
                    print(f"RNN {i:02d}: reused validated Fig.6 cache", flush=True)
                    return cached
        print(f"RNN {i:02d}: cache absent, stale, or incomplete; recomputing", flush=True)

    c, model, W, masks, M, load, ck = load_model_and_motifs(path, device)
    sigmas = np.asarray(args.noise_levels, float)
    n_noise = len(sigmas)
    K, n_null = 3, args.null_repeats
    acc_base = np.full((N_TASK, n_noise), np.nan)
    margin_base = np.full_like(acc_base, np.nan)
    acc_motif = np.full((N_TASK, n_noise, K), np.nan)
    margin_motif = np.full_like(acc_motif, np.nan)
    acc_null = np.full((N_TASK, n_noise, K, n_null), np.nan)
    margin_null = np.full_like(acc_null, np.nan)

    # Precompute intact-network responses once for each task/noise condition.
    for task in ORDER:
        for ni, sigma in enumerate(sigmas):
            batch = concat_behavior_batch(behaviour_banks[task], sigma, c, device)
            a, m = evaluate_weight_variants(model, batch, W[None], c, chunk=args.eval_chunk)
            acc_base[task, ni], margin_base[task, ni] = a[0], m[0]

    # Motif and null perturbations use identical trials and identical sensory-noise realizations.
    null_deltas_by_k = []
    for k in range(K):
        target_norm = np.linalg.norm(M[k])
        if not np.isfinite(target_norm) or target_norm <= 1e-12:
            raise RuntimeError(f"RNN {i:02d}: S{k+1} has zero or invalid perturbation norm")
        null_delta = make_null_deltas(
            W, masks[k], target_norm, n_null,
            seed=20261201 + i * 1009 + k * 37
        )
        null_deltas_by_k.append(null_delta)
        Ws = np.concatenate([(W - args.dose * M[k])[None],
                             W[None] - args.dose * null_delta], axis=0)
        for task in ORDER:
            for ni, sigma in enumerate(sigmas):
                batch = concat_behavior_batch(behaviour_banks[task], sigma, c, device)
                a, m = evaluate_weight_variants(model, batch, Ws, c, chunk=args.eval_chunk)
                acc_motif[task, ni, k], margin_motif[task, ni, k] = a[0], m[0]
                acc_null[task, ni, k, :], margin_null[task, ni, k, :] = a[1:], m[1:]
        print(f"RNN {i:02d}: behavioural S{k+1} perturbation complete", flush=True)

    # Accuracy robustness summaries are retained as data-only diagnostics.
    def noise_auc(cost):
        return trapezoid(cost - cost[:, :1], x=sigmas, axis=1) / max(sigmas[-1] - sigmas[0], 1e-12)

    cost_motif = 100 * (acc_base[:, :, None] - acc_motif)
    cost_null = 100 * (acc_base[:, :, None, None] - acc_null)
    v_motif = np.stack([noise_auc(cost_motif[:, :, k]) for k in range(K)], axis=1)
    v_null = np.stack([noise_auc(cost_null[:, :, k, :]) for k in range(K)], axis=1)
    v_specific = v_motif - np.nanmean(v_null, axis=-1)

    # Primary behavioural outcome: shuffled-control margin minus motif-perturbed margin.
    margin_cost_motif = margin_base[:, :, None] - margin_motif
    margin_cost_null = margin_base[:, :, None, None] - margin_null
    vm_motif = np.stack([noise_auc(margin_cost_motif[:, :, k]) for k in range(K)], axis=1)
    vm_null = np.stack([noise_auc(margin_cost_null[:, :, k, :]) for k in range(K)], axis=1)
    v_margin_specific = vm_motif - np.nanmean(vm_null, axis=-1)

    # Prespecified primary-noise accuracy contrast, retained as a data-only diagnostic.
    primary_idx = int(np.argmin(np.abs(sigmas - args.primary_noise)))
    high_cost_motif = cost_motif[:, primary_idx, :] - cost_motif[:, 0, :]
    high_cost_null = cost_null[:, primary_idx, :, :] - cost_null[:, 0, :, :]
    v_primary = high_cost_motif - np.nanmean(high_cost_null, axis=-1)

    # Dynamical mechanism: original Fig.2 D labels remain frozen.
    # All DID comparisons share the paired intact-clean trajectory as reference.
    dyn_clean = collect_epoch_trajectories(model, c, dynamic_banks, W, 0.0, keys)
    dyn_original_high = collect_epoch_trajectories(
        model, c, dynamic_banks, W, args.primary_noise, keys
    )
    E = len(keys)
    dyn_motif_did = np.full((K, E, 3), np.nan)
    dyn_null_did = np.full((K, args.dyn_null_repeats, E, 3), np.nan)
    dyn_did = np.full((K, E, 3), np.nan)
    for k in range(K):
        Wk = W - args.dose * M[k]
        dyn_motif_clean = collect_epoch_trajectories(model, c, dynamic_banks, Wk, 0.0, keys)
        dyn_motif_high = collect_epoch_trajectories(
            model, c, dynamic_banks, Wk, args.primary_noise, keys
        )
        for ei, key in enumerate(map(tuple, keys)):
            orig_noise = trajectory_deviation(dyn_clean[key], dyn_original_high[key], c.directions)
            motif_clean = trajectory_deviation(dyn_clean[key], dyn_motif_clean[key], c.directions)
            motif_noise = trajectory_deviation(dyn_clean[key], dyn_motif_high[key], c.directions)
            dyn_motif_did[k, ei] = (motif_noise - motif_clean) - orig_noise

        # Norm-matched shuffled controls; their mean is subtracted from motif DID.
        for j in range(args.dyn_null_repeats):
            Wn = W - args.dose * null_deltas_by_k[k][j]
            dyn_null_clean = collect_epoch_trajectories(model, c, dynamic_banks, Wn, 0.0, keys)
            dyn_null_high = collect_epoch_trajectories(
                model, c, dynamic_banks, Wn, args.primary_noise, keys
            )
            for ei, key in enumerate(map(tuple, keys)):
                orig_noise = trajectory_deviation(dyn_clean[key], dyn_original_high[key], c.directions)
                null_clean = trajectory_deviation(dyn_clean[key], dyn_null_clean[key], c.directions)
                null_noise = trajectory_deviation(dyn_clean[key], dyn_null_high[key], c.directions)
                dyn_null_did[k, j, ei] = (null_noise - null_clean) - orig_noise
        dyn_did[k] = dyn_motif_did[k] - np.nanmean(dyn_null_did[k], axis=0)
        print(f"RNN {i:02d}: dynamical S{k+1} perturbation and matched nulls complete", flush=True)

    # Task-level dynamic effects average the phases prespecified for each task.
    dyn_task = np.full((K, N_TASK, 3), np.nan)
    for task in ORDER:
        ix = np.flatnonzero(keys[:, 0] == task)
        if len(ix) == 0:
            raise RuntimeError(f"RNN {i:02d}: no frozen Fig.2 epochs found for {TASKS[task]}")
        dyn_task[:, task] = np.nanmean(dyn_did[:, ix], axis=1)

    # D-class summaries are descriptive only; D labels are not reclustered or retested.
    ridx = i - 1
    D = sd_mapping.shape[1]
    dyn_D = np.full((K, D, 3), np.nan)
    for k in range(K):
        for d in range(D):
            ix = np.flatnonzero(dyn_labels[ridx] == d)
            if len(ix):
                dyn_D[k, d] = np.nanmean(dyn_did[k, ix], axis=0)

    finite_arrays = {
        "intact accuracy": acc_base, "intact margin": margin_base,
        "motif accuracy": acc_motif, "motif margin": margin_motif,
        "null accuracy": acc_null, "null margin": margin_null,
        "accuracy robustness": v_specific, "margin robustness": v_margin_specific,
        "primary-noise accuracy contrast": v_primary,
        "motif dynamical DID": dyn_motif_did, "null dynamical DID": dyn_null_did,
        "dynamical DID": dyn_did, "task dynamical effects": dyn_task,
    }
    for label, arr in finite_arrays.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"RNN {i:02d}: non-finite values detected in {label}; refusing to save final results")

    result = dict(
        load=load, acc_base=acc_base, margin_base=margin_base,
        acc_motif=acc_motif, margin_motif=margin_motif,
        acc_null=acc_null, margin_null=margin_null,
        v_motif=v_motif, v_null=v_null, v_specific=v_specific,
        v_margin_specific=v_margin_specific, v_primary=v_primary,
        dyn_motif_did=dyn_motif_did, dyn_null_did=dyn_null_did,
        dyn_did=dyn_did, dyn_task=dyn_task, dyn_D=dyn_D,
        sd_mapping=sd_mapping[ridx], d_labels=dyn_labels[ridx],
    )
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, cache_digest=digest, **result)
    tmp.replace(cache_path)
    del model, ck
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


# -----------------------------------------------------------------------------
# Group-level analysis: family x structural-motif specificity
# -----------------------------------------------------------------------------
from scipy.stats import f as f_dist


def _summary(x):
    """One-sample t summary across independent RNNs."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return dict(n=n, mean=np.nan, sem=np.nan, lo=np.nan, hi=np.nan,
                    t=np.nan, p=np.nan, dz=np.nan)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    sem = sd / np.sqrt(n)
    if sd < 1e-14:
        tv = 0.0 if abs(mean) < 1e-14 else np.sign(mean) * np.inf
        pv = 1.0 if abs(mean) < 1e-14 else 0.0
    else:
        tv = mean / sem
        pv = float(2 * student_t.sf(abs(tv), n - 1))
    half = float(student_t.ppf(.975, n - 1) * sem)
    dz = mean / sd if sd > 1e-14 else (0.0 if abs(mean) < 1e-14 else np.sign(mean) * np.inf)
    return dict(n=n, mean=mean, sem=float(sem), lo=mean-half, hi=mean+half,
                t=float(tv), p=pv, dz=float(dz))


def _holm(p):
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ix = np.flatnonzero(np.isfinite(p))
    if len(ix) == 0:
        return out
    order = ix[np.argsort(p[ix])]
    running = 0.0
    for rank, j in enumerate(order):
        running = max(running, min(1.0, (len(order)-rank) * p[j]))
        out[j] = running
    return out


def _interaction(x):
    """Remove family/task and motif main effects; retain their interaction."""
    x = np.asarray(x, float)
    return (x - np.nanmean(x, axis=2, keepdims=True)
              - np.nanmean(x, axis=1, keepdims=True)
              + np.nanmean(x, axis=(1, 2), keepdims=True))


def _contrast_basis(n):
    q, _ = np.linalg.qr(np.eye(n) - np.ones((n, n))/n)
    return q[:, :n-1]


def _gg_eps(scores):
    scores = np.asarray(scores, float)
    if scores.ndim == 1:
        scores = scores[:, None]
    q = scores.shape[1]
    if q <= 1:
        return 1.0
    cov = np.atleast_2d(np.cov(scores, rowvar=False, ddof=1))
    tr = np.trace(cov)
    tr2 = np.trace(cov @ cov)
    if not np.isfinite(tr) or tr2 <= 1e-20:
        return 1.0
    return float(np.clip(tr*tr/(q*tr2), 1/q, 1.0))


def _rm1(x):
    """One-way repeated-measures ANOVA with GG correction."""
    x = np.asarray(x, float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("RM-ANOVA requires complete [RNN, level] data.")
    n, a = x.shape
    grand, lm, sm = x.mean(), x.mean(0), x.mean(1)
    ss1 = n * np.sum((lm-grand)**2)
    err = x - sm[:, None] - lm[None, :] + grand
    ss2 = np.sum(err**2)
    df1, df2 = a-1, (n-1)*(a-1)
    ms1, ms2 = ss1/df1, ss2/df2
    F = ms1/ms2 if ms2 > 1e-20 else (np.inf if ms1 > 1e-20 else 0.0)
    eps = _gg_eps(x @ _contrast_basis(a))
    p = float(f_dist.sf(F, eps*df1, eps*df2)) if np.isfinite(F) else 0.0
    eta = ss1/(ss1+ss2) if ss1+ss2 > 1e-20 else 0.0
    return dict(F=float(F), df1=df1, df2=df2, eps=eps,
                df1gg=eps*df1, df2gg=eps*df2, pgg=p, eta=eta)


def _rm2(y):
    """Two-factor within-RNN ANOVA: family x structural motif."""
    y = np.asarray(y, float)
    if y.ndim != 3 or not np.isfinite(y).all():
        raise ValueError("Two-way RM-ANOVA requires complete [RNN,family,motif] data.")
    n, a, b = y.shape
    family = _rm1(y.mean(axis=2))
    motif = _rm1(y.mean(axis=1))

    grand = y.mean()
    am = y.mean(axis=(0, 2))
    bm = y.mean(axis=(0, 1))
    sm = y.mean(axis=(1, 2))
    sam = y.mean(axis=2)
    sbm = y.mean(axis=1)
    abm = y.mean(axis=0)

    ab = abm - am[:, None] - bm[None, :] + grand
    ss_ab = n * np.sum(ab**2)
    residual = (y - sam[:, :, None] - sbm[:, None, :] - abm[None, :, :]
                + sm[:, None, None] + am[None, :, None]
                + bm[None, None, :] - grand)
    ss_err = np.sum(residual**2)
    df1 = (a-1)*(b-1)
    df2 = (n-1)*df1
    ms1, ms2 = ss_ab/df1, ss_err/df2
    F = ms1/ms2 if ms2 > 1e-20 else (np.inf if ms1 > 1e-20 else 0.0)
    ca, cb = _contrast_basis(a), _contrast_basis(b)
    scores = np.stack([ca.T @ y[r] @ cb for r in range(n)]).reshape(n, -1)
    eps = _gg_eps(scores)
    p = float(f_dist.sf(F, eps*df1, eps*df2)) if np.isfinite(F) else 0.0
    eta = ss_ab/(ss_ab+ss_err) if ss_ab+ss_err > 1e-20 else 0.0
    inter = dict(F=float(F), df1=df1, df2=df2, eps=eps,
                 df1gg=eps*df1, df2gg=eps*df2, pgg=p, eta=eta)
    return dict(family=family, motif=motif, interaction=inter)


def _within_family_corr(load, effect):
    """Fisher-z correlations of within-family task loading and task x motif effect."""
    R = load.shape[0]
    corr = np.full((R, 5, 3), np.nan)
    z = np.full_like(corr, np.nan)
    for r in range(R):
        for f in range(5):
            ids = np.flatnonzero(FAMILIES == f)
            if len(ids) < 3:
                continue
            y = _interaction(effect[r:r+1, ids, :])[0]
            for k in range(3):
                xk, yk = load[r, ids, k], y[:, k]
                if np.std(xk, ddof=1) < 1e-10 or np.std(yk, ddof=1) < 1e-10:
                    continue
                rr = float(np.corrcoef(xk, yk)[0, 1])
                if np.isfinite(rr):
                    rr = np.clip(rr, -.999999, .999999)
                    corr[r, f, k] = rr
                    z[r, f, k] = np.arctanh(rr)
    return corr, z


def _csv(path, header, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def task_specific_group_analysis(records, args, precomputed_npz=None):
    """Create Fig.6A-D and data tables; all inferential tests use the 20 RNNs."""
    out = args.output_dir / "task_specific_contribution_analysis"
    out.mkdir(parents=True, exist_ok=True)

    dyn_D = sd_map = None
    if precomputed_npz is not None:
        with np.load(precomputed_npz, allow_pickle=False) as zf:
            need = ["loadings", "mean_margin_impairment", "dyn_task"]
            missing = [x for x in need if x not in zf.files]
            if missing:
                raise ValueError(f"Precomputed NPZ is missing required Fig.6 arrays: {missing}")
            load = np.asarray(zf["loadings"], float)
            effect = np.asarray(zf["mean_margin_impairment"], float)
            dyn_task = np.asarray(zf["dyn_task"], float)
            noise_specific = (np.asarray(zf["noise_specific_margin"], float)
                              if "noise_specific_margin" in zf.files else None)
            noise = (np.asarray(zf["noise_levels"], float)
                     if "noise_levels" in zf.files else np.asarray(args.noise_levels, float))
            dose_used = (float(np.asarray(zf["perturbation_dose"]).reshape(-1)[0])
                         if "perturbation_dose" in zf.files else float(args.dose))
            saved_tasks = np.asarray(zf["tasks"]).astype(str) if "tasks" in zf.files else None
            dyn_D = np.asarray(zf["dyn_D"], float) if "dyn_D" in zf.files else None
            sd_map = np.asarray(zf["sd_mapping"], float) if "sd_mapping" in zf.files else None
        if saved_tasks is not None and saved_tasks.tolist() != TASKS:
            raise ValueError("Precomputed NPZ task names/order do not match the finalized 20-task curriculum.")
        source_note = f"Reanalysed from {precomputed_npz}"
    else:
        if records is None or len(records) != 20:
            raise ValueError(f"Expected 20 independent RNN records, found {0 if records is None else len(records)}")
        load = np.stack([r["load"] for r in records]).astype(float)
        margin_motif = np.stack([r["margin_motif"] for r in records]).astype(float)
        margin_null = np.stack([r["margin_null"] for r in records]).astype(float)
        # [RNN, task, noise, motif]. Positive values mean motif perturbation
        # reduced the correct-class margin more than norm-matched shuffled controls.
        margin_excess = np.nanmean(margin_null, axis=-1) - margin_motif
        noise = np.asarray(args.noise_levels, float)
        effect = trapezoid(margin_excess, x=noise, axis=2) / (noise[-1] - noise[0])
        # Secondary noise-specific quantity: remove the clean-input excess before integration.
        noise_specific = trapezoid(
            margin_excess - margin_excess[:, :, 0:1, :], x=noise, axis=2
        ) / (noise[-1] - noise[0])
        dyn_task = np.stack([r["dyn_task"] for r in records]).astype(float)
        dyn_D = np.stack([r["dyn_D"] for r in records]).astype(float)
        sd_map = np.stack([r["sd_mapping"] for r in records]).astype(float)
        dose_used = float(args.dose)
        source_note = "Calculated from paired perturbation results for the 20 fixed-order Fig.1 RNNs."

    if noise.ndim != 1 or len(noise) < 3 or not np.isfinite(noise).all() or noise[0] != 0 or np.any(np.diff(noise) <= 0):
        raise ValueError(f"Invalid saved sensory-noise levels: {noise}")
    if not (0 < dose_used <= 1):
        raise ValueError(f"Invalid saved perturbation dose: {dose_used}")
    if load.shape != (20, N_TASK, 3) or effect.shape != (20, N_TASK, 3):
        raise ValueError(f"Expected load/effect shape (20,{N_TASK},3); got {load.shape}/{effect.shape}")
    if dyn_task.shape != (20, 3, N_TASK, 3):
        raise ValueError(f"Expected dyn_task shape (20,3,{N_TASK},3); got {dyn_task.shape}")
    if not (np.isfinite(load).all() and np.isfinite(effect).all() and np.isfinite(dyn_task).all()):
        raise ValueError("Non-finite values found in the group-level inputs.")
    if noise_specific is None:
        noise_specific = np.full_like(effect, np.nan)
    elif noise_specific.shape != effect.shape:
        raise ValueError(f"Unexpected noise_specific_margin shape: {noise_specific.shape}")

    if dyn_D is not None and sd_map is not None:
        if dyn_D.ndim != 4 or dyn_D.shape[:2] != (20, 3) or dyn_D.shape[-1] != 3:
            raise ValueError(f"Unexpected dyn_D shape: {dyn_D.shape}")
        if sd_map.shape != (20, dyn_D.shape[2], 3):
            raise ValueError(f"Unexpected S-D co-recruitment shape: {sd_map.shape}")

    # A. Average tasks within each family; RNN remains the independent unit.
    family_effect = np.stack([
        effect[:, np.flatnonzero(FAMILIES == f), :].mean(axis=1)
        for f in range(5)
    ], axis=1)
    family_inter = _interaction(family_effect)
    primary_anova = _rm2(family_effect)

    # Descriptive task-level Fig.1-vs-Fig.6 preference check. Remove task-family and
    # motif main effects within each family, matching the specificity definition in panel C.
    # This is not a new inferential test.
    task_interaction = np.full_like(effect, np.nan)
    for r in range(20):
        for f in range(5):
            ids = np.flatnonzero(FAMILIES == f)
            task_interaction[r, ids, :] = _interaction(effect[r:r+1, ids, :])[0]
    fig1_preferred = np.argmax(load, axis=2)
    fig6_preferred = np.argmax(task_interaction, axis=2)
    preference_agreement = (fig1_preferred == fig6_preferred).astype(float)
    loading_sorted = np.sort(load, axis=2)
    interaction_sorted = np.sort(task_interaction, axis=2)
    loading_preference_margin = loading_sorted[:, :, -1] - loading_sorted[:, :, -2]
    impairment_preference_margin = interaction_sorted[:, :, -1] - interaction_sorted[:, :, -2]
    all_task_agreement = preference_agreement.mean(axis=1)
    family_agreement = np.stack([
        preference_agreement[:, np.flatnonzero(FAMILIES == f)].mean(axis=1)
        for f in range(5)
    ], axis=1)

    # B. Family-specific paired motif contrasts on the interaction component; Holm over 15 tests.
    contrast = {}
    contrast_keys, raw_p = [], []
    for f in range(5):
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            summary = _summary(family_inter[:, f, a] - family_inter[:, f, b])
            contrast[(f, a, b)] = summary
            contrast_keys.append((f, a, b))
            raw_p.append(summary["p"])
    adj_p = _holm(raw_p)
    for key, p_adj in zip(contrast_keys, adj_p):
        contrast[key]["p_holm"] = float(p_adj)

    # C. Within-family loading-to-impairment associations; Fisher-z tests across RNNs.
    corr, zcorr = _within_family_corr(load, effect)
    corr_summary, corr_keys, corr_p = {}, [], []
    for f in range(5):
        for k in range(3):
            summary = _summary(zcorr[:, f, k])
            if np.isfinite(summary["mean"]):
                summary["mean_r"] = float(np.tanh(summary["mean"]))
                summary["lo_r"] = float(np.tanh(summary["lo"]))
                summary["hi_r"] = float(np.tanh(summary["hi"]))
            else:
                summary["mean_r"] = summary["lo_r"] = summary["hi_r"] = np.nan
            corr_summary[(f, k)] = summary
            corr_keys.append((f, k))
            corr_p.append(summary["p"])
    corr_adj = _holm(corr_p)
    for key, p_adj in zip(corr_keys, corr_adj):
        corr_summary[key]["p_holm"] = float(p_adj)

    # D. Family x structural-motif interaction in the three dynamical endpoints.
    dyn_family = np.stack([
        dyn_task[:, :, np.flatnonzero(FAMILIES == f), :].mean(axis=2)
        for f in range(5)
    ], axis=1)  # [RNN, family, structural motif, metric]
    dyn_inter, dyn_anova = [], []
    for metric in range(3):
        dyn_inter.append(_interaction(dyn_family[:, :, :, metric]))
        dyn_anova.append(_rm2(dyn_family[:, :, :, metric]))
    dyn_inter = np.stack(dyn_inter, axis=0)
    dyn_p_holm = _holm([x["interaction"]["pgg"] for x in dyn_anova])

    # A: omnibus repeated-measures statistics and cell summaries.
    a_rows = []
    for effect_name in ["family", "motif", "interaction"]:
        stat = primary_anova[effect_name]
        a_rows.append([effect_name, stat["F"], stat["df1"], stat["df2"], stat["eps"],
                       stat["df1gg"], stat["df2gg"], stat["pgg"], stat["eta"], 20])
    _csv(out / "Figure_6A_family_motif_RM_ANOVA.csv",
         ["Effect", "F", "df1", "df2", "GG_epsilon", "df1_GG", "df2_GG",
          "P_GG", "Partial_eta_squared", "n_RNN"], a_rows)

    a_cell_rows = []
    for f in range(5):
        for k in range(3):
            raw = _summary(family_effect[:, f, k])
            inter = _summary(family_inter[:, f, k])
            a_cell_rows.append([
                FAMILY_NAMES[f], f"S{k+1}", raw["mean"], raw["sem"], raw["lo"], raw["hi"],
                inter["mean"], inter["sem"], inter["lo"], inter["hi"], 20
            ])
    _csv(out / "Figure_6A_family_motif_cell_summary.csv",
         ["Family", "Motif", "Mean_margin_impairment", "SEM", "CI95_low", "CI95_high",
          "Mean_interaction", "Interaction_SEM", "Interaction_CI95_low",
          "Interaction_CI95_high", "n_RNN"], a_cell_rows)

    # B: family-specific contrasts.
    b_rows = []
    for (f, a, b), stat in contrast.items():
        b_rows.append([FAMILY_NAMES[f], f"S{a+1}-S{b+1}", stat["n"], stat["mean"],
                       stat["sem"], stat["lo"], stat["hi"], stat["t"], stat["p"],
                       stat["p_holm"], stat["dz"]])
    _csv(out / "Figure_6B_family_specific_motif_contrasts.csv",
         ["Family", "Contrast", "n_RNN", "Mean_interaction_contrast", "SEM",
          "CI95_low", "CI95_high", "t", "P_raw", "P_Holm", "Cohen_dz"], b_rows)

    # C: within-family associations.
    c_rows = []
    for (f, k), stat in corr_summary.items():
        c_rows.append([FAMILY_NAMES[f], f"S{k+1}", stat["n"], stat["mean_r"],
                       stat["lo_r"], stat["hi_r"], stat["t"], stat["p"], stat["p_holm"]])
    _csv(out / "Figure_6C_within_family_task_specificity.csv",
         ["Family", "Motif", "n_RNN", "Mean_Pearson_r", "CI95_low_r", "CI95_high_r",
          "t_on_Fisher_z", "P_raw", "P_Holm"], c_rows)

    # D: dynamical RM-ANOVA.
    metric_names = ["state_displacement", "subspace_dissimilarity", "velocity_dissimilarity"]
    d_rows = []
    for metric, metric_name in enumerate(metric_names):
        for effect_name in ["family", "motif", "interaction"]:
            stat = dyn_anova[metric][effect_name]
            d_rows.append([metric_name, effect_name, stat["F"], stat["df1"], stat["df2"],
                           stat["eps"], stat["df1gg"], stat["df2gg"], stat["pgg"],
                           dyn_p_holm[metric] if effect_name == "interaction" else np.nan,
                           stat["eta"], 20])
    _csv(out / "Figure_6D_dynamical_RM_ANOVA.csv",
         ["Metric", "Effect", "F", "df1", "df2", "GG_epsilon", "df1_GG", "df2_GG",
          "P_GG", "P_Holm_interaction", "Partial_eta_squared", "n_RNN"], d_rows)

    # Per-RNN family x motif values: these rows are repeated observations, not independent n.
    r_rows = []
    for r in range(20):
        for f in range(5):
            for k in range(3):
                r_rows.append([
                    r+1, FAMILY_NAMES[f], f"S{k+1}", family_effect[r, f, k],
                    family_inter[r, f, k], corr[r, f, k], zcorr[r, f, k],
                    dyn_family[r, f, k, 0], dyn_family[r, f, k, 1], dyn_family[r, f, k, 2]
                ])
    _csv(out / "Figure_6_per_RNN_family_motif_data.csv",
         ["RNN", "Family", "Motif", "Mean_margin_impairment", "Family_motif_interaction",
          "Within_family_r", "Within_family_Fisher_z", "State_displacement",
          "Subspace_dissimilarity", "Velocity_dissimilarity"], r_rows)

    # Task-level descriptive values and preference comparison with Fig.1.
    task_rows = []
    for t, task_name in enumerate(TASKS):
        row = [task_name, FAMILY_NAMES[int(FAMILIES[t])]]
        for k in range(3):
            load_summary = _summary(load[:, t, k])
            effect_summary = _summary(effect[:, t, k])
            int_summary = _summary(task_interaction[:, t, k])
            ns_summary = _mean_ci(noise_specific[:, t, k])
            row.extend([
                load_summary["mean"], effect_summary["mean"], effect_summary["sem"],
                effect_summary["lo"], effect_summary["hi"], int_summary["mean"],
                ns_summary["mean"]
            ])
        task_rows.append(row)
    task_header = ["Task", "Family"]
    for k in range(3):
        task_header.extend([
            f"S{k+1}_mean_loading", f"S{k+1}_mean_margin_impairment",
            f"S{k+1}_SEM", f"S{k+1}_CI95_low", f"S{k+1}_CI95_high",
            f"S{k+1}_mean_task_interaction", f"S{k+1}_mean_noise_specific_margin"
        ])
    _csv(out / "Figure_6_task_level_values_data_only.csv", task_header, task_rows)

    pref_rows = []
    for r in range(20):
        for t, task_name in enumerate(TASKS):
            pref_rows.append([
                r+1, task_name, FAMILY_NAMES[int(FAMILIES[t])],
                f"S{fig1_preferred[r, t]+1}", f"S{fig6_preferred[r, t]+1}",
                int(preference_agreement[r, t]), loading_preference_margin[r, t],
                impairment_preference_margin[r, t]
            ])
    _csv(out / "Figure_6_Fig1_Fig6_task_preference_per_RNN.csv",
         ["RNN", "Task", "Family", "Fig1_max_loading_motif",
          "Fig6_max_task_interaction_motif", "Same_preferred_motif",
          "Fig1_loading_top2_margin", "Fig6_interaction_top2_margin"], pref_rows)

    agreement_rows = []
    for r in range(20):
        agreement_rows.append([r+1, all_task_agreement[r]] + [family_agreement[r, f] for f in range(5)])
    _csv(out / "Figure_6_Fig1_Fig6_preference_agreement_per_RNN.csv",
         ["RNN", "All_tasks_agreement"] + [f"{name}_agreement" for name in FAMILY_NAMES],
         agreement_rows)
    agreement_summary_rows = []
    for label, vals in [("All tasks", all_task_agreement)] + [
        (FAMILY_NAMES[f], family_agreement[:, f]) for f in range(5)
    ]:
        stat = _mean_ci(vals)
        agreement_summary_rows.append([label, stat["n"], stat["mean"], stat["sem"], stat["lo"], stat["hi"]])
    _csv(out / "Figure_6_Fig1_Fig6_preference_agreement_summary.csv",
         ["Scope", "n_RNN", "Mean_agreement", "SEM", "CI95_low", "CI95_high"],
         agreement_summary_rows)

    # Frozen Fig.2 D-class summaries are data-only; they are not additional inferential tests.
    if dyn_D is not None and sd_map is not None and dyn_D.shape[2] > 0:
        dclass_rows = []
        for d in range(dyn_D.shape[2]):
            for k in range(3):
                for metric, metric_name in enumerate(metric_names):
                    stat = _mean_ci(dyn_D[:, k, d, metric])
                    mapping_stat = _mean_ci(sd_map[:, d, k])
                    dclass_rows.append([
                        f"D{d+1}", f"S{k+1}", metric_name, stat["n"], stat["mean"],
                        stat["sem"], stat["lo"], stat["hi"], mapping_stat["mean"]
                    ])
        _csv(out / "Figure_6D_frozen_D_class_dynamics_data_only.csv",
             ["Dynamical_motif", "Structural_motif", "Metric", "n_RNN", "Mean_DID",
              "SEM", "CI95_low", "CI95_high", "Mean_S_D_corecruitment"], dclass_rows)

    np.savez_compressed(
        out / "Figure_6_task_specific_results.npz",
        tasks=np.asarray(TASKS), family_names=np.asarray(FAMILY_NAMES), families=FAMILIES,
        loadings=load, mean_margin_impairment=effect, noise_specific_margin=noise_specific,
        family_mean_margin_impairment=family_effect, family_interaction_margin=family_inter,
        task_interaction_margin=task_interaction,
        within_family_correlations=corr, within_family_fisher_z=zcorr,
        fig1_preferred_motif=fig1_preferred, fig6_preferred_motif=fig6_preferred,
        preference_agreement=preference_agreement,
        dyn_task=dyn_task, dyn_family=dyn_family, dyn_family_interactions=dyn_inter,
        dyn_D=(dyn_D if dyn_D is not None else np.empty((20, 3, 0, 3))),
        sd_mapping=(sd_map if sd_map is not None else np.empty((20, 0, 3))),
        dyn_metric_names=np.asarray(metric_names), noise_levels=noise,
        perturbation_dose=np.asarray(dose_used),
    )

    # Consistent publication-style typography and vector export.
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
        "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    # Figure 6A: family x motif interaction heatmap.
    mean_i = family_inter.mean(axis=0)
    sem_i = family_inter.std(axis=0, ddof=1) / np.sqrt(20)
    vmax = max(float(np.max(np.abs(mean_i))), 1e-8)
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    im = ax.imshow(mean_i, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(3), ["S1", "S2", "S3"])
    ax.set_yticks(range(5), FAMILY_NAMES)
    ax.set_xlabel("Structural motif")
    ax.set_ylabel("Task family")
    ax.set_title("A  Family × structural-motif interaction", loc="left", fontweight="bold")
    for f in range(5):
        for k in range(3):
            ax.text(k, f, f"{mean_i[f, k]:+.3f}\n±{sem_i[f, k]:.3f}",
                    ha="center", va="center", fontsize=8)
    stat = primary_anova["interaction"]
    ax.text(.99, 1.02,
            f"RM-ANOVA: F_GG({stat['df1gg']:.2f}, {stat['df2gg']:.2f})="
            f"{stat['F']:.2f}, P_GG={stat['pgg']:.3g}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
    fig.colorbar(im, ax=ax, label="Family × motif interaction")
    _save_figure(fig, out / "Figure_6A_family_motif_interaction")

    # Figure 6B: interaction-adjusted paired contrasts in each family.
    fig, axes = plt.subplots(5, 1, figsize=(8.2, 10.5), sharex=True, layout="constrained")
    pair_list = [(0, 1), (0, 2), (1, 2)]
    for f, ax in enumerate(axes):
        for j, (a, b) in enumerate(pair_list):
            stat = contrast[(f, a, b)]
            if np.isfinite(stat["mean"]):
                lower = max(0.0, stat["mean"] - stat["lo"])
                upper = max(0.0, stat["hi"] - stat["mean"])
                ax.errorbar(j, stat["mean"], yerr=[[lower], [upper]],
                            fmt="o", capsize=4, markersize=5, linewidth=1.1)
                y_text = stat["hi"] + 0.12 * max(1e-3, abs(stat["hi"]), abs(stat["mean"]))
                ax.text(j, y_text, f"P_Holm={stat['p_holm']:.3g}",
                        ha="center", va="bottom", fontsize=7)
        ax.axhline(0, color="0.4", lw=.8, ls="--")
        ax.set_ylabel(FAMILY_NAMES[f], rotation=0, ha="right", va="center", labelpad=44)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[-1].set_xticks(range(3), ["S1 − S2", "S1 − S3", "S2 − S3"])
    axes[-1].set_xlabel("Difference in family × motif interaction")
    fig.suptitle("B  Family-specific motif contrasts", fontsize=11, fontweight="bold")
    _save_figure(fig, out / "Figure_6B_family_specific_motif_contrasts")

    # Figure 6C: within-family task-level loading association.
    mean_r = np.array([[corr_summary[(f, k)]["mean_r"] for k in range(3)] for f in range(5)])
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    im = ax.imshow(mean_r, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(3), ["S1", "S2", "S3"])
    ax.set_yticks(range(5), FAMILY_NAMES)
    ax.set_xlabel("Structural motif")
    ax.set_ylabel("Task family")
    ax.set_title("C  Within-family loading–impairment association", loc="left", fontweight="bold")
    for f in range(5):
        for k in range(3):
            stat = corr_summary[(f, k)]
            star = "*" if np.isfinite(stat["p_holm"]) and stat["p_holm"] < .05 else ""
            ax.text(k, f, f"r={stat['mean_r']:+.2f}{star}\nP_Holm={stat['p_holm']:.3g}",
                    ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Mean within-family Pearson r")
    _save_figure(fig, out / "Figure_6C_within_family_task_specificity")

    # Figure 6D: dynamical family x motif interactions; show Holm-adjusted interaction p.
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.7), layout="constrained")
    dynamic_labels = ["State displacement", "Subspace dissimilarity", "Velocity dissimilarity"]
    for metric, ax in enumerate(axes):
        vals = dyn_inter[metric].mean(axis=0)
        sems = dyn_inter[metric].std(axis=0, ddof=1) / np.sqrt(20)
        lim = max(float(np.max(np.abs(vals))), 1e-8)
        im = ax.imshow(vals, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(3), ["S1", "S2", "S3"])
        ax.set_yticks(range(5), FAMILY_NAMES)
        ax.set_xlabel("Structural motif")
        if metric == 0:
            ax.set_ylabel("Task family")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"{dynamic_labels[metric]}\nP_Holm={dyn_p_holm[metric]:.3g}", fontsize=9)
        for f in range(5):
            for k in range(3):
                ax.text(k, f, f"{vals[f, k]:+.3f}\n±{sems[f, k]:.3f}",
                        ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, shrink=.78)
    fig.suptitle("D  Family-specific dynamical consequences", fontsize=11, fontweight="bold")
    _save_figure(fig, out / "Figure_6D_dynamical_consequences")

    # Readable final analysis report.
    report = [
        "FIGURE 6 — TASK-SPECIFIC FUNCTIONAL CONTRIBUTIONS OF STRUCTURAL MOTIFS",
        source_note,
        "Independent inferential unit: 20 independently trained RNNs.",
        "Task families: Go (3 tasks), Anti (3), Decision (5), Delayed decision (5), Matching (4).",
        f"Sensory-noise levels: {noise.tolist()}; motif attenuation dose: {dose_used:.3f}.",
        "",
        "Primary behavioural outcome: mean(norm-matched shuffled-control correct-class margin) minus",
        "motif-perturbed correct-class margin, averaged over the prespecified sensory-noise range.",
        "Positive values indicate greater impairment from the motif perturbation than from the",
        "norm-matched shuffled perturbation. This is a perturbation-specific contrast, not raw accuracy loss.",
        "The secondary noise-specific margin measure subtracts the clean-input contrast before integration;",
        "it is retained as a data-only sensitivity quantity and is not the primary A-C endpoint.",
        "",
        "A. 5 x 3 within-RNN repeated-measures ANOVA (Greenhouse-Geisser correction).",
        f"Family x motif interaction: F_GG({primary_anova['interaction']['df1gg']:.3f},",
        f"{primary_anova['interaction']['df2gg']:.3f})={primary_anova['interaction']['F']:.5g},",
        f"P_GG={primary_anova['interaction']['pgg']:.6g}, partial eta^2={primary_anova['interaction']['eta']:.5g}.",
        f"Family main effect P_GG={primary_anova['family']['pgg']:.6g}; motif main effect P_GG={primary_anova['motif']['pgg']:.6g}.",
        "",
        "B. Family-specific paired contrasts use the double-centred interaction component,",
        "removing family-wide and motif-wide main effects. Holm correction is across 15 contrasts.",
    ]
    for (f, a, b), stat in contrast.items():
        report.append(f"{FAMILY_NAMES[f]} S{a+1}-S{b+1}: mean={stat['mean']:+.5g}, "
                      f"95% CI [{stat['lo']:+.5g},{stat['hi']:+.5g}], "
                      f"P_raw={stat['p']:.5g}, P_Holm={stat['p_holm']:.5g}.")
    report += [
        "",
        "C. Within each family, task x motif impairment is double-centred; the remaining motif-specific",
        "task effect is correlated with the corresponding Fig.1 loading. Fisher-z values are tested across",
        "the 20 RNNs; Holm correction is across 15 family x motif tests.",
        "Correlations in the 3-task families (Go and Anti) are based on only three task observations per RNN",
        "and should be interpreted cautiously.",
    ]
    for (f, k), stat in corr_summary.items():
        report.append(f"{FAMILY_NAMES[f]} S{k+1}: mean r={stat['mean_r']:+.4f}, "
                      f"95% CI [{stat['lo_r']:+.4f},{stat['hi_r']:+.4f}], "
                      f"P_raw={stat['p']:.5g}, P_Holm={stat['p_holm']:.5g}.")
    report += [
        "",
        "D. Dynamical outcomes are motif-specific noise-dependent difference-in-differences",
        "relative to norm-matched shuffled perturbations. Positive values indicate greater",
        "noise-related deviation than the shuffled control. Holm correction is across 3 interactions.",
    ]
    for metric, metric_name in enumerate(metric_names):
        stat = dyn_anova[metric]["interaction"]
        report.append(f"{metric_name}: F_GG({stat['df1gg']:.3f},{stat['df2gg']:.3f})={stat['F']:.5g}, "
                      f"P_GG={stat['pgg']:.5g}, P_Holm={dyn_p_holm[metric]:.5g}, "
                      f"partial eta^2={stat['eta']:.5g}.")
    report += [
        "",
        "Fig.1-vs-Fig.6 task-level preference comparison (descriptive only; no additional hypothesis test):",
    ]
    for label, vals in [("All tasks", all_task_agreement)] + [
        (FAMILY_NAMES[f], family_agreement[:, f]) for f in range(5)
    ]:
        stat = _mean_ci(vals)
        report.append(f"{label}: preferred-motif agreement={stat['mean']:.3f} "
                      f"(SEM={stat['sem']:.3f}, 95% CI [{stat['lo']:.3f},{stat['hi']:.3f}]).")
    report += [
        "This preference comparison contrasts Fig.1 maximum loading with the maximum within-family",
        "double-centred Fig.6 task-by-motif impairment interaction. It is descriptive: loading and",
        "perturbation impairment are different quantities, and exact task-by-task identity is not required.",
        "For reference, 1/3 is the chance agreement rate under equal random selection among three motifs;",
        "no inferential test against chance is performed.",
        "Top-two preference margins are saved to help identify weak or near-tied preferences.",
    ]
    if dyn_D is not None and sd_map is not None and dyn_D.shape[2] > 0:
        report += [
            "",
            "Frozen Fig.2 D-class dynamical summaries and S-D co-recruitment weights are exported as",
            "data-only tables. They are descriptive and are not included in the Fig.6A-D inferential tests.",
        ]
    report += [
        "",
        "No task x motif cell is treated as an independent observation.",
        "Fig.1 structural motifs and Fig.2 dynamical motif labels remain frozen; no reclustering or retraining occurs.",
    ]
    (out / "Figure_6_task_specific_summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nFinal Fig.6A-D outputs saved to: {out}")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=FIG1_DIR)
    p.add_argument("--fig2-dir", type=Path, default=FIG2_DIR)
    p.add_argument("--output-dir", type=Path, default=OUT_DIR)
    p.add_argument("--n-models", type=int, default=20)
    p.add_argument("--n-trials", type=int, default=128, help="Behaviour trials per task; multiple of four")
    p.add_argument("--dyn-trials", type=int, default=128, help="Trajectory trials per task; multiple of four")
    p.add_argument("--noise-levels", type=str, default="0,0.035,0.07,0.14")
    p.add_argument("--primary-noise", type=float, default=0.07)
    p.add_argument("--dose", type=float, default=0.5, help="Fraction of the selected structural motif attenuated")
    p.add_argument("--null-repeats", type=int, default=6)
    p.add_argument("--dyn-null-repeats", type=int, default=2)
    p.add_argument("--eval-chunk", type=int, default=64)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--force", action="store_true", help="Recompute all RNN analyses instead of reusing validated caches")
    p.add_argument(
        "--analysis-only-npz", type=Path, default=None,
        help="Rebuild Fig.6 statistics/figures from an existing Figure_6_task_specific_results.npz; skips simulations."
    )
    args = p.parse_args()

    try:
        args.noise_levels = [float(x.strip()) for x in args.noise_levels.split(",") if x.strip()]
    except ValueError as exc:
        p.error(f"Invalid --noise-levels: {exc}")
    noise_arr = np.asarray(args.noise_levels, float)
    if (noise_arr.ndim != 1 or len(noise_arr) < 3 or not np.isfinite(noise_arr).all()
            or noise_arr[0] != 0 or np.any(np.diff(noise_arr) <= 0)):
        p.error("--noise-levels must be finite, increasing, start at 0, and contain at least three values")
    if not np.isfinite(args.primary_noise) or not np.any(np.isclose(noise_arr, args.primary_noise)):
        p.error("--primary-noise must be one of --noise-levels")
    if args.n_models != 20:
        p.error("Formal inference requires all 20 fixed-order RNNs")
    if (args.null_repeats < 3 or args.dyn_null_repeats < 1
            or args.dyn_null_repeats > args.null_repeats or not 0 < args.dose <= 1):
        p.error("Use >=3 behavioural nulls, 1..null_repeats dynamical nulls, and a motif attenuation dose in (0,1]")
    if (args.n_trials < 32 or args.n_trials % 4
            or args.dyn_trials < 32 or args.dyn_trials % 4):
        p.error("Both trial counts must be >=32 and divisible by four")
    if args.eval_chunk < 1:
        p.error("--eval-chunk must be a positive integer")
    if args.analysis_only_npz is not None and not args.analysis_only_npz.is_file():
        p.error(f"--analysis-only-npz does not exist: {args.analysis_only_npz}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.no_show:
        plt.switch_backend("Agg")

    if args.analysis_only_npz is not None:
        task_specific_group_analysis(None, args, precomputed_npz=args.analysis_only_npz)
        print("\nAnalysis-only mode completed. No RNN checkpoints or perturbation simulations were used.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    else:
        torch.set_num_threads(2)

    # Validate frozen Fig.2 memberships and all fixed-order Fig.1 checkpoints before simulation.
    keys, dyn_labels, sd_mapping = load_fig2_reference(args.fig2_dir, args.input_dir)
    paths = [args.input_dir / f"RNN_{i:02d}.pt" for i in range(1, 21)]
    missing = [str(x) for x in paths if not x.is_file()]
    if missing:
        raise FileNotFoundError("Missing fixed-order Figure-1 checkpoints:\n" + "\n".join(missing))

    first_ck = torch.load(paths[0], map_location="cpu", weights_only=False)
    first_config = first_ck.get("training_config", {})
    if not isinstance(first_config, dict):
        raise ValueError("Figure-1 checkpoint training_config must be a dictionary.")
    c_bank = Config(**{k: v for k, v in first_config.items() if k in {f.name for f in fields(Config)}})
    c_bank.noise = 0.0
    reference_training_config = {k: v for k, v in first_config.items() if k != "seed"}
    del first_ck

    checkpoint_hashes = {}
    for i, path in enumerate(paths, 1):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ga = ck.get("group_alignment", {})
        if (list(ck.get("task_order", [])) != ORDER
                or list(ck.get("task_names", TASKS)) != TASKS
                or ck.get("analysis_version") != "commonK_v2_all_tasks"
                or int(ck.get("common_K", -1)) != 3
                or int(ga.get("n_models", -1)) != 20
                or int(ga.get("common_K", -1)) != 3):
            raise ValueError(f"{path}: not a finalized fixed-order 20-RNN common-K=3 Fig.1 checkpoint")
        candidate_config = {k: v for k, v in ck.get("training_config", {}).items() if k != "seed"}
        if candidate_config != reference_training_config:
            raise ValueError("The 20 Figure-1 checkpoints do not share the same non-seed training configuration")
        q = as_np(ga.get("permutation", [])).astype(int).ravel()
        if sorted(q.tolist()) != [0, 1, 2]:
            raise ValueError(f"{path}: invalid group-alignment permutation")
        checkpoint_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        del ck

    fig2_path = args.fig2_dir / "Figure_2_group_results.npz"
    fig2_hash = hashlib.sha256(fig2_path.read_bytes()).hexdigest()
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    settings = dict(
        script_version=SCRIPT_VERSION, script_sha256=script_hash,
        fig2_sha256=fig2_hash, noise_levels=args.noise_levels,
        primary_noise=args.primary_noise, dose=args.dose,
        null_repeats=args.null_repeats, dyn_null_repeats=args.dyn_null_repeats,
        n_trials=args.n_trials, dyn_trials=args.dyn_trials,
        eval_chunk=args.eval_chunk, n_models=20,
        behaviour_seed=420041, dynamics_seed=220041,
        fig2="Figure_2_group_results.npz",
    )
    run_metadata = {
        "script_version": SCRIPT_VERSION,
        "script_sha256": script_hash,
        "input_dir": str(args.input_dir),
        "fig2_dir": str(args.fig2_dir),
        "output_dir": str(args.output_dir),
        "device": str(device),
        "n_RNN": 20,
        "task_order": TASKS,
        "task_families": FAMILY_NAMES,
        "noise_levels": args.noise_levels,
        "primary_noise": args.primary_noise,
        "motif_attenuation_dose": args.dose,
        "behaviour_null_repeats": args.null_repeats,
        "dynamical_null_repeats": args.dyn_null_repeats,
        "behaviour_trials_per_task": args.n_trials,
        "dynamical_trials_per_task": args.dyn_trials,
        "eval_chunk": args.eval_chunk,
        "fig2_sha256": fig2_hash,
        "fig1_checkpoint_sha256": checkpoint_hashes,
        "cache_settings": settings,
    }
    (args.output_dir / "Figure_6_run_parameters.json").write_text(
        json.dumps(run_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(
        args.output_dir / "Figure_6_fig2_reference_used.npz",
        epoch_keys=keys, dynamical_labels=dyn_labels,
        sd_corecruitment_mapping=sd_mapping,
        mapping_definition=np.asarray(
            "Task-balanced co-recruitment: Fig.2 epoch membership weighted by aligned Fig.1 task loading; descriptive, not causal."
        ),
    )

    print(f"Device: {device}")
    print(f"Input: {args.input_dir}")
    print(f"Figure-2 reference: {args.fig2_dir}")
    print(f"Frozen dynamical motifs: D={sd_mapping.shape[1]}; task-phase epochs={len(keys)}")
    print(f"Output: {args.output_dir}")
    print(f"Noise levels: {args.noise_levels}; primary={args.primary_noise}; dose={args.dose}; "
          f"behavioural nulls={args.null_repeats}; dynamical nulls={args.dyn_null_repeats}")
    print("Building paired behaviour and dynamics trial banks...", flush=True)
    behaviour_banks = make_trial_banks(c_bank, args.n_trials, seed=420041)
    dynamic_banks = make_trial_banks(c_bank, args.dyn_trials, seed=220041)

    records = []
    for i, path in enumerate(paths, 1):
        print(f"\n===== RNN {i:02d}/20 =====", flush=True)
        result = analyse_one_rnn(
            i, path, device, args, keys, dyn_labels, sd_mapping,
            behaviour_banks, dynamic_banks, settings
        )
        records.append(result)

    task_specific_group_analysis(records, args)
    print(f"\nFinished. Final Fig.6A-D results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
