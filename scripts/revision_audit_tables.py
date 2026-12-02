#!/usr/bin/env python
"""Unified Evaluation & Statistical Audit for All Paper Tables.

Evaluates existing checkpoints in runs/ and datasets in data/ without retraining,
producing four verified JSON files under results/revision/:
  1. table2_audit.json            
  2. table3_audit.json            
  3. comment3_audit.json          
  4. fer2013_duplicates_audit.json 

Usage:
  .venv/bin/python scripts/revision_audit_tables.py
"""
from __future__ import annotations

import hashlib
import json
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax
from scipy.stats import binom
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision import transforms

from fer.config import Config
from fer.data.datasets import FERDataset
from fer.models.factory import get_model
from fer.utils.constants import EMOTION_LABELS

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "revision"
CACHE_DIR = OUT_DIR / "logits_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 43, 44)
TFM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_fer_dataset(dataset: str, split: str) -> tuple[FERDataset, np.ndarray]:
    ds = FERDataset(ROOT / "data" / dataset, split, transform=TFM, dataset=dataset)
    labels = np.array([y for _, y in ds.samples], dtype=np.int64)
    return ds, labels


def compute_basic_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float((y_pred == y_true).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def compute_per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float]]:
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(7)), zero_division=0
    )
    return {
        EMOTION_LABELS[i]: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
        }
        for i in range(7)
    }


def mean_std(vals: list[float], ddof: int = 1) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=ddof)) if len(arr) > ddof else 0.0,
        "mean_pct": float(arr.mean() * 100.0),
        "std_pct": float(arr.std(ddof=ddof) * 100.0) if len(arr) > ddof else 0.0,
    }


def mcnemar_two_sided(a_pred: np.ndarray, b_pred: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    n10 = int(((a_pred == y) & (b_pred != y)).sum())
    n01 = int(((a_pred != y) & (b_pred == y)).sum())
    n = n10 + n01
    if n == 0:
        p = 1.0
    else:
        p = float(min(1.0, 2.0 * binom.cdf(min(n10, n01), n, 0.5)))
    return {"p": p, "n10": n10, "n01": n01}


def holm_bonferroni(ps: list[float]) -> list[float]:
    n = len(ps)
    order = sorted(range(n), key=lambda i: ps[i])
    adj = [0.0] * n
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, max(prev, ps[i] * (n - rank)))
        adj[i] = val
        prev = val
    return adj


def pair_diversity(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray) -> dict[str, float]:
    disagreement = float((pred_a != pred_b).mean())
    ea = (pred_a != y).astype(np.float64)
    eb = (pred_b != y).astype(np.float64)
    if ea.std() == 0 or eb.std() == 0:
        rho = 0.0
    else:
        rho = float(np.corrcoef(ea, eb)[0, 1])
    double_fault = float(((pred_a != y) & (pred_b != y)).mean())
    return {"D": disagreement, "D_pct": disagreement * 100.0, "rho_err": rho, "double_fault": double_fault}


def paired_test_bootstrap_ci(
    pair_preds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Paired test-sample bootstrap 95% CI matching scripts/g1_evaluate.py (lines 169-186).

    For each bootstrap draw b, sample N test indices I_b with replacement (identical I_b
    across all pairs in the group), compute each pair's accuracy gain over its per-pair
    best constituent on I_b, and average across pairs.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    # Precompute correctness indicator arrays
    corr = [
        ((ens == y).astype(np.float64), (pa == y).astype(np.float64), (pb == y).astype(np.float64))
        for ens, pa, pb in pair_preds
    ]
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        gains = []
        for ce, ca, cb in corr:
            acc_e = ce[idx].mean()
            acc_a = ca[idx].mean()
            acc_b = cb[idx].mean()
            gains.append(acc_e - max(acc_a, acc_b))
        boots[b] = np.mean(gains)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo * 100.0), float(hi * 100.0)


def paired_diff_bootstrap_ci(
    preds_a: list[np.ndarray],
    preds_b: list[np.ndarray],
    y: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Paired test-sample bootstrap 95% CI for mean(Acc_A - Acc_B) across seeds."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = [(pa == y).astype(np.float64) - (pb == y).astype(np.float64) for pa, pb in zip(preds_a, preds_b)]
    mean_diff_per_sample = np.mean(diffs, axis=0)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = mean_diff_per_sample[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo * 100.0), float(hi * 100.0)


def get_logits(
    tag: str,
    run_subdir: str,
    seed: int,
    dataset: str,
    split: str,
    loader: DataLoader,
) -> np.ndarray:
    cache_path = CACHE_DIR / f"{dataset}_{split}_{tag}_s{seed}.npy"
    if cache_path.exists():
        return np.load(cache_path)

    run_dir = ROOT / "runs" / run_subdir
    cfg = Config.from_yaml(run_dir / "config.yaml")
    ckpt_path = run_dir / f"seed_{seed}.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    model = get_model(
        cfg.model.name,
        num_classes=cfg.model.num_classes,
        in_channels=cfg.model.in_channels,
        pretrained=False,
        eca=cfg.model.eca,
    )
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    model.load_state_dict(sd)
    model = model.to(DEVICE).eval()

    chunks = []
    with torch.no_grad():
        for x, _ in loader:
            chunks.append(model(x.to(DEVICE)).cpu().numpy())
    arr = np.concatenate(chunks, axis=0).astype(np.float32)
    np.save(cache_path, arr)
    print(f"  cached {cache_path.name} shape={arr.shape}", flush=True)
    return arr


# ---------------------------------------------------------------------------
# Phase 1A: Table 2 Audit 
# ---------------------------------------------------------------------------
FER_MODELS: dict[str, tuple[str, float, float]] = {
    # tag: (run_subdir, params_m, gflops)
    "shufflenet_30ep": ("shufflenetv2_0_5x_v2_fer2013", 0.35, 0.002),
    "shufflenet_50ep": ("shufflenetv2_0_5x_v2_fer2013_50ep_ls01", 0.35, 0.002),
    "mobilenet_30ep": ("mobilenetv3_small_v2_fer2013", 1.52, 0.004),
    "mobilenet_50ep": ("mobilenetv3_small_v2_fer2013_50ep_ls01", 1.52, 0.004),
    "b0_v1_30ep": ("efficientnet_b0_v1_fer2013", 4.02, 0.023),
    "b0_v5_30ep": ("efficientnet_b0_v5_fer2013", 4.02, 0.023),
    "b0_hybrid_30ep": ("efficientnet_b0_hybrid_fer2013", 4.02, 0.023),
    "b0_v2_30ep": ("efficientnet_b0_v2_fer2013", 4.02, 0.023),
    "b0_v2_50ep": ("efficientnet_b0_v2_fer2013_50ep_ls01", 4.02, 0.023),
    "b0_v3_30ep": ("efficientnet_b0_v3_fer2013", 4.02, 0.023),
    "b0_v3_50ep": ("efficientnet_b0_v3_fer2013_50ep_ls01", 4.02, 0.023),
    "b0_v4_30ep": ("efficientnet_b0_v4_fer2013", 4.02, 0.023),
    "b0_v4_50ep": ("efficientnet_b0_v4_fer2013_50ep_ls01", 4.02, 0.023),
    "g1v3": ("efficientnet_b0_v3_fer2013_50ep_ls01_1e4_noclip", 4.02, 0.023),
    "g1v4": ("efficientnet_b0_v4_fer2013_50ep_ls01_1e4_noclip", 4.02, 0.023),
    "b2_v4_50ep": ("efficientnet_b2_v4_fer2013_50ep_ls01", 7.71, 0.043),
}


def run_table2_audit(logits_fer: dict[str, dict[int, np.ndarray]], y_fer: np.ndarray) -> dict[str, Any]:
    singles = {}
    for tag, (run_dir, params_m, gflops) in FER_MODELS.items():
        per_seed = {}
        accs, f1s, bals = [], [], []
        for s in SEEDS:
            m = compute_basic_metrics(y_fer, logits_fer[tag][s].argmax(1))
            per_seed[str(s)] = m
            accs.append(m["accuracy"])
            f1s.append(m["macro_f1"])
            bals.append(m["balanced_accuracy"])
        singles[tag] = {
            "run_dir": run_dir,
            "params_m": params_m,
            "gflops": gflops,
            "per_seed": per_seed,
            "accuracy": mean_std(accs, ddof=1),
            "macro_f1": mean_std(f1s, ddof=1),
            "balanced_accuracy": mean_std(bals, ddof=1),
        }

    # Dedicated 3-model seed-diversity ensemble (3-seed variant-mean) rows
    three_net_tags = ["b0_v2_50ep", "b0_v3_50ep", "b0_v4_50ep", "g1v3", "g1v4"]
    three_net = {}
    for tag in three_net_tags:
        vm_logits = np.mean([logits_fer[tag][s] for s in SEEDS], axis=0)
        m = compute_basic_metrics(y_fer, vm_logits.argmax(1))
        three_net[f"{tag}_3net_vm"] = {
            "params_m": 12.06,
            "gflops": 0.069,
            "accuracy_pct": m["accuracy"] * 100.0,
            "macro_f1_pct": m["macro_f1"] * 100.0,
            "balanced_accuracy_pct": m["balanced_accuracy"] * 100.0,
        }

    # 2-net ensembles (same-seed cross-regime & cross-seed same-regime)
    def eval_2net_same_seed(tag_a: str, tag_b: str, alpha: float = 0.5) -> dict[str, Any]:
        per_seed = {}
        accs, f1s, bals = [], [], []
        for s in SEEDS:
            z = alpha * logits_fer[tag_a][s] + (1.0 - alpha) * logits_fer[tag_b][s]
            m = compute_basic_metrics(y_fer, z.argmax(1))
            per_seed[str(s)] = m
            accs.append(m["accuracy"])
            f1s.append(m["macro_f1"])
            bals.append(m["balanced_accuracy"])
        return {
            "alpha": alpha,
            "params_m": 8.03,
            "gflops": 0.046,
            "per_seed": per_seed,
            "accuracy": mean_std(accs, ddof=1),
            "macro_f1": mean_std(f1s, ddof=1),
            "balanced_accuracy": mean_std(bals, ddof=1),
        }

    def eval_2net_cross_seed(tag: str, alpha: float = 0.5) -> dict[str, Any]:
        per_pair = {}
        accs, f1s, bals = [], [], []
        for si, sj in combinations(SEEDS, 2):
            z = alpha * logits_fer[tag][si] + (1.0 - alpha) * logits_fer[tag][sj]
            m = compute_basic_metrics(y_fer, z.argmax(1))
            per_pair[f"{si}+{sj}"] = m
            accs.append(m["accuracy"])
            f1s.append(m["macro_f1"])
            bals.append(m["balanced_accuracy"])
        return {
            "alpha": alpha,
            "params_m": 8.03,
            "gflops": 0.046,
            "per_pair": per_pair,
            "accuracy": mean_std(accs, ddof=1),
            "macro_f1": mean_std(f1s, ddof=1),
            "balanced_accuracy": mean_std(bals, ddof=1),
        }

    def eval_6net(tag_a: str, tag_b: str, alpha: float = 0.5) -> dict[str, Any]:
        za = np.mean([logits_fer[tag_a][s] for s in SEEDS], axis=0)
        zb = np.mean([logits_fer[tag_b][s] for s in SEEDS], axis=0)
        z = alpha * za + (1.0 - alpha) * zb
        m = compute_basic_metrics(y_fer, z.argmax(1))
        return {
            "alpha": alpha,
            "params_m": 24.10,
            "gflops": 0.138,
            "accuracy_pct": m["accuracy"] * 100.0,
            "macro_f1_pct": m["macro_f1"] * 100.0,
            "balanced_accuracy_pct": m["balanced_accuracy"] * 100.0,
        }

    two_net = {
        "Spatial+S-Oc (Stage2, alpha=0.5)": eval_2net_same_seed("b0_v2_50ep", "b0_v4_50ep", 0.5),
        "S-Ph+S-Oc (Stage2, alpha=0.5)": eval_2net_same_seed("b0_v3_50ep", "b0_v4_50ep", 0.5),
        "Spatial+Mixing (50ep+30ep, alpha=0.5)": eval_2net_same_seed("b0_v2_50ep", "b0_v5_30ep", 0.5),
        "Spatial+Mixing (30ep+30ep, alpha=0.5)": eval_2net_same_seed("b0_v2_30ep", "b0_v5_30ep", 0.5),
        "Spatial+Mixing (30ep+30ep, 0.45/0.55)": eval_2net_same_seed("b0_v2_30ep", "b0_v5_30ep", 0.45),
        "Spatial+S-Oc G1 (matched wd=1e-4, alpha=0.5)": eval_2net_same_seed("b0_v2_50ep", "g1v4", 0.5),
        "S-Ph G1+S-Oc G1 (matched wd=1e-4, alpha=0.5)": eval_2net_same_seed("g1v3", "g1v4", 0.5),
        "Spatial+Spatial (seed-div, matched wd=1e-4, alpha=0.5)": eval_2net_cross_seed("b0_v2_50ep", 0.5),
        "S-Oc G1+S-Oc G1 (seed-div, matched wd=1e-4, alpha=0.5)": eval_2net_cross_seed("g1v4", 0.5),
        "S-Oc+S-Oc (seed-div, Stage2 wd=0.1, alpha=0.5)": eval_2net_cross_seed("b0_v4_50ep", 0.5),
    }

    six_net = {
        "Spatial+S-Oc (6-net, alpha=0.50)": eval_6net("b0_v2_50ep", "b0_v4_50ep", 0.50),
        "Spatial+S-Oc (6-net, alpha=0.55 post-hoc)": eval_6net("b0_v2_50ep", "b0_v4_50ep", 0.55),
        "S-Ph+S-Oc (6-net, alpha=0.50)": eval_6net("b0_v3_50ep", "b0_v4_50ep", 0.50),
        "S-Ph+S-Oc (6-net, 0.35/0.65)": eval_6net("b0_v3_50ep", "b0_v4_50ep", 0.35),
        "Spatial+S-Oc G1 (6-net, alpha=0.50)": eval_6net("b0_v2_50ep", "g1v4", 0.50),
        "S-Ph G1+S-Oc G1 (6-net, alpha=0.50)": eval_6net("g1v3", "g1v4", 0.50),
    }

    return {
        "note": "Table 2 forensic audit on FER-2013 PrivateTest (n=3589). All std use sample std (ddof=1).",
        "singles": singles,
        "three_net_seed_ensembles": three_net,
        "two_net_ensembles": two_net,
        "six_net_ensembles": six_net,
    }


# ---------------------------------------------------------------------------
# Phase 1B: Table 3 Audit 
# ---------------------------------------------------------------------------
def eval_diversity_group(
    name: str,
    schedule: str,
    pair_specs: list[tuple[str, int, str, int]],
    logits_fer: dict[str, dict[int, np.ndarray]],
    y_fer: np.ndarray,
) -> dict[str, Any]:
    per_pair = []
    ds, rhos, gains_max, gains_mean, ens_accs = [], [], [], [], []
    mcn_ps = []
    boot_inputs = []

    for tag_a, sa, tag_b, sb in pair_specs:
        la = logits_fer[tag_a][sa]
        lb = logits_fer[tag_b][sb]
        pa = la.argmax(1)
        pb = lb.argmax(1)
        pe = (0.5 * la + 0.5 * lb).argmax(1)

        acc_a = float((pa == y_fer).mean())
        acc_b = float((pb == y_fer).mean())
        acc_e = float((pe == y_fer).mean())
        best_pred = pa if acc_a >= acc_b else pb
        best_acc = max(acc_a, acc_b)
        mean_acc = 0.5 * (acc_a + acc_b)
        div = pair_diversity(pa, pb, y_fer)
        mcn = mcnemar_two_sided(pe, best_pred, y_fer)

        per_pair.append({
            "pair": f"{tag_a}(s{sa})+{tag_b}(s{sb})",
            "acc_a_pct": acc_a * 100.0,
            "acc_b_pct": acc_b * 100.0,
            "ens_acc_pct": acc_e * 100.0,
            "gain_vs_max_pt": (acc_e - best_acc) * 100.0,
            "gain_vs_mean_pt": (acc_e - mean_acc) * 100.0,
            "D_pct": div["D_pct"],
            "rho_err": div["rho_err"],
            "mcnemar": mcn,
        })
        ds.append(div["D"])
        rhos.append(div["rho_err"])
        gains_max.append(acc_e - best_acc)
        gains_mean.append(acc_e - mean_acc)
        ens_accs.append(acc_e)
        mcn_ps.append(mcn["p"])
        boot_inputs.append((pe, pa, pb))

    holm_ps = holm_bonferroni(mcn_ps)
    for item, hp in zip(per_pair, holm_ps):
        item["mcnemar_holm_p"] = hp

    ci_lo, ci_hi = paired_test_bootstrap_ci(boot_inputs, y_fer, n_boot=2000, seed=0)
    # Also compute fixed-best-constituent paired bootstrap CI (avoids Jensen's shift when constituents tie)
    fixed_ens = [pe for pe, _, _ in boot_inputs]
    fixed_best = [
        pa if (pa == y_fer).mean() >= (pb == y_fer).mean() else pb
        for _, pa, pb in boot_inputs
    ]
    ci_fix_lo, ci_fix_hi = paired_diff_bootstrap_ci(fixed_ens, fixed_best, y_fer, n_boot=2000, seed=0)

    return {
        "name": name,
        "schedule": schedule,
        "n_pairs": len(pair_specs),
        "ens_acc": mean_std(ens_accs, ddof=1),
        "D_pct": {
            "mean": float(np.mean(ds) * 100.0),
            "std": float(np.std(ds, ddof=1) * 100.0) if len(ds) > 1 else 0.0,
        },
        "rho_err": {
            "mean": float(np.mean(rhos)),
            "std": float(np.std(rhos, ddof=1)) if len(rhos) > 1 else 0.0,
        },
        "G_paired_pt": {
            "mean": float(np.mean(gains_max) * 100.0),
            "std": float(np.std(gains_max, ddof=1) * 100.0) if len(gains_max) > 1 else 0.0,
            "bootstrap_95ci_pt": [ci_lo, ci_hi],
            "bootstrap_95ci_fixed_best_pt": [ci_fix_lo, ci_fix_hi],
        },
        "G_vs_mean_pt": {
            "mean": float(np.mean(gains_mean) * 100.0),
            "std": float(np.std(gains_mean, ddof=1) * 100.0) if len(gains_mean) > 1 else 0.0,
        },
        "holm_p_values": holm_ps,
        "per_pair": per_pair,
    }


def run_table3_audit(logits_fer: dict[str, dict[int, np.ndarray]], y_fer: np.ndarray) -> dict[str, Any]:
    same_seed = lambda a, b: [(a, s, b, s) for s in SEEDS]
    diff_seed = lambda a: [(a, si, a, sj) for si, sj in combinations(SEEDS, 2)]

    groups = [
        # Seed diversity — strictly matched wd=1e-4, no clip
        ("Spatial + Spatial (s_i != s_j)", "Matched (wd=1e-4)", diff_seed("b0_v2_50ep")),
        ("S-Ph G1 + S-Ph G1 (s_i != s_j)", "Matched (wd=1e-4)", diff_seed("g1v3")),
        ("S-Oc G1 + S-Oc G1 (s_i != s_j)", "Matched (wd=1e-4)", diff_seed("g1v4")),
        ("G1 Pooled Seed-Div (S-Ph & S-Oc)", "Matched (wd=1e-4)", diff_seed("g1v3") + diff_seed("g1v4")),
        # Seed diversity — Stage-2 wd=0.1, clip=2.0
        ("S-Ph + S-Ph (s_i != s_j)", "Stage-2 (wd=0.1)", diff_seed("b0_v3_50ep")),
        ("S-Oc + S-Oc (s_i != s_j)", "Stage-2 (wd=0.1)", diff_seed("b0_v4_50ep")),
        # Augmentation diversity — strictly matched wd=1e-4, no clip
        ("Spatial + S-Oc G1 (s_i = s_j)", "Matched (wd=1e-4)", same_seed("b0_v2_50ep", "g1v4")),
        ("S-Ph G1 + S-Oc G1 (s_i = s_j)", "Matched (wd=1e-4)", same_seed("g1v3", "g1v4")),
        ("Spatial + S-Ph G1 (s_i = s_j)", "Matched (wd=1e-4)", same_seed("b0_v2_50ep", "g1v3")),
        # Augmentation diversity — Stage-2 (mixed & matched wd=0.1)
        ("Spatial + S-Oc (s_i = s_j)", "Stage-2 (Mixed)", same_seed("b0_v2_50ep", "b0_v4_50ep")),
        ("S-Ph + S-Oc (s_i = s_j)", "Stage-2 (wd=0.1)", same_seed("b0_v3_50ep", "b0_v4_50ep")),
        ("Spatial (50ep) + Mixing (30ep) (s_i = s_j)", "Mixed (50/30ep)", same_seed("b0_v2_50ep", "b0_v5_30ep")),
        ("Spatial (30ep) + Mixing (30ep) (s_i = s_j)", "Stage-1 (30ep)", same_seed("b0_v2_30ep", "b0_v5_30ep")),
    ]

    results = {}
    for name, sched, specs in groups:
        results[name] = eval_diversity_group(name, sched, specs, logits_fer, y_fer)

    return {
        "note": (
            "Table 3 reconciled diversity & gain audit on FER-2013 PrivateTest (n=3589, alpha=0.5 raw logit). "
            "All D, rho_err, and G_paired are computed on true 2-model pairs. Bootstrap 95% CI uses B=2000 "
            "paired test-sample resamples (identical index set I_b across pairs), averaging per-pair gains "
            "over per-pair best constituent within each bootstrap replicate."
        ),
        "groups": results,
    }


# ---------------------------------------------------------------------------
# Phase 1C: B2, RAF-DB & Per-Class Audit (B2 McNemar, RAF-DB logit vs softmax, Per-Class)
# ---------------------------------------------------------------------------
def run_comment3_audit(
    logits_fer: dict[str, dict[int, np.ndarray]],
    y_fer: np.ndarray,
) -> dict[str, Any]:
    # 1. 2-net Spatial + S-Oc vs EfficientNet-B2 on FER-2013
    b2_per_seed = {}
    raw_ps = []
    ens_preds_list, b2_preds_list = [], []
    acc_diffs, f1_diffs, bal_diffs = [], [], []
    for s in SEEDS:
        pe = (0.5 * logits_fer["b0_v2_50ep"][s] + 0.5 * logits_fer["b0_v4_50ep"][s]).argmax(1)
        pb = logits_fer["b2_v4_50ep"][s].argmax(1)
        me = compute_basic_metrics(y_fer, pe)
        mb = compute_basic_metrics(y_fer, pb)
        mcn = mcnemar_two_sided(pe, pb, y_fer)
        raw_ps.append(mcn["p"])
        ens_preds_list.append(pe)
        b2_preds_list.append(pb)
        acc_diffs.append((me["accuracy"] - mb["accuracy"]) * 100.0)
        f1_diffs.append((me["macro_f1"] - mb["macro_f1"]) * 100.0)
        bal_diffs.append((me["balanced_accuracy"] - mb["balanced_accuracy"]) * 100.0)
        b2_per_seed[str(s)] = {
            "ens_acc_pct": me["accuracy"] * 100.0,
            "b2_acc_pct": mb["accuracy"] * 100.0,
            "diff_acc_pt": (me["accuracy"] - mb["accuracy"]) * 100.0,
            "ens_f1_pct": me["macro_f1"] * 100.0,
            "b2_f1_pct": mb["macro_f1"] * 100.0,
            "ens_bal_pct": me["balanced_accuracy"] * 100.0,
            "b2_bal_pct": mb["balanced_accuracy"] * 100.0,
            "mcnemar": mcn,
        }
    holm_ps = holm_bonferroni(raw_ps)
    for s, hp in zip(SEEDS, holm_ps):
        b2_per_seed[str(s)]["mcnemar_holm_p"] = hp
    b2_ci = paired_diff_bootstrap_ci(ens_preds_list, b2_preds_list, y_fer, n_boot=2000, seed=0)

    b2_comparison = {
        "per_seed": b2_per_seed,
        "mean_diff_acc_pt": float(np.mean(acc_diffs)),
        "std_diff_acc_pt": float(np.std(acc_diffs, ddof=1)),
        "bootstrap_95ci_diff_acc_pt": list(b2_ci),
        "mean_diff_f1_pt": float(np.mean(f1_diffs)),
        "mean_diff_bal_pt": float(np.mean(bal_diffs)),
    }

    # 2. FER-2013 Per-Class Precision/Recall/F1 (Spatial, S-Oc, 2-net Ensemble)
    def aggregate_per_class(preds_per_seed: list[np.ndarray], y: np.ndarray) -> dict[str, Any]:
        per_seed_cls = [compute_per_class_metrics(y, p) for p in preds_per_seed]
        agg = {}
        for cls_name in (EMOTION_LABELS[i] for i in range(7)):
            ps_v = [d[cls_name]["precision"] for d in per_seed_cls]
            rs_v = [d[cls_name]["recall"] for d in per_seed_cls]
            fs_v = [d[cls_name]["f1"] for d in per_seed_cls]
            agg[cls_name] = {
                "support": per_seed_cls[0][cls_name]["support"],
                "precision": mean_std(ps_v, ddof=1),
                "recall": mean_std(rs_v, ddof=1),
                "f1": mean_std(fs_v, ddof=1),
            }
        return agg

    fer_per_class = {
        "Spatial (v2 50ep)": aggregate_per_class([logits_fer["b0_v2_50ep"][s].argmax(1) for s in SEEDS], y_fer),
        "S-Oc (v4 50ep)": aggregate_per_class([logits_fer["b0_v4_50ep"][s].argmax(1) for s in SEEDS], y_fer),
        "Ensemble Spatial+S-Oc (2-net, raw logit)": aggregate_per_class(ens_preds_list, y_fer),
    }

    # 3. RAF-DB: Load all 9 checkpoints, evaluate raw logit vs softmax fusion (ddof=1 & ddof=0)
    ds_raf, y_raf = load_fer_dataset("rafdb", "test")
    loader_raf = DataLoader(ds_raf, batch_size=128, shuffle=False, num_workers=0)
    raf_logits: dict[str, dict[int, np.ndarray]] = {}
    for v in ("v1", "v2", "v4"):
        raf_logits[v] = {
            s: get_logits(f"rafdb_{v}", f"efficientnet_b0_{v}_rafdb_50ep_ls01", s, "rafdb", "test", loader_raf)
            for s in SEEDS
        }

    raf_singles = {}
    for v in ("v1", "v2", "v4"):
        accs, f1s, bals = [], [], []
        for s in SEEDS:
            m = compute_basic_metrics(y_raf, raf_logits[v][s].argmax(1))
            accs.append(m["accuracy"])
            f1s.append(m["macro_f1"])
            bals.append(m["balanced_accuracy"])
        raf_singles[v] = {
            "accuracy_ddof1": mean_std(accs, ddof=1),
            "accuracy_ddof0": mean_std(accs, ddof=0),
            "macro_f1_ddof1": mean_std(f1s, ddof=1),
            "balanced_accuracy_ddof1": mean_std(bals, ddof=1),
        }

    # 2-net RAF-DB: raw logit vs softmax
    raf_2net_logit_preds, raf_2net_prob_preds = [], []
    raf_logit_m, raf_prob_m, agree_2net = [], [], []
    for s in SEEDS:
        z_ens = 0.5 * raf_logits["v2"][s] + 0.5 * raf_logits["v4"][s]
        p_ens = 0.5 * softmax(raf_logits["v2"][s], axis=1) + 0.5 * softmax(raf_logits["v4"][s], axis=1)
        pz = z_ens.argmax(1)
        pp = p_ens.argmax(1)
        raf_2net_logit_preds.append(pz)
        raf_2net_prob_preds.append(pp)
        raf_logit_m.append(compute_basic_metrics(y_raf, pz))
        raf_prob_m.append(compute_basic_metrics(y_raf, pp))
        agree_2net.append(float((pz == pp).mean() * 100.0))

    # 6-net RAF-DB: raw logit vs softmax
    z6 = 0.5 * np.mean([raf_logits["v2"][s] for s in SEEDS], axis=0) + 0.5 * np.mean([raf_logits["v4"][s] for s in SEEDS], axis=0)
    p6 = 0.5 * np.mean([softmax(raf_logits["v2"][s], axis=1) for s in SEEDS], axis=0) + 0.5 * np.mean([softmax(raf_logits["v4"][s], axis=1) for s in SEEDS], axis=0)
    m_z6 = compute_basic_metrics(y_raf, z6.argmax(1))
    m_p6 = compute_basic_metrics(y_raf, p6.argmax(1))
    agree_6net = float((z6.argmax(1) == p6.argmax(1)).mean() * 100.0)

    def summarize_list_metrics(ms: list[dict[str, float]]) -> dict[str, Any]:
        return {
            "accuracy_ddof1": mean_std([m["accuracy"] for m in ms], ddof=1),
            "accuracy_ddof0": mean_std([m["accuracy"] for m in ms], ddof=0),
            "macro_f1_ddof1": mean_std([m["macro_f1"] for m in ms], ddof=1),
            "balanced_accuracy_ddof1": mean_std([m["balanced_accuracy"] for m in ms], ddof=1),
        }

    raf_per_class = {
        "Spatial (v2)": aggregate_per_class([raf_logits["v2"][s].argmax(1) for s in SEEDS], y_raf),
        "S-Oc (v4)": aggregate_per_class([raf_logits["v4"][s].argmax(1) for s in SEEDS], y_raf),
        "Ensemble S+O (2-net, raw logit)": aggregate_per_class(raf_2net_logit_preds, y_raf),
        "Ensemble S+O (2-net, softmax prob)": aggregate_per_class(raf_2net_prob_preds, y_raf),
    }

    return {
        "b2_vs_2net_fer2013": b2_comparison,
        "fer2013_per_class": fer_per_class,
        "rafdb": {
            "n_test": int(len(y_raf)),
            "singles": raf_singles,
            "two_net_raw_logit": summarize_list_metrics(raf_logit_m),
            "two_net_softmax_prob": summarize_list_metrics(raf_prob_m),
            "two_net_argmax_agreement_pct": {
                "per_seed": agree_2net,
                "mean": float(np.mean(agree_2net)),
            },
            "six_net_raw_logit": {k: v * 100.0 for k, v in m_z6.items()},
            "six_net_softmax_prob": {k: v * 100.0 for k, v in m_p6.items()},
            "six_net_argmax_agreement_pct": agree_6net,
            "per_class": raf_per_class,
        },
    }


# ---------------------------------------------------------------------------
# Phase 1D: FER-2013 Duplicate & Near-Duplicate Audit
# ---------------------------------------------------------------------------
def run_fer2013_duplicates_audit(
    logits_fer: dict[str, dict[int, np.ndarray]],
    y_fer: np.ndarray,
) -> dict[str, Any]:
    def load_raw_split(split: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
        ds = FERDataset(ROOT / "data" / "fer2013", split, transform=None, dataset="fer2013")
        imgs = np.empty((len(ds.samples), 48 * 48), dtype=np.uint8)
        labels = np.empty(len(ds.samples), dtype=np.int64)
        hashes = []
        for idx, (path, lab) in enumerate(ds.samples):
            arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8).reshape(-1)
            imgs[idx] = arr
            labels[idx] = lab
            hashes.append(hashlib.sha256(arr.tobytes()).hexdigest())
        return imgs, labels, hashes

    x_tr, y_tr, h_tr = load_raw_split("train")
    x_val, y_val, h_val = load_raw_split("validation")
    x_te, y_te, h_te = load_raw_split("test")
    assert np.array_equal(y_te, y_fer), "Label ordering mismatch in duplicate audit!"

    tr_hash_map: dict[str, set[int]] = {}
    for h, lab in zip(h_tr, y_tr):
        tr_hash_map.setdefault(h, set()).add(int(lab))
    val_hash_map: dict[str, set[int]] = {}
    for h, lab in zip(h_val, y_val):
        val_hash_map.setdefault(h, set()).add(int(lab))

    exact_in_tr = np.array([h in tr_hash_map for h in h_te], dtype=bool)
    exact_in_val = np.array([h in val_hash_map for h in h_te], dtype=bool)
    exact_in_tr_or_val = exact_in_tr | exact_in_val

    # Label conflict check for exact duplicates in train
    exact_tr_same_label = sum(1 for h, lab in zip(h_te, y_te) if h in tr_hash_map and int(lab) in tr_hash_map[h])
    exact_tr_diff_label = int(exact_in_tr.sum()) - exact_tr_same_label

    # Within-PrivateTest duplicates
    te_seen: dict[str, int] = {}
    within_te_dups = 0
    for h in h_te:
        te_seen[h] = te_seen.get(h, 0) + 1
    within_te_dups = sum(c - 1 for c in te_seen.values() if c > 1)

    # Near-duplicate check via chunked matrix multiplication (zero-mean cosine >= 0.995)
    # and normalized L1 <= 0.01 / <= 0.02 against Training + PublicTest
    x_ref = np.concatenate([x_tr, x_val], axis=0).astype(np.float32) / 255.0
    x_te_f = x_te.astype(np.float32) / 255.0

    # Zero-mean unit-norm vectors for fast cosine similarity
    def znorm(a: np.ndarray) -> np.ndarray:
        c = a - a.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(c, axis=1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        return c / norms

    ref_z = znorm(x_ref)
    te_z = znorm(x_te_f)

    max_cos = np.empty(len(x_te_f), dtype=np.float32)
    min_l1 = np.empty(len(x_te_f), dtype=np.float32)
    chunk = 256
    for start in range(0, len(x_te_f), chunk):
        end = min(len(x_te_f), start + chunk)
        sims = te_z[start:end] @ ref_z.T  # (B, N_ref)
        best_idx = sims.argmax(axis=1)
        max_cos[start:end] = sims[np.arange(end - start), best_idx]
        # Compute exact L1 to the closest cosine neighbor (fast and accurate for near-dups)
        l1_vals = np.abs(x_te_f[start:end] - x_ref[best_idx]).mean(axis=1)
        min_l1[start:end] = l1_vals

    near_l1_001 = exact_in_tr_or_val | (min_l1 <= 0.01)
    near_l1_002 = exact_in_tr_or_val | (min_l1 <= 0.02)
    near_cos_995 = exact_in_tr_or_val | (max_cos >= 0.995)

    def eval_subset(mask: np.ndarray) -> dict[str, Any]:
        y_sub = y_fer[mask]
        v2_accs, v4_accs, b2_accs, ens_accs, gains = [], [], [], [], []
        mcn_ps = []
        for s in SEEDS:
            p2 = logits_fer["b0_v2_50ep"][s][mask].argmax(1)
            p4 = logits_fer["b0_v4_50ep"][s][mask].argmax(1)
            pb = logits_fer["b2_v4_50ep"][s][mask].argmax(1)
            pe = (0.5 * logits_fer["b0_v2_50ep"][s][mask] + 0.5 * logits_fer["b0_v4_50ep"][s][mask]).argmax(1)
            a2, a4, ab, ae = (p2 == y_sub).mean(), (p4 == y_sub).mean(), (pb == y_sub).mean(), (pe == y_sub).mean()
            v2_accs.append(float(a2))
            v4_accs.append(float(a4))
            b2_accs.append(float(ab))
            ens_accs.append(float(ae))
            gains.append(float(ae - max(a2, a4)))
            best_p = p2 if a2 >= a4 else p4
            mcn_ps.append(mcnemar_two_sided(pe, best_p, y_sub)["p"])
        return {
            "n_samples": int(mask.sum()),
            "n_excluded": int((~mask).sum()),
            "spatial_50ep": mean_std(v2_accs, ddof=1),
            "s_oc_50ep": mean_std(v4_accs, ddof=1),
            "b2_50ep": mean_std(b2_accs, ddof=1),
            "ens_2net": mean_std(ens_accs, ddof=1),
            "G_paired_pt": {
                "mean": float(np.mean(gains) * 100.0),
                "std": float(np.std(gains, ddof=1) * 100.0),
                "per_seed": [float(g * 100.0) for g in gains],
            },
            "mcnemar_holm_p": holm_bonferroni(mcn_ps),
        }

    return {
        "counts": {
            "n_train": int(len(x_tr)),
            "n_val": int(len(x_val)),
            "n_test": int(len(x_te)),
            "exact_in_train": int(exact_in_tr.sum()),
            "exact_in_train_same_label": int(exact_tr_same_label),
            "exact_in_train_diff_label": int(exact_tr_diff_label),
            "exact_in_val": int(exact_in_val.sum()),
            "exact_in_train_or_val": int(exact_in_tr_or_val.sum()),
            "within_privatetest_extra_copies": int(within_te_dups),
            "near_dup_l1_le_0.01_or_exact": int(near_l1_001.sum()),
            "near_dup_l1_le_0.02_or_exact": int(near_l1_002.sum()),
            "near_dup_cos_ge_0.995_or_exact": int(near_cos_995.sum()),
        },
        "eval_full": eval_subset(np.ones(len(y_fer), dtype=bool)),
        "eval_exact_dedup": eval_subset(~exact_in_tr_or_val),
        "eval_near_dedup_l1_0.02": eval_subset(~near_l1_002),
        "eval_near_dedup_cos_0.995": eval_subset(~near_cos_995),
    }


def main() -> None:
    t0 = time.time()
    print(f"Device: {DEVICE}", flush=True)

    ds_fer, y_fer = load_fer_dataset("fer2013", "test")
    loader_fer = DataLoader(ds_fer, batch_size=128, shuffle=False, num_workers=0)

    print("=== Caching / loading FER-2013 PrivateTest logits ===", flush=True)
    logits_fer: dict[str, dict[int, np.ndarray]] = {}
    for tag, (run_dir, _, _) in FER_MODELS.items():
        logits_fer[tag] = {
            s: get_logits(tag, run_dir, s, "fer2013", "test", loader_fer)
            for s in SEEDS
        }

    print("=== Running Table 2 Audit  ===", flush=True)
    t2 = run_table2_audit(logits_fer, y_fer)
    (OUT_DIR / "table2_audit.json").write_text(json.dumps(t2, indent=2))

    print("=== Running Table 3 Audit  ===", flush=True)
    t3 = run_table3_audit(logits_fer, y_fer)
    (OUT_DIR / "table3_audit.json").write_text(json.dumps(t3, indent=2))

    print("=== Running B2, RAF-DB & Per-Class Audit (B2 McNemar, RAF-DB, Per-Class) ===", flush=True)
    c3 = run_comment3_audit(logits_fer, y_fer)
    (OUT_DIR / "comment3_audit.json").write_text(json.dumps(c3, indent=2))

    print("=== Running FER-2013 Duplicate Audit ===", flush=True)
    dup = run_fer2013_duplicates_audit(logits_fer, y_fer)
    (OUT_DIR / "fer2013_duplicates_audit.json").write_text(json.dumps(dup, indent=2))

    print(f"\nDONE in {time.time() - t0:.1f}s. Wrote 4 JSONs to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
