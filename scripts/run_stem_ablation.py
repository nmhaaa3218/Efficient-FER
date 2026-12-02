#!/usr/bin/env python
"""Resumable Stem-Initialization Ablation Runner (Online Supplement Table S2).

Compares 3 stem adaptations on EfficientNet-B0 (Spatial-Occlusion v4, 50ep, LS=0.1, 3 seeds):
  1. random     (existing baseline: runs/efficientnet_b0_v4_fer2013_50ep_ls01)
  2. mean       (pretrained RGB stem averaged across dim=1 -> Conv3x3(1,32))
  3. rgb_repeat (pretrained 3-ch RGB stem with 3x replicated grayscale input)

Features:
  - Per-seed resumable: skips any seed_<seed>.pth already present on disk.
  - --profile-only: profiles fvcore FLOPs, parameter count, and single-threaded ONNX
    Runtime CPU latency (50 warmup, 500 passes) without training, writing
    results/revision/stem_profile.json.
  - Full evaluation writes results/revision/stem_ablation.json with Acc, Macro F1,
    Bal Acc (3-seed mean +/- std, ddof=1) and paired McNemar+Holm vs random stem.

Usage:
  .venv/bin/python scripts/run_stem_ablation.py --profile-only
  .venv/bin/python scripts/run_stem_ablation.py --variants mean rgb_repeat --seeds 42 43 44
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fvcore.nn import FlopCountAnalysis
from scipy.stats import binom
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

from fer.config import Config
from fer.data.datasets import FERDataset
from fer.data.loaders import build_loaders
from fer.models.factory import get_model
from fer.training.losses import build_criterion
from fer.training.trainer import Trainer
from fer.utils import set_seed
from fer.utils.device import get_device, to_device

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_MAP = {
    "random": ROOT / "configs" / "train" / "efficientnet_b0_v4_fer2013_50ep_ls01.yaml",
    "mean": ROOT / "configs" / "train" / "efficientnet_b0_v4_fer2013_50ep_ls01_stem_mean.yaml",
    "rgb_repeat": ROOT / "configs" / "train" / "efficientnet_b0_v4_fer2013_50ep_ls01_stem_rgbrep.yaml",
}

RUN_DIR_MAP = {
    "random": ROOT / "runs" / "efficientnet_b0_v4_fer2013_50ep_ls01",
    "mean": ROOT / "runs" / "efficientnet_b0_v4_fer2013_50ep_ls01_stem_mean",
    "rgb_repeat": ROOT / "runs" / "efficientnet_b0_v4_fer2013_50ep_ls01_stem_rgb_repeat",
}


def profile_stem_variants() -> dict[str, Any]:
    """Profile fvcore FLOPs, params, and single-threaded ONNX CPU latency."""
    import onnxruntime as ort

    x_dummy = torch.randn(1, 1, 48, 48)
    x_np = x_dummy.numpy().astype(np.float32)
    results: dict[str, Any] = {}

    for variant in ("random", "mean", "rgb_repeat"):
        m = get_model("efficientnet_b0", num_classes=7, in_channels=1, pretrained=False, stem_init=variant).eval()
        # Disable stochastic depth for deterministic fvcore FLOPs
        for mod in m.modules():
            if hasattr(mod, "p") and mod.__class__.__name__ == "StochasticDepth":
                mod.p = 0.0
        flops = FlopCountAnalysis(m, x_dummy).total()
        params = sum(p.numel() for p in m.parameters())

        # Export ONNX and benchmark single-threaded CPU latency
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / f"b0_{variant}.onnx"
            torch.onnx.export(
                m,
                x_dummy,
                str(onnx_path),
                input_names=["input"],
                output_names=["logits"],
                opset_version=17,
                do_constant_folding=True,
            )
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(onnx_path), sess_opts, providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            for _ in range(50):
                sess.run(None, {inp_name: x_np})
            times_ms = []
            for _ in range(500):
                t0 = time.perf_counter()
                sess.run(None, {inp_name: x_np})
                times_ms.append((time.perf_counter() - t0) * 1000.0)

        results[variant] = {
            "params": int(params),
            "params_m": round(params / 1e6, 4),
            "flops": int(flops),
            "gflops": round(flops / 1e9, 6),
            "onnx_cpu_ms_mean": round(float(np.mean(times_ms)), 4),
            "onnx_cpu_ms_std": round(float(np.std(times_ms, ddof=1)), 4),
            "onnx_cpu_ms_p50": round(float(np.median(times_ms)), 4),
        }
        print(
            f"  [{variant}] params={params/1e6:.3f}M  GFLOPs={flops/1e9:.5f}  "
            f"ONNX CPU={np.mean(times_ms):.3f} ± {np.std(times_ms, ddof=1):.3f} ms",
            flush=True,
        )

    out_path = OUT_DIR / "stem_profile.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}", flush=True)
    return results


def smoke_test_mps() -> None:
    """Verify 1-batch forward + backward on MPS/CPU for mean and rgb_repeat."""
    device = get_device("auto")
    x = torch.randn(4, 1, 48, 48, device=device)
    y = torch.tensor([0, 1, 2, 3], device=device)
    crit = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    for variant in ("mean", "rgb_repeat"):
        m = get_model("efficientnet_b0", num_classes=7, in_channels=1, pretrained=False, stem_init=variant).to(device)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
        opt.zero_grad()
        loss = crit(m(x), y)
        loss.backward()
        opt.step()
        print(f"  smoke test [{variant}] on {device}: loss={loss.item():.4f} OK", flush=True)


def train_variant_seeds(variant: str, seeds: list[int]) -> None:
    cfg = Config.from_yaml(CONFIG_MAP[variant])
    device = get_device(cfg.train.device)
    criterion = build_criterion(
        cfg.data.label_mode, cfg.train.label_smoothing, cfg.model.num_classes, loss_type=cfg.train.loss_type
    )
    trainer = Trainer(cfg.train, device, criterion, cfg.model.num_classes, aug=cfg.aug, label_mode=cfg.data.label_mode)

    out_root = RUN_DIR_MAP[variant]
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "config.yaml").write_text(CONFIG_MAP[variant].read_text())

    for seed in seeds:
        ckpt = out_root / f"seed_{seed}.pth"
        if ckpt.exists():
            print(f"  [SKIP] {ckpt} already exists.", flush=True)
            continue
        print(f"=== Training {variant} seed={seed} ({cfg.train.epochs} epochs) on {device} ===", flush=True)
        t0 = time.time()
        set_seed(seed)
        model = to_device(
            get_model(
                cfg.model.name,
                cfg.model.num_classes,
                cfg.model.in_channels,
                cfg.model.pretrained,
                eca=cfg.model.eca,
                stem_init=cfg.model.stem_init,
            ),
            device,
        )
        train_loader = build_loaders(cfg, device, "train")
        valid_loader = build_loaders(cfg, device, "validation")
        history = trainer.train(model, train_loader, valid_loader, lr=cfg.train.lr, tb_logger=None)
        tmp_ckpt = out_root / f".seed_{seed}.pth.tmp"
        torch.save(model.state_dict(), tmp_ckpt)
        tmp_ckpt.replace(ckpt)
        (out_root / f"seed_{seed}_history.json").write_text(json.dumps(history))
        print(f"  Saved {ckpt} in {(time.time() - t0)/60:.1f} min", flush=True)


def mcnemar_two_sided(a_pred: np.ndarray, b_pred: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    n10 = int(((a_pred == y) & (b_pred != y)).sum())
    n01 = int(((a_pred != y) & (b_pred == y)).sum())
    n = n10 + n01
    p = 1.0 if n == 0 else float(min(1.0, 2.0 * binom.cdf(min(n10, n01), n, 0.5)))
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


def evaluate_all(seeds: list[int]) -> dict[str, Any]:
    device = get_device("auto")
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    ds = FERDataset(ROOT / "data" / "fer2013", "test", transform=tfm, dataset="fer2013")
    labels = np.array([y for _, y in ds.samples], dtype=np.int64)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)

    preds_by_variant: dict[str, dict[int, np.ndarray]] = {}
    summary: dict[str, Any] = {}

    for variant in ("random", "mean", "rgb_repeat"):
        run_dir = RUN_DIR_MAP[variant]
        per_seed = {}
        accs, f1s, bals = [], [], []
        preds_by_variant[variant] = {}
        for seed in seeds:
            ckpt = run_dir / f"seed_{seed}.pth"
            if not ckpt.exists():
                continue
            m = get_model("efficientnet_b0", num_classes=7, in_channels=1, pretrained=False, stem_init=variant)
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "model" in sd:
                sd = sd["model"]
            m.load_state_dict(sd)
            m = m.to(device).eval()
            chunks = []
            with torch.no_grad():
                for x, _ in loader:
                    chunks.append(m(x.to(device)).cpu().numpy())
            preds = np.concatenate(chunks, axis=0).argmax(1)
            preds_by_variant[variant][seed] = preds
            acc = float((preds == labels).mean())
            mf1 = float(f1_score(labels, preds, average="macro", zero_division=0))
            bal = float(balanced_accuracy_score(labels, preds))
            per_seed[str(seed)] = {"acc_pct": acc * 100.0, "macro_f1_pct": mf1 * 100.0, "bal_acc_pct": bal * 100.0}
            accs.append(acc * 100.0)
            f1s.append(mf1 * 100.0)
            bals.append(bal * 100.0)
        if accs:
            ddof = 1 if len(accs) > 1 else 0
            summary[variant] = {
                "n_seeds": len(accs),
                "per_seed": per_seed,
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs, ddof=ddof)),
                "macro_f1_mean": float(np.mean(f1s)),
                "macro_f1_std": float(np.std(f1s, ddof=ddof)),
                "bal_acc_mean": float(np.mean(bals)),
                "bal_acc_std": float(np.std(bals, ddof=ddof)),
            }

    # Paired McNemar vs random baseline
    mcnemar_vs_random: dict[str, Any] = {}
    for variant in ("mean", "rgb_repeat"):
        common = [s for s in seeds if s in preds_by_variant.get("random", {}) and s in preds_by_variant.get(variant, {})]
        if not common:
            continue
        raw_ps = []
        per_s = {}
        for s in common:
            res = mcnemar_two_sided(preds_by_variant[variant][s], preds_by_variant["random"][s], labels)
            per_s[str(s)] = res
            raw_ps.append(res["p"])
        for s, hp in zip(common, holm_bonferroni(raw_ps)):
            per_s[str(s)]["holm_p"] = hp
        mcnemar_vs_random[variant] = per_s

    out = {"summary": summary, "mcnemar_vs_random": mcnemar_vs_random}
    out_path = OUT_DIR / "stem_ablation.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Resumable Stem-Initialization Ablation")
    p.add_argument("--profile-only", action="store_true", help="Only profile FLOPs/ONNX latency + MPS smoke test")
    p.add_argument("--variants", nargs="+", default=["mean", "rgb_repeat"], choices=["mean", "rgb_repeat"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = p.parse_args()

    print("=== Profiling Stem Variants (fvcore + ONNX Runtime CPU) ===", flush=True)
    profile_stem_variants()

    if args.profile_only:
        print("=== Running 1-batch MPS/CPU Smoke Test ===", flush=True)
        smoke_test_mps()
        return

    for variant in args.variants:
        train_variant_seeds(variant, args.seeds)

    print("=== Evaluating All Available Stem Checkpoints ===", flush=True)
    evaluate_all(args.seeds)


if __name__ == "__main__":
    main()
