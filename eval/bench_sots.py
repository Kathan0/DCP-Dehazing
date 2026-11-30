"""Single-image benchmark on RESIDE SOTS, plus the one-factor-at-a-time ablation.

Benchmark:   python -m eval.bench_sots --root data/SOTS --workers 4 --out results/phase2/sots
Ablation:    python -m eval.bench_sots --root data/SOTS --workers 4 --out results/phase2/sots --ablation configs/ablation_sots.yaml
Refinement:  python -m eval.bench_sots --root data/SOTS --workers 1 --out results/phase2/sots_refinement \
                 --ablation configs/refinement_sots.yaml

Runtimes in the `seconds` column are only comparable between runs made with the
same --workers value; use --workers 1 for runtime comparisons.
"""
import argparse
import csv
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from dcp.io import load_config
from dcp.pipeline import dehaze
from eval.datasets import load_pair, sots_pairs
from eval.metrics import all_metrics

FIELDS = ["subset", "image", "psnr", "ssim", "ciede2000", "seconds"]


def select_pairs(root, subset, stride=1, limit=None):
    """Every `stride`-th SOTS pair of `subset`, optionally capped at `limit`."""
    return sots_pairs(root, subset)[::stride][:limit]


def _evaluate(job):
    subset, hazy_path, gt_path, cfg = job
    hazy, gt = load_pair(hazy_path, gt_path)
    start = time.perf_counter()
    J = dehaze(hazy, cfg)["J"]
    seconds = time.perf_counter() - start
    return {"subset": subset, "image": hazy_path.name, **all_metrics(J, gt), "seconds": seconds}


def run(root, subsets, cfg, out_csv, stride=1, limit=None, workers=1):
    """Dehaze the selected SOTS images with `cfg`, write per-image rows, return per-subset means."""
    jobs = [(s, h, g, cfg) for s in subsets for h, g in select_pairs(root, s, stride, limit)]
    if workers > 1:
        with Pool(workers) as pool:
            rows = pool.map(_evaluate, jobs, chunksize=4)
    else:
        rows = [_evaluate(job) for job in jobs]

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return {s: {k: float(np.mean([r[k] for r in rows if r["subset"] == s]))
                for k in FIELDS[2:]} for s in subsets}


def ablation(root, subsets, base_cfg, factors, out_dir, **run_kwargs):
    """Vary one factor at a time around `base_cfg`; write a summary CSV.

    Settings that coincide with the base config (e.g. patch=15) are evaluated
    once and reused for every factor.
    """
    out_dir = Path(out_dir)
    cache, summary = {}, []
    for factor, values in factors.items():
        for value in values:
            cfg = load_config(overrides={**base_cfg, factor: value})
            key = json.dumps(cfg, sort_keys=True)
            if key not in cache:
                cache[key] = run(root, subsets, cfg, out_dir / f"{factor}={value}.csv", **run_kwargs)
            for subset, m in cache[key].items():
                summary.append({"factor": factor, "value": value, "subset": subset, **m})
                print(f"{factor}={value} [{subset}] " +
                      " ".join(f"{k}={v:.4f}" for k, v in m.items()), flush=True)

    with open(out_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["factor", "value", "subset"] + FIELDS[2:])
        writer.writeheader()
        writer.writerows(summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="SOTS root containing indoor/ and outdoor/")
    ap.add_argument("--subsets", nargs="+", default=["indoor", "outdoor"])
    ap.add_argument("--config", help="YAML merged over configs/default.yaml")
    ap.add_argument("--ablation", help="YAML with a `factors` mapping")
    ap.add_argument("--out", default="results/phase2/sots")
    ap.add_argument("--stride", type=int, default=1, help="use every N-th image per subset")
    ap.add_argument("--limit", type=int, help="use at most N images per subset")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run_kwargs = {"stride": args.stride, "limit": args.limit, "workers": args.workers}
    if args.ablation:
        with open(args.ablation) as f:
            factors = yaml.safe_load(f)["factors"]
        ablation(args.root, args.subsets, cfg, factors, Path(args.out) / "ablation", **run_kwargs)
    else:
        means = run(args.root, args.subsets, cfg, Path(args.out) / "benchmark.csv", **run_kwargs)
        for subset, m in means.items():
            print(f"[{subset}] " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))


if __name__ == "__main__":
    main()
