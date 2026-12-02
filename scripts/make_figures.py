"""Figures and Markdown summary tables from the benchmark CSVs.

    python scripts/make_figures.py

Reads results/phase2/ (SOTS), results/phase3/ (REVIDE) and results/phase4/
(failure analysis); for each phase whose
results exist, writes figures to <phase>/figures/ and a <phase>/summary.md.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dcp.io import load_config  # noqa: E402

RESULTS = Path("results")
TITLES = {"phase2": "Phase 2 results: single-image DCP on SOTS",
          "phase3": "Phase 3 results: temporal variants on REVIDE",
          "phase4": "Phase 4 results: bright, colourless regions and one mitigation"}

# Reference palette (light mode): categorical slots 1-3, plus text/grid tokens.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
})

SUBSETS = ["indoor", "outdoor"]
SUBSET_COLORS = {"indoor": SERIES[0], "outdoor": SERIES[1]}
METHOD_LABELS = {"none": "None (raw t)", "soft_matting": "Soft matting",
                 "guided": "Guided filter", "fast_guided": "Fast guided filter"}
NUMERIC_FACTORS = {"patch", "omega", "t0"}
DEVICES = ["cuda", "cpu"]
DEVICE_COLORS = {"cuda": SERIES[0], "cpu": SERIES[1]}
DEVICE_LABELS = {"cuda": "GPU", "cpu": "CPU"}
VARIANT_COLORS = {"V1": SERIES[0], "V2": SERIES[1], "V3": SERIES[2]}


# ----------------------------------------------------------------------------- helpers

def read_rows(path):
    """CSV rows with every numeric-looking value converted to float."""
    def convert(value):
        try:
            return float(value)
        except ValueError:
            return value
    with open(path) as f:
        return [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(f)]


def markdown_table(rows, columns):
    """columns: list of (header, key, format spec), e.g. ("PSNR", "psnr", ".2f")."""
    def cell(row, key, spec):
        value = row[key]
        return format(value, spec) if spec and isinstance(value, float) else str(value)
    lines = ["| " + " | ".join(h for h, _, _ in columns) + " |",
             "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(r, k, s) for _, k, s in columns) + " |" for r in rows]
    return "\n".join(lines)


def save(fig, path, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


QUALITY = [("PSNR ↑", "psnr", ".2f"), ("SSIM ↑", "ssim", ".4f"), ("CIEDE2000 ↓", "ciede2000", ".2f")]


# ----------------------------------------------------------------------------- phase 2 (SOTS)

def refinement_tradeoff(quality, timing, path):
    """Full-set PSNR vs median runtime, one panel per SOTS subset. GPU and CPU give
    the same output, so each method is a pair of points joined by a line."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, subset in zip(axes, SUBSETS):
        psnr = {r["value"]: r["psnr"] for r in quality if r["subset"] == subset}
        secs = {(r["device"], r["refine"]): r["median_seconds"]
                for r in timing if r["subset"] == subset}
        for method, y in psnr.items():
            xs = [secs[(d, method)] for d in DEVICES if (d, method) in secs]
            ax.plot(xs, [y] * len(xs), color=GRID, lw=1.5, zorder=1)
            # Guided and fast guided have almost equal PSNR, so label them on opposite
            # sides: fast guided left of its GPU point, the others right of their CPU point.
            if method == "fast_guided":
                ax.annotate(METHOD_LABELS[method], (min(xs), y), xytext=(-8, 0),
                            textcoords="offset points", fontsize=9, color=TEXT, ha="right", va="center")
            else:
                ax.annotate(METHOD_LABELS[method], (max(xs), y), xytext=(8, 0),
                            textcoords="offset points", fontsize=9, color=TEXT, ha="left", va="center")
        for device in DEVICES:
            points = [(secs[(device, m)], y) for m, y in psnr.items() if (device, m) in secs]
            ax.scatter(*zip(*points), s=64, color=DEVICE_COLORS[device], edgecolor=SURFACE,
                       linewidth=2, zorder=3, label=DEVICE_LABELS[device])
        ax.set_xscale("log")
        ax.set_xlabel("Median runtime per image (s, log scale)")
        ax.set_ylabel("Mean PSNR on full SOTS (dB)")
        ax.set_title(f"SOTS {subset}")
        left, right = ax.get_xlim()
        ax.set_xlim(left / 20, right * 20)  # room for the labels on both sides
        ax.margins(y=0.25)
    axes[0].legend(loc="lower right")
    save(fig, path, "Transmission refinement: quality vs runtime")


def ablation_panels(rows, path, metric, label):
    """One panel per ablated factor; indoor and outdoor as two series."""
    defaults = load_config()
    factors = list(dict.fromkeys(r["factor"] for r in rows))
    fig, axes = plt.subplots(1, len(factors), figsize=(3.1 * len(factors), 3.6), sharey=True)
    for ax, factor in zip(axes, factors):
        values = list(dict.fromkeys(r["value"] for r in rows if r["factor"] == factor))
        for subset in SUBSETS:
            by_value = {r["value"]: r[metric] for r in rows
                        if r["factor"] == factor and r["subset"] == subset}
            ax.plot(range(len(values)), [by_value[v] for v in values],
                    "-o" if factor in NUMERIC_FACTORS else "o", color=SUBSET_COLORS[subset],
                    lw=1.5, ms=7, markeredgecolor=SURFACE, markeredgewidth=1.5, label=subset)
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([f"{v:g}" if isinstance(v, float) else v for v in values])
        for tick, v in zip(ax.get_xticklabels(), values):
            if str(v) == str(defaults[factor]) or v == defaults[factor]:
                tick.set_fontweight("bold")
                tick.set_color(TEXT)
        ax.set_title(factor)
        ax.margins(x=0.15)
    axes[0].set_ylabel(label)
    axes[-1].legend(loc="lower right")
    save(fig, path, f"One-factor-at-a-time ablation on SOTS ({label}; default value in bold)")


def phase2(folder):
    sections = []
    bench = folder / "sots" / "benchmark.csv"
    if bench.exists():
        rows = read_rows(bench)
        means = [{"subset": s, **{k: sum(r[k] for r in rows if r["subset"] == s) /
                                  sum(r["subset"] == s for r in rows)
                                  for _, k, _ in QUALITY}} for s in SUBSETS]
        sections.append("## Default configuration (full SOTS)\n\n" +
                        markdown_table(means, [("subset", "subset", "")] + QUALITY))

    refinement = folder / "sots_refinement" / "ablation" / "summary.csv"
    if refinement.exists():
        rows = read_rows(refinement)
        sections.append("## Refinement methods (full SOTS)\n\n" + markdown_table(
            rows, [("refine", "value", ""), ("subset", "subset", "")] + QUALITY))
        timing = folder / "timing.csv"
        if timing.exists():
            timing_rows = read_rows(timing)
            refinement_tradeoff(rows, timing_rows, folder / "figures" / "refinement_tradeoff.png")
            for r in timing_rows:
                r["ms"] = r["median_seconds"] * 1000
            sections.append("## Runtime (median per image, warm device, on AC power)\n\n" +
                            markdown_table(timing_rows, [("subset", "subset", ""),
                                                         ("device", "device", ""),
                                                         ("refine", "refine", ""),
                                                         ("ms / image", "ms", ".1f")]))

    ablation = folder / "sots" / "ablation" / "summary.csv"
    if ablation.exists():
        rows = read_rows(ablation)
        ablation_panels(rows, folder / "figures" / "ablation_psnr.png", "psnr", "Mean PSNR (dB)")
        ablation_panels(rows, folder / "figures" / "ablation_ssim.png", "ssim", "Mean SSIM")
        sections.append("## One-factor-at-a-time ablation (full SOTS)\n\n" + markdown_table(
            rows, [("factor", "factor", ""), ("value", "value", "g"), ("subset", "subset", "")] + QUALITY))
    return sections


# ----------------------------------------------------------------------------- phase 3 (REVIDE)

def fidelity_vs_stability(summary, path):
    """Mean PSNR against the normalized flicker index for every run; V1-V3 are
    lines through their smoothing values, V0 and the hazy input are single points."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.axvline(1.0, color=TEXT_2, lw=1, ls="--", zorder=1)
    ax.annotate("as stable as the clean video", (1.0, 1.0), xycoords=("data", "axes fraction"),
                xytext=(4, -12), textcoords="offset points", fontsize=8, color=TEXT_2)

    for variant, color in VARIANT_COLORS.items():
        runs = sorted((r for r in summary if r["variant"] == variant), key=lambda r: r["smoothing"])
        xs, ys = [r["flicker_index"] for r in runs], [r["psnr"] for r in runs]
        ax.plot(xs, ys, "-o", color=color, lw=1.5, ms=7, markeredgecolor=SURFACE,
                markeredgewidth=1.5, label=variant, zorder=3)
        for r in runs:
            ax.annotate(f"{r['smoothing']:g}", (r["flicker_index"], r["psnr"]), xytext=(6, -3),
                        textcoords="offset points", fontsize=8, color=TEXT_2)

    for variant, marker, label in (("V0", "s", "V0 (per-frame)"), ("input", "D", "hazy input")):
        r = next(r for r in summary if r["variant"] == variant)
        ax.scatter(r["flicker_index"], r["psnr"], marker=marker, s=60, color=TEXT,
                   edgecolor=SURFACE, linewidth=1.5, zorder=4, label=label)

    ax.set_xlabel("Normalized flicker index (lower is more stable)")
    ax.set_ylabel("Mean per-frame PSNR (dB)")
    ax.legend(loc="best", title="numbers = smoothing α = β", title_fontsize=8)
    save(fig, path, "REVIDE: fidelity vs temporal stability")


def flicker_by_haze(rows, path):
    """Flicker (relative to the clean video) per transmission quartile, measured on
    the fixed-A run, against what 1/t amplification of the input alone predicts."""
    means = sorted((r for r in rows if r["sequence"] == "mean"), key=lambda r: r["mean_t"])
    ts = [r["mean_t"] for r in means]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.axhline(1.0, color=TEXT_2, lw=1, ls="--", zorder=1)
    ax.annotate("clean video", (0.0, 1.0), xycoords=("axes fraction", "data"),
                xytext=(4, 4), textcoords="offset points", fontsize=8, color=TEXT_2, ha="left")
    for key, label, color in (("dehazed_vs_clean", "dehazed (A frozen)", SERIES[0]),
                              ("predicted_vs_clean", "predicted: input change / t", SERIES[1]),
                              ("input_vs_clean", "hazy input", SERIES[2])):
        ax.plot(ts, [r[key] for r in means], "-o", color=color, lw=1.5, ms=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label, zorder=3)
    ax.set_xlabel("Mean transmission t in the quartile (left = densest haze)")
    ax.set_ylabel("Frame-to-frame change / clean video's")
    ax.set_ylim(bottom=0)
    ax.legend(loc="best")
    save(fig, path, "REVIDE: flicker grows where the haze is dense")


def phase3(folder):
    sections = []
    summary = folder / "revide_summary.csv"
    if summary.exists():
        rows = read_rows(summary)
        fidelity_vs_stability(rows, folder / "figures" / "fidelity_vs_stability.png")
        sections.append("## Temporal variants (REVIDE Test, mean over sequences)\n\n" + markdown_table(
            rows, [("variant", "variant", ""), ("α = β", "smoothing", "g"),
                   ("PSNR ↑", "psnr", ".2f"), ("SSIM ↑", "ssim", ".4f"),
                   ("flicker index ↓", "flicker_index", ".3f"),
                   ("ROI std (grey levels)", "roi_std", ".2f"),
                   ("ROI std, clean video", "roi_std_gt", ".2f")]))

    fps = folder / "video_fps.csv"
    if fps.exists():
        rows = read_rows(fps)
        sections.append(f"## Throughput ({rows[0]['sequence']}, {rows[0]['frame_size']} frames, "
                        "on AC power)\n\n" + markdown_table(
                            rows, [("device", "device", ""), ("variant", "variant", ""),
                                   ("FPS", "fps", ".1f")]))

    diagnosis = folder / "flicker_diagnosis.csv"
    if diagnosis.exists():
        rows = read_rows(diagnosis)
        sections.append("## Flicker diagnosis (shares of V0's excess flicker)\n\n" + markdown_table(
            rows, [("sequence", "sequence", ""), ("A jitter", "A_jitter", ".4f"),
                   ("flicker V0", "flicker_baseline", ".3f"),
                   ("fixed A", "flicker_fixed_A", ".3f"),
                   ("fixed A + stable T", "flicker_fixed_A_stable_T", ".3f"),
                   ("same, clean-video flow", "flicker_fixed_A_stable_T_gt_flow", ".3f"),
                   ("share A", "share_A", ".2f"), ("share T", "share_T", ".2f"),
                   ("share T, clean flow", "share_T_gt_flow", ".2f"),
                   ("residual", "share_residual", ".2f"),
                   ("clip-flip px", "clip_flip_fraction", ".3f"),
                   ("residual on clip flips", "residual_flicker_on_clip_flips", ".2f")]))

    by_haze = folder / "flicker_by_transmission.csv"
    if by_haze.exists():
        rows = read_rows(by_haze)
        flicker_by_haze(rows, folder / "figures" / "flicker_by_transmission.png")
        sections.append("## Flicker by transmission quartile (A frozen; relative to the clean video)\n\n"
                        + markdown_table(
                            [r for r in rows if r["sequence"] == "mean"],
                            [("quartile", "bin", ".0f"), ("t range", "t_low", ".2f"),
                             ("to", "t_high", ".2f"), ("mean t", "mean_t", ".2f"),
                             ("hazy input", "input_vs_clean", ".2f"),
                             ("predicted (input / t)", "predicted_vs_clean", ".2f"),
                             ("dehazed", "dehazed_vs_clean", ".2f")]))
    return sections


# ----------------------------------------------------------------------------- phase 4 (failure analysis)

DATASETS = ["SOTS outdoor", "SOTS indoor", "REVIDE"]
SKY_BINS = [0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 1.0]


def binned_means(xs, ys):
    """Mean y in each sky-fraction bin that has at least 5 points: (bin centres, means)."""
    centres, means = [], []
    for lo, hi in zip(SKY_BINS[:-1], SKY_BINS[1:]):
        inside = [y for x, y in zip(xs, ys) if lo <= x < hi]
        if len(inside) >= 5:
            centres.append((lo + hi) / 2)
            means.append(sum(inside) / len(inside))
    return centres, means


def psnr_vs_sky_fraction(rows, floor, path):
    """Top: baseline PSNR vs sky fraction (the failure). Bottom: PSNR change from
    raising the floor to `floor`, inside the regions only vs everywhere."""
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(13, 7.5), sharex=True)
    for col, dataset in enumerate(DATASETS):
        base = {r["image"]: r for r in rows if r["dataset"] == dataset and r["setting"] == "baseline"}
        xs = [r["sky_fraction"] for r in base.values()]

        ax = axes[0, col]
        ys = [r["psnr"] for r in base.values()]
        ax.scatter(xs, ys, s=10, color=SERIES[0], alpha=0.35, linewidth=0)
        ax.plot(*binned_means(xs, ys), "-o", color=TEXT, lw=1.5, ms=5, label="bin mean")
        ax.set_title(dataset)
        ax.set_ylabel("DCP PSNR (dB)" if col == 0 else "")

        ax = axes[1, col]
        ax.axhline(0, color=TEXT_2, lw=1)
        for setting, color, label in (("targeted", SERIES[1], "floor raised in detected regions"),
                                      ("global", SERIES[0], "floor raised everywhere (control)")):
            gain = {r["image"]: r["psnr"] - base[r["image"]]["psnr"] for r in rows
                    if r["dataset"] == dataset and r["setting"] == setting and r["floor"] == floor}
            ys = [gain[name] for name in base]
            ax.scatter(xs, ys, s=8, color=color, alpha=0.25, linewidth=0)
            ax.plot(*binned_means(xs, ys), "-o", color=color, lw=2, ms=5, label=label)
        ax.set_xlabel("Fraction of image that is bright and colourless")
        ax.set_ylabel(f"PSNR change at t0 = {floor:g} (dB)" if col == 0 else "")
    axes[0, 0].legend(loc="lower left")
    axes[1, 0].legend(loc="upper left", fontsize=8)
    save(fig, path, "DCP fails on bright, colourless regions; does a targeted floor fix it?")


def floor_sweep(rows, path):
    """Mean PSNR against the floor value, targeted vs global, per dataset."""
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(13, 3.8))
    for ax, dataset in zip(axes, DATASETS):
        data = [r for r in rows if r["dataset"] == dataset]
        baseline = [r["psnr"] for r in data if r["setting"] == "baseline"]
        ax.axhline(sum(baseline) / len(baseline), color=TEXT_2, lw=1, ls="--", label="baseline (t0 = 0.1)")
        for setting, color, label in (("targeted", SERIES[1], "targeted"), ("global", SERIES[0], "global")):
            floors = sorted({r["floor"] for r in data if r["setting"] == setting})
            means = [sum(r["psnr"] for r in data if r["setting"] == setting and r["floor"] == f) /
                     sum(1 for r in data if r["setting"] == setting and r["floor"] == f) for f in floors]
            ax.plot(floors, means, "-o", color=color, lw=1.5, ms=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=label)
        ax.set_title(dataset)
        ax.set_xlabel("Transmission floor t0")
    axes[0].set_ylabel("Mean PSNR (dB)")
    axes[0].legend(loc="best", fontsize=8)
    save(fig, path, "Raising the transmission floor: inside detected regions vs everywhere")


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    return cov / (sx * sy)


def phase4(folder):
    sections = []
    analysis = folder / "sky_analysis.csv"
    if not analysis.exists():
        return sections
    rows = read_rows(analysis)
    floor = load_config()["sky_mitigation"]["t0"]
    psnr_vs_sky_fraction(rows, floor, folder / "figures" / "psnr_vs_sky_fraction.png")
    floor_sweep(rows, folder / "figures" / "floor_sweep.png")

    failure = []
    for dataset in DATASETS:
        base = [r for r in rows if r["dataset"] == dataset and r["setting"] == "baseline"]
        xs, ys = [r["sky_fraction"] for r in base], [r["psnr"] for r in base]
        heavy = [r["psnr"] for r in base if r["sky_fraction"] >= 0.3]
        light = [r["psnr"] for r in base if r["sky_fraction"] < 0.1]
        failure.append({"dataset": dataset, "images": len(base), "mean_sky": sum(xs) / len(xs),
                        "r": pearson(xs, ys),
                        "light": sum(light) / len(light) if light else float("nan"),
                        "heavy": sum(heavy) / len(heavy) if heavy else float("nan")})
    sections.append("## Failure: DCP PSNR against the bright, colourless fraction\n\n" + markdown_table(
        failure, [("dataset", "dataset", ""), ("images", "images", ".0f"),
                  ("mean fraction", "mean_sky", ".2f"), ("Pearson r (fraction, PSNR)", "r", ".2f"),
                  ("PSNR, fraction < 0.1", "light", ".2f"), ("PSNR, fraction ≥ 0.3", "heavy", ".2f")]))

    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["setting"], r["floor"]), []).append(r)
    means = [{"dataset": d, "setting": s, "floor": f,
              **{k: sum(r[k] for r in g if r[k] == r[k]) / max(sum(1 for r in g if r[k] == r[k]), 1)
                 for k in ("psnr", "psnr_sky", "psnr_rest")}}
             for (d, s, f), g in groups.items()]
    means.sort(key=lambda r: (DATASETS.index(r["dataset"]), r["setting"] != "baseline", r["setting"], r["floor"]))
    sections.append("## Mitigation: mean PSNR by setting (inside / outside the detected regions)\n\n"
                    + markdown_table(means, [("dataset", "dataset", ""), ("setting", "setting", ""),
                                             ("t0", "floor", "g"), ("PSNR", "psnr", ".2f"),
                                             ("PSNR in regions", "psnr_sky", ".2f"),
                                             ("PSNR elsewhere", "psnr_rest", ".2f")]))
    return sections


# ----------------------------------------------------------------------------- main

def main():
    for name, build in (("phase2", phase2), ("phase3", phase3), ("phase4", phase4)):
        folder = RESULTS / name
        if not folder.exists():
            continue
        sections = build(folder)
        if sections:
            text = f"# {TITLES[name]}\n\n" + "\n\n".join(sections) + "\n"
            (folder / "summary.md").write_text(text, encoding="utf-8")
            print(f"wrote {folder / 'summary.md'} and {folder / 'figures'}")


if __name__ == "__main__":
    main()
