"""Regenerate every reported number and figure, in order.

    python scripts/run_all.py              # everything (several hours: soft matting on full SOTS)
    python scripts/run_all.py --quick      # every 20th SOTS image, 10 frames per REVIDE sequence

Expects data/SOTS and data/REVIDE (see README). Run on AC power: runtimes and
FPS are only meaningful when the laptop is not throttled.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    print("\n$ python " + " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small subsets, for a fast end-to-end check")
    args = ap.parse_args()
    sots = ["--stride", "20"] if args.quick else []
    revide = ["--max-frames", "10"] if args.quick else []

    run("-m", "pytest", "-q")

    # Phase 2: single-image DCP on RESIDE SOTS.
    run("-m", "eval.bench_sots", "--root", "data/SOTS", "--workers", "4",
        "--out", "results/phase2/sots", *sots)
    run("-m", "eval.bench_sots", "--root", "data/SOTS", "--workers", "4",
        "--out", "results/phase2/sots", "--ablation", "configs/ablation_sots.yaml", *sots)
    run("-m", "eval.bench_sots", "--root", "data/SOTS", "--workers", "1",
        "--out", "results/phase2/sots_refinement", "--ablation", "configs/refinement_sots.yaml", *sots)
    run("-m", "eval.timing", "--root", "data/SOTS", "--out", "results/phase2/timing.csv",
        *(["--stride", "100"] if args.quick else []))

    # Phase 3: temporal variants on REVIDE.
    run("-m", "eval.bench_revide", "--root", "data/REVIDE", "--out", "results/phase3", *revide)
    run("-m", "eval.video_fps", "--root", "data/REVIDE", "--out", "results/phase3/video_fps.csv")
    run("-m", "dcpvid.diagnose", "--root", "data/REVIDE", "--out", "results/phase3", *revide)

    # Phase 4: failure analysis, mitigation, demonstration material.
    run("-m", "eval.sky_analysis", "--sots", "data/SOTS", "--revide", "data/REVIDE",
        "--out", "results/phase4")
    run("scripts/make_demo.py", "--revide", "data/REVIDE", "--sots", "data/SOTS",
        "--out", "results/phase4/demo")

    run("scripts/make_figures.py")

    # Presentation (.pptx) from the regenerated figures; the PDF is exported by PowerPoint.
    run("presentation/build_deck.py")


if __name__ == "__main__":
    main()
