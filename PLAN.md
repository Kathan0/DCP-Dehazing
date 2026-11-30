# Implementation Plan — DCP Haze Removal with a Temporally Consistent Video Extension

This plan is derived solely from `Proposal.pdf`. Where the proposal is silent, a default is chosen and listed in [Section 5](#5-gaps-in-the-proposal-and-chosen-defaults).

---

## 0. Conventions

- **Images:** `float32` RGB, shape H×W×3, values in [0, 1]. OpenCV reads BGR, so conversion happens in the I/O layer and nowhere else.
- **Intermediates:** every stage is a pure function. `dcp.pipeline.dehaze()` returns a dict `{dark, A, t_raw, t_refined, J, depth}` (Deliverable 1).
- **Parameters:** all live in YAML configs; nothing is hard-coded. Proposal defaults: patch = 15, ω = 0.95, top fraction = 0.1%, t₀ = 0.1.
- **Compute backend (deviation from the proposal, at the team's request):** every pipeline stage runs on PyTorch tensors, used purely as a GPU array library (no learned components). `device: auto | cuda | cpu` in the config selects the device, and the tests check that GPU and CPU outputs agree. NumPy is used only at the I/O boundary. CuPy was tried first but is blocked on the development machine by Windows Smart App Control.
- **Library use:** restricted to the "Library" rows of proposal Table 3.3 — OpenCV I/O / optical flow / `cv2.remap`, scikit-image metrics — plus PyTorch as the array backend. The CG solver is our own implementation, replacing SciPy's. OpenCV's `erode` and `guidedFilter` are used **only** in tests as references.

## 1. Repository Layout

```
dcp/                      # single-image pipeline
  min_filter.py           # van Herk / Gil–Werman O(N) sliding min (separable: rows, then cols)
  dark_channel.py         # Eq. 2
  atmosphere.py           # A estimation: top-0.1% dark channel → brightest pixel (+ ablation variant)
  transmission.py         # Eq. 3 (raw t̃)
  box_filter.py           # integral-image box mean, border-normalized
  guided_filter.py        # guided filter + fast (subsampled) guided filter
  soft_matting.py         # matting Laplacian assembly + (L+λU)t = λt̃ solve via CG + Jacobi
  recover.py              # Eq. 4
  synth.py                # synthetic haze generator, Eq. 1
  pipeline.py             # dehaze(I, cfg) → dict of intermediates
dcpvid/                   # video / temporal extension
  flow.py                 # OpenCV DIS/Farnebäck wrappers, cv2.remap warp, fwd-bwd occlusion mask
  temporal.py             # TemporalDehazer(variant ∈ {V0..V3}, α, β): Eqs. 5–6
  diagnose.py             # flicker-source attribution experiments (Objective 4)
eval/
  metrics.py              # PSNR, SSIM, CIEDE2000 (scikit-image)
  temporal_metrics.py     # normalized flow-warped flicker index, ROI variance, FPS
  datasets.py             # RESIDE SOTS + REVIDE loaders
  bench_sots.py           # single-image benchmark + one-factor-at-a-time ablation runner
  bench_revide.py         # V0–V3 × smoothing-coefficient sweep
  sky_analysis.py         # sky fraction, PSNR-vs-sky scatter, mitigation evaluation
configs/                  # default.yaml, ablation_sots.yaml, video_revide.yaml
scripts/                  # run_all.py (regenerates every number), make_figures.py, make_demo.py
tests/                    # pytest
requirements.txt, README.md, .gitignore (data/, results/)
```

## 2. Key Equations (from the proposal)

| # | Stage | Equation |
|---|---|---|
| 1 | Scattering model | `I(x) = J(x) t(x) + A (1 − t(x))` |
| 2 | Dark channel | `I_dark(x) = min_{y∈Ω(x)} ( min_{c∈{r,g,b}} I^c(y) )`, Ω = 15×15 |
| — | Atmospheric light | Brightest input pixel among the top 0.1% of `I_dark` |
| 3 | Raw transmission | `t̃(x) = 1 − ω · min_{y∈Ω(x)} min_c I^c(y) / A^c`, ω = 0.95 |
| — | Refinement | Soft matting: `(L + λU) t = λ t̃`; or guided filter: `t ≈ aG + b` per window |
| 4 | Recovery | `J(x) = (I(x) − A) / max(t(x), t₀) + A`, t₀ = 0.1 |
| 5 | Temporal A | `A_k = α A_{k−1} + (1 − α) Â_k` |
| 6 | Temporal T (V3) | `T_k = M_k ⊙ (β W(T_{k−1}) + (1 − β) T̂_k) + (1 − M_k) ⊙ T̂_k` |

V1 uses Eq. 5 only; V2 uses Eq. 5 plus Eq. 6 without warping or masking; V3 uses both in full.

## 3. Phased Work

### Phase 1 — Core single-image pipeline *(target: Report 1)*

1. **`min_filter`** (van Herk / Gil–Werman):
   - Pad with +∞ to a multiple of k (the patch size) and reshape into blocks of k.
   - Forward prefix-min `g` and backward suffix-min `h` via `np.minimum.accumulate`.
   - Output `min(h[x−r], g[x+r])`.
   - Apply along rows, then columns (a square-window min is separable).
2. **`dark_channel`**: `min_filter(I.min(axis=2), patch)` (Eq. 2).
3. **`estimate_A`**:
   - Select the top `ceil(0.001·N)` dark-channel pixels using `np.argpartition`.
   - Among them, pick the one with the highest intensity (R+G+B) and return its RGB as A.
   - Ablation variant: the mean RGB of those top pixels (the "pixel(s)" wording in the proposal).
4. **`raw_transmission`**: `1 − ω · dark_channel(I / A)` (Eq. 3).
5. **`recover`**: `(I − A) / max(t, t₀) + A`, then clip to [0, 1] (Eq. 4).
6. **`synth`**: `I = J·t + A(1 − t)` (Eq. 1).
7. **`pipeline.dehaze`**: wires the stages together, with `refine ∈ {none, soft_matting, guided, fast_guided}`. Depth is returned as −ln t (relative).
8. **Tests:**
   - `min_filter` vs `cv2.erode` (rectangular kernel, constant border = max) on random arrays, for several patch sizes.
   - Recovery with the true A and t gives back J exactly wherever t > t₀.
   - **Round-trip test (Deliverable 2):**
     - Build a J in which every 15×15 patch contains a zero channel, so the prior holds by construction.
     - Use a smooth t that includes a near-zero-t region, so the haziest pixel equals A.
     - Apply a known A.
     - Assert that the estimated A ≈ A and t̃ ≈ t. Use ω = 1 for an exact check and ω = 0.95 with a tolerance.

**Exit criteria:** all Phase 1 tests pass, and the pipeline runs end-to-end on a sample image with `refine=none`.

### Phase 2 — Transmission refinement and SOTS benchmark *(Objectives 2–3)*

1. **`box_filter`**:
   - Integral image built with `cumsum` and zero padding.
   - Divide by the per-pixel valid-pixel count so borders are correct.
2. **`guided_filter(G, p, r, ε)`**: the closed-form least-squares solution of "fit t ≈ aG + b in each window", with an ε·a² regularizer:
   - `a = cov(G, p) / (var(G) + ε)`
   - `b = mean(p) − a · mean(G)`
   - `q = mean(a) · G + mean(b)`
   - G is the grayscale hazy image.
3. **`fast_guided_filter(…, s)`**:
   - Compute a and b on G and p downsampled by s.
   - Upsample `mean(a)` and `mean(b)` bilinearly.
   - Output `q = ā↑ · G + b̄↑`.
4. **`soft_matting`**:
   - Vectorized sparse assembly of L over all 3×3 windows: batched mean, 3×3 covariance and `np.linalg.inv`, then 81 entries per window collected as COO (duplicates summed) and converted to CSR.
   - Solve `(L + λI) t = λ t̃` with our own Jacobi-preconditioned CG (`M = diag(1/diag)`, `x0 = t̃`) on a torch sparse CSR matrix.
   - Optional downscale factor if memory runs out.
5. **Tests:**
   - Box filter vs a naive loop.
   - Guided filter vs `cv2.ximgproc.guidedFilter`.
   - L is symmetric, its rows sum to 0, and the constant vector lies in its null space.
   - Fast GF with s = 1 equals the plain GF.
6. **`bench_sots.py`**:
   - SOTS indoor + outdoor: PSNR, SSIM, CIEDE2000 and per-image runtime.
   - **One-factor-at-a-time ablation** around the defaults:

     | Factor | Values |
     |---|---|
     | Refinement | none (control), soft matting, guided filter, fast guided filter |
     | Patch size | 3, 7, 15, 31 |
     | ω | 0.8, 0.85, 0.9, 0.95, 1.0 |
     | A estimator | brightest, mean-top |
     | t₀ | 0.05, 0.1, 0.2, 0.3 |

   - Headline figure: quality vs wall-clock time for the refinement methods.

**Exit criteria:** refinement tests pass; the SOTS benchmark and ablation tables plus the refinement trade-off figure are generated.

### Phase 3 — Video extension *(Objectives 4–5, target: Report 2)*

1. **`flow.py`**:
   - Backward flow `F_{k→k−1}` from DIS (Farnebäck as an alternative).
   - Warp: `W(T_{k−1})(x) = T_{k−1}(x + F_{k→k−1}(x))` via `cv2.remap` (bilinear).
   - Occlusion mask: `M = 1` where `‖F_{k→k−1}(x) + F_{k−1→k}(x + F_{k→k−1}(x))‖ < τ`.
2. **`TemporalDehazer`** — steps for each frame:
   1. Dark channel → Â_k.
   2. A_k = EMA (Eq. 5) for V1–V3; A_k = Â_k for V0.
   3. T̂_k = refine(t̃(I_k, A_k)) using the fast guided filter.
   4. Combine: V2 uses `β T_{k−1} + (1 − β) T̂_k`; V3 uses Eq. 6 with the warp and mask.
   5. J via Eq. 4.

   V0–V3 are flags on the same class.
3. **`diagnose.py`** — which of the three flicker sources dominates:
   - Run V0 on REVIDE and record, per frame, Â_k, the warped |ΔT|, and the fraction of pixels at the t₀ clamp or clipped in J.
   - Controlled substitutions, each removing one source:
     - freeze A at the sequence median;
     - temporally stabilize T;
     - remove clipping by leaving J unclipped.
   - Measure the drop in flicker index for each.
4. **`temporal_metrics.py`**:
   - **Normalized flicker index:** the mean over masked pixels of `|J_k − W(J_{k−1})|`, divided by the same quantity on the ground-truth clip.
   - **ROI variance:** the temporal variance of the mean intensity in a static ROI.
   - **FPS.**
5. **`bench_revide.py`**: V0–V3 × α = β ∈ {0.5, 0.7, 0.9}, reporting per-frame PSNR/SSIM plus the temporal metrics.
6. **Tests:**
   - V3 with zero flow and M ≡ 1 reduces to V2.
   - V1 on a repeated static frame converges to a constant A.
   - Warping by a known integer translation is exact away from the borders.

**Exit criteria:** the diagnosis results identify the dominant flicker source; the V0–V3 sweep table is generated.

### Phase 4 — Failure analysis, demo, reproducibility *(Objective 6, Deliverables 5–7)*

1. **`sky_analysis.py`**:
   - Sky / bright-colourless mask from the hazy image: high brightness, low saturation and a high dark-channel value.
   - Per-image sky fraction, and a PSNR-vs-sky-fraction scatter on SOTS outdoor.
   - Collect the worst-case examples.
2. **Mitigation (one strategy):**
   - Raise the transmission lower bound inside the detected sky mask, i.e. a region-specific t₀ in Eq. 4. This applies the proposal's own noise-amplification rationale for t₀.
   - Re-run the scatter plot to compare.
3. **`make_demo.py`**: side-by-side V0 | V3 video clips and colour-mapped transmission maps.
4. **`run_all.py`** and a README so that every reported number can be regenerated with a single command.

## 4. Dependencies and Data

- **Python 3** with `numpy`, `torch` (CUDA build for GPU use), `opencv-contrib-python`, `scikit-image`, `matplotlib`, `pyyaml` and `pytest`. The contrib build is needed only for `ximgproc.guidedFilter` in tests.
- **Datasets** (downloaded manually into the git-ignored `data/` folder): RESIDE SOTS (indoor + outdoor) and REVIDE (paired hazy/clear video).

## 5. Gaps in the Proposal and Chosen Defaults

| Gap | Default chosen |
|---|---|
| Matting Laplacian formula, ε, λ, window size | Standard closed-form matting Laplacian over 3×3 windows; ε = 1e-7 and λ = 1e-4 as starting values, tuned on a small SOTS subset. The formula is documented in the `soft_matting.py` docstring, since the proposal names it without writing it out. |
| Guided filter radius r and ε; fast-GF factor s | r ≈ 4 × patch, ε = 1e-3, s = 4; tuned on the same subset |
| Definition of the "brightest" pixel | Maximum of R + G + B |
| A-estimator ablation variants | Brightest single pixel vs mean of the top 0.1% |
| Whether the EMA acts on raw or refined t | Refined t; T̂_k is computed with the smoothed A_k |
| Occlusion threshold τ | 1 px (configurable) |
| Normalization of the flicker index | Divided by the flicker of the ground-truth clip |
| ROI for ROI variance | Lowest-flow-magnitude region, or set per sequence in config |
| Depth map | −ln t (relative depth only) |
| Sky mask and mitigation | Heuristic mask plus a region-specific t₀ (Phase 4) |
| "Published third-party DCP baselines" on SOTS | Cited numbers only, not reimplemented |
