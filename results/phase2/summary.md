# Phase 2 results: single-image DCP on SOTS

## Default configuration (full SOTS)

| subset | PSNR ↑ | SSIM ↑ | CIEDE2000 ↓ |
|---|---|---|---|
| indoor | 19.86 | 0.8590 | 7.39 |
| outdoor | 17.07 | 0.8589 | 10.72 |

## Refinement methods (full SOTS)

| refine | subset | PSNR ↑ | SSIM ↑ | CIEDE2000 ↓ |
|---|---|---|---|---|
| none | indoor | 17.95 | 0.7774 | 8.50 |
| none | outdoor | 15.70 | 0.7934 | 11.66 |
| soft_matting | indoor | 19.71 | 0.8580 | 7.47 |
| soft_matting | outdoor | 16.88 | 0.8549 | 10.86 |
| guided | indoor | 19.86 | 0.8590 | 7.39 |
| guided | outdoor | 17.07 | 0.8589 | 10.72 |
| fast_guided | indoor | 19.80 | 0.8539 | 7.47 |
| fast_guided | outdoor | 17.00 | 0.8529 | 10.78 |

## Runtime (median per image, warm device, on AC power)

| subset | device | refine | ms / image |
|---|---|---|---|
| indoor | cuda | none | 9.8 |
| indoor | cuda | soft_matting | 3031.4 |
| indoor | cuda | guided | 28.4 |
| indoor | cuda | fast_guided | 30.2 |
| indoor | cpu | none | 58.5 |
| indoor | cpu | soft_matting | 59700.9 |
| indoor | cpu | guided | 240.8 |
| indoor | cpu | fast_guided | 132.9 |
| outdoor | cuda | none | 8.3 |
| outdoor | cuda | soft_matting | 2213.8 |
| outdoor | cuda | guided | 20.7 |
| outdoor | cuda | fast_guided | 21.9 |
| outdoor | cpu | none | 88.8 |
| outdoor | cpu | soft_matting | 49300.9 |
| outdoor | cpu | guided | 203.0 |
| outdoor | cpu | fast_guided | 116.0 |

## One-factor-at-a-time ablation (full SOTS)

| factor | value | subset | PSNR ↑ | SSIM ↑ | CIEDE2000 ↓ |
|---|---|---|---|---|---|
| patch | 3 | indoor | 15.36 | 0.7204 | 12.61 |
| patch | 3 | outdoor | 13.20 | 0.7028 | 16.41 |
| patch | 7 | indoor | 17.56 | 0.8063 | 9.85 |
| patch | 7 | outdoor | 15.01 | 0.7994 | 13.40 |
| patch | 15 | indoor | 19.86 | 0.8590 | 7.39 |
| patch | 15 | outdoor | 17.07 | 0.8589 | 10.72 |
| patch | 31 | indoor | 21.42 | 0.8799 | 6.11 |
| patch | 31 | outdoor | 19.25 | 0.8988 | 8.48 |
| omega | 0.8 | indoor | 20.50 | 0.8466 | 6.70 |
| omega | 0.8 | outdoor | 21.29 | 0.9176 | 6.65 |
| omega | 0.85 | indoor | 20.88 | 0.8557 | 6.42 |
| omega | 0.85 | outdoor | 20.23 | 0.9107 | 7.51 |
| omega | 0.9 | indoor | 20.77 | 0.8614 | 6.59 |
| omega | 0.9 | outdoor | 18.82 | 0.8937 | 8.82 |
| omega | 0.95 | indoor | 19.86 | 0.8590 | 7.39 |
| omega | 0.95 | outdoor | 17.07 | 0.8589 | 10.72 |
| omega | 1 | indoor | 18.12 | 0.8321 | 9.04 |
| omega | 1 | outdoor | 15.18 | 0.7968 | 13.24 |
| A_method | brightest | indoor | 19.86 | 0.8590 | 7.39 |
| A_method | brightest | outdoor | 17.07 | 0.8589 | 10.72 |
| A_method | mean_top | indoor | 19.97 | 0.8591 | 7.35 |
| A_method | mean_top | outdoor | 17.42 | 0.8595 | 10.39 |
| t0 | 0.05 | indoor | 19.86 | 0.8589 | 7.39 |
| t0 | 0.05 | outdoor | 17.06 | 0.8585 | 10.74 |
| t0 | 0.1 | indoor | 19.86 | 0.8590 | 7.39 |
| t0 | 0.1 | outdoor | 17.07 | 0.8589 | 10.72 |
| t0 | 0.2 | indoor | 19.91 | 0.8598 | 7.35 |
| t0 | 0.2 | outdoor | 17.48 | 0.8680 | 10.23 |
| t0 | 0.3 | indoor | 20.31 | 0.8642 | 7.00 |
| t0 | 0.3 | outdoor | 18.36 | 0.8817 | 9.32 |
