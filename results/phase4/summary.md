# Phase 4 results: bright, colourless regions and one mitigation

## Failure: DCP PSNR against the bright, colourless fraction

| dataset | images | mean fraction | Pearson r (fraction, PSNR) | PSNR, fraction < 0.1 | PSNR, fraction ≥ 0.3 |
|---|---|---|---|---|---|
| SOTS outdoor | 500 | 0.23 | -0.43 | 18.59 | 14.87 |
| SOTS indoor | 500 | 0.19 | -0.17 | 20.73 | 19.23 |
| REVIDE | 284 | 0.35 | -0.01 | 11.72 | 12.09 |

## Mitigation: mean PSNR by setting (inside / outside the detected regions)

| dataset | setting | t0 | PSNR | PSNR in regions | PSNR elsewhere |
|---|---|---|---|---|---|
| SOTS outdoor | baseline | 0.1 | 17.07 | 15.82 | 18.69 |
| SOTS outdoor | global | 0.25 | 17.88 | 17.39 | 18.69 |
| SOTS outdoor | global | 0.4 | 19.62 | 21.50 | 19.43 |
| SOTS outdoor | global | 0.55 | 22.37 | 26.15 | 21.91 |
| SOTS outdoor | global | 0.7 | 24.42 | 29.21 | 23.80 |
| SOTS outdoor | targeted | 0.25 | 17.86 | 17.35 | 18.69 |
| SOTS outdoor | targeted | 0.4 | 18.87 | 20.40 | 18.70 |
| SOTS outdoor | targeted | 0.55 | 19.39 | 23.39 | 18.75 |
| SOTS outdoor | targeted | 0.7 | 19.63 | 25.80 | 18.81 |
| SOTS indoor | baseline | 0.1 | 19.86 | 20.30 | 20.16 |
| SOTS indoor | global | 0.25 | 20.05 | 20.86 | 20.16 |
| SOTS indoor | global | 0.4 | 20.73 | 23.78 | 20.42 |
| SOTS indoor | global | 0.55 | 20.33 | 25.30 | 19.91 |
| SOTS indoor | global | 0.7 | 17.96 | 24.22 | 17.40 |
| SOTS indoor | targeted | 0.25 | 20.04 | 20.79 | 20.16 |
| SOTS indoor | targeted | 0.4 | 20.34 | 22.54 | 20.17 |
| SOTS indoor | targeted | 0.55 | 20.20 | 23.26 | 20.17 |
| SOTS indoor | targeted | 0.7 | 19.95 | 23.31 | 20.15 |
| REVIDE | baseline | 0.1 | 12.29 | 11.88 | 12.81 |
| REVIDE | global | 0.25 | 12.97 | 13.42 | 12.82 |
| REVIDE | global | 0.4 | 15.37 | 18.00 | 14.49 |
| REVIDE | global | 0.55 | 17.63 | 20.28 | 16.81 |
| REVIDE | global | 0.7 | 18.20 | 21.70 | 17.06 |
| REVIDE | targeted | 0.25 | 12.94 | 13.33 | 12.81 |
| REVIDE | targeted | 0.4 | 13.90 | 16.57 | 12.84 |
| REVIDE | targeted | 0.55 | 14.23 | 18.35 | 12.90 |
| REVIDE | targeted | 0.7 | 14.32 | 19.42 | 12.97 |
