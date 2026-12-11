# Statement tone vs rate decisions, 2022-2026

Model: `chMoGia/central-bank-tone-roberta`. Tone = (hawkish - dovish) / sentences of each monetary policy statement.

| bank | decision | meetings | mean tone | min | max |
|---|---|---|---|---|---|
| ecb | cut | 8 | -0.100 | -0.278 | +0.028 |
| ecb | hike | 12 | +0.125 | -0.026 | +0.317 |
| ecb | hold | 19 | -0.022 | -0.194 | +0.231 |
| fed | cut | 6 | -0.341 | -0.538 | -0.154 |
| fed | hike | 13 | +0.304 | +0.133 | +0.625 |
| fed | hold | 21 | +0.035 | -0.333 | +0.500 |

Spearman rank correlation between statement tone and the rate change in bp, per bank:

| bank | meetings | Spearman rho | p-value |
|---|---|---|---|
| ecb | 39 | 0.601 | 5.3e-05 |
| fed | 40 | 0.652 | 5.2e-06 |

Largest exceptions (candidates for the failure analysis):

- lowest-tone hikes ("dovish hikes"): ecb 2023-06-15 (-0.03); ecb 2023-03-16 (+0.01); ecb 2026-06-11 (+0.03)
- highest-tone cuts: ecb 2024-06-06 (+0.03); ecb 2025-01-30 (+0.00); ecb 2024-09-12 (-0.01)
- most hawkish holds: fed 2026-10-28 (+0.50); fed 2026-06-17 (+0.43); fed 2026-07-29 (+0.43)
