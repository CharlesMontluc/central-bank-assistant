# Tone classifier: results on the human test set

1050 sentences (750 Fed, 300 ECB; 167 from 2022 onwards). Macro-F1 with 95% bootstrap interval (1,000 resamples); accuracy in brackets.

| system | all | Fed | ECB | before 2022 | 2022 onwards |
|---|---|---|---|---|---|
| majority | 0.198 [0.188, 0.207] (0.422) | 0.202 [0.190, 0.214] (0.436) | 0.186 [0.168, 0.204] (0.387) | 0.200 [0.190, 0.212] (0.429) | 0.185 [0.158, 0.210] (0.383) |
| tfidf | 0.582 [0.548, 0.611] (0.590) | 0.578 [0.541, 0.612] (0.588) | 0.593 [0.533, 0.647] (0.593) | 0.574 [0.540, 0.606] (0.584) | 0.613 [0.536, 0.686] (0.617) |

## Paired bootstrap against `majority` (macro-F1 difference, 95% interval, p-value)

| system | all | Fed | ECB |
|---|---|---|---|
| tfidf | +0.384 [+0.351, +0.415] p=0.000 | +0.375 [+0.338, +0.413] p=0.000 | +0.407 [+0.341, +0.463] p=0.000 |

## Confusion matrices (rows: true label, columns: predicted; order dovish, hawkish, neutral)

- **majority**:    0    0  329 /    0    0  278 /    0    0  443
- **tfidf**:  199   46   84 /   65  145   68 /   96   72  275
