# Anchoring and calibration: consolidated evidence

Generated from saved, hash-bound results. This is a local descriptive consolidation, not a new experiment or gate acceptance.
No models, calibrators or bootstrap intervals were fitted or run for this report.

## Conclusions supported by the evidence

Residual anchoring improves point forecasts for both M2 and B0 across the completed six-fold comparison. This supports reviewing the shared anchoring choice; it does not establish a physics-specific advantage.
A separate clean F3 ensemble supports a paired uncertainty comparison: one scale estimated on reserved F5 reduces excess pooled coverage and improves CRPS on F3 without changing point predictions. Conditional calibration remains uneven. The clean ensemble's training population differs from the original T13 models.
These study families are kept separate. Their scores and origin counts are never pooled into a new performance estimate.

## Six-fold anchor evidence

Observed source A: review.json, combined_descriptive metric rows. Population: 13,960 origins, 40 events, 1,398 stints, 23 circuits. Pilot F2/F5 and extension F1/F3/F4/F6 retain separate method identities. The extension's declared F4/C5 restoration exception remains unchanged.

| Model | Anchor | RMSE (s) | MAE (s) | CRPS (s) | 90% coverage | 90% width (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| M2 | mean_all | 0.953988 | 0.612570 | 0.479279 | 95.143% | 3.817907 |
| M2 | median_last3 | 0.702847 | 0.476673 | 0.410420 | 96.734% | 3.751510 |
| B0 | mean_all | 0.953044 | 0.600543 | 0.451261 | 93.266% | 3.023059 |
| B0 | median_last3 | 0.705310 | 0.473018 | 0.381762 | 95.523% | 3.023059 |

Inferred within-model RMSE reductions, 100*(1-median_last3/mean_all): B0 25.994%; M2 26.325%. These combined point estimates are secondary descriptive results. No combined confidence interval was calculated.
The equal-fold summaries remain separately available in summary.json; pooled RMSE is not the mean of fold RMSEs.

### Original primary study intervals

Observed source A: original_study_contrasts. Existing saved paired race-then-stint bootstrap intervals are reproduced unchanged. They are neither recomputed nor combined across studies.

| Study | Model | RMSE reduction | Original 95% interval |
| :--- | :--- | ---: | :--- |
| pilot | M2 | 31.800% | [3.896%, 53.098%] |
| pilot | B0 | 33.544% | [4.801%, 54.744%] |
| extension | M2 | 22.292% | [7.821%, 38.863%] |
| extension | B0 | 20.138% | [6.618%, 37.260%] |

## Separate clean F3 interval comparison

Observed source B: payload/run/evaluation.json. Reserved F5 calibration origins: 2,817; F3 comparison origins: 2,202. Scale factor: 0.507588879942. Same five saved models and identical targets in both arms. No neural refitting occurred in this follow-up; its original clean-pilot training remains historical work.

| Arm | RMSE (s) | MAE (s) | CRPS (s) | 50% coverage | 90% coverage | 90% width (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| median_last3_raw | 0.644698 | 0.445062 | 0.393874 | 85.559% | 98.183% | 3.976199 |
| median_last3_scaled | 0.644698 | 0.445062 | 0.332045 | 58.401% | 91.599% | 2.018274 |

Inferred paired CRPS reduction: 15.698%; 90% width reduction: 49.241% (each is 100*(1-scaled/raw)). Point RMSE/MAE are unchanged by the affine scale transform. No new confidence interval or statistical-significance claim is introduced.
The scale was fitted only on the reserved calibration role, not on F3 errors. Prior development results were already inspected, so this remains exploratory rather than an untouched confirmatory test.

## Conditional limitations

Observed source B: calibrated circuit rows. Coverage levels are nominal targets, not newly selected pass thresholds.

| Circuit | Origins | 50% coverage | 90% coverage | 90% width (s) |
| :--- | ---: | ---: | ---: | ---: |
| barcelona | 1050 | 54.857% | 88.571% | 2.055005 |
| silverstone | 235 | 44.255% | 94.043% | 2.027437 |
| spielberg | 917 | 66.085% | 94.438% | 1.973868 |
| montreal | 0 | unavailable | unavailable | unavailable |

Observed source A: original anchored M2 Monaco coverage90=79.183% over 514 origins. Monaco is not in the new F3 comparison; no repair is established.

Barcelona remains below nominal 90% coverage; Silverstone is below nominal 50%, while Spielberg remains conservative at that level. A single global scale does not establish circuit-conditional calibration. Missing Montreal targets remain visible. Per-event, per-compound and equal-event F3 metrics are preserved in summary.json.
Dependent lap origins, small event counts, the changed clean-model training population and the absence of a paired B0 calibration control limit interpretation. The F3 result does not recalibrate the original six-fold model set.

## Execution evidence and remaining work

Observed source B import verification: recorded command clocks sum 26.899 minutes. The final successful resume took 17.962 minutes. Interrupted attempts remain recorded. These are command clocks, not verified GPU billing; idle allocation and uncheckpointed overhead are not established.
This completed calibration follow-up needs no additional GPU work. Remaining T13 M1 comparisons, ablations, phi sensitivity, H2 and user-owned P2 review precede further scope decisions. G2 remains unestablished. Its accuracy research target is not an acceptance threshold, and an interval CRPS reduction is not an H1 comparison against the strongest baseline.
Predictor freezing, the pit simulator, temporal-holdout/C6 policy, and public source/data/model releases remain separate tasks. No decision is made on them by this consolidation.

## Provenance and verification scope

Source A is the existing six-fold anchor review. Source B is the verified completed clean F3 import. Their numerical/report receipts, archive identities and relevant source bytes were checked. Original full history/model replay and metric audits were performed in their import steps; this report does not repeat them.

- Source A: `data/reviews/quality_anchor_sixfold_v1_20261115`. Numerical SHA-256: `1f196de7d260960fe5155afa57328db0a470c5300f85525b89b2e64ad7fd5d75`.
- Source B: `data/anchor_calibration_imports/anchor_calibration_f3_v1_01_complete_20261115`. Numerical SHA-256: `4d39de8c8a2e2f9c17e22988e219fa7e7e4b9478dd34880cb76edf21fb30a4c1`.

The full source fingerprints, unchanged original study contrasts, separate populations and scope limits are stored in summary.json. A checksum validates artifact identity; it is not a guarantee of scientific correctness. No upload, commit, publication or deployment is performed by this report command.
