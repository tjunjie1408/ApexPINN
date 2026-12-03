# 2025 Temporal Holdout Evaluation (PLAN T18, Zero-Fit R2)

- **Schema / Execution Mode**: `apexpinn.holdout_2025_review/v1` (`one_shot_holdout = True`, `zero_fit = True`, `rerun_superseded = False`)
- **Generated UTC**: `2026-12-02T17:09:02Z`
- **Pre-Holdout Git Commit**: `e00147b6e82236483614a58acc09b380ec4d4d2c`
- **Frozen Policy**: `configs/holdout_2025_r2_policy_v1.yaml` (SHA-256 `edb6276f0d5a4785e5ebfc71f07c715b693e60d67bd4f2f75e4222d62dd68303`)
- **C6 Policy ID**: `strict_in_domain_primary_plus_c6_to_c5_sensitivity`
- **R2 Frozen Predictor**: `r2_m2_v1_route_a_v1` (`n_members = 30`, `model_hash = 121d59f3209da0e36151a2fe06717c1bacce6b021bae6e35fc23895c451fe48b`, bundle SHA-256 `42e5298496352bf78000d8d9816f8eac75dca719e62a184bfd6422749f0ce0cf`)
- **B0 Comparator Hash**: `f6153e29ae8dc4884d86985272a7c791ddc528f60c09582ee446b2cf41a3ec1a` (pooled F1-F6 recovered slopes, zero 2025 fit)
- **2025 Holdout Gold SHA-256**: `29cf0433a29a5f2c0894459521a5af2688b383d3fb49ce31ef6ab4b16f582710`

## 2025 Calendar Eligibility and C6 / Pit-Loss Classification (24 Configured Events)

- Eligible dry events: `20 / 24` (excluded events: `['2025_melbourne', '2025_miami', '2025_silverstone', '2025_spa']`)
- Eligible `C6` events: `['2025_baku', '2025_imola', '2025_monaco', '2025_montreal']`; eligible primary non-`C6` events: `['2025_austin', '2025_bahrain', '2025_barcelona', '2025_budapest', '2025_interlagos', '2025_jeddah', '2025_las_vegas', '2025_lusail', '2025_mexico_city', '2025_monza', '2025_shanghai', '2025_singapore', '2025_spielberg', '2025_suzuka', '2025_yas_marina', '2025_zandvoort']`; nonconsecutive `C1..C5` events: `['2025_austin', '2025_mexico_city']`
- Strategy runnable primary events: `16` (`13` clean green 1/2-stop, `3` secondary); strategy runnable `C6->C5` sensitivity events: `3` (any unsupported 2023-2024 pit-loss circuits are excluded).

| Event | Circuit | Dry | Missing % | Eligible | Scored Laps | Has C6 | Nonconsec. | Pit Status (23-24) | H2 Scale |
| --- | --- | --- | ---: | --- | ---: | --- | --- | --- | ---: |
| `2025_austin` | `austin` | `True` | 0.00% | `True` | 755 | `False` | `True` | `supported` | 0.8309 |
| `2025_bahrain` | `bahrain` | `True` | 0.00% | `True` | 641 | `False` | `False` | `supported` | 1.5298 |
| `2025_baku` | `baku` | `True` | 0.00% | `True` | 579 | `True` | `False` | `low_sample` | 0.4000 |
| `2025_barcelona` | `barcelona` | `True` | 0.00% | `True` | 799 | `False` | `False` | `supported` | 1.1557 |
| `2025_budapest` | `budapest` | `True` | 0.00% | `True` | 923 | `False` | `False` | `supported` | 1.3150 |
| `2025_imola` | `imola` | `True` | 0.00% | `True` | 632 | `True` | `False` | `supported` | 1.1543 |
| `2025_interlagos` | `interlagos` | `True` | 0.00% | `True` | 752 | `False` | `False` | `supported` | 1.0356 |
| `2025_jeddah` | `jeddah` | `True` | 0.00% | `True` | 637 | `False` | `False` | `low_sample` | 0.4000 |
| `2025_las_vegas` | `las_vegas` | `True` | 0.00% | `True` | 624 | `False` | `False` | `supported` | 0.4000 |
| `2025_lusail` | `lusail` | `True` | 0.00% | `True` | 632 | `False` | `False` | `supported` | 0.4000 |
| `2025_melbourne` | `melbourne` | `False` | 0.00% | `False` | 0 | `False` | `False` | `supported` | 0.6292 |
| `2025_mexico_city` | `mexico_city` | `True` | 0.00% | `True` | 920 | `False` | `True` | `supported` | 0.9978 |
| `2025_miami` | `miami` | `False` | 0.00% | `False` | 0 | `False` | `False` | `supported` | 0.4365 |
| `2025_monaco` | `monaco` | `True` | 0.00% | `True` | 788 | `True` | `False` | `small_sample` | 0.4000 |
| `2025_montreal` | `montreal` | `True` | 0.00% | `True` | 839 | `True` | `False` | `unsupported` | 1.0000 |
| `2025_monza` | `monza` | `True` | 0.00% | `True` | 605 | `False` | `False` | `supported` | 1.0058 |
| `2025_shanghai` | `shanghai` | `True` | 0.00% | `True` | 780 | `False` | `False` | `supported` | 1.6819 |
| `2025_silverstone` | `silverstone` | `False` | 0.00% | `False` | 0 | `False` | `False` | `low_sample` | 0.4479 |
| `2025_singapore` | `singapore` | `True` | 0.00% | `True` | 868 | `False` | `False` | `supported` | 0.9741 |
| `2025_spa` | `spa` | `False` | 0.00% | `False` | 0 | `False` | `True` | `supported` | 1.1157 |
| `2025_spielberg` | `spielberg` | `True` | 0.00% | `True` | 763 | `False` | `False` | `supported` | 1.4116 |
| `2025_suzuka` | `suzuka` | `True` | 0.00% | `True` | 800 | `False` | `False` | `supported` | 1.6698 |
| `2025_yas_marina` | `yas_marina` | `True` | 0.00% | `True` | 761 | `False` | `False` | `supported` | 0.8867 |
| `2025_zandvoort` | `zandvoort` | `True` | 0.00% | `True` | 611 | `False` | `False` | `supported` | 0.9175 |

## Rolling Forecast Evaluation: Primary In-Domain C1..C5 (C6 Stints Excluded)

| h | n | Stints | R2_unit RMSE | R2_unit CRPS | R2_h2 RMSE | R2_h2 CRPS | B0_unit RMSE | B0_h2 RMSE | R2_h2 vs B0_unit (95% CI) | R2_h2 vs R2_unit (95% CI) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 9,715 | 797 | 0.602 | 0.365 | 0.618 | 0.369 | 0.605 | 0.605 | -2.19% [-15.21%, +7.24%] | -2.68% [-14.01%, +5.92%] |
| 3 | 8,249 | 736 | 0.675 | 0.393 | 0.699 | 0.400 | 0.677 | 0.683 | -3.21% [-18.48%, +7.24%] | -3.49% [-16.77%, +6.09%] |
| 5 | 7,086 | 678 | 0.736 | 0.420 | 0.767 | 0.429 | 0.738 | 0.748 | -3.99% [-18.73%, +8.15%] | -4.17% [-17.01%, +6.86%] |
| 10 | 4,681 | 581 | 0.912 | 0.494 | 0.958 | 0.507 | 0.903 | 0.923 | -6.03% [-24.10%, +8.60%] | -5.05% [-21.09%, +8.69%] |

## Forecast Sensitivity Strata (C6->C5 Proxy and Nonconsecutive C1..C5 Events)

| Stratum | h | n | R2_unit RMSE | R2_h2 RMSE | R2_h2 CRPS | B0_unit RMSE | R2_h2 vs B0_unit (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| C6->C5 sensitivity only | 1 | 3 | 2.984 | 3.055 | 2.369 | 2.935 | -4.07% [n/a (<2 races)] |
| C6->C5 sensitivity only | 3 | 3 | 3.304 | 3.364 | 2.144 | 3.324 | -1.20% [n/a (<2 races)] |
| Nonconsecutive C1..C5 | 1 | 1,137 | 0.448 | 0.447 | 0.315 | 0.453 | +1.35% [-1.12%, +4.06%] |
| Nonconsecutive C1..C5 | 3 | 986 | 0.517 | 0.517 | 0.338 | 0.516 | -0.21% [-2.25%, +2.38%] |
| Nonconsecutive C1..C5 | 5 | 869 | 0.529 | 0.528 | 0.343 | 0.536 | +1.53% [-1.16%, +4.65%] |
| Nonconsecutive C1..C5 | 10 | 624 | 0.555 | 0.559 | 0.359 | 0.585 | +4.53% [+1.46%, +8.49%] |

## Strategy Simulation (S5b and H4): Primary In-Domain vs. C6->C5 Proxy Sensitivity

| Cohort | Arm | N | HARD % | Med Gap | Mean Gap | Stop Match % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Primary C1..C5 (All runnable) | `r2_h2_mean` | 16 | 100.0% | 6.50 | 8.25 | 75.0% |
| Primary C1..C5 (All runnable) | `r2_h2_p90` | 16 | 100.0% | 5.50 | 8.00 | 62.5% |
| Primary C1..C5 (All runnable) | `r2_unit_mean` | 16 | 100.0% | 5.00 | 7.44 | 75.0% |
| Primary C1..C5 (All runnable) | `b0_h2_mean` | 16 | 68.8% | 7.00 | 8.94 | 62.5% |
| Primary C1..C5 (All runnable) | `b0_unit_mean` | 16 | 68.8% | 7.50 | 9.94 | 62.5% |
| Primary C1..C5 (All runnable) | `global_naive_midpoint` | 16 | n/a | 10.00 | 9.88 | 62.5% |
| Primary C1..C5 (Clean green 1/2-stop) | `r2_h2_mean` | 13 | 100.0% | 7.00 | 8.00 | 76.9% |
| Primary C1..C5 (Clean green 1/2-stop) | `r2_h2_p90` | 13 | 100.0% | 6.00 | 7.46 | 61.5% |
| Primary C1..C5 (Clean green 1/2-stop) | `r2_unit_mean` | 13 | 100.0% | 5.00 | 6.31 | 84.6% |
| Primary C1..C5 (Clean green 1/2-stop) | `b0_h2_mean` | 13 | 76.9% | 5.00 | 6.69 | 76.9% |
| Primary C1..C5 (Clean green 1/2-stop) | `b0_unit_mean` | 13 | 76.9% | 7.00 | 7.92 | 76.9% |
| Primary C1..C5 (Clean green 1/2-stop) | `global_naive_midpoint` | 13 | n/a | 7.00 | 8.46 | 76.9% |
| Sensitivity C6->C5 (All runnable) | `r2_h2_mean` | 3 | 100.0% | 7.00 | 8.00 | 33.3% |
| Sensitivity C6->C5 (All runnable) | `r2_h2_p90` | 3 | 100.0% | 11.00 | 10.67 | 66.7% |
| Sensitivity C6->C5 (All runnable) | `r2_unit_mean` | 3 | 100.0% | 6.00 | 4.33 | 66.7% |
| Sensitivity C6->C5 (All runnable) | `b0_h2_mean` | 3 | 100.0% | 9.00 | 12.00 | 33.3% |
| Sensitivity C6->C5 (All runnable) | `b0_unit_mean` | 3 | 100.0% | 4.00 | 8.33 | 66.7% |
| Sensitivity C6->C5 (All runnable) | `global_naive_midpoint` | 3 | n/a | 13.00 | 14.33 | 33.3% |

### H4 Rank Stability on Primary C1..C5 Runnable Races (30-Member R2_h2)

| Cohort | Perturbation | Events | Mean tau | Median tau | Min tau |
| --- | --- | ---: | ---: | ---: | ---: |
| All runnable | `global_boot_r2_ens30_mean` | 16 | 0.9389 | 0.9398 | 0.9025 |
| All runnable | `global_boot_r2_ens30_p90` | 16 | 0.8545 | 0.8480 | 0.7903 |
| All runnable | `global_boot_r2_single1_point` | 16 | 0.7753 | 0.7681 | 0.6936 |
| All runnable | `global_pit_shift_r2_h2_mean` | 16 | 0.9922 | 0.9910 | 0.9870 |
| All runnable | `global_pit_shift_r2_h2_p90` | 16 | 0.9939 | 0.9943 | 0.9893 |
| All runnable | `global_pit_shift_r2_point_mean` | 16 | 0.9913 | 0.9907 | 0.9864 |
| Primary clean | `global_boot_r2_ens30_mean` | 13 | 0.9418 | 0.9484 | 0.9025 |
| Primary clean | `global_boot_r2_ens30_p90` | 13 | 0.8645 | 0.8749 | 0.8052 |
| Primary clean | `global_boot_r2_single1_point` | 13 | 0.7752 | 0.7712 | 0.6936 |
| Primary clean | `global_pit_shift_r2_h2_mean` | 13 | 0.9918 | 0.9906 | 0.9870 |
| Primary clean | `global_pit_shift_r2_h2_p90` | 13 | 0.9935 | 0.9928 | 0.9893 |
| Primary clean | `global_pit_shift_r2_point_mean` | 13 | 0.9908 | 0.9902 | 0.9864 |
