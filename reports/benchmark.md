# Hardware Simulator Timing Benchmark (PLAN T16)

- **Schema**: `apexpinn.sim_benchmark/v1` (`evidence = Observed`)
- **Generated UTC**: `2026-12-02T14:35:45Z`, `2026-12-02T17:32:59Z`
- **Frozen Predictor**: `r2_m2_v1_route_a_v1` (`n_members=30`, `model_hash=121d59f3209da0e36151a2fe06717c1bacce6b021bae6e35fc23895c451fe48b`)
- **Measured Device 1 (CPU)**: `cpu:0 (cpu) | AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD | Windows-11-10.0.26300-SP0 | float64`
- **Measured Device 2 (GPU)**: `cuda:0 (NVIDIA GeForce RTX 5060 Laptop GPU) | x86_64 | Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43 | float64`
- **Versions (CPU)**: Python `3.12.13`, JAX `0.12.0.1`, NumPy `2.5.4`, SciPy `1.18.1`, Equinox `0.13.8`, Diffrax `0.7.2`, `x64=True`
- **Versions (GPU)**: Python `3.12.16`, JAX `0.12.0.1`, NumPy `2.5.4`, SciPy `1.18.1`, Equinox `0.13.8`, Diffrax `0.7.2`, `x64=True`
- **Scope & Fitting Policy**: Zero model fitting, zero training loops, zero 2025 holdout data. Every speedup is computed strictly against the same-workload `simulate_numpy` reference on identical CRN draws (`jax.block_until_ready` synced).

## Measured Simulator Workloads

| Workload | Device | Strat. | Rollouts | Laps | Compile (s) | Warm Med (ms) | Transfer (ms) | JAX E2E (s) | NumPy Ref (s) | Speedup Warm | Speedup E2E | Parity Diff (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `canonical_route_a_global` | `cpu:0 (cpu) | AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD | Windows-11-10.0.26300-SP0 | float64` | 1368 | 256 | 57 | 0.2682 | 21.837 | 0.664 | 0.0367 | 11.1532 | 510.7x | 304.2x | 0.00e+00 |
| `local_o8_window` | `cpu:0 (cpu) | AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD | Windows-11-10.0.26300-SP0 | float64` | 1230 | 256 | 57 | 0.2905 | 16.064 | 0.524 | 0.0307 | 9.9223 | 617.7x | 322.7x | 0.00e+00 |
| `canonical_route_a_global` | `cuda:0 (NVIDIA GeForce RTX 5060 Laptop GPU) | x86_64 | Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43 | float64` | 1368 | 256 | 57 | 0.2044 | 2.288 | 14.364 | 0.0340 | 8.8226 | 3856.1x | 259.3x | 0.00e+00 |
| `local_o8_window` | `cuda:0 (NVIDIA GeForce RTX 5060 Laptop GPU) | x86_64 | Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43 | float64` | 1230 | 256 | 57 | 0.1872 | 2.254 | 13.978 | 0.0303 | 7.8336 | 3475.7x | 258.9x | 0.00e+00 |

## Unmeasured Accelerator Rows (Explicitly NOT RUN)

| Environment / Device | Status | Notes |
| --- | --- | --- |
| `gpu:0 (Colab / datacenter L4 or T4)` | `NOT RUN` | Remote GPU runtime execution remains user-launched per policy. |

## Artifact Provenance

- JSON Record: `data/reviews/benchmark_t16_20261202/benchmark.json`
- JSON Record: `data/reviews/benchmark_t16_wsl_gpu_20261203/benchmark.json`
- Bundle Manifest SHA-256: `42e5298496352bf78000d8d9816f8eac75dca719e62a184bfd6422749f0ce0cf`
