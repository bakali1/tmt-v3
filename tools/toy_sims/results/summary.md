# Foundational 0-CU toy simulation results

Environment: Python 3.12.16, MLX 0.33.0, Torch 2.16.0; macOS-27.0.1-arm64-arm-64bit
Total wall time: 1.99s

## Key results

### Router at K=16, prefix=32

| Strategy | Entropy | Load ratio | Dead | OOD acc. | Verdict |
|---|---:|---:|---:|---:|---|
| vanilla_top1 | 0.988 | 1.39 | 0 | 0.926 | KEEP |
| entropy_regularized | 0.987 | 1.43 | 0 | 0.905 | KEEP |
| cosine_prototype | 0.998 | 1.13 | 0 | 1.000 | KEEP |
| bias_balanced | 0.990 | 1.37 | 0 | 0.932 | KEEP |
| coarse_to_fine | 0.988 | 1.39 | 0 | 0.926 | KEEP |

### Rare byte drift

| Mitigation | Common CE penalty | Rare CE delta | Overall CE delta | Verdict |
|---|---:|---:|---:|---|
| unconstrained_baseline | 0.0867 | 0.7101 | 0.0880 | KILL |
| inverse_frequency_weighting | 0.1156 | 0.2445 | 0.1158 | KEEP |
| posthoc_bias_calibration | 0.1402 | 0.0303 | 0.1400 | KEEP |
| frozen_base_kl_anchor | 0.0007 | 0.1022 | 0.0009 | KEEP |

### LoRA allocation

| Tasks | Strategy | Accuracy | Loss | Forgetting proxy | Active params |
|---:|---|---:|---:|---:|---:|
| 8 | uniform_r12 | 0.921 | 0.157 | 0.055 | 6144 |
| 8 | energy_proportional | 0.975 | 0.049 | 0.014 | 5632 |
| 8 | shared_subspace | 0.876 | 0.248 | 0.087 | 1024 |
| 8 | growing_per_task | 1.000 | 0.000 | 0.000 | 55296 |
| 16 | uniform_r12 | 0.921 | 0.157 | 0.055 | 12288 |
| 16 | energy_proportional | 0.975 | 0.049 | 0.014 | 11264 |
| 16 | shared_subspace | 0.876 | 0.248 | 0.087 | 1536 |
| 16 | growing_per_task | 1.000 | 0.000 | 0.000 | 208896 |

### Task vector merge

| K | Conflict | Operator | Mean cosine | Worst loss | Norm drift | Verdict |
|---:|---|---|---:|---:|---:|---|
| 8 | orthogonal | naive_average | 0.798 | 0.224 | -0.202 | KEEP |
| 8 | orthogonal | trust_region_clip | 0.798 | 0.224 | -0.442 | KEEP |
| 8 | orthogonal | energy_svd_projection | 0.798 | 0.226 | -0.202 | KEEP |
| 8 | orthogonal | gated_sign_magnitude | 0.779 | 0.244 | -0.276 | KEEP |
| 8 | moderate | naive_average | 0.417 | 0.671 | -0.583 | KEEP |
| 8 | moderate | trust_region_clip | 0.417 | 0.671 | -0.708 | KEEP |
| 8 | moderate | energy_svd_projection | 0.408 | 0.748 | -0.592 | KEEP |
| 8 | moderate | gated_sign_magnitude | 0.373 | 0.727 | -0.771 | KEEP |
| 8 | high | naive_average | 0.369 | 0.740 | -0.631 | KEEP |
| 8 | high | trust_region_clip | 0.369 | 0.740 | -0.742 | KEEP |
| 8 | high | energy_svd_projection | 0.343 | 0.928 | -0.657 | KEEP |
| 8 | high | gated_sign_magnitude | 0.328 | 0.749 | -0.763 | KEEP |
| 16 | orthogonal | naive_average | 0.748 | 0.306 | -0.252 | KEEP |
| 16 | orthogonal | trust_region_clip | 0.748 | 0.306 | -0.477 | KEEP |
| 16 | orthogonal | energy_svd_projection | 0.748 | 0.308 | -0.252 | KEEP |
| 16 | orthogonal | gated_sign_magnitude | 0.728 | 0.338 | -0.358 | KEEP |
| 16 | moderate | naive_average | 0.333 | 0.782 | -0.667 | KEEP |
| 16 | moderate | trust_region_clip | 0.333 | 0.782 | -0.767 | KEEP |
| 16 | moderate | energy_svd_projection | 0.326 | 0.843 | -0.674 | KEEP |
| 16 | moderate | gated_sign_magnitude | 0.286 | 0.832 | -0.839 | KILL |
| 16 | high | naive_average | 0.268 | 0.867 | -0.732 | KILL |
| 16 | high | trust_region_clip | 0.268 | 0.867 | -0.812 | KILL |
| 16 | high | energy_svd_projection | 0.201 | 1.217 | -0.799 | KILL |
| 16 | high | gated_sign_magnitude | 0.240 | 0.898 | -0.903 | KILL |

### Mixed rank dispatch

| Backend | K | B | Naive ms | Grouped ms | Grouped speedup | Padded ms | Max parity diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| mlx | 8 | 64 | 2.624 | 1.360 | 1.93x | 2.026 | 3.7e-08 |
| mlx | 8 | 256 | 1.863 | 1.198 | 1.56x | 2.044 | 4.5e-08 |
| mlx | 8 | 1024 | 1.874 | 1.578 | 1.19x | 2.085 | 4.5e-08 |
| mlx | 16 | 64 | 3.586 | 1.140 | 3.15x | 3.933 | 3e-08 |
| mlx | 16 | 256 | 3.680 | 1.158 | 3.18x | 4.143 | 4.5e-08 |
| mlx | 16 | 1024 | 3.739 | 1.609 | 2.32x | 3.961 | 6e-08 |
| mlx | 32 | 64 | 6.224 | 1.108 | 5.62x | 6.720 | 3.7e-08 |
| mlx | 32 | 256 | 8.369 | 1.415 | 5.91x | 9.015 | 4.5e-08 |
| mlx | 32 | 1024 | 8.387 | 1.645 | 5.10x | 8.346 | 4.5e-08 |
| torch_cpu | 8 | 64 | 0.068 | 0.159 | 0.43x | 0.142 | 2.2e-08 |
| torch_cpu | 8 | 256 | 0.076 | 0.320 | 0.24x | 0.141 | 1.5e-08 |
| torch_cpu | 8 | 1024 | 0.131 | 0.992 | 0.13x | 0.188 | 0 |
| torch_cpu | 16 | 64 | 0.104 | 0.171 | 0.61x | 0.245 | 1.9e-08 |
| torch_cpu | 16 | 256 | 0.123 | 0.325 | 0.38x | 0.251 | 1.9e-08 |
| torch_cpu | 16 | 1024 | 0.178 | 1.031 | 0.17x | 0.299 | 0 |
| torch_cpu | 32 | 64 | 0.185 | 0.175 | 1.05x | 0.423 | 1.7e-08 |
| torch_cpu | 32 | 256 | 0.233 | 0.332 | 0.70x | 0.503 | 4.5e-08 |
| torch_cpu | 32 | 1024 | 0.283 | 0.995 | 0.28x | 0.470 | 2.2e-08 |

## Interpretation

Threshold verdicts are per declared fixture rules, not claims about production workloads. LoRA spectra and merge conflict are controlled synthetic proxies; benchmark timings are local microbenchmarks and include Python dispatch overhead.
