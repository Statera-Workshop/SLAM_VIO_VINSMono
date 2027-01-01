# SLAM_VIO_VINSMono

**PAI-SG Phase 11 `VINS-Mono` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| VINS-Mono | `state_spatial.localization_odometry` | non_learning | not_applicable | pass | 0.970 | 5 / 5 |

## Method

IMU pre-integration and reprojection errors in a sliding window of 11 frames with marginalisation of old states. Reference: an estimator that never moves; minimum 0.90 (position error below 10 % of the size of the path).

Paper: Qin, Li & Shen, VINS-Mono: A robust and versatile monocular visual-inertial state estimator, IEEE T-RO 2018

### Step by step

```text
VINS-Mono - monocular visual-inertial state estimator (Qin, Li, Shen, IEEE T-RO 2018).

One camera cannot measure the scale of the world, an IMU can: accelerations are in metres per second squared.
  1. IMU samples between two images are pre-integrated into one relative motion factor.
  2. A sliding window of 11 frames is optimised: reprojection errors of tracked points + IMU factors + a prior.
  3. Two ways to keep the window small. If the second newest frame has enough parallax it is a KEYFRAME: then the OLDEST frame is
     marginalised. Otherwise the second newest frame is thrown away and only its IMU samples are kept.
  4. (Not in this file: the initialisation procedure and the loop closure with a 4-DOF pose graph.) Points are stored as 3D points here,
     the paper stores one inverse depth per point.
```

Read `code/slam_vinsmono.py` from top to bottom: the functions follow these steps. `code/slam_core.py` holds the common tools (rotations, projection, bundle adjustment, simulated room); `code/slam_run.py` only computes the score.

## Results

Data: simulated IMU (200 Hz, noise and bias) and noisy image points of landmarks (10 Hz, 2 % wrong matches), path of about 60 m; the estimator starts close to the true pose and velocity.

Value: 1 - ATE / ATE of the reference; ATE = RMS position error after alignment.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cpu_sl_vinsmono` | 0.970 | 0.000 | 0.900 | - | pass |
| 778 | `cpu_sl_vinsmono_s778` | 0.975 | 0.000 | 0.900 | - | pass |
| 779 | `cpu_sl_vinsmono_s779` | 0.964 | 0.000 | 0.900 | - | pass |
| 780 | `cpu_sl_vinsmono_s780` | 0.978 | 0.000 | 0.900 | - | pass |
| 781 | `cpu_sl_vinsmono_s781` | 0.973 | 0.000 | 0.900 | - | pass |

All 5 finished seeds: mean 0.972, range 0.964 - 0.978 (failed runs included).

![true and estimated path, seed 777](trajectory.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| ate_m | 0.1071 |
| ate_reference_m | 3.5432 |
| reference | still |
| path_points | 401 |
| seconds_per_run | 92.5 |
| path_length_m | 62.8482 |
| oldest_frame_marginalised | 319 |
| frames | 401 |
| gyro_bias_error | 0.0003 |
| acc_bias_error | 0.0208 |
| ate_imu_only_m | 57.7373 |
| peak_vram_gb | 0.0 |

</details>

This is a compact re-implementation written to UNDERSTAND the algorithm, not the official code. It was tested only on simulated data with known ground truth; nothing here says how the official system performs on real sequences, and the speed is that of a study file in Python. The code was written and debugged with the simulated seeds 777-779, so a pass on them shows that the implementation works; seeds 780 and 781 were not used during development. Left out or simplified: the initialisation procedure and the loop closure; points are stored as 3D points instead of inverse depths.

S rule: completed, finite output, the repeated run gives the same result, value >= minimum (fixed before the run). Nothing is trained.

## Weights

No weights are released: the algorithm has none.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python slam_run.py --model vinsmono --name cpu_sl_vinsmono
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
