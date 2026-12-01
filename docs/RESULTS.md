# Results so far (no hardware) — Nov 18, 2026

Data:
- **WEDA-FALL**: Fitbit Sense wrist, 50 Hz. 14 young adults with 350 staged falls onto a mattress, plus 11 adults aged 77–95 doing everyday activity only.
- **FullBody** (Sierra et al.): 30 adults; Xsens hand sensors turned into a simulated wrist IMU. Its falls were caught by a body-weight support harness.

Every recording went through our sensor model first: resampled to 52 Hz, then int16 quantization/saturation at ±16 g / ±2000 dps. 4 s windows, 0.5 s hop, 78 rotation-invariant features, LightGBM, an alarm only after 3 consecutive windows, 10 s refractory.

All numbers below are **subject-held-out**: no person is ever in both the training and the test set.

## 1. Which data teaches falls

Sensitivity reachable at ≤ 5 false alarms per hour of WEDA scripted fall-like activity:

| Training data | WEDA sensitivity | FullBody (harness) sensitivity |
|---|---|---|
| FullBody only → test WEDA | 0% | — |
| WEDA only → test FullBody | — | 0.5% |
| WEDA only (subject CV) | 90.9% | — |
| WEDA + FullBody falls, reweighted | 73.1% | 11.9% |
| **WEDA + FullBody as non-fall examples only** | 87.7% at 200×15; 90.9% at 300×31 | — |

Harness-caught descents and real impacts don't transfer in either direction. Mixing them hurts real-impact detection. **Decision: falls are learned only from real-impact data. FullBody contributes 22 wrist-hours of everyday activity from 30 people as non-fall examples.**

That cut false alarms on unseen people's everyday activity from 2.97/h (WEDA only) to 0.72–0.90/h. It also raised WEDA sensitivity at the strictest setting (1 FA/h) from 63% to 80%.

## 2. Shipped model (`models/`, `firmware/generated/`)

300 trees × 31 leaves, about 128 KB of flash. Measured: Cortex-M4F `.rodata`, `clang -Os`.

| Evaluation | WEDA falls detected | WEDA scripted activity | Older adults (155 trials) | FullBody activity, L / R wrist |
|---|---|---|---|---|
| Threshold from all out-of-fold scores (shipped) | **90.9%** (318/350) | 6 FA in 1.6 h | 1 trial alarmed | 0.72 / 0.99 FA/h |
| Nested: threshold from training subjects only | **83.1%** | 2 FA in 1.6 h | 1 trial alarmed | 0.36 FA/h (L) |

**Model size sweep** (sensitivity at WEDA 5 FA/h; FA/h on FullBody L):

| Model | Sensitivity | FA/h |
|---|---|---|
| 50×7 | 55% | — |
| 100×15 | 82% | 1.71 |
| 200×15 | 88% | 0.90 |
| **300×31** | **91%** | **0.72** |
| 500×31 | 92% | 0.63 |

500×31 costs 1.7× the flash for 3 more falls out of 350, so 300×31 ships.

## 3. Firmware equivalence (host-compiled, identical C sources)

- **Features:** 78/78 within 0.1% relative error of Python.
- **Decisions:** 0 threshold-decision flips across 12,516 windows (WEDA + long FullBody streams).
- **Scores:** max difference 8×10⁻⁶ on WEDA. On FullBody it was 0.19 once, when float32 rounding pushed one feature across a split; it didn't change the decision.
- **Event sequence:** candidate/alert/cancel events are identical between C and Python, including a button cancel.
- **Model export:** the flattened model is bit-exact with LightGBM on float32 inputs. Thresholds are rounded down to float32, which provably preserves `<=`.

## What these numbers do NOT tell you

- **No staged dataset measures real false alarms per day.** WEDA's activities are scripted and fall-like; FullBody's are lab tasks. Only free-living wear of our band can (docs/RECORDING_PROTOCOL.md §3).
- **Falls are young adults falling onto mattresses**, recorded with a Fitbit, not our IMU. v0 already failed on another board. The first test once hardware arrives is to score our own recordings with the shipped model before retraining.
- **WEDA has no fall timestamps.** Its fall event is defined as [impact peak − 1.5 s, +0.5 s], a labeling choice.
- **WEDA FA counts are coarse:** 1.6 h, so 1 alarm moves the rate by 0.6/h.
- **Untested here:** post-fall stillness confirmation and HR. Neither dataset has post-fall lying or heart rate.
