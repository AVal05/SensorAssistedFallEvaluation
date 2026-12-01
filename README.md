# falldet — SAFE band fall-detection pipeline

One codebase that trains on public data now and accepts the band's recordings unchanged when the hardware arrives. Python is the reference; the C under `firmware/` is the on-device copy, and tests prove they agree.

```
config/device.toml        single source of truth (IMU part, 52 Hz, ranges, LSB scales, window, threshold budget)
falldet/                  Python: sensor model, features (spec), labels, evaluation, training, C export, device log reader
firmware/src/             C: fd_features.c (mirror of features.py), fd_detector.c (state machine), fd_model.h
firmware/generated/       fd_config.h + fd_model.c, written by `train` — never edit
firmware/host/fd_host.c   runs the exact firmware code on a PC (used by tests)
firmware/arduino/         XIAO nRF52840 Sense sketch: logs raw IMU/HR over serial + runs the detector
tools/                    serial_logger, validate_recording, calibrate_imu, compare_device_events,
                          calibrate_confirm, hr_analysis, extract_fullbody, make_arduino_sketch
docs/                     DATA_SPEC, RECORDING_PROTOCOL, BRINGUP, RESULTS
experiments/bench.py      cross-dataset / model size / nested experiments behind the design decisions
tests/                    13 tests (unit + C-vs-Python equivalence)
```

## Setup

- Python 3.11+ (stdlib `tomllib`).
- `pip install numpy scipy pandas scikit-learn lightgbm pytest pyserial`
- A C compiler for the host tests (`make -C firmware`; on Windows use WSL or MSYS2).

## Reproduce today's model

```
git clone --depth 1 https://github.com/joaojtmarques/WEDA-FALL ../weda
python tools/extract_fullbody.py <FullBody_MotionDataset dir> data/fullbody_npz   # or reuse _claude_ext/
python -m falldet.cli build --weda ../weda --fullbody data/fullbody_npz
python -m falldet.cli train                  # -> models/, firmware/generated/, reports/train_report.json
make -C firmware && WEDA_DIR=../weda python -m pytest tests -q
```

## When the band arrives

Follow `docs/BRINGUP.md` (7 steps, each with a pass criterion), then `docs/RECORDING_PROTOCOL.md`. Recordings go in `data/device/<session>/` (`docs/DATA_SPEC.md`):

```
python -m falldet.cli replay --log data/device/S01_lab1          # first: test the shipped model, no retraining
python -m falldet.cli build --weda ../weda --fullbody data/fullbody_npz --device data/device
python -m falldet.cli train && python tools/make_arduino_sketch.py   # reflash
```

If the IMU rate or ranges change, edit `config/device.toml`, then build + train. Every sample count in Python and C is derived from it.

## Design decisions (evidence in docs/RESULTS.md)

- **Falls come only from real-impact data.** Harness falls showed zero transfer.
- **FullBody's 30 people are used as non-fall examples.** This cut false alarms on unseen people by about 70%.
- **No impact gate.** 27% of wrist falls stay under 1.4 g.
- **Features are rotation-invariant**, so board orientation doesn't matter (tested).
- **LightGBM 300×31, about 128 KB of flash.** It was the best method in the 13-method comparison of Nov 12.
- **The alarm threshold is a false-alarm budget** set on held-out predictions, never on training predictions.
- **PPG:** heart rate is logged and attached to alerts but not used to decide. There's no validated evidence yet, and the module updates only every 4 s. `tools/hr_analysis.py` tests it on our own falls.
- **Post-fall stillness confirmation** is implemented in C and Python but disabled until calibrated on our recordings. Public data has no post-fall lying.
