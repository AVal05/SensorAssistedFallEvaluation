# Hardware bring-up checklist (day the band arrives)

Each step has a pass criterion. Don't move on until it passes.

| # | Step | Command | Pass |
|---|---|---|---|
| 0 | Install the Arduino libraries Seeed_Arduino_LSM6DS3 + DFRobot_BloodOxygen_S; set `PIN_BUTTON`/`PIN_BUZZER` in the sketch to your wiring | `python tools/make_arduino_sketch.py`, then flash `firmware/arduino/falldet_band` | serial prints `#SAFE band v1`, no `#ERR` |
| 1 | Rate + units | Band flat on a table for 60 s → `serial_logger.py --type lab_adl_scripted` → `validate_recording.py` | measured rate within 2% of 52 Hz; no gaps; \|a\| at rest 1.00 ± 0.05 g |
| 2 | IMU calibration | 10 s still on each of 6 faces → `tools/calibrate_imu.py <dir>` | fit RMS < 0.01 g; offsets within datasheet typical ±40 mg (LSM6DS3 family) |
| 3 | Saturation | Hard shakes, slap the table next to the band | `validate_recording` shows sat_frac 0 for normal use |
| 4 | Detector timing | Wrap `fd_push_raw` in `micros()` on the board | window evaluation finishes well under one sample period (19.2 ms at 52 Hz), so no samples are missed. Check that step 1 still shows 0 gaps with the detector running |
| 5 | PPG | Wear 10 min sitting | `hr_valid_frac` > 0.5; bpm plausible vs. a finger pulse count |
| 6 | Device = host | Any session with some movement → `tools/compare_device_events.py <dir>` | prints MATCH (same events at the same samples as the Python reference) |
| 7 | First real data | `docs/RECORDING_PROTOCOL.md` sessions → build → train → `reports/train_report.json` | see section below |

## If step 6 fails

- Re-run `make_arduino_sketch.py`; the sketch may have stale generated files.
- Check that `FD_FS`/ODR in `fd_config.h` equals the configured IMU rate.
- Check for dropped samples (step 1 run with the detector on).
- On the host, `make -C firmware && python -m pytest tests -q` must pass.

## When the band's own data arrives

- **First, test only.** Score your sessions with the shipped model (`python -m falldet.cli replay --log <dir>`) before any retraining. That's the honest test of whether WEDA + FullBody transfer to our sensor. v0 failed exactly this test on another board.
- **Then retrain.** Add `--device data/device` to `build` and rerun `train`. Device falls are positives; scripted ADL joins WEDA ADL in setting the threshold; free-living gives real FA/day.
- **Then the extra stages.** Turn on `[confirm]` only after `tools/calibrate_confirm.py` shows it removes false candidates without losing true ones. Use HR in decisions only if `tools/hr_analysis.py` shows a separation on our own falls.
