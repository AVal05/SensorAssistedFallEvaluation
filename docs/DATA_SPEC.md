# Data spec — recordings from our band

One directory per session, written by `tools/serial_logger.py`, read by `falldet/device_io.py`.

| File | Columns | Notes |
|---|---|---|
| `meta.json` | `subject_id`, `wrist` (L/R), `dominant`, `session_type`, `notes`, `start_local` | `session_type` ∈ `lab_falls`, `lab_adl_scripted`, `free_living` |
| `imu.csv` | `t_us,ax,ay,az,gx,gy,gz` | raw int16 IMU counts; `t_us` = MCU `micros()` at read (uint32, wraps every ~71.6 min — handled) |
| `hr.csv` | `t_us,bpm,spo2,valid` | PPG module (DFRobot SEN0518) output, polled every 4 s; `valid` = bpm > 0 (module reports −1 when invalid) |
| `markers.csv` | `t_us,kind,label` | button presses |
| `events_device.csv` | `t_us,event_mask,score` | what the on-device detector raised (2 candidate, 4 alert, 8 cancelled, 16 rejected) |
| `labels.csv` | `start_s,end_s,type` | **written by you after the session.** Seconds from the first IMU sample. `type`: `fall_<name>`, `ignore`, or an ADL name |

## How each session type is used

- `lab_falls`: fall events become positives. All time outside [fall − 2 s, fall + 10 s] and outside `ignore` counts as negative.
- `lab_adl_scripted`: everything is negative. These are the hard negatives, and the operating threshold is set on them, together with WEDA ADL.
- `free_living`: everything is negative. This is the only data that measures real false alarms per day.

## Units and conversion

- Counts are converted with `config/device.toml`: 0.488 mg/LSB and 70 mdps/LSB, per the LSM6DS3TR-C datasheet.
- If the measured rate differs from the configured ODR by more than 0.5%, the reader resamples onto the configured grid.
- Gaps longer than 1.5 sample periods are excluded from negatives, so a dropped-sample artefact never counts as everyday activity.

## Labels

- Start every session with **10 s motionless** (needed by the static check) and **3 sharp taps** on the band (sync point for video).
- Mark each fall start/end from video or from the protocol log.
- Mark anything doubtful as `ignore`. That's better than guessing.
