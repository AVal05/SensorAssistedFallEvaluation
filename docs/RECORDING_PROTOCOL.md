# Recording protocol (own band)

Check whether Cooper Union requires ethics/IRB approval before recording people. Every fall goes onto a crash mat, with a spotter present.

## 1. Staged falls (`lab_falls`) — real impact, our sensor

- Mirror WEDA-FALL's eight fall types so our data is directly comparable:
  - F01 forward slip while walking
  - F02 lateral slip
  - F03 backward slip
  - F04 forward trip
  - F05 backward fall when trying to sit
  - F06–F08 fainting from sitting: forward, backward, lateral
- Add the **soft falls** that impact-based detectors miss:
  - slide off a chair or bed
  - knee buckle to the floor
  - slump down a wall
  - slow collapse from kneeling
- **After every fall, stay down ≥ 15 s** before getting up. That's the only way to calibrate the post-fall confirmation stage ([confirm] in config) and to test whether heart rate changes. Neither public dataset has this.
- Record both wrists if you have two bands; otherwise alternate between subjects. The model trains on both.

## 2. Scripted fall-like activity (`lab_adl_scripted`) — hard negatives

- WEDA D01–D11:
  - D01 walk, D02 jog, D03 stairs
  - D04 sit/stand, D05 collapse into chair
  - D06 crouch, D07 stumble, D08 jump
  - D09 hit table, D10 clap, D11 door
- Plus wrist-heavy movements a watch sees daily: flopping onto a bed or couch, putting on a jacket, towelling hair, carrying bags, gesturing while talking.

## 3. Free-living (`free_living`) — the false-alarm number users feel

- Wear the band for whole days with logging on and **write down every real fall (there should be none)**.
- **How many hours?** With 0 false alarms in T hours, the 95% upper bound on the rate is 3/T per hour (rule of three).
- To claim "< 1 false alarm per 16-hour day" (< 0.0625/h) you need **≥ 48 h of wear with zero false alarms**, or proportionally more if some occur.

## 4. How many falls?

- Sensitivity's 95% confidence half-width ≈ 1.96·√(p(1−p)/n).
- At p = 0.9, **n ≈ 140 falls gives ±5%** and n ≈ 35 gives ±10%.
- Report sensitivity per fall type, not just the average. Soft falls are the expected weak spot.

## After each session

1. `python tools/serial_logger.py ...` writes the session.
2. `python tools/validate_recording.py <dir>`. It must print OK before the session is used.
3. Write `labels.csv`.
4. Once enough sessions exist: `python -m falldet.cli build --weda ... --fullbody ... --device data/device`, then `python -m falldet.cli train`.
