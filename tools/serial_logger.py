"""Records the band's serial stream into a session directory (docs/DATA_SPEC.md).

  python tools/serial_logger.py --port COM5 --out data/device/S01_lab1 --subject S01 --wrist L --type lab_falls
  python tools/serial_logger.py --from-file capture.txt --out ...      (parse a saved serial capture instead)
Stop with Ctrl+C. Needs: pip install pyserial (only for --port).
"""
import argparse, json, os, sys, time


def parse_lines(lines):
    """Pure parser (tested). Returns dict of row lists; ignores comments/garbled lines and counts them."""
    out = dict(imu=[], hr=[], markers=[], events=[], bad=0)
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        p = ln.split(",")
        try:
            if p[0] == "I" and len(p) == 8: out["imu"].append([int(x) for x in p[1:]])
            elif p[0] == "H" and len(p) == 4: out["hr"].append([int(p[1]), int(p[2]), int(p[3])])
            elif p[0] == "M" and len(p) == 3: out["markers"].append([int(p[1]), p[2]])
            elif p[0] == "E" and len(p) == 4: out["events"].append([int(p[1]), int(p[2]), float(p[3])])
            else: out["bad"] += 1
        except ValueError:
            out["bad"] += 1
    return out


def write_session(d, parsed, meta):
    os.makedirs(d, exist_ok=True)
    def w(name, header, rows):
        with open(os.path.join(d, name), "w") as f:
            f.write(header + "\n"); f.writelines(",".join(map(str, r)) + "\n" for r in rows)
    w("imu.csv", "t_us,ax,ay,az,gx,gy,gz", parsed["imu"])
    w("hr.csv", "t_us,bpm,spo2,valid", [[t, b, s, int(b > 0)] for t, b, s in parsed["hr"]])
    w("markers.csv", "t_us,kind,label", [[t, "button", k] for t, k in parsed["markers"]])
    w("events_device.csv", "t_us,event_mask,score", parsed["events"])
    json.dump(dict(meta, parse_errors=parsed["bad"]), open(os.path.join(d, "meta.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port"); ap.add_argument("--from-file"); ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", required=True); ap.add_argument("--subject", required=True)
    ap.add_argument("--wrist", choices=["L", "R"], required=True); ap.add_argument("--dominant", choices=["L", "R"])
    ap.add_argument("--type", choices=["lab_falls", "lab_adl_scripted", "free_living"], required=True)
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    meta = dict(subject_id=a.subject, wrist=a.wrist, dominant=a.dominant, session_type=a.type, notes=a.notes,
                start_local=time.strftime("%Y-%m-%dT%H:%M:%S"), source=a.port or a.from_file)
    if a.from_file:
        lines = open(a.from_file, errors="replace").read().splitlines()
    else:
        import serial
        s = serial.Serial(a.port, a.baud, timeout=1); lines = []
        print("recording... Ctrl+C to stop", file=sys.stderr)
        try:
            while True:
                lines.append(s.readline().decode(errors="replace"))
                if len(lines) % 520 == 0: print(f"\r{len(lines)} lines", end="", file=sys.stderr)
        except KeyboardInterrupt:
            pass
    p = parse_lines(lines); write_session(a.out, p, meta)
    print(f"\nwrote {a.out}: {len(p['imu'])} imu, {len(p['hr'])} hr, {len(p['markers'])} markers, {p['bad']} bad lines")
    print("next: python tools/validate_recording.py", a.out)


if __name__ == "__main__":
    main()
