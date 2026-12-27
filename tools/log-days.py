#!/usr/bin/env python3
"""Write standard input to one file per day, with the time in front of every line, and delete old lines.

  server 2>&1 | log-days.py FOLDER NAME      ->  FOLDER/NAME-2026-12-25.log

Lines older than IKARUS_LOG_HOURS (72) go, for each of our models in FOLDER, at the start and then every hour. Newer lines and other files stay.
Ends only when the input ends: the server must be able to write its last lines, and it fails without a reader.
In a systemd unit this needs KillMode=process.
"""
import math, os, re, select, signal, sys, time

OURS = re.compile(r"(?:qwen4|nano|flash-next)-(\d{4}-\d\d-\d\d)\.log(\.tmp)?")


def prune(folder, hours):
    """Delete every line older than `hours`. Days are complete by then, so nobody writes to these files any more."""
    cut = time.localtime(time.time() - hours * 3600)
    day, clock, today = time.strftime("%Y-%m-%d", cut), time.strftime("%H:%M:%S", cut).encode(), time.strftime("%Y-%m-%d")
    for name in os.listdir(folder):
        path, ours = os.path.join(folder, name), OURS.fullmatch(name)
        if not ours or not os.path.isfile(path) or ours[1] > day or ours[1] == today:
            continue
        if ours[2]:  # left behind when an earlier run was cut off before the rename
            if os.path.getmtime(path) < time.time() - 3600:
                os.unlink(path)
            continue
        keep = []
        if ours[1] == day:
            with open(path, "rb") as f:
                lines = f.readlines()
            keep = [line for line in lines if line[:8] >= clock]
            if len(keep) == len(lines):
                continue
        if keep:
            fd = os.open(path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with open(fd, "wb") as f:
                f.writelines(keep)
            os.replace(path + ".tmp", path)
        else:
            os.unlink(path)


def main():
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, signal.SIG_IGN)
    folder, name = sys.argv[1:3]
    try:
        hours = float(os.environ.get("IKARUS_LOG_HOURS") or 72)
    except ValueError:
        hours = 0.0
    if not (math.isfinite(hours) and 0 < hours < 100_000):
        hours = 72.0
    day, out, rest, tidied = None, None, b"", 0.0
    while True:
        ready = select.select([0], [], [], 3600)[0]
        data = os.read(0, 1 << 16) if ready else None
        now = time.time()
        lines = (rest + (data or b"")).split(b"\n")
        rest = lines.pop()
        if data == b"" and rest:
            lines, rest = [rest], b""
        # A full disk or a missing folder must never stop the server: drop the lines and go on reading.
        try:
            today = time.strftime("%Y-%m-%d", time.localtime(now))
            if lines and (out is None or today != day):
                os.makedirs(folder, mode=0o700, exist_ok=True)
                if out is not None:
                    os.close(out)
                    out = None
                out, day = os.open(os.path.join(folder, f"{name}-{today}.log"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), today
            if lines:
                stamp = (time.strftime("%H:%M:%S", time.localtime(now)) + f".{int(now * 1000) % 1000:03d} ").encode()
                os.write(out, b"".join(stamp + line + b"\n" for line in lines))
            if now - tidied > 3600 and os.path.isdir(folder):
                tidied = now
                prune(folder, hours)
        except OSError:
            pass
        if data == b"":
            return


main()
