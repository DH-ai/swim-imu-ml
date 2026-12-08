"""Make two distinct artificial recordings for rehearsing stroke review offline."""
import argparse
import math
from pathlib import Path
import zlib

from tools.session_io import DONE, FRAME, HEADER, SAMPLE
from swim_review.recording import Segment, load_recording, save_review


def crc(payload):
    return zlib.crc32(payload).to_bytes(4, "little")


def frame(kind, count, payload):
    header = FRAME.pack(kind, count, 0, len(payload), 0)[:-4]
    return header + crc(header + payload) + payload


def make(folder, role, session, amplitude, period):
    hz = 100
    samples = []
    marks = []
    for i in range(300 + 6 * period + 200):
        cycle, step = divmod(i - 300, period)
        angle = rate = 0.
        if 0 <= cycle < 6:
            phase = 2 * math.pi * step / period
            # Smoothly leave and return to rest once per marked cycle.
            angle = math.radians(amplitude + cycle % 3) * (1 - math.cos(phase))
            rate = (amplitude + cycle % 3) * 2 * math.pi * hz / period * math.sin(phase)
        a = round(4096 * math.sin(angle))
        z = round(4096 * math.cos(angle))
        g = round(32.8 * rate)
        axes = (0, a, z, g, 0, 0) if cycle < 3 else (-a, 0, z, 0, g, 0)
        samples.append(SAMPLE.pack(1_000_000 + i * 10_000, i, *axes))
    header = HEADER.pack(b"SWIMIMU1", 1, HEADER.size, session, hz, 200, 8, 1000,
                         4096, 328, 0x68, 0x68, 3, 0, b"SYNTHETIC_ONLY", 0, 0)[:-4]
    path = folder / f"SYNTHETIC_STROKES_{role}.BIN"
    with path.open("xb") as handle:
        handle.write(header + crc(header))
        for i in range(0, len(samples), 40):
            chunk = samples[i:i + 40]
            handle.write(frame(b"DATA", len(chunk), b"".join(chunk)))
        n = len(samples)
        handle.write(frame(b"DONE", 0, DONE.pack(n, 0, 0, 0, 0, n, 0, 0, 1_000_000 + n * 10_000)))
    rec = load_recording(path)
    width = period * 10_000
    for group, style in enumerate(("FREESTYLE", "BACKSTROKE")):
        start = 4_000_000 + 3 * group * width
        marks.append(Segment(start, start + 3 * width, style, "planned_timing", f"length-{group+1:02}", "length"))
        for j in range(3):
            begin = start + j * width
            marks.append(Segment(begin, begin + width, style, "planned_timing", f"stroke-{3*group+j+1:02}", "stroke"))
    marks.append(Segment(4_000_000, 4_000_000 + width // 2, "FREESTYLE", "planned_timing", "first-half-01", "phase"))
    save_review(path.with_suffix(".marks.json"), rec, marks, 25)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_folder", type=Path)
    folder = parser.parse_args().new_folder
    folder.mkdir(parents=True, exist_ok=False)
    make(folder, "TRAIN", 900031, 24, 180)
    make(folder, "SECOND", 900032, 27, 195)
