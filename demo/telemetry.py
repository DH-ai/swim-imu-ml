"""Versioned USB messages from the teaching firmware."""
from dataclasses import dataclass

MAX_LINE_BYTES = 96


@dataclass(frozen=True)
class Metadata:
    hz: int
    accel_lsb_per_g: int
    gyro_lsb_per_dps_x10: int


@dataclass(frozen=True)
class Sample:
    t_us: int
    index: int
    accel: tuple[int, int, int]
    gyro: tuple[int, int, int]


@dataclass(frozen=True)
class DeviceError:
    message: str


def parse_line(line):
    fields = line.decode("ascii").rstrip("\r").split(",")
    if fields[0] == "ERROR" and len(fields) == 2 and fields[1]:
        return DeviceError(fields[1])
    if fields[:2] == ["META", "1"] and len(fields) == 5:
        hz, accel_scale, gyro_scale = map(int, fields[2:])
        if 1 <= hz <= 200 and 1 <= accel_scale <= 65535 and 1 <= gyro_scale <= 65535:
            return Metadata(hz, accel_scale, gyro_scale)
    if fields[:2] == ["IMU", "1"] and len(fields) == 10:
        t_us, index, *channels = map(int, fields[2:])
        if (0 <= t_us < 2**64 and 0 <= index < 2**32 and
                all(-32768 <= value <= 32767 for value in channels)):
            return Sample(t_us, index, tuple(channels[:3]), tuple(channels[3:]))
    raise ValueError("unrecognized demo message")


class StreamDecoder:
    """Retain partial lines and recover at the next newline after oversized input."""

    def __init__(self):
        self.pending = bytearray()
        self.discard = False
        self.rejected = 0

    def feed(self, chunk):
        for byte in chunk:
            if byte == 10:
                if self.pending:
                    try:
                        yield parse_line(bytes(self.pending))
                    except ValueError:
                        self.rejected += 1
                self.pending.clear()
                self.discard = False
            elif not self.discard:
                if len(self.pending) < MAX_LINE_BYTES:
                    self.pending.append(byte)
                else:
                    self.pending.clear()
                    self.discard = True
                    self.rejected += 1


def serial_events(port_name, stop):
    import serial

    decoder = StreamDecoder()
    with serial.Serial(baudrate=115200, timeout=0.1, exclusive=True) as port:
        port.dtr = False
        port.rts = False
        port.port = port_name
        port.open()
        while not stop.is_set():
            chunk = port.read(min(port.in_waiting, 4096) or 1)
            for event in decoder.feed(chunk):
                yield event, decoder.rejected, ""
