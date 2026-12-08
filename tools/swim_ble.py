"""Bluetooth transport for the battery-powered Swim Logger."""
import asyncio
import json
import secrets
import struct
import zlib

from demo.telemetry import Metadata, Sample

SERVICE = "6e0a6a01-57cd-4070-9f68-01af993f5500"
COMMAND = "6e0a6a02-57cd-4070-9f68-01af993f5500"
STATUS = "6e0a6a03-57cd-4070-9f68-01af993f5500"
PREVIEW = "6e0a6a04-57cd-4070-9f68-01af993f5500"
DOWNLOAD = "6e0a6a05-57cd-4070-9f68-01af993f5500"
PACKET = struct.Struct("<BBHIIII")
FRAME = struct.Struct("<IHH6h")
CHUNK = struct.Struct("<II")
ACTIONS = {"calibrate": 1, "start": 2, "end": 3, "bin": 4, "events": 5}


class SwimLinkError(RuntimeError):
    pass


async def discover(device=None):
    from bleak import BleakClient, BleakScanner

    def matches(found, advertisement):
        return (SERVICE in advertisement.service_uuids and
                (device is None or device.casefold() in
                 (found.address.casefold(), (found.name or "").casefold())))

    found = await BleakScanner.find_device_by_filter(matches, timeout=10, service_uuids=[SERVICE])
    if found is None:
        raise SwimLinkError("No Swim Logger found. Power on the Bluetooth build and close other clients.")
    return BleakClient(found, timeout=12)


async def status(client):
    try:
        async with asyncio.timeout(8):
            payload = await client.read_gatt_char(STATUS)
        data = json.loads(bytes(payload))
        if not isinstance(data, dict) or data.get("v") != 1 or type(data.get("boot")) is not int:
            raise ValueError("wrong control protocol")
    except (TimeoutError, ValueError) as error:
        raise SwimLinkError(f"Couldn't read a valid Swim Logger status: {error}") from error
    return data


class Controller:
    def __init__(self, client):
        self.client = client
        self.boot = None

    async def read_status(self):
        current = await status(self.client)
        if self.boot is not None and current["boot"] != self.boot:
            raise SwimLinkError("The logger rebooted. Reconnect and check its state before retrying.")
        self.boot = current["boot"]
        return current

    async def send(self, action, session=0, offset=0, timeout=17):
        if self.boot is None:
            await self.read_status()
        request = secrets.randbelow(2**32 - 1) + 1
        packet = PACKET.pack(1, ACTIONS[action], 0, request, self.boot, session, offset)
        try:
            async with asyncio.timeout(timeout):
                await self.client.write_gatt_char(COMMAND, packet, response=True)
                while True:
                    current = await self.read_status()
                    if current.get("id") == request and current.get("result") != "pending":
                        if current.get("result") == "ok":
                            return current
                        raise SwimLinkError(current.get("detail") or f"Failed to {action}.")
                    await asyncio.sleep(.07)
        except TimeoutError as error:
            raise SwimLinkError(f"No {action} confirmation. Check Bluetooth status before retrying.") from error

    async def download(self, kind, session, output):
        offset = 0
        total = None
        while total is None or offset < total:
            current = await self.send(kind, session, offset, timeout=8)
            async with asyncio.timeout(8):
                packet = bytes(await self.client.read_gatt_char(DOWNLOAD))
            if len(packet) <= CHUNK.size:
                raise SwimLinkError("The logger returned an empty download chunk.")
            received_offset, expected_crc = CHUNK.unpack_from(packet)
            data = packet[CHUNK.size:]
            size = current.get("size")
            if (type(size) is not int or not 0 < size <= 2**32 - 1 or
                    (total is not None and size != total) or received_offset != offset or
                    offset + len(data) > size or zlib.crc32(data) != expected_crc):
                raise SwimLinkError("Download failed its offset, size or CRC check.")
            total = size
            output.write(data)
            offset += len(data)
        return offset


class PreviewDecoder:
    def __init__(self):
        self.index = None
        self.last_us = None

    def push(self, packet):
        if len(packet) != FRAME.size:
            return None
        lo, hi, raw_index, *axes = FRAME.unpack(packet)
        stamp = (hi << 32) | lo
        if self.last_us is not None and stamp <= self.last_us:
            return None
        if self.index is None:
            self.index = raw_index
        else:
            self.index += (raw_index - self.index) & 0xffff
        self.last_us = stamp
        return Sample(stamp, self.index, tuple(axes[:3]), tuple(axes[3:]))


async def preview_events(stop, device=None):
    from bleak.exc import BleakError

    receiver = PreviewDecoder()
    queue = asyncio.Queue(maxsize=128)

    def received(_characteristic, packet):
        sample = receiver.push(packet)
        if sample is not None and not queue.full():
            queue.put_nowait(sample)

    try:
        link = await discover(device)
        async with link:
            state = await status(link)
            if not state.get("imu"):
                raise SwimLinkError(state.get("detail") or "The logger did not detect the IMU.")
            yield Metadata(state["preview_hz"], state["as"], state["gs"])
            await link.start_notify(PREVIEW, received)
            while not stop.is_set() and link.is_connected:
                try:
                    yield await asyncio.wait_for(queue.get(), .25)
                except TimeoutError:
                    continue
            if not stop.is_set():
                raise SwimLinkError("Bluetooth disconnected.")
    except BleakError as error:
        raise SwimLinkError(str(error)) from error
