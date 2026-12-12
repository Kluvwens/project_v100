"""ARCTIC Fan Controller (USB HID 3904:f001) over /dev/hidraw, stdlib only.

Protocol (from the Linux 7.x hwmon driver, drivers/hwmon/arctic_fan_controller.c):
  OUT  32 bytes: [0x01, duty1 .. duty10 (0-100 %), zeros]   -- always all 10 channels
  IN   32 bytes: [0x01, duty1 .. duty10, rpm1 lo, rpm1 hi, ... rpm10]   ~1 Hz
  ACK   2 bytes: [0x02, status]   status 0x00 = ok, sent after each OUT (max ~0.6 s)
No GET_REPORT; the controller starts at 40 % and holds the last duty forever.
Channels here are 1-based, as on the board and in sysfs.
"""
import glob
import os
import select
import time

VID, PID = 0x3904, 0xF001
NUM = 10
SYMLINK = "/dev/arctic-fan"   # made by the udev rule


def find_device():
    if os.path.exists(SYMLINK):
        return os.path.realpath(SYMLINK)
    want = "HID_ID=0003:%08X:%08X" % (VID, PID)
    for d in sorted(glob.glob("/sys/class/hidraw/hidraw*")):
        try:
            with open(d + "/device/uevent") as f:
                if want in f.read().upper():
                    return "/dev/" + os.path.basename(d)
        except OSError:
            pass
    return None


class Controller:
    def __init__(self, path=None):
        self.path = path or find_device()
        if not self.path:
            raise OSError("ARCTIC fan controller not found")
        self.fd = os.open(self.path, os.O_RDWR | os.O_NONBLOCK)
        self.duty = None   # reported by the device (bytes 1-10)
        self.rpm = None
        self.status_time = 0.0

    def close(self):
        try:
            os.close(self.fd)
        except OSError:
            pass

    def _handle(self, data):
        """Returns the ACK status byte for an ACK report, else None."""
        if len(data) >= 2 and data[0] == 0x02:
            return data[1]
        if len(data) >= 31 and data[0] == 0x01:
            self.duty = list(data[1:1 + NUM])
            self.rpm = [data[11 + 2 * i] | (data[12 + 2 * i] << 8) for i in range(NUM)]
            self.status_time = time.monotonic()
        return None

    def poll(self, timeout=0.0):
        """Reads every pending report (waits up to timeout for the first). Returns the last ACK status or None."""
        ack = None
        end = time.monotonic() + timeout
        while True:
            left = max(0.0, end - time.monotonic())
            r, _, _ = select.select([self.fd], [], [], left)
            if not r:
                return ack
            try:
                data = os.read(self.fd, 64)
            except BlockingIOError:
                continue
            if not data:
                raise OSError("fan controller read returned nothing (unplugged?)")
            a = self._handle(data)
            if a is not None:
                ack = a
                end = time.monotonic()   # got the ACK; just drain what's left

    def set(self, duties, ack_timeout=1.5):
        """duties: 10 ints 0-100 (channel 1 first). Raises if the device doesn't ACK ok."""
        import fcntl
        # One writer from the daemon, stop hook or cron at a time, through the ACK.
        with open(os.path.join(os.path.dirname(__file__), ".controller.lock"), "a") as lock:
            deadline = time.monotonic() + 3
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("controller lock busy")
                    time.sleep(0.05)
            self._send(duties, ack_timeout)

    def _send(self, duties, ack_timeout):
        if len(duties) != NUM:
            raise ValueError("need %d duties" % NUM)
        buf = bytearray(32)
        buf[0] = 0x01
        for i, d in enumerate(duties):
            buf[1 + i] = max(0, min(100, int(round(d))))
        self.poll(0)            # drop stale reports / late ACKs first
        os.write(self.fd, bytes(buf))
        end = time.monotonic() + ack_timeout
        while time.monotonic() < end:
            a = self.poll(end - time.monotonic())
            if a is not None:
                if a != 0:
                    raise OSError("fan controller ACK error %d" % a)
                return
        raise TimeoutError("fan controller did not ACK")

    def wait_status(self, timeout=3.0):
        t0 = self.status_time
        end = time.monotonic() + timeout
        while time.monotonic() < end and self.status_time == t0:
            self.poll(end - time.monotonic())
        return self.status_time != t0
