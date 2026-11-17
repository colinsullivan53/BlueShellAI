import mmap
import os 
import struct 
import sys
import time

from blueshell import config

class Memory:
    def __init__(self, pid):
        self.pid = pid
        self.ram = None

    def attach(self, timeout=30.0, alive=lambda: True):
        deadline = time.time() + timeout

        while True:
            if not alive():
                raise RuntimeError("Dolphin exited before the game booted")

            if sys.platform == "win32":
                        
                name = f"dolphin-emu.{self.pid}"
                try:
                    mapped = mmap.mmap(-1, config.BLOCK_SIZE, tagname=name, access=mmap.ACCESS_WRITE)
                except OSError:
                    mapped = None

                # tagname creates an empty block if Dolphin hasn't made one yet
                if mapped is not None and mapped[0:6] != b"\0" * 6: # game ID set
                    self.ram = mapped
                elif mapped is not None:
                    mapped.close()
            else:
                name = f"dolphin-emu.{self.pid}"
                try:
                    fds = os.listdir(f"/proc/{self.pid}/fd")
                except OSError:
                    fds = []

                for fd in fds:
                    path = f"/proc/{self.pid}/fd/{fd}"
                    try:
                        if name not in os.readlink(path):
                            continue
                        with open(path, "r+b") as block_file:
                            ram = mmap.mmap(block_file.fileno(), 0)
                    except OSError:
                        continue

                    if ram[0:6] != b"\0" * 6: # game ID set
                        self.ram = ram
                        break
                    ram.close()
            if self.ram is not None:
                return self

            if time.time() > deadline:
                raise RuntimeError("Dolphin is running but the game never booted")
            time.sleep(0.25)




    def _offset_of(self, address, size):
        physical = address & 0x3FFFFFFF # drop cached/uncached bits

        if physical + size <= config.MEM1_SIZE:
            return physical

        mem2_relative = physical - 0x10000000
        if physical >= 0x10000000 and mem2_relative + size <= config.MEM2_SIZE:
            return config.MEM2_OFFSET + mem2_relative

        raise ValueError(f"address {address:#010x} not in RAM")

    def read(self, address, size):
        offset = self._offset_of(address, size)
        return self.ram[offset:offset + size]

    def write(self, address, data):
        offset = self._offset_of(address, len(data))
        self.ram[offset:offset + len(data)] = data

    def _read_value(self, format, address):
        size = struct.calcsize(format)
        return struct.unpack(format, self.read(address, size))[0]

    # big-endian
    def u8(self, address):
        return self._read_value(">B", address)

    def u16(self, address):
        return self._read_value(">H", address)

    def u32(self, address):
        return self._read_value(">I", address)

    def s32(self, address):
        return self._read_value(">i", address)

    def f32(self, address):
        return self._read_value(">f", address)

    def ptr(self, base, *offsets):
        # ptr(A, o1, o2) == *(*(A) + o1) + o2
        address = base
        for offset in offsets:
            pointer = self.u32(address)
            in_mem1 = 0x80000000 <= pointer < 0x81800000
            in_mem2 = 0x90000000 <= pointer < 0x94000000
            if not in_mem1 and not in_mem2:
                return None
            address = pointer + offset
        return address

    def game_id(self):
        return self.read(0x80000000, 6).decode("ascii", "replace")

    def close(self):
        if self.ram:
            self.ram.close()
            self.ram = None
