# Linux controller
import os
import time

from blueshell import config

class PipePad:
    NAME = "bsl_pad"
    HOTKEY_NAME = "bsl_hotkeys"
    CONTROL_NAME = "bsl_control"    
    ACK_NAME = "bsl_ack"            

    def __init__(self, user_dir):
        self.pipe_dir = os.path.join(user_dir, "Pipes")
        self.control_path = os.path.join(user_dir, self.CONTROL_NAME)
        self.ack_path = os.path.join(user_dir, self.ACK_NAME)

        self.pad_pipe = None
        self.hotkey_pipe = None
        self.control_pipe = None
        self.ack_pipe = None
        self.ack_fd = None
        self.read_frame = None

    def config_files(self):
        device = f"Pipe/0/{self.NAME}"
        hotkey_device = f"Pipe/0/{self.HOTKEY_NAME}"

        buttons = {}
        for button in config.BUTTONS:
            buttons[button] = f"Button {button}"

        main = {"Up": "Axis MAIN Y +"}
        main["Down"] = "Axis MAIN Y -"
        main["Left"] = "Axis MAIN X -"
        main["Right"] = "Axis MAIN X +"

        c_stick = {"Up": "Axis C Y +"}
        c_stick["Down"] = "Axis C Y -"
        c_stick["Left"] = "Axis C X -"
        c_stick["Right"] = "Axis C X +"

        hotkeys = {"General/Take Screenshot": "Button X"}

        gcpad_config = config.gcpad_ini(device, buttons, main, c_stick)
        hotkey_config = config.hotkeys_ini(hotkey_device, hotkeys)
        return {"GCPadNew.ini": gcpad_config, "Hotkeys.ini": hotkey_config}

    def prepare(self): 
        os.makedirs(self.pipe_dir, exist_ok=True)

        # write input pipefiles
        for name in (self.NAME, self.HOTKEY_NAME):
            path = os.path.join(self.pipe_dir, name)
            if not os.path.exists(path):
                os.mkfifo(path)

        # write control pipefiles
        for path in (self.control_path, self.ack_path):
            if not os.path.exists(path):
                os.mkfifo(path)

        # non-blocking or we hang on dolphin
        self.ack_fd = os.open(self.ack_path, os.O_RDONLY | os.O_NONBLOCK)

    def connect(self, alive=lambda: True, timeout=60.0):
        self.pad_pipe = self._open_writer(os.path.join(self.pipe_dir, self.NAME), alive, timeout)
        self.hotkey_pipe = self._open_writer(os.path.join(self.pipe_dir, self.HOTKEY_NAME), alive, timeout)
        self.control_pipe = self._open_writer(self.control_path, alive, timeout)

        os.set_blocking(self.ack_fd, True)
        self.ack_pipe = os.fdopen(self.ack_fd, "r")

    def _open_writer(self, path, alive, timeout):
        deadline = time.time() + timeout

        while True:
            try:
                fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
                break
            except OSError:
                if not alive():
                    raise RuntimeError("Dolphin exited before opening pipes")
                if time.time() > deadline:
                    raise RuntimeError(f"Dolphin never opened {path}")
                time.sleep(0.1)

        os.set_blocking(fd, True)
        return os.fdopen(fd, "w", buffering=1)

    def _send(self, command, pipe=None):
        if pipe is None:
            pipe = self.pad_pipe
        pipe.write(command + "\n")

    def press(self, button):
        self._send(f"PRESS {button}")

    def release(self, button):
        self._send(f"RELEASE {button}")

    def stick(self, x, y):
        # param is [-1,1], pipe axis is [0, 1]
        pipe_x = (x + 1) / 2
        pipe_y = (y + 1) / 2
        self._send(f"SET MAIN {pipe_x:.3f} {pipe_y:.3f}")

    def flush(self):
        pass 

    def _control(self, command):
        self.control_pipe.write(command + "\n")
        reply = self.ack_pipe.readline().strip()

        if reply == "":
            raise RuntimeError(f"Dolphin closed the control pipe during '{command}'")
        if reply != "OK":
            raise RuntimeError(f"Dolphin refused '{command}': {reply}")

    def pause(self):
        self._control("PAUSE")

    def advance(self, frames, capture=False):
        self._control(f"{'FRAME' if capture else 'STEP'} {frames}")

    def load_state(self, slot=1):
        # must be paused
        self._control(f"LOAD {slot}")

    def save_state(self):
        self._control("SAVE 1")

    def screenshot(self):
        self._send(f"PRESS X", self.hotkey_pipe)
        time.sleep(0.1)
        self._send(f"RELEASE X", self.hotkey_pipe)

    def close(self):
        for pipe in (self.pad_pipe, self.hotkey_pipe, self.control_pipe, self.ack_pipe):
            if pipe:
                pipe.close()
