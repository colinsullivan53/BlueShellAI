# Windows controller
import time

from blueshell import config
import vgamepad


def _xinput_connected():
    import ctypes
    xinput = ctypes.WinDLL("xinput1_4")
    state = (ctypes.c_byte * 16)()

    connected = set()
    for slot in range(4):
        if xinput.XInputGetState(slot, ctypes.byref(state)) == 0:
            connected.add(slot)
    return connected


class XInputPad:
    def __init__(self, user_dir): 
        self.vgamepad = vgamepad

        slots_before = _xinput_connected()
        self.gamepad = vgamepad.VX360Gamepad()
 
        found = set()
        for _ in range(40):
            found = _xinput_connected() - slots_before
            if found:
                break
            time.sleep(0.1)

        if found:
            self.index = min(found)
        else:
            self.index = 0

        self.read_frame = None

        xbutton = vgamepad.XUSB_BUTTON
        self.button_map = {
            "A": xbutton.XUSB_GAMEPAD_A,
            "B": xbutton.XUSB_GAMEPAD_B,
            "X": xbutton.XUSB_GAMEPAD_X,
            "Y": xbutton.XUSB_GAMEPAD_Y,
            "Z": xbutton.XUSB_GAMEPAD_RIGHT_SHOULDER,
            "START": xbutton.XUSB_GAMEPAD_START,
            "D_UP": xbutton.XUSB_GAMEPAD_DPAD_UP,
            "D_DOWN": xbutton.XUSB_GAMEPAD_DPAD_DOWN,
            "D_LEFT": xbutton.XUSB_GAMEPAD_DPAD_LEFT,
            "D_RIGHT": xbutton.XUSB_GAMEPAD_DPAD_RIGHT,
        }

    def config_files(self):
        device = f"XInput/{self.index}/Gamepad"

        buttons = {
            "A": "Button A",
            "B": "Button B",
            "X": "Button X",
            "Y": "Button Y",
            "Z": "Shoulder R",
            "START": "Start",
            "L": "Trigger L",
            "R": "Trigger R",
            "D_UP": "Pad N",
            "D_DOWN": "Pad S",
            "D_LEFT": "Pad W",
            "D_RIGHT": "Pad E",
        }
        stick = {"Up": "Left Y+", "Down": "Left Y-", "Left": "Left X-", "Right": "Left X+"}
        c_stick = {"Up": "Right Y+", "Down": "Right Y-", "Left": "Right X-", "Right": "Right X+"}
 
        hotkeys = {
            "Load State/Load State Slot 1": "Back",
            "Save State/Save State Slot 1": "Thumb L",
            "General/Take Screenshot": "Thumb R",
            "Frame Advance/Frame Advance": "Shoulder L",
        }

        gcpad_config = config.gcpad_ini(device, buttons, stick, c_stick)
        hotkey_config = config.hotkeys_ini(device, hotkeys)
        return {"GCPadNew.ini": gcpad_config, "Hotkeys.ini": hotkey_config}

    def prepare(self):
        pass

    def connect(self, alive=None, timeout=None):
        pass

    def press(self, button):
        # L/R are analog 
        if button in ("L", "R"):
            self.trigger(button, 1.0)
        else:
            self.gamepad.press_button(self.button_map[button])

    def release(self, button):
        if button in ("L", "R"):
            self.trigger(button, 0.0)
        else:
            self.gamepad.release_button(self.button_map[button])

    def stick(self, x, y):
        self.gamepad.left_joystick_float(x, y)

    def trigger(self, side, value):
        if side == "L":
            self.gamepad.left_trigger_float(value)
        else:
            self.gamepad.right_trigger_float(value)

    def flush(self):
        self.gamepad.update()

    def load_state(self, slot=1):
        if slot != 1:
            raise ValueError("Windows pad only has a hotkey for slot 1")
        frame_before = self.read_frame()

        # press back 
        self.gamepad.press_button(self.vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_BACK)
        self.gamepad.update()
        time.sleep(0.1)
        self.gamepad.release_button(self.vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_BACK)
        self.gamepad.update()

        self._wait_for_frame_change(frame_before, timeout=2.0) 
        time.sleep(0.3)
        
        self.frame_advance() # aligns frame boundary
        time.sleep(0.1)

    def save_state(self):
        self.gamepad.press_button(self.vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_THUMB)
        self.gamepad.update()
        time.sleep(0.1)
        self.gamepad.release_button(self.vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_THUMB)
        self.gamepad.update()

    def screenshot(self):
        self.gamepad.press_button(self.vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_THUMB)
        self.gamepad.update()
        time.sleep(0.1)
        self.gamepad.release_button(self.vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_THUMB)
        self.gamepad.update()

    def frame_advance(self):
        # 5ms poll time, 10ms hotkey buffer
        self.gamepad.press_button(self.vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER)
        self.gamepad.update()
        time.sleep(0.015)
        self.gamepad.release_button(self.vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER)
        self.gamepad.update()
        time.sleep(0.015)
    
    def _wait_for_frame_change(self, frame_before, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.read_frame() != frame_before:
                return True
            time.sleep(0.001)
        return False

    def pause(self):
        self.frame_advance() # pauses game
        time.sleep(0.1)
        self.frame_advance()
        time.sleep(0.1) # aligns frame boundary

    def advance(self, frames):
        for _ in range(frames):
            self._advance_one_frame()

    def _advance_one_frame(self):
        frame_before = self.read_frame()

        # retry if dolphin doesnt change
        for i in range(3):
            self.frame_advance()
            if self._wait_for_frame_change(frame_before, timeout=0.5): 
                time.sleep(0.01)
                return

        raise RuntimeError("frame advance hotkey did nothing (is Dolphin paused, hotkeys bound?)")

    def close(self):
        self.gamepad.reset()
        self.gamepad.update()
        del self.gamepad
