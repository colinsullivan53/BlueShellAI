import os
import shutil 
import subprocess
import sys 

from blueshell import config
from blueshell.memory import Memory

if sys.platform == "win32":
    from blueshell.xinput import XInputPad   # needs vgamepad
else:
    from blueshell.pipepad import PipePad

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_exe():
    if os.environ.get("DOLPHIN_EXE"):
        return os.environ["DOLPHIN_EXE"]

    if sys.platform == "win32":
        return os.path.join(ROOT, "dolphin", "Dolphin-x64", "Dolphin.exe")
 
    for source_dir in (os.path.join(ROOT, "dolphin-src"), os.path.expanduser("~/dolphin-src")):
        built = os.path.join(source_dir, "build", "Binaries", "dolphin-emu-nogui")
        if os.path.exists(built):
            return built

    return shutil.which("dolphin-emu-nogui") or shutil.which("dolphin-emu") or "dolphin-emu-nogui"


def default_user_dir():
    # slurm/*.sbatch set BLUESHELL_USER_DIR to a per-job dir on node-local disk (Dolphin config + FIFOs)
    if os.environ.get("BLUESHELL_USER_DIR"):
        return os.environ["BLUESHELL_USER_DIR"]
    if sys.platform == "win32":
        return os.path.join(ROOT, "dolphin", "user") 
    return os.path.expanduser("~/.local/share/blueshell/user")


class Dolphin:
    # video: "Null", "D3D11", "OGL", "Vulkan".  speed: 1.0 realtime, 0 unlimited 
    # dump_frames: Dolphin writes every rendered frame to <user_dir>/Dump/Frames/*.avi (needs a real video backend)
    def __init__(self, iso, exe=None, user_dir=None, video="Null", speed=1.0, save_state=None, dump_frames=False):
        self.iso = os.path.abspath(iso)
        self.exe = exe or default_exe()
        self.user_dir = os.path.abspath(user_dir or default_user_dir())
        self.video = video
        self.speed = speed
        self.save_state = save_state
        self.dump_frames = dump_frames

        self.proc = None
        self.memory = None
        self.pad = None
        self.log = None
        self.log_path = None

    def start(self):
        if sys.platform == "win32":
            self.pad = XInputPad(self.user_dir)
        else:
            self.pad = PipePad(self.user_dir) 
        self._write_configs()
        self.pad.prepare()
        self._copy_save_state()
        self._launch()

        def alive():
            return self.proc.poll() is None

        try:
            self.pad.connect(alive=alive, timeout=60)
            self.memory = Memory(self.proc.pid).attach(timeout=60, alive=alive)
        except BaseException:
            self.stop()
            raise
        return self

    def _write_configs(self):
        # rewritten every launch
        config_dir = os.path.join(self.user_dir, "Config")
        os.makedirs(config_dir, exist_ok=True)

        dolphin_ini = config.DOLPHIN_INI.format(speed=self.speed)
        if self.dump_frames:
            dolphin_ini += "[Movie]\nDumpFrames = True\nDumpFramesSilent = True\n"
            shutil.rmtree(self.frame_dump_dir(), ignore_errors=True)   # old dumps would be mixed in
        config_files = {
            "Dolphin.ini": dolphin_ini,
            "WiimoteNew.ini": config.WIIMOTE_INI,
        }
        config_files.update(self.pad.config_files())

        for file_name, text in config_files.items():
            with open(os.path.join(config_dir, file_name), "w") as config_file:
                config_file.write(text)

    def frame_dump_dir(self):
        return os.path.join(self.user_dir, "Dump", "Frames")

    def frame_dumps(self):
        # Dolphin starts a new file when the resolution changes: framedump0.avi, framedump1.avi, ...
        if not os.path.isdir(self.frame_dump_dir()):
            return []
        names = sorted(name for name in os.listdir(self.frame_dump_dir()) if name.endswith(".avi"))
        return [os.path.join(self.frame_dump_dir(), name) for name in names]

    def _copy_save_state(self): 
        if not self.save_state:
            return
        state_copy = os.path.join(self.user_dir, "StateSaves", os.path.basename(self.save_state)) 
        if os.path.abspath(self.save_state) == state_copy:
            return
        os.makedirs(os.path.dirname(state_copy), exist_ok=True)
        shutil.copyfile(self.save_state, state_copy)

    def _launch(self):
        command = [self.exe, "-u", self.user_dir, "-v", self.video, "-e", self.iso]

        if sys.platform == "win32":
            command.insert(1, "-b")  # batch mode
        elif "nogui" in os.path.basename(self.exe):
            command += ["-p", "headless"]

        if self.save_state:
            command += ["-s", os.path.abspath(self.save_state)]

        self.log_path = os.path.join(self.user_dir, "dolphin.log")
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT)

    def stop(self):
        if self.pad:
            self.pad.close()
        if self.memory:
            self.memory.close()

        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

        if self.log:
            self.log.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
