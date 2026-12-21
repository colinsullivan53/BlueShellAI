# Static config and constants for blueshell

BUTTONS = ("A", "B", "X", "Y", "Z", "START", "L", "R", "D_UP", "D_DOWN", "D_LEFT", "D_RIGHT")

# Dolphin controller binds 
def gcpad_ini(device, buttons, stick, c_stick):
    config = "[GCPad1]\n"
    config += (f"Device = {device}\n")

    config += (f"Buttons/A = `{buttons['A']}`\n")
    config += (f"Buttons/B = `{buttons['B']}`\n")
    config += (f"Buttons/X = `{buttons['X']}`\n")
    config += (f"Buttons/Y = `{buttons['Y']}`\n")
    config += (f"Buttons/Z = `{buttons['Z']}`\n")
    config += (f"Buttons/Start = `{buttons['START']}`\n")

    config += (f"D-Pad/Up = `{buttons['D_UP']}`\n")
    config += (f"D-Pad/Down = `{buttons['D_DOWN']}`\n")
    config += (f"D-Pad/Left = `{buttons['D_LEFT']}`\n")
    config += (f"D-Pad/Right = `{buttons['D_RIGHT']}`\n")

    config += (f"Main Stick/Up = `{stick['Up']}`\n")
    config += (f"Main Stick/Down = `{stick['Down']}`\n")
    config += (f"Main Stick/Left = `{stick['Left']}`\n")
    config += (f"Main Stick/Right = `{stick['Right']}`\n")
    config += (f"Main Stick/Modifier/Range = 50.0\n")

    config += (f"C-Stick/Up = `{c_stick['Up']}`\n")
    config += (f"C-Stick/Down = `{c_stick['Down']}`\n")
    config += (f"C-Stick/Left = `{c_stick['Left']}`\n")
    config += (f"C-Stick/Right = `{c_stick['Right']}`\n")
    config += (f"C-Stick/Modifier/Range = 50.0\n")

    config += (f"Triggers/L = `{buttons['L']}`\n")
    config += (f"Triggers/R = `{buttons['R']}`\n")
    config += (f"Triggers/L-Analog = `{buttons['L']}`\n")
    config += (f"Triggers/R-Analog = `{buttons['R']}`\n")
    return config


# Dolphin hotkey binds
def hotkeys_ini(device, hotkeys):
    """hotkeys: {"Group/Name": control}, e.g. {"General/Take Screenshot": "Button X"}"""
    config = "[Hotkeys]\n"
    config += (f"Device = {device}\n")
    for name, control in hotkeys.items():
        config += (f"{name} = `{control}`\n")
    return config


DOLPHIN_INI = """[General]
HotkeysRequireFocus = False
[Core]
SIDevice0 = 6
SIDevice1 = 0
SIDevice2 = 0
SIDevice3 = 0
EmulationSpeed = {speed}
[DSP]
Backend = No Audio Output
[Input]
BackgroundInput = True
[Interface]
ConfirmStop = False
PauseOnFocusLost = False
UsePanicHandlers = False 
OnScreenDisplayMessages = False
[Analytics]
Enabled = False
PermissionAsked = True
[AutoUpdate]
UpdateTrack =
"""

# disable all wii remotes
WIIMOTE_INI = """
[Wiimote1]
Source = 0
[Wiimote2]
Source = 0
[Wiimote3]
Source = 0
[Wiimote4]
Source = 0
"""

 
MEM1_SIZE = 0x01800000 # 24 MiB (game memory, 0x80000000 / 0xC0000000)
L1_SIZE = 0x00040000 # 256 KiB 
MEM2_SIZE = 0x04000000 # 64 MiB (game memory, 0x90000000 / 0xD0000000)
MEM1_BLOCK = 0x02000000 # dolphin rounds MEM1 up to 32 MiB 
MEM2_OFFSET = MEM1_BLOCK + L1_SIZE
BLOCK_SIZE = MEM1_BLOCK + L1_SIZE + MEM2_SIZE


# Mario Kart Wii addresses  

GLOBALS = {
    # RaceInfo*, PlayerHolder* (KartObjectManager)
    "RMCE01": (0x809B8F70, 0x809BD110),
    "RMCP01": (0x809BD730, 0x809C18F8),  
}

# RaceInfo (*RaceInfo global)
RI_PLAYERS = 0x0C        # RaceInfoPlayer*[]
RI_TIMER = 0x20          # u32: frames since countdown start
RI_STAGE = 0x28          # u32: 0 intro, 1 countdown, 2 racing, 4 finished

# RaceInfoPlayer (player 0)
P_CHECKPOINT = 0x0A      # u16: checkpoint id
P_COMPLETION = 0x0C      # f32: 1.0 = start of lap 1 ... 4.0 = finish (3 laps)
P_COMPLETION_MAX = 0x10  # f32: furthest point ever reached
P_PLACE = 0x20           # u8
P_LAP = 0x24             # u16: 0 before the line, 1..3, 4 after finishing
P_MAX_LAP = 0x26         # u8: highest lap reached
P_KCP = 0x27             # u8: current key checkpoint
P_FRAMES = 0x2C          # u32: ticks once per game frame
P_FLAGS = 0x38           # u32 bits below
FLAG_WRONG_WAY = 0x4     # set ~50 frames after driving backwards
FLAG_FINISHED = 0x2
P_SPLITS = 0x3C          # -> Timer[3], cumulative time at end of each lap
P_FINISH = 0x40          # -> Timer, final time
# Timer (0xC bytes): +4 u16 minutes, +6 u8 seconds, +8 u16 milliseconds
TIMER_SIZE = 0xC

# Kart objects (*PlayerHolder)
KART_MOVE = (0x20, 0x0, 0x10, 0x10, 0x0)       # KartMove
KM_SPEED = 0x20           # f32
KM_FACING = 0x5C          # Vec3 f32: unit forward vector
KM_DRIFT_STATE = 0xFC     # u16: 0 none, 1 charging, 2 blue MT ready (3 maybe orange)
KM_MT_CHARGE = 0xFE       # u16: blue mini-turbo at 270
KM_SMT_CHARGE = 0x100     # u16: keeps charging after 270 (orange threshold unverified)
KM_MT_BOOST = 0x10C       # u16: frames of mini-turbo boost left
KM_MUSHROOM_BOOST = 0x110 # u16: frames of mushroom boost left (90 per mushroom)
KM_BOOST_TYPES = 0x118    # u16: bits: 0x1 mini-turbo, 0x4 mushroom
KM_AIRTIME = 0x21A        # u16: frames airborne

KART_PHYS = (0x20, 0x0, 0x0, 0x8, 0x90, 0x0)
PH_POS = 0x18             # Vec3 f32: x, y, z
PH_VEL = 0x1E4            # Vec3 f32: displacement per frame

KART_SURFACE = (0x20, 0x0, 0x0, 0x30, 0x2C)    # u32 bits below
SURF_GROUND = 0x1000      # any wheel on ground (clear = airborne)
SURF_OFFROAD = 0x40       # grass/dirt (speed capped ~36)

KART_ITEM = (0x20, 0x0, 0x0, 0x14, 0x8, 0x8C)  # s32 item id, then s32 count
# time trial: 4 mushroom, 5 triple mushroom, 20 none

# action = ({buttons held}, stick x).  
ACTIONS = [
    ({"A"}, 0.0),         # forward
    ({"A"}, -1.0),        # turn left
    ({"A"}, 1.0),         # turn right
    ({"A", "R"}, -1.0),   # drift left
    ({"A", "R"}, 1.0),    # drift right
    ({"A", "L"}, 0.0),    # use item forward
    ({"A"}, -0.5),        # slight left
    ({"A"}, 0.5),         # slight right
    ({"A", "R"}, 0.0),    # hold drift, neutral stick
    (set(), 0.0),         # no gas 
    (set(), -1.0),        # no gas, turn left
    (set(), 1.0),         # no gas, turn right
    ({"B"}, 0.0),         # brake
]

# reward = laps of progress * REWARD_PER_LAP - STEP_PENALTY, + (FINISH_PAR - seconds) on finish
REWARD_PER_LAP = 100
STEP_PENALTY = 0.05
FINISH_PAR = 150
WRONG_WAY_PENALTY = 0.01
MT_BONUS = 0

# old observations: absolute world position/velocity/facing, which only mean something on one track
# OBSERVATIONS = [
#     "speed", "lap_frac",
#     "x", "y", "z",
#     "vx", "vy", "vz",
#     "fx", "fy", "fz",
#     "offroad", "airborne",
#     "drift_state", "mt_charge", "mt_boost", "mushroom_boost",
#     "wrong_way", "items",
# ]

# track observations: the racing line (tracks/<track>.csv) at fixed distances ahead of the kart
LOOKAHEAD_DISTANCES = [1500, 3000, 6000, 12000, 24000]   # world units along the line; full speed is ~5,000 units/s
OFFSET_SCALE = 3000             # world units

# order matches MKWiiEnv._observe(). Everything is relative to the kart, so it means the same on any track.
OBSERVATIONS = [
    "speed",
    "v_forward", "v_side", "vy",   # velocity along the kart's facing, sideways to it, and vertical
    "offroad", "airborne",
    "drift_state", "mt_charge", "mt_boost", "mushroom_boost",
    "wrong_way", "items",
] + [f"route{d}_angle" for d in LOOKAHEAD_DISTANCES] + ["route_offset"]
# routeD_angle: angle to the racing line D units further along it / pi, in [-1, 1]; 0 = straight ahead, positive = left
# route_offset: kart's sideways distance from the line / OFFSET_SCALE, clipped to [-1, 1]; positive = left of it
