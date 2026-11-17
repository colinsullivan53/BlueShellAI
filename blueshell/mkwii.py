# Mario Kart Wii race state from RAM
import struct

from blueshell import config

def _read_vec3(memory, address):
    return struct.unpack(">3f", memory.read(address, 12))


class MKWii:
    def __init__(self, memory):
        self.memory = memory

        game_id = memory.game_id()
        if game_id not in config.GLOBALS:
            raise ValueError(f"unsupported game id {game_id}")
        self.race_info, self.player_holder = config.GLOBALS[game_id]

    def _player(self):
        return self.memory.ptr(self.race_info, config.RI_PLAYERS, 0, 0)

    def frame(self):
        player = self._player()
        if player is None:
            return None
        return self.memory.u32(player + config.P_FRAMES)

    def _timer_seconds(self, timer_address):
        minutes = self.memory.u16(timer_address + 4)
        seconds = self.memory.u8(timer_address + 6)
        milliseconds = self.memory.u16(timer_address + 8)
        return minutes * 60 + seconds + milliseconds / 1000

    def lap_splits(self): 
        player = self._player()
        if player is None:
            return []

        splits_address = self.memory.u32(player + config.P_SPLITS)
        lap = self.memory.u16(player + config.P_LAP)
        laps_finished = max(0, min(3, lap - 1))

        splits = []
        for lap_index in range(laps_finished):
            splits.append(self._timer_seconds(splits_address + config.TIMER_SIZE * lap_index))
        return splits

    def finish_time(self):
        player = self._player()
        if player is None:
            return None

        flags = self.memory.u32(player + config.P_FLAGS)
        if not flags & config.FLAG_FINISHED:
            return None

        finish_address = self.memory.u32(player + config.P_FINISH)
        return self._timer_seconds(finish_address)

    def state(self): 
        memory = self.memory

        race_info = memory.ptr(self.race_info, 0)
        player = self._player()
        kart_move = memory.ptr(self.player_holder, *config.KART_MOVE)
        kart_physics = memory.ptr(self.player_holder, *config.KART_PHYS)
        surface = memory.ptr(self.player_holder, *config.KART_SURFACE)
        item = memory.ptr(self.player_holder, *config.KART_ITEM)

        if None in (race_info, player, kart_move, kart_physics, surface, item):
            return None

        player_flags = memory.u32(player + config.P_FLAGS)
        surface_flags = memory.u32(surface)

        return {
            # race
            "frame": memory.u32(player + config.P_FRAMES),
            "stage": memory.u32(race_info + config.RI_STAGE),
            "completion": memory.f32(player + config.P_COMPLETION),
            "completion_max": memory.f32(player + config.P_COMPLETION_MAX),
            "lap": memory.u16(player + config.P_LAP),
            "checkpoint": memory.u16(player + config.P_CHECKPOINT),
            "wrong_way": bool(player_flags & config.FLAG_WRONG_WAY),
            "finished": bool(player_flags & config.FLAG_FINISHED),

            # physics
            "speed": memory.f32(kart_move + config.KM_SPEED),
            "pos": _read_vec3(memory, kart_physics + config.PH_POS),
            "vel": _read_vec3(memory, kart_physics + config.PH_VEL),
            "facing": _read_vec3(memory, kart_move + config.KM_FACING),

            # surface
            "offroad": bool(surface_flags & config.SURF_OFFROAD),
            "airborne": not surface_flags & config.SURF_GROUND,
            "airtime": memory.u16(kart_move + config.KM_AIRTIME),

            # drift / boost
            "drift_state": memory.u16(kart_move + config.KM_DRIFT_STATE),
            "mt_charge": memory.u16(kart_move + config.KM_MT_CHARGE),
            "smt_charge": memory.u16(kart_move + config.KM_SMT_CHARGE),
            "mt_boost": memory.u16(kart_move + config.KM_MT_BOOST),
            "mushroom_boost": memory.u16(kart_move + config.KM_MUSHROOM_BOOST),

            # items
            "item": memory.s32(item),
            "item_count": memory.s32(item + 4),
        }
