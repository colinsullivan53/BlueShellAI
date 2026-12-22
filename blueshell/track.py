# Track checkpoints from tracks/<track>.csv: the game's invisible lines across the road that it uses
# for race progress, lap counting and respawns. (Not the same thing as model checkpoints, model_<step>.pt.)
#
# CSV columns used here:
#   id                          track checkpoint number, in lap order
#   left_x, left_z, right_x, right_z   the two ends of the line (world x/z, same units as the kart's pos)
#   next                        id(s) of the following checkpoint; "10;15" where the road forks
# Other columns (type, n_branches, group, respawn) are kept in the file but not needed here.
import csv
import math
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACKS_DIR = os.path.join(REPO, "tracks")             # checkpoint CSVs
TRACK_FILES_DIR = os.path.join(REPO, "track_files")   # save states: <track>/<start>/RMCE01.s01


def track_name(save_state):
    # save states live at track_files/<track>/<start>/RMCE01.s01, so the track is two folders up
    return os.path.normpath(os.path.abspath(save_state)).split(os.sep)[-3]


def csv_path(track):
    return os.path.join(TRACKS_DIR, f"{track}.csv")


class Track:
    def __init__(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"no track checkpoint CSV at {path} (needed for the track observations)")
        self.path = path
        self.midpoints = {}   # id -> (x, z) middle of the checkpoint line: the point the kart aims for
        self.next = {}        # id -> [next id, ...] (two ids at a fork)
        self.lines = {}       # id -> ((left_x, left_z), (right_x, right_z)), for drawing

        with open(path) as csv_file:
            for row in csv.DictReader(csv_file):
                checkpoint = int(row["id"])
                self.midpoints[checkpoint] = ((float(row["left_x"]) + float(row["right_x"])) / 2,
                                              (float(row["left_z"]) + float(row["right_z"])) / 2)
                self.next[checkpoint] = [int(n) for n in row["next"].split(";")]
                self.lines[checkpoint] = ((float(row["left_x"]), float(row["left_z"])),
                                          (float(row["right_x"]), float(row["right_z"])))

        for checkpoint, following in self.next.items():
            for n in following:
                if n not in self.midpoints:
                    raise ValueError(f"{path}: checkpoint {checkpoint} has next {n}, which is not in the file")
        self.warned = False

    @classmethod
    def for_save_state(cls, save_state):
        return cls(csv_path(track_name(save_state)))

    def upcoming(self, checkpoint, x, z, k):
        # ids of the k checkpoints after `checkpoint` (the last one the kart crossed).
        # At a fork, follow the branch whose checkpoint is closest to the kart.
        ids = []
        current = checkpoint
        for _ in range(k):
            following = self.next.get(current)
            if following is None:
                if not self.warned:
                    print(f"warning: game reported checkpoint {current}, not in {self.path}", flush=True)
                    self.warned = True
                break
            # if there is a fork, add the closest checkpoint 
            current = min(following, key=lambda n: math.dist(self.midpoints[n], (x, z)))
            ids.append(current)
        return ids

    def lookahead(self, checkpoint, x, z, fx, fz, k):
        # [(distance, angle), ...] from the kart at (x, z) to the middle of each of the next k checkpoints.
        # distance: straight-line, world units.
        # angle: radians in the kart's own frame, from atan2(sideways, forward); 0 = dead ahead,
        #        positive = to the kart's LEFT, negative = right, +-pi = directly behind
        #        (sign checked in Dolphin: steering left turns the facing toward positive angles). (fx, fz) is the kart's facing, flattened to the ground.
        # Missing entries (unknown checkpoint id) come back as (0.0, 0.0) so the length is always k.
        norm = math.hypot(fx, fz) or 1.0
        fx, fz = fx / norm, fz / norm

        result = []
        for n in self.upcoming(checkpoint, x, z, k):
            mid_x, mid_z = self.midpoints[n]
            dx, dz = mid_x - x, mid_z - z
            forward = dx * fx + dz * fz
            sideways = dx * fz - dz * fx
            result.append((math.hypot(dx, dz), math.atan2(sideways, forward)))
        return result + [(0.0, 0.0)] * (k - len(result))
