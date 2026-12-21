# Track racing line from tracks/<track>.csv: the points the game's CPU drivers follow around the lap
# (the course's ENPT points), joined into a polyline.
#
# CSV columns:
#   id          point number, in lap order
#   x, y, z     position (world units, same as the kart's pos)
#   next        id(s) of the following point; "31;35" where the route forks
import csv
import math
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACKS_DIR = os.path.join(REPO, "tracks")             # racing line CSVs
TRACK_FILES_DIR = os.path.join(REPO, "track_files")   # save states: <track>/<start>/RMCE01.s01

SEARCH_BACK = 3          # points behind the last known segment to start looking from (catches a parallel branch)
SEARCH_AHEAD = 8         # segments ahead of those to look for the kart in
LOST_DISTANCE = 3000     # further than this from every nearby segment (e.g. after a respawn): search the whole line


def track_name(save_state):
    # save states live at track_files/<track>/<start>/RMCE01.s01, so the track is two folders up
    return os.path.normpath(os.path.abspath(save_state)).split(os.sep)[-3]


def csv_path(track):
    return os.path.join(TRACKS_DIR, f"{track}.csv")


def closest_on_segment(point, start, end):
    # Where on the segment start -> end is closest to `point`?
    # Returns (fraction, distance): fraction 0 = at start, 1 = at end; distance in world units.
    # Uses x, y and z, so two roads stacked on top of each other don't get mixed up.
    px, py, pz = point
    sx, sy, sz = start
    ex, ey, ez = end
    dx, dy, dz = ex - sx, ey - sy, ez - sz

    length_squared = dx * dx + dy * dy + dz * dz
    if length_squared == 0:
        fraction = 0.0
    else:
        fraction = ((px - sx) * dx + (py - sy) * dy + (pz - sz) * dz) / length_squared
        fraction = max(0.0, min(1.0, fraction))

    closest = (sx + fraction * dx, sy + fraction * dy, sz + fraction * dz)
    return fraction, math.dist(point, closest)


def angle_to(kart_x, kart_z, facing_x, facing_z, target_x, target_z):
    # Angle from the kart's facing to the target, in radians: 0 = dead ahead,
    # positive = to the kart's LEFT, negative = right, +-pi = directly behind.
    dx = target_x - kart_x
    dz = target_z - kart_z
    forward = dx * facing_x + dz * facing_z
    sideways = dx * facing_z - dz * facing_x
    return math.atan2(sideways, forward)


class Track:
    def __init__(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"no track racing line CSV at {path} (needed for the track observations)")
        self.path = path
        self.points = {}     # id -> (x, y, z)
        self.next = {}       # id -> [next id, ...] (two ids at a fork)
        self.previous = {}   # id -> [previous id, ...] (two ids where branches merge)

        with open(path) as csv_file:
            for row in csv.DictReader(csv_file):
                point = int(row["id"])
                self.points[point] = (float(row["x"]), float(row["y"]), float(row["z"]))
                self.next[point] = [int(n) for n in row["next"].split(";")]

        # every piece of the line, as (from id, to id)
        self.segments = []
        for point, following in self.next.items():
            for n in following:
                if n not in self.points:
                    raise ValueError(f"{path}: point {point} has next {n}, which is not in the file")
                self.segments.append((point, n))
                self.previous.setdefault(n, []).append(point)

        self.segment = None   # the segment the kart was on last step (None = not known yet)

    @classmethod
    def for_save_state(cls, save_state):
        return cls(csv_path(track_name(save_state)))

    def reset(self):
        # call after loading a save state: the kart may be anywhere, so the next locate() searches the whole line
        self.segment = None

    def _ground_distance(self, a, b):
        # distance between points a and b, ignoring height
        ax, _, az = self.points[a]
        bx, _, bz = self.points[b]
        return math.hypot(bx - ax, bz - az)

    def _nearby_segments(self):
        # segments the kart could have moved onto since last step: step back a few points (in case it is on a
        # branch that split off just behind it), then walk forward from there
        starts = {self.segment[0]}
        for _ in range(SEARCH_BACK):
            for point in list(starts):
                starts.update(self.previous.get(point, []))   # a branch start may have none

        nearby = []
        frontier = {(a, b) for a in starts for b in self.next[a]}
        for _ in range(SEARCH_BACK + SEARCH_AHEAD + 1):
            nearby += frontier
            frontier = {(b, c) for _, b in frontier for c in self.next[b]}
        return nearby

    def _closest_segment(self, segments, pos):
        # (segment, fraction along it, distance) for whichever of `segments` is closest to pos
        best = None
        for a, b in segments:
            fraction, distance = closest_on_segment(pos, self.points[a], self.points[b])
            if best is None or distance < best[2]:
                best = ((a, b), fraction, distance)
        return best

    def locate(self, pos):
        # Which segment of the line is the kart on, and how far along it (0..1)?
        # Normally only looks near where the kart was last step. Searches the whole line at the start of an
        # episode, or when nothing nearby is close (the kart respawned after falling off).
        found = None
        if self.segment is not None:
            found = self._closest_segment(self._nearby_segments(), pos)
        if found is None or found[2] > LOST_DISTANCE:
            found = self._closest_segment(self.segments, pos)

        self.segment, fraction, _ = found
        return self.segment, fraction

    def _point_ahead(self, segment, fraction, distance, kart_x, kart_z):
        # (x, z) of the point `distance` world units further along the line from `fraction` of the way along
        # `segment`. At a fork, takes the branch whose next point is closest to the kart.
        start, end = segment
        remaining = distance + fraction * self._ground_distance(start, end)   # counted from the segment's start

        while remaining > self._ground_distance(start, end):
            remaining -= self._ground_distance(start, end)
            start = end
            end = min(self.next[start], key=lambda n: math.hypot(self.points[n][0] - kart_x,
                                                                 self.points[n][2] - kart_z))

        length = self._ground_distance(start, end) or 1.0
        sx, _, sz = self.points[start]
        ex, _, ez = self.points[end]
        return sx + remaining / length * (ex - sx), sz + remaining / length * (ez - sz)

    def _sideways_offset(self, segment, fraction, kart_x, kart_z):
        # how far the kart is to the side of the line, in world units: positive = kart is LEFT of it
        ax, _, az = self.points[segment[0]]
        bx, _, bz = self.points[segment[1]]
        length = math.hypot(bx - ax, bz - az) or 1.0
        along_x = (bx - ax) / length   # unit vector along the line
        along_z = (bz - az) / length

        on_line_x = ax + fraction * (bx - ax)   # the point on the line beside the kart
        on_line_z = az + fraction * (bz - az)
        return (kart_x - on_line_x) * along_z - (kart_z - on_line_z) * along_x

    def lookahead(self, pos, facing_x, facing_z, distances):
        # angles (radians, see angle_to) from the kart to the line `distances` world units further along it,
        # and the kart's sideways offset from the line (world units, positive = left of it).
        # (facing_x, facing_z) is the kart's facing, flattened to the ground.
        kart_x, _, kart_z = pos
        segment, fraction = self.locate(pos)

        angles = []
        for distance in distances:
            target_x, target_z = self._point_ahead(segment, fraction, distance, kart_x, kart_z)
            angles.append(angle_to(kart_x, kart_z, facing_x, facing_z, target_x, target_z))

        offset = self._sideways_offset(segment, fraction, kart_x, kart_z)
        return angles, offset
