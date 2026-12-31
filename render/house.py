"""The calendar: a gabled wooden house with 24 doors, a cardboard wing for December 25 to 31, and then the doors it makes itself.

Every door has a place on this one object, so the camera can travel between them for real. `Door` is the
base class for the 41 door shots: it builds the house around the set, whips in from the previous door,
swings the door open, and whips out to the next.
"""
import math

import numpy as np
from shapely.geometry import Polygon, box as rect
from shapely.ops import unary_union

from engine import camera
from film import Shot
from props import brass
from shapes import R, S, T, box, cyl, extrude, font, sphere
from stage import (CREAM, GREEN, H, RED, W, art, back, into, mat, out, paint, paper, pil_font, ramp, rgb, snow)

# top row first; 24 sits left of 23 because the sharp left turn drives through that wall
GRID = [[12, 3, 19, 7],
        [22, 16, 1, 10],
        [5, 24, 23, 14],
        [18, 9, 13, 2],
        [6, 20, 4, 15],
        [11, 17, 8, 21]]
PX, PY = 21.0, 14.2  # center to center
BASE = 7.0           # bottom of the lowest doors above the ground
HALF = 2 * PX + 1.6  # half the width of the facade
EAVES = BASE + 6 * PY + 0.6

PLACE = {}
for r, row in enumerate(GRID):
    for c, n in enumerate(row):
        k = 0.94 + 0.10 * (((n * 7) % 5) / 4 - 0.5)
        PLACE[n] = ((c - 1.5) * PX + 0.5 * math.sin(n * 2.3), BASE + (5 - r) * PY + (PY - 9) / 2 + 0.3 * math.cos(n * 1.7), 0.0, k, 0.0)
# the cardboard wing: shoe boxes taped to the sides and roof
for n, x, y, k, a in ((25, 54.5, 21, 1.0, 1.5), (26, 55.5, 35, 0.95, -2.5), (27, 54.0, 49, 1.02, 2.0), (28, -54.5, 19, 1.0, -2.0),
                      (29, -55.0, 33.5, 0.98, 1.6), (30, -54.0, 48, 1.02, -1.4), (31, 0, EAVES + 34, 1.05, 0.0)):
    PLACE[n] = (x, y, 0.0, k, a)
# what it builds: a tower of machined boxes climbing out of the roof line
for i, n in enumerate(range(32, 42)):
    a = i * 0.9
    PLACE[n] = (36 + 17 * math.cos(a) * (1 + .1 * i), EAVES + 8 + 13.5 * i, 6 * math.sin(a), 1.0, 0.0)

DOOR_PAINT = ["#a3282a", "#d99a2b", "#23566b", "#efe2c6", "#7c2f3a", "#2f6b52"]


def spot_of(n):
    """World transform of a door's own space (opening 16 x 9, floor at y=0, front at z=0)."""
    x, y, z, k, a = PLACE[n]
    return T(x, y, z) @ R("z", a) @ S(k)


def kind_of(n):
    return "wood" if n <= 24 else "card" if n <= 31 else "steel"


_shared = {}


def shared(key, make):
    if key not in _shared:
        _shared[key] = make()
    return _shared[key]


def ring(w, h, t, depth=0.5, bevel=0.08):
    """A flat picture frame around a w x h opening."""
    return shared(("ring", w, h, t, depth), lambda: extrude(rect(-w / 2 - t, -t, w / 2 + t, h + t).difference(rect(-w / 2, 0, w / 2, h)), depth, bevel))


def number(n, size=5.0, depth=0.35):
    return shared(("num", n, size), lambda: font().solid(str(n), size, depth, 0.06))


def door_panel(s, n, parent, style=None):
    """The hinged door, hinge line on the node's origin, panel running to +x. Returns the node."""
    kind = style or kind_of(n)
    g = s.node(parent=parent)
    c = DOOR_PAINT[(n * 5) % 6]
    if kind == "wood":
        s.add(box(W - 0.16, H - 0.16, 0.5, 0.07), paint(c, wear=0.5), T(W / 2, H / 2, -0.25), g)
        s.add(ring(W - 3.0, H - 3.0, 0.45, 0.16, 0.05), paint(c, wear=0.75), T(W / 2, 1.5, 0.05), g)
        dark = sum(rgb(c)) < 1.2
        s.add(number(n), brass() if dark else paint(RED, wear=0.4), T(W / 2, H / 2 - 1.72, 0.14), g)
        s.add(sphere(0.42, 28), brass(), T(W - 1.05, H / 2, 0.42), g)
        s.add(cyl(0.2, 0.4, 0.03), brass(), T(W - 1.05, H / 2, 0) @ R("x", 90), g)
        for y in (1.6, H - 1.6):
            s.add(box(1.7, 0.34, 0.1, 0.04), brass(), T(0.85, y, 0.05), g)
    elif kind == "card":
        s.add(box(W - 0.1, H - 0.1, 0.22, 0.03), paper("#b78a56"), T(W / 2, H / 2, -0.12), g)
        im = shared(("mark", n), lambda: art(9, 7, lambda d, w, h, _: d.text((w / 2, h / 2), str(n), font=pil_font(h * 0.95, "CaveatBrush-Regular.ttf"), fill=(24, 20, 22, 245), anchor="mm")))
        s.print(im, 9, 7, T(W / 2, H / 2, 0.012), g, base="#b78a56", rough=0.85)
        for y in (1.2, H - 1.2):
            s.add(box(2.6, 0.9, 0.02, 0.005), mat("#d9cfae", 0.35, coat=0.4), T(0.2, y, 0.02) @ R("z", 4 if y < 4 else -5), g)
    else:
        s.add(box(W - 0.06, H - 0.06, 0.4, 0.02), mat("#8d95a1", 0.2, 1.0), T(W / 2, H / 2, -0.2), g)
        s.add(shared(("numS", n), lambda: font().solid(str(n), 5.0, 0.12, 0.015)), mat("#0b0c0e", 0.12, coat=1), T(W / 2, H / 2 - 1.72, 0.02), g)
    return g


class House:
    """The outside of the calendar. `hole` is the door whose place is left empty for a set."""

    def __init__(self, s, parent=None, hole=None, upto=24, near=None):
        self.s = s
        self.node = s.node(parent=parent)
        h = self.node
        green = paint(GREEN, wear=0.3, axis=1)
        cream = paint(CREAM, wear=0.5)
        # wall with openings
        gable = [(-HALF, 0), (HALF, 0), (HALF, EAVES)]
        steps = 5
        for i in range(steps):
            x0, x1 = HALF * (1 - i / steps), HALF * (1 - (i + 1) / steps)
            y = EAVES + (i + 1) * 5.6
            gable += [(x0, y), (x1, y)] if i < steps - 1 else [(x0, y), (x0 * 0.55, y)]
        gable += [(-x, y) for x, y in reversed(gable[3:])] + [(-HALF, EAVES)]
        holes = []
        for n in range(1, 25):
            x, y, _, k, a = PLACE[n]
            holes.append(rect(x - 8 * k, y, x + 8 * k, y + 9 * k))
        wall = shared("wall", lambda: extrude(Polygon(gable).buffer(0).difference(unary_union(holes)), 1.2, 0.12))
        s.add(wall, green, T(0, 0, -0.6), h)
        s.add(shared("rim", lambda: extrude(Polygon(gable).buffer(0.9, join_style=2).difference(Polygon(gable)).difference(rect(-90, -3, 90, 0)), 2.2, 0.15)), cream, T(0, 0, -0.5), h)
        self.doors, self.walls = {}, []
        for n in range(1, min(upto, 24) + 1):
            near_ok = near is None or np.hypot(PLACE[n][0] - PLACE[near][0], PLACE[n][1] - PLACE[near][1]) < 75
            if not near_ok:
                continue
            f = h.node(spot_of(n))
            s.add(ring(W, H, 0.85, 0.7, 0.12), cream, T(0, 0, 0.2), f)
            s.add(box(W + 3.0, 0.5, 1.3, 0.1), cream, T(0, -1.0, 0.5), f)
            if n % 3 != 1:
                s.add(shared(("drift", n % 4), lambda n=n: snowdrift(W + 2.6, 0.55, 1.1, n)), snow(), T(0, -0.75, 0.5), f)
            if n != hole:
                p = door_panel(s, n, f)
                p.m = T(-W / 2 + 0.08, 0.08, 0.3)
                self.doors[n] = p
        if upto > 24:
            card = paper("#a97c4a")
            for n in range(25, min(upto, 31) + 1):
                f = h.node(spot_of(n))
                self.shoebox(f, n, card, n == hole)
        if upto > 31:
            for n in range(32, upto + 1):
                f = h.node(spot_of(n))
                self.cell(f, n, n == hole)

    def shoebox(self, f, n, card, is_hole):
        s = self.s
        s.add(ring(W, H, 0.5, 0.35, 0.03), card, T(0, 0, 0), f)
        if not is_hole:
            t = 0.3
            for m, p in ((box(W + 1, t, 10, .03), (0, -t / 2, -5)), (box(W + 1, t, 10, .03), (0, H + t / 2, -5)), (box(t, H, 10, .03), (-W / 2 - t / 2, H / 2, -5)), (box(t, H, 10, .03), (W / 2 + t / 2, H / 2, -5))):
                s.add(m, card, T(*p), f)
            d = door_panel(s, n, f)
            d.m = T(-W / 2 + 0.05, 0.05, 0.25)
            self.doors[n] = d
        for x, a in ((-7.4, 24), (7.0, -18)):
            s.add(box(5.2, 1.0, 0.03, 0.005), mat("#d9cfae", 0.3, coat=0.5), T(x, H + 0.2, 0.2) @ R("z", a), f)

    def cell(self, f, n, is_hole):
        s = self.s
        st = mat("#8d95a1", 0.22, 1.0)
        s.add(ring(W, H, 0.35, 0.5, 0.03), st, T(0, 0, 0), f)
        for q in (box(W + .7, .3, 10, .02), (0, -.17, -5)), (box(W + .7, .3, 10, .02), (0, H + .17, -5)), (box(.3, H, 10, .02), (-W / 2 - .17, H / 2, -5)), (box(.3, H, 10, .02), (W / 2 + .17, H / 2, -5)):
            it = s.add(q[0], st, T(*q[1]), f)
            if is_hole:
                self.walls.append(it)  # a set wider than its own door can take these down
        if not is_hole:
            d = door_panel(s, n, f)
            d.m = T(-W / 2 + 0.03, 0.03, 0.2)
            self.doors[n] = d


def snowdrift(w, h, d, seed=0, f=None):
    """A soft ridge of snow lying on y=0. Lumps scale with its height unless f sets their frequency."""
    f0 = min(1.0, 0.75 / h) if f is None else f
    from shapes import sheet
    g = np.random.default_rng(seed)
    ph = g.uniform(0, 6.28, 5)

    def f(U, V):
        x, z = (U - 0.5) * w, (V - 0.5) * d
        e = np.clip(np.minimum(U, 1 - U) * w / (h * 1.4), 0, 1) ** 0.5 * np.clip(np.minimum(V, 1 - V) * d / (h * 0.8), 0, 1) ** 0.5
        y = h * e * (0.62 + 0.22 * np.sin(x * 0.9 * f0 + ph[0]) + 0.14 * np.sin(x * 2.3 * f0 + ph[1]) + 0.05 * np.sin((x * 5.1 + z * 4) * f0 + ph[2]))
        return x, y, -z
    return sheet(f, 90, 14)


# ---------------------------------------------------------------- the 41 door shots


def room_light(s, warm=1.0, cool=1.0):
    """Light from the living room falling on the front of the calendar."""
    a = s.panel((-26, 34, 46), (0, 4, 0), 26, 20, 10 * warm, "#ffcf9c")
    b = s.panel((40, 16, 40), (0, 4, 0), 18, 26, 4.2 * cool, "#8fb0ff")
    return a, b


class Door(Shot):
    """A door shot. Subclasses set n, span, and implement set(s, node) and play(s, b) -> camera arguments.

    play returns a dict for camera(): pos, target, fov, focus, aperture, roll. Coordinates are the door's own.
    """
    n = 1
    before = after = None        # neighboring doors; default n-1 and n+1
    whip_in = whip_out = 0.62    # beats spent traveling after the first cut and before the last
    opens = 0.0                  # beat, relative to the start, at which the door starts to swing
    swing = 0.75                 # beats the door takes
    upto = None                  # how many doors the calendar has by now; default follows n
    warm = cool = 1.0            # living-room light on the frame while the door is open

    @property
    def name(self):
        return f"d{self.n:02d}"

    def build(self, s):
        n = self.n
        upto = self.upto or (24 if n <= 24 else 31 if n <= 31 else n)
        self.house = House(s, s.node(np.linalg.inv(spot_of(n))), hole=n, upto=upto, near=n)
        self.leaf = door_panel(s, n, s.root)
        self.room = room_light(s, self.warm, self.cool)
        self.set(s, s.root)

    def _to(self, m):
        a, b = PLACE[self.n], PLACE[m]
        return np.array([b[0] - a[0], b[1] - a[1], b[2] - a[2]]) / a[3]

    def leaf_angle(self, b):
        return 128 * back(ramp(b, self.span[0] + self.opens, self.span[0] + self.opens + self.swing), 0.9)

    def slices_at(self, b):
        return max(self.slices, 5 if b < self.span[0] + self.opens + self.swing else 1)

    def frame(self, s, b):
        a = self.leaf_angle(b)
        self.leaf.m = T(-W / 2 + 0.08, 0.08, 0.3) @ R("y", -a)
        c = dict(fov=25.0, roll=0.0, focus=None, aperture=0.1)
        c.update(self.play(s, b))
        pos, tgt = np.array(c.pop("pos"), float), np.array(c.pop("target"), float)
        focus = c.pop("focus")
        if focus is None:
            focus = tgt.copy()
        off = np.zeros(3)
        travel = max(1 - ramp(b, self.span[0] + 0.3, self.span[0] + 0.3 + self.whip_in) if self.whip_in else 0, ramp(b, self.span[1] - self.whip_out - 0.2, self.span[1] - 0.2) if self.whip_out else 0)
        for lamp, p in zip(self.room, (10 * self.warm, 4.2 * self.cool)):
            lamp.power = p * (1 + 3.2 * travel)  # the room is brighter than the set while we cross it
        if self.whip_in:
            t = ramp(b, self.span[0], self.span[0] + self.whip_in)
            k = 0.5 * (1 - out(t, 3))
            off += k * self._to(self.before or max(1, self.n - 1)) + (0, 0, 16 * k)
        if self.whip_out:
            t = ramp(b, self.span[1] - self.whip_out, self.span[1])
            k = 0.5 * into(t, 3)
            off += k * self._to(self.after or min(41, self.n + 1)) + (0, 0, 16 * k)
        return camera(pos + off, tgt + off, focus=focus + off if not np.isscalar(focus) else focus, **c)

    def set(self, s, n):
        raise NotImplementedError

    def play(self, s, b):
        raise NotImplementedError
