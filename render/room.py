"""The living room around the calendar, and the hoisted sign that keeps count."""
import functools
import math

import numpy as np
from shapely.geometry import Polygon, box as rect

from house import BASE, EAVES, PX, PY, ring, shared, snowdrift
from props import candle, flicker, gift, star
from shapes import R, S, T, Mesh, box, cyl, extrude, join, lathe, quad, sheet, smooth_path, sphere, torus, tube
from stage import (CREAM, GREEN, MACHINE, RED, Caption, art, brass, cloth, felt, foil, glass, glow, into, iron, mat, paint, paper,
                   pil_font, plaster, snow, steel, wood)


@functools.lru_cache(None)
def bough(seed=0, twigs=26, needles=62):
    """A fir branch one unit long along +y with side twigs, as one mesh."""
    g = np.random.default_rng(seed)
    parts = [tube([(0, 0, 0), (0, .5, .01), (0, 1, 0)], [0.016, 0.011, 0.004], 5)]
    V, N, F = [], [], []

    def needle(p, d, l, r):
        x = np.cross(d, (0.3, 1, 0.2))
        x /= np.linalg.norm(x)
        z = np.cross(d, x)
        k = len(V)
        for j in range(3):
            o = x * math.cos(2.094 * j) + z * math.sin(2.094 * j)
            V.append(p + r * o), N.append(o)
        V.append(p + d * l), N.append(d)
        F.extend([(k, k + 1, k + 3), (k + 1, k + 2, k + 3), (k + 2, k, k + 3)])

    for i in range(twigs):
        y = 0.10 + 0.88 * (i + g.random()) / twigs
        side = 1 if i % 2 else -1
        a = np.array([side * math.cos(.6), 0.75, g.uniform(-.45, .45)])
        a /= np.linalg.norm(a)
        L = 0.42 * (1.08 - y) + 0.06
        p0 = np.array([0, y, 0])
        parts.append(tube([p0, p0 + a * L], [0.006, 0.002], 4))
        for _ in range(needles):
            t = g.random()
            d = a * 0.75 + g.normal(size=3) * 0.55
            d /= np.linalg.norm(d)
            needle(p0 + a * L * t, d, 0.052 * g.uniform(.7, 1.15), 0.0032)
    for _ in range(220):
        t = g.random()
        d = np.array([0, .75, 0]) + g.normal(size=3) * .55
        d /= np.linalg.norm(d)
        needle(np.array([0, t, 0]), d, 0.052, 0.0032)
    parts.append(Mesh(np.array(V), np.array(N), np.array(F)))
    return join(parts)


def tree(s, h, m, parent, seed=2, lights=170, ornaments=70, under=()):
    """The big Christmas tree. Returns the light bulbs, so they can twinkle.

    under is the presents below it, as (matrix, width, height, depth): no branch grows through one.
    """
    g = np.random.default_rng(seed)
    n = s.node(m, parent)
    s.add(cyl(h * .022, h * .95, .3, h * .005), wood("#5d4029", "#33210f", axis=1), parent=n)
    ms, tint, tips = [], [], []
    layers = 22
    for k in range(layers):
        f = k / (layers - 1)
        y, rad = h * (0.10 + 0.84 * f), h * 0.36 * (1 - f) ** 0.9 + h * .035
        cnt = int(7 + 17 * (1 - f))
        for i in range(cnt):
            a = 360 * (i + g.uniform(-.35, .35)) / cnt + k * 41
            q = T(0, y, 0) @ R("y", a) @ R("z", -(64 + 26 * (1 - f) + g.uniform(-8, 8)))
            L = rad * g.uniform(.82, 1.12)
            ms.append(q @ R("y", g.uniform(-40, 40)) @ S(L))
            tips.append((q @ T(0, L * g.uniform(.55, 1.0), 0))[:3, 3])
            v = g.uniform(.7, 1.15)
            tint.append((v, v, v * .95))
    ms, tint, pick, tips = np.array(ms), np.array(tint), np.arange(len(ms)) % 3, np.array(tips)
    free = np.ones(len(ms), bool)
    for M, w_, h_, d_ in under:
        to = np.linalg.inv(M) @ m
        for i, q in enumerate(ms):
            v = np.concatenate([bough(pick[i]).v[::5] @ (to @ q)[:3, :3].T + (to @ q)[:3, 3], [to[:3, :3] @ tips[i] + to[:3, 3]]])
            x, y, z = np.abs(v[:, 0]), v[:, 1], np.abs(v[:, 2])
            free[i] &= not (((x < w_ * .55) & (z < d_ * .55) & (y < h_ * 1.04)) | ((x < w_ * .36) & (z < w_ * .36) & (y < h_ + w_ * .2))).any()
    for j in range(3):
        s.cloud(bough(j), mat("#1c4a2c", 0.6, spec=0.35), ms[(pick == j) & free], n, tint[(pick == j) & free])
    order = np.array([i for i in g.permutation(len(tips)) if free[i]])
    bulbs = [s.add(sphere(1.0, 10), glow(c, 16, camera_only=True), T(*(tips[i] + (0, -1.0, 0))) @ S(.95), n) for i, c in zip(order[:lights], np.resize(("#ffc979", "#ffb45c", "#ffd9a0"), lights))]
    cols = [foil("#d8a03a", .1), foil("#b3231f", .12), enamel_ball("#23566b"), foil("#cfd3d8", .1), enamel_ball("#7c2f3a")]
    for q, i in enumerate(order[lights:lights + ornaments]):
        r = g.uniform(2.6, 4.2)
        s.add(sphere(1.0, 32), cols[q % 5], T(*(tips[i] - (0, r + .6, 0))) @ S(r), n)
        s.add(cyl(.18, .3, .02, seg=12), brass(), T(*(tips[i] - (0, .75, 0))) @ S(3), n)
    s.add(extrude(star(9.5, 4.2), 1.6, .4), mat("#f0c050", .35, .6, emit="#ffb23e", glow=.55), T(0, h * 1.0, 0), n)
    return bulbs


def enamel_ball(c):
    return mat(c, 0.2, coat=1.0, coat_rough=0.03)


def living_room(s, parent, fire=1.0, moon=1.0, lamps=1.0, banner=True, tree_on=True, front=330.0):
    """Everything around the calendar. Origin: middle of the calendar's foot. `front` is how far the floor comes
    toward us. Returns a dict of things to animate."""
    n = s.node(parent=parent)
    g = np.random.default_rng(11)
    out_ = {"node": n}
    # floor boards
    boards, tint = [], []
    for i in range(34):
        x = -250 + i * 15.2
        z = front - g.uniform(0, .36 * front) * (front > 200)
        while z > -60:
            L = g.uniform(110, 190)
            boards.append(T(x, -1.0, z - L / 2) @ S(1, 1, L / 100))
            v = g.uniform(.75, 1.15)
            tint.append((v, v * g.uniform(.95, 1.02), v * .97))
            z -= L + .25
    s.cloud(box(15.0, 2.0, 100, .25), wood("#9a6a40", "#5e3b20", axis=2, rough=.36, coat=.35, scale=.16), boards, n, np.array(tint))
    # wall: paneling below, striped paper above
    wall = shared("paper", lambda: sheet(lambda U, V: (U * 520 - 260, V * 190 + 84, 0 * U), 2, 2))
    s.add(wall, mat("#25406b", .85, base2="#1f365c", kind=10, d=(34.0, 0.0, 0, .5), spec=.25), T(0, 0, -27), n)
    pan = paint("#e6d9bd", wear=.12, axis=1)
    s.add(box(520, 88, 3, .5), pan, T(0, 41, -28.6), n)
    for i in range(15):
        s.add(ring(26, 56, 2.2, 1.6, .4), pan, T(-245 + i * 35, 17, -26.8), n)
    s.add(box(520, 4, 4.5, 1), pan, T(0, 86, -26.5), n)
    s.add(box(520, 12, 4, .8), pan, T(0, 5.5, -26), n)
    # window, right of the calendar
    w = n.node(T(98, 96, -27))
    s.add(ring(62, 96, 5.5, 4.5, .6), pan, T(0, 0, .8), w)
    for x in (0,):
        s.add(box(3, 96, 3, .5), pan, T(x, 48, .5), w)
    for y in (32, 64):
        s.add(box(62, 3, 3, .5), pan, T(0, y, .5), w)
    s.add(quad(62, 96), mat("#0b1530", .3, emit="#27437d", glow=.55), T(0, 48, -1.6), w)
    for i in range(3):
        for j in range(2):
            s.add(snowdrift(28, 5, 4, i * 2 + j), snow(), T(-15.5 + 31 * j, 1.5 + 32 * i, .8), w)
    s.add(quad(62, 96), glass(), T(0, 48, -.8), w)
    out_["moon"] = s.panel((98, 144, -18), (20, 30, 120), 56, 90, 260 * moon, "#8fb2ff", n)
    for sx in (-1, 1):
        cur = shared("curtain", lambda: sheet(lambda U, V: (U * 26 + 2.0 * np.sin(U * 40) * (.6 + .4 * V), V * 118 - 6, 3.2 * np.sin(U * 40 + .6)), 120, 8))
        s.add(cur, cloth("#8a2a2b"), T(47 * sx - (0 if sx > 0 else -0) - (0 if sx < 0 else 0), 0, 5) @ S(sx, 1, 1) @ T(-8, 0, 0), w)
    # fireplace on the far right, low enough to stay under the curtain. The last door's box ends just short of it:
    # better no fireplace than a slice of one
    small = front <= 200
    half, hole, deep, row = 54, 32, 24, 7.6
    top, lintel = 10 * row, 7 * row
    f = n.node(T(204, 0, -27))
    f.show = not small
    s.add(join(*[box(half - hole, lintel, deep - 1.4, .3).at(T(sx * (half + hole) / 2, lintel / 2, deep / 2)) for sx in (-1, 1)],
               box(2 * half - 1.2, top - lintel, deep - 1.4, .3).at(T(0, (top + lintel) / 2, deep / 2))), plaster("#a08a74", "#7f6c5a"), parent=f)
    brick = []

    def course(a, b, r, at, odd=0):
        """One row of bricks from a to b: half a brick further along on every other row, cut to fit at the ends."""
        x = a - (0 if (r + odd) % 2 else 6.2)
        while x < b - .5:
            lo, hi = max(a, x), min(b, x + 11.9)
            if hi - lo > 1:
                brick.append(at((lo + hi) / 2, (r + .5) * row) @ S((hi - lo) / 11.8, 1, 1))
            x += 12.4
    for r in range(10):
        for a, b in (((-half, -hole), (hole, half)) if r < 7 else ((-half, half),)):
            course(a, b, r, lambda x, y: T(x, y, deep - .8))
        for sx in (-1, 1):
            course(0, deep, r, lambda x, y, sx=sx: T(sx * (half - .6), y, x) @ R("y", 90), 1)
    v = g.uniform(.7, 1.2, len(brick))
    s.cloud(box(11.8, 7.0, 3, .5), plaster("#8d3f2c", "#6d2d20"), brick, f, np.stack([v, v * .97, v * .94], 1))
    s.add(box(2 * half + 12, 6, deep + 9, 1), wood("#5c3a22", "#361f10", scale=.2), T(0, top + 3, (deep + 9) / 2), f)
    soot = mat("#2a1a13", .95, bump=.02, kind=6, base2="#140c09")
    s.add(join(box(2 * hole, lintel, 1, .1).at(T(0, lintel / 2, 1)), *[box(1, lintel, deep - 2.4, .1).at(T(sx * (hole - .4), lintel / 2, deep / 2 - .6)) for sx in (-1, 1)],
               box(2 * hole, 1, deep - 2.4, .1).at(T(0, lintel - .4, deep / 2 - .6))), soot, parent=f)
    s.add(box(2 * half + 4, 2.4, 22, .5), plaster("#8f8a80", "#6e6a62"), T(0, 1.2, deep + 11), f)
    fire_ = f.node(T(0, 0, 11))
    for x, y, z, a in ((-9, 7, 0, 10), (9, 7, 3, -8), (0, 14, 1, 4)):
        s.add(cyl(4.4, 40, .8), wood("#5a3a22", "#1d110a", axis=1, scale=.3), T(x + 20, y, z) @ R("y", a) @ R("z", 90), fire_)
    out_["flames"] = [s.add(shared("flame", lambda: lathe(np.stack([.32 * np.sin(np.pi * np.linspace(0, 1, 16) ** .6) * (1 - .3 * np.linspace(0, 1, 16)), np.linspace(0, 1, 16)], 1), 14, 180)),
                            glow(("#ff8a2e", "#ffb14a", "#ff6a1e")[i % 3], 9, camera_only=True), T(-20 + 5.2 * i, 14, 2), fire_) for i in range(9)]
    out_["fire"] = s.bulb((-10, 28, deep + 26), 900 * fire, "#ff8a3c", 9, f, hidden=True)  # in front of the hole, so the walls get some
    for i, c in enumerate((RED, GREEN, "#d99a2b")):  # stockings
        st = [(0, 0), (9, 0), (9, -17), (17, -20), (18, -26), (10, -28), (1, -26)]
        q = f.node(T((-51, -29, 38)[i], top - 1, deep + 3.2))
        s.add(extrude(Polygon([p[:2] for p in smooth_path([(x, y, 0) for x, y in st], 60, closed=True)]).buffer(0), 3.5, 1.2), felt(c), parent=q)
        s.add(box(10.5, 5, 5, 1.2), felt(CREAM), T(4.6, -1, 0), q)
    for x, h in ((-25, 13), (-17, 19), (40, 16)):
        candle(s, h / 4.5, 2.2 / 4.5, T(x, top + 6, 15) @ S(4.5), f, power=8 * lamps)
    # rug
    def rug(d, w_, h_, im):
        for k, c in enumerate(((122, 32, 32), (226, 205, 163), (28, 62, 70), (226, 205, 163), (122, 32, 32))):
            m = int(min(w_, h_) * (.02 + .035 * k))
            d.rectangle([m, m, w_ - m, h_ - m], fill=(*c, 255))
        for i in range(9):
            for j in range(5):
                x, y = w_ * (i + 1) / 10, h_ * (j + 1) / 6
                r = h_ * .055
                d.polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], fill=(226, 205, 163, 255) if (i + j) % 2 else (201, 138, 46, 255))
                d.polygon([(x, y - r * .5), (x + r * .5, y), (x, y + r * .5), (x - r * .5, y)], fill=(28, 62, 70, 255))
    rz, rd = (95, 130) if front > 200 else (front * .55, front * .72)
    s.print(art(24, 13, rug, 60), 240, rd, T(0, .9, rz) @ R("x", -90), n, base="#7a2020", rough=.95, sheen=.6)
    under = []
    for x, z, w_, h_, a, c, b in ((-92, 46, 30, 20, 20, RED, "#e8c25a"), (-66, 34, 18, 24, -12, "#23566b", CREAM), (-122, 72, 34, 26, -18, GREEN, RED), (-90, 76, 20, 13, 34, "#d99a2b", RED),
                                (62, 30, 22, 16, 14, GREEN, "#e8c25a"), (80, 46, 15, 21, -20, RED, CREAM), (-154, 60, 24, 34, 10, "#efe2c6", RED)):
        at = T(x, 0, z) @ R("y", a)
        gift(s, w_, h_, w_ * .8, at, n, c, b)
        under.append((at, w_, h_, w_ * .8))
    if tree_on:
        out_["bulbs"] = tree(s, 188, T(-152, 0, 4), n, under=under)
        out_["glow"] = s.bulb((-96, 118, 150), 1000 * lamps, "#ffc27a", 26, n, hidden=True)
    # armchair, half in the foreground
    ch = n.node((T(112, 0, 84) @ S(.82) if small else T(138, 0, 92)) @ R("y", -128))
    vel = cloth("#33564a", scale=.12)
    for x in (-29, 29):
        for z in (-24, 25):
            s.add(cyl(2.2, 16, .4, 3.0), wood("#5a3a22", "#361f10", axis=1), T(x, 0, z), ch)
    for (w_, h_, d_), p in (((74, 24, 66), (0, 26, 0)), ((76, 66, 20), (0, 58, -28)), ((17, 46, 70), (-38, 34, 0)), ((17, 46, 70), (38, 34, 0)), ((60, 12, 52), (0, 43, 4))):
        s.add(box(w_, h_, d_, 6, 5), vel, T(*p), ch)
    if banner:
        text = "the last normal christmas"
        cw, x = 10.4, []
        L = cw * len(text)
        curve = lambda u: np.array([(u - .5) * L + 22, 178 - 12 * (1 - (2 * u - 1) ** 2), -15.5 + 1.5 * (1 - (2 * u - 1) ** 2)])  # clear of the curtains, and of the snow on the beam
        s.add(tube([curve(u) for u in np.linspace(-.12, 1.12, 90)], .28, 6), cloth("#d9c9a0"), parent=n)
        for i, c in enumerate(text):
            u = (i + .5) / len(text)
            p = curve(u)
            slope = math.degrees(math.atan2(*(curve(u + .01) - curve(u - .01))[[1, 0]]))
            if c == " ":
                s.add(sphere(2.0, 24), foil("#d8a03a"), T(*(p - (0, 2.6, 0))), n)
                continue

            def card(d, w_, h_, im, c=c):
                d.polygon([(0, 0), (w_, 0), (w_, h_ * .78), (w_ / 2, h_), (0, h_ * .78)], fill=(244, 232, 205, 255))
                d.line([(w_ * .06, h_ * .04), (w_ * .06, h_ * .75), (w_ / 2, h_ * .94), (w_ * .94, h_ * .75), (w_ * .94, h_ * .04)], fill=(170, 36, 32, 255), width=int(w_ * .045))
                d.text((w_ / 2, h_ * .63), c, font=pil_font(h_ * .64, "Caprasimo-Regular.ttf"), fill=(150, 30, 28, 255), anchor="ms")
            pg = shared("pennant", lambda: extrude(Polygon([(-4.7, 0), (4.7, 0), (4.7, -9.6), (0, -12.4), (-4.7, -9.6)]), .16, .04))
            q = n.node(T(*p) @ R("z", slope * .9) @ R("y", 5 * math.sin(i * 2.1)))
            s.add(pg, paper("#f0e4c6"), T(0, 0, -.1), q)
            s.print(art(9.4, 12.4, card, 34), 9.4, 12.4, T(0, -6.2, .02), q, base="#f0e4c6", rough=.85)
    return out_


def breathe(room, b, fire=1.0):
    """Flicker the fire."""
    k = flicker(b * .8)
    room["fire"].power = 900 * fire * k
    for i, f in enumerate(room["flames"]):
        h = 25 * (1 + .35 * math.sin(b * (5 + i % 3) + i * 2)) * (1 - .035 * (i - 4) ** 2)
        f.m = T(-20 + 5.2 * i, 14, 2 + 2 * math.sin(i)) @ S(16 + 3 * math.sin(b * 4 + i), h * max(.05, min(1, fire)), 14)


# ---------------------------------------------------------------- the sign

# It covers two of the calendar's six rows of doors, so each number has its own place, one above the other,
# and the last of them is the roof. It only ever goes up: a shot starts where the one before it stopped.
HANG = {n: BASE + PY * (2 * i + 1) for i, n in enumerate((" 5%", "20%", "50%", "80%"))}
BEAM = EAVES + 49.0  # over the roof, and over the box on top of it


def gantry(s, parent):
    """What the sign hangs from: a beam on two arms, its ropes down the gaps between the columns of doors."""
    n = s.node(parent=parent)
    s.add(join(box(96, 3.4, 7, .5), *[box(3, 3, 28, .4).at(T(x, 0, -15)) for x in (-42, 42)]), wood("#6b4526", "#3c2412"), T(0, BEAM, 1), n)
    s.add(snowdrift(94, 5.5, 8, 3), snow(), T(0, BEAM + 1.4, 1), n)
    for x in (-PX, PX):
        q = n.node(T(x, BEAM - 3.5, 4))
        s.add(cyl(3.2, 1.2, .3), brass(), T(0, 0, -.6) @ R("x", 90), q)
        s.add(cyl(.7, 2.6, .1), iron(), T(0, 0, -1.3) @ R("x", 90), q)


class Flap:
    """One split-flap cell, w by h, centered on its node. seq is the glyphs it shows, times the beats it turns at."""

    def __init__(self, s, parent, m, w, h, seq, times, style="wood"):
        self.node, self.seq, self.times, self.h = s.node(m, parent), seq, times, h
        n = self.node
        steel_ = style != "wood"
        s.add(box(w + .7, h + .7, 1.3, .15), mat("#0c0d10", .2, coat=1) if steel_ else iron(rough=.55), T(0, 0, -.8), n)
        ink, card = ((236, 244, 255), "#101216") if steel_ else ((248, 236, 208), "#17171a")
        self.half = {}
        for g in dict.fromkeys(seq):
            im = _digit(g, w, h, ink)
            H_ = im.height // 2
            self.half[g] = (im.crop((0, 0, im.width, H_)), im.crop((0, H_, im.width, im.height)))
        plate = shared(("plate", w, h), lambda: box(w - .12, h / 2 - .08, .10, .03))
        base = mat(card, .42, coat=.3, coat_rough=.25)

        def side(g, lower, back=False):
            k = s.node(parent=n)
            s.add(plate, base, T(0, (-h / 4 if lower else h / 4), 0), k)
            im = self.half[g][1 if lower else 0]
            q = T(0, (-h / 4 if lower else h / 4), .056)
            s.print(im, w - .12, h / 2 - .08, q, k, base=card, rough=.42, coat=.3, coat_rough=.25)
            return k
        self.top = [side(g, False) for g in seq]
        self.low = [side(g, True) for g in seq]
        # a turning leaf: front is this glyph's top, back is the next one's bottom
        self.leaf = []
        for a, b_ in zip(seq, seq[1:]):
            k = s.node(parent=n)
            s.add(plate, base, T(0, h / 4, 0), k)
            s.print(self.half[a][0], w - .12, h / 2 - .08, T(0, h / 4, .056), k, base=card, rough=.42, coat=.3, coat_rough=.25)
            s.print(self.half[b_][1], w - .12, h / 2 - .08, T(0, h / 4, -.056) @ R("x", 180), k, base=card, rough=.42, coat=.3, coat_rough=.25)
            self.leaf.append(k)
        s.add(cyl(.16, w + .5, .02), steel(), T(-w / 2 - .25, 0, .1) @ R("z", -90), n)

    def frame(self, b, dur=.24):
        j = sum(b >= t for t in self.times)          # turns begun
        k = sum(b >= t + dur for t in self.times)    # turns finished
        for i, (t, l) in enumerate(zip(self.top, self.low)):
            t.show, l.show = i == j, i == k
        for i, leaf in enumerate(self.leaf):
            p = (b - self.times[i]) / dur
            leaf.show = 0 <= p < 1
            if leaf.show:
                leaf.m = T(0, 0, .13) @ R("x", 180 * into(p, 1.7))


def _digit(g, w, h, ink):
    def d_(d, W_, H_, im):
        if g.strip():
            f = pil_font(H_ * (.80 if g != "%" else .62), "Caprasimo-Regular.ttf")
            d.text((W_ / 2, H_ * .5), g, font=f, fill=(*ink, 255), anchor="mm")
    return art(w, h, d_, 60 if w < 12 else 40)


def _count(old, new):
    """The glyphs a cell turns through, counting up to the new one."""
    if old == new:
        return [old]
    if new.isdigit() and old == " ":
        mid = [str(k) for k in range(max(1, int(new) - 2), int(new))]
    elif new.isdigit():
        mid = [str((int(new) - k) % 10) for k in (3, 2, 1)]
    else:
        mid = ["4", "7"] if new == "." else ["8", "0"]
    return [old] + [c for c in mid if c != old] + [new]


class Board:
    """P(doom) and its number, on ropes in front of the calendar. old and new are strings such as " 5%" and "20%"."""

    def __init__(self, s, parent, hook, old, new, machine=False):
        from film import words
        self.W, self.H = W, H = (101.0 if machine else 84.0), 33.0
        self.node = s.node(parent=parent)
        n = self.node
        s.add(box(W, H, 2.2, .5), mat("#0a0b0e", .16, coat=1.0, coat_rough=.05) if machine else paint("#1b2a2c", wear=.35, axis=0), T(0, 0, -1.4), n)
        s.add(shared(("boardrim", W), lambda: extrude(rect(-W / 2, -H / 2, W / 2, H / 2).difference(rect(-W / 2 + 2.2, -H / 2 + 2.2, W / 2 - 2.2, H / 2 - 2.2)), 2.0, .4)),
              steel(rough=.18, wear=.05) if machine else brass(rough=.3, wear=.6), T(0, 0, .3), n)
        self.lamps = []
        a, b_ = W - 2.2, H - 2.2
        k = 54 if machine else 46
        for i in range(k):  # bulbs around the rim
            u = i / k * 2 * (a + b_)
            if u < a: x, y = -a / 2 + u, b_ / 2
            elif u < a + b_: x, y = a / 2, b_ / 2 - (u - a)
            elif u < 2 * a + b_: x, y = a / 2 - (u - a - b_), -b_ / 2
            else: x, y = -a / 2, -b_ / 2 + (u - 2 * a - b_)
            self.lamps.append(s.add(sphere(.62, 14), glow("#cfe0ff" if machine else "#ffcf85", 11, "#fff0d0", camera_only=True), T(x, y, 1.5), n))
        for x, y in ((-30, 19), (30, 19), (-30, -19), (30, -19)):  # what those bulbs throw on the wall
            s.bulb((x, y, 7), 34, "#bcd3ff" if machine else "#ffc67c", 2.2, n, hidden=True)
        # the cells sit against the right rim, the sign fills what is left
        cw, step = 8.8, 9.5
        xs = [W / 2 - 7.4 - (len(new) - 1 - i) * step for i in range(len(new))]
        lo, hi = -W / 2 + 4.8, xs[0] - cw / 2 - 1.6
        w = words("hook", hook)
        dress = MACHINE if machine else {}
        self.cap = [Caption(s, w[:3], (0, 3.2, .4), 9.4, W - 12, "pop", parent=n, depth=1.5, **dress),
                    Caption(s, w[3:], ((lo + hi) / 2, -11.2, .4), 12.0, hi - lo, "none", parent=n, depth=1.9, **dress)]
        self.doom = w[3]["parts"][1][1]
        self.cells = []
        for x, a, z in zip(xs, old, new):
            seq = _count(a, z)
            m = len(seq) - 1
            self.cells.append(Flap(s, n, T(x, -5.6, .2), cw, 13.4, seq, [self.doom - .24 - (m - 1 - q) * .30 for q in range(m)], "steel" if machine else "wood"))
        self.ropes = []
        if not machine:
            self.rings = [s.add(torus(1.4, .3, 28, 10), brass(), T(x, 17.6, -1.2) @ R("x", 90), n) for x in (-PX, PX)]
            self.ropes = [s.add(shared("rope", lambda: cyl(.45, 1, 0, seg=10)), cloth("#c9b485"), parent=parent) for _ in range(2)]
            self.drift = s.add(snowdrift(W - 1.5, 2.6, 3.6, 5), snow(), T(0, H / 2 - .1, -.6), n)

    def frame(self, b, y, sway=0.0, bright=1.0, chase=True):
        """y = height of the board's center."""
        self.node.m = T(0, y, 5.2) @ R("z", sway)
        for x, r in zip((-PX, PX), self.ropes):
            r.m = T(x, y + 18.6, 4.0) @ S(1, BEAM - 3.5 - y - 18.6, 1)
        for i, l in enumerate(self.lamps):
            l.emit = bright * (1.15 if not chase or (i - int(b * 2)) % 3 == 0 else .5)
        for c in self.cap:
            c.frame(b)
            c.dim = bright
        sign = self.cap[1]
        for node, x, hit, _, faces in sign.parts:  # always there; it lights when it is sung
            node.show = True
            t = b - hit
            k = max(1e-3, 1 + .10 * math.exp(-5 * t) * math.sin(18 * t)) if t > 0 else 1.0
            node.m = T(x, 0, 0) @ S(k)
            for f in faces:
                f.emit = bright * (.16 if t < 0 else .8 + 1.6 * math.exp(-2.2 * t))
        for c in self.cells:
            c.frame(b)


