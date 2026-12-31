"""The cast and the toy box: the peg person, the nutcracker, and things several doors share."""
import functools
import math

import numpy as np
from shapely.geometry import Polygon

from shapes import (R, S, T, blend, box, capsule, carve, cyl, d_ball, d_box, d_rod, extrude, fillet, fur, join, lathe,
                    mirror, sdf, smooth_path, sphere, torus, tube)
from stage import (AMBER, CREAM, RED, brass, cloth, enamel, felt, glass, glow, mat, metal, paint, paper, plastic, rgb, steel, wood)

# ---------------------------------------------------------------- the peg person: you


@functools.lru_cache(None)
def _peg_body():
    return lathe(fillet([(0, 0), (1.02, 0), (1.06, 0.35), (0.86, 1.55), (0.62, 2.28), (0.36, 2.5), (0, 2.5)], [0, .14, .2, .5, .3, .1, 0], 6), 64)


@functools.lru_cache(None)
def _hood():
    def f(p):
        a = d_ball(p, (0, 0.12, -0.30), (0.82, 0.62, 0.62))
        return carve(0.12, a, d_ball(p, (0, 0.62, 0.22), (0.72, 0.72, 0.78)))
    return sdf(f, (-1, -.7, -1.1), (1, .9, .6), 0.045)


@functools.lru_cache(None)
def _beanie():
    a = np.linspace(0, math.pi / 2, 14)
    dome = [(0.80 * math.cos(t) ** 0.8, 0.12 + 0.72 * math.sin(t)) for t in a]
    ribs = lathe(np.array([(0.70, 0.0)] + dome), 72, 60)
    th = np.arctan2(ribs.v[:, 2], ribs.v[:, 0])
    k = 1 + 0.018 * np.cos(36 * th)
    ribs.v[:, 0] *= k
    ribs.v[:, 2] *= k
    cuff = lathe(fillet([(0.74, -0.06), (0.86, -0.06), (0.86, 0.26), (0.74, 0.26)], 0.07, 4), 72)
    th = np.arctan2(cuff.v[:, 2], cuff.v[:, 0])
    k = 1 + 0.022 * np.cos(36 * th)
    cuff.v[:, 0] *= k
    cuff.v[:, 2] *= k
    return ribs, cuff


@functools.lru_cache(None)
def pompom(r=0.24, n=1500, seed=3):
    return fur(sphere(r * 0.45, 16), n, r * 0.75, r * 0.05, seed, droop=0.05, jitter=0.2)


def outside(o, f, x, y, reach, girth, gap, z=0.0):
    """The least outward angle, from o up, at which a hand hangs against the coat and not inside it.

    The shoulder is at (x, y, z), girth is (heights, radii) of the coat, gap is how far off it the hand stays.
    """
    c, s_ = math.cos(math.radians(f)), math.sin(math.radians(f))

    def room(q):
        q = math.radians(q)
        d = reach * math.cos(q)
        return math.hypot(x + reach * math.sin(q), z + d * s_) - np.interp(y - d * c, *girth) - gap
    if room(o) >= 0:
        return o
    hi = o
    while room(hi) < 0:
        hi += 3.0
    lo = hi - 3.0
    for _ in range(6):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if room(m) < 0 else (lo, m)
    return hi


class Peg:
    """Turned-wood figure, 3.9 cm tall. Amber hoodie, teal beanie, two dots for eyes.

    root sits at the feet. head, armL and armR are nodes; pose() sets the usual things.
    """
    TALL = 3.95
    GIRTH = ((0, .35, 1.55, 2.28, 2.5), (1.02, 1.06, .86, .62, .36))

    def __init__(self, s, m=None, parent=None, body=AMBER, hat="#1f5a5c", skin="#e2b48a", scale=1.0, beanie=True, arms=True):
        self.s, self.place = s, (np.eye(4) if m is None else m) @ S(scale)
        self.root = s.node(self.place, parent)
        self.body = self.root.node()
        coat = paint(body, wear=0.5, axis=1)
        s.add(_peg_body(), coat, parent=self.body)
        s.add(_hood(), coat, T(0, 2.42, 0), self.body)
        for x in (-0.13, 0.13):  # drawstrings
            s.add(tube(smooth_path([(x, 2.28, 0.60), (x * 1.3, 2.02, 0.80), (x * 1.5, 1.72, 0.875)], 12), 0.028, 8), cloth(CREAM), parent=self.body)
        s.add(tube(smooth_path([(-0.52, 1.30, 0.80), (-0.36, 0.92, 0.985), (0.36, 0.92, 0.985), (0.52, 1.30, 0.80)], 30), 0.022, 6), paint("#c98a3a", wear=0.2), parent=self.body)
        self.head = self.body.node(T(0, 2.45, 0))
        sk = wood(skin, "#c8935f", axis=1, rough=0.42, coat=0.35)
        s.add(sphere(0.74, 48, 1, 0.97, 1), sk, T(0, 0.66, 0), self.head)
        self.eyes = [s.add(sphere(0.082, 16, 1, 1.25, .6), enamel("#17120f"), T(x, 0.66, 0.715), self.head) for x in (-0.23, 0.23)]
        for x in (-0.42, 0.42):
            s.add(sphere(0.12, 16, 1, .7, .3), mat("#d9705a", 0.6), T(x, 0.47, 0.60) @ R("y", x * 80), self.head)
        self.mouth = s.add(tube(smooth_path([(-0.08, 0.02, 0), (0, -0.02, 0.012), (0.08, 0.02, 0)], 10), 0.016, 6), enamel("#4a2318"), T(0, 0.40, 0.70), self.head)
        if beanie:
            a, b = _beanie()
            for q in (a, b):
                s.add(q, cloth(hat), T(0, 0.86, -0.03) @ R("x", -7), self.head)
            s.add(pompom(), felt(CREAM), T(0, 1.80, -0.12), self.head)
        self.arms = []
        if arms:
            for x in (-1, 1):
                a = self.body.node(T(x * 0.66, 2.05, 0.05))
                s.add(join(capsule(0.17, 1.15), sphere(0.19, 20).at(T(0, 0.02, 0))), coat, R("x", 180), a)
                s.add(sphere(0.175, 24), sk, T(0, -1.18, 0), a)
                self.arms.append(a)
        self.pose()

    def hand(self, i):
        """Position of a hand in the arm's own space, for holding props."""
        return T(0, -1.18, 0)

    def pose(self, head=(0, 0, 0), arms=((8, 0), (8, 0)), lean=0.0, blink=False, at=None, hop=0.0, squash=0.0, turn=0.0):
        """head = yaw, pitch, roll. arms = (outward, forward) degrees per side, left then right."""
        y, p, r = head
        self.head.m = T(0, 2.45, 0) @ R("y", y) @ R("x", p) @ R("z", r)
        for a, x, (o, f) in zip(self.arms, (-1, 1), arms):
            a.m = T(x * 0.66, 2.05, 0.05) @ R("x", -f) @ R("z", x * outside(o, f, .66, 2.05, 1.18, self.GIRTH, .13, .05))
        self.body.m = R("z", lean) @ S(1 + squash * 0.5, 1 - squash, 1 + squash * 0.5)
        for e in self.eyes:
            e.m = T(e.m[0, 3], 0.66, 0.715) @ S(1, 0.12 if blink else 1, 1)
        self.root.m = (self.place if at is None else at) @ T(0, hop, 0) @ R("y", turn)


# ---------------------------------------------------------------- the nutcracker: it


@functools.lru_cache(None)
def _nut_torso():
    return lathe(fillet([(0, 0), (1.18, 0), (1.30, 0.5), (0.98, 1.35), (1.22, 2.5), (1.12, 2.85), (0.5, 3.0), (0, 3.0)], [0, .1, .3, .5, .35, .2, .1, 0], 6), 64)


@functools.lru_cache(None)
def _nut_skull():
    """Head with a slot cut for the jaw."""
    def f(p):
        a = d_box(p, (0, 1.15, 0), (0.98, 1.17, 0.92), 0.34)
        a = blend(0.14, a, d_ball(p, (0, 1.17, 1.02), (0.17, 0.30, 0.24)))  # nose
        q = mirror(p)
        a = blend(0.12, a, d_ball(q, (0.50, 0.93, 0.80), (0.30, 0.24, 0.20)))  # cheeks
        a = carve(0.10, a, d_ball(q, (0.41, 1.42, 1.04), (0.25, 0.24, 0.26)))  # sockets
        return carve(0.03, a, d_box(p, (0, 0.18, 0.75), (0.56, 0.62, 0.80), 0.03))
    return sdf(f, (-1.2, -.15, -1.1), (1.2, 2.5, 1.45), 0.045)


@functools.lru_cache(None)
def _teeth(n=6, w=0.98, h=0.23):
    return join([box(w / n * 0.93, h, 0.12, 0.035, 3).at(T((i - (n - 1) / 2) * w / n)) for i in range(n)])


@functools.lru_cache(None)
def _mustache():
    def f(p):
        q = mirror(p)
        return blend(0.10, d_rod(q, (0.04, 0, 0), (0.42, 0.02, -0.03), 0.13, 0.10), d_rod(q, (0.40, 0.02, -0.03), (0.70, 0.22, -0.14), 0.10, 0.035))
    return sdf(f, (-.9, -.25, -.35), (.9, .4, .25), 0.03)


@functools.lru_cache(None)
def _beard():
    def f(p):
        a = d_box(p, (0, -0.46, 0.05), (0.60, 0.46, 0.24), 0.22)
        a = blend(0.25, a, d_ball(p, (0, -0.90, 0.06), (0.42, 0.42, 0.22)))
        g = 0.035 * np.sin(p[:, 0] * 15 + 1.2 * np.sin(p[:, 1] * 4.2)) + 0.02 * np.sin(p[:, 0] * 31 + p[:, 1] * 7)
        return a - g * np.clip((p[:, 2] + 0.1) * 4, 0, 1)
    return sdf(f, (-.95, -1.85, -.4), (.95, .2, .55), 0.035)


EYE = "#ffb648"


class Nutcracker:
    """The polite one. 9.6 cm tall at scale 1, hat included. jaw 0..1, eyes glow with `spark`.

    style "toy" is painted wood. "chrome" is what it turns itself into.
    """
    TALL = 9.6
    GIRTH = ((0, .5, 1.35, 2.5, 2.85), (1.18, 1.30, .98, 1.22, 1.12))  # of the coat, measured from its hem

    def __init__(self, s, m=None, parent=None, scale=1.0, style="toy", coat=RED, base=True, lever=True):
        self.s, self.place = s, (np.eye(4) if m is None else m) @ S(scale)
        self.root = s.node(self.place, parent)
        self.body = self.root.node()
        b = self.body
        toy = style == "toy"
        P = (lambda c, **k: paint(c, wear=0.42, axis=1, **k)) if toy else (lambda c, **k: metal(c if c not in (RED, coat) else "#c9ccd2", 0.14, axis=1, tarnish="#8d9096", wear=0.1))
        gold = brass() if toy else metal("#e8c98a", 0.12, wear=0.0)
        white = P("#efe6d3")
        black = P("#1b1a1f") if toy else metal("#33363d", 0.16, wear=0.0)
        red = P(coat)
        skin = paint("#e8b48c", wear=0.25, axis=1) if toy else ceramic_face()
        if base:
            s.add(cyl(1.75, 0.42, 0.1, seg=64), P("#1f4a35"), parent=b)
            s.add(torus(1.72, 0.05, 64), gold, T(0, 0.34, 0), b)
        y0 = 0.42 if base else 0.0
        for x in (-0.55, 0.55):
            s.add(join(cyl(0.44, 1.25, 0.08), box(0.86, 0.42, 1.3, 0.18, 4).at(T(0, 0.21, 0.26))), black, T(x, y0, 0), b)
            s.add(torus(0.44, 0.05, 40), gold, T(x, y0 + 1.22, 0), b)
            s.add(cyl(0.42, 0.75, 0.05), white, T(x, y0 + 1.2, 0), b)
        yt = y0 + 1.75
        s.add(_nut_torso(), red, T(0, yt, 0), b)
        s.add(torus(1.03, 0.13, 64).at(S(1, 1.5, 1)), black, T(0, yt + 1.22, 0), b)
        s.add(box(0.5, 0.42, 0.12, 0.05), gold, T(0, yt + 1.22, 1.12), b)
        for k in range(3):
            for x in (-0.34, 0.34):
                s.add(sphere(0.1, 20), gold, T(x, yt + 1.68 + 0.36 * k, 1.03 + 0.055 * k), b)
            s.add(tube([(-0.34, 0, 0), (0, -0.03, 0.05), (0.34, 0, 0)], 0.028, 6), gold, T(0, yt + 1.68 + 0.36 * k, 1.05 + 0.055 * k), b)
        self.arms = []
        for x in (-1, 1):
            a = b.node(T(x * 1.32, yt + 2.52, 0))
            s.add(join(sphere(0.36, 28), capsule(0.30, 2.25).at(R("x", 180) @ T(0, -0.1, 0))), red, parent=a)
            s.add(sphere(0.44, 32, 1, 0.45, 1), gold, T(0, 0.24, 0), a)
            s.add(join([tube([(0.40 * math.cos(t), 0, 0.40 * math.sin(t)), (0.45 * math.cos(t), -0.30, 0.45 * math.sin(t))], 0.034, 6) for t in np.linspace(0, 2 * math.pi, 18, False)]), gold, T(0, 0.17, 0), a)
            s.add(cyl(0.36, 0.34, 0.05), white, T(0, -2.02, 0), a)
            s.add(sphere(0.30, 28, 1, 1.05, .9), skin, T(0, -2.26, 0.02), a)
            self.arms.append(a)
        self.neck = b.node(T(0, yt + 2.86, 0))
        h = self.neck
        s.add(cyl(0.6, 0.3, 0.05), gold, T(0, -0.05, 0), h)
        s.add(_nut_skull(), skin, T(0, 0.12, 0), h)
        s.add(_teeth(), ceramic_white(), T(0, 0.80, 0.86), h)
        self.mouth = s.add(box(1.02, 0.95, 0.05, 0.01), mat("#1a0606", 0.9), T(0, 0.42, 0.15), h)
        hair = felt("#f1ede4") if toy else metal("#e4e6ea", 0.2, wear=0)
        s.add(_mustache(), hair, T(0, 1.04, 1.02) @ S(1.1), h)
        self.jaw = h.node(T(0, 0.55, -0.35))
        s.add(box(1.06, 0.50, 1.24, 0.06), skin, T(0, -0.22, 0.58), self.jaw)
        s.add(_teeth(), ceramic_white(), T(0, 0.06, 1.20), self.jaw)
        self.beard = h.node()
        s.add(_beard(), hair, parent=self.beard)
        if lever:
            s.add(join(box(0.34, 1.9, 0.16, 0.05).at(T(0, -0.75, 0)), box(0.34, 0.16, 0.6, 0.05).at(T(0, 0.12, 0.25))), black, T(0, -0.05, -0.85), self.jaw)
        self.eyes, self.lamps = [], []
        for x in (-0.40, 0.40):
            e = h.node(T(x, 1.53, 0.76))
            s.add(sphere(0.235, 32), enamel("#fbf6ea"), parent=e)
            s.add(sphere(0.135, 28, 1, 1, .45), glow(EYE, 1.0, "#a5520d", coat=1.0, camera_only=True), T(0, 0, 0.185), e)
            s.add(sphere(0.068, 20, 1, 1, .5), enamel("#120804"), T(0, 0, 0.222), e)
            s.add(sphere(0.255, 32), glass(), parent=e)
            self.eyes.append(e)
            s.add(tube(smooth_path([(-0.24, 0, 0), (0, 0.10, 0.05), (0.24, 0.02, -0.02)], 16), np.interp(np.linspace(0, 1, 16), [0, .5, 1], [.03, .06, .03]), 8), black, T(x, 1.90, 0.94) @ R("z", -8 if x > 0 else 8), h)
        hat = h.node(T(0, 2.33, -0.02))
        self.hat = hat
        s.add(lathe(fillet([(0, 0), (1.06, 0), (0.98, 0.25), (1.12, 1.95), (0, 1.95)], [0, .06, .2, .12, 0], 5), 64), black, parent=hat)
        for y, r in ((0.10, 1.07), (1.86, 1.13)):
            s.add(torus(r, 0.075, 64), gold, T(0, y, 0), hat)
        s.add(extrude(Polygon([(1.12 * math.cos(t), 1.12 * math.sin(t) * 0.95) for t in np.linspace(-0.15, math.pi + 0.15, 30)] + [(0.8 * math.cos(t), 0.55 * math.sin(t)) for t in np.linspace(math.pi, 0, 24)]).buffer(0), 0.09, 0.03), black,
              T(0, 0.04, 0.36) @ R("x", 74), hat)
        s.add(extrude(star(0.40, 0.18, 8), 0.10, 0.03), gold, T(0, 1.02, 1.05) @ R("x", -4), hat)
        s.add(sphere(0.1, 20), enamel(RED if toy else "#8fd6ff"), T(0, 1.02, 1.12), hat)
        self.plume = s.add(pompom(0.42, 2600, 5), felt(RED if toy else "#f4f6fa"), T(0, 2.30, 0.55), hat)
        self.pose()

    def pose(self, jaw=0.0, head=(0, 0, 0), arms=((4, 0), (4, 0)), spark=0.0, look=(0, 0), at=None, lean=(0, 0), hop=0.0, turn=0.0):
        """arms = (outward, forward) degrees. look = eye yaw, pitch. spark 0..1 lights the irises."""
        y, p, r = head
        self.neck.m = T(0, self.neck.m[1, 3], 0) @ R("y", y) @ R("x", p) @ R("z", r)
        self.jaw.m = T(0, 0.55, -0.35) @ R("x", 30 * jaw)
        a = math.radians(30 * jaw)  # the beard goes down with the chin but hangs in front of the chest; on the jaw it would swing into it
        self.beard.m = T(0, 0.55 - 0.30 * math.cos(a) - 1.30 * math.sin(a), 1.06) @ R("x", -13 - max(0.0, p))
        for a, x, (o, f) in zip(self.arms, (-1, 1), arms):
            a.m = T(x * 1.32, a.m[1, 3], 0) @ R("x", -f) @ R("z", x * outside(o, f, 1.32, 2.52, 2.02, self.GIRTH, .34))
        for e in self.eyes:
            e.m = T(e.m[0, 3], 1.53, 0.76) @ R("y", look[0]) @ R("x", look[1])
            e.items[1].emit = 0.25 + 16 * spark
        self.body.m = R("x", lean[0]) @ R("z", lean[1])
        self.root.m = (self.place if at is None else at) @ T(0, hop, 0) @ R("y", turn)


def ceramic_white():
    return mat("#f7f1e2", 0.25, coat=1.0, coat_rough=0.06)


def ceramic_face():
    return mat("#eef0f4", 0.2, coat=1.0, coat_rough=0.03)


# ---------------------------------------------------------------- shared toys


def star(r, r2, n=5, rot=90):
    a = np.radians(rot) + np.arange(2 * n) * math.pi / n
    k = np.where(np.arange(2 * n) % 2 == 0, r, r2)
    return Polygon(np.stack([k * np.cos(a), k * np.sin(a)], 1))


@functools.lru_cache(None)
def walnut(seed=0):
    def f(p):
        a = d_ball(p, (0, 0, 0), (0.47, 0.56, 0.45))
        u = np.arctan2(p[:, 1], p[:, 0]) + 0.12 * np.sin(p[:, 2] * 9 + seed)
        w = np.abs(np.sin(7 * u + 1.7 * np.sin(p[:, 2] * 7 + seed) + 0.8 * np.sin(p[:, 0] * 11)))
        w = 0.030 * w + 0.014 * np.sin(p[:, 0] * 21 + 3 * np.sin(p[:, 1] * 13 + seed)) * np.sin(p[:, 2] * 17 + p[:, 1] * 9)
        seam = np.exp(-((p[:, 2] / 0.055) ** 2))
        return a + 0.018 - w * (1 - seam) - 0.055 * seam + 0.05 * np.exp(-((p[:, 2] / 0.014) ** 2))
    return sdf(f, (-.7, -.8, -.7), (.7, .8, .7), 0.026)


NUT = mat("#b0814f", 0.55, base2="#7a5230", bump=0.02, kind=6, coat=0.15, coat_rough=0.3)


def gift(s, w, h, d, m=None, parent=None, wrap=RED, band="#e8c25a", bow=True):
    """Wrapped box standing on y=0. Returns (node, lid node)."""
    n = s.node(m, parent)
    s.add(box(w, h * 0.8, d, 0.05), paper(wrap, coat=0.3), T(0, h * 0.4, 0), n)
    lid = n.node(T(0, h * 0.8, 0))
    s.add(box(w * 1.06, h * 0.22, d * 1.06, 0.05), paper(wrap, coat=0.3), T(0, h * 0.09, 0), lid)
    b = cloth(band, coat=0.3)
    k = w * 0.13
    s.add(box(k, h * 0.8, d * 1.01, 0.02), b, T(0, h * 0.4, 0), n)
    s.add(box(w * 1.01, h * 0.8, k, 0.02), b, T(0, h * 0.4, 0), n)
    s.add(box(k, h * 0.23, d * 1.075, 0.02), b, T(0, h * 0.095, 0), lid)
    s.add(box(w * 1.075, h * 0.23, k, 0.02), b, T(0, h * 0.095, 0), lid)
    if bow:
        r = w * 0.26
        for a in (25, 155, 70, 110):
            p = [(0, 0, 0), (r * .7, r * .55, 0), (r * 1.25, r * .5, 0), (r * 1.2, r * .05, 0), (r * .6, 0, 0), (0, 0, 0)]
            s.add(tube(smooth_path(p, 40), k * 0.42, 10, flat=0.12), b, T(0, h * 0.2, 0) @ R("y", a), lid)
        s.add(sphere(k * 0.6, 20, 1, .7, 1), b, T(0, h * 0.23, 0), lid)
    return n, lid


@functools.lru_cache(None)
def needle_branch(L=2.0, n=260, seed=0):
    """One fir twig along +y, as a single mesh."""
    g = np.random.default_rng(seed)
    out = [tube([(0, 0, 0), (0, L * .5, .02), (0, L, 0)], [0.035, 0.028, 0.012], 6)]
    V, N, F = [], [], []
    for i in range(n):
        y = L * (0.04 + 0.96 * g.random() ** 0.9)
        a, l = g.uniform(0, 2 * math.pi), 0.42 * (1.05 - 0.6 * y / L) * g.uniform(0.8, 1.15)
        d = np.array([math.cos(a), 0.9, math.sin(a) * 0.8])
        d /= np.linalg.norm(d)
        x = np.cross(d, (0, 1, 0))
        x /= np.linalg.norm(x)
        z = np.cross(d, x)
        p = np.array([0, y, 0])
        r = 0.017
        k = len(V)
        for j in range(3):
            o = x * math.cos(2.094 * j) + z * math.sin(2.094 * j)
            V += [p + r * o, p + d * l * .7 + r * o]
            N += [o, o]
        V.append(p + d * l), N.append(d)
        for j in range(3):
            q = (j + 1) % 3
            F += [(k + 2 * j, k + 2 * q, k + 2 * j + 1), (k + 2 * q, k + 2 * q + 1, k + 2 * j + 1), (k + 2 * j + 1, k + 2 * q + 1, k + 6)]
    from shapes import Mesh
    out.append(Mesh(np.array(V), np.array(N), np.array(F)))
    return join(out)


def fir(s, h=8.0, m=None, parent=None, seed=0, tone="#1f5133", dens=1.0, snowy=0.0):
    """Christmas tree standing on y=0. Returns its node; tips are in .tips for hanging things."""
    g = np.random.default_rng(seed)
    n = s.node(m, parent)
    s.add(cyl(h * 0.028, h * 0.95, 0.01, h * 0.006), wood("#6b4a2e", "#3e2817", axis=1), parent=n)
    ms, tips, tint = [], [], []
    layers = int(11 * dens)
    for k in range(layers):
        f = k / (layers - 1)
        y = h * (0.13 + 0.80 * f)
        rad = h * 0.34 * (1 - f) ** 0.85 + h * 0.035
        cnt = max(4, int((5 + 15 * (1 - f)) * dens))
        for i in range(cnt):
            a = 2 * math.pi * (i + g.uniform(-.3, .3)) / cnt + k * 0.7
            tilt = 62 + 30 * (1 - f) + g.uniform(-7, 7)
            L = rad * g.uniform(0.85, 1.12)
            q = T(0, y, 0) @ R("y", -math.degrees(a)) @ R("z", -tilt)
            ms.append(q @ S(L / 2.0 * 1.0, L / 2.0, L / 2.0 * 1.0))
            tips.append((q @ T(0, L, 0))[:3, 3])
            v = g.uniform(0.75, 1.2)
            tint.append((v, v, v * g.uniform(.85, 1.05)))
    s.cloud(needle_branch(2.0, 260, seed % 3), mat(tone, 0.55, spec=0.4), ms, n, np.array(tint))
    n.tips = np.array(tips)
    return n


def around(path, spots, n=160):
    """The same path, led around whatever stands in its way. spots are (x, z, radius, lowest, highest)."""
    p = smooth_path(path, n)
    for x, z, r, lo, hi in spots:
        inside = (np.hypot(p[:, 0] - x, p[:, 2] - z) < r) & (p[:, 1] > lo) & (p[:, 1] < hi)
        edge = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(int), [0]])))
        for i, j in zip(edge[::2], edge[1::2]):  # each stretch that crosses the spot goes around it, the short way
            a, b = (math.atan2(p[k, 2] - z, p[k, 0] - x) for k in (max(i - 1, 0), min(j, n - 1)))
            u = a + ((b - a + math.pi) % math.tau - math.pi) * (np.arange(i, j) - i + 1) / (j - i + 1)
            p[i:j, 0], p[i:j, 2] = x + r * np.cos(u), z + r * np.sin(u)
    return p


def string_lights(s, path, n=20, r=0.09, colors=("#ffc46b",), parent=None, power=9.0, wire="#1d3b2a", drop=0.12):
    """A wire with small bulbs. Bulbs glow on camera; add a lamp nearby for the light itself."""
    p = smooth_path(path, max(60, n * 6))
    s.add(tube(p, 0.022, 6), plastic(wire), parent=parent)
    out = []
    for i in range(n):
        q = p[int((i + 0.5) / n * (len(p) - 1))]
        c = colors[i % len(colors)]
        s.add(cyl(r * 0.45, r * 0.7, 0.01, seg=12), plastic(wire), T(*(q - (0, drop * .4, 0))), parent)
        out.append(s.add(sphere(r, 16, .8, 1.2, .8), glow(c, power, camera_only=True), T(*(q - (0, drop, 0))), parent))
    return out


@functools.lru_cache(None)
def track(R_=5.0, gauge=0.8, arc=360.0, ties=36):
    """Circular toy rails lying on y=0: (rails, ties)."""
    rails = []
    for r in (R_ - gauge / 2, R_ + gauge / 2):
        a = np.radians(np.linspace(0, arc, 120))
        rails.append(tube(np.stack([r * np.cos(a), 0 * a + 0.16, r * np.sin(a)], 1), 0.05, 8, closed=arc >= 360))
    n = int(ties * arc / 360)
    sl = [box(gauge * 1.7, 0.1, 0.22, 0.03).at(R("y", -i * arc / n) @ T(R_, 0.05, 0)) for i in range(n)]
    return join(rails), join(sl)


def rails(s, path, gauge=0.8, parent=None, ties=0.55, rail=None, tie=None):
    """Toy rails along an open path of points (track center line)."""
    p = smooth_path(path, 160)
    d = np.gradient(p, axis=0)
    x = np.cross(d, (0, 1, 0))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    up = np.cross(x, d)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    for q in (-1, 1):
        s.add(tube(p + x * q * gauge / 2 + up * 0.14, 0.05, 8), rail or steel(), parent=parent)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    ms = []
    for t in np.arange(ties / 2, L[-1], ties):
        i = min(len(p) - 1, int(np.searchsorted(L, t)))
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x[i], up[i], -d[i] / np.linalg.norm(d[i]), p[i] + up[i] * 0.04
        ms.append(m)
    s.cloud(box(gauge * 1.7, 0.1, 0.2, 0.03), tie or wood("#7a5232", "#4a2f1a"), ms, parent)
    return p, L


def on_rail(p, L, t, lift=0.2):
    """Pose of something at distance t along rails() output: +z forward, +y up."""
    t = min(max(t, 0.0), L[-1] - 1e-4)
    i = int(np.searchsorted(L, t, side="right")) - 1
    f = (t - L[i]) / (L[i + 1] - L[i])
    c = p[i] + (p[i + 1] - p[i]) * f
    k = max(1, min(len(p) - 2, i))
    d = (p[k + 1] - p[k - 1]) * (1 - f) + (p[min(len(p) - 1, k + 2)] - p[k]) * f
    d /= np.linalg.norm(d)
    x = np.cross((0, 1, 0), d)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = x, np.cross(d, x), d
    m[:3, 3] = c + m[:3, 1] * lift
    return m


class Train:
    """Wooden locomotive with cars. Each vehicle is a node; +z is forward, wheels at y=0."""

    def __init__(self, s, cars=3, parent=None, colors=("#1f4a35", RED, AMBER, "#2c5f86"), load=None):
        self.cars, self.wheels = [], []
        gold, blk = brass(), paint("#1c1b1f", wear=0.4)
        e = s.node(parent=parent)
        g = paint(colors[0], wear=0.5, axis=2)
        r = paint(RED, wear=0.4)
        s.add(box(1.1, 0.22, 2.7, 0.06), blk, T(0, 0.42, 0), e)
        s.add(cyl(0.48, 1.55, 0.06), g, T(0, 0.98, -0.25) @ R("x", 90), e)
        s.add(cyl(0.50, 0.12, 0.03), gold, T(0, 0.98, 1.25) @ R("x", 90), e)
        s.add(box(1.15, 1.35, 1.0, 0.08), r, T(0, 1.18, -0.78), e)
        s.add(box(1.4, 0.13, 1.3, 0.06), blk, T(0, 1.92, -0.78), e)
        s.add(box(0.62, 0.5, 1.04, 0.05), mat("#14100c", 0.4, coat=1), T(0, 1.38, -0.78) @ S(1.9, 1, .8), e)
        s.add(lathe(fillet([(0, 0), (0.14, 0), (0.13, 0.5), (0.27, 0.85), (0.20, 0.9), (0, 0.9)], 0.03, 3), 32), gold, T(0, 1.38, 0.85), e)
        s.add(sphere(0.2, 24, 1, .9, 1), gold, T(0, 1.5, 0.25), e)
        s.add(cyl(0.16, 0.1, 0.02), gold, T(0, 1.0, 1.36) @ R("x", 90), e)
        self.lamp = s.add(sphere(0.12, 16), glow("#ffdf9e", 14, camera_only=True), T(0, 1.0, 1.46), e)
        s.add(extrude(Polygon([(-.55, 0), (.55, 0), (.3, .34), (-.3, .34)]), 0.12, 0.03), r, T(0, 0.12, 1.5) @ R("x", -25), e)
        self.chimney = np.array([0, 2.35, 0.85])
        self._wheels(s, e, [(-0.75, .34), (0.05, .34), (0.85, .26)], r)
        self.cars.append(e)
        for i in range(cars):
            w = s.node(parent=parent)
            c = paint(colors[(i + 1) % len(colors)], wear=0.5, axis=2)
            s.add(box(1.1, 0.18, 2.1, 0.05), blk, T(0, 0.42, 0), w)
            for x in (-0.52, 0.52):
                s.add(box(0.1, 0.62, 2.1, 0.04), c, T(x, 0.8, 0), w)
            for z in (-1, 1):
                s.add(box(1.1, 0.62, 0.1, 0.04), c, T(0, 0.8, z), w)
            s.add(cyl(0.05, 0.3, 0.01), gold, T(0, 0.42, 1.05) @ R("x", 90), w)
            self._wheels(s, w, [(-0.62, .26), (0.62, .26)], paint(CREAM, wear=0.4))
            self.cars.append(w)

    def _wheels(self, s, n, zs, m):
        for z, r in zs:
            for x in (-0.46, 0.46):
                k = n.node(T(x, r, z))
                s.add(join(cyl(r, 0.13, 0.03, seg=32).at(R("z", 90) @ T(0, -.065, 0)), box(0.16, r * 1.5, 0.05, 0.01), box(0.16, 0.05, r * 1.5, 0.01)), m, parent=k)
                s.add(sphere(0.05, 12), brass(), T(0.09 * (1 if x > 0 else -1), 0, 0), k)
                self.wheels.append((k, k.m, r))

    def ride(self, p, L, t, gap=2.55):
        """Put the train on rails with the engine at distance t."""
        for i, c in enumerate(self.cars):
            c.m = on_rail(p, L, t - i * gap - (0.2 if i else 0))
        self.roll(t)

    def roll(self, t):
        for k, m, r in self.wheels:
            k.m = m @ R("x", math.degrees(t / r))


def confetti(g, n, colors=(RED, AMBER, CREAM, "#2c7a7b", "#e9b84e")):
    return np.array([rgb(colors[i]) for i in g.integers(0, len(colors), n)])


def candle(s, h=3.0, r=0.4, m=None, parent=None, color=CREAM, power=1.4):
    """Wax candle on y=0. Returns (node, flame node, lamp)."""
    n = s.node(m, parent)
    s.add(lathe(fillet([(0, 0), (r, 0), (r * 0.96, h), (r * 0.7, h - 0.06), (0.05, h - 0.16), (0, h - 0.16)], [0, .03, .1, .05, .02, 0], 4), 40),
          mat(color, 0.42, coat=0.25, coat_rough=0.3, wrap=0.5, emit="#ff9a4a", glow=0.05), parent=n)
    s.add(tube([(0, h - 0.2, 0), (0.01, h + 0.05, 0), (0.04, h + 0.2, 0)], 0.022, 6), mat("#1a1412", 0.9), parent=n)
    fl = n.node(T(0.03, h + 0.12, 0))
    a = np.linspace(0, 1, 18)
    prof = np.stack([0.135 * np.sin(np.pi * a**0.62) * (1 - 0.35 * a), 0.72 * a], 1)
    s.add(lathe(prof, 20, 180, wear=False), glow("#ffb04e", 26, camera_only=True), parent=fl)
    s.add(lathe(prof * 0.55, 16, 180, wear=False), glow("#fff1cf", 40, camera_only=True), T(0, 0.02, 0.06), fl)
    lamp = s.bulb((0, 0.3, 0), power, "#ff9d4f", 0.12, fl, hidden=True)
    for it in fl.items[-1:]:
        it.mask = 0
    return n, fl, lamp


def flicker(b, seed=0.0):
    return 1 + 0.10 * math.sin(b * 9.7 + seed * 40) + 0.08 * math.sin(b * 23.1 + seed * 71) + 0.05 * math.sin(b * 41.0 + seed * 13)
