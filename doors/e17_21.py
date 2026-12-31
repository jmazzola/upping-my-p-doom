"""Doors 17 to 21: a flying graphics card, a star that is an ending, breakfast at scale, a very safe wall, and a ballet."""
import functools

from shapely import affinity
from shapely.geometry import LineString, Point

from film import *
from house import *
from props import *
from shapes import *
from stage import *

L = lambda n: words("line", n)
HIDE = np.diag([0, 0, 0, 1.0])


# ---------------------------------------------------------------- helpers

class Rope:
    """A cord through moving points: n short rods that are laid out again for every frame."""

    def __init__(self, s, n, r, material, parent, flat=False):
        self.n = n
        self.it = s.cloud(box(r * 2, 1.0, 0.02, 0.008) if flat else capsule(r, 1.0, 8), material, np.repeat(HIDE[None], n, 0), parent)

    def set(self, pts):
        p = np.asarray(pts, float)
        if len(p) != self.n + 1:
            u = np.linspace(0, len(p) - 1, self.n + 1)
            p = np.stack([np.interp(u, np.arange(len(p)), p[:, k]) for k in range(3)], 1)
        self.it.m = np.array([along(a, b) @ S(1, float(np.linalg.norm(b - a)) + 0.01, 1) for a, b in zip(p[:-1], p[1:])])


def sag(a, b, drop, n=12):
    t = np.linspace(0, 1, n + 1)[:, None]
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t - np.array([0, 1.0, 0]) * drop * 4 * t * (1 - t)


def reach(peg, i, target, most=1.6):
    """Point arm i of a peg at a spot in the peg's body space; it stretches a little if it has to."""
    sh = np.array([(-1, 1)[i] * 0.66, 2.05, 0.05])
    v = np.asarray(target, float) - sh
    k = float(np.linalg.norm(v))
    peg.arms[i].m = along(sh, sh - v) @ S(1, clamp(k / 1.18, 0.6, most), 1)


def flat_star(r, r2, n=4, depth=0.03):
    return extrude(star(r, r2, n), depth, 0.006)


@functools.lru_cache(None)
def crown(points=6, r=0.70, h=0.62):
    """A paper crown: one zigzag strip rolled into a ring."""
    def f(U, V):
        a = U * TAU
        zig = np.abs(((U * points) % 1) * 2 - 1)
        k = r * (1 + 0.12 * V)
        return k * np.sin(a), V * h * (0.42 + 0.58 * zig), k * np.cos(a)
    return join(sheet(f, points * 24 + 1, 5))


# ---------------------------------------------------------------- 17

@functools.lru_cache(None)
def _moon(r=4.4):
    g = np.random.default_rng(12)
    cr = []
    spot = lambda a, e, k: cr.append((np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)]), k))
    for a, e, k in ((-0.62, 0.42, 0.27), (0.50, -0.30, 0.36), (0.12, 0.66, 0.17), (-0.50, -0.42, 0.21), (0.85, 0.36, 0.22), (-0.02, 0.08, 0.13), (0.02, -0.78, 0.16), (-0.95, 0.0, 0.17)):
        spot(a, e, k)
    while len(cr) < 95:
        a, e, k = g.uniform(-1.3, 1.3), g.uniform(-1.15, 1.15), 0.045 + 0.075 * g.random() ** 3
        c = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
        if all(math.acos(clamp(c @ q, -1, 1)) > (k + r2) * 1.15 for q, r2 in cr[:8]):
            spot(a, e, k)

    def f(A, E):
        d = np.stack([np.sin(A) * np.cos(E), np.sin(E), np.cos(A) * np.cos(E)], -1)
        h = 0.012 * np.sin(d[..., 0] * 9 + 2 * np.sin(d[..., 1] * 7)) + 0.008 * np.sin(d[..., 1] * 17 + d[..., 0] * 11)
        for c, k in cr:
            q = np.arccos(np.clip(d @ c, -1, 1)) / k
            h = h + k * (0.17 * np.exp(-((q - 1.0) / 0.17) ** 2) - 0.24 * np.clip(1.15 * (1 - q ** 4), 0, 1) * (q < 1) + 0.09 * np.exp(-((q / 0.14) ** 2)) * (k > .2))
        k = r * (1 + 0.55 * h)
        return d[..., 0] * k, d[..., 1] * k, d[..., 2] * k
    return sheet(f, 520, 420, (-1.62, 1.62), (-1.5705, 1.5705))


@functools.lru_cache(None)
def _deer():
    def f(p):
        q = mirror(p[:, [2, 1, 0]])  # q.x is |z|
        q = q[:, [2, 1, 0]]
        a = blend(0.22, d_ball(p, (-0.42, 1.30, 0), (0.46, 0.38, 0.33)), d_rod(p, (-0.3, 1.30, 0), (0.42, 1.34, 0), 0.31, 0.35))
        a = blend(0.20, a, d_rod(p, (0.52, 1.42, 0), (0.86, 2.02, 0), 0.25, 0.16))
        a = blend(0.10, a, d_ball(p, (0.98, 2.12, 0), (0.26, 0.20, 0.18)), d_rod(p, (1.05, 2.08, 0), (1.36, 1.99, 0), 0.14, 0.115))
        a = blend(0.05, a, d_rod(q, (0.84, 2.24, 0.12), (0.70, 2.32, 0.34), 0.05, 0.065))
        return blend(0.08, a, d_rod(p, (-0.82, 1.46, 0), (-0.98, 1.60, 0), 0.10, 0.05))
    return sdf(f, (-1.2, .8, -.55), (1.6, 2.6, .55), 0.035)


@functools.lru_cache(None)
def _antlers():
    m = []
    for z in (-1, 1):
        stem = [(0.88, 2.26, 0.07 * z), (0.74, 2.58, 0.24 * z), (0.80, 2.92, 0.42 * z), (1.04, 3.14, 0.50 * z)]
        m.append(tube(smooth_path(stem, 20), np.linspace(0.055, 0.03, 20), 8))
        for a, b in ((stem[1], (1.02, 2.74, 0.30 * z)), (stem[2], (0.58, 3.14, 0.48 * z)), (((0.90, 3.03, .46 * z)), (0.86, 3.30, 0.56 * z))):
            m.append(tube([a, tuple((np.array(a) + b) / 2 + (0, .02, 0)), b], [0.045, 0.04, 0.025], 8))
    return join(m)


class Reindeer:
    """Wooden, jointed at hip and knee. Faces +x, hooves at y=0."""

    def __init__(self, s, parent, coat="#b77b43", nose=False):
        self.root = s.node(parent=parent)
        self.body = self.root.node()
        w = wood(coat, "#74451f", axis=0, rough=0.45, coat=0.35)
        s.add(_deer(), w, parent=self.body)
        s.add(_antlers(), wood("#e6c793", "#b98f58", axis=1), parent=self.body)
        s.add(sphere(0.115 if nose else 0.08, 20), enamel("#e0201c" if nose else "#17120f"), T(1.48, 2.0, 0), self.body)
        for z in (-0.155, 0.155):
            s.add(sphere(0.045, 12), enamel("#17120f"), T(1.10, 2.20, z), self.body)
        red = paint(RED, wear=0.3)
        s.add(torus(0.30, 0.055, 36, 10), red, T(0.60, 1.55, 0) @ R("z", -28), self.body)
        s.add(sphere(0.085, 16), brass(), T(0.88, 1.36, 0), self.body)
        s.add(torus(0.375, 0.05, 36, 10).at(S(1, 1.9, 1)), red, T(-0.05, 1.32, 0) @ R("z", 90), self.body)
        self.legs = []
        up = join(tube([(0, 0.05, 0), (0, -0.25, 0), (0, -0.56, 0)], [0.17, 0.13, 0.085], 14), sphere(0.17, 16).at(T(0, 0.05, 0)))
        lo = tube([(0, 0.03, 0), (0, -0.25, 0), (0, -0.52, 0)], [0.085, 0.06, 0.065], 12)
        hoof = cyl(0.095, 0.15, 0.03, 0.07, 16)
        for x, z in ((0.46, 0.2), (0.46, -0.2), (-0.5, 0.2), (-0.5, -0.2)):
            h = self.body.node(T(x, 1.17, z))
            s.add(up, w, parent=h)
            k = h.node(T(0, -0.55, 0))
            s.add(lo, w, parent=k)
            s.add(hoof, paint("#2a1c14", wear=.3), T(0, -0.62, 0), k)
            self.legs.append((h, k, x, z))

    def gallop(self, ph):
        """ph in strides."""
        for h, k, x, z in self.legs:
            front = x > 0
            q = TAU * (ph + (0.0 if front else 0.42) + (0.07 if z > 0 else 0))
            a = 46 * math.sin(q) + (8 if front else -6)
            bend = 34 + 40 * math.cos(q)
            h.m = T(x, 1.17, z) @ R("z", a)
            k.m = T(0, -0.55, 0) @ R("z", (-bend if front else -bend * 0.8))
        self.body.m = T(0, 0.10 * math.sin(TAU * ph), 0) @ T(0, 1.2, 0) @ R("z", 7 * math.sin(TAU * ph + 1.1)) @ T(0, -1.2, 0)


class Card:
    """A generic, chunky, three-fan graphics card that thinks it is a sleigh. Fans face +z, front is +x."""

    def __init__(self, s, parent):
        self.root = s.node(parent=parent)
        n = self.root.node(T(0, 1.55, 0))
        self.deck = n
        dark = mat("#22252b", 0.34, coat=0.5, coat_rough=0.2, base2="#22252b")
        gold = brass(rough=0.18)
        s.add(box(4.5, 1.7, 0.1, 0.02), enamel("#0f4a34"), T(0, -0.1, -0.32), n)
        s.add(box(4.55, 1.75, 0.12, 0.05), paint(RED, wear=0.25), T(0, 0.02, -0.46), n)
        for i in range(17):  # the gold edge connector
            if i != 5:
                s.add(box(0.075, 0.3, 0.13, 0.01), gold, T(-1.45 + i * 0.1, -1.05, -0.32), n)
        s.cloud(box(0.03, 1.52, 0.55, 0.004, 1), steel(rough=0.35), [T(x, 0.04, 0.0) for x in np.linspace(-2.1, 2.1, 46)], n)
        xs, r = (-1.45, 0.0, 1.45), 0.66
        face = Polygon([(-2.3, -.62), (-2.02, -.9), (2.02, -.9), (2.3, -.62), (2.3, .62), (2.02, .9), (-2.02, .9), (-2.3, .62)])
        for x in xs:
            face = face.difference(Point(x, 0).buffer(r, 32))
        s.add(extrude(face, 0.34, 0.06), dark, T(0, 0, 0.32), n)
        rim = Polygon(face.exterior.coords)
        s.add(extrude(rim.buffer(0.045).difference(rim.buffer(-0.05)), 0.12, 0.03), gold, T(0, 0, 0.46), n)
        for x in (-0.725, 0.725):
            for sy in (-1, 1):
                s.add(extrude(Polygon([(-.2, .84), (.2, .84), (0, .52)]), 0.08, 0.02), gold, T(x, 0, 0.47) @ S(1, sy, 1), n)
        a = np.linspace(0, 1, 9)
        rr = 0.15 + 0.47 * a
        lead, trail = 0.55 * a ** 1.4, 0.55 * a ** 1.4 + 0.52 - 0.1 * a
        blade = Polygon([(k * math.cos(t), k * math.sin(t)) for k, t in zip(rr, lead)] + [(k * math.cos(t), k * math.sin(t)) for k, t in zip(rr[::-1], trail[::-1])]).buffer(0)
        c = np.array(blade.centroid.coords[0])
        ax = (c[0], c[1], 0)
        bl = extrude(blade, 0.03, 0.01).at(T(*ax) @ R(ax, 24) @ T(-ax[0], -ax[1], 0))
        fan = join([bl.at(R("z", 360 / 9 * i)) for i in range(9)])
        self.fans = []
        for x in xs:
            s.add(torus(r, 0.05, 56, 12), gold, T(x, 0, 0.48) @ R("x", 90), n)
            s.add(cyl(r, 0.04, 0.01), mat("#0b0c0f", 0.7), T(x, 0, 0.02) @ R("x", 90), n)
            f = n.node(T(x, 0, 0.36))
            s.add(fan, mat("#8d96a3", 0.3, coat=0.7), parent=f)
            s.add(cyl(0.19, 0.1, 0.03), dark, T(0, 0, -0.02) @ R("x", 90), f)
            s.add(flat_star(0.15, 0.065, 5), gold, T(0, 0, 0.085), f)
            self.fans.append((f, x))
        s.add(box(0.07, 2.2, 1.05, 0.02), steel(rough=0.2), T(-2.36, -0.12, -0.02), n)
        # runners
        for z in (-0.5, 0.5):
            p = [(-2.7, -1.72, z), (-1.5, -1.78, z), (0.6, -1.78, z), (2.0, -1.70, z), (2.95, -1.22, z), (3.12, -0.50, z), (2.72, -0.12, z), (2.46, -0.42, z), (2.66, -0.66, z)]
            s.add(tube(smooth_path(p, 90), 0.075, 10), gold, parent=n)
            for x in (-1.75, 0.0, 1.75):
                s.add(tube([(x, -0.85, z * .7), (x + .06, -1.3, z * .95), (x, -1.76, z)], 0.055, 8), gold, parent=n)

    def spin(self, b):
        for i, (f, x) in enumerate(self.fans):
            f.m = T(x, 0, 0.36) @ R("z", -(b * 420 + i * 47))


def skyline(s, parent, seed, color, z, lo, hi, snowy, windows=True, trees=5):
    """A strip of paper-cut roofs and firs, 46 cm long."""
    g = np.random.default_rng(seed)
    n = s.node(T(0, 0, z), parent)
    x, polys, caps, wins = -23.0, [], [], []
    while x < 23:
        w, h, k = g.uniform(1.7, 2.9), g.uniform(lo, hi), g.uniform(0.75, 1.1)
        top = h + w * 0.5 * k
        polys.append(Polygon([(x, -2), (x + w, -2), (x + w, h), (x + w + .16, h - .08), (x + w / 2, top), (x - .16, h - .08), (x, h)]))
        c = x + w * g.choice([0.25, 0.75])
        polys.append(rect(c - .15, h, c + .15, top + 0.05))
        caps.append(LineString([(x - .12, h - .04), (x + w / 2, top), (x + w + .12, h - .04)]).buffer(0.085).union(rect(c - .2, top + .02, c + .2, top + .15).buffer(.03)))
        for q in (0.3, 0.7):
            if g.random() < 0.75:
                wins.append((x + w * q, h - 0.42))
        x += w + g.uniform(-0.1, 0.5)
    for _ in range(trees):
        c, k = g.uniform(-20, 20), g.uniform(0.8, 1.2)
        polys += [Polygon([(c - (1 - i * .24) * k * .8, (lo * .3 + i * .75 * k)), (c + (1 - i * .24) * k * .8, lo * .3 + i * .75 * k), (c, lo * .3 + (i + 1.35) * .75 * k)]) for i in range(3)]
    s.add(extrude(unary_union(polys), 0.16, 0.02), paper(color), parent=n)
    s.add(extrude(unary_union(caps), 0.24, 0.05), paper(snowy), T(0, 0, 0.03), n)
    if windows:
        frame, pane = box(0.34, 0.44, 0.03, 0.01), box(0.25, 0.35, 0.05, 0.01)
        s.cloud(frame, paper("#0f1828"), [T(a, y, 0.08) for a, y in wins], n)
        s.cloud(pane, glow("#ffb45c", 2.6, camera_only=True), [T(a, y, 0.085) for a, y in wins], n)
    return n


class ToTheMoon(Door):
    """NVDA to the moon: Santa's flight across the full moon, except the sleigh is a graphics card."""
    n, span = 17, (137.0, 140.35)
    look = dict(ev=0.1)
    slices = 5
    whip_in, whip_out = 0.45, 0.24
    opens, swing = -0.35, 0.6
    MOON = (2.3, 5.45, -8.9)

    def set(self, s, n):
        def night(d, w, h, im):
            for y in range(h):
                f = y / h
                c = mix((9, 18, 44), (38, 84, 116), f ** 1.5)
                d.line([(0, y), (w, y)], fill=(*[int(v) for v in c], 255))
            g = np.random.default_rng(2)
            for _ in range(420):
                x, y, r = g.uniform(0, w), g.uniform(0, h * .85), g.uniform(.8, 2.6)
                d.ellipse([x - r, y - r, x + r, y + r], fill=(222, 226, 214, int(g.uniform(70, 230))))
        s.print(art(30, 17, night, 40), 30, 17, T(0, 6.0, -11.5), n, base="#13233f", rough=0.9)
        s.add(box(40, .4, 13, .02), paper("#16233c"), T(0, -1.6, -6), n)
        g = np.random.default_rng(8)
        pts = [(g.uniform(-10, 10), g.uniform(3, 12)) for _ in range(46)]
        pts = [p for p in pts if (p[0] - 4.2) ** 2 + (p[1] - 6) ** 2 > 28]
        s.cloud(flat_star(0.12, 0.035, 4), glow("#fff0cc", 3.2, camera_only=True), [T(x, y, -11.3) @ R("z", g.uniform(-15, 15)) @ S(g.uniform(.5, 1.5)) for x, y in pts], n)
        self.moon = s.add(_moon(), plaster("#efe4c4", "#c9b88f", emit="#ffe9b4", glow=0.42, camera_only=True), T(*self.MOON) @ S(1.2, 1.2, 0.56), n)
        # clouds: paper, on strings
        thread = mat("#d8dde6", 0.6)
        cl = lambda pts: unary_union([Point(x, y).buffer(r, 24) for x, y, r in pts]).difference(rect(-9, -9, 9, 0))
        far = cl([(-2, 0, .7), (-.9, .1, 1.05), (.5, 0, .85), (1.7, 0, .6)])
        self.clouds = []
        for x, y, z, k, c in ((-7.6, 6.7, -9.0, 1.25, "#33567a"), (9.0, 3.0, -6.4, 1.25, "#4a7094"), (9.6, 7.9, -5.8, 0.9, "#5d83a5"), (-7.9, 8.3, -3.4, 0.8, "#5d83a5")):
            q = n.node(T(x, y, z))
            s.add(extrude(far, 0.25, 0.06), paper(c), S(k), q)
            s.add(cyl(0.013, 9, 0, seg=6), thread, T(-.6, .3, 0), q)
            self.clouds.append((q, x, y, z))
        self.roofs = [(skyline(s, n, 4, "#31516f", -7.2, 0.8, 1.7, "#7a98b4", True, 6), 0.35),
                      (skyline(s, n, 9, "#213c5a", -5.2, 0.4, 1.3, "#8fabc4", True, 7), 0.7),
                      (skyline(s, n, 15, "#111f36", -2.3, -0.7, 0.35, "#5d7b98", True, 5), 1.5)]
        # the team
        p = smooth_path([(-15, -1.2, 0), (-10.5, 0.3, 0), (-7.0, 1.35, 0), (-3.4, 2.4, 0), (0.0, 3.85, 0), (3.0, 5.25, 0), (6.0, 6.35, 0), (10, 7.7, 0), (15, 8.8, 0)], 400)
        self.p, self.l = p, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        d = np.gradient(p, axis=0)
        self.ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        self.fly = n.node(T(0, 0, -4.7))
        self.card = Card(s, self.fly)
        self.deer = [Reindeer(s, self.fly), Reindeer(s, self.fly, "#a56a38", nose=True)]
        self.nut = Nutcracker(s, T(-0.75, 0.72, -0.02) @ R("y", 48), self.card.deck, 0.285, base=False)
        sack = self.card.deck.node(T(-1.75, 0.72, 0))
        s.add(lathe(fillet([(0, 0), (.42, 0), (.56, .42), (.34, .86), (.17, 1.0), (.30, 1.18), (.24, 1.2), (0, 1.02)], .15, 5), 40), cloth("#2c6a50"), parent=sack)
        s.add(torus(.18, .035, 24, 8), brass(), T(0, 1.0, 0), sack)
        self.reins = [Rope(s, 14, 0.022, cloth("#7a1d1c"), self.fly) for _ in range(2)]
        self.trace = [Rope(s, 8, 0.035, brass(), self.fly) for _ in range(2)]
        self.strings = [s.add(cyl(0.014, 16, 0, seg=6), mat("#e9e6da", 0.5, emit="#ffffff", glow=0.10, camera_only=True), parent=self.fly) for _ in range(7)]
        g = np.random.default_rng(6)
        N = 420
        self.dust = (g.uniform(136.0, 140.4, N), g.normal(size=(N, 3)), g.uniform(0, 360, (N, 2)), g.uniform(.5, 1.4, N))
        half = N // 2
        self.glit = [s.cloud(flat_star(0.105, 0.035, 4), foil(), np.repeat(HIDE[None], half, 0), n), s.cloud(flat_star(0.09, 0.028, 4), glow("#ffd071", 7, camera_only=True), np.repeat(HIDE[None], half, 0), n)]
        w = L(17)
        k = 1.56
        self.caps = [Caption(s, w[:1], (0, 0, 0), k, 9, "drop", parent=n, lead=0.14), Caption(s, w[1:3], (0, 0, 0), k, 12, "pop", parent=n, lead=0.13), Caption(s, w[3:], (0, 0, 0), k, 12, "pop", parent=n, lead=0.27)]
        gap = 0.36 * k
        x = -(sum(c.width for c in self.caps) + 2 * gap) / 2
        self.home = x + self.caps[0].width / 2
        for c in self.caps:
            c.root.m = T(x + c.width / 2, 0, -0.75) @ c.root.m
            x += c.width + gap
        s.panel((-6.5, 8.6, 2.6), (0, 4, -5), 4, 4, 3.4, "#ffe0b8", n)
        s.bulb((-6.5, 12.5, -5.0), 8.0, "#fff0d2", 0.8, n, hidden=True, spot=(30, 46), aim=(8.0, -6.0, -3.4))
        s.bulb((2.3, 5.2, -9.9), 5.0, "#a9cfff", 0.5, n, hidden=True)
        s.panel((8.5, 1.0, 1.5), (1, 5, -5), 3, 3, 0.7, "#8fc3ff", n)

    def at(self, d):
        x, y = np.interp(d, self.l, self.p[:, 0]), np.interp(d, self.l, self.p[:, 1])
        return T(x, y, 0) @ R("z", float(np.interp(d, self.l, self.ang)))

    def dist(self, b):
        a, z = (float(np.interp(x, self.p[:, 0], self.l)) for x in (-7.2, -0.15))
        u = (b - 137.3) / 2.7
        return a + (z - a) * (u if u < 0 else 1.18 * u - 0.18 * u * u * u) if u < 1 else z + (b - 140) * (z - a) / 2.7 * 0.64

    def play(self, s, b):
        t = twos(b)
        d = self.dist(b)
        cm = self.at(d) @ R("z", 2.5 * math.sin(t * 5.2)) @ T(0, 0.10 * math.sin(t * 5.2 + 1), 0)
        self.card.root.m = cm @ S(0.95)
        self.card.spin(b)
        dm = []
        for i, q in enumerate(self.deer):
            m = self.at(d + 4.1 + 2.45 * i) @ T(0, 0.05, 0)
            q.root.m = m @ S(0.94)
            q.gallop(t * 1.0 + 0.3 * i)
            dm.append(m @ S(0.94) @ q.body.m)
        self.nut.pose(jaw=0.35 + 0.45 * (math.sin(t * 6.28) > 0), head=(6, -6 + 4 * math.sin(t * 6), 0), arms=((12, 78 + 10 * math.sin(t * 6.28)), (12, 72 + 10 * math.sin(t * 6.28))), spark=0.3, lean=(4 * math.sin(t * 6.28), 0))
        P = lambda m, *p: (m @ np.array([*p, 1.0]))[:3]
        grip = cm @ S(0.95) @ self.card.deck.m @ self.nut.root.m @ self.nut.body.m
        for i, r in enumerate(self.reins):
            z = 0.16 if i else -0.16
            r.set(sag(P(grip @ self.nut.arms[i].m, 0, -2.4, 0.1), P(dm[1], 1.15, 2.05, z), 0.35 + 0.1 * math.sin(t * 6.28 + i), 14))
        self.trace[0].set(sag(P(cm @ S(0.95), 2.75, 1.42, .3), P(dm[0], -.05, 1.33, .38), 0.14, 8))
        self.trace[1].set(sag(P(dm[0], .62, 1.55, .32), P(dm[1], -.05, 1.33, .38), 0.12, 8))
        ups = [P(cm @ S(.95), -2.0, 2.4, -.45), P(cm @ S(.95), 2.0, 2.4, -.45), P(cm @ S(.95), -.75, 4.9, 0)]
        for m in dm:
            ups += [P(m, -.5, 1.65, 0), P(m, .82, 2.3, 0)]
        for it, q in zip(self.strings, ups):
            it.m = T(*q)
        for q, v in self.roofs:
            q.m = T(-v * (b - 138.7) * 1.2, 0, q.m[2, 3])
        for i, (q, x, y, z) in enumerate(self.clouds):
            q.m = T(x - 0.35 * (b - 138), y + 0.06 * math.sin(t * 2 + i), z)
        born, v, r, k = self.dust
        ms = []
        for i in range(len(born)):
            a = b - born[i]
            if a < 0 or a > 2.6:
                ms.append(HIDE)
                continue
            o = P(self.at(self.dist(born[i])), -2.6, 1.2, 0)
            sp = 0.28 + 0.30 * a
            o = o + (v[i, 0] * sp - .3 * a, v[i, 1] * sp * .8 - 0.34 * a * a, v[i, 2] * .5 - 4.7)
            ms.append(T(*o) @ R("y", r[i, 0] + 260 * a) @ R("z", r[i, 1]) @ S(1.35 * k[i] * (1 - a / 2.6) ** 0.7))
        h = len(ms) // 2
        self.glit[0].m, self.glit[1].m = np.array(ms[:h]), np.array(ms[h:])
        for c in self.caps:
            c.frame(b)
        u = back(ramp(t, 138.72, 138.96), 1.3)  # the big letters make room for the rest of the line
        self.caps[0].root.m = T(mix(0, self.home, u), 0, -0.75) @ S(mix(1.85, 1.0, u))
        z = smooth(ramp(b, 137.4, 140.2))
        return dict(pos=mix((-0.6, 4.3, 20.2), (0.5, 4.5, 19.5), z), target=mix((-0.3, 4.15, -3), (0.3, 4.2, -3), z), fov=25.5, focus=(0, 4.5, -3.6), aperture=0.10)


# ---------------------------------------------------------------- 18

def dune(x, z):
    """Height of the blue desert. The camels walk along the crest at z = -5.2."""
    c = -5.2 + 0.35 * np.sin(x * 0.33 + 0.6)
    a = np.where(z > c, 1.55, 2.0)
    y = (2.0 + 0.14 * np.sin(x * 0.5 + 1)) * np.exp(-np.abs((z - c) / a) ** 1.7)
    c2 = -10.4 + 0.10 * x + 0.5 * np.sin(x * 0.4)
    y = y + (2.35 + 0.75 * np.sin(x * 0.42 + 2.2)) * np.exp(-np.abs((z - c2) / 1.9) ** 1.7)
    y = y + 0.14 * np.exp(-((z + 1.4) / 0.9) ** 2) * (0.5 + 0.5 * np.sin(x * 0.7 + 0.5))
    rip = np.sin(9.5 * (z * 0.9 + 0.16 * x + 0.13 * np.sin(x * 1.7) + 0.09 * np.sin(x * 3.9 + z)))
    return y + 0.042 * rip * np.clip(np.abs(z - c) * 1.6 - 0.3, 0, 1)


def _camel_d(p):
    q = p.copy()
    q[:, 2] = np.abs(q[:, 2])
    a = blend(0.25, d_ball(p, (0, 1.98, 0), (1.02, 0.52, 0.44)), d_ball(p, (-0.05, 2.45, 0), (0.52, 0.50, 0.31)))
    a = blend(0.30, a, d_rod(p, (0.70, 2.02, 0), (1.25, 1.92, 0), 0.34, 0.23))
    a = blend(0.16, a, d_rod(p, (1.25, 1.92, 0), (1.58, 2.78, 0), 0.23, 0.155))
    a = blend(0.10, a, d_ball(p, (1.70, 2.92, 0), (0.27, 0.20, 0.17)), d_rod(p, (1.78, 2.86, 0), (2.10, 2.74, 0), 0.135, 0.13))
    a = blend(0.04, a, d_rod(q, (1.55, 3.04, 0.11), (1.46, 3.20, 0.16), 0.055, 0.03))
    return blend(0.06, a, d_rod(p, (-0.98, 2.05, 0), (-1.16, 1.45, 0), 0.06, 0.035))


@functools.lru_cache(None)
def _camel():
    return sdf(lambda p: _camel_d(p), (-1.35, 1.2, -.6), (2.4, 3.35, .6), 0.036, name="camel")


@functools.lru_cache(None)
def _rug(w=0.62, low=1.62, fat=0.055):
    def f(p):
        return np.maximum(np.maximum(_camel_d(p) - fat, np.abs(p[:, 0] + 0.05) - w), low - p[:, 1])
    return sdf(f, (-.8, 1.4, -.65), (.7, 3.1, .65), 0.032)


class Camel:
    """Wooden, jointed, unhurried. Faces +x."""

    def __init__(self, s, parent, rug, trim="#e9b84e"):
        self.root = s.node(parent=parent)
        self.body = self.root.node()
        w = wood("#d3a062", "#93622f", axis=0, rough=0.5, coat=0.25)
        s.add(_camel(), w, parent=self.body)
        s.add(_rug(), cloth(rug), parent=self.body)
        s.add(_rug(0.66, 1.56, 0.04), cloth(trim, coat=0.2), parent=self.body)
        for z in (-0.155, 0.155):
            s.add(sphere(0.045, 12), enamel("#17120f"), T(1.80, 2.98, z), self.body)
            for x in (-.45, -.18, .08, .35):
                s.add(sphere(0.06, 12, 1, 1.5, 1), cloth(trim), T(x, 1.50, 2.85 * z + 0.03 * np.sign(z)), self.body)
        red = cloth("#a52a2a")
        s.add(torus(0.165, 0.03, 28, 8), red, T(1.83, 2.84, 0) @ R("z", 78), self.body)
        s.add(torus(0.245, 0.04, 28, 8), red, T(1.33, 2.12, 0) @ R("z", -22), self.body)
        s.add(sphere(0.075, 14), brass(), T(1.55, 2.0, 0), self.body)
        self.legs = []
        up = join(tube([(0, 0.1, 0), (0, -0.35, 0), (0, -0.78, 0)], [0.21, 0.15, 0.095], 14), sphere(0.21, 16).at(T(0, 0.1, 0)))
        lo = join(sphere(0.12, 14), tube([(0, 0, 0), (0, -0.4, 0), (0, -0.78, 0)], [0.095, 0.07, 0.075], 12), sphere(0.15, 16, 1.1, .5, 1).at(T(.03, -0.80, 0)))
        for x, z in ((0.62, 0.23), (0.62, -0.23), (-0.66, 0.23), (-0.66, -0.23)):
            h = self.body.node(T(x, 1.65, z))
            s.add(up, w, parent=h)
            k = h.node(T(0, -0.78, 0))
            s.add(lo, w, parent=k)
            self.legs.append((h, k, x, z))

    def walk(self, ph):
        for h, k, x, z in self.legs:
            q = TAU * (ph + (0.5 if z > 0 else 0) + (0.12 if x > 0 else 0))
            a = 19 * math.sin(q)
            lift = max(0.0, math.cos(q))
            h.m = T(x, 1.65, z) @ R("z", a + 9 * lift)
            k.m = T(0, -0.78, 0) @ R("z", -26 * lift)
        self.body.m = T(0, 0.05 * abs(math.sin(TAU * ph)), 0) @ R("z", 1.8 * math.sin(TAU * ph * 2 + .6)) @ R("x", 1.5 * math.sin(TAU * ph))


def omega(r=1.0, t=0.30):
    """The letter as a shape: a horseshoe with feet, one unit in radius."""
    a = np.radians(np.linspace(-58, 238, 60))
    ring_ = LineString([(r * 0.96 * math.cos(x), 0.18 + r * math.sin(x)) for x in a]).buffer(t / 2 + .02, cap_style=2)
    y = 0.18 - r * math.sin(math.radians(58))
    x0 = r * 0.96 * math.cos(math.radians(58))
    feet = [Polygon([(sx * (x0 - .17), y - .06), (sx * (x0 - .17), y - .06 - t * .9), (sx * (x0 + .62), y - .06 - t * .9), (sx * (x0 + .74), y + .24), (sx * (x0 + .46), y + .24), (sx * (x0 + .42), y + .04), (sx * (x0 + .17), y + .06)]) for sx in (-1, 1)]
    return unary_union([ring_] + feet).buffer(0.05).buffer(-0.1).buffer(0.05).simplify(0.002)


class OmegaStar(Door):
    """The Omega Point's coming soon: three wise pegs follow a star shaped like a capital Omega."""
    n, span = 18, (140.35, 144.95)
    look = dict(ev=0.1)
    whip_in, whip_out = 0.5, 0.45
    opens, swing = -0.3, 0.7

    def set(self, s, n):
        def dusk(d, w, h, im):
            for y in range(h):
                f = y / h
                c = mix((6, 26, 44), (18, 86, 104), min(1, f * 1.7)) if f < 0.6 else mix((18, 86, 104), (196, 150, 96), ((f - .6) / .4) ** 1.4)
                d.line([(0, y), (w, y)], fill=(*[int(v) for v in c], 255))
            g = np.random.default_rng(5)
            for _ in range(520):
                x, y, r = g.uniform(0, w), h * .62 * g.random(), g.uniform(.8, 2.8)
                d.ellipse([x - r, y - r, x + r, y + r], fill=(240, 232, 205, int(g.uniform(60, 230))))
        s.print(art(34, 13, dusk, 36), 34, 13, T(0, 7.6, -13.2), n, base="#0f3a50", rough=0.9)
        sand = mat("#3f6fa6", 0.85, base2="#2a4f86", bump=0.012, kind=6, spec=0.35, sheen=0.25, scale=1.5)
        s.add(sheet(lambda U, V: (U, dune(U, V), V), 420, 300, (-17, 17), (0.2, -13)), sand, parent=n)
        self.star = n.node()
        gold = mat("#f3c65a", 0.25, 1.0, emit="#ffc255", glow=1.0, camera_only=True)
        self.om = s.add(extrude(omega(), 0.22, 0.05), gold, parent=self.star)
        ray = glow("#ffe2a0", 1.0, camera_only=True)
        burst = lambda a, b, k: unary_union([Polygon([(0, a), (k, k), (0, 0), (-k, k)]), Polygon([(0, -b), (k, -k), (0, 0), (-k, -k)]), Polygon([(a, 0), (k, k), (0, 0), (k, -k)]), Polygon([(-a, 0), (-k, k), (0, 0), (-k, -k)])]).buffer(0.004)
        self.rays = [s.add(extrude(burst(2.7, 4.6, .10), 0.03, 0.005), ray, T(0, .1, -.32), self.star),
                     s.add(extrude(burst(1.7, 1.7, .075), 0.03, 0.005), ray, T(0, .1, -.38) @ R("z", 45), self.star)]
        self.shine = s.bulb((0, 0, 1.4), 1.0, "#ffd48a", 0.6, self.star, hidden=True)
        self.camels, self.pegs = [], []
        gold_, _card = brass(rough=.16), paper("#e9b63f", coat=0.3)
        for i, (body, rug, skin, crown_c) in enumerate((("#8c2f3f", "#d8a13a", "#8d5a3a", "#f0d9a0"), ("#e7dcc2", "#8c2f3f", "#c98f62", "#e2604a"), (AMBER, "#1f6f70", "#e2b48a", "#f4c94c"))):
            c = Camel(s, n, rug, trim=("#7b2433", "#f0d9a0", "#e9b84e")[i])
            p = Peg(s, T(-0.08, 2.72, 0) @ R("y", 40), c.body, body=body, skin=skin, scale=0.60, beanie=False)
            s.add(crown(5 + i, 0.70, 0.66), paper(crown_c, coat=0.35), T(0, 1.0, -0.04) @ R("x", -7), p.head)
            s.add(torus(0.715, 0.03, 40, 8), paper("#c2352c" if i != 1 else "#2b6d6e"), T(0, 1.05, -0.04) @ R("x", -7), p.head)
            g = p.body.node(T(0.10, 1.42, 1.42) @ R("y", -36))
            if i == 0:  # gold
                s.add(extrude(Polygon([(-.95, -.3), (.95, -.3), (.78, .3), (-.78, .3)]), 0.62, 0.05), mat("#ffc23a", 0.24, 0.85, emit="#ffb52e", glow=0.22, camera_only=True), parent=g)
                s.add(extrude(rect(-.45, -.10, .45, .12), 0.03, 0.01), gold_, T(0, 0, .315), g)
            elif i == 1:  # a small bottle
                s.add(lathe(fillet([(0, -.8), (.46, -.8), (.50, .1), (.17, .45), (.17, .72), (.23, .76), (.23, .86), (0, .86)], [0, .1, .25, .1, .03, .03, .03, 0], 5), 40), mat("#c23a6a", 0.05, coat=1.0, coat_rough=0.02, emit="#ff4f8a", glow=0.35, wrap=0.4), parent=g)
                s.add(cyl(0.17, 0.32, 0.03, 0.2, 20), wood("#d9b184", "#a97c4f", coat=0), T(0, .80, 0), g)
                s.add(cyl(0.515, 0.55, 0.01, seg=40), paper("#f2e6cb"), T(0, -.62, 0), g)
                s.add(flat_star(.17, .07, 5, .05), paper("#c2352c"), T(0, -.35, .515), g)
            else:  # a stick of memory
                s.add(box(2.5, 0.82, 0.08, 0.02), enamel("#17784a"), parent=g)
                for k in range(8):
                    s.add(box(0.225, 0.42, 0.09, 0.02), mat("#14161a", 0.35, coat=.5), T(-1.03 + k * 0.295, 0.10, 0.06), g)
                s.cloud(box(0.055, 0.17, 0.095, 0.004, 1), gold_, [T(-1.17 + k * 0.09, -0.34, 0) for k in range(27) if k != 15], g)
            for q in (0, 1):
                reach(p, q, (0.10 + (-0.62, 0.62)[q], 1.18, 1.18 - (0.42, -0.42)[q] * -1 * 0.5))
            self.camels.append(c)
            self.pegs.append((p, g))
        # cactus with lights, because it is still December
        cac = n.node(T(7.45, float(dune(7.45, -3.3)) - .1, -3.3) @ S(.92))
        cg = mat("#2f7f5c", 0.6, base2="#215c44", kind=1, bump=.03)
        for pts, r in (([(0, 0, 0), (0, 1.4, 0), (0, 3.0, 0)], .40), ([(0, 1.2, 0), (-.75, 1.25, 0), (-.95, 1.6, 0), (-.95, 2.3, 0)], .24), ([(0, .9, 0), (.7, .95, 0), (.85, 1.3, 0), (.85, 1.8, 0)], .22)):
            q = smooth_path(pts, 24)
            s.add(join(tube(q, r, 20), sphere(r, 24).at(T(*q[-1]))), cg, parent=cac)
        a = np.linspace(0, 1, 30)
        self.strand = string_lights(s, [(0.45 * math.sin(k * 20), .35 + 2.5 * k, 0.45 * math.cos(k * 20)) for k in a], 14, 0.085, ("#ff6a4a", "#ffc04a", "#66d9a0", "#6cc4ff"), cac, 8, drop=0.02)
        s.add(flat_star(.36, .15, 5, .1), foil(), T(0, 3.62, 0), cac)
        # the marquee
        self.sign = n.node()
        W_, H_ = 11.4, 2.35
        board = rect(-W_ / 2 + .35, .35, W_ / 2 - .35, H_ - .05).buffer(.35).union(Point(0, H_ - .7).buffer(1.55, 48).intersection(rect(-9, H_ - .4, 9, 9)))
        s.add(extrude(board, 0.5, 0.08), paint("#a32a25", wear=.35), parent=self.sign)
        s.add(extrude(board.buffer(.09).difference(board.buffer(-.10)), 0.62, 0.05), brass(), parent=self.sign)
        s.add(extrude(rect(-W_ / 2 + .62, .38, W_ / 2 - .62, H_ - .36).buffer(.12), 0.08, 0.03), mat("#1b0f12", 0.8), T(0, 0, .25), self.sign)
        s.add(extrude(affinity.scale(omega(), .36, .36, origin=(0, 0)), .1, .03), foil(), T(0, H_ + .12, .29), self.sign)
        edge = LineString(board.buffer(-.20).exterior.coords)
        N = 56
        self.chase = []
        for i in range(N):
            q = edge.interpolate(i / N, normalized=True)
            s.add(cyl(.12, .06, .01, seg=16), brass(), T(q.x, q.y, .25) @ R("x", 90), self.sign)
            self.chase.append(s.add(sphere(.098, 14), glow("#ffcf7a", 7, base="#6b4a20", camera_only=True), T(q.x, q.y, .34), self.sign))
        for x in (-4.6, 4.6):
            s.add(box(.35, 5, .3, .05), wood("#7a5232", "#4a2f1a", axis=1), T(x, -2.2, -.1), self.sign)
        self.lamp = s.bulb((0, 1.4, 2.0), 0.6, "#ffcf8a", 0.3, self.sign, hidden=True)
        w = L(18)
        self.caps = [Caption(s, w[:3], (0, 0.0, -0.75), 1.95, 14.2, "pop", leave=143.1, parent=n, ground=lambda x: np.max([dune(x, z) for z in (-.9, -.75, -.6, -.4)], 0))]
        self.caps.append(Caption(s, w[3:], (0, 0.62, 0.52), 1.85, 9.6, "pop", parent=self.sign))
        s.panel((-6.5, 8.6, 1.5), (0, 3, -5), 5, 3, 2.3, "#9cc6ff", n)
        s.panel((7.2, 8.0, 2.0), (0, 3, -5), 3, 3, 1.5, "#ffd2a0", n)
        s.panel((0, 13.5, -10.5), (0, 5, -13), 16, 2, 2.0, "#bfe0ff", n)

    def play(self, s, b):
        t = twos(b)
        for i, (c, (p, g)) in enumerate(zip(self.camels, self.pegs)):
            x = -5.0 + 4.95 * i + 0.62 * (t - 142.9)
            z = -5.2 + 0.35 * math.sin(x * 0.33 + 0.6)
            c.root.m = T(x, float(dune(x, z)) - 0.03, z) @ S(1.17)
            c.walk(t / 2 + 0.31 * i)
            up = ramp(t, 141.0, 141.6) + ramp(t, 143.6, 144.1)
            p.head.m = T(0, 2.45, 0) @ R("y", -6 + 26 * up + 4 * math.sin(t * 3 + i)) @ R("x", -7 * up - 3 + 3 * math.sin(t * TAU / 2 + i))
        k = keys(b, (140.3, 0.7), (140.8, 1.0, lambda x: back(x, 2)), (142.0, 1.15), (142.9, 1.4), (143.9, 2.6, lambda x: into(x, 1.6)), (144.25, 3.75, lambda x: out(x, 2)), (145.0, 3.95))
        u = ramp(k, 1.0, 3.75)
        self.star.m = T(mix(8.7, 0.3, smooth(u ** .7)), mix(9.1, 6.95, smooth(u ** .7)), -12.2) @ R("z", 3 * math.sin(t * 2) * (1 - u)) @ S(k, k, 1.2)
        self.shine.p = (0, 0, 1.3)
        self.om.emit = 1.15 + 0.5 * u
        for r, q in zip(self.rays, (2.2, 1.5)):
            r.emit = q * (1 + 0.12 * math.sin(b * 5))
        self.shine.power = (1.3 + 15 * u) / (k * k * 1.2) ** (2 / 3)
        rise = back(ramp(t, 142.58, 143.0), 1.5)
        self.sign.m = T(0, -4.6 * (1 - rise), -1.75)
        self.sign.show = t > 142.55
        self.lamp.power = 0.6 * rise
        for i, q in enumerate(self.chase):
            ph = (i / 4 - b * 1.0) % 1.0
            q.emit = 0.16 + 0.95 * smooth(1 - abs(ph - 0.5) * 2.6)
        for i, q in enumerate(self.strand):
            q.emit = 0.6 + 0.4 * math.sin(b * 2.5 + i * 1.7)
        for c in self.caps:
            c.frame(b)
        z = smooth(ramp(b, 142.3, 144.4))
        return dict(pos=mix((0.7, 4.5, 20.4), (0, 4.4, 20.0), z), target=mix((0.35, 4.35, -3), (0, 4.35, -3), z), fov=25.5, focus=mix((0, 4.5, -4.6), (0, 3, -3.2), z), aperture=0.10)


# ---------------------------------------------------------------- 19

@functools.lru_cache(None)
def _pan():
    p = lathe(fillet([(0, 0), (.80, 0), (.94, .30), (.87, .30), (.75, .07), (0, .07)], [0, .05, .03, .03, .05, 0], 4), 44)
    return join(p, box(.20, .07, .62, .03).at(T(0, .25, 1.18)), torus(.10, .04, 20, 8).at(T(0, .25, 1.53)))


@functools.lru_cache(None)
def _cake(r=0.72, h=0.17):
    """A pancake, centered: pale fluffy edge, and the two browned faces as a second mesh."""
    a = np.linspace(-math.pi / 2, math.pi / 2, 9)
    side = [(r - h * .5 + h * .5 * math.cos(x), h * .5 * math.sin(x)) for x in a]
    body = lathe([(0, -h / 2)] + side + [(0, h / 2)], 40, wear=False)
    th = np.arctan2(body.v[:, 2], body.v[:, 0])
    k = 1 + 0.025 * np.sin(3 * th + 1) + 0.015 * np.sin(5 * th)
    body.v[:, 0] *= k
    body.v[:, 2] *= k
    f = lathe([(0, 0), (r * .5, .004), (r * .84, 0), (r * .885, -.018)], 40, wear=False)
    f.v[:, 0] *= 1 + 0.02 * np.sin(3 * np.arctan2(f.v[:, 2], f.v[:, 0]) + 1)
    f = Mesh(f.v, np.abs(f.n) * (1, 1, 1) * np.array([0, 1, 0]) + f.n * (1, 0, 1), f.f)
    return body, join(f.at(T(0, h / 2 + .004, 0)), f.at(T(0, -h / 2 - .004, 0) @ R("x", 180)))


@functools.lru_cache(None)
def _drum(r, w):
    return sheet(lambda U, V: (U, r * np.sin(V * TAU), r * np.cos(V * TAU)), 2, 100, (-w / 2, w / 2), (0, 1))


@functools.lru_cache(None)
def _toque():
    """A chef's hat: a band and a pleated cloud."""
    a = np.linspace(0, 1, 26)
    top = [(1.02 + 0.52 * math.sin(math.pi * min(1, x * 1.25) * .72) if x < .75 else 1.42 * math.cos((x - .75) / .25 * math.pi / 2) ** .7 + 0.0, 0.85 + 1.25 * x ** .85 + .12 * math.sin(x * 3)) for x in a]
    top[-1] = (0.0, top[-1][1])
    m = lathe([(0.98, 0.8)] + top, 120, 70, wear=False)
    th = np.arctan2(m.v[:, 2], m.v[:, 0])
    k = 1 + 0.045 * np.cos(16 * th) * np.clip((m.v[:, 1] - .8) * 3, 0, 1) + 0.03 * np.sin(3 * th + 1) * np.clip(m.v[:, 1] - 1.2, 0, 1)
    m.v[:, 0] *= k
    m.v[:, 2] *= k
    d = np.stack([np.cos(th), 0 * th, np.sin(th)], 1)
    s = np.stack([-np.sin(th), 0 * th, np.cos(th)], 1)
    n = m.n + (s * (0.7 * np.sin(16 * th) * np.clip((m.v[:, 1] - .8) * 3, 0, 1))[:, None]) + 0 * d
    m.n = (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32)
    return m, lathe(fillet([(.96, 0), (1.06, 0), (1.06, .86), (.96, .86)], .03, 3), 72)


def poses(x, y, z, a, sy=1.0, k=1.0):
    """Many matrices at once: at (x, y, z), turned by a degrees about x, squashed by sy."""
    a = np.radians(np.asarray(a, float))
    m = np.zeros((len(x), 4, 4))
    c, s = np.cos(a), np.sin(a)
    m[:, 0, 0], m[:, 3, 3] = k, 1
    m[:, 1, 1], m[:, 1, 2], m[:, 2, 1], m[:, 2, 2] = c * sy * k, -s * k, s * sy * k, c * k
    m[:, 0, 3], m[:, 1, 3], m[:, 2, 3] = x, y, z
    return m


class Flops(Door):
    """One E thirty flops a second: pancakes flop in little pans, on every beat, forever."""
    n, span = 19, (144.95, 152.8)
    look = dict(ev=0.05)
    slices = 7
    whip_in = 0.45
    opens, swing = -0.35, 0.6
    TOP = 2.42

    def grade(self, b):
        return dict(ev=0.05 + 1.1 * (1 - smooth(ramp(b, 145.0, 145.28))))  # the corner we fly past is a dark one

    def set(self, s, n):
        teal, chrome = enamel("#1c5a58"), steel(rough=0.14, wear=0.1)
        # floor, near and far
        s.add(box(150, .3, 140, .02), checks("#e9e2cf", "#2b6f6b", 64, 64, coat=0.5), T(0, -.15, -64), n)
        # the first range
        def rng(w, d, x, z, knobs=True):
            q = n.node(T(x, 0, z))
            s.add(box(w, self.TOP - .22, d, .08), teal, T(0, self.TOP / 2 - .1, -d / 2), q)
            s.add(box(w + .16, .16, d + .16, .05), chrome, T(0, self.TOP - .12, -d / 2), q)
            if knobs:
                for i in range(int(w / 1.05)):
                    k = (i - (int(w / 1.05) - 1) / 2) * 1.05
                    s.add(join(cyl(.15, .14, .03, seg=24), box(.05, .08, .24, .015).at(T(0, .15, 0))), paint(CREAM, wear=.3), T(k, self.TOP - .5, .0) @ R("x", 90), q)
                s.add(tube([(-w / 2 + .5, self.TOP - .95, .22), (w / 2 - .5, self.TOP - .95, .22)], .06, 10), chrome, parent=q)
            return q
        rng(10.4, 3.9, 0, -1.95)
        xs = np.array([-3.3, -1.1, 1.1, 3.3])
        front = [(x, z) for z in (-2.95, -4.75) for x in xs]
        # and all the others
        rows, strips = [], 25
        for k in range(strips):
            z0 = -7.6 - 4.3 * k
            half = 9.4 * (21 - z0) / 21
            y = self.rise(z0 - 1.75)
            s.add(box(2 * half, self.TOP + 1.9, 3.5, .06), teal, T(0, y + self.TOP / 2 - 1.05, z0 - 1.75), n)
            s.add(box(2 * half, .1, 3.66, .04), chrome, T(0, y + self.TOP - .08, z0 - 1.75), n)
            for j in (0, 1):
                z = z0 - .85 - 1.8 * j
                c = int(half / 2.1)
                rows += [(2.1 * (i + .5 * ((2 * k + j) % 2)), z, y) for i in range(-c, c + 1)]
        g = np.random.default_rng(19)
        P = np.array([(*p, 0) for p in front] + rows, float)
        self.nf = len(front)
        self.x, self.z, self.y = P.T
        far = np.arange(len(P)) >= self.nf
        self.off = np.where(far, 0.125 * np.round((-self.z - 7) / 1.8 + 0.35 * np.abs(self.x) / 2.1), 0.0)
        self.hgt = np.where(far, g.uniform(1.45, 1.9, len(P)), g.uniform(1.45, 1.95, len(P)))
        turn = np.array([R("y", a) for a in np.where(g.random(len(P)) < .5, 42, -42) + g.uniform(-5, 5, len(P))])
        self.turn = turn
        self.pans = s.cloud(_pan(), mat("#24262a", 0.42, .55, base2="#3a3c40", coat=.35, coat_rough=.25), np.repeat(np.eye(4)[None], len(P), 0), n)
        body, face = _cake()
        v = g.uniform(.88, 1.1, len(P))
        self.cakes = [s.cloud(body, mat("#f0cb82", 0.75, wrap=.3, bump=.02, kind=6, base2="#e3b260"), np.repeat(HIDE[None], len(P), 0), n),
                      s.cloud(face, mat("#c9772b", 0.5, base2="#e2a04a", bump=.015, kind=6, coat=.35, coat_rough=.25, scale=1.6), np.repeat(HIDE[None], len(P), 0), n, np.stack([v, v, v], 1))]
        self.butter = s.cloud(box(.27, .10, .25, .03), wax("#ffe27a"), np.repeat(HIDE[None], len(P), 0), n)
        fl, gr = [], []
        for x, z in front:
            for a in np.arange(0, 360, 24):
                fl.append(T(x, self.TOP - .02, z) @ R("y", a) @ T(.55, 0, 0) @ R("z", -22))
            for a in (0, 60, 120):
                gr.append(T(x, self.TOP + .1, z) @ R("y", a))
        s.cloud(cyl(.045, .2, .01, .005, 8), glow("#3d9dff", 5, camera_only=True), fl, n)
        s.cloud(box(1.9, .06, .07, .02), iron(), gr, n)
        # ---- the wall, which is only a flat on ropes
        self.flat = n.node()
        w = self.flat
        s.add(box(29, 12, .3, .02), plaster("#8f9c93", "#7d8a82"), T(0, 5.6, -6.75), w)
        ms, tint = [], []
        for i in range(30):
            for j in range(12):
                y = .5 + j * .94
                ms.append(T((i - 14.5) * .94, y, -6.55) @ R("x", g.normal() * .6) @ R("y", g.normal() * .6))
                c = "#e9e4d2"
                if j in (4,):
                    c = "#b5302a" if i % 2 else "#f2ead6"
                if j in (3, 5):
                    c = "#2f7f7a"
                k = g.uniform(.93, 1.03)
                tint.append(np.array(rgb(c)) * k)
        s.cloud(box(.90, .90, .14, .04), mat("#ffffff", 0.16, coat=1.0, coat_rough=.04), ms, w, np.array(tint))
        for x in (-11, 11):
            s.add(cyl(.05, 20, 0), cloth("#cbb98f"), T(x, 11, -6.5), w)
        self.counter(s, w.node(T(0.1, 6.95, -6.4)))
        # left: ladles on a rail. right: the orders
        for x0, x1 in ((-8.6, -4.6),):
            s.add(tube([(x0, 8.0, -6.1), (x1, 8.0, -6.1)], .05, 8), chrome, parent=w)
        for x, kind in ((-8.0, 0), (-7.1, 1), (-5.0, 2)):
            q = w.node(T(x, 7.95, -6.05))
            s.add(cyl(.045, 1.5, .01, seg=10), chrome, T(0, -1.5, 0), q)
            if kind == 0:
                s.add(sphere(.34, 24, 1, .8, 1), chrome, T(0, -1.65, .1), q)
            elif kind == 1:
                s.add(box(.55, .8, .05, .02), chrome, T(0, -1.85, 0), q)
            else:
                s.add(join([torus(.26, .02, 30, 6).at(T(0, -1.8, 0) @ R("y", a) @ R("x", 90) @ S(1, 1, 1.5)) for a in (0, 45, 90, 135)]), chrome, parent=q)
        s.add(tube([(4.6, 8.15, -6.1), (9.0, 8.15, -6.1)], .07, 8), chrome, parent=w)
        def order(txt, big):
            def f(d, W_, H_, im):
                d.rectangle([0, 0, W_, H_], fill=(250, 246, 232, 255))
                d.text((W_ / 2, H_ * .20), "ORDER", font=pil_font(H_ * .10), fill=(150, 40, 35, 255), anchor="mm")
                d.text((W_ / 2, H_ * .48), txt, font=pil_font(H_ * big, "CaveatBrush-Regular.ttf"), fill=(30, 34, 60, 255), anchor="mm")
                for k in range(3):
                    d.line([(W_ * .15, H_ * (.72 + .08 * k)), (W_ * (.85 - .15 * k), H_ * (.72 + .08 * k))], fill=(120, 120, 130, 255), width=5)
            return f
        for i, (txt, big) in enumerate((("x 2", .3), ("x 1E30", .26), ("more", .3), ("x 4", .3))):
            s.print(art(1.0, 1.5, order(txt, big), 110), 1.0, 1.5, T(5.1 + i * 1.08, 7.4 - .05 * (i % 2), -6.0) @ R("z", (-3, 2, 4, -2)[i]), w)
        # chef
        self.nut = Nutcracker(s, T(-6.75, 0, -3.5) @ R("y", 24), n, 0.72, base=False)
        self.nut.hat.show = False
        hat = self.nut.neck.node(T(0, 2.30, -0.02) @ R("x", -4))
        puff, band = _toque()
        white = cloth("#f7f4ec", wrap=.2)
        s.add(puff, white, parent=hat)
        s.add(band, white, parent=hat)
        s.add(extrude(blob([(-.72, 1.1), (.72, 1.1), (1.0, .1), (.95, -1.0), (0, -1.15), (-.95, -1.0), (-1.0, .1)]), .06, .02), white, T(0, 2.75, 1.30) @ R("x", -3), self.nut.body)
        s.add(torus(1.12, .05, 50, 8), white, T(0, 2.98, 0), self.nut.body)
        sp = self.nut.arms[1].node(T(0, -2.3, .1) @ R("x", 155))
        s.add(join(cyl(.07, 2.0, .02, seg=12), box(.62, .95, .05, .02).at(T(0, 2.35, .0))), chrome, parent=sp)
        s.add(cyl(.12, .8, .04, seg=14), paint(RED, wear=.4), T(0, -.3, 0), sp)
        # the customer
        self.peg = Peg(s, T(6.98, 0, -2.65) @ R("y", -30), n, scale=1.12)
        self.plate = self.peg.body.node(T(0, 1.62, 1.42) @ R("x", 14))
        s.add(lathe(fillet([(0, 0), (.45, 0), (.95, .16), (.97, .20), (.46, .07), (0, .07)], .03, 4), 56), ceramic(), parent=self.plate)
        s.add(torus(.80, .018, 56, 6), enamel(RED), T(0, .16, 0), self.plate)
        # what everybody else already got
        q = n.node(T(-4.72, self.TOP - .04, -3.0))
        s.add(lathe(fillet([(0, 0), (.45, 0), (.92, .14), (.94, .18), (.46, .06), (0, .06)], .03, 4), 56), ceramic("#cfe6df"), parent=q)
        for i in range(6):
            m = T(.05 * math.sin(i * 2.1), .17 + i * .17, .05 * math.cos(i * 1.7)) @ R("y", 50 * i) @ R("z", 1.5 * math.sin(i))
            for c, it in zip((body, face), self.cakes):
                self_m = s.mats[it.mat]
                s.add(c, self_m, m, q)
        syrup = mat("#6b2606", 0.06, coat=1.0, coat_rough=.02, base2="#a84a10", emit="#c65a12", glow=.05)
        s.add(extrude(blob([(-.5, .1), (-.2, .48), (.25, .42), (.55, .1), (.42, -.38), (0, -.52), (-.42, -.35)]), .06, .028), syrup, T(0, 1.13, 0) @ R("x", -90), q)
        for a, l in ((20, .75), (75, .45), (118, .95), (160, .5), (215, .6), (300, .7), (345, .4)):
            c, sn = math.cos(math.radians(a)), math.sin(math.radians(a))
            pts = smooth_path([(.45 * c, 1.135, .45 * sn), (.68 * c, 1.12, .68 * sn), (.77 * c, 1.0, .77 * sn), (.775 * c, 1.0 - l * .5, .775 * sn), (.77 * c, 1.0 - l, .77 * sn)], 24)
            s.add(tube(pts, np.linspace(.07, .055, 24), 10, flat=.7), syrup, parent=q)
            s.add(sphere(.075, 14, 1, 1.2, 1), syrup, T(*pts[-1]), q)
        s.add(box(.36, .16, .34, .04), wax("#ffe27a"), T(.03, 1.23, .02) @ R("y", 25), q)
        # syrup jug
        j = n.node(T(4.62, self.TOP - .04, -3.3))
        s.add(lathe(fillet([(0, 0), (.48, 0), (.56, .5), (.30, 1.05), (.30, 1.25), (0, 1.25)], [0, .1, .3, .2, .03, 0], 6), 44), syrup, parent=j)
        s.add(cyl(.33, .26, .05, .2, 28), chrome, T(0, 1.24, 0), j)
        s.add(tube(smooth_path([(.28, 1.15, 0), (.62, 1.05, 0), (.72, .7, 0), (.52, .42, 0)], 20), .055, 10), chrome, parent=j)
        s.print(art(.62, .4, lambda d, W_, H_, im: (d.rounded_rectangle([0, 0, W_, H_], H_ * .2, fill=(246, 234, 208, 255)), d.text((W_ / 2, H_ / 2), "SYRUP", font=pil_font(H_ * .42), fill=(140, 40, 30, 255), anchor="mm")), 140), .62, .4, T(0, .42, .575), j)
        # steam, made of cotton
        a = np.linspace(0, 1, 40)
        curl = tube(np.stack([.17 * np.sin(a * 9.5) * (.35 + a), 1.35 * a, .06 * np.cos(a * 9.5)], 1), .012 + .062 * np.sin(np.pi * a) ** .8, 10)
        self.puffs = [(s.cloud(curl, felt("#ffffff", wrap=.5, emit="#ffffff", glow=.12, camera_only=True), np.repeat(HIDE[None], 26, 0), n))]
        self.ph = g.random((26, 3))
        # hall: lamps, far wall
        s.add(quad(240, 60), mat("#f2e2bf", .9, emit="#ffe9c4", glow=.42, camera_only=True), T(0, 30, -118), n)
        self.hall = s.panel((0, 42, -22), (0, 4, -66), 110, 50, 0.0, "#ffe8cc", n)
        self.near = s.bulb((0, 15, -11), 0.0, "#ffe2bd", 1.0, n, hidden=True)
        self.key = s.panel((-5.5, 8.75, 1.6), (0, 2.6, -4), 6, 3, 3.6, "#ffd9a6", n)
        s.panel((7.6, 7.6, 1.2), (2, 3, -5), 2.5, 3.5, 1.5, "#b8dcff", n)
        self.pic = s.bulb((0.1, 8.9, -4.7), 0.9, "#ffdca8", 0.35, w, hidden=True)
        c = L(19)
        self.caps = [Caption(s, c[:3], (0, 0, -0.75), 2.05, 13.6, "pop", leave=147.05, parent=n, lead=0.14),
                     Caption(s, c[3:], (0, 0, -0.75), 2.0, 13.6, "flip", parent=n)]

    @staticmethod
    def rise(z):
        """The far ranges climb like seats in a theater, so that every one of them can be seen."""
        u = max(0.0, -z - 7.6)
        return 0.040 * u + 0.00085 * u * u

    def counter(self, s, q):
        gold = brass(rough=.2)
        W_, H_ = 6.5, 3.05
        r = 1.6
        wins = [rect(-2.93 + i * 1.5 + .06, -.02, -2.93 + i * 1.5 + 1.30, 1.28) for i in range(4)]
        small = [rect(1.0 + i * .66 + .03, -1.16, 1.0 + i * .66 + .53, -.50) for i in range(3)]
        case = rect(-W_ / 2, -H_ / 2, W_ / 2, H_ / 2).buffer(.22)
        s.add(extrude(case.difference(unary_union(wins + small)), .3, .035), gold, T(0, 0, .75), q)
        s.add(extrude(case.difference(case.buffer(-.16)), .9, .04), paint("#3a1f16", wear=.4), T(0, 0, .3), q)
        for x in (-W_ / 2 + .02, W_ / 2 - .02):
            for y in (-H_ / 2 + .02, H_ / 2 - .02):
                s.add(sphere(.09, 16), gold, T(x, y, .92), q)
        def strip(chars):
            def f(d, w, h, im):
                d.rectangle([0, 0, w, h], fill=(247, 240, 222, 255))
                for k, c in enumerate(chars):
                    y = h * (1 - (k + .5) / 10)
                    d.text((w / 2, y), c, font=pil_font(h * .096), fill=(178, 34, 30, 255) if c == "E" else (24, 22, 26, 255), anchor="mm")
                    d.line([(0, y - h / 20), (w, y - h / 20)], fill=(190, 178, 150, 255), width=6)
            im = art(1.3, r * TAU, f, 50)
            return s.printed(im.transpose(Image.FLIP_TOP_BOTTOM), rough=.5, coat=.4)
        num, abc = strip("0123456789"), strip("ABCDEFGHIJ")
        self.drums = []
        for i in range(4):
            d = q.node(T(-2.93 + i * 1.5 + .68, .63, .50 - r))
            s.add(_drum(r, 1.42), abc if i == 1 else num, parent=d)
            self.drums.append(d)
        self.minis = []
        for i in range(3):
            d = q.node(T(1.28 + i * .66, -.83, .60 - r * .5))
            it = d.node()
            s.add(_drum(r, 1.42), num, S(.42, .5, .5), it)
            self.minis.append(it)
        s.add(font().solid("FLOPS", 1.12, .12, .03), enamel("#a52521"), T(-1.18, -1.2, .93), q)
        s.add(tube([(W_ / 2 + .2, -.2, .3), (W_ / 2 + .75, -.2, .3)], .08, 10), gold, parent=q)
        self.crank = q.node(T(W_ / 2 + .78, -.2, .3))
        s.add(join(box(.12, 1.1, .16, .04).at(T(0, .5, 0)), cyl(.07, .45, .02, seg=12).at(T(0, 1.0, 0) @ R("z", -90))), gold, parent=self.crank)
        s.add(sphere(.17, 18), enamel(RED), T(.5, 1.0, 0), self.crank)

    def play(self, s, b):
        t = twos(b)
        n, nf = len(self.x), self.nf
        ph = b - self.off
        i, f = np.floor(ph), ph - np.floor(ph)
        u = np.clip((f - .30) / .70, 0, 1)
        air = u > 0
        arc = 4 * u * (1 - u)
        wob = np.exp(-9 * f) * (~air)
        y0 = self.TOP + .14 + self.y
        kick = np.exp(-((f - .27) / .07) ** 2)
        py = y0 + .16 * kick - .06 * np.exp(-14 * f)
        pm = np.einsum("nij,njk->nik", poses(self.x, py, self.z, -6 * kick), self.turn)
        self.pans.m = pm
        cy = y0 + .18 + self.hgt * arc + .16 * kick * (~air)
        ang = 180 * (i + np.where(air, u * u * (3 - 2 * u) * .35 + u * .65, 0)) + 9 * wob * np.cos(42 * f)
        cm = poses(self.x, cy, self.z, ang, np.where(air, 1, 1 - .35 * wob))
        for c in self.cakes:
            c.m = cm
        bu = np.clip((f - .27) / .73, 0, 1)
        butter = poses(self.x, y0 + .30 + self.hgt * 1.38 * 4 * bu * (1 - bu) + .02, self.z, 360 * bu * (bu < 1))
        butter[nf:][np.arange(n - nf) % 3 > 0] = HIDE
        self.butter.m = butter
        # counter: every drum clicks home on its own syllable
        def click(hit, digit, turns):
            v = ramp(b, hit - 1.0, hit)
            return digit - turns * 10 * (1 - v) ** 1.6 + (.22 * math.exp(-7 * (b - hit)) * math.sin(22 * (b - hit)) if b > hit else 0)
        for d, k in zip(self.drums, (click(145, 1, .3), click(145.5, 4, .6), click(146, 3, .9), click(146.5, 0, 1.3))):
            d.m = T(*d.m[:3, 3]) @ R("x", 36 * (k + .5))
        for j, d in enumerate(self.minis):
            d.m = R("x", -36 * (b * (1.3, 3.7, 9.0)[j]))
        self.crank.m = T(*self.crank.m[:3, 3]) @ R("x", -b * 180)
        # people
        fb = t - math.floor(t)
        look = 4 * clamp((fb - .3) / .7) * (1 - clamp((fb - .3) / .7))
        self.peg.pose(head=(-14 + 5 * math.sin(t * .8), 2 - 24 * look, 3 * math.sin(t * math.pi)), hop=.10 * look, at=self.peg.place)
        for k in (0, 1):
            reach(self.peg, k, ((-.72, .72)[k], 1.62, 1.12))
        self.nut.pose(jaw=.15 + .55 * (fb < .3), head=(14 + 8 * math.sin(t * math.pi / 2), 5 - 7 * look, 0), arms=((16, 34), (10, 142 + 24 * look)), spark=.25, lean=(1.5 * math.sin(t * math.pi), 0))
        # cotton steam
        ms = []
        for a, c, d in self.ph:
            v = (t * .28 + a) % 1
            k = int(c * 8) % nf
            ms.append(T(self.x[k] + .5 * math.sin(v * 5 + d * 9), self.TOP + .6 + 1.5 * v, self.z[k] - .5 + .3 * math.cos(v * 4 + d * 7)) @ R("y", 50 * math.sin(v * 5 + d * 9)) @ S(.02 + .85 * math.sin(math.pi * v) ** .7, .02 + (.7 + .5 * v) * math.sin(math.pi * v) ** .7, .02 + .85 * math.sin(math.pi * v) ** .7))
        self.puffs[0].m = np.array(ms)
        # the wall was only ever a flat
        up = ramp(b, 149.42, 150.55)
        self.flat.m = T(0, 13.5 * (up * up * (3 - 2 * up)) - .22 * math.sin(math.pi * ramp(b, 149.2, 149.45)), 0)
        self.flat.show = up < 1
        on = smooth(ramp(b, 149.3, 150.6))
        self.hall.power, self.near.power = 230 * on, 5 * on
        s.fog = (.0022 * on,) * 3
        for c in self.caps:
            c.frame(b)
        z = smooth(ramp(b, 149.3, 151.6))
        e = smooth(ramp(b, 145.2, 149.3))
        a = mix((0.0, 5.4, 19.2), (0.0, 5.1, 18.6), e), mix((0, 4.2, -3), (0, 4.08, -3), e)
        return dict(pos=mix(a[0], (0, 8.3, 19.3), z), target=mix(a[1], (0, 4.4, -1), z), fov=25.5 + 0.5 * z, focus=mix((0, 3, -3.6), (0, 3, -5), z), aperture=mix(0.12, 0.05, z))


# ---------------------------------------------------------------- 20

@functools.lru_cache(None)
def _helmet():
    a = np.linspace(0, math.pi / 2, 14)
    dome = lathe([(.80, .02)] + [(.80 * math.cos(x) ** .85, .06 + .66 * math.sin(x)) for x in a], 56, 60)
    brim = lathe(fillet([(.76, -.02), (.98, -.05), (1.0, .02), (.76, .08)], .03, 3), 56).at(S(1, 1, 1.14))
    ridge = [tube(smooth_path([(x, .30, -.72), (x, .66, -.42), (x, .765, 0), (x, .66, .42), (x, .30, .72)], 24), .05, 8) for x in (-.2, 0, .2)]
    return join(dome, brim, *ridge)


def nut_shape(k=1.0, grow=0.16, seed=3):
    """The outline of a nutcracker who did not use the door."""
    p = unary_union([rect(-1.02, 0, 1.02, 2.1), Polygon([(-1.28, 1.7), (1.28, 1.7), (1.0, 3.1), (1.35, 4.7), (-1.35, 4.7), (-1.0, 3.1)]),
                     LineString([(-1.5, 4.3), (-1.98, 2.3)]).buffer(.40), LineString([(1.5, 4.3), (1.98, 2.3)]).buffer(.40),
                     rect(-1.0, 4.5, 1.0, 7.1), rect(-1.3, 6.95, 1.3, 7.25), Polygon([(-1.05, 7.1), (1.05, 7.1), (1.18, 9.1), (-1.18, 9.1)]), Point(0, 9.3).buffer(.45)]).buffer(grow)
    q = np.array(affinity.scale(p, k, k, origin=(0, 0)).segmentize(.09).exterior.coords)[:-1]
    g = np.random.default_rng(seed)
    r = np.convolve(np.tile(g.normal(size=len(q)), 3), [.3, .4, .3], "same")[len(q):2 * len(q)] * .055
    c = q - np.roll(q, 1, 0)
    n = np.stack([c[:, 1], -c[:, 0]], 1) / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
    q = q + n * r[:, None]
    q[:, 1] = np.maximum(q[:, 1], -.2)
    p = Polygon(q).buffer(.05).buffer(-.1).buffer(.05).simplify(.02)
    return max(getattr(p, "geoms", [p]), key=lambda a: a.area)


class SafeEnough(Door):
    """That was safe enough, we reckoned: a superb vault door, standing in a gingerbread wall."""
    n, span = 20, (152.8, 162.0)
    look = dict(ev=0.12)
    HOLE = 13.6
    STOOL, STAMP = 1.12, .88  # height of the one, scale of the other

    def set(self, s, n):
        w = self.world = n.node()
        s.add(box(46, .3, 14, .02), checks("#6a6f74", "#43484d", 42, 13, coat=.6, rough=.35), T(8, -.15, -6.8), w)
        st, dk, gold = steel(rough=.2, wear=.25), metal("#7d838a", .32, tarnish="#4b4f55"), brass(rough=.18)
        # ---- the vault
        plate = rect(-12, -.2, 9.9, 11).difference(Point(-.6, 4.75).buffer(4.42, 64))
        s.add(extrude(plate, .8, .1), dk, T(0, 0, -4.7), w)
        s.cloud(sphere(.13, 14, 1, 1, .6), gold, [T(x, y, -4.29) for y in (.55, 10.0) for x in np.arange(-8.7, 9.6, 1.13)] + [T(9.35, y, -4.29) for y in np.arange(1.6, 9.5, 1.05)] + [T(-8.0, y, -4.29) for y in np.arange(1.6, 9.5, 1.05)], w)
        s.add(torus(4.42, .16, 120, 16), gold, T(-.6, 4.75, -4.3) @ R("x", 90), w)
        self.vault = w.node(T(-.6, 4.75, -4.75))
        v = self.vault
        disc = lathe(fillet([(0, 0), (4.22, 0), (4.22, .62), (3.72, .84), (3.55, .84), (3.45, .70), (2.15, .70), (2.05, .86), (0, .86)], [0, .05, .08, .06, .05, .05, .05, .06, 0], 5), 140)
        s.add(disc, st, R("x", 90), v)
        for r in (3.63, 2.10):
            s.add(torus(r, .055, 110, 10), gold, T(0, 0, .86) @ R("x", 90), v)
        s.cloud(sphere(.115, 16, 1, 1, .7), gold, [R("z", 15 * i) @ T(3.95, 0, .74) for i in range(24)], v)
        self.bolts = []
        for i in range(10):
            q = v.node(R("z", 36 * i + 18))
            s.add(box(.52, .62, .42, .06), gold, T(2.62, 0, .84), q)
            k = q.node()
            s.add(join(cyl(.19, 1.25, .05, seg=24).at(R("z", -90)), torus(.19, .035, 24, 8).at(T(1.06, 0, 0) @ R("z", 90))), steel(rough=.1, wear=.05), T(2.35, 0, .90), k)
            self.bolts.append(k)
        self.wheel = v.node(T(0, 0, 1.0))
        s.add(torus(1.42, .115, 80, 14), gold, T(0, 0, .55) @ R("x", 90), self.wheel)
        s.add(lathe(fillet([(0, 0), (.62, 0), (.55, .3), (.34, .45), (.34, .72), (.2, .82), (0, .82)], .06, 5), 44), gold, R("x", 90), self.wheel)
        for i in range(5):
            m = R("z", 72 * i)
            s.add(cyl(.075, 1.98, .02, .06, 16), steel(rough=.1, wear=0), m @ T(0, 0, .55), self.wheel)
            s.add(sphere(.19, 24), enamel("#a3201e"), m @ T(0, 2.02, .55), self.wheel)
        for y in (2.5, 7.0):  # hinges
            s.add(cyl(.42, 1.7, .08), gold, T(-5.35, y - .85, -4.0), w)
            s.add(box(1.7, .8, .3, .06), gold, T(-4.7, y, -4.0), w)
        s.add(cyl(.34, .16, .04, seg=30), dk, T(-7.0, 8.2, -4.3) @ R("x", 90), w)
        self.ok = s.add(sphere(.27, 24, 1, 1, .7), glow("#55e07c", 6, base="#123c22", camera_only=True), T(-7.0, 8.2, -4.1), w)
        self.oklamp = s.bulb((-7.0, 8.2, -3.2), 0.0, "#55e07c", .2, w, hidden=True)
        # the certificate
        def cert(d, W_, H_, im):
            d.rectangle([0, 0, W_, H_], fill=(248, 242, 224, 255))
            d.rectangle([W_ * .04, H_ * .035, W_ * .96, H_ * .965], outline=(60, 74, 84, 255), width=10)
            d.text((W_ / 2, H_ * .13), "SAFETY", font=pil_font(H_ * .125, "Caprasimo-Regular.ttf"), fill=(40, 52, 62, 255), anchor="mm")
            for i, tx in enumerate(("thick", "round", "shiny")):
                y = H_ * (.28 + .095 * i)
                d.rectangle([W_ * .14, y - H_ * .03, W_ * .14 + H_ * .06, y + H_ * .03], outline=(40, 52, 62, 255), width=6)
                d.line([(W_ * .15, y), (W_ * .18, y + H_ * .025), (W_ * .25, y - H_ * .045)], fill=(38, 140, 76, 255), width=13)
                d.text((W_ * .33, y), tx, font=pil_font(H_ * .092, "CaveatBrush-Regular.ttf"), fill=(40, 52, 62, 255), anchor="lm")
        self.pinned = T(7.25, 6.1, -4.22)
        c = w.node(self.pinned @ R("z", -2.5))
        s.add(box(2.95, 3.65, .06, .02), wood("#8a5b34", "#5f3b1f"), parent=c)
        s.print(art(2.7, 3.4, cert, 110), 2.7, 3.4, T(0, 0, .036), c)
        for x in (-1.2, 1.2):
            s.add(sphere(.08, 14), gold, T(x, 1.58, .06), c)
        self.cert = c
        check = affinity.scale(Polygon([(-.95, .05), (-.62, .36), (-.22, -.10), (.68, 1.02), (1.02, .72), (-.18, -.78)]).buffer(.05), .7, .7, origin=(0, .1))
        self.check = s.add(extrude(check, .09, .03), enamel("#2f9e58"), T(.55, -.7, .08) @ S(self.STAMP, self.STAMP, 1), c)
        # ---- the wall it stands in
        w = self.east = self.world.node(T(2.6, 0, 0))
        hole = affinity.translate(nut_shape(.92), self.HOLE, 0)
        cake = rect(7.25, -.3, 27, 11).difference(hole)
        s.add(extrude(max(getattr(cake, "geoms", [cake]), key=lambda a: a.area), 1.0, .03), ginger("#a9632b", "#6d3a16"), T(0, 0, -4.75), w)
        ice = wax("#fbf7ee")
        bead = lambda pts, r, k=60: s.add(tube(smooth_path(pts, k), r, 12), ice, parent=w)
        bead([(7.3 + .20 * math.sin(y * 4.4), y, -4.18) for y in np.linspace(-.1, 10.8, 60)], .21, 240)
        for x0 in np.arange(8.2, 26, 1.62):  # scalloped icing along the top
            bead([(x0, 9.35, -4.2), (x0 + .28, 8.75, -4.16), (x0 + .81, 8.5, -4.15), (x0 + 1.34, 8.75, -4.16), (x0 + 1.62, 9.35, -4.2)], .12, 30)
            s.add(sphere(.17, 18, 1, 1, .7), enamel(("#c22a3a", "#2f8f5b", "#e8a62f")[int(x0 * 3) % 3]), T(x0, 9.42, -4.15), w)
            s.add(sphere(.10, 14, 1, 1, .7), ice, T(x0 + .81, 8.18, -4.2), w)
        bead([(x, 1.05 + .13 * math.sin(x * 5.2), -4.18) for x in np.linspace(7.6, 10.7, 40)], .09, 120)
        bead([(x, 1.05 + .13 * math.sin(x * 5.2), -4.18) for x in np.linspace(16.4, 26, 90)], .09, 260)
        gum = lathe(fillet([(0, 0), (.40, 0), (.36, .35), (.18, .56), (0, .58)], [0, .06, .2, .15, 0], 5), 32)
        for x, y, col in ((8.35, 7.4, "#d8433f"), (9.35, 7.05, "#3f9d62"), (8.55, 2.0, "#e9a72e"), (9.6, 1.85, "#d8433f"), (17.0, 7.5, "#e9a72e"), (18.1, 7.2, "#d8433f"), (17.3, 2.0, "#3f9d62"), (18.4, 1.9, "#e9a72e")):
            s.add(gum, mat(col, .4, coat=.25, coat_rough=.4, wrap=.45, bump=.05, kind=7, base2=col), T(x, y, -4.25) @ R("x", 90), w)
        mint = lathe(fillet([(0, 0), (.80, 0), (.86, .16), (.80, .30), (0, .34)], [0, .08, .1, .1, 0], 5), 64)
        for x, y, k, a in ((9.0, 4.6, 1.0, 0), (17.9, 4.7, 1.1, 20)):
            s.add(mint, stripes("#f7f1e6", "#c22a3a", 7, .55), T(x, y, -4.25) @ R("z", a) @ R("x", 90) @ S(k), w)
            q = [(x + .98 * k * math.cos(t), y + .98 * k * math.sin(t), -4.18) for t in np.linspace(0, TAU, 25)[:-1]]
            s.cloud(sphere(.10, 12), ice, [T(*p) for p in q], w)
        cane = smooth_path([(0, 0, 0), (0, 3.2, 0), (.05, 4.3, 0), (.65, 4.95, 0), (1.25, 4.4, 0), (1.25, 3.8, 0)], 90)
        cm = tube(cane, .24, 20)
        s.add(cm, stripes("#f7f1e6", "#c22a3a", 1.35, 1.0), T(19.6, 0, -3.4) @ R("z", -5), w)
        s.add(cm, stripes("#f7f1e6", "#2f8f5b", 1.35, 1.0), T(20.4, 0, -2.9) @ R("z", 6) @ S(-.8, .8, .8), w)
        g = np.random.default_rng(20)
        # rubble
        lumps = [T(self.HOLE + g.normal() * 1.5, .05, -3.6 + abs(g.normal()) * 1.0) @ R("y", g.uniform(0, 360)) @ R("x", g.uniform(0, 360)) @ S(g.uniform(.25, 1.0)) for _ in range(90)]
        s.cloud(box(.34, .24, .20, .07), ginger("#b06a30", "#7a451c"), lumps, w)
        s.add(snowdrift(5.0, .30, 1.3, 2), snow("#fffaf2"), T(9.7, -.02, -3.9), w)
        s.add(snowdrift(4.6, .34, 1.4, 5), snow("#fffaf2"), T(18.6, -.02, -3.8), w)
        # ---- outside
        def night(d, W_, H_, im):
            for y in range(H_):
                d.line([(0, y), (W_, y)], fill=(*[int(v) for v in mix((20, 52, 104), (120, 176, 214), (y / H_) ** 1.3)], 255))
            for _ in range(90):
                x, y, r = g.uniform(0, W_), g.uniform(0, H_ * .7), g.uniform(1, 3)
                d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 250, 235, 220))
        s.print(art(16, 12, night, 40), 16, 12, T(self.HOLE, 5.4, -11.5), w, base="#3f78b0", emit="#7fb4ea", glow=.05, camera_only=True)
        s.add(snowdrift(18, 1.1, 5.5, 3), snow(), T(self.HOLE, -.35, -9.2), w)
        for x, z, h, sd in ((-1.7, -10.2, 4.2, 1), (1.5, -10.6, 5.4, 2)):
            fir(s, h, T(self.HOLE + x, .2, z), w, sd, "#2a6a55", .8)
        s.bulb((self.HOLE + .8, 16, -9.6), 12, "#a9d0ff", .35, w, hidden=True)
        s.bulb((self.HOLE - 3.6, 7.5, -9.6), 1.0, "#8fc0ff", .4, w, hidden=True)
        w = self.world
        # ---- people
        def inspector(x, z, yaw, body, hat):
            p = Peg(s, T(x, 0, z) @ R("y", yaw), w, body=body, beanie=False, scale=1.1)
            s.add(_helmet(), enamel(hat), T(0, .98, -.02) @ R("x", -7), p.head)
            for y, r in ((.62, 1.035), (1.02, .955)):
                s.add(torus(r, .045, 56, 8).at(S(1, 2.0, 1)), mat("#eef2df", .25, coat=1), T(0, y, 0), p.body)
            return p
        self.a = inspector(-5.5, -2.7, 26, AMBER, "#f2c230")
        self.b = inspector(5.4, -2.75, -24, "#3b7387", "#f4f1e6")
        s.add(join(box(1.9, .18, 1.5, .05).at(T(0, self.STOOL - .09, 0)), *[box(.18, self.STOOL - .1, .18, .04).at(T(x, self.STOOL / 2 - .05, z)) for x in (-.75, .75) for z in (-.55, .55)]), paint(RED, wear=.5), T(5.4, 0, -2.75), w)
        q = self.board = self.a.body.node(T(-.26, 1.55, 1.18) @ R("x", -28))
        s.add(box(1.25, 1.65, .08, .04), wood("#a8713d", "#6f4522", axis=1), parent=q)
        s.print(art(1.08, 1.4, lambda d, W_, H_, im: (d.rectangle([0, 0, W_, H_], fill=(250, 247, 236, 255)), [d.line([(W_ * .12, H_ * (.2 + .14 * i)), (W_ * (.86 - .2 * (i % 2)), H_ * (.2 + .14 * i))], fill=(90, 100, 120, 255), width=8) for i in range(5)]), 110), 1.08, 1.4, T(0, -.05, .045), q)
        s.add(box(.5, .16, .12, .03), gold, T(0, .78, .04), q)
        pen = self.a.arms[1].node(T(0, -1.22, .1) @ R("x", 60))
        s.add(join(cyl(.055, .95, .01, seg=8), cyl(.055, .16, 0, .008, 8).at(T(0, .95, 0))), paint("#e9b52f", wear=.2), T(0, -.4, 0), pen)
        # the stamp: head toward -z, handle toward us, always
        self.stamp = w.node()
        s.add(lathe(fillet([(0, 0), (.92, 0), (.92, .30), (.55, .42), (.17, .60), (.13, 1.0), (.13, 1.3), (.27, 1.55), (.24, 1.8), (0, 1.9)], [0, .05, .1, .15, .2, .1, .1, .12, .12, 0], 5), 48), wood("#c98f55", "#8a5a2e", axis=1, coat=.4), R("x", 90), self.stamp)
        s.add(torus(.925, .05, 48, 8), gold, T(0, 0, .15) @ R("x", 90), self.stamp)
        s.add(cyl(.86, .07, .02, seg=48), mat("#e9e2d0", .7), T(0, 0, .02) @ R("x", -90), self.stamp)
        s.add(extrude(check, .12, .02), mat("#2f9e58", .5), T(-.02, -.05, -.06), self.stamp)
        # and the reason for the hole
        self.nut = Nutcracker(s, T(self.HOLE, 0, -9), self.east, .86, base=False)
        bite = blob([(-.8, -.5), (.1, -.62), (.85, -.4), (.8, .35), (.45, .28), (.30, .62), (-.05, .42), (-.35, .68), (-.75, .4)])
        ck = self.nut.arms[1].node(T(.0, -2.62, .25) @ R("x", -96) @ R("y", -20))
        bite = affinity.scale(bite, .85, .85)
        s.add(extrude(bite, .34, .05), ginger("#a9632b", "#6d3a16"), parent=ck)
        s.add(tube(smooth_path([(-.6, -.3, .19), (-.2, -.1, .2), (.15, -.35, .2), (.6, -.1, .19)], 40), .06, 8), ice, parent=ck)
        s.add(sphere(.15, 14, 1, 1, .7), enamel("#c22a3a"), T(-.28, .22, .19), ck)
        self.crumbs = s.cloud(box(.13, .10, .09, .03), ginger("#b9733a", "#8a5122"), np.repeat(HIDE[None], 40, 0), self.east)
        self.cr = g.random((40, 4))
        # ---- light
        s.panel((-6.5, 8.8, 1.8), (0, 4.2, -5), 6, 3.5, 3.8, "#ffe3c0", w)
        s.panel((3.0, 8.9, 1.0), (2.5, 3, -5), 5, 1.6, 1.3, "#cfe4ff", w)
        s.panel((11.0, 8.8, 2.4), (13.5, 3.5, -5), 6, 3, 3.6, "#ffdcae", self.east)
        s.panel((21, 6, 2.0), (15, 4, -5), 3, 5, 1.2, "#ffb98a", self.east)
        s.panel((0, 12.5, 12), (0, 5, -5), 16, 6, 1.0, "#dfe9f5", n)
        c = L(20)
        self.caps = [Caption(s, c[:4], (0, 0, -0.30), 1.6, 14.2, "pop", leave=155.75, parent=n),
                     Caption(s, c[4:], (0, 0, -0.30), 1.95, 13.2, "pop", leave=158.0, parent=n)]

    def play(self, s, b):
        t = twos(b)
        x = 10.6 * smooth(ramp(b, 157.55, 159.35))
        self.world.m = T(-x, 0, 0)
        # locks: the wheel spins up and the bolts shoot home on "safe"
        spin = keys(b, (152.8, 0.0), (154.0, 520.0, lambda q: out(q, 2)), (156.0, 520.0))
        self.wheel.m = T(0, 0, 1.0) @ R("z", -spin)
        home = back(ramp(t, 153.86, 154.04), 2.5)
        for k in self.bolts:
            k.m = T(-.42 * (1 - home), 0, 0)
        self.ok.emit = .03 + .97 * ramp(b, 153.95, 154.1)
        self.oklamp.power = .3 * ramp(b, 153.95, 154.1)
        # two satisfied nods
        nod = lambda hits, u: sum(math.sin(math.pi * ramp(u, h - .16, h + .30)) for h in hits)
        na = nod((153, 154, 155, 156.75, 159, 160, 161), t)
        nb = nod((153.5, 154.5, 155.1, 157, 159.5, 160.5, 161.5), t)
        go = ramp(t, 157.2, 159.0)
        steps = go * 6
        wide = .85 * smooth(ramp(go, 0, .17)) * (1 - smooth(ramp(go, .87, 1)))  # around the front of the wheel, behind the words
        place = T(mix(-5.5, 2.8, go), 0, mix(-2.7, -2.5, go) + wide) @ R("y", mix(26, 64, smooth(ramp(t, 156.4, 157.2))) - 50 * smooth(ramp(t, 158.6, 159.2))) @ S(1.1)
        self.a.pose(head=(10 - 24 * ramp(t, 159, 159.4), 4 + 20 * na, 4 * math.sin(steps * math.pi)), hop=.34 * abs(math.sin(steps * math.pi)) if go < 1 else 0, at=place, lean=3 * math.sin(steps * math.pi))
        reach(self.a, 0, (-.90, 1.30, 1.06))
        reach(self.a, 1, (.56 + .04 * math.sin(t * 9), 1.62 + .10 * math.sin(t * 13), 1.40))  # around the edge of the board, not through it
        turn = 176 * (smooth(ramp(t, 155.35, 155.75)) - smooth(ramp(t, 156.55, 157.0)))
        hop = .55 * math.sin(math.pi * ramp(t, 155.72, 156.1))
        at = T(5.4, self.STOOL, -2.75) @ R("y", -24 + turn) @ S(1.1)
        look = ramp(t, 157.2, 157.8)
        self.b.pose(head=(6 - 22 * look, 4 + 20 * nb, 0), at=at, hop=hop)
        # stamp path, in the world, clear of his head and within his reach; then ask the hands to follow it
        rest, near, high, hit = np.array((4.86, 2.9, -1.45)), np.array((6.6, 3.4, -.9)), np.array((7.6, 5.0, -2.9)), np.array((7.80, 5.4, -4.12))
        p = keys(t, (155.3, rest), (155.52, near, lambda q: into(q, 1.5)), (155.76, high, lambda q: out(q, 1.5)), (155.98, hit, lambda q: into(q, 2)), (156.18, hit), (156.4, high, lambda q: out(q, 2)), (156.62, (7.4, 3.6, -1.95)), (156.8, (6.3, 3.0, -.95)), (156.95, rest))
        tip = keys(t, (155.3, 12), (155.76, -14, lambda q: back(q, 1.5)), (155.98, 0, lambda q: into(q, 2)), (156.18, 0), (156.5, 10), (156.95, 12))
        hug = 1 - turn / 176  # facing us he hugs it, check mark to his chest: a stamp's face is mirror writing and reads as a mistake
        self.stamp.m = T(*p) @ R("y", -24 * hug) @ R("x", tip) @ S(self.STAMP)
        inv = np.linalg.inv(self.b.root.m @ self.b.body.m)
        grab = lambda q: (inv @ self.stamp.m @ np.array([*q, 1]))[:3]
        reach(self.b, 0, grab(mix((0, 0, 1.65), (-.93, -.12, .18), hug)), 1.9)  # this hand never lets go
        reach(self.b, 1, mix((1.0, 1.05, .45), grab((.93, -.12, .18)), smooth(ramp(hug, .8, 1))))  # the other only helps to hug it
        self.check.show = t >= 155.96
        jolt = math.exp(-6 * max(0, b - 156)) * math.sin(26 * (b - 156)) if b > 156 else 0
        self.cert.m = self.pinned @ R("z", -2.5 + 2.2 * jolt)
        # out for a stroll
        z = keys(t, (159.2, -8.5), (159.75, -8.1), (160.5, -4.3, lambda q: q), (161.5, -2.35, lambda q: out(q, 1.5)))  # behind the hole first, then through it
        hx = self.HOLE + keys(t, (159.2, 5.2), (159.75, 0.0, lambda q: out(q, 1.6)), (160.9, 0.0), (161.5, .4))
        st = (t - 159) * 2
        walk = 1 if t < 161.5 else 0
        m = T(hx, .04 + .16 * abs(math.sin(math.pi * st)) * walk, z) @ R("y", keys(t, (159.2, -60), (159.75, 0), (160.9, 0), (161.5, -14))) @ S(.86)
        chew = abs(math.sin(TAU * t)) if t > 159.4 else 0
        near = .5 + .5 * math.cos(math.pi * t)
        self.nut.pose(jaw=.15 + .75 * chew, head=(-6 + 10 * math.sin(t * .9), -4 + 4 * chew, 3 * math.sin(math.pi * st)), arms=((8, 22 * math.sin(math.pi * st) * walk), (-7, 84 + 27 * near)), lean=(0, 3.2 * math.sin(math.pi * st) * walk), spark=.35, look=(-14, 4), at=m)
        ms = []
        for r1, r2, r3, r4 in self.cr:
            a = (t * .9 + r1) % 1
            if t < 160.0 + r1:
                ms.append(HIDE)
                continue
            y = 5.6 * .86 + .3 * a - 7.5 * a * a
            ms.append(T(hx + (r2 - .5) * 1.5 * (a + .25), max(.05, y), z + 1.25 + r3 * .9 * a) @ R("x", 500 * a + 360 * r4) @ R("y", 300 * r2) @ S(.5 + .9 * r4))
        self.crumbs.m = np.array(ms)
        for c in self.caps:
            c.frame(b)
        e = smooth(ramp(b, 153, 157.3))
        pos = mix((-.5, 4.6, 20.4), (.35, 4.7, 19.2), e)
        return dict(pos=pos, target=mix((-.2, 4.25, -3), (.15, 4.2, -3), e), fov=25.5, focus=mix((0, 4, -3.0), (0, 4, -3.6), ramp(b, 158, 159.5)), aperture=.11)


# ---------------------------------------------------------------- 21

@functools.lru_cache(None)
def _tutu():
    """Three stiff ruffles around a waist at y = 0."""
    out = []
    for k, (r1, y, dip, waves) in enumerate(((2.55, .10, .10, 17), (2.35, -.12, .42, 15), (2.05, -.34, .72, 13))):
        def f(U, V, r1=r1, y=y, dip=dip, waves=waves, k=k):
            q = V ** 1.2
            return (.85 + (r1 - .85) * V) * np.cos(U), y - dip * q + .15 * q * np.sin(waves * U + k), (.85 + (r1 - .85) * V) * np.sin(U)
        m = sheet(f, waves * 9 + 1, 9, (0, TAU), (0, 1))
        out.append(Mesh(m.v, -m.n, m.f[:, ::-1]))
    return join(out)


class Ballet(Door):
    """Forward MLP, backward, repeat: a network is layers of dancers, tied together with ribbon."""
    n, span = 21, (162.0, 170.3)
    look = dict(ev=0.1)
    whip_out = 0.45
    K = 0.315
    ROWS = [(3, 2.95, 5.32, -8.55), (5, 2.82, 3.93, -6.85), (5, 2.55, 2.42, -5.15), (2, 2.55, 1.42, -3.15)]  # count, spacing, height of the step, depth

    def set(self, s, n):
        gold = brass(rough=.18)
        rose = mat("#4a1c18", .4, base2="#260c0b", coat=.35, coat_rough=.2, kind=2, bump=.006)
        velvet = felt("#12555a")
        s.add(box(20, .4, 12, .02), wood("#5b3a26", "#38220f"), T(0, -.2, -6), n)
        # curtain behind everything
        s.add(sheet(lambda U, V: (U, V, -11.2 + .42 * np.sin(U * 2.3 + .6 * np.sin(U * .7)) + .14 * np.sin(U * 5.1 + V * .15)), 420, 4, (-13, 13), (-1, 15)), mat("#7a1a26", .9, sheen=.7, spec=.2), parent=n)
        # the box: a slope of velvet steps
        side = Polygon([(1.62, 0), (1.62, 1.35), (9.35, 5.9), (9.35, 0)])
        for sx in (-1, 1):
            s.add(extrude(side, .42, .07), rose, T(sx * 7.05, 0, 0) @ R("y", 90), n)
            s.add(tube([(sx * 7.05, 1.40, -1.62), (sx * 7.05, 5.95, -9.35)], .075, 10), gold, parent=n)
        s.add(box(14.5, 1.36, .42, .07), rose, T(0, .68, -1.72), n)
        s.add(tube([(-7.05, 1.40, -1.72), (7.05, 1.40, -1.72)], .075, 10), gold, parent=n)
        for (c, dx, y, z), front in zip(self.ROWS, (-7.35, -5.65, -3.95, -1.95)):
            s.add(box(13.7, y + .4, front + 9.2, .10), velvet, T(0, y - (y + .4) / 2, (front - 9.2) / 2), n)
            s.add(tube([(-6.8, y + .01, front - .02), (6.8, y + .01, front - .02)], .05, 8), gold, parent=n)
        # the lid
        lid = n.node(T(0, 5.65, -9.5) @ S(1, .84, 1))
        a = np.linspace(math.pi, 0, 40)
        arch_ = lambda g: Polygon([(-6.75 + g, g)] + [((6.75 - g) * math.cos(x), 2.95 + (1.62 - g) * math.sin(x)) for x in a] + [(6.75 - g, g)])
        s.add(extrude(arch_(-.35), .42, .08), rose, T(0, 0, -.26), lid)
        s.add(extrude(arch_(0).difference(arch_(.17)), .16, .05), gold, T(0, 0, .02), lid)
        s.add(extrude(arch_(.1), .06, .01), mat("#eef0f2", .015, 1.0), T(0, 0, -.02), lid)
        # what the mirror sees: a full house. It exists only in reflections.
        def house(d, W_, H_, im):
            for y in range(H_):
                d.line([(0, y), (W_, y)], fill=(*[int(v) for v in mix((54, 14, 20), (16, 5, 9), y / H_)], 255))
            q = np.random.default_rng(4)
            for k in range(4):
                y0, dip = H_ * (.20 + .235 * k), H_ * .10
                arc = lambda x, o=0: y0 + o + dip * (1 - ((x - W_ / 2) / (W_ / 2)) ** 2)
                d.polygon([(x, arc(x)) for x in range(0, W_ + 1, 20)] + [(x, arc(x, H_ * .085)) for x in range(W_, -1, -20)], fill=(112, 30, 34, 255))
                for o in (0, H_ * .085):
                    d.line([(x, arc(x, o)) for x in range(0, W_ + 1, 20)], fill=(226, 168, 84, 255), width=9)
                for x in np.arange(18, W_, 74):
                    r_ = q.uniform(20, 27)
                    if q.random() < .85:
                        c_ = [(70, 34, 34), (92, 52, 44), (58, 30, 44), (110, 70, 50)][int(q.integers(4))]
                        d.ellipse([x - r_, arc(x) - r_ * 2.1, x + r_, arc(x) - r_ * .1], fill=(*c_, 255))
                for x in np.arange(60, W_, 190):
                    for r_, al in ((40, 60), (24, 120), (12, 255)):
                        d.ellipse([x - r_, arc(x, H_ * .042) - r_, x + r_, arc(x, H_ * .042) + r_], fill=(255, 206, 128, 255) if al == 255 else tuple(int(v) for v in mix((112, 30, 34), (255, 190, 110), al / 330)) + (255,))
        s.print(art(24, 12, house, 50), 24, 12, T(0, 9.6, -1.34) @ R("y", 180), n, base="#1a0508", emit="#ffffff", glow=1.5, camera_only=True).mask = 2
        for x in (-5.2, 5.2):
            s.add(cyl(.13, .9, .03), gold, T(x - .45, 5.85, -9.3) @ R("z", -90), n)
        # wind-up key
        self.key = n.node(T(7.30, 1.35, -3.6))
        s.add(join(cyl(.09, .5, .02, seg=16).at(R("z", -90)), torus(.30, .075, 30, 10).at(T(.55, .30, 0) @ R("x", 90) @ S(1, 1, 1.1)), torus(.30, .075, 30, 10).at(T(.55, -.30, 0) @ R("x", 90) @ S(1, 1, 1.1))), gold, parent=self.key)
        # the company
        self.rows = []
        g = np.random.default_rng(21)
        skirt = ("#f3b9b6", "#f6e7d3", "#f6e7d3", "#f0c24f")
        disc, post = cyl(.43, .09, .03, seg=48), cyl(.055, .42, .01, seg=16)
        for r, (c, dx, y, z) in enumerate(self.ROWS):
            row = []
            for i in range(c):
                x = (i - (c - 1) / 2) * dx
                q = n.node()
                s.add(box(.10, .03, 1.15, .01), mat("#1d060b", .9), T(x, y + .005, z + .30), n)  # the slot its pin slides in
                s.add(disc, gold, T(0, .03, 0), q)
                s.add(post, gold, T(0, .08, 0), q)
                d = Nutcracker(s, T(0, .46, 0) @ S(self.K), q, base=False, lever=False)
                s.add(_tutu(), mat(skirt[r], .8, sheen=.6, wrap=.45, spec=.25), T(0, 2.72, 0), d.body)
                row.append((q, d, x, y, z))
            self.rows.append(row)
        # every dancer to every dancer in the next row
        self.links = [(r, i, j) for r in range(3) for i in range(self.ROWS[r][0]) for j in range(self.ROWS[r + 1][0])]
        self.wt = g.uniform(.45, 1.25, len(self.links))
        N = len(self.links)
        self.SEG = 9
        tint = np.repeat(np.array([rgb("#ffffff") if g.random() < .45 else rgb("#f07a86") for _ in range(N)]), self.SEG, 0)
        self.ribbon = s.cloud(box(.062, 1.0, .014, .005, 1), mat("#f7dcd2", .32, sheen=.5, coat=.4, emit="#ffd9c8", glow=.05, camera_only=True), np.repeat(HIDE[None], N * self.SEG, 0), n, tint)
        self.TAIL = 7
        self.beads = [s.cloud(sphere(1.0, 14), glow(c, 16, camera_only=True), np.repeat(HIDE[None], N * self.TAIL, 0), n) for c in ("#ffc861", "#7fe6ff")]
        self.run = []
        for c in ("#ffc26a", "#86dcff"):
            q = n.node()
            self.run.append((q, s.panel((0, 0, 0), (0, -1, -.35), 12, .7, 0.0, c, q)))
            q.items[-1].mask = 0  # keep the strip out of the mirror
        s.panel((-5.5, 12.2, .2), (0, 3, -5.5), 7, 3, 20.0, "#ffd9b0", n)
        s.panel((7.5, 12.0, -1.0), (1, 3, -6), 3, 3, 7.0, "#b9d4ff", n)
        s.bulb((0, 10.8, -8.4), 1.6, "#ffcfa8", .5, n, hidden=True, spot=(40, 70), aim=(0, -1, -.5))
        s.panel((-2.5, 8.9, 3.2), (0, 3.6, -5), 8, 1.6, 2.6, "#ffe2c4", n)
        c = L(21)
        self.caps = [Caption(s, c[:2], (0, 0, -0.75), 2.05, 13.4, "pop", leave=167.1, parent=n),
                     Caption(s, c[2:], (0, 0, -0.75), 2.0, 13.8, "pop", parent=n)]

    # pulses of light: (start, beats per layer, direction)
    PULSES = ((162.50, .42, 1), (166.95, .40, -1), (168.45, .19, 1), (169.45, .17, -1))
    # arms by pose: (outward, forward) for left and right as we see them
    ARMS = dict(rest=((26, 16), (26, 16)), go=((38, 62), (38, 62)), M=((152, 6), (152, 6)), L=((174, 0), (92, 0)), P=((38, -8), (166, 0)), back=((78, -26), (78, -26)))
    CUES = ((162.0, "rest"), (162.5, "go"), (164.0, "M"), (165.0, "L"), (166.0, "P"), (167.0, "back"), (168.05, "rest"), (168.5, "go"), (169.0, "M"), (169.25, "L"), (169.5, "P"), (169.75, "back"))

    def arms(self, t, delay):
        i = max(k for k, (h, _) in enumerate(self.CUES) if t >= h - .14 + (delay if k in (1, 5, 7) else 0) or k == 0)
        h, name = self.CUES[i]
        a, z = np.array(self.ARMS[self.CUES[max(0, i - 1)][1]], float), np.array(self.ARMS[name], float)
        fast = .28 if h < 168.4 else .15
        return mix(a, z, back(ramp(t, h - .14 + (delay if i in (1, 5, 7) else 0), h - .14 + fast + (delay if i in (1, 5, 7) else 0)), 1.6))

    def play(self, s, b):
        t = twos(b)
        arrive = np.zeros(4)
        for p0, per, way in self.PULSES:
            for r in range(4):
                k = (r if way > 0 else 3 - r) * per
                if b > p0 + k:
                    arrive[r] = max(arrive[r], math.exp(-3.2 * (b - p0 - k)))
        pos = []
        for r, row in enumerate(self.rows):
            f, k = .06 * r, .06 * (3 - r)  # a canon from the back, and from the front
            step = keys(t, (162.3 + f, 0), (162.52 + f, .36, lambda q: back(q, 1.6)), (163.3 + f, .36), (163.52 + f, .75, lambda q: back(q, 1.6)),
                        (166.82 + k, .75), (167.04 + k, .38, lambda q: back(q, 1.6)), (167.32 + k, .38), (167.54 + k, 0.0, lambda q: back(q, 1.6)),
                        (168.36 + f / 2, 0), (168.52 + f / 2, .38, lambda q: back(q, 1.4)), (168.62 + f / 2, .38), (168.78 + f / 2, .75, lambda q: back(q, 1.4)),
                        (169.6 + k / 2, .75), (169.76 + k / 2, .38), (169.8 + k / 2, .38), (169.94 + k / 2, 0))
            hop = sum(.16 * math.sin(math.pi * ramp(t, h - .2, h + .06)) for h in (162.5 + f, 163.5 + f, 167.02 + k, 167.52 + k, 168.5 + f / 2, 168.76 + f / 2))
            # pirouettes that end on the letter
            spin = sum(360 * smooth(ramp(t, h - w, h)) for h, w in ((164, .42), (165, .46), (166, .46)))
            spin += 360 * smooth(ramp(t, 169.55, 169.95))
            arms = self.arms(t, .06 * (r if t < 166 or t > 168.2 else 3 - r))
            bend = sum(math.sin(math.pi * ramp(t, h - .22, h + .34)) * k_ for h, k_ in ((162.5 + f, 12), (163.5 + f, 12), (167.0 + k, -9), (167.5 + k, -9), (168.5 + f / 2, 10), (168.78 + f / 2, 10)))
            line = []
            for i, (q, d, x, y, z) in enumerate(row):
                m = T(x, y, z + step - .02)
                q.m = m
                sway = 7 * math.sin(t * math.pi + r) * (1 if t < 162.4 or 167.6 < t < 168.4 else 0)
                d.pose(jaw=.12 + .5 * arrive[r], head=(-x * 1.6, 2 - 5 * arrive[r], 6 * math.sin(t * math.pi) * (t < 163.6)), arms=arms, spark=.12 + .9 * arrive[r], turn=(spin + sway) % 360, hop=hop / self.K, lean=(bend, 0))
                line.append(np.array([x, y + .46 + hop + 2.72 * self.K, z + step]))
            pos.append(line)
        # ribbons
        u = np.linspace(0, 1, self.SEG + 1)
        ms, paths = [], []
        for w, (r, i, j) in zip(self.wt, self.links):
            a, z = pos[r][i] + (0, 0, .30), pos[r + 1][j] + (0, .0, -.30)
            pts = a * (1 - u[:, None]) + z * u[:, None] + np.stack([0 * u, .22 * u * (1 - u), .5 * u * (1 - u)], 1)
            paths.append(pts)
            for p, q in zip(pts[:-1], pts[1:]):
                ms.append(along(p, q, (0, 0, 1)) @ S(w, float(np.linalg.norm(q - p)) + .012, 1))
        self.ribbon.m = np.array(ms)
        # light running along them
        for _, lamp in self.run:
            lamp.power = 0.0
        for c, way in zip(self.beads, (1, -1)):
            out_ = []
            for p0, per, w_ in self.PULSES:
                if w_ != way or not p0 - .02 <= b <= p0 + 3.9 * per:
                    continue
                v = (b - p0) / per
                head = v if way > 0 else 3 - v
                hk = clamp(head, 0, 2.999)
                r0 = int(hk)
                zz = mix(pos[r0][0][2], pos[r0 + 1][0][2], hk - r0)
                yy = mix(pos[r0][0][1], pos[r0 + 1][0][1], hk - r0)
                q, lamp = self.run[0 if way > 0 else 1]
                q.m, lamp.power = T(0, yy + 2.9, zz + 1.1), 5.5 * smooth(ramp(v, 0, .3)) * (1 - smooth(ramp(v, 2.9, 3.6)))
                for (r, i, j), pts in zip(self.links, paths):
                    for k in range(self.TAIL):
                        e = head - way * .055 * k - r
                        if 0 <= e <= 1:
                            p = [np.interp(e, u, pts[:, a]) for a in range(3)]
                            out_.append(T(*p) @ S(.098 - .0105 * k))
            out_ = out_[:len(self.links) * self.TAIL]
            c.m = np.array(out_ + [HIDE] * (len(self.links) * self.TAIL - len(out_)))
        self.key.m = T(7.30, 1.35, -3.6) @ R("x", -70 * b)
        for c in self.caps:
            c.frame(b)
        e = smooth(ramp(b, 162.2, 169.8))
        return dict(pos=mix((-1.5, 5.3, 20.2), (1.4, 5.1, 19.6), e), target=mix((-.12, 4.32, -4), (.12, 4.34, -4), e), fov=25.5, focus=(0, 3.4, -4.6), aperture=.085)


SHOTS = [ToTheMoon(), OmegaStar(), Flops(), SafeEnough(), Ballet()]
