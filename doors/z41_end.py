"""The end: it builds its own doors, the number runs out of room, and the set comes down."""
from doors.a00_front import GABLE, Hook
from doors.b05_08 import reach
from film import *
from house import *
from props import *
from room import *
from shapes import *
from stage import *

PX_, PY_ = 17.4, 10.4  # pitch of steel doors that touch
COLD, WARM = "#d3e2ff", "#ffb14e"


def moon_face(d, w, h, im):
    g = np.random.default_rng(5)
    d.ellipse([2, 2, w - 2, h - 2], fill=(236, 240, 250, 255))
    for x, y, r in ((.36, .34, .15), (.55, .28, .10), (.30, .58, .12), (.63, .55, .08), (.48, .70, .09), (.72, .38, .06), (.45, .48, .07)):
        d.ellipse([w * (x - r), h * (y - r * .9), w * (x + r), h * (y + r * .9)], fill=(188, 197, 218, 255))
    for _ in range(46):
        a, q, r = g.uniform(0, 6.28), .46 * g.random() ** .5, g.uniform(.006, .022)
        x, y = .5 + q * math.cos(a), .5 + q * math.sin(a)
        d.ellipse([w * (x - r), h * (y - r), w * (x + r), h * (y + r)], fill=(170, 180, 204, 255))
        d.ellipse([w * (x - r * .8), h * (y - r * .7), w * (x + r * .9), h * (y + r * .95)], fill=(222, 228, 242, 255))


def shell():
    """A steel compartment behind a 16 by 9 opening."""
    return shared("shell", lambda: join(extrude(rect(-8.7, -.7, 8.7, 9.7).difference(rect(-8, 0, 8, 9)), .6, .05), box(17.2, .3, 10, .02).at(T(0, -.2, -5)), box(17.2, .3, 10, .02).at(T(0, 9.2, -5)),
                                        box(.3, 9.6, 10, .02).at(T(-8.2, 4.5, -5)), box(.3, 9.6, 10, .02).at(T(8.2, 4.5, -5)), box(17.2, 10, .3, .02).at(T(0, 4.5, -10.1))))


def leaf():
    """Its door: hinge on the origin, running to +x."""
    return shared("leaf", lambda: join(box(15.9, 8.9, .4, .06).at(T(8, 4.5, -.2)), sphere(.38, 18).at(T(14.9, 4.5, .34)), cyl(.2, .4, .02, seg=16).at(T(14.9, 4.5, 0) @ R("x", 90))))


def disc(d, seg=72):
    """A round card with flat 0..1 uv, facing +z."""
    a = np.linspace(0, 2 * math.pi, seg, False)
    xy = np.vstack([[0, 0], np.stack([np.cos(a), np.sin(a)], 1)]) * .5
    i = np.arange(seg)
    return Mesh(np.c_[xy * d, 0 * xy[:, 0]], np.tile((0, 0, 1.0), (seg + 1, 1)), np.stack([0 * i, 1 + i, 1 + (i + 1) % seg], 1), uv=quad_uv(xy))


def quad_uv(xy):
    """Where quad() would sample a picture at these -0.5..0.5 positions."""
    q = quad(1, 1)
    k = np.linalg.lstsq(np.c_[q.v[:, :2], np.ones(len(q.v))], q.uv, rcond=None)[0]
    return np.c_[xy, np.ones(len(xy))] @ k


def place(p, scale=1.0):
    """(n, 3) positions and scales to (n, 4, 4)."""
    m = np.zeros((len(p), 4, 4))
    m[:, 0, 0] = m[:, 1, 1] = m[:, 2, 2] = scale
    m[:, :3, 3], m[:, 3, 3] = p, 1
    return m


def hinged(p, scale, deg):
    """Leaves of doors at p, each swung open by deg."""
    a = np.radians(deg)
    m = place(p, scale)
    m[:, 0, 3] -= 7.95 * scale
    m[:, 1, 3] += .05 * scale
    m[:, 2, 3] += .25 * scale
    c, s = np.cos(a) * scale, np.sin(a) * scale
    m[:, 0, 0], m[:, 0, 2], m[:, 2, 0], m[:, 2, 2] = c, s * -1, s, c
    return m


def polished(c="#8d95a1", rough=.24):
    return mat(c, rough, 1.0)


class Grow(Shot):
    """The long wordless note: one steel door on the roof, then two, then four, then no room left in the room."""
    name, span = "grow", (269.0, 273.0)
    look = dict(ev=.5, gain=(.94, 1.0, 1.08))
    slices = 3
    FAR = 335.0

    def build(self, s):
        self.house = House(s, s.root, upto=36)
        self.home = living_room(s, s.root, .05, 2.3, .035, banner=False)
        self.board = Board(s, s.root, 3, "80%", "80%")
        for r in self.board.ropes:
            r.show = False
        g = np.random.default_rng(3)
        p = []
        for z in np.arange(-13, 215, 23.0):
            k = self.FAR - z
            for i in range(-13, 14):
                for j in range(0, 27):
                    x, y = i * 18.6 + g.uniform(-2, 2) + 9 * (int(z) % 2), j * 11.4 + g.uniform(-1, 1)
                    ax, ay = abs(x) / k, (y + 4.5 - 100) / k
                    if ax > .70 or abs(ay) > .42 or (ax < .20 and -.40 < ay < .15):
                        continue
                    p.append((x, y, z))
        p = np.array(p)
        d = np.abs(p[:, 0] - 30) + 1.1 * np.abs(p[:, 1] - 135) + 1.5 * (p[:, 2] + 13) + g.uniform(0, 60, len(p))
        self.p = p[np.argsort(d)]
        n = len(p)
        self.at = 269.0 + 3.7 * np.log2(1 + np.arange(n)) / np.log2(1 + n)  # one, two, four, eight
        self.amp, self.rate = g.uniform(30, 118, n), g.uniform(.6, 1.2, n)
        warm = g.random(n) < .12
        z = np.zeros((n, 4, 4))
        self.shells, self.leaves = s.cloud(shell(), polished(), z), s.cloud(leaf(), polished(), z)
        self.pick = (np.nonzero(~warm)[0], np.nonzero(warm)[0])
        self.inner = [s.cloud(quad(16, 9), glow(c, 1.1), z[i]) for c, i in zip((COLD, WARM), self.pick)]
        self.cold = s.panel((-60, 260, 320), (0, 90, 0), 160, 60, 10, "#bcd0ff", s.root)
        self.rim = s.panel((120, 170, 60), (0, 105, 0), 40, 60, 260, "#8fb0ff", s.root)

    def frame(self, s, b):
        self.board.frame(b, EAVES + 11, 200, sway=.7 * math.sin(b * 9) * ramp(b, 269, 270), bright=.8 + .25 * math.sin(b * 40) * ramp(b, 270, 272))
        breathe(self.home, b, .05)
        u = np.clip((b - self.at) / .42, 0, 1)
        k = np.where(u > 0, 1 + 2.6 * (u - 1) ** 3 + 1.6 * (u - 1) ** 2, 0)
        q = self.p - np.stack([0 * u, 0 * u, 14 * (1 - u)], 1)
        self.shells.m = place(q, k * 1.04)
        self.leaves.m = hinged(q, k * 1.04, self.amp * (.5 - .5 * np.cos(np.clip(b - self.at - .15, 0, 9) * 2 * math.pi * self.rate)))
        m = place(q + np.stack([0 * k, 4.5 * k, -9.7 * k], 1), k)
        for c, i in zip(self.inner, self.pick):
            c.m = m[i]
        self.cold.power = 10 + 1300 * ramp(b, 269.5, 272.6) ** 2
        t = ramp(b, *self.span)
        z = 168 * (self.FAR / 168) ** smooth(ramp(b, 269.0, 272.7))
        shake = .25 + 2.6 * t
        pos = (mix(26, 0, smooth(t)) + shake * jitter(1, b, 4), mix(132, 100, smooth(t)) + shake * jitter(2, b, 4), z)
        return camera(pos, (mix(12, 0, smooth(t)), mix(118, 98, smooth(t)), 0), 32, roll=mix(5, -2, t) + .5 * shake * jitter(3, b, 3), focus=(0, 100, 0), aperture=.8)


class Hook4(Hook):
    """80% to 99.9%. A tower with no house left in it. He is still holding on."""
    n, old, new, span = 4, "  80%", "99.9%", (273.0, 277.0)
    low, high = 0.0, 176.0
    look = dict(ev=.25, gain=(.96, 1.0, 1.05))

    def build(self, s):
        s.sky, s.ground = (.012, .02, .06), (.004, .006, .014)
        g = np.random.default_rng(12)
        self.lift = s.node(T(0, 0, 9))
        self.board = Board(s, self.lift, 4, self.old, self.new, machine=True)
        p, top = [], []
        for i in range(-7, 8):
            crown = 19 - max(0, abs(i) - 5) + g.integers(0, 3)
            for j in range(-8, crown):
                p.append((i * PX_, j * PY_, 0))
                top.append(j >= crown - 9)
        self.p, n = np.array(p, float), len(p)
        side = np.abs(self.p[:, 0]) > 53
        self.at = np.where(top, 273.3 + .30 * (self.p[:, 1] / PY_ - 12) * .35 + g.uniform(-.2, .2, n), 0)  # the crown is still being built
        self.amp = np.where(side | (self.p[:, 1] < 0), g.uniform(20, 118, n) * (g.random(n) < .6), 0)
        self.ph = g.uniform(0, 6.28, n)
        z = np.zeros((n, 4, 4))
        self.shells, self.leaves = s.cloud(shell(), polished(), z), s.cloud(leaf(), polished(), z)
        warm = g.random(n) < .10
        self.pick = (np.nonzero(~warm)[0], np.nonzero(warm)[0])
        self.inner = [s.cloud(quad(16, 9), glow(c, .8), z[i]) for c, i in zip(("#a9c6ff", WARM), self.pick)]
        # the choir, leaning out of the doors either side of where the number ends up
        self.choir, seats = [], []
        for x in (-4, 4):
            for j in (15, 16, 17, 18):
                q = T(x * PX_, j * PY_ + .2, 0)
                seats.append(np.argmin(np.abs(self.p - q[:3, 3]).sum(1)))
                self.choir.append(Nutcracker(s, q @ R("y", 14 if x < 0 else -14) @ T(0, -.2, 1.6), scale=.97, style="chrome", base=False, lever=False))
        self.seats = np.array(seats)
        for x in (-1, 1):
            s.bulb((x * 58, 172, 42), 150, "#eef3ff", 5, s.root, hidden=True)
        self.peg = Peg(s, scale=2.7)
        self.rams = [s.add(cyl(2.6, 1, 0), metal("#e4e8ee", .12, axis=1, wear=0), parent=self.lift) for _ in range(2)]
        self.sleeves = [s.add(cyl(4.0, 1, 0), iron(rough=.35), parent=self.lift) for _ in range(2)]
        # night: stars, a moon, and snow that falls faster the faster it climbs
        st = g.uniform((-620, 60, -520), (620, 620, -420), (420, 3))
        s.cloud(sphere(1.0, 8), glow("#dfe8ff", 5, camera_only=True), place(st, g.uniform(.35, 1.15, 420)))
        s.add(disc(94), s.printed(art(8, 8, moon_face, 90), "#000000", .9, emit="#e4ebff", glow=1.15), T(190, 325, -430))
        self.f0 = g.uniform((-120, 0, 14), (120, 140, 120), (420, 3))
        self.flakes = s.cloud(sphere(.34, 8), snow(), np.repeat(np.eye(4)[None], 420, 0))
        self.key = s.panel((-135, 140, 120), (0, -10, 0), 90, 60, 760, "#c4d6ff", self.follow(s))
        s.panel((150, 70, 80), (0, 0, 0), 50, 90, 420, "#7f9cff", self.rig)
        s.panel((-20, -100, 120), (-20, -20, 14), 60, 30, 190, "#ffb871", self.rig)
        self.words = words("hook", self.n)

    def follow(self, s):
        self.rig = s.node()
        return self.rig

    def rise(self, b):
        return keys(b, (273.0, 0), (274.2, .24, lambda x: x * x), (275.55, .90, lambda x: x), (self.board.doom, 1.0, lambda x: back(x, 1.7)))

    def frame(self, s, b):
        y = self.low + (self.high - self.low) * self.rise(b)
        d = b - self.board.doom
        hit = math.exp(-4 * d) * math.sin(30 * d) if d > 0 else 0.0
        t = twos(b)
        self.board.frame(b, y, 0, sway=1.6 * hit if d > 0 else .6 * math.sin(b * 7), bright=1.0 + .25 * (d > 0) * math.exp(-2 * max(0, d)))
        self.rig.m = T(0, y, 0)
        for x, r, q in zip((-33, 33), self.rams, self.sleeves):
            r.m = T(x, y - 76, 3.4) @ S(1, 60, 1)
            q.m = T(x, y - 190, 3.4) @ S(1, 134, 1)
        u = np.clip((b - self.at) / .35, 0, 1)
        k = 1 + 2.6 * (u - 1) ** 3 + 1.6 * (u - 1) ** 2
        k = np.where(self.at > 0, k, 1.0)
        ang = self.amp * (.5 - .5 * np.cos(b * 2 * math.pi * .5 + self.ph))
        ang[self.seats] = 116 * back(ramp(b, 275.2, 275.7), 1.1)
        self.shells.m = place(self.p, k)
        self.leaves.m = hinged(self.p, k, ang)
        m = place(self.p + (0, 4.5, -9.7), k)
        for c, i in zip(self.inner, self.pick):
            c.m = m[i]
        sing = max([0] + [math.exp(-2.6 * (t - h)) for w in self.words for _, h in w["parts"] if t >= h - .05])
        for i, c in enumerate(self.choir):
            c.pose(jaw=.1 + .95 * sing, head=(6 * math.sin(i * 2 + t), -10 * sing, 0), spark=.35 + .8 * ramp(b, 275.9, 276.1), at=c.place, lean=(16 * smooth(ramp(t, 275.4, 275.9)), 0), arms=((40 * ramp(t, 275.8, 276.1), 0),) * 2)
        sw = 20 * math.sin(b * 5.2) * (1 - .5 * ramp(b, 276, 277)) - 16 * ramp(b, 273.4, 274.6) * (1 - ramp(b, 275.6, 276))
        self.peg.pose(head=(14 + 10 * math.sin(t * 2), 8 + 14 * ramp(t, 276.1, 276.5), 6 * math.sin(t * 5)), arms=((158, -14), (158, -14)), at=T(-27, y - 14.6, 19.2) @ R("z", sw) @ T(0, -8.6, 0) @ S(2.7))
        f = self.f0.copy()
        f[:, 1] = (f[:, 1] - 9 * b - .4 * y) % 150 + y - 75
        f[:, 0] += 3 * np.sin(b + self.f0[:, 2])
        self.flakes.m = place(f)
        a, z = self.span
        v = smooth(ramp(b, a, self.board.doom))
        push = 1 + .17 * smooth(ramp(b, self.board.doom, z))
        lag = 5 * math.sin(math.pi * ramp(b, 273.6, 276.0))
        pos = (mix(30, -6, v), y - lag + mix(-46, -9, v) + 1.4 * hit, 172 * push)
        return camera(pos, (0, y - lag + mix(3, 4, v) + 5 * smooth(ramp(b, 276, z)) + 1.0 * hit, 0), 28.5, roll=mix(-5, 0, v) + .8 * hit, focus=(0, y, 12), aperture=.7)


# ---------------------------------------------------------------- door 41


def stand_lamp(s, m, parent, h, aim, color="#fff1d8", power=0.0):
    """A film light on a tripod. Returns its lamp and its glowing face."""
    n = s.node(m, parent)
    k = iron(rough=.4)
    s.add(cyl(.07, h, .02, seg=16), k, parent=n)
    for i in range(3):
        a = 2.094 * i + .4
        s.add(tube([(0, h * .22, 0), (.85 * math.cos(a), 0.04, .85 * math.sin(a))], .05, 8), k, parent=n)
    q = n.node(T(0, h, 0) @ R("y", aim[0]) @ R("x", aim[1]))
    s.add(lathe(fillet([(0, -.6), (.42, -.6), (.55, -.35), (.55, .55), (.48, .55), (.48, .1), (0, .1)], .05, 3), 40).at(R("x", 90)), paint("#23262c", wear=.25), parent=q)
    for x, y, a, ax in ((0, .56, -38, "x"), (0, -.56, 38, "x"), (.56, 0, 38, "y"), (-.56, 0, -38, "y")):
        s.add(box(.95 if ax == "x" else .03, .03 if ax == "x" else .95, .6, .01).at(T(0, 0, .3)), k, T(x, y, .52) @ R(ax, a), q)
    f = s.add(cyl(.46, .05, .01), glow(color, 7, "#d8d2c4", camera_only=True), T(0, 0, .16) @ R("x", 90), q)
    return s.bulb((0, 0, .7), power, color, .40, q, hidden=True, spot=(26, 50), aim=(0, 0, 1)), f


class Show(Door):
    """Was it all for show? The camera backs out of the first shot and keeps going, past the edge of the set."""
    n, span = 41, (301.6, 308.0)
    whip_out = 0
    opens, swing = -.75, .7
    look = dict(ev=.2)
    K = .036
    STAGE = .56  # height of the platform the set stands on; its front edge is at z = -1.1

    def set(self, s, n):
        g = np.random.default_rng(6)
        for it in self.house.walls:
            it.show = False
        black = cloth("#15161b")
        s.add(box(44, .4, 30, .02), wood("#33302e", "#1c1a1a", axis=2, rough=.45, coat=.3), T(0, -.2, -15.2), n)
        s.add(shared("drape", lambda: sheet(lambda U, V: (U * 44 - 22, V * 22, .5 * np.sin(U * 120) + .3 * np.sin(U * 47)), 260, 3)), black, T(0, 0, -20), n)
        for x in (-19, 19):
            s.add(shared("drape", None), black, T(x, 0, -9) @ R("y", 90 if x < 0 else -90), n)
        # the living room, at the size it always was
        ply = wood("#c9a26a", "#a37a45", axis=0, rough=.7, coat=0, scale=.6)
        s.add(box(19.4, .55, 11.6, .04), ply, T(0, .28, -6.9), n)
        for x in (-9, 0, 9):
            for z in (-1.5, -12):
                s.add(box(.5, .5, .5, .02), ply, T(x, -.0, z), n)
        self.mini = s.node(T(0, .56, -11.2) @ S(self.K), n)
        self.home = living_room(s, self.mini, 1.0, 1.0, 1.0, front=262)
        self.house2 = House(s, self.mini)
        b = Board(s, self.mini, 1, " 5%", " 5%")
        b.cap[0].root.show = False
        for r in b.ropes:
            r.show = False
        self.sign = b
        s.add(box(19.3, 10.6, .18, .02), ply, T(0, 5.75, -12.42), n)
        for x in (-9.75, 9.75):  # braces and sandbags that hold the wall up
            d = 1 if x > 0 else -1
            s.add(box(.35, 10.6, .35, .02), wood("#d8b47c", "#ab8450", axis=1, coat=0), T(x, 5.75, -12.3), n)
            s.add(tube([(x, 9.2, -12.2), (x + d * 3.0, .1, -11.8)], .15, 4), wood("#d8b47c", "#ab8450", axis=1, coat=0), parent=n)
            s.add(tube([(x, .3, -12.2), (x + d * 3.0, .15, -11.8)], .15, 4), wood("#d8b47c", "#ab8450", axis=0, coat=0), parent=n)
            for i in range(2):
                s.add(sphere(.62, 24, 1.25, .42, .85), cloth("#6d5a37"), T(x + d * (2.1 + .6 * i), .28 + .34 * i, -11.4) @ R("y", 30 * i), n)
        for x in (-7.5, -2.6, 2.4, 7.2):  # spring clamps along the top of the flat
            c = s.node(T(x, 11.05, -12.2) @ R("z", g.uniform(-8, 8)), n)
            s.add(box(.18, .8, .32, .05), enamel("#e0701f"), T(-.12, .22, 0) @ R("z", 14), c)
            s.add(box(.18, .8, .32, .05), enamel("#e0701f"), T(.12, .22, 0) @ R("z", -14), c)
        # lights
        self.keys = []
        up = self.STAGE
        for m, h, aim, c in ((T(-7.6, up, -4.6), 6.6 - up, (118, 18), "#ffe2b8"), (T(7.9, up, -5.2), 7.3 - up, (-122, 22), "#ffe2b8"), (T(-10.9, 0, -8.6), 8.4, (100, 26), "#bcd2ff")):
            self.keys.append(stand_lamp(s, m, n, h, aim, c))
        for x, y, a, z in ((-4.4, up, 20, -2.1), (-.9, 0, -20, -.5), (3.4, up, 80, -2.2)):
            s.add(box(1.5, .012, .28, .004), mat("#e9e2cf", .6), T(x, y + .02, z) @ R("y", a), n)
        s.add(tube(smooth_path([(-7.6, up + .06, -4.6), (-5.5, up + .06, -4.0), (-2.5, up + .06, -3.0), (1.0, up + .06, -2.6), (4.8, up + .06, -3.9), (7.9, up + .06, -5.2)], 90), .06, 8), mat("#0d0d10", .4, coat=.6), parent=n)
        # the camera that shot all this
        c = self.cam = s.node(T(1.35, 0, -.62) @ R("y", 6) @ S(.95), n)
        for i in range(3):
            a = 2.094 * i + math.pi / 2
            s.add(tube([(0, 1.55, 0), (.75 * math.cos(a), .03, .75 * math.sin(a))], .055, 8), iron(rough=.35), parent=c)
        s.add(cyl(.26, .16, .03), steel(), T(0, 1.5, 0), c)
        dark = mat("#17181c", .35, coat=.5, bump=.01, kind=6, base2="#17181c")
        s.add(box(.72, .74, 1.15, .06), dark, T(0, 2.05, 0), c)
        s.add(cyl(.27, .62, .04), dark, T(0, 2.02, -.55) @ R("x", -90), c)
        s.add(cyl(.33, .1, .02), brass(), T(0, 2.02, -1.12) @ R("x", -90), c)
        for z in (.05, -.62):
            s.add(cyl(.42, .24, .04), dark, T(-.12, 2.82, z + .3) @ R("z", 90), c)
            s.add(cyl(.12, .27, .02), brass(), T(-.10, 2.82, z + .3) @ R("z", 90), c)
        s.add(box(.26, .2, .1, .03), dark, T(.2, 2.3, .62), c)
        self.rec = s.add(sphere(.055, 14), glow("#ff2a1c", 22, camera_only=True), T(-.22, 2.28, .60), c)
        # the crew
        self.boom = Nutcracker(s, T(-6.5, up, -2.5) @ R("y", 62), n, .5, "chrome", base=False, lever=False)
        self.op = Nutcracker(s, T(2.95, 0, -.45) @ R("y", 196), n, .40, "chrome", base=False, lever=False)
        self.boss = Nutcracker(s, T(5.75, up + 1.02, -2.2) @ R("y", 208), n, .5, "chrome", base=False, lever=False)
        self.chair(s, s.node(T(5.75, up, -2.1) @ R("y", 208), n))
        self.peg = Peg(s, T(-3.35, .72, -.36) @ R("y", 158), n, scale=.52)
        s.add(box(1.7, .72, 1.1, .03), wood("#c79a62", "#8d6236", rough=.65, coat=0), T(-3.35, .36, -.36) @ R("y", 12), n)
        s.print(art(1.3, .4, lambda d, w, h, _: d.text((w / 2, h / 2), "TALENT", font=pil_font(h * .7), fill=(60, 34, 16, 255), anchor="mm"), 150), 1.3, .4, T(-3.35, .38, -.36) @ R("y", 12) @ T(0, 0, .56), n, base="#c79a62", rough=.7)
        s.add(cyl(.10, .2, .02, .12), ceramic(), T(-2.72, .72, -.10), n)
        # the words we have been reading hang from a pole: held low, it rises and then bends level under their weight
        self.rod = s.node(T(0, 3.92, -2.35), n)
        self.pole = smooth_path([(-5.60, -.98, .20), (-4.8, -.60, .16), (-3.8, -.24, .08), (-2.8, -.04, .02), (-1.6, 0, 0), (3.1, 0, 0)], 160)
        s.add(tube(self.pole, .045, 8), steel(rough=.3), parent=self.rod)
        self.cap = Caption(s, words("line", 41)[:4], (0, -1.08, .04), .82, 5.0, "flip", parent=self.rod, depth=.16, tilt=1.4, pole=1.1, string=mat("#c9ccd2", .4), **MACHINE)  # the last word is the next shot's
        self.work = [s.panel((x, 15, z), (0, 0, -3), 6, 4, 0, "#d9e6ff", n) for x, z in ((-7, 3.5), (8, 1.5))]
        self.edge = s.panel((13, 9, -13), (0, 3, -3), 5, 7, 5.0, "#7f9dff", n)
        self.clap(s)

    def chair(self, s, n):
        wd = wood("#6a4526", "#3a2413", axis=1)
        for x in (-.85, .85):
            for a in (-26, 26):
                s.add(box(.12, 1.7, .12, .02), wd, T(x, .72, 0) @ R("x", a), n)
            s.add(box(.14, 1.55, .14, .02), wd, T(x, 1.8, -.72), n)
            s.add(box(.24, .1, 1.35, .03), wd, T(x, 1.55, 0), n)
        s.add(box(1.7, .06, 1.1, .02), cloth("#1b1d22"), T(0, .98, 0), n)
        s.add(box(1.72, .85, .05, .02), cloth("#1b1d22"), T(0, 2.13, -.73), n)
        im = art(1.6, .7, lambda d, w, h, _: d.text((w / 2, h / 2), "DIRECTOR", font=pil_font(h * .42), fill=(236, 240, 250, 255), anchor="mm"), 170)
        s.print(im, 1.6, .7, T(0, 2.13, -.765) @ R("y", 180), n, base="#1b1d22", rough=.9)

    def clap(self, s):
        """The slate. Lives in front of the lens."""
        c = self.slate = s.node()

        def face(d, w, h, im):
            d.rectangle([0, 0, w, h], fill=(24, 25, 29, 255))
            pad, ink, dim, chalk = w * .045, (240, 238, 228, 255), (158, 160, 166, 255), "CaveatBrush-Regular.ttf"

            def field(x, y, label, value, size):
                d.text((w * x, h * y), label, font=pil_font(h * .056), fill=dim, anchor="la")
                d.text((w * x, h * (y + .052 + size * .86)), value, font=pil_font(h * size, chalk), fill=(255, 255, 255, 255), anchor="ls")
            d.text((pad, h * .045), "THE LAST NORMAL CHRISTMAS", font=pil_font(h * .092), fill=ink, anchor="la")
            for y in (.185, .455, .705):
                d.line([(pad, h * y), (w - pad, h * y)], fill=dim, width=max(2, int(h * .010)))
            for x, label, value in ((.045, "DOOR", "41"), (.36, "TAKE", "1"), (.62, "P(DOOM)", "99.9")):
                field(x, .215, label, value, .185)
            field(.045, .480, "DIRECTOR, CAMERA, SETS", "Claude Opus 5.6", .165)
            field(.74, .480, "3D ENGINE", "none", .165)
            field(.045, .730, "AMAZING PROMPTER", "justmazz", .165)
            field(.50, .730, "HARNESS", "omp", .165)
            field(.74, .730, "TERMINAL", "Tern", .165)

        def bars(d, w, h, im):
            d.rectangle([0, 0, w, h], fill=(20, 21, 24, 255))
            for i in range(-1, 8):
                x = i * w / 7
                d.polygon([(x, h), (x + w / 14, h), (x + w / 14 + h * .8, 0), (x + h * .8, 0)], fill=(240, 238, 230, 255))
        s.add(box(6.2, 4.0, .16, .04), mat("#17181c", .5), T(0, -2.3, -.09), c)
        s.print(art(6.1, 3.9, face, 250), 6.1, 3.9, T(0, -2.3, .001), c, base="#17181c", rough=.55)
        s.add(box(6.2, .62, .16, .03), mat("#17181c", .5), T(0, 0, -.09), c)
        s.print(art(6.15, .58, bars, 100), 6.15, .58, T(0, 0, .001), c, base="#17181c", rough=.55)
        self.stick = c.node(T(-3.1, .32, 0))
        s.add(box(6.2, .62, .16, .03), mat("#17181c", .5), T(3.1, .31, -.09), self.stick)
        s.print(art(6.15, .58, bars, 100), 6.15, .58, T(3.1, .31, .001) @ S(1, -1, -1) @ R("x", 180) @ S(1, -1, 1), self.stick, base="#17181c", rough=.55)
        s.add(cyl(.14, .24, .03), steel(), T(.2, .1, -.1) @ R("x", 90), self.stick)
        self.slate_lamp = s.bulb((0, 2.5, 5.5), 0, "#eef3ff", .8, c, hidden=True)

    def play(self, s, b):
        t = twos(b)
        cut = 1 - ramp(b, 304.0, 304.10)           # the song stops and so does the fire
        on = ramp(b, 305.98, 306.06) * (.75 + .25 * ramp(b, 306.3, 306.34))
        warm = .07 + .93 * cut
        breathe(self.home, b, 1.0)
        self.home["fire"].power *= warm
        for i, f in enumerate(self.home["flames"]):
            f.emit = warm
        for i, x in enumerate(self.home["bulbs"]):
            x.emit = (.75 + .5 * math.sin(b * 2 + i * 1.7)) * cut + .02
        self.home["glow"].power = 1000 * cut
        self.home["moon"].power = 260 * cut
        self.sign.frame(b, EAVES + 11, 100)
        for (L, f), p in zip(self.keys, (3.4, 3.0, 2.4)):
            L.power = p * (cut * .55 + on)
            f.emit = cut * .8 + on + .01
        for w in self.work:
            w.power = 17 * on
        self.edge.power = 5.0 + 5 * on
        self.rec.emit = 1.0 if int(b * 2) % 2 == 0 or b < 304 else .2
        look = smooth(ramp(t, 306.45, 307.0))
        d = b - 306
        self.boom.pose(jaw=.06, head=(18 - 76 * look, -6 + 8 * look, 0), arms=((20, 96), (6, 84)), spark=.08 + .9 * look, at=self.boom.place)
        self.op.pose(jaw=.06, head=(160 * smooth(ramp(t, 306.6, 307.1)), 4, 0), arms=((10, 82), (10, 70)), spark=.9 * look, at=self.op.place)
        self.boss.pose(jaw=.06 + .75 * smooth(ramp(t, 307.0, 307.35)), head=(149 * look, 5 * look, 0), arms=((14, 70), (18, 70 + 60 * smooth(ramp(t, 306.9, 307.3)))), spark=.08 + .95 * look, at=self.boss.place)
        sh = smooth(ramp(t, 306.0, 306.35))
        self.peg.pose(head=(168 * smooth(ramp(t, 304.6, 305.5)) if t < 305.5 else 168, -6 + 8 * sh, 9 * sh), arms=((14 + 62 * sh, 26 * sh), (14 + 62 * sh, 26 * sh)), at=self.peg.place, hop=.05 * math.sin(math.pi * clamp(d * 2)) if d > 0 else 0)
        self.rod.m = T(0, 3.92 + .03 * math.sin(b * 1.7), -2.35) @ R("z", .5 * math.sin(b * 1.3))
        for i, k in enumerate((1, 10)):
            reach(self.boom, i, (self.rod.m @ np.array([*self.pole[k], 1]))[:3], 1.25)
        self.cap.dim = .35 + .65 * cut if b < 306 else 1.5
        self.cap.frame(b)
        u = smooth(ramp(b, 303.8, 307.2))
        pos = mix((.14, 4.30, 3.35), (0, 5.3, 20.6), u) + np.array((.03 * jitter(1, b, 1.5), .03 * jitter(2, b, 1.5), -.25 * ramp(b, 301.6, 303.8)))
        tgt = mix((0, 4.05, -11.2), (0, 4.55, -3.0), smooth(ramp(b, 303.8, 306.4)))
        fov = mix(33.0, 25.4, u)
        # the slate comes up between the lens and the set
        r = smooth(ramp(b, 306.78, 307.18))
        front = at_lens(camera(pos, tgt), 17.0)
        self.slate.m = front @ T(0, mix(-7.5, 1.05, back(r, 1.0) if r > 0 else 0), 0) @ R("z", 4 * (1 - r) - 1.5)
        self.slate.show = b > 306.75
        self.stick.m = T(-3.1, .32, 0) @ R("z", 27 * (1 - into(ramp(b, 307.72, 307.91), 2)))
        self.slate_lamp.power = 8 * r
        return dict(pos=pos, target=tgt, fov=fov, focus=mix(mix((0, 4, -9.5), (0, 3.5, -2.6), smooth(ramp(b, 301.9, 302.3))), front[:3, 3], smooth(ramp(b, 306.85, 307.15))), aperture=mix(.05, .10, u))


# ---------------------------------------------------------------- the wall


def lines_of_code():
    """Every line that makes the film, counted, for the tag at the end."""
    return sum(len(f.read_text(encoding="utf-8").splitlines()) for d in ("render", "doors", "timing") for f in (ROOT / d).iterdir() if f.suffix in (".py", ".slang"))


class Finale(Shot):
    """Every door there is, used as one screen. Then only one is left open, and it is the first room again."""
    name, span = "end", (308.0, 371.5)
    look = dict(ev=.1)
    NX, NY, FAR = 36, 34, 1255.0
    HOME = (10, -8)
    KM = .05

    def slices_at(self, b):
        return 3 if b < 312 or 336 < b < 341 else 2

    def shutter_at(self, b):
        return 1 + ramp(b, 308.2, 308.6) * (1 - ramp(b, 311.4, 312.2))

    def build(self, s):
        s.sky, s.ground = (.010, .013, .024), (.004, .005, .008)
        g = np.random.default_rng(41)
        nx, ny = self.NX, self.NY
        ij = np.array([(i, j) for j in range(ny, -ny - 1, -1) for i in range(-nx, nx + 1)])
        self.shape = (2 * ny + 1, 2 * nx + 1)
        self.p = np.stack([ij[:, 0] * PX_, ij[:, 1] * PY_, 0 * ij[:, 0]], 1).astype(float)
        n = len(ij)
        self.home_i = int(np.nonzero((ij[:, 0] == self.HOME[0]) & (ij[:, 1] == self.HOME[1]))[0][0])
        self.r = np.hypot(self.p[:, 0], self.p[:, 1])
        self.rnd = g.random((n, 4))
        z = np.zeros((n, 4, 4))
        s.cloud(shell(), polished(), place(self.p))
        self.leaves = s.cloud(leaf(), polished(), z)
        back_ = place(self.p + (0, 4.5, -9.6))
        self.ink = [s.cloud(quad(16, 9), glow(c, 2.1), back_) for c in (WARM, COLD, "#ff4632")]
        # numbers and singers near the middle
        order = np.argsort(self.r)
        self.near = order[:44]
        self.nums = []
        for k, i in enumerate(self.near):
            self.nums.append(s.add(shared(("numS", 41 + k), lambda k=k: font().solid(str(41 + k), 5.0, .12, .015)), mat("#0b0c0e", .12, coat=1)))
        self.choir = [(i, Nutcracker(s, place(self.p[i:i + 1])[0] @ T(0, .1, -4.2), scale=.9, style="chrome", base=False, lever=False)) for i in order[1:19]]
        self.key = s.panel((-500, 1100, 520), (0, 0, 0), 1100, 300, 21000, "#cfdcff", s.root)
        self.rim = s.panel((1150, -500, 420), (0, 0, 0), 300, 900, 9000, "#6f8dff", s.root)
        self.front = s.panel((-16, 26, 40), (0, 4, 0), 30, 18, 16, "#e6eeff", s.root)
        self.sheen = s.panel((0, 300, 1500), (0, 0, 0), 5200, 4200, 0, "#dde6f6", s.root)  # polished steel shows whatever faces it
        self.pictures()
        self.last_door(s)
        # "show?", on the beat after the clap. It rides along with the lens, in the dark middle of the ring.
        self.word = s.node()
        self.cap = Caption(s, words("line", 41)[4:], (0, -.85, 0), 2.5, 9.0, "stamp", leave=311.2, parent=self.word, depth=.45, face=glow("#dbe8ff", 1.6), side=MACHINE["side"])

    # ------------------------------------------------ what the wall shows

    def picture(self, draw):
        """Paint on a 16:9 canvas in cm of wall; each door averages the patch it covers. Channels: warm, cold, red."""
        h, w = self.shape
        W_, H_ = int(w * PX_), int(h * PY_)
        im = Image.new("RGB", (W_, H_))
        draw(ImageDraw.Draw(im), W_, H_)
        return np.asarray(im.resize((w, h), Image.BOX), float).reshape(-1, 3) / 255

    def pictures(self):
        A, C, X = (255, 0, 0), (0, 255, 0), (0, 0, 255)

        def text(rows, c=C):
            def d_(d, w, h):
                for t, y, size in rows:
                    f = pil_font(size * h, "Caprasimo-Regular.ttf")
                    d.text((w / 2, y * h), t, font=f, fill=c, anchor="mm")
            return self.picture(d_)

        def face(jaw, blink):
            def d_(d, w, h):
                u = h / 70
                X0, Y0 = w / 2, h * .46
                R_ = lambda x0, y0, x1, y1, c: d.rectangle([X0 + x0 * u, Y0 + y0 * u, X0 + x1 * u, Y0 + y1 * u], fill=c)
                dim = (0, 120, 0)
                R_(-13, -25, 13, -10, X)                                      # hat
                R_(-14, -13, 14, -10, A), R_(-15, -10, 15, -7, X)
                d.polygon([(X0 + a * u, Y0 + b * u) for a, b in ((0, -23), (2, -19), (5, -18.5), (2.6, -16), (0, -13.6), (-2.6, -16), (-5, -18.5), (-2, -19))], fill=A)
                R_(-13, -7, 13, 9, dim)                                       # face
                for x in (-6.4, 6.4):
                    R_(x - 3.6, -4.6, x + 3.6, .6 if not blink else -4.0, C)
                    if not blink:
                        R_(x - 1.7, -3.8, x + 1.7, .6, A)
                    R_(x - 4.4, -6.8, x + 4.4, -5.2, (0, 0, 0))
                R_(-1.6, -1, 1.6, 4, (0, 190, 0))
                R_(-11, 4.4, 11, 7.2, C)                                      # mustache
                R_(-9, 8.2, 9, 11, C)
                for i in range(1, 6):
                    R_(-9 + 3 * i - .25, 8.2, -9 + 3 * i + .25, 11, (0, 0, 0))
                y = 11.6 + 8 * jaw
                R_(-9, y, 9, y + 2.6, C)
                for i in range(1, 6):
                    R_(-9 + 3 * i - .25, y, -9 + 3 * i + .25, y + 2.6, (0, 0, 0))
                R_(-10, y + 2.6, 10, y + 8, dim)
                R_(-7, y + 5, 7, y + 12, C)                                   # beard
            return self.picture(d_)

        self.num = text([("99.9%", .5, .40)], X)
        self.open_mouth, self.shut_mouth, self.wink = face(1, False), face(0, False), face(0, True)
        self.digits = [text([(c, .5, .92)], A) for c in "321"]
        self.year = text([("2027", .5, .50)])
        self.ask = [text(rows) for rows in ([("what's", .24, .27)], [("what's", .24, .27), ("your", .48, .27)], [("what's", .24, .27), ("your", .48, .27), ("number?", .745, .27)])]

    def card(self, b):
        """Target picture at beat b as (previous, next, when it turns, spread by distance)."""
        off = 0 * self.num
        seq = [(312.0, self.num, .5), (315.6, self.shut_mouth, .5)]
        seq += [(316.75 + i, self.open_mouth, .02) for i in range(3)] + [(317.05 + i, self.shut_mouth, .02) for i in range(3)]
        seq += [(319.45, self.wink, .02)]
        seq += [(319.85, self.digits[0], .10), (320.85, self.digits[1], .10), (321.85, self.digits[2], .10), (322.8, self.year, .45), (327.55, self.ask[0], .3), (328.7, self.ask[1], .15), (329.7, self.ask[2], .15), (334.3, off, 1.15)]
        seq.sort(key=lambda x: x[0])
        old = off
        for i, (t, im, spread) in enumerate(seq):
            z = seq[i + 1][0] if i + 1 < len(seq) else 1e9
            if b < t:
                return off, off, t, 0.1
            if b < z:
                return old, im, t, spread
            old = im
        return off, off, 0, 0

    def state(self, b):
        """How far each door is open (0..1) and how strongly each ink glows behind it."""
        old, new, t, spread = self.card(b)
        far = self.r / self.r.max()
        delay = spread * (far if t < 334 else 1 - np.hypot(self.p[:, 0] - self.p[self.home_i, 0], self.p[:, 1] - self.p[self.home_i, 1]) / 1100) + .10 * self.rnd[:, 0]
        u = np.clip((b - t - delay) / .42, 0, 1)[:, None]
        e = 1 + 2.1 * (u - 1) ** 3 + 1.1 * (u - 1) ** 2
        c = old + (new - old) * e
        if b < 312.4:  # the pull back: a ring of light that stays put on screen while the doors fly through it
            q = self.r / (self.dolly(b) * .249)  # 1 = the top edge of the picture
            step = lambda lo, hi: np.clip((q - lo) / (hi - lo), 0, 1) ** 2 * (3 - 2 * np.clip((q - lo) / (hi - lo), 0, 1))
            shut = np.clip((b - 311.35 - .45 * np.clip(1 - q / 2, 0, 1)) / .5, 0, 1)
            v = step(.18, .60) * (1 - shut) * (.94 + .06 * math.cos(2 * math.pi * b)) * ramp(b, 308.0, 308.5)
            k = self.rnd[:, 2]
            c = np.maximum(c, v[:, None] * np.stack([k < .52, .74 * ((k >= .52) & (k < .95)), k >= .95], 1))
            self.hush = mix(.26, .75, smooth(ramp(b, 309.8, 311.6)))  # dimmer while everything is moving
        else:
            self.hush = 1.0
        if 322.8 < b < 328:  # fireworks around the year
            for i, (t0, x, y, ch) in enumerate(((323.4, -330, 170, 0), (324.0, 340, 190, 2), (324.5, 20, 250, 0), (325.0, -380, -170, 2), (325.5, 360, -190, 0), (326.0, -120, -260, 2), (326.4, 180, 260, 0))):
                a = b - t0
                if 0 < a < 1.6:
                    d = np.hypot(self.p[:, 0] - x, self.p[:, 1] - y)
                    ray = .5 + .5 * np.cos(np.arctan2(self.p[:, 1] - y, self.p[:, 0] - x) * 12 + i)
                    v = np.exp(-((d - 210 * (1 - np.exp(-2.4 * a))) / 24) ** 2) * ray * (1 - a / 1.6) * 1.5
                    c[:, ch] = np.maximum(c[:, ch], v * (self.year.max(1) < .3))
        c = np.clip(c, 0, 1.15)
        c[self.home_i] = 0
        return np.clip(c.max(1), 0, 1), c

    def dolly(self, b):
        u = ramp(b, 308.0, 312.4)
        return 20.5 * (self.FAR / 20.5) ** (1 - (1 - u) ** 1.45)

    # ------------------------------------------------ the one that stays

    def last_door(self, s):
        x, y, _ = self.p[self.home_i]
        n = self.warm = s.node(T(x, y, 0))
        cream = paint(CREAM, wear=.7)
        s.add(ring(W, H, .85, .8, .12), cream, T(0, 0, .55), n)
        s.add(box(W + 3, .5, 1.5, .1), cream, T(0, -1.0, .9), n)
        s.add(snowdrift(W + 2.4, .6, 1.2, 9), snow(), T(0, -.75, .9), n)
        lf = self.lastleaf = s.node(parent=n)
        s.add(box(W - .16, H - .16, .5, .07), paint(GREEN, wear=.8), T(W / 2, H / 2, -.25), lf)
        s.add(ring(W - 3, H - 3, .45, .16, .05), paint(GREEN, wear=1.0), T(W / 2, 1.5, .05), lf)
        s.add(sphere(.42, 28), brass(), T(W - 1.05, H / 2, .42), lf)
        for text, size, y_ in (("the other", 2.0, 5.55), ("0.1%", 4.3, 2.25)):  # 99.9% of the wall was doom
            s.add(font("CaveatBrush-Regular.ttf").solid(text, size, .05, .01), paint(CREAM, wear=.25), T(W / 2, y_, .03), lf)
        Room(s, back=wood("#8d5f38", "#5d3a1e"), depth=9.95, parent=n)
        self.rooms = s.node(T(0, .06, -8.15) @ S(self.KM), n)
        self.home = living_room(s, self.rooms, 1.0, 1.0, 1.0, front=160)
        self.cal = House(s, self.rooms)
        b = self.sign = Board(s, self.rooms, 1, " 5%", " 5%")
        b.cap[0].root.show = False
        for r in b.ropes:
            r.show = False
        for x_ in (-34, 34):
            pulley(s, self.rooms, T(x_, GABLE + 3.5, 4))
        s.add(box(96, 3.4, 7, .5), wood("#6b4526", "#3c2412"), T(0, GABLE + 7, 1), self.rooms)
        self.peg = Peg(s, T(-27, 1, 122) @ R("y", 172), self.rooms, scale=11.0)
        self.nut = Nutcracker(s, T(19, 1, 118) @ R("y", 186), self.rooms, scale=5.6)
        self.leak = s.bulb((0, 5.5, -1.2), 5, "#ffb45e", .5, n, hidden=True)

        def tag(d, w, h, im):
            d.rounded_rectangle([0, 0, w, h], h * .06, fill=(240, 228, 198, 255))
            d.rounded_rectangle([h * .05, h * .05, w - h * .05, h - h * .05], h * .04, outline=(163, 40, 42, 255), width=int(h * .014))
            d.text((w / 2, h * .195), "I'm Upping My P(doom)", font=pil_font(h * .205, "Caprasimo-Regular.ttf"), fill=(150, 30, 28, 255), anchor="mm")
            f = pil_font(h * .108, "IBMPlexSans.ttf", wght=600)
            for y_, t in ((.395, "words: osmarks, MusicPerson, EleutherAI Discord, an older Claude"), (.54, "song: Claude-Pop version by deckard, made with Suno"), (.685, "every frame: Claude Opus 5.6"),
                          (.83, "prompter: justmazz, harness: omp, terminal: Tern")):
                d.text((w / 2, h * y_), t, font=f, fill=(52, 40, 34, 255), anchor="mm")

        def brag(d, w, h, im):
            gold, ink = (240, 196, 96, 255), (250, 238, 212, 255)
            d.rectangle([0, 0, w, h], fill=(112, 22, 30, 255))
            for m, k in ((.05, .016), (.085, .006)):
                d.rounded_rectangle([h * m, h * m, w - h * m, h - h * m], h * .04, outline=gold, width=int(h * k))
            d.text((w / 2, h * .25), "Every pixel is code", font=pil_font(h * .27, "Caprasimo-Regular.ttf"), fill=gold, anchor="mm")
            f = pil_font(h * .115, "IBMPlexSans.ttf", wght=600)
            for y_, t in ((.49, "no three.js, no Blender, no game engine, no video model"), (.655, f"{lines_of_code():,} lines: the toys, the light, the camera, even the renderer"),
                          (.82, "3D models downloaded: 0. Math: numpy, shapely and friends")):
                d.text((w / 2, h * y_), t, font=f, fill=ink, anchor="mm")
        # it hangs by a stick through its middle, like the sign on a store door, and the back is for showing off
        t = self.tag = s.node(parent=n)
        s.add(box(15.4, 3.9, .16, .03), paper("#f0e4c6"), parent=t)
        s.print(art(15.4, 3.9, tag, 160), 15.4, 3.9, T(0, 0, .081), t, base="#f0e4c6", rough=.85)
        s.print(art(15.4, 3.9, brag, 160), 15.4, 3.9, T(0, 0, -.081) @ R("x", 180), t, base="#70161e", rough=.6)
        s.add(cyl(.06, 16.5, .02, seg=16), wood("#8a5a34", "#55341c", axis=1), T(-8.25, 0, 0) @ R("z", -90), t)
        for x_ in (-8.25, 8.25):
            s.add(sphere(.14, 20), brass(), T(x_, 0, 0), t)
        self.cords = [(x_, s.add(cyl(.04, 1.0, 0, seg=8), cloth("#c9b485"), parent=n)) for x_ in (-8.02, 8.02)]
        self.taglamp = s.panel((-5, 6, 16), (0, -3, 1), 10, 6, 0, "#ffd9a6", n)

    def hang(self, b):
        """The tag at beat b: front, then one and a half turns to the back."""
        u = ramp(b, 358.8, 361.0)
        late = max(0.0, b - 361.0)
        turn = 540 * (1 - (1 - u) ** 2.6) + 9 * math.exp(-1.1 * late) * math.sin(3.4 * late)
        out_ = 1.9 * smooth(ramp(b, 358.5, 359.1)) * (1 - smooth(ramp(b, 360.3, 361.4)))  # away from the wall while it spins
        at = np.array((0, -3.65 + .10 * out_, 1.75 + out_))
        self.tag.m = T(*at) @ R("x", turn)
        for x, cord in self.cords:
            a, z = np.array((x, -1.2, 1.55)), at + (x, 0, 0)
            cord.m = along(a, z) @ S(1, np.linalg.norm(z - a), 1)

    def frame(self, s, b):
        v, c = self.state(b)
        self.hang(b)
        # fully open means edge-on to the lens, so no door hides the light of the next one
        full = 90 + np.degrees(np.arctan2(self.p[:, 0] - 7.95, self.dolly(b)))
        ang = full * np.degrees(np.arccos(np.clip(1 - v, -1, 1))) / 90
        ang[self.home_i] = 0
        m = hinged(self.p, 1.0, ang)
        m[self.home_i] = np.diag([0, 0, 0, 1])
        self.leaves.m = m
        top = c.argmax(1)
        for k, ink in enumerate(self.ink):  # one color of light per door
            ink.emit = c[:, k] * self.hush
            ink.m = place(self.p + (0, 4.5, -9.6), (top == k) * 1.0)
        for it, i in zip(self.nums, self.near):
            it.m = m[i] @ T(7.95, 2.75, .02)
        t = twos(b)
        early = b < 313.5
        for k, (i, nut) in enumerate(self.choir):
            nut.root.show = early
            if early:
                nut.pose(jaw=max(0, math.cos(2 * math.pi * t)), head=(8 * math.sin(k * 2 + t), -6, 0), spark=.6, at=nut.place, arms=((20 + 30 * (int(t + k) % 2), 0),) * 2)
        dark = 1 - ramp(b, 334.8, 336.2)
        self.key.power, self.rim.power = 21000 * (.05 + .95 * dark), 9000 * (.12 + .88 * dark)
        self.front.power = 60 * (1 - ramp(b, 308.2, 309.4))
        self.sheen.power = 5200 * 4200 / 100 * 1.0 * smooth(ramp(b, 308.05, 308.7)) * (1 - smooth(ramp(b, 311.0, 312.0)))
        self.word.show = b < 311.2
        # the last door
        wake = smooth(ramp(b, 335.0, 336.6))
        ajar = 10 * wake + 118 * smooth(ramp(b, 341.0, 343.4))
        self.lastleaf.m = T(-W / 2 + .08, .08, .85) @ R("y", -ajar)
        self.rooms.show = b > 334.5
        breathe(self.home, b * .7)
        self.sign.frame(b, EAVES + 9, 100)
        for i, x in enumerate(self.home["bulbs"]):
            x.emit = .75 + .5 * math.sin(b * 1.4 + i * 1.7)
        self.leak.power = 5 * wake * (1 - ramp(b, 341, 343))
        self.taglamp.power = 2.6 * smooth(ramp(b, 337.0, 339.5)) + 2.9 * smooth(ramp(b, 341, 344))
        turn = smooth(ramp(t, 345.2, 346.5))
        self.peg.pose(head=(8 * math.sin(t * .5), -14, 5 + 3 * math.sin(t * .8)), arms=((12, 12), (12, 12)), at=self.peg.place)
        self.nut.pose(jaw=.05 + .06 * turn, head=(168 * turn, -6 * (1 - turn) + 3 * turn, 0), spark=.05 + 1.0 * smooth(ramp(b, 346.3, 347.1)), at=self.nut.place)
        # camera
        hx, hy, _ = self.p[self.home_i]
        if b < 335.6:
            z = self.dolly(b) * (1 - .055 * smooth(ramp(b, 312, 335)))
            k = ramp(b, 310, 313) * (1 - smooth(ramp(b, 333, 335.6)))
            pos = np.array((math.sin((b - 312) * .24) * 105 * k, 4.5 + 46 * math.sin((b - 312) * .17) * k, z))
            tgt = np.array((0, 4.5, 0.0))
            hit = math.exp(-5 * (b - 308)) * math.sin(40 * (b - 308))
            pos[0] += .5 * hit
            near = .6 * z  # clear of the open doors
            cam = camera(pos, tgt, 28, roll=-14 * (1 - smooth(ramp(b, 308, 312.2))) + .6 * hit, focus=near if b < 311.2 else z, aperture=.05)
            self.word.m = at_lens(cam, near) @ S(near / 18)
            self.cap.frame(b)
            return cam
        u = smooth(ramp(b, 335.6, 340.7))
        z0, z1 = self.FAR * .945, 24.6 - 2.8 * smooth(ramp(b, 341, 346.5)) + 12.4 * smooth(ramp(b, 347.0, 350.4))
        z = z0 * (z1 / z0) ** u
        f = ((z - z1) / (z0 - z1)) ** .8 if z > z1 else 0.0
        down = smooth(ramp(b, 347.0, 350.4))
        tgt = np.array((hx * (1 - f), (hy + mix(4.4, 2.05, down)) * (1 - f) + 4.5 * f, 0.0))
        pos = np.array((tgt[0], tgt[1] + .4 * (1 - f), z))
        foc = mix(tgt, np.array((hx, hy + 4, mix(-3.4, -1.5, down))), smooth(ramp(b, 340.8, 342.8)))
        return camera(pos, tgt + (0, 0, -3 * (1 - f)), 28, focus=foc, aperture=.10 * (1 - f) + .02)


SHOTS = [Grow(), Hook4(), Show(), Finale()]
