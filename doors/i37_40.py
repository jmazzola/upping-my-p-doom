"""Doors 37 to 40: the loom that knew, the masked year, the ring that winds itself, and the present."""
from shapely import affinity

from film import *
from house import *
from props import *
from shapes import *
from stage import *

L = lambda n: words("line", n)

CHROME = metal("#dfe3e9", 0.09, tarnish="#a4a8b0", wear=0.0, bump=0.001)
BLACK_GLASS = mat("#07080b", 0.05, coat=1.0, coat_rough=0.03)
DARK_STEEL = metal("#4a5059", 0.46, tarnish="#4a5059", wear=0.0, bump=0.003)


def hits(t, times):
    """How many of the times have passed."""
    return sum(t >= x for x in times)


def one_frame(b):
    """The beat in the middle of the frame being exposed, so a sign never changes while the shutter is open."""
    return beat((math.floor(sec(b) * FPS) + 0.5) / FPS)


# ---------------------------------------------------------------- 37

YARN = dict(r="#b5221f", c="#f6ead0", g="#1d5a3a", k="#17131a", y="#f5b32e", a="#ee8f26", t="#1f7a7c", s="#e8b88c", h="#4fa35c", l="#9fb4c4", m="#7d828c")


def _pic(ground, w=34, h=18):
    im = Image.new("RGB", (w, h), YARN[ground])
    d = ImageDraw.Draw(im)
    d.fontmode = "1"

    def rect_(x0, y0, x1, y1, c):
        d.rectangle((x0, y0, x1, y1), fill=YARN[c])

    def dots(c, *ps):
        for p in ps:
            d.point(p, fill=YARN[c])
    return im, d, rect_, dots


def _plus(dots, c, x, y, r=1):
    dots(c, (x, y), *[(x + i * s, y) for i in range(1, r + 1) for s in (-1, 1)], *[(x, y + i * s) for i in range(1, r + 1) for s in (-1, 1)])


def pic_nut():
    im, d, q, p = _pic("g")
    q(12, 0, 21, 3, "k"), q(11, 4, 22, 4, "y"), _plus(p, "y", 16, 2), p("y", (17, 2))
    q(12, 5, 21, 14, "s")
    for x in (13, 18):  # eyes with sparks
        q(x, 6, x + 2, 8, "k"), _plus(p, "y", x + 1, 7)
    q(16, 8, 17, 9, "a")
    q(13, 10, 20, 10, "c"), q(14, 11, 19, 13, "k"), p("c", *[(x, y) for x in (14, 16, 18) for y in (11, 13)], *[(x, y) for x in (15, 17, 19) for y in (11, 13)])
    q(10, 15, 23, 17, "r"), q(16, 15, 17, 17, "y")
    for x in (5, 28):
        _plus(p, "y", x, 7, 3), p("y", (x - 1, 6), (x + 1, 6), (x - 1, 8), (x + 1, 8))
        p("c", (x - 3, 12), (x + 3, 13), (x + 3, 2), (x - 3, 3))
    return im


def pic_train():
    im, d, q, p = _pic("g")
    for x in range(34):  # the slope
        y = int(round(8 + 0.27 * x))
        q(x, y, x, 17, "c")
        if x % 3 == 0:
            p("k", (x, min(17, y + 1)))
    for i, (x, y, c) in enumerate(((1, 5, "y"), (9, 7, "a"))):
        q(x, y, x + 6, y + 2, c), p("k", (x + 1, y + 3), (x + 5, y + 3), (x + 7, y + 2))
    q(18, 8, 25, 11, "r"), q(18, 5, 21, 8, "r"), q(17, 4, 22, 4, "k"), q(19, 6, 20, 7, "y"), q(24, 5, 24, 7, "k"), q(26, 10, 26, 11, "y")
    p("k", (19, 12), (20, 12), (23, 13), (24, 13), (19, 13), (20, 13), (23, 12), (24, 12))
    q(26, 2, 28, 3, "c"), q(29, 0, 32, 1, "c"), p("c", (25, 4))
    return im


def pic_snake():
    im, d, q, p = _pic("r")
    for x in range(2, 26):
        y = 10 + 4.2 * math.sin((x - 2) / 25 * 2.5 * TAU / 1.25)
        r = 1.0 if x < 4 else 2.0
        for yy in range(18):
            if abs(yy - y) <= r + 0.8 * abs(math.cos((x - 2) / 25 * 2 * TAU)):
                p("c" if (x // 2) % 3 == 0 else "h", (x, yy))
    q(25, 4, 30, 8, "h"), q(26, 3, 29, 3, "h"), q(28, 5, 29, 6, "c"), p("k", (29, 5), (29, 6))
    p("y", (31, 8), (32, 8), (33, 7), (33, 9))
    for x, y in ((4, 2), (13, 2), (20, 15), (31, 14), (2, 15)):
        _plus(p, "c", x, y)
    return im


def pic_cat():
    im, d, q, p = _pic("r")
    q(0, 12, 19, 17, "c"), q(0, 12, 20, 12, "g")
    q(4, 6, 11, 11, "k"), q(9, 2, 15, 6, "k"), p("k", (9, 1), (9, 0), (10, 1), (15, 1), (15, 0), (14, 1))
    p("y", (11, 4), (14, 4)), p("s", (13, 5))
    q(12, 7, 19, 8, "k"), q(10, 9, 12, 11, "k"), p("k", (3, 10), (2, 9), (1, 8), (1, 7), (1, 6), (2, 5))  # paw out, tail up
    # the figure, tipping over the edge
    for i, (x0, x1, c) in enumerate(((27, 29, "t"), (26, 30, "t"), (25, 29, "s"), (24, 28, "s"), (23, 28, "a"), (22, 27, "a"), (21, 27, "a"), (21, 26, "a"))):
        q(x0, 4 + i, x1, 4 + i, c)
    p("c", (29, 2), (28, 3)), p("k", (28, 6), (26, 7))
    p("c", (23, 14), (23, 16), (26, 13), (26, 15), (29, 13), (29, 15))
    return im


def pic_clock():
    im, d, q, p = _pic("g")
    d.ellipse((8, 0, 25, 17), fill=YARN["y"])
    d.ellipse((9, 1, 24, 16), fill=YARN["c"])
    q(16, 3, 17, 9, "k"), p("k", (15, 5), (18, 5), (15, 4), (18, 4)), q(16, 8, 17, 9, "r")
    q(11, 8, 11, 9, "k"), q(22, 8, 22, 9, "k"), q(16, 14, 17, 14, "k"), p("r", (12, 4), (21, 4), (12, 13), (21, 13))
    for x in (3, 30):
        _plus(p, "y", x, 4, 2), _plus(p, "c", x, 12, 1)
    return im


def pic_ball():
    im, d, q, p = _pic("g")
    for x in range(34):
        q(x, int(round(12 + 5 * x / 33)), x, 17, "l")
    d.ellipse((14, 1, 28, 15), fill=YARN["c"])
    for x, y in ((25, 11), (24, 12), (23, 13), (26, 10), (26, 9), (22, 13), (21, 14), (25, 12), (18, 5), (19, 5), (20, 9), (21, 9), (17, 10), (23, 5)):
        p("l", (x, y))
    d.ellipse((6, 7, 11, 12), fill=YARN["c"]), q(1, 9, 3, 11, "c")
    p("l", (10, 11), (9, 12))
    for x, y in ((3, 3), (9, 2), (31, 3), (31, 9)):
        p("c", (x, y))
    return im


def pic_now():
    """The row being woven: somebody small in front of a loom."""
    im, d, q, p = _pic("c", 72, 22)
    # loom
    q(24, 1, 25, 21, "k"), q(48, 1, 49, 21, "k"), q(22, 1, 51, 2, "k"), q(22, 19, 51, 20, "k")
    for x in range(27, 48, 2):
        q(x, 3, x, 6, "l")
    q(26, 7, 47, 7, "k"), q(26, 8, 47, 18, "r")
    for x in range(26, 48):  # its own cloth has rows too
        if x % 3:
            p("g", (x, 11), (x, 15))
        if x % 4 == 0:
            p("c", (x, 9), (x + 1, 13), (x, 17))
    q(33, 7, 37, 7, "y")
    # peg
    q(12, 4, 14, 5, "r"), q(9, 6, 17, 9, "t"), q(9, 9, 17, 9, "k"), q(9, 10, 17, 13, "s"), p("k", (14, 11), (17, 11), (14, 12), (17, 12))
    q(8, 14, 18, 17, "a"), q(7, 17, 19, 21, "a"), q(18, 15, 20, 16, "a"), p("s", (21, 15), (21, 16))
    # what runs it
    q(55, 2, 62, 6, "k"), q(54, 6, 63, 6, "y"), q(55, 7, 62, 13, "l"), p("y", (57, 9), (60, 9), (57, 8), (60, 8)), q(57, 11, 60, 12, "k"), q(54, 14, 63, 21, "m"), q(50, 15, 53, 16, "k"), q(58, 14, 59, 21, "k")
    for x, y in ((3, 4), (3, 14), (68, 6), (68, 16)):
        _plus(p, "g", x, y, 2), p("r", (x, y))
    return im


def pattern():
    """The whole sweater, oldest row first: (rows, 72, 3) in linear light."""
    def sep(a, b, c):
        im, d, q, p = _pic(a, 72, 4)
        for x in range(72):
            p(b, (x, 1 + (x % 4 in (1, 2))))
            if x % 4 < 2:
                p(c, (x, 1 + (x % 4 == 0)))
        return im

    def band(ground, a, b):
        im = Image.new("RGB", (72, 18), YARN[ground])
        im.paste(a, (1, 0)), im.paste(b, (37, 0))
        return im
    rows = [sep("c", "g", "r"), band("g", pic_nut(), pic_train()), sep("c", "r", "g"), band("r", pic_snake(), pic_cat()), sep("c", "g", "r"), band("g", pic_clock(), pic_ball()), sep("r", "c", "g"), pic_now(),
            sep("g", "c", "r"), Image.new("RGB", (72, 14), YARN["r"])]
    a = np.concatenate([np.asarray(im)[::-1] for im in rows]) / 255.0  # each picture is woven from its bottom up
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


class Foretold(Door):
    """Just as foretold by Loom: the machine weaves the film so far, and the newest row is right now."""
    n, span = 37, (277.0, 281.0)
    whip_in = 0
    opens, swing = -0.45, 0.8
    slices = 5
    look = dict(ev=0.1)
    PX, ROW, LAST = 0.119, 0.107, 93  # stitch width and height, rows finished on "Loom"
    WHEEL = (5.72, 3.2, -5.70)
    NUT, SIZE = (6.33, 0.9, -7.5), 0.78

    def set(self, s, n):
        Room(s, back=BLACK_GLASS, floor=DARK_STEEL, sides=DARK_STEEL, parent=n)
        g = np.random.default_rng(370)
        spots = [T(x, y, -9.95) for x in np.arange(-7.6, 7.8, 0.36) for y in np.arange(1.0, 8.8, 0.36) if abs(x) > 4.4 and g.random() < 0.42]
        kind = g.choice(3, len(spots), p=(0.8, 0.14, 0.06))
        for k, c in enumerate(("#7fb0ff", "#ffb45e", "#7dffb0")):  # the racks it thinks with
            s.cloud(box(0.13, 0.05, 0.03, 0.01, 1), glow(c, 2.6), [m for m, q in zip(spots, kind) if q == k], n)
        for y in (4.55, 6.75):  # a shelf of yarn
            s.add(box(3.1, 0.12, 1.2, 0.03), CHROME, T(-6.35, y, -8.6), n)
            for i in range(3):
                c = (YARN["r"], YARN["g"], YARN["c"], YARN["y"])[(i + (y > 5) * 2) % 4]
                s.add(join(cyl(0.40, 1.15, 0.12), *[torus(0.40, 0.045, 28, 8).at(T(0, 0.16 + 0.105 * k, 0) @ R("x", 4 * (-1) ** k)) for k in range(9)]), cloth(c), T(-7.35 + 1.0 * i, y + 0.16, -8.5), n)
                s.add(join(cyl(0.46, 0.08, 0.02), cyl(0.46, 0.08, 0.02).at(T(0, 1.24, 0))), mat("#14161a", 0.25, coat=1), T(-7.35 + 1.0 * i, y + 0.07, -8.5), n)
        self.F, self.G = np.array([0, 7.05, -5.30]), np.array([0, 2.45, -3.20])
        self.d = (self.G - self.F) / np.linalg.norm(self.G - self.F)
        self.nn = np.array([0, self.d[2], -self.d[1]])  # out of the cloth, toward us
        self.len, self.r = np.linalg.norm(self.G - self.F), 0.78
        self.C = self.G - self.nn * self.r
        w = 72 * self.PX
        X = w / 2 + 0.45
        up = lambda t, off=0.0, x=0.0: self.F - self.d * t + self.nn * off + (x, 0, 0)
        # frame
        for x in (-X, X):
            a, b = up(-self.len - 2.2, -0.45, x), up(1.75, -0.45, x)
            s.add(box(0.42, np.linalg.norm(b - a), 0.42, 0.06), CHROME, along((a + b) / 2, b) , n)
            s.add(box(0.36, 6.4, 0.36, 0.06), CHROME, T(x, 3.2, -7.4), n)
            s.add(box(0.30, 0.36, 4.6, 0.05), CHROME, T(x, 0.6, -5.2), n)
            s.add(box(0.30, 0.3, 2.0, 0.05), CHROME, T(x, 6.2, -6.5), n)
            for t in (0.3, -2.4, -4.8):
                s.add(cyl(0.13, 0.12, 0.03, seg=6), BLACK_GLASS, T(*up(t, -0.24, x)) @ R("x", 66), n)
        s.add(cyl(0.40, w + 0.5, 0.05), cloth("#8d8168"), T(*up(1.62, -0.42, -w / 2 - 0.25)) @ R("z", -90), n)
        for x in (-w / 2 - 0.1, w / 2 + 0.1):
            s.add(cyl(0.62, 0.12, 0.03), CHROME, T(*up(1.62, -0.42, x - 0.06)) @ R("z", -90), n)
            s.add(cyl(1.02, 0.12, 0.03), CHROME, T(x - 0.06, *self.C[1:]) @ R("z", -90), n)
        s.add(cyl(self.r - 0.06, w, 0.02), cloth("#5d1717"), T(-w / 2, *self.C[1:]) @ R("z", -90), n)
        a, b = up(0, -0.035), up(-self.len, -0.035)
        s.add(box(w, self.len, 0.02, 0.005), cloth("#5d1717"), along((a + b) / 2, a), n)
        # warp
        th = [along(up(0, -0.02, (i - 35.5) * self.PX), up(1.62, -0.05, (i - 35.5) * self.PX)) for i in range(72)]
        s.cloud(capsule(0.022, 1.66, 6), cloth("#d8c9a8"), th, n)
        # stitches: every one is a little V of yarn
        lobe = lambda q: capsule(0.034, 0.172, 9).at(along((q * 0.010, -0.074, 0.0), (q * 0.052, 0.10, 0.016)) @ S(1.0, 1.0, 0.9))
        self.tint = pattern()
        self.rows = len(self.tint)
        self.yarn = s.cloud(join(lobe(-1), lobe(1)), mat("#ffffff", 0.9, sheen=0.4, bump=0.02, kind=4, spec=0.2, scale=1.6), np.repeat(np.eye(4)[None], self.rows * 72, 0), n, self.tint.reshape(-1, 3))
        g = np.random.default_rng(37)
        self.wob = g.normal(size=(self.rows, 72, 2)) * (0.006, 0.004)
        # the reed that beats, and the shuttle
        self.reed = n.node()
        s.add(box(w + 0.7, 0.24, 0.34, 0.05), CHROME, T(0, 0, 0.12), self.reed)
        s.add(box(w + 0.7, 0.16, 0.26, 0.04), CHROME, T(0, 0.78, 0.1), self.reed)
        s.cloud(box(0.022, 0.7, 0.12, 0.005, 1), steel(), [T((i - 35) * self.PX, 0.42, 0.1) for i in range(71)], self.reed)
        self.shut = n.node()
        s.add(extrude(blob([(-0.95, 0), (-0.5, 0.2), (0.5, 0.2), (0.95, 0), (0.5, -0.2), (-0.5, -0.2)]).difference(blob([(-0.42, 0), (-0.3, 0.10), (0.3, 0.10), (0.42, 0), (0.3, -0.10), (-0.3, -0.10)])), 0.26, 0.05), brass(rough=0.16), parent=self.shut)
        s.add(capsule(0.085, 0.74, 14), cloth(CREAM), T(-0.37, 0, 0) @ R("z", -90), self.shut)
        # what runs it, turning the wheel
        self.nut = Nutcracker(s, T(*self.NUT), n, self.SIZE, style="chrome", base=False)  # far enough back for the shuttle to pass his hat
        s.add(box(2.6, 0.9, 2.4, 0.06), BLACK_GLASS, T(6.45, 0.45, -7.5), n)
        self.wheel = n.node(T(*self.WHEEL))
        s.add(torus(0.70, 0.085, 48).at(R("x", 90)), brass(rough=0.16), parent=self.wheel)
        for a in range(3):
            s.add(box(1.36, 0.1, 0.08, 0.02), CHROME, R("z", 60 * a), self.wheel)
        s.add(cyl(0.17, 0.5, 0.04), BLACK_GLASS, T(0, 0, -0.3) @ R("x", 90), self.wheel)
        self.peg = Peg(s, T(-6.2, 0, -2.5) @ R("y", 66), n, scale=1.08)
        # yarn cones by the wall
        for x, z, c, h in ((-6.9, -5.6, RED, 1.0), (-5.7, -6.6, "#1d5a3a", 0.8), (-6.7, -7.8, CREAM, 1.3)):
            s.add(cyl(0.62 * h, 1.7 * h, 0.08, 0.26 * h), cloth(YARN["r"] if c == RED else c), T(x, 0.1, z), n)
            s.add(cyl(0.16 * h, 1.95 * h, 0.02, 0.1 * h), mat("#15161a", 0.3, coat=1), T(x, 0.1, z), n)
        w = L(37)
        self.caps = [Caption(s, w[:3], (1.45, 0, -0.75), 1.6, 11.4, "flip", leave=279.5, parent=n, **MACHINE),
                     Caption(s, w[3:], (1.15, 0, -0.75), 1.85, 11.4, "flip", parent=n, **MACHINE)]
        s.panel((-4.8, 8.6, 2.4), (0.6, 3.8, -4.5), 6, 3.0, 2.7, "#ffe6c8", n)
        s.panel((7.6, 7.0, -0.6), (3.5, 3.5, -6), 1.6, 4, 2.2, "#9fc0ff", n)
        s.panel((0, 8.8, -8.6), (0, 4, -8), 12, 0.8, 0.5, "#9fc0ff", n)

    def woven(self, b):
        """(rows finished, 0..1 of the way through the next pick, how far the reed has come down)."""
        k = math.floor((b - 277) * 2 + 1e-6)
        f = (b - 277) * 2 - k
        return k, f

    def play(self, s, b):
        t = twos(b)
        k, f = self.woven(b)
        done = self.LAST - 42 + 7 * k if k <= 6 else self.LAST + 7 * (k - 6)
        beat_ = into(ramp(f, 0.74, 1.0), 2)
        way = 1 if k % 2 == 0 else -1
        sx = way * mix(-5.7, 5.7, smooth(ramp(f, 0.08, 0.72)))
        row = np.arange(self.rows)[:, None] + 0.5
        x = (np.arange(72) - 35.5)[None] * self.PX
        q = (done + 7 * beat_ - row) * self.ROW                       # arc length below the fell
        seen = (row < done) | ((row < done + 7) & ((x - sx) * way < 0))
        q = np.repeat(q, 72, 1) + self.wob[..., 1]
        phi = np.maximum(0, q - self.len) / self.r
        seen = seen & (phi < 5.6)
        u = np.minimum(q, self.len)
        ca, sa = np.cos(phi)[..., None], np.sin(phi)[..., None]
        nrm = ca * self.nn + sa * self.d
        dn = ca * self.d - sa * self.nn
        p = np.where(phi[..., None] > 0, self.C + self.r * nrm, self.F + self.d * u[..., None])
        m = np.zeros((self.rows, 72, 4, 4))
        m[..., 0, 0], m[..., :3, 1], m[..., :3, 2], m[..., :3, 3], m[..., 3, 3] = 1, -dn, nrm, p, 1
        m[..., 0, 3] += x + self.wob[..., 0]
        m[..., :3, :3] *= seen[..., None, None]
        self.yarn.m = m.reshape(-1, 4, 4)
        along(self.F, self.F - self.d)
        back_ = ramp(f, 0.0, 0.14)
        lift = mix(0.18, 0.92, smooth(back_)) if f < 0.5 else mix(0.92, 0.18, beat_)
        frame = np.eye(4)
        frame[:3, 1], frame[:3, 2], frame[:3, 3] = -self.d, self.nn, self.F
        self.reed.m = frame @ T(0, lift, 0)
        self.shut.m = frame @ T(sx, 0.40, 0.30)
        # the machine and its wheel, one turn a beat
        a = -360 * (b - 277)
        self.wheel.m = T(*self.WHEEL) @ R("z", a)
        h = np.array(self.WHEEL) + (0.5 * math.cos(math.radians(a)), 0.5 * math.sin(math.radians(a)), 0)
        v = (h - self.NUT) / self.SIZE - (-1.32, 1.75 + 2.52, 0)
        up_ = ramp(t, 279.3, 280.2)
        self.nut.pose(jaw=0.12 + 0.3 * smooth(ramp(t, 279.9, 280.1)), head=(-34 - 8 * up_, 12, 0), arms=(reach(v, -1), (6, 6)), spark=0.25 + 0.75 * smooth(ramp(b, 279.7, 280.2)), look=(-12, 8), at=self.nut.place)
        nod = 6 * math.sin(t * 5.2) * (1 - ramp(t, 279.0, 279.4))
        look_up = back(ramp(t, 279.35, 280.25), 0.8)
        self.peg.pose(head=(18 + nod - 4 * look_up, mix(6, -27, look_up), 0), arms=((10, 12 + 18 * look_up), (10, 20 + 10 * look_up)), at=self.peg.place @ T(0, 0, -0.18 * look_up))
        for c in self.caps:
            c.frame(b)
        z = smooth(ramp(b, 277.0, 280.4))
        return dict(pos=mix((-0.1, 4.9, 19.6), (0.0, 5.2, 18.0), z), target=mix((0, 4.3, -3), (0.05, 3.92, -3), z), fov=25.5, focus=(0, 4.0, -3.6), aperture=0.08)


def reach(v, side, length=2.26):
    """(outward, forward) angles that bring a nutcracker's hand toward v, measured from its shoulder."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    return math.degrees(math.asin(clamp(v[0] * side, -1, 1))), math.degrees(math.atan2(v[2], -v[1]))


# ---------------------------------------------------------------- 38

MASK = "#6fa9cf"


def peg_mask():
    """A pleated surgical mask that fits a peg's head: (sheet, white seams and loops)."""
    top = lambda a: 0.525 - 0.10 * a * a
    low = lambda a: 0.10 + 0.13 * a * a
    head = lambda y: 0.74 * np.sqrt(np.clip(1 - ((y - 0.66) / 0.735) ** 2, 0.05, 1))

    def at(U, V, lift=0.0):
        a = U * 2 - 1
        y = low(a) + (top(a) - low(a)) * V
        r = np.maximum(head(y), 0.60) + 0.035 + lift + 0.075 * np.cos(a * 1.45) * np.sin(np.pi * np.clip(V, 0, 1)) ** 0.6
        r = r + 0.016 * np.sin(V * 3.5 * TAU) * np.cos(a * 1.5)
        th = np.radians(66) * a
        return r * np.sin(th), y, r * np.cos(th)
    m = sheet(at, 44, 44)
    seams = []
    e = np.linspace(0, 1, 30)
    for V in (0.0, 1.0):
        seams.append(tube(np.stack(np.broadcast_arrays(*at(e, np.full(30, V), 0.006)), 1), 0.017, 6))
    for q in (0.0, 1.0):
        seams.append(tube(np.stack(np.broadcast_arrays(*at(np.full(12, q), np.linspace(0, 1, 12), 0.004)), 1), 0.017, 6))
        x = -1 if q == 0 else 1
        a, b = np.array([at(np.array(q), np.array(1.0))]).ravel(), np.array([at(np.array(q), np.array(0.0))]).ravel()
        seams.append(tube(smooth_path([a, (x * 0.79, 0.60, 0.02), (x * 0.80, 0.42, -0.05), b], 24), 0.014, 6))
    return m, join(seams)


def nut_mask():
    """The same for a nutcracker's square face."""
    def at(U, V, lift=0.0):
        a = U * 2 - 1
        y = (0.34 + 0.12 * a * a) + (0.98 - 0.22 * a * a) * V
        z = 0.80 + (0.66 + lift) * np.cos(a * np.pi / 2) ** 0.55 * (0.80 + 0.20 * np.sin(np.pi * V)) + 0.03 * np.sin(V * 3.5 * TAU) * np.cos(a * 1.5)
        return 1.06 * a, y, z
    m = sheet(at, 50, 40)
    e = np.linspace(0, 1, 40)
    seams = [tube(np.stack(np.broadcast_arrays(*at(e, np.full(40, V), 0.01)), 1), 0.028, 6) for V in (0.0, 1.0)]
    for x in (-1, 1):
        seams.append(tube(smooth_path([(x * 1.06, 1.20, 0.80), (x * 1.10, 1.22, 0.1), (x * 1.10, 0.75, 0.05), (x * 1.06, 0.48, 0.80)], 24), 0.026, 6))
    return m, join(seams)


def crown():
    pts = [(math.radians(i * 360 / 20), 0.42 + (0.42 if i % 2 else 0.0)) for i in range(21)]
    v, f = [], []
    for a, h in pts:
        v += [(0.72 * math.sin(a), 0, 0.72 * math.cos(a)), (0.77 * math.sin(a), h, 0.77 * math.cos(a))]
    for i in range(20):
        f += [(2 * i, 2 * i + 2, 2 * i + 1), (2 * i + 1, 2 * i + 2, 2 * i + 3)]
    v = np.array(v)
    nn = v * (1, 0, 1)
    return Mesh(v, nn / np.linalg.norm(nn, axis=1, keepdims=True), f)


class Masked(Door):
    """From masked pre-training days: Christmas 2020, two meters apart, and a baby in a cradle."""
    n, span = 38, (281.0, 285.0)
    look = dict(ev=0.05, saturation=0.92, contrast=1.16, gain=(1.05, 1.0, 0.90), lift=(0.012, 0.009, 0.006), vignette=0.46)

    def set(self, s, n):
        def wall(d, w, h, im):
            np.random.default_rng(20)
            for i in range(0, 34, 2):
                d.rectangle((w * i / 34, 0, w * (i + 1) / 34, h), fill=(150, 160, 132, 110))
            for r in range(9):
                for c in range(17):
                    x, y = w * (c + 0.5) / 17, h * (r + 0.5 + 0.5 * (c % 2)) / 9
                    k = w * 0.007
                    d.polygon([(x, y - 2 * k), (x + k, y), (x - k, y)], fill=(214, 204, 170, 200))
                    d.polygon([(x, y - k), (x + 1.4 * k, y + 1.3 * k), (x - 1.4 * k, y + 1.3 * k)], fill=(214, 204, 170, 200))
        Room(s, back=paper("#a3ad92"), floor=wood("#9a7150", "#6d4b32"), sides=paint("#8b9880", wear=0.2), parent=n)
        s.print(art(16, 9, wall, 70), 16, 9, T(0, 4.5, -9.97), n, base="#a3ad92")
        s.add(box(16, 0.7, 0.16, 0.04), paint(CREAM, wear=0.5), T(0, 0.35, -9.85), n)
        # the table, much too long
        s.add(box(15.2, 0.22, 2.5, 0.06), wood("#8a5c3a", "#5a3820"), T(0, 2.2, -6.0), n)
        def hem(U, V):
            return (U - 0.5) * 15.3, 2.34 - 1.15 * V, -4.70 + 0.09 * np.sin(U * 90) * V + 0.05 * np.sin(U * 41) * V
        s.add(sheet(hem, 260, 14), cloth("#e9dcc3"), parent=n)
        s.add(box(15.3, 0.04, 2.62, 0.015), cloth("#e9dcc3"), T(0, 2.33, -6.0), n)
        s.add(box(15.32, 0.03, 0.8, 0.01), cloth("#a4433a"), T(0, 2.36, -6.0), n)
        for x in (-7, 7):
            s.add(cyl(0.2, 2.1, 0.03), wood("#8a5c3a", "#5a3820", axis=1), T(x, 0, -5.3), n)
        # yellow and black, on the floor and right over the table

        def haz(d, w, h, im):
            d.rectangle((0, 0, w, h), fill=(233, 184, 50, 255))
            k = w * 1.0
            y = -w
            while y < h + w:
                d.polygon([(0, y + w), (w, y), (w, y + k * .85), (0, y + w + k * .85)], fill=(28, 25, 24, 255))
                y += 1.7 * k
        t8, t1, tw = art(0.55, 8.6, haz, 60), art(0.55, 1.15, haz, 60), art(0.55, 2.6, haz, 60)
        for x in (-4.3, 4.3):
            s.print(t8, 0.55, 8.6, T(x, 0.012, -5.2) @ R("x", -90), n)
            s.print(tw, 0.55, 2.6, T(x, 2.385, -6.0) @ R("x", -90), n)
            s.print(t1, 0.55, 1.15, T(x, 1.77, -4.585), n)
        wide = art(0.55, 5.6, haz, 60)
        for x in (-1, 1):
            s.print(wide, 0.55, 5.6, T(x * 4.5 + x * 0.1, 0.02, -1.75) @ R("y", 90) @ R("x", -90), n)
        def apart(d, w, h, im):
            c = (92, 58, 46, 255)
            d.text((w / 2, h * .5), "2 m", font=pil_font(h * 0.78, "CaveatBrush-Regular.ttf"), fill=c, anchor="mm")
            for q in (-1, 1):
                a, b_ = w / 2 + q * w * .17, w / 2 + q * w * .47
                d.line((a, h / 2, b_, h / 2), fill=c, width=int(h * .07))
                d.line((b_ - q * h * .28, h * .26, b_, h / 2, b_ - q * h * .28, h * .74), fill=c, width=int(h * .07), joint="curve")
        gap = art(2.3, 0.62, apart, 120)
        for x in (-2.75, 2.85):
            s.print(gap, 2.3, 0.62, T(x, 1.80, -4.56), n, base="#e9dcc3")
        # chairs, far apart, and who came
        chair = join(box(0.2, 5.2, 0.2, 0.06).at(T(-0.95, 2.6, -0.8)), box(0.2, 5.2, 0.2, 0.06).at(T(0.95, 2.6, -0.8)),
                     *[box(1.8, 0.34, 0.14, 0.05).at(T(0, y, -0.8)) for y in (3.3, 4.1, 4.9)], box(2.1, 0.2, 1.8, 0.06).at(T(0, 1.5, 0)))
        cloth_mask, seams = peg_mask()
        blue, white = cloth(MASK), cloth("#f2efe6")

        def wear(p):
            s.add(cloth_mask, blue, parent=p.head)
            s.add(seams, white, parent=p.head)
            p.mouth.show = False
        self.X = (-6.15, -2.75, 2.75, 6.15)
        for x in self.X:
            s.add(chair, wood("#a8744a", "#70482a", axis=1), T(x, 0, -8.2), n)
        self.pegs = []
        for x, body, hat, yaw in ((self.X[0], "#8f6f86", "#d8cfc0", 34), (self.X[1], AMBER, "#1f5a5c", 16), (self.X[3], "#7f9474", None, -34)):
            p = Peg(s, T(x, 1.45, -7.75) @ R("y", yaw), n, body, hat or CREAM, scale=0.98, beanie=hat is not None)
            wear(p)
            if hat is None:
                s.add(crown(), paper("#d9a03a"), T(0, 1.02, -0.05) @ R("x", -8), p.head)
            self.pegs.append(p)
        # the fourth one, on a call: a real figure behind the glass
        lap = n.node(T(self.X[2], 2.38, -5.75) @ R("y", -7))
        gray = steel(c="#a9a6a0", rough=0.4)
        s.add(box(3.1, 0.12, 1.7, 0.05), gray, T(0, 0.06, 0.55), lap)
        s.cloud(box(0.17, 0.04, 0.15, 0.02), plastic("#2c2a2a"), [T(-1.2 + 0.2 * i, 0.135, 0.18 + 0.19 * j) for i in range(13) for j in range(4)], lap)
        lid = lap.node(T(0, 0.14, -0.3) @ R("x", -7))
        s.add(extrude(rect(-1.55, 0, 1.55, 2.25).difference(rect(-1.4, 0.16, 1.4, 2.1)), 0.12, 0.04), mat("#1b1a1c", 0.3, coat=0.6), T(0, 0, 0), lid)

        def screen(d, w, h, im):
            for y in range(h):
                k = y / h
                d.line([(0, y), (w, y)], fill=(int(150 - 40 * k), int(188 - 46 * k), int(214 - 50 * k), 255))
            d.rectangle((w * .06, h * .12, w * .30, h * .62), fill=(226, 238, 244, 255))
            d.line([(w * .18, h * .12), (w * .18, h * .62)], fill=(120, 150, 170, 255), width=int(w * .012))
            d.line([(w * .06, h * .37), (w * .30, h * .37)], fill=(120, 150, 170, 255), width=int(w * .012))
        s.print(art(3.4, 2.5, screen, 80), 3.4, 2.5, T(0, 1.15, -1.0), lid, emit="#ffffff", glow=0.8)
        for x in (-1.5, 1.5):
            s.add(box(0.1, 2.2, 1.0, 0.02), mat("#2a3946", 0.8), T(x, 1.13, -0.52), lid)
        s.add(box(3.1, 0.1, 1.0, 0.02), mat("#2a3946", 0.8), T(0, 0.08, -0.52), lid)
        self.call = Peg(s, T(0.1, -1.22, -0.55), lid, "#b0564a", "#e0d2b4", scale=0.74, arms=False)
        wear(self.call)

        def mute(d, w, h, im):
            d.ellipse((0, 0, w, h), fill=(203, 62, 48, 255))
            d.rounded_rectangle((w * .40, h * .2, w * .60, h * .58), w * .1, fill=(255, 255, 255, 255))
            d.arc((w * .30, h * .3, w * .70, h * .70), 0, 180, fill=(255, 255, 255, 255), width=int(w * .06))
            d.line((w * .5, h * .7, w * .5, h * .82), fill=(255, 255, 255, 255), width=int(w * .06))
            d.line((w * .22, h * .2, w * .78, h * .8), fill=(255, 255, 255, 255), width=int(w * .08))
        s.print(art(0.44, 0.44, mute, 160), 0.44, 0.44, T(1.08, 0.44, 0.07), lid, emit="#ffffff", glow=0.5)
        # plates, candles, sanitizer with a bow
        plate = lathe(fillet([(0, 0), (0.45, 0), (0.75, 0.12), (0.72, 0.15), (0.42, 0.05), (0, 0.05)], 0.02, 3), 48)
        for x in self.X[:2] + self.X[3:]:
            s.add(plate, ceramic("#eee6d6"), T(x, 2.38, -5.75), n)
            s.add(sphere(0.24, 20, 1, .6, 1), ginger(), T(x, 2.5, -5.75), n)
        self.flames = [candle(s, h, 0.17, T(x, 2.36, -6.3), n, power=0.65)[1:] for x, h in ((-5.0, 1.2), (-3.75 + 0.1, 0.9), (5.0 - 0.15, 1.15))]
        bot = n.node(T(-0.95, 2.36, -5.5))
        s.add(lathe(fillet([(0, 0), (0.30, 0), (0.30, 0.75), (0.1, 0.95), (0.1, 1.05), (0, 1.05)], [0, .05, .16, .04, .02, 0], 4), 32), mat("#cfe6ee", 0.1, coat=1, transl=0.2), parent=bot)
        s.add(join(cyl(0.12, 0.14, 0.02).at(T(0, 1.05, 0)), box(0.4, 0.09, 0.14, 0.03).at(T(0.1, 1.27, 0)), cyl(0.04, 0.12, 0.01).at(T(0, 1.15, 0))), plastic("#f3f0e8"), parent=bot)
        for a in (-1, 1):
            s.add(tube(smooth_path([(0, 0, 0), (a * .22, .16, 0), (a * .32, 0, 0), (a * .2, -.1, 0), (0, 0, 0)], 24), 0.05, 8, flat=.35), cloth("#a4433a"), T(0, 0.72, 0.31), bot)
        # the tree: a year's supply
        ply = paper("#f5f0e6")
        roll = lathe(fillet([(0.17, 0), (0.45, 0), (0.45, 0.74), (0.17, 0.74), (0.17, 0.0)], [0, .05, .05, .02, 0], 3), 28)
        core = lathe([(0.15, 0.01), (0.17, 0.01), (0.17, 0.745), (0.15, 0.745), (0.15, 0.01)], 20, wear=False)
        g = np.random.default_rng(12)
        ms = []
        for k, (c, r) in enumerate(((10, 1.62), (9, 1.42), (8, 1.24), (7, 1.05), (6, 0.90), (4, 0.64), (3, 0.50), (1, 0.0))):
            for i in range(c):
                a = TAU * (i + 0.5 * (k % 2)) / c + 0.3
                ms.append(T(r * math.cos(a), k * 0.745, r * math.sin(a)) @ R("y", g.uniform(0, 360)) @ R("z", g.uniform(-1.5, 1.5)))
        tree = n.node(T(0, 1.65, -8.05) @ S(1.02))
        s.add(box(3.9, 1.7, 2.6, 0.06), wood("#8a5c3a", "#5a3820"), T(0, 0.86, -8.2), n)
        s.cloud(roll, ply, ms, tree)
        s.cloud(core, paper("#a98a66"), ms, tree)
        s.add(sheet(lambda U, V: (0.42 * (U - 0.5) + 0.62, 3.0 - 1.5 * V, 0.99 + 0.12 * np.sin(V * 5) + 0.25 * V), 6, 24), ply, parent=tree)
        turns = [(1.0 * (2.1 - 1.7 * f) * math.sin(f * 4.2 * TAU), 0.35 + 5.1 * f, (2.1 - 1.7 * f) * math.cos(f * 4.2 * TAU)) for f in np.linspace(0, 1, 60)]
        string_lights(s, turns, 44, 0.075, ("#ffb45e", "#ff8a5e", "#ffd98a"), tree, 9, wire="#5d6b4c")
        s.add(extrude(star(0.80, 0.36), 0.2, 0.05), foil("#e3b04a", 0.2), T(0, 6.55, 0.05), tree)
        s.bulb((0, 6.0, 1.1), 0.14, "#ffcf87", 0.1, tree, hidden=True)
        # 2020, on both sides of the star
        line = lambda x0, x1: smooth_path([(x0, 8.35, -9.3), ((x0 + x1) / 2, 7.55, -9.3), (x1, 8.35, -9.3)], 40)
        for x0, x1 in ((-7.4, -1.5), (1.5, 7.4)):
            p = line(x0, x1)
            s.add(tube(p, 0.03, 6), cloth("#efe2c6"), parent=n)
            for i, ch in enumerate(" 20 "):
                c = ("#a4433a", "#efe2c6", "#efe2c6", "#c08a3c")[i]
                tri = Polygon([(-0.62, 0), (0.62, 0), (0, -1.55)])
                u = p[int((0.14 + 0.24 * i) * 39)]
                s.add(extrude(tri, 0.04, 0.01), felt(c), T(*u) @ R("z", (-9, -4, 4, 9)[i]), n)
                if ch.strip():
                    s.add(font().solid(ch, 1.0, 0.05, 0.01), felt("#4b2a22" if c == "#efe2c6" else "#f6ead0"), T(u[0], u[1] - 0.86, u[2] + 0.05) @ R("z", (-9, -4, 4, 9)[i]), n)

        def sampler(d, w, h, im):
            d.rectangle((0, 0, w, h), fill=(240, 230, 208, 255))
            f = pil_font(h * 0.27, "CaveatBrush-Regular.ttf")
            d.text((w / 2, h * 0.32), "Merry", font=f, fill=(150, 52, 44, 255), anchor="mm")
            d.text((w / 2, h * 0.66), "[MASK]", font=pil_font(h * 0.22), fill=(58, 92, 74, 255), anchor="mm")
        s.print(art(2.5, 1.7, sampler, 110), 2.5, 1.7, T(4.45, 5.75, -9.82), n)
        s.add(ring(2.5, 1.7, 0.16, 0.2, 0.05), wood("#7b4f2f", "#4c2f1b"), T(4.45, 4.90, -9.85), n)
        # window: a blue evening nobody goes out in
        win = n.node(T(-4.45, 4.6, -9.85))

        def dusk(d, w, h, im):
            for y in range(h):
                k = y / h
                d.line([(0, y), (w, y)], fill=(int(56 + 70 * k), int(76 + 74 * k), int(120 + 50 * k), 255))
            g = np.random.default_rng(4)
            for x, y, r in zip(g.random(60) * w, g.random(60) * h, g.uniform(.004, .014, 60) * w):
                d.ellipse((x - r, y - r, x + r, y + r), fill=(236, 240, 248, 255))
        s.print(art(2.3, 2.3, dusk, 100), 2.3, 2.3, T(0, 1.15, 0.03), win, emit="#ffffff", glow=0.9)
        s.add(ring(2.3, 2.3, 0.2, 0.26, 0.05), paint(CREAM, wear=0.5), parent=win)
        s.add(join(box(0.1, 2.3, 0.1, 0.02).at(T(0, 1.15, 0.08)), box(2.3, 0.1, 0.1, 0.02).at(T(0, 1.15, 0.08))), paint(CREAM, wear=0.5), parent=win)
        # the cradle
        self.crib = n.node()
        c = self.crib
        oak = wood("#c08a57", "#8a5a34")
        headb = arch(2.5, 1.55).difference(blob([(0, 1.45), (.34, 1.85), (.28, 2.12), (.1, 2.12), (0, 1.98), (-.1, 2.12), (-.28, 2.12), (-.34, 1.85)]))
        s.add(extrude(headb, 0.2, 0.05), oak, T(0, 0.35, -1.45) @ R("x", -12), c)
        s.add(extrude(rect(-1.25, 0, 1.25, 0.62).buffer(0.12).difference(affinity.scale(blob([(0, -.75), (.72, .05), (.62, .62), (.22, .66), (0, .38), (-.22, .66), (-.62, .62), (-.72, .05)]), .32, .32, origin=(0, 0)).buffer(0)), 0.2, 0.05), oak, T(0, 0.35, 1.25) @ R("x", 10), c)
        for x in (-1, 1):
            s.add(box(0.16, 0.95, 2.8, 0.05), wood("#c08a57", "#8a5a34", axis=2), T(x * 1.28, 0.75, -0.1) @ R("z", -x * 9), c)
        rock = [Polygon([(1.9 * math.sin(a), 0.30 - 1.9 + 1.9 * (1 - math.cos(a)) + 1.45) for a in np.linspace(-.8, .8, 24)] + [(1.6 * math.sin(a), 0.62 - 1.9 + 1.6 * (1 - math.cos(a)) + 1.45) for a in np.linspace(.8, -.8, 24)])]
        for z in (-1.1, 1.0):
            s.add(extrude(rock[0].buffer(0), 0.22, 0.05), oak, T(0, 0.12, z), c)
        s.add(sphere(1.0, 32, 0.98, 0.42, 0.62), cloth("#f3ead8"), T(0, 1.45, -0.95) @ R("x", 40), c)
        self.baby = Nutcracker(s, T(0, 0.55, 0.35) @ R("x", -30), c, 0.40, base=False, lever=False)
        self.baby.beard.show = False
        a_, b_ = nut_mask()
        s.add(a_, blue, parent=self.baby.neck)
        s.add(b_, white, parent=self.baby.neck)
        lids = paint("#e2ab82", wear=0.0, axis=1)
        self.lids = [s.add(sphere(0.272, 28), lids, parent=e) for e in self.baby.eyes]
        quilt = sheet(lambda U, V: ((U - 0.5) * 2.55 * (1 - 0.05 * V), 1.02 + 0.55 * np.sin(np.pi * U) ** 0.7 * (0.75 + 0.35 * V) + 0.62 * V + 0.30 * V ** 4 + 0.03 * np.sin(U * 30) * np.sin(V * 22), 1.18 - 1.45 * V), 60, 50)
        s.add(quilt, checks("#a4433a", "#ead9b8", 10, 7, rough=0.95, sheen=0.4), parent=c)
        s.add(box(2.45, 1.0, 2.6, 0.1), cloth("#8a5a34"), T(0, 0.75, -0.1), c)
        w = L(38)
        self.caps = [Caption(s, w[:2], (0, 0, -0.75), 1.75, 13.0, "pop", leave=282.5, parent=n, **MACHINE),
                     Caption(s, w[2:], (0, 0, -0.75), 1.75, 12.8, "pop", parent=n, space=0.5, **MACHINE)]
        s.panel((-6.0, 8.7, 2.6), (0.5, 2.2, -4.5), 5, 3, 2.5, "#ffd2a0", n)
        s.panel((7.6, 6.5, 0.8), (0, 3, -6), 2.5, 4, 0.6, "#ffc79a", n)
        s.bulb((0.6, 7.9, -2.6), 1.1, "#ffd9a8", 0.4, n, hidden=True, spot=(14, 30), aim=(-0.10, -1, -0.12))

    def play(self, s, b):
        t = twos(b)
        self.crib.m = T(0, 0.42, -2.85) @ R("z", 3.2 * math.sin((t - 281) * math.pi)) @ S(1.14)
        blink = any(x <= t < x + 0.26 for x in (281.95, 283.0, 283.45, 284.15))
        for e in self.lids:
            e.show = blink
        self.baby.pose(head=(8 * math.sin((t - 281) * 1.6), 8, 5 * math.sin((t - 281) * math.pi)), arms=((10, 10), (10, 10)), look=(10 * math.sin(t * 1.4), 0), spark=0.02, at=self.baby.place)
        self.baby.neck.m = self.baby.neck.m @ S(1.42)
        for e in self.baby.eyes:
            e.m = e.m @ S(1.28)
        wave = 1.0 if 282.4 < t < 284.3 else 0.2
        self.pegs[0].pose(head=(12, 12 + 3 * math.sin(t * 2.2), 5), arms=((8, 25), (12, 40)), at=self.pegs[0].place)
        self.pegs[1].pose(head=(10, 14, -6 + 2 * math.sin(t * 2.7)), arms=((8, 25), (118 + 16 * wave * math.sin(t * 9), 12)), at=self.pegs[1].place)
        self.pegs[2].pose(head=(-10, 12, -5 + 3 * math.sin(t * 1.9)), arms=((14, 38), (8, 25)), at=self.pegs[2].place)
        self.call.pose(head=(-16 + 5 * math.sin(t * 2.4), 8, 5 * math.sin(t * 3.1)), at=self.call.place)
        for i, (fl, lamp) in enumerate(self.flames):
            f = flicker(b, i)
            lamp.power = 0.65 * f
            fl.m = T(*fl.m[:3, 3]) @ S(1, 0.9 + 0.15 * f, 1) @ R("z", 5 * math.sin(b * 5 + i * 2))
        for c in self.caps:
            c.frame(b)
        z = smooth(ramp(b, 281.4, 284.5))
        return dict(pos=mix((0.0, 5.3, 20.0), (0.0, 5.0, 16.2), z), target=mix((0, 4.35, -3), (0.0, 3.55, -3), z), fov=25.5, focus=mix((0, 3, -4.0), (0, 3, -2.9), z), aperture=0.09)


# ---------------------------------------------------------------- 39


class Upgrade(Door):
    """To recursive self-upgrade: eight nutcrackers wind each other up in a ring, and every beat they get better."""
    n, span = 39, (285.0, 289.5)
    slices = 8
    look = dict(ev=0.2)
    STEPS = (286.0, 286.5, 287.0, 287.5, 288.0)
    START = (0, 0, 1, 2, 3, 3, 4, 5)
    RING, K = 3.42, 0.455

    def set(self, s, n):
        Room(s, back=mat("#16283c", 0.5), floor=mat("#0c1017", 0.3, coat=0.6), sides=mat("#16283c", 0.5), depth=12.0, parent=n)
        self.top = n.node(T(0, 0.45, -5.75) @ R("x", 7))
        s.add(cyl(4.85, 0.36, 0.06, seg=128), BLACK_GLASS, T(0, -0.36, 0), self.top)
        s.add(torus(4.86, 0.05, 128), CHROME, T(0, -0.16, 0), self.top)
        self.ring = self.top.node()
        for r in (2.3, 4.5):
            s.add(torus(r, 0.022, 120), glow("#8fb8ff", 1.2), T(0, 0.01, 0), self.top)
        # six grades of finish, from the workshop floor to flawless
        W_ = lambda c, w, **k: paint(c, wear=w, axis=1, **k)
        M_ = lambda c, r, t="#6b6e72", w=0.1: metal(c, r, axis=1, tarnish=t, wear=w)
        self.grades = dict(
            red=[W_("#8d4a3a", 1.5, rough=0.8, coat=0.0), W_(RED, 0.6), M_("#c9703f", 0.30, "#6b3a22", 0.4), M_("#d8a545", 0.20, "#8a6a2c", 0.2), M_("#8f969f", 0.24), M_("#d3d6dc", 0.10)],
            white=[W_("#b7a688", 1.5, rough=0.8, coat=0.0), W_("#efe6d3", 0.6), M_("#e0b08a", 0.30), M_("#efd79a", 0.2), M_("#b9bec6", 0.22), M_("#eceef2", 0.08)],
            black=[W_("#4a3d36", 1.5, rough=0.8, coat=0.0), W_("#1b1a1f", 0.6), M_("#5a3a2a", 0.35), M_("#6b542a", 0.25), M_("#5b616a", 0.30), M_("#cfd4dc", 0.07)],
            gold=[iron(), brass(), brass(rough=0.2), M_("#f0cf86", 0.14), M_("#d9dce0", 0.18), M_("#e8c98a", 0.08)],
            skin=[W_("#b98d68", 1.4, rough=0.8, coat=0.0), W_("#e8b48c", 0.4), M_("#e3a980", 0.32), M_("#ecc878", 0.24), M_("#c4c9d0", 0.26), ceramic_face()],
            hair=[felt("#a39a8a"), felt("#f1ede4"), M_("#f0cdb0", 0.3), M_("#f5e3b2", 0.22), M_("#dfe2e6", 0.2), M_("#f2f4f7", 0.14)],
            plume=[felt("#6b4238"), felt(RED), felt("#c9703f"), felt("#d8a545"), felt("#9aa2ad"), felt("#f4f6fa")])
        role = {s.mat(m): r for r, m in (("red", paint(RED, wear=0.42, axis=1)), ("white", paint("#efe6d3", wear=0.42, axis=1)), ("black", paint("#1b1a1f", wear=0.42, axis=1)), ("gold", brass()),
                                         ("skin", paint("#e8b48c", wear=0.25, axis=1)), ("hair", felt("#f1ede4")), ("plume", felt(RED)))}
        self.grades = {r: [s.mat(m) for m in v] for r, v in self.grades.items()}
        bow = unary_union([Polygon([(x + 0.40 * math.cos(a), 0.40 * math.sin(a)) for a in np.linspace(0, TAU, 40)]) for x in (-0.46, 0.46)] + [rect(-0.3, -0.16, 0.3, 0.16)])
        bow = bow.difference(unary_union([Polygon([(x + 0.19 * math.cos(a), 0.19 * math.sin(a)) for a in np.linspace(0, TAU, 28)]) for x in (-0.5, 0.5)]))
        # unit lengths: the follower's inner hand comes to P, the leader's key reaches back to the same point
        chord = 2 * self.RING / self.K * math.sin(math.radians(22.5))
        u = np.array([math.sin(math.radians(22.5)), 0, math.cos(math.radians(22.5))])
        self.P = u * 2.55 + (0, 3.95, 0)
        self.e1 = np.array([u[2], 0, -u[0]])
        far = chord - 2.55
        bow = affinity.scale(bow, 1.5, 1.5, origin=(0, 0))
        key = join(cyl(0.17, far - 0.9, 0.03, seg=20).at(T(0, 0, -0.9) @ R("x", -90)), cyl(0.26, 0.2, 0.04, seg=24).at(T(0, 0, -1.05) @ R("x", -90)), extrude(bow, 0.28, 0.06).at(T(0, 0, -far)))
        self.nuts = []
        for i in range(8):
            m = R("y", 45 * i) @ T(self.RING, 0, 0) @ R("y", 180)
            nut = Nutcracker(s, m, self.ring, self.K, base=False)
            hub = nut.body.node(T(0, 3.95, 0) @ R("y", -22.5))
            kn = hub.node()
            s.add(key, brass(), parent=kn)
            items, stack = [], [nut.root]
            while stack:
                q = stack.pop()
                items += [(it, role[it.mat]) for it in q.items if it.mat in role]
                stack += q.kids
            self.nuts.append((nut, kn, items, self.START[i]))
        # the practical: a bulb that lives off the loop
        s.add(lathe(fillet([(0, 0), (0.7, 0), (0.62, 0.25), (0.2, 0.45), (0.16, 2.2), (0.34, 2.45), (0.34, 2.75), (0, 2.75)], 0.06, 4), 40), CHROME, parent=self.top)
        gl = self.top.node(T(0, 2.7, 0))
        s.add(lathe(fillet([(0.26, 0), (0.30, 0.25), (0.82, 1.15), (0.55, 1.95), (0, 2.12)], [0, .2, .6, .5, 0], 8), 48, 180), glass(), parent=gl)
        self.fil = s.add(tube(smooth_path([(-0.2, 0.2, 0), (-0.26, 0.95, 0), (-0.13, 1.25, 0), (-0.04, 0.95, 0), (0.04, 1.25, 0), (0.13, 0.95, 0), (0.26, 1.25, 0), (0.2, 0.2, 0)], 60), 0.035, 8), glow("#ffc873", 40, camera_only=True), parent=gl)
        self.lamp = s.bulb((0, 1.1, 0), 1.0, "#ffbf6e", 0.22, gl, hidden=True)
        # nothing is plugged in
        cord = smooth_path([(4.55, 0.16, -4.9), (5.5, 0.08, -5.5), (6.4, 0.08, -5.0), (6.0, 0.08, -4.2), (5.3, 0.08, -4.0), (5.3, 0.08, -3.4), (6.0, 0.10, -3.2)], 90)
        s.add(tube(cord, 0.075, 10), plastic("#e8e4da"), parent=n)
        plug = n.node(T(6.0, 0.24, -3.2) @ R("y", -14) @ R("z", -90))
        s.add(join(cyl(0.24, 0.62, 0.07, 0.19), *[box(0.07, 0.42, 0.12, 0.02).at(T(0, 0.8, z)) for z in (-0.11, 0.11)]), plastic("#e8e4da"), parent=plug)
        # which version they are on
        sign = n.node(T(-5.45, 3.75, -11.1) @ R("y", 14) @ R("x", -14) @ S(0.92))
        s.add(box(3.5, 1.75, 0.3, 0.05), CHROME, T(0, 0, -0.18), sign)
        s.add(box(3.2, 1.45, 0.06, 0.02), BLACK_GLASS, parent=sign)
        self.version = []
        for at, v in ((0, "v1"), (286, "v2"), (286.5, "v3"), (287, "v4"), (287.5, "v5"), (288, "v6"), (288.35, "v12"), (288.7, "v144")):
            im = art(3.0, 1.3, lambda d, w, h, _: d.text((w / 2, h * 0.48), v, font=pil_font(h * 0.95), fill=(255, 190, 96, 255), anchor="mm"), 100)
            self.version.append((at, s.print(im, 3.0, 1.3, T(0, 0, 0.045), sign, base="#07080b", emit="#ffffff", glow=1.6)))
        w = L(39)
        self.sill = n.node(T(0, 0.05, -0.55))
        self.caps = [Caption(s, w[:2], (0, 0, 0), 1.7, 11.6, "flip", leave=287.0, parent=self.sill, **MACHINE),
                     Caption(s, w[2:], (0, 0, 0), 1.8, 11.8, "flip", parent=self.sill, **MACHINE)]
        s.panel((-6.5, 8.6, -1.5), (0, 1.5, -5.7), 5, 6, 6.0, "#ffe2c0", n)
        s.panel((7.4, 7.4, -6), (0, 2, -5.7), 1.6, 8, 5.0, "#8fb4ff", n)
        s.panel((1.0, 8.9, -0.9), (0, 1.5, -6.2), 11, 1.2, 5.0, "#e6eeff", n)

    def play(self, s, b):
        q = b - 285
        step = hits(b, self.STEPS)
        last = max([x for x in self.STEPS if x <= b], default=None)
        turn = 24 * q + 5.5 * q * q
        key = 150 * q + 70 * q * q
        big = 1 + 0.07 * spring(b - 288.0, 1.3, 3.0)
        self.ring.m = R("y", turn - 57) @ S(big)
        pop = 0.10 * math.exp(-7 * (b - last)) if last else 0
        for i, (nut, kn, items, g0) in enumerate(self.nuts):
            g = min(5, g0 + step)
            for it, r in items:
                it.mat = self.grades[r][g]
            a = math.radians(key)
            hand = self.P + 0.62 * (math.cos(a) * self.e1 + np.array([0, math.sin(a), 0]))
            sh = np.array([1.32, 1.75 + 2.52, 0])
            inner = reach(hand - sh, 1)
            outer = reach(hand - (sh * (-1, 1, 1)) + (0, -0.2, 0.6), -1)
            grew = g0 + step <= 5
            nut.pose(head=(20, 4 * math.sin(a), 0), arms=(outer, inner), jaw=0.08 + 0.25 * (g == 5), spark=(g / 5) ** 2 * 0.8, at=nut.place @ S(1 + pop * grew, 1 + pop * 1.5 * grew, 1 + pop * grew))
            kn.m = R("z", key)
        k = (q / 3) if q < 3 else 1.0
        self.lamp.power = mix(0.5, 3.2, smooth(k)) + 0.5 * math.exp(-4 * max(0, b - 288)) * (b > 288)
        self.fil.emit = mix(0.15, 1.0, smooth(k))
        now = max(at for at, _ in self.version if at <= one_frame(b))
        for at, it in self.version:
            it.show = at == now
        self.sill.m = T(0, 0.05, -0.55) @ R("x", -26)
        for c in self.caps:
            c.frame(b)
        z = smooth(ramp(b, 285.2, 288.6))
        return dict(pos=mix((1.7, 14.4, 17.6), (0.5, 14.7, 16.9), z), target=mix((0.05, 2.35, -4.6), (0, 2.35, -4.6), z), fov=mix(21.5, 22.2, z), focus=(0, 2.6, -4.6), aperture=0.10)


# ---------------------------------------------------------------- 40


class Ilya(Door):
    """What did Ilya see? He looks in the box. We almost do."""
    n, span = 40, (289.5, 301.6)
    look = dict(ev=0.15, vignette=0.5, bloom=0.08)
    warm, cool = 0.25, 0.4
    extra = 1.5
    BX, BZ, BW, Y0, HB = 1.55, -5.5, 4.6, 1.0, 2.5  # present: center, width, plinth top, body height
    CLAP = 295.5

    def set(self, s, n):
        Room(s, back=DARK_STEEL, floor=mat("#0d0f13", 0.16, coat=0.8), sides=DARK_STEEL, parent=n)
        for x in (-6, -3, 0, 3, 6):  # panel seams
            s.add(box(0.05, 9, 0.03, 0.01), mat("#050608", 0.8), T(x, 4.5, -9.985), n)
        s.cloud(sphere(0.07, 12), CHROME, [T(x + q, y, -9.97) for x in (-6, -3, 0, 3, 6) for q in (-.25, .25) for y in (0.5, 3.2, 5.9, 8.5)], n)
        s.fog = (0.0035, 0.0035, 0.0038)
        bx, bz, y0, hb, h = self.BX, self.BZ, self.Y0, self.HB, self.BW / 2
        s.add(box(6.9, 0.55, 6.4, 0.05), steel(c="#7f868f", rough=0.3), T(bx, 0.27, bz), n)
        s.add(box(6.0, 0.46, 5.6, 0.05), steel(c="#9aa1aa", rough=0.24), T(bx, 0.77, bz), n)
        # the present: a hollow box
        def wrap(d, w, hh, im):
            for r in range(9):
                for c in range(14):
                    x, y = w * (c + 0.5 + 0.5 * (r % 2)) / 14, hh * (r + 0.5) / 9
                    k = w * 0.011
                    d.polygon([(x + k * (1 if i % 2 == 0 else 0.4) * math.cos(TAU * i / 8), y + k * (1 if i % 2 == 0 else 0.4) * math.sin(TAU * i / 8)) for i in range(8)], fill=(222, 176, 92, 235))
        im = art(4.6, 2.5, wrap, 90)
        red = paper("#a01f28")
        inside = mat("#8a5416", 0.75)
        self.box = n.node(T(bx, y0, bz))
        for a in range(4):
            q = R("y", 90 * a)
            s.add(box(2 * h, hb, 0.10, 0.03), red, q @ T(0, hb / 2, h - 0.05), self.box)
            s.add(box(2 * h - 0.22, hb - 0.02, 0.03, 0.01), inside, q @ T(0, hb / 2, h - 0.12), self.box)
            s.print(im, 2 * h - 0.1, hb - 0.06, q @ T(0, hb / 2, h + 0.004), self.box, base="#a01f28")
        s.add(box(2 * h - 0.1, 0.08, 2 * h - 0.1, 0.02), inside, T(0, 0.05, 0), self.box)
        self.haze = s.add(box(2 * h - 0.3, 0.02, 2 * h - 0.3, 0.005), glow("#ffae3c", 3.2, camera_only=True), T(0, 0.30, 0), self.box)
        # lid, hinged at the bottom of its right-hand lip
        lw, lip = self.BW + 0.26, 0.62
        self.lid = n.node()
        s.add(box(lw, 0.14, lw, 0.04), red, T(-lw / 2, lip + 0.05, 0), self.lid)
        s.add(box(lw - 0.2, 0.02, lw - 0.2, 0.005), inside, T(-lw / 2, lip - 0.03, 0), self.lid)
        for a in range(4):
            s.add(box(lw, lip, 0.10, 0.03), red, T(-lw / 2, lip / 2, 0) @ R("y", 90 * a) @ T(0, 0, lw / 2 - 0.05), self.lid)
            s.add(box(lw - 0.2, lip - 0.04, 0.012, 0.004), inside, T(-lw / 2, lip / 2, 0) @ R("y", 90 * a) @ T(0, 0, lw / 2 - 0.108), self.lid)
        self.hinge = np.array([bx + lw / 2, y0 + hb - lip + 0.06, bz])
        # the line of gold that stays
        seam = join(*[box(2 * h + 0.10, 0.055, 0.05, 0.01).at(R("y", 90 * a) @ T(0, 0, h + 0.03)) for a in range(4)])
        self.line = s.add(seam, glow("#ffb83f", 11, camera_only=True), T(0, hb - lip + 0.03, 0), self.box)
        self.leak = [s.bulb((x, hb - lip - 0.05, z), 0.0, "#ffb347", 0.45, self.box, hidden=True) for x, z in ((-h - 0.6, 0.8), (1.2, h + 1.0))]
        # light inside, chopped by something turning that nobody may see
        self.core = self.box.node(T(-0.5, 1.15, 0.2))
        self.gold = s.bulb((0, 0, 0), 8.0, "#ffbe55", 0.13, self.core, hidden=True)
        self.kiss = s.bulb((-1.0, 2.35, 0.9), 0.0, "#ffbf62", 0.45, self.box, hidden=True)  # the soft part, for his face
        self.vane = self.core.node()
        g = np.random.default_rng(40)
        s.cloud(box(0.10, 1.5, 0.02, 0.005, 1), mat("#000000"), [R("y", a) @ T(0, 0.45, 0.62) @ R("x", -38) @ R("z", g.uniform(-25, 25)) for a in np.arange(0, 360, 40)], self.vane, mask=4)
        # ribbon: undone at first, then it ties itself. Each pose is a replacement piece, as in stop motion.
        silk = cloth("#efe2c4", coat=0.35)
        top = hb + 0.16
        A = [(h + .06, .07), (h + .5, .34), (h + .85, .12), (h + 1.1, -.30), (h + 1.35, -.42), (h + 1.7, -.30), (h + 2.0, -.44)]
        B = [(h + .06, .07), (h + .9, .8), (h + 1.5, 2.2), (h + 1.2, 3.7), (h + 0.2, 4.5), (h - 1.0, 4.4), (h - 1.7, 3.7)]
        C = [(h + .06, .07), (h + .06, 0.9), (h + .08, hb - lip - .08), (h + .20, hb - lip + .05), (h + .20, top - .12), (h + .08, top + .02), (h * .5, top + .03), (0, top + .05)]
        path = lambda P: smooth_path([(x, y, 0) for x, y in P], 46)
        A, B, C = path(A), path(B), path(C)
        poses = [A] + [mix(A, B, u) for u in (.3, .7, 1.0)] + [mix(B, C, u) for u in (.4, .8, 1.0)]
        self.ties = []
        for p in poses:
            m = tube(p, 0.30, 12, flat=0.09)
            self.ties.append([s.add(m, silk, R("y", 90 * a), self.box) for a in range(4)])
        self.bow = self.box.node(T(0, top + 0.05, 0))
        self.loops = []
        for a, k in ((14, 1.0), (166, 1.0), (62, 0.74), (126, 0.74)):
            r = 1.25 * k
            p = smooth_path([(0, 0, 0), (r * .7, r * .62, 0), (r * 1.3, r * .62, 0), (r * 1.28, r * .10, 0), (r * .6, 0.02, 0), (0, 0, 0)], 46)
            q = self.bow.node()
            s.add(tube(p, 0.40, 14, flat=0.08), silk, parent=q)
            self.loops.append((q, a))
        for a in (38, 146):
            q = self.bow.node()
            s.add(tube(smooth_path([(0, 0.02, 0), (0.8, 0.12, 0), (1.6, 0.03, 0), (2.25, 0.02, 0)], 30), 0.27, 12, flat=0.10), silk, parent=q)
            self.loops.append((q, a))
        self.knot = s.add(sphere(0.32, 24, 1, .75, 1), silk, T(0, 0.12, 0), self.bow)

        def tag(d, w, hh, im):
            d.rounded_rectangle((0, 0, w, hh), hh * .12, fill=(244, 235, 212, 255))
            d.ellipse((w * .045, hh * .42, w * .105, hh * .42 + w * .06), fill=(60, 40, 30, 255))
            d.text((w * .55, hh * .49), "To: Ilya", font=pil_font(hh * 0.60, "CaveatBrush-Regular.ttf"), fill=(52, 28, 26, 255), anchor="mm")
        self.tag = n.node(T(bx - 1.1, y0 + 0.92, bz + h + 0.12) @ R("z", 7) @ R("x", -4))
        s.add(box(2.7, 1.2, 0.05, 0.02), paper("#f4ebd4"), T(0, 0, -0.03), self.tag)
        s.print(art(2.7, 1.2, tag, 160), 2.7, 1.2, T(0, 0, 0.004), self.tag, base="#f4ebd4")
        s.add(tube(smooth_path([(-1.14, 0.05, 0.02), (-1.25, 0.5, 0.05), (-0.9, 0.95, 0.0)], 16), 0.025, 6), cloth("#efe2c4"), parent=self.tag)
        # him
        s.add(box(3.1, 0.8, 2.8, 0.05), steel(c="#7f868f", rough=0.3), T(-3.45, 0.4, -5.2), n)
        self.peg = Peg(s, None, n, "#84888f", scale=1.15, beanie=False)

        def mop(p):
            a = d_ball(p, (0, 0.74, -0.05), (0.80, 0.80, 0.80))
            a = carve(0.10, a, d_ball(p, (0, 0.42, 0.62), (0.78, 0.62, 0.62)), d_box(p, (0, -0.5, 0), (2, 0.92, 2), 0.02))
            q = mirror(p)
            for x0, x1, y1, z1 in ((0.05, 0.10, 1.10, 0.66), (0.18, 0.40, 1.03, 0.60), (0.34, 0.68, 0.84, 0.36)):  # combed bangs
                a = blend(0.10, a, d_rod(q, (x0, 1.30, 0.34), (x1, y1, z1), 0.13, 0.07))
            return a
        hair = wood("#6b4a30", "#3f2917", axis=1, coat=0.2)
        s.add(sdf(mop, (-1, .2, -1), (1, 1.7, 1), 0.04), hair, parent=self.peg.head)
        self.tuft = self.peg.head.node(T(0.05, 1.44, -0.05))
        for k, turn_ in ((0.80, 0), (0.70, 75), (0.62, 150), (0.72, 215), (0.60, 290)):
            s.add(tube(smooth_path([(0, 0, 0), (0.06, 0.20, 0), (0.20, 0.36, 0), (0.40, 0.40, 0)], 16) * k, np.linspace(0.12, 0.02, 16) * k, 10), hair, R("y", turn_), self.tuft)
        self.whites = [s.add(sphere(0.105, 24, 1, 1.15, .45), enamel("#fbf6ea"), T(x, 0.66, 0.69), self.peg.head) for x in (-0.23, 0.23)]
        self.gasp = s.add(sphere(0.085, 20, 1, 1.2, .4), enamel("#3a1712"), T(0, 0.37, 0.70), self.peg.head)
        # someone else is curious
        self.eye = n.node(T(6.9, 7.9, -8.9))
        s.add(cyl(0.09, 1.0, 0.02), CHROME, T(6.9, 8.0, -8.9), n)
        s.add(box(0.62, 0.56, 1.25, 0.1), mat("#d7dbe2", 0.3, coat=0.8), T(0, 0, 0.2), self.eye)
        s.add(cyl(0.21, 0.22, 0.03), BLACK_GLASS, T(0, 0, 0.8) @ R("x", 90), self.eye)
        s.add(sphere(0.05, 12), glow("#ff3b2e", 14, camera_only=True), T(0.2, 0.18, 0.84), self.eye)
        self.dust = s.cloud(sphere(0.035, 8), snow(), np.repeat(np.eye(4)[None], 60, 0), n)
        self.d0 = np.stack([g.uniform(0, TAU, 60), g.uniform(.5, 1.6, 60), g.uniform(.1, .7, 60)], 1)
        w = L(40)
        self.sill = n.node()
        self.caps = [Caption(s, w[:4], (0, 0, 0), 1.55, 11.4, "rise", leave=293.0, parent=self.sill, **MACHINE),
                     Caption(s, w[4:], (0, 0, 0), 1.60, 11.0, "rise", parent=self.sill, **MACHINE)]
        self.blue = s.panel((4.5, 8.7, 1.2), (-0.5, 2.5, -5), 5, 3, 0.5, "#86a9ff", n)
        self.rim = s.panel((-3.2, 8.8, -9.4), (-1.0, 3.0, -4.5), 4, 0.8, 1.0, "#7fa2ff", n)
        self.face = s.bulb((-5.2, 7.6, 2.4), 0.0, "#a9c4ff", 0.35, n, hidden=True, spot=(5, 10), aim=np.array([-2.9, 4.0, -4.6]) - (-5.2, 7.6, 2.4))

    def play(self, s, b):
        t = twos(b)
        clap = self.CLAP
        shut = b >= clap
        # lid
        a = 35 + 1.6 * math.sin(b * 1.7) + 5 * smooth(ramp(b, 293, 295.2))
        if b > clap - 0.16:
            a *= 1 - into(ramp(b, clap - 0.16, clap), 2)
        if shut:
            a = 5.0 * abs(math.sin((b - clap) * 9)) * math.exp(-9 * (b - clap))
        self.lid.m = T(*self.hinge) @ R("z", -a)
        # light
        dark = smooth(ramp(b, 298.2, 300.8))
        open_ = clamp(a / 30)
        wave = 1 + 0.16 * math.sin(b * 2.1) + 0.10 * math.sin(b * 3.7 + 1)
        self.gold.power = 5.0 * wave * (0 if shut else open_)
        self.kiss.power = mix(0.55, 0.28, smooth(ramp(b, 291.5, 293.5))) * (2 - wave) * (0 if shut else open_)
        self.core.m = T(-0.5 + 0.5 * math.sin(b * 1.3), 1.15, 0.2 + 0.5 * math.cos(b * 1.05))
        self.vane.m = R("y", 55 * (b - 289.5))
        self.haze.show = not shut
        self.line.show = shut
        pulse = 1 + 0.12 * math.sin((b - clap) * 2.6)
        self.line.emit = pulse
        for q in self.leak:
            q.power = 0.05 * pulse if shut else 0
        cold = smooth(ramp(b, clap, clap + 0.8))
        self.blue.power = mix(mix(0.35, 1.5, cold), 0.10, dark)
        self.rim.power = mix(mix(0.9, 1.3, cold), 0.25, dark)
        self.face.power = mix(0, 2.6, cold) * mix(1, 0.42, dark)
        self.warm, self.cool = mix(0.25, 0.03, dark), mix(0.4, 0.08, dark)
        # ribbon
        k = [0, 0, 1, 2, 3, 4, 5, 6][int(clamp((t - clap - 0.10) / 0.12, 0, 7))] if shut else 0
        for i, group in enumerate(self.ties):
            for it in group:
                it.show = i == k
        self.bow.show = t > clap + 0.92
        for i, (q, yaw) in enumerate(self.loops):
            u = max(0.02, spring(t - clap - 0.95 - 0.09 * i, 1.25, 3.4))
            q.m = R("y", yaw) @ R("x", 34 if i % 2 == 0 else -34) @ S(u, u, u)
        self.knot.m = T(0, 0.12, 0) @ S(max(0.05, back(ramp(t, clap + 1.2, clap + 1.6), 3)))
        self.tag.m = T(self.BX - 1.1, self.Y0 + 0.92, self.BZ + self.BW / 2 + 0.12) @ R("z", 7 + (16 * math.exp(-2.5 * (b - clap)) * math.sin((b - clap) * 11) if shut else 0)) @ R("x", -4)
        # him: in he leans, wider and wider, then out in a hurry
        lean = keys(t, (289.5, 4), (290.4, 9), (291.6, 14, lambda x: back(x, 1.2)), (293.0, 15), (295.2, 17), (295.42, -9, lambda x: out(x, 2)), (296.2, 0, lambda x: back(x, 2)))
        yaw = keys(t, (289.5, 48), (296.9, 48), (297.9, 6))
        look = keys(t, (289.5, 10), (296.7, 10), (297.7, -4))
        pitch = keys(t, (289.5, 10), (291.6, 17), (295.2, 20), (295.42, -4), (296.6, 2))
        shake = 24 * math.sin(ramp(t, 298.35, 299.35) * TAU) * (1 - 0.25 * ramp(t, 298.35, 299.35))
        wide = keys(t, (289.9, 0), (291.0, 0.15), (292.0, 0.45, lambda x: back(x, 2)), (293.2, 0.5), (293.6, 0.75, lambda x: back(x, 2)), (295.0, 1.0), (298.0, 0.8), (299.6, 0.55))
        hands = keys(t, (290.2, 40), (291.4, 76), (295.2, 80), (295.42, 118), (295.95, 26), (296.6, 14))
        at = T(-1.98 - 0.42 * out(ramp(t, 295.36, 295.7)), 0.8, -5.3) @ R("z", -lean) @ T(-1.15, 0, 0) @ R("y", yaw) @ S(1.15)
        blink = any(x <= t < x + 0.2 for x in (290.3, 296.55, 298.05, 300.1))
        self.peg.pose(head=(look + shake, pitch, 0), arms=((12, hands), (12, hands)), at=at, hop=0.5 * math.sin(math.pi * ramp(t, 295.42, 295.9)))
        for e, w, x in zip(self.peg.eyes, self.whites, (-0.23, 0.23)):
            x = x * (1 + 0.16 * wide)
            e.m = T(x, 0.67, 0.715 + 0.035 * wide) @ S(1 + 0.22 * wide, 0.12 if blink else 1 + 0.10 * wide, 1)
            w.m = T(x, 0.67, 0.69) @ S(0.6 + 1.25 * wide)
            w.show = wide > 0.05 and not blink
        self.gasp.show = wide > 0.3
        self.gasp.m = T(0, 0.35, 0.69) @ S(0.5 + 0.7 * wide)
        self.peg.mouth.show = not self.gasp.show
        self.tuft.m = T(0.05, 1.44, -0.05) @ R("z", -35 + 60 * wide + (22 * math.exp(-3 * (t - clap)) * math.sin((t - clap) * 14) if shut else 0))
        # the camera on the wall
        self.eye.m = T(6.9, 7.9, -8.9) @ R("y", keys(t, (292.2, -50), (293.4, -62), (295.4, -66), (295.75, 8, lambda x: back(x, 2)), (296.9, 8), (297.6, -38))) @ R("x", keys(t, (292.2, 14), (293.4, 40), (295.4, 46), (295.75, -12)))
        q = b - clap
        ms = np.repeat(np.eye(4)[None], 60, 0)
        r = self.BW / 2 + 0.2 + self.d0[:, 1] * (1 - math.exp(-3 * max(q, 0)))
        ms[:, 0, 3], ms[:, 2, 3] = self.BX + r * np.cos(self.d0[:, 0]), self.BZ + r * np.sin(self.d0[:, 0])
        ms[:, 1, 3] = self.hinge[1] + self.d0[:, 2] * (1 - math.exp(-4 * max(q, 0))) - 0.35 * max(q, 0)
        ms[:, :3, :3] *= clamp(1 - q / 2.2)
        self.dust.m, self.dust.show = ms, 0 < q < 2.2
        # crane: up and over, faster and faster, and then the door is shut in our face
        up = into(ramp(b, 292.4, clap), 1.7)
        down = smooth(ramp(b, 296.1, 297.9))
        push = smooth(ramp(b, 289.5, 292.6))
        late = smooth(ramp(b, 297.6, 301.2))
        A = np.array(mix((0.0, 4.8, 20.0), (-0.4, 4.8, 16.0), push)), np.array(mix((-0.2, 4.1, -4), (-0.5, 3.6, -4), push))
        B = np.array((-1.3, 9.9, 10.2)), np.array((-0.35, 2.05, -4.0))
        C = np.array(mix((-0.8, 5.0, 16.2), (-1.0, 4.8, 15.4), late)), np.array(mix((-0.7, 3.5, -4), (-0.8, 3.42, -4), late))
        pos, target = mix(mix(A[0], B[0], up), C[0], down), mix(mix(A[1], B[1], up), C[1], down)
        kick = 0.28 * math.exp(-5 * q) * math.cos(q * 22) if q > 0 else 0
        pos = pos + (0, kick, kick)
        tilt = up * (1 - down)
        self.sill.m = T(-0.5, 0.0, -0.8) @ R("x", -30 * tilt)
        for c in self.caps:
            c.dim = 1.2 - 0.4 * dark
            c.frame(b)
        return dict(pos=pos, target=target, fov=mix(25.5, 29.0, tilt), focus=mix((-1.5, 3.6, -3.6), (-0.5, 2.8, -3.0), tilt), aperture=0.09)


SHOTS = [Foretold(), Masked(), Upgrade(), Ilya()]
