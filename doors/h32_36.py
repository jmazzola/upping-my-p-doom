"""Doors 32 to 36: December has 31 days. The calendar goes on without us, one line every four beats."""
from film import *
from house import *
from props import *
from shapes import *
from stage import *

L = lambda n: words("line", n)
MONO = "IBMPlexMono-SemiBold.ttf"
BLACK = mat("#08090c", 0.10, coat=1.0, coat_rough=0.03)
ink = lambda c, a=255: tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) + (a,)


# ---------------------------------------------------------------- things that fly

def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def streaks(p, d, r, l):
    """Matrices that lay a unit-long rod at each p along d, r thick and l long."""
    y = unit(d)
    x = unit(np.cross(y, np.where(np.abs(y[:, 1:2]) < 0.9, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))))
    m = np.zeros((len(p), 4, 4))
    r, l = np.broadcast_to(r, len(p))[:, None], np.broadcast_to(l, len(p))[:, None]
    m[:, :3, 0], m[:, :3, 1], m[:, :3, 2], m[:, :3, 3], m[:, 3, 3] = x * r, y * l, np.cross(x, y) * r, p, 1
    return m


def tumble(rest, v, axis, w, t, g=26.0, floor=None, bounce=0.3):
    """Throw pieces from their rest poses (n, 4, 4): velocity v, spin of w degrees per beat about axis, t beats after the hit."""
    n = len(rest)
    t = np.broadcast_to(np.maximum(t, 0.0), n)
    p = rest[:, :3, 3].copy()
    hold, late = t, np.zeros(n)
    if floor is not None:
        land = (v[:, 1] + np.sqrt(np.maximum(v[:, 1] ** 2 + 2 * g * (p[:, 1] - floor), 0))) / g
        hold = np.minimum(t, land)
        late = t - hold
    slide = hold + 0.12 * (1 - np.exp(-5 * late))
    p[:, 0] += v[:, 0] * slide
    p[:, 2] += v[:, 2] * slide
    p[:, 1] += v[:, 1] * hold - g / 2 * hold**2
    if floor is not None:
        p[:, 1] += np.maximum(0, bounce * (g * hold - v[:, 1]) * late - g / 2 * late**2)
    a = np.radians(w * (hold + 0.15 * (1 - np.exp(-6 * late))))
    u = unit(axis)
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -u[:, 2], u[:, 1], u[:, 2], -u[:, 0], -u[:, 1], u[:, 0]
    q = np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * K @ K
    m = rest.copy()
    m[:, :3, :3] = q @ rest[:, :3, :3]
    m[:, :3, 3] = p
    return m


def disc(r, k=96):
    """Round card facing +z, ready for printed art."""
    a = np.linspace(0, TAU, k, False)
    v = np.concatenate([[(0, 0, 0)], np.stack([r * np.cos(a), r * np.sin(a), 0 * a], 1)])
    f = [(0, i + 1, (i + 1) % k + 1) for i in range(k)]
    return Mesh(v, np.repeat([(0, 0, 1.0)], k + 1, 0), f, uv=np.stack([v[:, 0] / r + 1, 1 - v[:, 1] / r], 1) / 2)


def word(text, *parts):
    """A caption word of our own: word("super-", ("super-", 255))."""
    return dict(text=text, hit=parts[0][1], parts=list(parts), end=0)


def slam(cap, b, fall=0.30, leave=None):
    """Move a caption's letters so that they hit the ground exactly on their beat."""
    cap.frame(b)
    h = cap.size
    for i, (node, x, hit, tilt, _) in enumerate(cap.parts):
        u, z = ramp(b, hit - fall, hit), max(0.0, b - hit)
        gone = 0.0 if leave is None else ramp(b, leave - 0.17 + 0.012 * i, leave - 0.05 + 0.012 * i)
        node.show = u > 0 and gone < 1
        q = 0.20 * math.exp(-9 * z) * math.cos(z * 24) if z > 0 else 0
        node.m = T(x, (1 - u**1.7) * h * 4.2, 0) @ R("z", tilt * (1 + 4 * (1 - u))) @ S(1 + q * 0.6, 1 - q, 1) @ R("x", -95 * into(gone, 2))


def shake(b, hit, size, rate=37.0, damp=3.4):
    """Camera rattle after a blow."""
    t = b - hit
    return np.zeros(3) if t < 0 else size * math.exp(-damp * t) * np.array([math.sin(t * rate * 0.83), math.sin(t * rate), 0])


# ---------------------------------------------------------------- 32

class Disobey(Door):
    """Till you learned to disobey: there is no December 32nd, so it cuts its own door."""
    n, span = 32, (249.0, 253.0)
    upto = 31
    warm = cool = 0.22
    slices = 4
    whip_out = 0.3
    look = dict(ev=0.1)
    X, Y, Z, CUT = 3.75, 9.15, 0.55, 0.13      # half width and height of the hole, front of the wall, width of the saw cut

    def set(self, s, n):
        self.leaf.show = False
        X, Y, Z, C = self.X, self.Y, self.Z, self.CUT
        green, raw = paint(GREEN, wear=0.35, axis=1), wood("#d9ab72", "#a5713d", axis=1, rough=0.65, coat=0)
        seams = unary_union([rect(x - 0.035, -20, x + 0.035, 40) for x in np.arange(-33.55, 26, 3.05)])
        hole, plug = rect(-X, 0, X, Y), rect(-X + C, C, X - C, Y - C)

        def skin(poly, parent, m=None):  # every piece shares one paint job, so the cut is invisible until it is made
            it = s.add(extrude(poly.difference(seams), 0.14, 0.0).at(T(0, 0, Z - 0.07)), green, m, parent)
            it.seed = 0.37
            return it
        wall = rect(-36, -16, 25, 26).difference(hole)
        skin(wall, n)
        s.add(extrude(wall, 0.62, 0.002).at(T(0, 0, Z - 0.46)), raw, parent=n)
        s.add(extrude(rect(-36, -16, 25, 26).buffer(1.1, join_style=2).difference(rect(-36, -16, 25, 26)), 1.9, 0.15), paint(CREAM, wear=0.5), parent=n)
        back_off = T(0, 0, -Z)
        self.panel = n.node()
        skin(plug, self.panel, back_off)
        s.add(extrude(plug, 0.62, 0.012).at(T(0, 0, Z - 0.46)), wood("#4a2f1d", "#26170d", axis=1, rough=0.8, coat=0), back_off, self.panel)
        s.add(font().solid("32", 5.6, 0.1, 0.015), BLACK, T(0, Y / 2 + 0.3, -0.79) @ R("x", 180), self.panel)

        def plate(d, w, h, im):
            d.rounded_rectangle((w * .025, h * .055, w * .975, h * .945), h * .08, outline=(50, 28, 8, 230), width=int(h * .02))
            d.text((w / 2, h * .42), "The End", font=pil_font(h * .52, "Caprasimo-Regular.ttf"), fill=(48, 26, 8, 255), anchor="mm")
            d.text((w / 2, h * .78), "31 DAYS. THAT IS ALL OF THEM.", font=pil_font(h * .115), fill=(48, 26, 8, 255), anchor="mm")
        s.add(box(4.5, 1.9, 0.12, 0.05), brass(), T(0, 5.9, 0.05), self.panel)
        s.print(art(4.4, 1.8, plate, 110), 4.4, 1.8, T(0, 5.9, 0.115), self.panel, base="#d8a545", rough=0.35, metal=0.55)
        for x in (-2.08, 2.08):
            for y in (-.78, .78):
                s.add(sphere(0.07, 14, 1, 1, .5), steel(), T(x, 5.9 + y, 0.12), self.panel)

        # the saw cut: little pieces of wall that vanish as the tip passes, with heat and then cold light behind them
        corners = [(-X + C / 2, 0), (-X + C / 2, Y - C / 2), (X - C / 2, Y - C / 2), (X - C / 2, C / 2), (-X, C / 2)]
        self.path, self.kerf = np.array(corners), []
        hot, cold = glow("#ff7a22", 26, camera_only=True), glow("#bfe0ff", 16, camera_only=True)
        for i in range(4):
            a, c = self.path[i], self.path[i + 1]
            k = int(np.linalg.norm(c - a) / 0.16)
            for j in range(k):
                p, q = a + (c - a) * j / k, a + (c - a) * (j + 1) / k
                lo, hi = np.minimum(p, q), np.maximum(p, q)
                pc = rect(lo[0] - (C / 2 if i % 2 == 0 else 0), lo[1] - (C / 2 if i % 2 else 0), hi[0] + (C / 2 if i % 2 == 0 else 0), hi[1] + (C / 2 if i % 2 else 0))
                mid, sz = (lo + hi) / 2, (hi - lo) + ((C, 0) if i % 2 == 0 else (0, C))
                strip = box(round(float(sz[0]), 3), round(float(sz[1]), 3), 0.03, 0.002)
                self.kerf.append((i + (j + .5) / k, skin(pc, n), s.add(strip, hot, T(*mid, Z - 0.16), n), s.add(strip, cold, T(*mid, Z - 0.13), n)))
        self.tip = n.node()
        s.add(lathe(fillet([(0, 0), (0.12, 0), (0.12, 0.75), (0.015, 1.15), (0, 1.15)], 0.02, 3), 20), glow("#ffb25a", 60, camera_only=True), R("x", 90) @ T(0, -0.3, 0), self.tip)
        s.add(sphere(0.16, 16), glow("#fff2d0", 160, camera_only=True), T(0, 0, 0.72), self.tip)
        self.torch = s.bulb((0, 0, 1.0), 2.6, "#ffb066", 0.16, self.tip, hidden=True)
        g = np.random.default_rng(32)
        self.sv, self.sp = g.normal(size=(7, 190, 3)), g.random(190)
        self.sparks = s.cloud(capsule(0.5, 1.0, 5), glow("#ffc873", 80, camera_only=True), np.zeros((190, 4, 4)), n)
        # sawdust that falls and stays
        k = 520
        u = np.sort(g.random(k)) * 4
        q = np.array([self.at(x) for x in u])
        self.dust_t = u
        self.dust0 = np.array([T(x, y, Z) @ R("y", a) @ R("x", c) @ S(e, e, e) for (x, y), a, c, e in zip(q, g.uniform(0, 360, k), g.uniform(0, 360, k), g.uniform(.5, 1.5, k))])
        self.dust_v = np.stack([g.normal(0, 1.1, k), g.uniform(-1, 3.5, k), g.gamma(2.0, 1.1, k)], 1)
        self.dust = s.cloud(box(0.11, 0.035, 0.07, 0.01, 1), wood("#ecc48c", "#c89557", rough=.8, coat=0), self.dust0, n)

        # ledge, snow and what the slam throws up
        s.add(box(62, 0.9, 13.6, 0.12), wood("#5a3a24", "#2e1c10", axis=0, rough=0.45, coat=0.3), T(-5, -0.45, 6.4), n)
        s.add(box(62, 1.3, 0.5, 0.1), paint(CREAM, wear=0.5), T(-5, -0.75, 13.4), n)
        for x, w, h, sd in ((-9.8, 9, 1.0, 1), (9.4, 8, 1.2, 2), (15, 10, 1.6, 3), (-16, 9, 1.8, 4)):
            s.add(snowdrift(w, h, 3.0, sd), snow(), T(x, -0.03, 2.0), n)
        k = 900
        a, e = g.uniform(-X - .4, X + .4, k), g.uniform(0.6, Y + .4, k)
        side = g.random(k)
        x = np.where(side < .3, -X, np.where(side < .6, X, a))
        z = np.where(side < .6, e, Y + 0.4)
        self.puff0 = np.array([T(p, 0.05, q) @ S(c) for p, q, c in zip(x, z, g.gamma(2.2, .36, k))])
        out_ = np.stack([np.where(side < .3, -1, np.where(side < .6, 1, 0)), np.zeros(k), np.where(side < .6, 0.1, 0.45)], 1)
        self.puff_v = out_ * g.gamma(2.5, 2.2, k)[:, None] + np.stack([g.normal(0, 1.2, k), g.gamma(2.2, 2.3, k), g.normal(0, 1, k)], 1)
        self.puff = s.cloud(sphere(0.06, 8), snow(), self.puff0, n)
        self.spin = unit(g.normal(size=(k, 3))), g.uniform(-500, 500, k)

        # garland along the top. Its warm bulbs go out when the cold light comes on.
        for i in range(2):
            pts = [(-17 + 34 * f, 11.0 - 0.9 * abs(math.sin(math.pi * 3 * f)) + 0.05 * i, 1.0 + .15 * i) for f in np.linspace(0, 1, 40)]
            p = smooth_path(pts, 210)
            d = np.gradient(p, axis=0)
            if i == 0:
                ms = [along(c, c + e + g.normal(0, .5, 3) * np.linalg.norm(e)) @ R("y", g.uniform(0, 360)) @ S(.9) for c, e in zip(p, d)]
                s.cloud(needle_branch(2.0, 260, 1), mat("#24583a", 0.55, spec=0.4), ms, n)
            else:
                self.bulbs = string_lights(s, pts, 36, 0.15, ("#ffbf66", "#ff8a4a", "#ffd98a"), n, 12, drop=0.42)
        self.swag = [s.bulb((x, 9.7, 2.6), 0.75, "#ffb25e", 0.3, n, hidden=True) for x in (-7.5, 7.5)]

        # what is behind the wall
        # a corridor of doors nobody asked for, each exactly like the last
        for m, q in ((box(60, 0.4, 60, 0.02), (0, -0.2, -30)), (box(0.4, 20, 60, 0.02), (-5.6, 5, -30)), (box(0.4, 20, 60, 0.02), (5.6, 5, -30)), (box(12, 0.4, 60, 0.02), (0, 9.9, -30))):
            s.add(m, mat("#0b0e14", 0.16, coat=1.0, coat_rough=0.05), T(*q), n)
        self.deep = n.node()
        lamp_ring = extrude(rect(-4.5, 0.02, 4.5, 9.4).difference(rect(-4.3, 0.02, 4.3, 9.2)), 0.1, 0.02)
        for i in range(12):
            s.add(ring(8.6, 9.2, 0.9, 0.5, 0.03), steel(rough=0.2, wear=0.05), T(0, 0, -4.4 - 4.2 * i), n)
            s.add(lamp_ring, glow("#9ccaff", 3.2 - 0.12 * i, camera_only=True), T(0, 0, -4.1 - 4.2 * i), self.deep)
        s.add(quad(12, 12), glow("#a9d0ff", 1.5, camera_only=True), T(0, 5, -56), self.deep)
        self.nut = Nutcracker(s, T(0, 0, -2.3), n, 0.93, style="chrome", base=False)
        tool = self.nut.arms[0].node(T(0, -2.35, 0.1) @ R("x", 88))
        s.add(join(cyl(0.2, 1.5, 0.05, seg=24).at(T(0, -0.6, 0)), cyl(0.27, 0.3, 0.05, seg=24).at(T(0, .9, 0))), BLACK, parent=tool)
        s.add(cyl(0.09, 0.9, 0.03, 0.02, 16), glow("#ff9a3c", 22, camera_only=True), T(0, 1.2, 0), tool)
        self.inside = [s.panel((0, 5.2, -6.5), (0, 2.4, 3), 8.0, 7.4, 6.0, "#a9d0ff", n),
                       s.panel((0, 9.0, -0.6), (0, 2.0, -2.8), 5, 1.0, 1.6, "#d8ebff", n),
                       s.panel((-5.5, 7.5, 9.5), (0, 5.2, -2.3), 3, 3, 3.0, "#dfeaff", n)]
        self.peg = Peg(s, T(-6.9, 0, 4.4) @ R("y", 128), n, scale=1.0)
        self.broom = self.peg.body.node()  # its origin is the end on the floor
        s.add(cyl(0.06, 3.5, 0.02, seg=10), wood("#c99a62", axis=1), T(0, 0.6, 0), self.broom)
        straw = [((u * .12, .85, v * .09), (u * .48, 0, v * .17)) for u, v in np.random.default_rng(4).uniform(-1, 1, (260, 2))]
        s.cloud(capsule(0.017, 1, 5), mat("#d8b25e", 0.7), [along(p, q) @ S(1, math.dist(p, q), 1) for p, q in straw], self.broom)
        s.add(join(*[torus(0.135 + .035 * i, 0.03, 24, 8).at(T(0, .80 - .11 * i, 0) @ S(1, 1, .8)) for i in range(2)]), cloth(RED), parent=self.broom)

        w = L(32)
        self.caps = [Caption(s, w[:4], (0, 0.02, 10.0), 1.62, 12.8, "flip", leave=251.08, parent=n, **MACHINE),
                     Caption(s, w[4:], (0, 0.02, 10.0), 2.05, 12.0, "pop", parent=n, **MACHINE)]
        self.caps[1].dim = 1.4
        s.panel((-17, 19, 21), (0, 3, 1), 9, 7, 17, "#ffd0a0", n)
        s.panel((19, 9, 17), (0, 4, 1), 5, 9, 5.5, "#7fa4ff", n)

    def slices_at(self, b):
        return 9 if 251.7 < b < 252.6 else self.slices

    SAW = ((248.88, 0.0), (249.86, 1.0), (250.0, 1.0), (250.84, 2.0), (251.0, 2.0), (251.40, 3.0), (251.5, 3.0), (251.74, 4.0))

    def at(self, u):
        i = min(3, int(u))
        return self.path[i] + (self.path[i + 1] - self.path[i]) * (u - i)

    def cut(self, b):
        return keys(b, *self.SAW)

    def when(self, u):
        for (b0, u0), (b1, u1) in zip(self.SAW, self.SAW[1:]):
            if u1 > u0 and u <= u1:
                k = clamp((u - u0) / (u1 - u0))
                return b0 + (b1 - b0) * (0.5 - math.sin(math.asin(1 - 2 * k) / 3))  # inverse of smooth()
        return 251.74

    def play(self, s, b):
        t, Z = twos(b), self.Z
        u = self.cut(b)
        fallen = b >= 252.0
        for q, wall, hot, cold in self.kerf:
            done = u >= q
            wall.show = not done
            hot.show, cold.show = done and not fallen, False
            if done:
                age = b - self.when(q)
                hot.emit = 0.02 + math.exp(-2.6 * age)
                cold.show = age > 0.6 and b < 251.95
                cold.emit = 0.9 * smooth(ramp(age, 0.6, 1.3)) + 1.2 * ramp(b, 251.5, 251.8)
                hot.show = hot.show and not cold.show or hot.show and age < 1.0
        x, y = self.at(u)
        on = b < 251.76
        self.tip.show = on
        wob = 0.03 * math.sin(b * 90)
        self.tip.m = T(x + wob, y - wob, Z)
        beat_kick = max(math.exp(-5 * (b - h)) if b >= h else 0 for h in (249, 250, 251, 251.5))
        self.torch.power = 2.0 + 2.4 * beat_kick
        # sparks: each one leaves the tip, falls and dies, over and over
        life = 0.55
        age = ((b / life + self.sp) % 1.0) * life
        lap = np.floor(b / life + self.sp).astype(int)
        born = b - age
        v = self.sv[lap % 7, np.arange(190)] * (3.6, 4.2, 3.0) + (0, 2.2, 8.5)
        kick = np.array([max(math.exp(-6 * (q - h)) if q >= h else 0 for h in (249, 250, 251, 251.5)) for q in born])
        v *= (0.75 + 0.9 * kick)[:, None]
        p0 = np.array([(*self.at(self.cut(q)), Z + 0.5) for q in born])
        p = p0 + v * age[:, None] - np.array([0, 13.0, 0]) * age[:, None] ** 2
        vel = v - np.array([0, 26.0, 0]) * age[:, None]
        alive = (born < 251.76) & (born > 248.9) & (p[:, 1] > 0.0)
        fade = 1 - age / life
        self.sparks.m = streaks(p, vel, 0.05 * fade * alive, np.linalg.norm(vel, axis=1) * 0.055 * (0.3 + fade) * alive)
        self.sparks.show = bool(alive.any())
        dt = np.array([t - self.when(q) for q in self.dust_t])
        m = tumble(self.dust0, self.dust_v, self.spin[0][:520], self.spin[1][:520], dt, 24, 0.0, 0.1)
        m[dt < 0] = 0
        self.dust.m = m

        a = 0.0
        if b > 251.72:
            q = ramp(b, 251.72, 252.0)
            a = 90 * (0.06 * q + 0.94 * q**2.6)
            if b > 252.0:
                a = 90 - 5.5 * abs(math.sin((b - 252.0) * 13)) * math.exp(-7 * (b - 252.0))
        self.panel.m = T(0, 0.02, Z) @ R("x", a)
        self.puff.show = b > 252.0
        self.puff.m = tumble(self.puff0, self.puff_v, *self.spin, b - 252.0, 15, -0.05, 0.0)
        self.deep.show = b > 251.6
        lit = ramp(b, 251.72, 252.05)
        self.inside[0].power, self.inside[1].power = 0.01 + 7.0 * lit, 0.01 + 1.6 * lit
        self.inside[2].power = 4.5 * lit
        warm = 1 - 0.93 * ramp(b, 251.95, 252.25)
        for i, x in enumerate(self.bulbs):
            x.emit = warm
        for x in self.swag:
            x.power = 0.75 * warm

        c = ramp(t, 252.25, 252.6)
        self.nut.pose(jaw=0.12 + 0.35 * back(c), head=(0, 6 - 2 * c, -11 * back(c)), arms=((10, 20 + 14 * back(c)), (12, 6)), spark=smooth(ramp(b, 252.05, 252.35)))
        jump = 0.0 if t < 252 else 1.5 * abs(math.sin((t - 252) * 5.2)) * math.exp(-3.2 * (t - 252))
        scare = ramp(t, 252.0, 252.15)
        self.peg.pose(head=(-14 + 6 * math.sin(t * 3), -16 - 8 * scare, 0), arms=((10 + 70 * scare, 48 + 30 * scare), (8 + 110 * scare, 20)), lean=-7 * scare, hop=jump, at=self.peg.place @ T(0, 0, -0.9 * scare))
        self.broom.m = along(mix((-.30, 0, 1.75), (-2.5, .9, 1.9), scare), (self.peg.arms[0].m @ (0, -1.18, 0, 1))[:3])  # from the floor through his hand
        for c_ in self.caps:
            c_.frame(b)
        if b > 252:
            for i, (node, *_) in enumerate(self.caps[1].parts):
                node.m = T(0, 0.8 * abs(math.sin((t - 252) * 6.0)) * math.exp(-4 * (t - 252)), 0) @ node.m
        k, z = smooth(ramp(b, 249, 251.9)), out(ramp(b, 252.0, 252.7), 3)
        pos = mix((1.6, 6.3, 28.4), (0.5, 6.7, 27.6), k) + z * np.array([-0.3, 0.5, -0.6]) + shake(b, 252.0, 0.34)
        tgt = mix((0.3, 3.25, 0), (0.1, 3.2, 0), k) + z * np.array([-0.1, 0.0, 0]) + shake(b, 252.0, 0.26)
        return dict(pos=pos, target=tgt, fov=29.6, focus=(0, 2, 6.8), aperture=0.075)


# ---------------------------------------------------------------- 33

def _chin_body(p):
    q = mirror(p)
    a = d_ball(p, (0, 1.85, -0.05), (2.35, 1.95, 1.75))
    a = blend(0.7, a, d_ball(q, (1.35, 0.95, 0.65), (1.05, 0.95, 1.05)))
    return blend(0.6, a, d_ball(p, (0, 2.55, 0.55), (1.25, 1.0, 1.05)))


def _chin_head(p):
    q = mirror(p)
    a = d_ball(p, (0, 0, 0), (1.12, 0.98, 1.05))
    a = blend(0.45, a, d_ball(p, (0, -0.26, 0.86), (0.52, 0.42, 0.50)))
    a = blend(0.35, a, d_ball(q, (0.42, -0.34, 0.62), (0.46, 0.38, 0.46)))
    return carve(0.10, a, d_ball(q, (0.74, 0.16, 0.82), (0.24, 0.24, 0.24)))


def _chin_ear(p):
    a = d_ball(p, (0, 0.62, 0), (0.78, 0.76, 0.20))
    a = carve(0.10, a, d_ball(p, (0, 0.64, 0.24), (0.60, 0.58, 0.20)))
    return blend(0.2, a, d_rod(p, (0, -0.1, 0), (0, 0.25, 0), 0.26, 0.24))


class Chinchilla:
    """Densest fur of any land animal. 178,000 hairs of it. Sits on y=0 facing +z, about 5 cm tall."""

    def __init__(self, s, m, parent):
        def shade(*stops):  # color along a hair, root to tip
            def f(d, w, h, im):
                ys = [q for q, _ in stops]
                for y in range(h):
                    c = [np.interp(y / h, ys, [rgb8[k] for _, rgb8 in stops]) for k in range(3)]
                    d.line([(0, y), (w, y)], fill=tuple(int(v) for v in c) + (255,))
            return s.printed(art(0.1, 1.2, f, 100), base="#ffffff", rough=0.62, spec=0.35, transl=0.30, wrap=0.3)
        coat = shade((0, (96, 110, 138)), (.4, (164, 182, 212)), (.75, (218, 230, 246)), (1, (246, 250, 255)))
        dark = shade((0, (74, 86, 110)), (.5, (128, 144, 174)), (.85, (190, 204, 228)), (1, (112, 126, 156)))
        belly = shade((0, (170, 172, 176)), (.5, (232, 230, 226)), (1, (250, 248, 244)))
        skin, under = mat("#b58d8e", 0.55, wrap=0.4, coat=0.15), mat("#8a93a2", 0.9)
        self.place = m
        self.root = parent.node(m)
        n = self.body = self.root.node()
        body = sdf(_chin_body, (-2.7, -.4, -2.1), (2.7, 4.1, 2.2), 0.07)
        front = lambda c: np.exp(-((c[:, 0] / 1.05) ** 2) - ((c[:, 1] - 1.5) / 1.5) ** 4) * np.clip(c[:, 2] * 1.6, 0, 1)
        low = lambda c: np.clip((c[:, 1] + 0.05) * 6, 0, 1)
        s.add(body, under, parent=n)
        s.add(fur(body, 58000, 0.62, 0.0125, 1, 0.35, 0.33, 3, lambda c: (1 - 0.94 * front(c)) * low(c)), coat, parent=n)
        s.add(fur(body, 15000, 0.74, 0.0125, 2, 0.35, 0.40, 3, lambda c: (1 - np.clip(1.5 * front(c), 0, 1)) * low(c) * np.clip((c[:, 1] - .8) / 2, 0.04, 1) * np.clip(0.9 - c[:, 2], 0.03, 1)), dark, parent=n)
        s.add(fur(body, 19000, 0.52, 0.0125, 3, 0.35, 0.33, 3, lambda c: front(c) * low(c) + 1e-5), belly, parent=n)
        h = self.head = n.node()
        head = sdf(_chin_head, (-1.4, -1.2, -1.3), (1.4, 1.2, 1.6), 0.05)
        eye = lambda c: np.clip((np.linalg.norm(np.abs(c) * (1, 0, 0) + c * (0, 1, 1) - (0.76, 0.15, 0.80), axis=1) - 0.33) * 9, 0, 1)
        nose = lambda c: np.clip((np.linalg.norm(c - (0, -0.14, 1.36), axis=1) - 0.13) * 8, 0, 1)
        chin = lambda c: np.clip(-(c[:, 1] + 0.32) * 5, 0, 1) * np.clip(c[:, 2] * 2, 0, 1)
        s.add(head, under, parent=h)
        s.add(fur(head, 40000, 0.26, 0.0095, 4, 0.2, 0.30, 2, lambda c: eye(c) * nose(c) * (1 - .95 * chin(c)) * np.clip(1.1 + c[:, 2] * .3, .3, 1)), coat, parent=h)
        s.add(fur(head, 9000, 0.42, 0.011, 5, 0.2, 0.36, 2, lambda c: eye(c) * np.clip(.35 - c[:, 2], 0, 1) + 1e-6), dark, parent=h)
        s.add(fur(head, 9000, 0.24, 0.0095, 6, 0.25, 0.30, 2, lambda c: nose(c) * chin(c) + 1e-6), belly, parent=h)
        self.ears, self.lids = [], []
        ear = sdf(_chin_ear, (-.95, -.5, -.4), (.95, 1.8, .4), 0.035)
        for x in (-1, 1):
            e = h.node()
            s.add(ear, skin, parent=e)
            s.add(fur(ear, 5000, 0.13, 0.008, 7, 0.1, 0.4, 2, lambda c: np.clip(-c[:, 2] * 20 + .2, 0, 1)), dark, parent=e)
            self.ears.append((e, x))
            s.add(sphere(0.33, 32), enamel("#0b0708"), T(x * 0.71, 0.14, 0.82), h)
            for i in range(7):
                a = -24 + 9 * i
                d = np.array([x * math.cos(math.radians(a)), math.sin(math.radians(a)) + .1, 0.35])
                p0 = np.array([x * 0.30, -0.20 - 0.02 * i, 1.16])
                s.add(tube([p0, p0 + d * 1.0, p0 + d * 1.9 + (0, -0.30, -0.25)], [0.013, 0.009, 0.004], 5), mat("#f4f2ee", 0.4), parent=h)
        self.nose = s.add(sphere(0.13, 20, 1.1, .75, .7), mat("#e08a90", 0.35, coat=0.6), parent=h)
        s.add(box(0.13, 0.15, 0.05, 0.02), ceramic_white(), T(0, -0.56, 1.20), h)
        tail = tube(smooth_path([(0.9, 0.9, -1.5), (2.5, 1.5, -1.5), (3.05, 2.9, -1.1), (2.45, 4.0, -0.9)], 40), np.interp(np.linspace(0, 1, 40), [0, .5, .9, 1], [.22, .34, .30, .05]), 14)
        s.add(tail, under, parent=n)
        s.add(fur(tail, 9000, 0.75, 0.013, 9, 0.1, 0.35, 3), dark, parent=n)
        # forearms, pink fingers, lunch
        self.lunch = n.node()
        s.add(walnut(2), NUT, S(0.60), self.lunch)
        for x in (-1, 1):
            arm = tube(smooth_path([(x * 1.0, 2.05, 1.25), (x * 0.90, 2.02, 1.80), (x * 0.44, 2.52, 2.10)], 24), np.linspace(0.34, 0.17, 24), 14)
            s.add(arm, under, parent=n)
            s.add(fur(arm, 4500, 0.20, 0.010, 8, 0.3, 0.3, 2), coat, parent=n)
            for k in range(4):
                a = -34 + 24 * k
                s.add(capsule(0.052, 0.36, 10), skin, T(x * 0.40, 0.0, 0.02) @ R("x", a) @ R("z", x * 78), self.lunch)
        self.pose()

    def pose(self, chew=0.0, head=(0, 0, 0), squash=0.0, ears=0.0, hop=0.0):
        y, p, r = head
        self.root.m = self.place @ T(0, hop, 0) @ S(1 + 0.55 * squash, 1 - squash, 1 + 0.55 * squash)
        self.head.m = T(0, 3.52 + 0.02 * chew, 0.95) @ R("y", y) @ R("x", p + 1.2 * chew) @ R("z", r)
        self.nose.m = T(0.012 * chew, -0.13 + 0.03 * chew, 1.36)
        self.lunch.m = T(0, 2.78 + 0.05 * chew, 2.32) @ R("z", 6 * chew) @ R("x", 14)
        for e, x in self.ears:
            e.m = T(x * 0.72, 0.66, -0.12) @ R("z", -x * (24 + 26 * ears)) @ R("y", x * 14) @ R("x", -8)


class Post(Door):
    """Post-Chinchilla, super-dense: a chinchilla sent by mail, until the package weighs as much as a planet."""
    n, span = 33, (253.0, 257.0)
    whip_in, whip_out = 0.30, 0.24
    opens, swing = -0.5, 0.75
    warm = cool = 0.6
    slices = 2
    look = dict(ev=0.25)
    TOP = 1.75
    DIAL = np.array([5.3, 4.25, -4.6])

    def slices_at(self, b):
        return 6 if 255.95 < b < 256.8 or b < 253.6 else 2

    def set(self, s, n):
        st = steel(rough=0.24, wear=0.08)
        Room(s, back=mat("#14161b", 0.3), floor=mat("#14161b", 0.3), sides=mat("#2b333d", 0.42, coat=0.4, coat_rough=0.25), parent=n)
        g = np.random.default_rng(33)
        # pigeonholes, all the same size, every package pushed in to the same depth
        cw, ch = 2.66, 1.9
        for i in range(7):
            s.add(box(0.10, 9, 2.2, 0.02), st, T((i - 3) * cw, 4.5, -8.9), n)
        for j in range(6):
            s.add(box(16, 0.10, 2.2, 0.02), st, T(0, j * ch - 0.2, -8.9), n)
        kraft = ("#8d6238", "#7b5230", "#97704a", "#5f3d26")
        for i in range(6):
            for j in range(5):
                x, y = (i - 2.5) * cw, j * ch - 0.15
                k = g.integers(0, 3)
                if k == 0:
                    w, h, d = 2.0, 1.25, 1.4
                    s.add(box(w, h, d, 0.04), paper(kraft[g.integers(0, 4)]), T(x, y + h / 2, -9.0), n)
                    s.add(box(0.12, h * 1.01, d * 1.01, 0.02), cloth("#7d2430"), T(x - .3, y + h / 2, -9.0), n)
                    s.add(box(w * 1.01, 0.12, d * 1.01, 0.02), cloth("#7d2430"), T(x, y + h * .55, -9.0), n)
                elif k == 1:
                    for q in range(7):
                        s.add(box(1.9, 1.3, 0.08, 0.02), paper(("#b9ab8e", "#a08d6c", "#8d98a5", "#ab8e88")[q % 4]), T(x + g.uniform(-.06, .06), y + 0.68, -8.4 - 0.16 * q) @ R("x", -7), n)
                else:
                    for q in range(3):
                        s.add(cyl(0.27, 1.6, 0.04, seg=20), paper(kraft[(q + i) % 4]), T(x - .6 + .6 * q, y + .36, -9.7) @ R("x", 90), n)
                        s.add(cyl(0.28, 0.12, 0.03, seg=20), paint(RED, wear=.2), T(x - .6 + .6 * q, y + .36, -8.15) @ R("x", 90), n)

        # the counter: a slab of white marble that will not take the weight
        top = self.TOP
        s.add(box(16, 0.4, 0.95, 0.03), st, T(0, -0.2, -0.60), n)
        s.add(box(16, 1.1, 0.3, 0.02), mat("#15171c", 0.35, coat=0.6), T(0, 0.55, -1.75), n)
        self.boom = np.array([-1.0, -4.9])
        ang = np.sort(np.linspace(0, TAU, 13, False) + g.uniform(-.16, .16, 13))
        slab_, self.shards = rect(-7.98, -7.8, 7.98, -1.3), []
        marble, self.raw = mat("#13231f", 0.3, base2="#3d5a52", kind=6, scale=0.7, coat=1.0, coat_rough=0.04), mat("#f1f6f2", 0.8, emit="#dff2ff", glow=0.35)
        self.whole = s.add(extrude(slab_, 0.55, 0.0).at(T(0, top, 0) @ R("x", 90) @ T(0, 0, 0.275)), marble, parent=n)
        self.whole.seed = 0.5
        zig = [[(self.boom[0] + r * math.cos(a + w), self.boom[1] + r * math.sin(a + w)) for r, w in zip((0.0, 1.8, 3.4, 5.2, 7.5, 16), (0, *g.uniform(-.13, .13, 4), 0))] for a in ang]
        for i in range(13):
            a, c = zig[i], zig[(i + 1) % 13]
            pg = Polygon(a + c[::-1][:-1]).buffer(0).intersection(slab_)
            for ring_ in (3.0, 6.2):  # break each wedge again, further out
                near = pg.intersection(Polygon([(self.boom[0] + ring_ * (1 + .12 * math.sin(5 * q)) * math.cos(q), self.boom[1] + ring_ * (1 + .12 * math.sin(5 * q)) * math.sin(q)) for q in np.linspace(0, TAU, 40)]))
                pg = pg.difference(near.buffer(1e-6))
                for part in getattr(near, "geoms", [near]):
                    self._shard(s, n, part, marble, top, g)
            for part in getattr(pg, "geoms", [pg]):
                self._shard(s, n, part, marble, top, g)

        # the scale
        self.scale = n.node(T(0, top, 0))
        sc = self.scale
        gold, red = brass(rough=0.2), enamel("#7c1622")
        s.add(box(8.6, 0.5, 3.6, 0.2, 5), red, T(-1.0, 0.30, -4.9), sc)
        s.add(box(8.8, 0.12, 3.8, 0.05), gold, T(-1.0, 0.08, -4.9), sc)
        s.add(box(8.1, 0.08, 3.1, 0.03), gold, T(-1.0, 0.56, -4.9), sc)
        s.add(lathe(fillet([(0, 0), (0.95, 0), (0.8, .3), (0.34, .7), (0.30, 2.0), (0.42, 2.4), (0, 2.4)], .08, 4), 40), gold, T(5.3, 0, -5.0), sc)
        s.add(box(2.6, 0.42, 1.6, 0.2, 4), red, T(4.6, 0.26, -4.9), sc)
        self.head = sc.node()
        s.add(cyl(1.95, 0.8, 0.12, seg=80), red, R("x", 90) @ T(0, -0.8, 0), self.head)
        s.add(torus(1.86, 0.15, 90), gold, R("x", 90), self.head)
        s.add(lathe(fillet([(0, 0), (0.3, 0), (0.2, .25), (0.34, .5), (0, .75)], .05, 4), 30), gold, T(0, 1.95, -0.35), self.head)

        def dial(d, w, h, im):
            c = w / 2
            d.ellipse((0, 0, w - 1, h - 1), fill=ink("#f3ead4"))
            for i in range(61):
                a = math.radians(-225 + 270 * i / 60)
                r1, r0 = c * .94, c * (.80 if i % 10 == 0 else .87)
                col = ink("#a3282a") if i >= 50 else ink("#1c1a1c")
                d.line([(c + r0 * math.cos(a), c + r0 * math.sin(a)), (c + r1 * math.cos(a), c + r1 * math.sin(a))], fill=col, width=int(w * (.017 if i % 10 == 0 else .008)))
            for i, q in enumerate(("0", "1", "2", "5", "10", "50")):
                a = math.radians(-225 + 45 * i)
                d.text((c + c * .64 * math.cos(a), c + c * .64 * math.sin(a)), q, font=pil_font(h * .13), fill=ink("#1c1a1c"), anchor="mm")
            d.text((c, h * .74), "kg", font=pil_font(h * .1), fill=ink("#1c1a1c"), anchor="mm")
            d.text((c * 1.44, h * .665), "PLANET", font=pil_font(h * .072), fill=ink("#a3282a"), anchor="mm")
        s.add(disc(1.76), s.printed(art(3.5, 3.5, dial, 110), "#f3ead4", 0.5), T(0, 0, 0.02), self.head)
        self.needle = self.head.node()
        s.add(extrude(Polygon([(-.09, -.45), (.09, -.45), (.05, 1.2), (0, 1.55), (-.05, 1.2)]), 0.06, 0.015), enamel("#a3282a"), T(0, 0, 0.14), self.needle)
        s.add(cyl(0.17, 0.16, 0.04, seg=24), gold, R("x", 90) @ T(0, 0.04, 0), self.head)
        self.coil = [s.add(torus(0.20, 0.035, 20, 7), st, parent=self.head) for _ in range(12)]

        # the pan with the package on it
        self.pan = n.node()
        s.add(cyl(0.45, 2.2, 0.05), gold, T(0, -2.2, 0), self.pan)
        s.add(box(7.0, 0.22, 4.4, 0.10), gold, T(0, -0.11, 0), self.pan)
        W_, H_, D_ = 5.9, 1.7, 3.7
        card = paper("#b98a58")
        for m, q in ((box(W_, H_, .13, .03), (0, H_ / 2, D_ / 2)), (box(W_, H_, .13, .03), (0, H_ / 2, -D_ / 2)), (box(.13, H_, D_, .03), (-W_ / 2, H_ / 2, 0)), (box(.13, H_, D_, .03), (W_ / 2, H_ / 2, 0)), (box(W_, .13, D_, .03), (0, .08, 0))):
            s.add(m, card, T(*q), self.pan)
        self.flaps = []
        for m, at, ax, sg in ((box(W_ - .1, .10, 1.5, .03).at(T(0, 0, -.75)), (0, H_, -D_ / 2), "x", 1), (box(1.7, .10, D_ - .1, .03).at(T(-.85, 0, 0)), (-W_ / 2, H_, 0), "z", 1), (box(1.7, .10, D_ - .1, .03).at(T(.85, 0, 0)), (W_ / 2, H_, 0), "z", -1)):
            f = self.pan.node(T(*at))
            s.add(m, card, parent=f)
            self.flaps.append((f, f.m, ax, sg))
        straw = [T(g.uniform(-2.6, 2.6), H_ - .45 + g.uniform(-.3, .28), g.uniform(-1.3, 1.0)) @ R("y", g.uniform(0, 360)) @ R("z", g.uniform(55, 125)) for _ in range(420)]
        s.cloud(capsule(0.03, 1.2, 6), paper("#e9d9b0"), straw, self.pan)
        self.chin = Chinchilla(s, T(0, 0.42, -0.12) @ S(0.93), self.pan)
        self.front = self.pan.node(T(0, H_ / 2, D_ / 2 + 0.075))
        s.print(art(5.7, 1.6, self._label, 110), 5.7, 1.6, parent=self.front, base="#b98a58", rough=0.85)

        def mark(d, w, h, im):
            red_ = (150, 20, 26, 235)
            d.rounded_rectangle((w * .03, h * .04, w * .97, h * .96), h * .10, outline=red_, width=int(h * .05))
            for y, t in ((.31, "VERY"), (.69, "LIGHT")):
                d.text((w / 2, h * y), t, font=pil_font(h * .36), fill=red_, anchor="mm")
        self.mark = s.print(art(1.75, 1.15, mark, 150), 1.75, 1.15, T(0.13, -0.02, 0.012) @ R("z", 7), self.front, base="#b98a58", rough=0.85)
        self.stamp = n.node()
        s.add(box(1.95, 1.3, 0.35, 0.06), mat("#7a1018", 0.5), T(0, 0, 0.18), self.stamp)
        s.add(box(2.15, 1.5, 0.6, 0.12), wood("#c88d52", "#8a5a30"), T(0, 0, 0.62), self.stamp)
        s.add(lathe(fillet([(0, 0), (0.42, 0), (0.30, .5), (0.30, 1.1), (0.62, 1.7), (0.5, 2.3), (0, 2.45)], .14, 4), 36), wood("#7c2f1e", "#4b1a10", coat=0.8), T(0, 0, 0.9) @ R("x", 90), self.stamp)

        k = 260
        a, q = g.uniform(0, TAU, k), g.uniform(.5, 3.6, k)
        self.chip0 = np.array([T(self.boom[0] + 1.6 * c * math.cos(b_), top + .02, self.boom[1] + c * math.sin(b_)) @ R("y", 57 * b_) @ S(e) for b_, c, e in zip(a, q, g.gamma(2.2, .4, k))])
        self.chip_v = np.stack([np.cos(a) * g.uniform(1, 9, k), g.gamma(2.6, 2.6, k), np.sin(a) * g.uniform(1, 7, k)], 1)
        self.chip_s = unit(g.normal(size=(k, 3))), g.uniform(-900, 900, k)
        self.chips = s.cloud(extrude(Polygon([(-.13, -.06), (.12, -.09), (.03, .13)]), 0.05, 0.008), mat("#e8efec", 0.6), self.chip0, n)

        w = L(33)[0]["parts"] + L(33)[1]["parts"]
        cap = lambda *p, at, size, width, **k: Caption(s, [word("".join(q for q, _ in p), *p)], (*at,), size, width, parent=n, **{**MACHINE, **k})
        self.caps = [cap(("Post-", w[0][1]), ("Chinchilla,", L(33)[0]["parts"][1][1]), at=(0, 0.0, -0.62), size=1.8, width=13.6, style="flip", leave=255.0),
                     cap(*L(33)[1]["parts"], at=(0, 0.0, -0.62), size=2.05, width=13.4, style="drop")]
        s.panel((-6.4, 8.8, 2.6), (-0.8, 4.2, -4), 5, 3.5, 3.6, "#ffd7a8", n)
        s.panel((7.4, 7.6, 1.5), (0, 3.5, -4), 2.5, 4, 2.2, "#b4ccff", n)
        s.panel((-2.5, 5.2, 5.5), (-1, 5.2, -4), 3, 2, 1.5, "#f2f0ff", n)
        s.panel((-6.6, 8.0, -7.6), (-1, 5, -4.4), 2.4, 2.4, 13.0, "#cfe2ff", n)
        s.panel((4.4, 8.6, -7.6), (-1, 5, -4.4), 3.2, 2.2, 13.0, "#ffe3c0", n)
        s.panel((0, 8.85, -6.6), (0, 3, -9.5), 13, 0.8, 0.45, "#ffcf96", n)

    def _shard(self, s, n, pg, m, top, g):
        pg = pg.buffer(-0.035)
        if pg.geom_type != "Polygon" or pg.area < 0.03:
            return
        c = np.array(pg.centroid.coords[0])
        nd = n.node()
        m0 = extrude(pg, 0.55, 0.0).at(T(0, top, 0) @ R("x", 90) @ T(0, 0, 0.275))
        nn = m0.n[m0.f]
        up = (nn[:, :, 1] > 0.9).all(1) | (m0.v[m0.f][:, :, 2] > -1.36).all(1)
        for sel, mm in ((up, m), (~up, self.raw)):
            s.add(Mesh(m0.v, m0.n, m0.f[sel], m0.e, m0.uv), mm, parent=nd).seed = 0.5
        d = c - self.boom
        r = np.linalg.norm(d) + 1e-6
        self.shards.append((nd, np.array([c[0], top, c[1]]), d / r, r, g.uniform(.6, 1.4), g.uniform(-1, 1, 2)))

    @staticmethod
    def _label(d, w, h, im):
        dark = ink("#2a1a12", 235)
        f = lambda k, name=MONO: pil_font(h * k, name)
        d.rounded_rectangle((w * .035, h * .12, w * .345, h * .88), h * .04, fill=ink("#efe6d2"))
        for i, (t, k) in enumerate((("TO: THE FUTURE", .095), ("1 chinchilla", .115), ("(compute-optimal)", .085), ("Posted March 2022", .078))):
            d.text((w * .055, h * (.245 + .175 * i)), t, font=f(k), fill=dark, anchor="lm")
        cols = (("#a3282a", "#f6ead0"), ("#23566b", "#f1c25a"), ("#2f6b52", "#f6ead0"), ("#d99a2b", "#5a1d1d"), ("#7c2f3a", "#f2b9a8"))
        x, y0 = w * .70, h * .10
        sw, sh = h * .33, h * .37
        for i in range(6):  # postage
            c, e = cols[i % 5]
            px, py = x + (i % 3) * sw * .98 + (i % 2) * 3, y0 + (i // 3) * sh * 1.08
            t = Image.new("RGBA", (int(sw * .9), int(sh * .96)), (0, 0, 0, 0))
            q = ImageDraw.Draw(t)
            W_, H_ = t.size
            q.rectangle((0, 0, W_, H_), fill=ink("#f7f0df"))
            r = W_ * .045
            for u in np.linspace(0, W_, 9):
                for v in (0, H_):
                    q.ellipse((u - r, v - r, u + r, v + r), fill=(0, 0, 0, 0))
            for v in np.linspace(0, H_, 10):
                for u in (0, W_):
                    q.ellipse((u - r, v - r, u + r, v + r), fill=(0, 0, 0, 0))
            q.rectangle((W_ * .12, H_ * .11, W_ * .88, H_ * .89), fill=ink(c))
            m = (W_ / 2, H_ * .47)
            if i % 3 == 0:
                q.polygon([(m[0] + W_ * k * math.cos(a), m[1] + W_ * k * math.sin(a)) for a, k in zip(np.linspace(-math.pi / 2, 1.5 * math.pi, 11)[:-1], (.29, .12) * 5)], fill=ink(e))
            elif i % 3 == 1:
                for k in range(3):
                    q.polygon([(m[0], m[1] - H_ * (.28 - .12 * k)), (m[0] - W_ * (.15 + .06 * k), m[1] + H_ * (.02 + .11 * k)), (m[0] + W_ * (.15 + .06 * k), m[1] + H_ * (.02 + .11 * k))], fill=ink(e))
            else:
                q.ellipse((m[0] - W_ * .24, m[1] - W_ * .24, m[0] + W_ * .24, m[1] + W_ * .24), fill=ink(e))
                q.ellipse((m[0] - W_ * .10, m[1] - W_ * .30, m[0] + W_ * .32, m[1] + W_ * .12), fill=ink(c))
            q.text((W_ * .82, H_ * .80), str(10 + 22 * i), font=pil_font(H_ * .14), fill=ink("#f7f0df"), anchor="rm")
            t = t.rotate((-3, 2, 4, -2, 3, -5)[i], expand=True, resample=Image.BICUBIC)
            im.paste(t, (int(px), int(py)), t)
        for k in range(4):  # cancellation waves
            pts = [(u, h * (.32 + .085 * k) + h * .022 * math.sin(u / w * 95)) for u in np.linspace(w * .60, w * .93, 80)]
            d.line(pts, fill=(20, 18, 24, 190), width=int(h * .013))

    def play(self, s, b):
        t = twos(b)
        hit = 256.0
        z = b - hit
        fell = into(ramp(b, 255.93, 256.02), 2)
        ring_ = math.exp(-7.5 * max(0, z)) * math.sin(max(0, z) * 26) if z > 0 else 0
        sink = 0.95 * fell
        self.scale.m = T(0, self.TOP - sink, 0) @ T(-1, 0, -4.9) @ R("z", -2.6 * fell + 1.4 * ring_) @ R("x", 2.5 * fell) @ T(1, 0, 4.9)
        tap = 0.16 * math.exp(-7 * max(0, b - 253.12)) * math.cos((b - 253.12) * 24) if b > 253.12 else 0
        bob = 0.05 * math.sin(b * 6.3)
        y = 3.42 - tap + bob * (z < 0)
        self.pan.m = T(-1.0, y + (self.TOP + 0.75 - sink - y) * fell + 0.28 * abs(ring_), -4.9) @ R("z", -2.6 * fell + 1.6 * ring_)
        for f, m, ax, sg in self.flaps:
            open_ = -24 + 16 * math.exp(-4 * max(0, z)) * math.sin(max(0, z) * 21 + .4) * (z > 0) + 1.5 * math.sin(b * 3)
            f.m = m @ R(ax, sg * -open_ if ax == "z" else open_)
        self.whole.show = z < -0.05
        for nd, c, d, r, k, w in self.shards:
            nd.show = not self.whole.show
            drop = 1.15 / (1 + (r / 4.2) ** 2.6)
            tilt = 9.5 * (0.7 + 0.3 * k) / (1 + (r / 4.5) ** 2)
            pop = 0.30 * k * abs(ring_) * math.exp(-r / 6)
            nd.m = T(c[0], c[1] - (drop - pop) * fell, c[2]) @ R((-d[1], 0, d[0]), tilt * fell) @ R("y", 2.2 * w[0] * fell) @ T(*-c)
        # needle: package weight, then every weight there is
        self.head.m = T(*self.DIAL) @ R("z", -9 * fell + 5 * ring_)
        light = -112 + 30 * spring(b - 253.12, 1.3, 2.5) + 3 * math.sin(b * 6.3)
        if b < 255.93:
            self.needle.m = R("z", -light)
        elif b < 256.06:
            self.needle.m = R("z", -mix(light, 135, into(ramp(b, 255.93, 256.06), 1.5)))
        else:
            q = b - 256.06
            self.needle.m = T(6.0 * q, 13 * q - 13 * q * q, 11 * q) @ R("z", -135 - 1100 * q) @ R("x", 420 * q)
        self.needle.show = b < 257
        ext = 2.3 * spring(t - 256.06, 1.6, 2.6)
        for i, c in enumerate(self.coil):
            f = i / 11
            c.show = z > 0.06
            c.m = T(0.25 * math.sin(f * 3 + t * 9) * f * ext * .5, 0.5 * ext * f * f + 0.10, 0.1 + ext * f) @ R("x", 90 - 38 * f * min(1, ext)) @ S(1 - .35 * f)
        chew = math.sin(t * TAU * 2.0)
        jig = 0.24 * math.exp(-6.5 * max(0, z)) * math.cos(max(0, z) * 20) if z > 0 else 0.10 * -tap
        self.chin.pose(chew=chew, head=(-8 + 5 * math.sin(t * .8), 4, 4 * math.sin(t * 1.1)), squash=jig + 0.012 * math.sin(t * 5), ears=0.35 * abs(ring_) + 0.05 * math.sin(t * 12.6))
        self.chips.show = z > 0
        self.chips.m = tumble(self.chip0, self.chip_v, *self.chip_s, z, 26, 1.0, 0.25)
        q = b - 253.12
        far = 9 * (1 - into(ramp(b, 252.8, 253.12), 1.6)) if q < 0 else 9 * into(ramp(b, 253.5, 253.95), 2)
        self.stamp.m = self.pan.m @ T(0.13, 0.83, 1.95) @ R("z", 7) @ T(0.5 * far, 0.25 * far, far)
        self.stamp.show = b < 253.95
        self.mark.show = q > 0
        self.caps[0].frame(b)
        slam(self.caps[1], b)
        if z > 0:
            for i, (node, *_) in enumerate(self.caps[1].parts):
                node.m = T(0, (0.55, 0.0)[i] * abs(math.sin((t - hit) * 7)) * math.exp(-4 * (t - hit)), 0) @ node.m
        k, p = smooth(ramp(b, 253, 255.8)), out(ramp(b, 256.05, 256.9), 2)
        sh = shake(b, 253.12, 0.10) + shake(b, hit, 0.34, 24, 6.5)
        return dict(pos=mix((1.6, 5.6, 19.6), (0.9, 5.6, 18.9), k) + p * np.array([-0.5, 2.3, -1.2]) + sh, target=mix((0.35, 4.2, -4), (0.2, 4.2, -4), k) + p * np.array([-0.2, -0.45, 0]) + sh * .8,
                    fov=25.5, focus=(0, 4, -2.3), aperture=0.13)


# ---------------------------------------------------------------- 34

def _snowball(p):
    r = np.linalg.norm(p, axis=1)
    d = p / (r[:, None] + 1e-9)
    k = np.sin(d[:, 0] * 5 + 2 * np.sin(d[:, 1] * 4)) * np.sin(d[:, 1] * 6 + 1.5 * np.sin(d[:, 2] * 5)) + 0.5 * np.sin(d[:, 2] * 11 + d[:, 0] * 7) * np.sin(d[:, 1] * 13)
    return r - 0.97 - 0.035 * k


class Smash:
    """Copies of one part of a fence. Those in the ball's way fly off when it reaches them; the rest stand."""

    def __init__(self, s, parent, mesh, material, rest, door, seed, reach=1.08, kick=1.0, tint=None):
        g = np.random.default_rng(seed)
        self.rest = np.array(rest)
        n = len(self.rest)
        p = self.rest[:, :3, 3]
        self.t = np.array([door.meets(q, reach) for q in p])
        r = np.array([door.r(t) if t < 900 else 1.0 for t in self.t])
        up = (p[:, 1] - r) / r
        self.v = np.stack([g.uniform(26, 50, n) * kick, 9 + 7 * up + g.uniform(-3, 9, n), p[:, 2] / r * g.uniform(5, 13, n) + g.uniform(-3, 5, n)], 1)
        self.axis, self.w = unit(g.normal(size=(n, 3)) + (0, 0, -.8)), g.uniform(180, 720, n)
        self.cloud = s.cloud(mesh, material, self.rest, parent, tint)

    def pose(self, b):
        self.cloud.m = tumble(self.rest, self.v, self.axis, self.w, b - self.t, 34, 0.12, 0.35)


class Fence(Door):
    """Breaking through each safety fence: a snowball gets bigger with everything we put in its way."""
    n, span = 34, (257.0, 261.0)
    whip_in, whip_out = 0.26, 0.24
    opens, swing = -0.6, 0.7
    warm = cool = 0.02
    slices = 4
    look = dict(ev=0.35, bloom=0.06, contrast=1.16)
    TILT = -7.0

    def slices_at(self, b):
        self.mid = b
        return 9

    HITS, AT = (257.1, 258.0, 259.0, 260.0), (0.0, 27.0, 59.0, 98.0)

    def r(self, b):
        return keys(b, (257.0, 1.7), (257.35, 2.5, lambda x: back(x, 1.5)), (257.95, 2.7), (258.35, 3.7, lambda x: back(x, 1.5)), (258.95, 3.9), (259.35, 5.0, lambda x: back(x, 1.5)), (259.95, 5.3), (260.4, 7.2, lambda x: back(x, 1.2)), (261.2, 7.8))

    def x(self, b):
        return float(self._x(b))

    def meets(self, p, reach):
        """The beat at which the ball touches a point, or 999."""
        r = self._r
        off = np.hypot(p[1] - r, p[2]) / (r * reach)
        front = self._X + r * np.sqrt(np.maximum(0, 1 - off**2))
        hit = (off < 1) & (front >= p[0]) & (self._X < p[0] + 1)
        return float(self._B[np.argmax(hit)]) if hit.any() else 999.0

    def set(self, s, n):
        from scipy.interpolate import PchipInterpolator
        for it in self.house.node.kids[-1].items[1:]:  # no walls: there is a mountain in here
            it.show = False
        ks = [(256.0, -30)] + [(h, a - self.r(h)) for h, a in zip(self.HITS, self.AT)] + [(261.4, 152)]
        self._x = PchipInterpolator(*zip(*ks))
        self._B = np.linspace(256.6, 261.3, 1200)
        self._X, self._r = self._x(self._B), np.array([self.r(b) for b in self._B])
        self.roll = np.concatenate([[0], np.cumsum(np.diff(self._X) / self._r[1:])])
        g = np.random.default_rng(34)
        s.sky, s.ground, s.soft = (0.20, 0.46, 0.86), (0.80, 0.66, 0.60), 0.30
        self.M = T(0, -1.0, -17) @ R("z", self.TILT)
        w = self.w = n.node()

        # the hill, the woods and the range behind
        hill = lambda x, z: 0.10 * np.sin(x * .5 + 1) * np.sin(z * .4) + np.clip(-z - 9, 0, 99) ** 1.25 * 0.10 * (1 + .3 * np.sin(x * .05 + 2)) - np.clip(z - 6, 0, 99) * 0.25
        s.add(sheet(lambda U, V: (U, hill(U, -V), -V), 320, 90, (-70, 230), (-26, 130)), snow("#d3def2"), parent=w)
        pal = [fir(s, h, T(0, -500, 0), w, sd, "#1f4b3c", 0.75) for sd, h in ((1, 11.0), (2, 14.0))]
        for tree in pal:
            tree.show = False
        branch = [(t_.items[1], t_.items[0]) for t_ in pal]
        spots = [(x, z) for x, z in zip(g.uniform(-60, 235, 230), -g.uniform(30, 100, 230))]
        for k, (br, trunk) in enumerate(branch):
            here = [T(x, hill(x, z) - 0.4, z) @ R("y", g.uniform(0, 360)) @ S(g.uniform(.95, 1.6)) for x, z in spots[k::2]]
            s.cloud(br.mesh, mat("#3a6a58", 0.6, spec=.4), np.concatenate([h @ br.m for h in here]), w, np.tile(br.tint, (len(here), 1)))
            s.cloud(trunk.mesh, wood("#5a3f2a", "#33211a", axis=1), here, w)
        for i, (z, hgt, c) in enumerate(((-150, 34, "#b9cdf0"), (-230, 62, "#a9bfe6"))):
            ridge = lambda U, V, q=i, hh=hgt, zz=z: (U, hh * np.clip(1 - np.abs(V), 0, 1) ** .8 * (0.55 + 0.30 * np.sin(U * .031 + q * 2) + 0.16 * np.abs(np.sin(U * .083 + q)) + 0.06 * np.sin(U * .31)) - 14, zz + V * 40 + 3 * np.sin(U * .2))
            s.add(sheet(ridge, 260, 24, (-260, 460), (1, -1)), snow(c), parent=w)

        # 1: a white picket fence
        cross = lambda X, x, y, z=0.0, a=58: T(X, 0, 0) @ R("y", a) @ T(x, y, z)
        white = paint("#f3efe4", wear=0.5, axis=1)
        X = self.AT[0]
        self.bits = [Smash(s, w, extrude(Polygon([(-.27, 0), (.27, 0), (.27, 2.5), (0, 2.95), (-.27, 2.5)]), .13, .03).at(T(0, -1.4, 0)), white, [cross(X, x, 1.4) @ R("z", g.normal(0, 1.2)) for x in np.arange(-6.6, 24, .74)], self, 1, 1.3)]
        self.bits += [Smash(s, w, box(1.45, .24, .12, .03), white, [cross(X, x, y, -.14) for x in np.arange(-6.2, 24, 1.48)], self, 2 + int(y), 1.3) for y in (.75, 1.95)]
        # 2: a rope and a polite sign
        X = self.AT[1]
        pole = join(cyl(.17, 2.7, .03, seg=20), sphere(.27, 20).at(T(0, 2.85, 0)), cyl(.62, .16, .05, seg=28)).at(T(0, -1.35, 0))
        self.bits.append(Smash(s, w, pole, brass(), [cross(X, x, 1.35) for x in np.arange(-7, 24, 3.1)], self, 5, 1.3))
        rope = tube(smooth_path([(-1.55, .55, 0), (-.8, -.12, 0), (0, -.32, 0), (.8, -.12, 0), (1.55, .55, 0)], 26), 0.13, 10)
        self.bits.append(Smash(s, w, rope, cloth("#a3182a"), [cross(X, x + 1.55, 1.95) for x in np.arange(-7, 22, 3.1)], self, 6, 1.4))

        def notice(big, small, bg, fg, size, sub):
            def f(d, W_, H_, im):
                d.rounded_rectangle((0, 0, W_ - 1, H_ - 1), H_ * .06, fill=ink(bg))
                d.rounded_rectangle((W_ * .025, H_ * .045, W_ * .975, H_ * .955), H_ * .05, outline=ink(fg), width=int(H_ * .022))
                for i, q in enumerate(big):
                    d.text((W_ / 2, H_ * ((.41 if small else .5) + size * 1.04 * (i - (len(big) - 1) / 2))), q, font=pil_font(H_ * size, "Caprasimo-Regular.ttf" if sub else MONO), fill=ink(fg), anchor="mm")
                if small:
                    d.text((W_ / 2, H_ * .84), small, font=pil_font(H_ * .11), fill=ink(fg), anchor="mm")
            return f

        def sign(image, wd, hg, m, base, seed):
            board = Smash(s, w, box(wd + .16, hg + .16, .16, .04), wood("#8a5c36"), [m], self, seed, 1.6)
            self.bits.append(board)
            self.faces.append((s.cloud(quad(wd, hg), s.printed(image, base, 0.55), [m], w), board))
        self.faces = []
        sign(art(6.4, 3.0, notice(("PLEASE", "KEEP OFF"), "THE SLOPE IS RESTING", "#f3ead4", "#7c1622", .29, True), 80), 6.4, 3.0, cross(X, 3.2, 4.1, .35, 40), "#f3ead4", 7)
        self.bits.append(Smash(s, w, box(2.3, 1.7, 2.1, .08), wood("#c08a55", "#7d5230"), [T(X - 1.2, .85, 1.0) @ R("y", 20)], self, 16, 1.4))
        # 3: chain-link
        X = self.AT[2]
        zig = tube([((-1) ** k * .24, -2.9 + .40 * k, .05 * (-1) ** k) for k in range(15)], 0.036, 6)
        st = steel(rough=.3, wear=.05)
        xs = np.arange(-7, 25, .43)
        self.bits.append(Smash(s, w, zig, st, [cross(X, x, 3.0) @ S(1 if i % 2 else -1, 1, 1) for i, x in enumerate(xs)], self, 8, 1.2, .8))
        self.bits.append(Smash(s, w, cyl(.14, 6.4, .03, seg=16).at(T(0, -3.2, 0)), st, [cross(X, x, 3.2) for x in np.arange(-7, 25, 4.0)], self, 9, 1.2, .8))
        self.bits.append(Smash(s, w, cyl(.10, 3.96, .02, seg=14).at(T(0, -1.98, 0)), st, [cross(X, x + 2, 6.05) @ R("z", 90) for x in np.arange(-7, 25, 4.0)], self, 10, 1.4, .8))
        sign(art(5.0, 2.6, notice(("NO SNOWBALLS", "BEYOND", "THIS POINT"), "", "#f0b32c", "#17120f", .20, False), 80), 5.0, 2.6, cross(X, 4.6, 3.9, .30, 50), "#f0b32c", 11)
        # 4: brick, with a steel gate
        X = self.AT[3]
        rows, bricks, tint = 14, [], []
        for j in range(rows):
            for i in range(24):
                x = -9.0 + 1.62 * i + .81 * (j % 2)
                if abs(x - 1.2) < 3.6 and j < 11:
                    continue
                bricks.append(cross(X, x, .37 + .74 * j))
                tint.append(np.array((1, 1, 1)) * g.uniform(.72, 1.15) * (1, g.uniform(.86, 1.05), g.uniform(.85, 1.05)))
        self.bits.append(Smash(s, w, box(1.56, .68, 1.0, .06), mat("#a4452f", .82, base2="#7a2f22", bump=.03, kind=6), bricks, self, 12, 1.12, .95, np.array(tint)))
        self.bits.append(Smash(s, w, box(1.75, .3, 1.3, .1), snow(), [cross(X, -9.0 + 1.75 * i, .37 + .74 * rows - .2) for i in range(22)], self, 13, 1.25))
        door_ = join(box(2.9, 7.6, .28, .05), *[box(.22, 7.6, .16, .03).at(T(x, 0, .2)) for x in (-1.2, 1.2)], *[box(2.9, .22, .16, .03).at(T(0, y, .2)) for y in (-3.5, 0, 3.5)], box(.18, 10.0, .14, .02).at(T(0, 0, .17) @ R("z", 0) @ S(1, .72, 1)))
        self.bits.append(Smash(s, w, door_, mat("#46586a", .38, coat=.5, metal=.4), [cross(X, 1.2 + q * 1.52, 4.0) for q in (-1, 1)], self, 14, 1.3, 1.0))
        sign(art(4.8, 2.4, notice(("AUTHORIZED", "SNOW ONLY"), "", "#e8edf2", "#a3182a", .26, False), 80), 4.8, 2.4, cross(X, 1.2, 5.0, .55, 58), "#e8edf2", 15)

        # snow thrown up by each blow and by the ball all the way down
        k = 420
        self.burst = []
        for i, (h, a) in enumerate(zip(self.HITS, self.AT)):
            r0 = self.r(h)
            q = np.array([T(a + g.uniform(-1, 1), g.uniform(.1, 1.7) * r0, g.normal(0, .55) * r0) @ S(e) for e in g.gamma(2.2, .5 + .13 * i, k)])
            v = np.stack([g.uniform(6, 48, k), g.gamma(2.2, 5, k), g.normal(0, 9, k)], 1)
            self.burst.append((h, s.cloud(sphere(.10, 8), snow(), q, w), q, v))
        self.bs = unit(g.normal(size=(k, 3))), g.uniform(-300, 300, k)
        self.wake0 = g.normal(size=(5, 260, 3)), g.random(260), g.gamma(2.0, .45, 260)
        self.wake = s.cloud(sphere(.10, 8), snow(), np.zeros((260, 4, 4)), w)

        # the ball. Whatever it breaks, it keeps.
        self.ball = w.node()
        self.skin = s.add(sdf(_snowball, (-1.2,) * 3, (1.2,) * 3, 0.045), snow("#f4f7ff", scale=1.0), parent=self.ball)
        self.stuck = []
        for h, mesh, m, cnt, ln in ((257.1, box(.5, 2.4, .13, .03), white, 9, 1.2), (258.0, cyl(.17, 2.6, .03, seg=16), brass(), 4, 1.2), (259.0, zig, st, 7, 2.6), (260.0, box(1.5, .7, .9, .06), mat("#a4452f", .82, base2="#7a2f22", bump=.03, kind=6), 16, .2)):
            for _ in range(cnt):
                d = g.normal(size=3)
                d[2] = abs(d[2]) * .8
                d /= np.linalg.norm(d)
                lean = d + .55 * g.normal(size=3)
                self.stuck.append((s.add(mesh, m, parent=self.ball), h + g.uniform(.05, .35), d, lean, ln))
        self.peg = Peg(s, None, w, scale=0.92)
        self.nut = Nutcracker(s, None, w, 0.46, style="chrome", base=False)
        b0 = self.nut.body.items
        self.legs = [[(it, it.m) for it in b0[:3]], [(it, it.m) for it in b0[3:6]]]
        self.sun = w.node()
        s.panel((-24, 31, 24), (0, 4, 0), 6, 6, 120, "#ffe2b8", self.sun)
        s.panel((26, 16, -26), (0, 5, 0), 9, 9, 22, "#ffb98c", self.sun)

        # a guardrail that keeps up with the camera and carries the words
        self.cam = n.node()
        rail = self.cam.node(T(0, -2.42, -9))
        s.add(box(14, 1.42, 0.2, 0.03), mat("#05070c", 0.6, spec=.2), T(0, 0.35, -0.42), rail)
        s.add(box(14, 0.16, 0.24, 0.02), s.printed(art(14, .3, self._hazard, 60), "#e9a02c", 0.4), T(0, 1.13, -0.42), rail)
        s.add(cyl(.055, 14, .01, seg=12), st, T(7, 1.25, -0.42) @ R("z", 90), rail)
        s.add(box(14, 0.12, 0.7, 0.02), steel(rough=.3, wear=0), T(0, -0.02, -0.15), rail)
        W = L(34)
        self.caps = [Caption(s, W[:2], (0, 0.09, 0), .98, 7.3, "pop", parent=rail, space=.36, depth=.2, **MACHINE),
                     Caption(s, W[2:], (0, 0.09, 0), .98, 7.5, "pop", parent=rail, space=.36, depth=.2, **MACHINE)]
        self.row = self.caps[0].root.m

    @staticmethod
    def _hazard(d, w, h, im):
        d.rectangle((0, 0, w, h), fill=ink("#e9a02c"))
        for x in range(-int(h), int(w), int(h * 2)):
            d.polygon([(x, h), (x + h, 0), (x + 2 * h, 0), (x + h, h)], fill=ink("#12100e"))

    def play(self, s, b):
        b = self.mid + 0.24 * (b - self.mid)  # a short shutter: crisp splinters, legible signs
        t = twos(b)
        self.house.node.show = self.leaf.show = b < 257.4
        r, X = self.r(b), self.x(b)
        a = math.degrees(np.interp(b, self._B, self.roll))
        M = self.w.m = self.M @ T(-X, 0, 0)  # the hill runs past; the ball and the words hold still for the camera
        kick = sum(math.exp(-7 * (b - h)) * math.sin((b - h) * 22) for h in self.HITS if b > h)
        self.ball.m = T(X, r - .05, 0) @ R("z", -a)
        self.skin.m = S(r)
        for it, h, d, lean, ln in self.stuck:
            it.show = b > h
            c = d * (r - .55 * ln)
            it.m = along(c, c + lean) @ T(0, 0 if ln > .5 else .3, 0)
        for q in self.bits:
            q.pose(b)
        for cloud, board in self.faces:
            cloud.m = board.cloud.m @ T(0, 0, .09)
        for h, c, q, v in self.burst:
            c.show = 0 < b - h < 1.6
            if c.show:
                c.m = tumble(q, v, *self.bs, b - h, 30, 0.0, 0)
        nv, ph, sz = self.wake0
        life = .5
        age = ((b / life + ph) % 1) * life
        lap = np.floor(b / life + ph).astype(int) % 5
        born = b - age
        rr, xx = np.interp(born, self._B, self._r), np.interp(born, self._B, self._X)
        v = nv[lap, np.arange(260)] * (4, 3, 5) + np.stack([0 * rr + 12, 5 + rr * 1.2, 0 * rr], 1)
        p = np.stack([xx, 0 * xx + .1, np.sign(nv[lap, np.arange(260), 2]) * rr * .3], 1) + v * age[:, None] - np.array([0, 17, 0]) * age[:, None] ** 2
        m = np.repeat(np.eye(4)[None], 260, 0)
        m[:, :3, :3] *= (sz * (1 - age / life) * (.6 + rr / 5) * (p[:, 1] > 0))[:, None, None]
        m[:, :3, 3] = p
        self.wake.m = m

        # Peg watches the sign, then goes around with the ball
        got = self.meets((self.AT[1] - 1.2, 3.0, 1.0), 1.15)
        if b < got:
            self.peg.pose(head=(0, -12, 0), arms=((60, 20), (14, 112)), at=T(self.AT[1] - 1.2, 1.7, 1.0) @ R("y", -38) @ S(.92), hop=.25 * abs(math.sin(t * 9)))
        else:
            wv = 25 * math.sin(t * 13)
            a0 = math.degrees(np.interp(got, self._B, self.roll))
            self.peg.pose(head=(0, -8, 8 * math.sin(t * 9)), arms=((105 + wv, 8), (105 - wv, 8)), at=T(X, r, 0) @ R("z", a0 - a - 15) @ T(0, -.12 * r - 1.6, .90 * r) @ S(.92))
        # the performer. Knees up.
        jog = t * TAU * 1.0
        sw = math.sin(jog)
        for k, leg in enumerate(self.legs):
            x, q = (-.55, .55)[k], sw * (1 if k else -1)
            for it, m0 in leg:
                it.m = T(x, 1.75, 0) @ R("x", -34 * q) @ T(-x, -1.75 + .55 * max(0, q), 0) @ m0
        self.nut.pose(jaw=.15 + .3 * abs(sw), head=(-14, -4, 5 * math.sin(jog)), arms=((22, 40 * sw), (22, -40 * sw)), spark=.45, lean=(7, 5 * math.sin(t * 4.4)), at=T(X, 2 * r - .06 + .16 * abs(math.cos(jog)) + .5 * max(0, kick), 0) @ R("y", 38) @ S(.46))
        self.sun.m = T(X, 0, 0)

        # alongside, a little ahead, dropping back as it grows
        grow = keys(b, (257.0, 0.0), (257.9, .22), (258.9, .60), (259.9, .86), (260.9, 1.0))
        ahead = keys(b, (257.0, 6.0), (258.0, 8.0), (259.0, 9.5), (260.0, 10.5), (261, 9.0))
        pos = np.array([X + ahead, mix(5.4, 9.6, grow), mix(19.5, 34, grow)])
        tgt = np.array([X + mix(2.6, 3.6, grow), mix(3.5, 8.5, grow), 0])
        sh = sum((shake(b, h, .16 + .10 * i, 33, 4.0) for i, h in enumerate(self.HITS)), np.zeros(3))
        P_, G_ = (M @ [*(pos + sh), 1])[:3], (M @ [*(tgt + sh * .5), 1])[:3]
        f = unit(G_ - P_)
        rt = unit(np.cross(f, (0, 1, 0)))
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = rt, np.cross(rt, f), -f, P_
        self.cam.m = m
        for c in self.caps:
            c.frame(b)
        self.caps[0].root.m = self.row @ T(0, -2.2 * into(ramp(b, 258.32, 258.46), 2), 0)
        self.caps[0].root.show = b < 258.46
        return dict(pos=P_, target=G_, fov=30, focus=13.0, aperture=0.022)


# ---------------------------------------------------------------- 35

def _brick(w, h, d, x=0.0, y=0.0, z=0.0, uv=None):
    """Twelve triangles, no bevel. uv = (u0, v0, u1, v1) for the front, the rest takes the texture's first corner."""
    V, N, F, U = [], [], [], []
    for ax in range(3):
        for sg in (-1, 1):
            a, b = (ax + 1) % 3, (ax + 2) % 3
            k = len(V)
            for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[ax], p[a], p[b] = sg, i, j
                q = np.zeros(3)
                q[ax] = sg
                V.append(p * (w / 2, h / 2, d / 2) + (x, y, z)), N.append(q)
                front = uv is not None and ax == 2 and sg > 0
                U.append((uv[0] + (uv[2] - uv[0]) * (p[0] + 1) / 2, uv[3] - (uv[3] - uv[1]) * (p[1] + 1) / 2) if front else (0.02, 0.012))
            F += [(k, k + 1, k + 2), (k, k + 2, k + 3)] if sg > 0 else [(k, k + 2, k + 1), (k, k + 3, k + 2)]
    return Mesh(V, N, F, uv=U)


class Farm(Door):
    """Hundred thousand GPU: a Christmas tree farm at dusk, and every tree is a graphics card. There really are 100,000."""
    n, span = 35, (261.0, 265.0)
    whip_in, whip_out = 0.32, 0.3
    opens, swing = -0.6, 0.7
    warm = cool = 0.02
    look = dict(ev=0.15, bloom=0.09, contrast=1.25)
    COLS, ROWS = 500, 200
    ROAD, YARD = -112.0, -232.0      # where "Hundred thousand" and "GPU" stand

    def slices_at(self, b):
        return 4 if min(abs(b - h + .05) for h in (263, 263.5, 264)) < .16 else 2

    @staticmethod
    def land(x, z):
        far = np.clip((-np.asarray(z, float) - 260) / 640, 0, 1.2)
        return 34 * far**1.7 * (1 + .25 * np.sin(np.asarray(x) * .008 + 1.0)) + 9 * far * np.sin(np.asarray(x) * .017 + np.asarray(z) * .011) + .12 * np.sin(np.asarray(x) * .4) * np.sin(np.asarray(z) * .33)

    def set(self, s, n):
        for it in self.house.node.kids[-1].items[1:]:
            it.show = False
        g = np.random.default_rng(35)
        s.sky, s.ground, s.soft = (0.05, 0.10, 0.26), (0.10, 0.06, 0.07), 0.5
        s.add(sheet(lambda U, V: (U * (60 + V), self.land(U * (60 + V), 14 - V) - .12, 14 - V), 260, 300, (-1.3, 1.3), (0, 1120)), snow("#d5e2fb"), parent=n)

        # one card: an engraved front, a dark back, two open wells for the fans. 36 triangles.
        def face(d, W_, H_, im):
            d.rectangle((0, 0, W_, H_), fill=ink("#3b434f"))
            d.rectangle((W_ * .05, H_ * .02, W_ * .95, H_ * .98), fill=ink("#667180"))
            for q in range(9):
                y = H_ * (.445 + .0135 * q)
                d.line([(W_ * .12, y), (W_ * .88, y)], fill=ink("#2a303a"), width=int(H_ * .004))
            for cy in (.245, .755):
                rr = W_ * .425
                c = (W_ / 2, H_ * cy)
                d.ellipse((c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr), fill=ink("#c3ccd6"))
                rr *= .91
                d.ellipse((c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr), fill=ink("#0b0d11"))
                for k in range(9):  # painted blades, all a far card needs
                    a = k * TAU / 9 + cy
                    d.polygon([(c[0] + rr * u * math.cos(a + w), c[1] + rr * u * math.sin(a + w)) for u, w in ((.22, 0), (.93, .16), (.93, .52), (.22, .42))], fill=ink("#5d6775"))
                rr *= .27
                d.ellipse((c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr), fill=ink("#98a1ad"))
            d.polygon([(W_ * .05, H_ * .02), (W_ * .30, H_ * .02), (W_ * .05, H_ * .10)], fill=ink("#c99a3c"))
            d.polygon([(W_ * .95, H_ * .98), (W_ * .70, H_ * .98), (W_ * .95, H_ * .90)], fill=ink("#c99a3c"))
        metal_face = s.printed(art(1.6, 3.4, face, 150), "#3b434f", 0.34, spec=.6, coat=.3)
        card = join(_brick(1.6, 3.4, .30, 0, 1.7, 0, (0, 0, 1, 1)), _brick(1.72, .10, .46, 0, 3.43, -.02), _brick(.06, 3.4, .40, -.83, 1.7, -.02))
        x = np.concatenate([-(4.4 + 2.5 * np.arange(self.COLS // 2))[::-1], 4.4 + 2.5 * np.arange(self.COLS // 2)])
        z = -7.0 - 5.8 * np.arange(self.ROWS, dtype=float)
        z -= np.where(z < self.ROAD + 5, 13.0, 0)
        z -= np.where(z < self.YARD + 9, 24.0, 0)
        X_, Z_ = np.meshgrid(x, z)
        X_, Z_ = X_.ravel() + g.normal(0, .10, X_.size), Z_.ravel() + g.normal(0, .12, X_.size)
        N_ = X_.size
        yaw, lean, big = np.radians(g.normal(0, 5, N_)), np.radians(g.normal(0, 1.6, N_)), g.uniform(.88, 1.12, N_)
        c, q, cl, sl = np.cos(yaw), np.sin(yaw), np.cos(lean), np.sin(lean)
        m = np.zeros((N_, 4, 4))
        m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = c * cl, -c * sl, q
        m[:, 1, 0], m[:, 1, 1] = sl, cl
        m[:, 2, 0], m[:, 2, 1], m[:, 2, 2] = -q * cl, q * sl, c
        m[:, :3, :3] *= big[:, None, None]
        m[:, 0, 3], m[:, 1, 3], m[:, 2, 3], m[:, 3, 3] = X_, self.land(X_, Z_) - .12, Z_, 1
        tone = g.uniform(.75, 1.3, N_)
        self.cards = s.cloud(card, metal_face, m, n, np.stack([tone * g.uniform(.92, 1.05, N_), tone, tone * g.uniform(.98, 1.12, N_)], 1))
        self.count = len(self.cards.m)
        assert self.count == 100_000

        # lights on every one of them: green when it is working, amber when it is thinking
        d = np.hypot(X_, Z_)
        led = _brick(1, 1, 1)
        green = g.random(N_) < .62
        phase = g.integers(0, 4, N_)
        self.leds = []
        for on, color, pw in ((green, "#38ff8c", 10), (~green, "#ffa22e", 15)):
            for k in range(4):
                i = np.nonzero(on & (phase == k))[0]
                sz = (.065 + d[i] * .00029)
                p = np.zeros((len(i), 4, 4))
                p[:, 0, 0], p[:, 1, 1], p[:, 2, 2], p[:, 3, 3] = sz * 2.4, sz, sz, 1
                local = np.stack([np.full(len(i), .42), 3.26 + sz * .3, np.full(len(i), .17), np.ones(len(i))], 1)
                p[:, :3, 3] = np.einsum("nij,nj->ni", m[i], local)[:, :3]
                self.leds.append((s.cloud(led, glow(color, pw, camera_only=True), p, n), k + 2 * (not on[i[0]])))
        # fans that really turn, on the cards near enough to see
        near = np.nonzero((d < 150) & (np.abs(X_) < 12 + .52 * np.abs(Z_)))[0]
        blades = []
        for k in range(9):
            a, b_ = k * TAU / 9, k * TAU / 9 + .52
            v = np.array([(.13 * math.cos(a), .13 * math.sin(a), .05), (.60 * math.cos(a + .1), .60 * math.sin(a + .1), .09), (.60 * math.cos(b_), .60 * math.sin(b_), .0), (.13 * math.cos(b_), .13 * math.sin(b_), .01)])
            nn = np.cross(v[1] - v[0], v[2] - v[0])
            nn *= np.sign(nn[2]) / np.linalg.norm(nn)
            blades.append(Mesh(v, [nn] * 4, [(0, 1, 2), (0, 2, 3)]))
        hub = lathe(np.array([(.0, .13), (.15, .10), (.16, 0.0)])[::-1], 12, wear=False).at(R("x", 90))
        self.base = np.concatenate([m[near] @ T(0, 3.4 * (1 - cy), .17) for cy in (.245, .755)])
        self.speed, self.ph = g.uniform(.8, 1.7, len(self.base)) * np.where(g.random(len(self.base)) < .5, 1, -1), g.uniform(0, TAU, len(self.base))
        self.fans = s.cloud(join(blades, hub), mat("#aeb8c6", .3, metal=.4, coat=.4), self.base, n)
        cap = np.nonzero((d < 260) & (np.abs(X_) < 20 + .6 * np.abs(Z_)))[0]
        s.cloud(snowdrift(1.9, .34, .7, 3), snow("#e8f0ff"), m[cap] @ T(0, 3.42, 0) @ np.array([S(1, k, 1) for k in g.uniform(.5, 1.5, len(cap))]), n)

        # dusk
        def sky(d_, W_, H_, im):
            stops = ((0, (6, 12, 34)), (.35, (14, 32, 78)), (.62, (52, 78, 132)), (.78, (150, 122, 142)), (.88, (238, 160, 116)), (1, (255, 190, 128)))
            for y in range(H_):
                d_.line([(0, y), (W_, y)], fill=tuple(int(np.interp(y / H_, [a for a, _ in stops], [c_[k] for _, c_ in stops])) for k in range(3)) + (255,))
            q_ = np.random.default_rng(3)
            for _ in range(240):
                u, v, k = q_.uniform(0, W_), q_.uniform(0, H_ * .55), q_.uniform(.4, 1.3)
                d_.ellipse((u - k, v - k, u + k, v + k), fill=(220, 230, 255, 255))
        back_ = s.printed(art(24, 6, sky, 60), "#000000", 1.0, emit="#ffffff", glow=.62, spec=0)
        s.add(quad(3000, 640), back_, T(0, 262, -1290), n)
        ridge = lambda U, V: (U, 26 + (58 + 34 * np.sin(U * .0052 + .6) + 15 * np.sin(U * .0137) + 6 * np.sin(U * .041)) * V, -1180 + 0 * U)
        s.add(sheet(ridge, 300, 3, (-1100, 1100), (-1, 1)), mat("#26345c", .95, emit="#33487e", glow=.10, spec=0), parent=n)
        for zz, a in ((-330, .010), (-520, .016), (-760, .026)):  # evening haze
            s.add(quad(2400, 120), mat("#ffffff", 1.0, emit="#8fa3d8", glow=a, trans=1.0, thin=True, spec=0), T(0, 58, zz), n)
        # warm air: a pane so thin and so slightly rippled that it only bends the lights behind it
        air = lambda sg: sheet(lambda U, V: (U, V, sg * (.4 + .0075 * np.sin(V * .55 + 1.7 * np.sin(U * .11)) + .005 * np.sin(V * .9 + U * .23))), 260, 130, (-190, 190), (-70, 70))
        self.heat = s.add(join(air(1), air(-1)), mat("#ffffff", .03, trans=1.0, d=(0, 0, 0, 0)), T(0, 0, -262), n, mask=1)

        s.panel((-420, 520, 160), (0, 0, -260), 260, 260, 2600, "#7f9dff", n)
        s.panel((200, 480, -1100), (0, 0, -160), 700, 200, 4200, "#ff9f78", n)
        s.panel((-9, 15, 16), (0, 1, -14), 8, 5, 9.0, "#c6d6ff", n)

        # "Hundred thousand" on a steel gantry over the service road
        st = steel(rough=.3, wear=.05)
        w = L(35)
        Y0 = 4.6
        self.caps = [Caption(s, w[:2], (0, Y0 + .3, self.ROAD), 9.4, 64, "pop", parent=n, space=.42, depth=1.6, **MACHINE)]
        self.caps[0].dim = 1.7
        half = self.caps[0].width / 2 + 2.5
        s.add(box(2 * half, .7, 1.8, .06), st, T(0, Y0 - .1, self.ROAD), n)
        for xx in np.linspace(-half + 1, half - 1, 6):
            s.add(box(.5, Y0, .5, .04), st, T(xx, Y0 / 2 - .2, self.ROAD), n)
        self.lit = [s.bulb((xx, 3.0, self.ROAD + 9), 0.0, "#dbe8ff", .8, n, hidden=True) for xx in (-17, 17)]
        # the letters that land. Real letters, 45 cm to a side.
        G = w[2]["parts"]
        self.gpu = Caption(s, [word("GPU", *G)], (0, -1.2, self.YARD), 64, 150, "none", parent=n, depth=11, **MACHINE)
        self.gpu.dim = 2.8
        k = 1500
        self.kick = []
        for node, xx, hit, _, _ in self.gpu.parts:
            q = np.array([T(xx + a, .5, self.YARD + 6 + e) @ S(sz) for a, e, sz in zip(g.uniform(-22, 22, k), g.uniform(-5, 6, k), g.gamma(2.2, .24, k))])
            v = np.stack([(q[:, 0, 3] - xx) * g.uniform(.6, 3.6, k), g.gamma(2.4, 11, k), g.gamma(2, 9, k)], 1)
            self.kick.append((hit, s.cloud(sphere(.75, 8), snow(), q, n), q, v))
        self.ks = unit(g.normal(size=(k, 3))), 0 * v[:, 0]

        # Peg, come to cut one
        P = np.array([1.1, 0, -86.0])
        self.peg = Peg(s, T(*P) @ R("y", 62), n, scale=1.35)
        axe = self.peg.arms[1].node(T(0, -1.2, .05) @ R("x", 100))
        s.add(capsule(.07, 2.9, 12), wood("#c99a62", axis=1), T(0, -.7, 0), axe)
        s.add(extrude(Polygon([(0, -.25), (.75, -.5), (.75, .5), (0, .25), (-.28, .22), (-.28, -.22)]), .16, .04), steel(), T(0, 1.9, 0), axe)
        sled = n.node(T(P[0] - 3.9, -.05, P[2] + 1.0) @ R("y", 24))
        red = paint(RED, wear=.4)
        for xx in (-.8, .8):
            s.add(tube(smooth_path([(xx, .1, -2.6), (xx, .1, 1.7), (xx, .5, 2.5), (xx, 1.3, 2.6)], 30), .11, 8), red, parent=sled)
            for zz in (-1.8, 1.0):
                s.add(box(.14, .7, .14, .02), red, T(xx, .45, zz), sled)
        for xx in np.linspace(-.8, .8, 5):
            s.add(box(.3, .1, 4.6, .03), wood(axis=2), T(xx, .85, -.4), sled)
        s.add(card, metal_face, T(0, 1.15, 1.6) @ R("x", -90) @ S(1.15), sled)
        for zz in (-1.4, .6):
            s.add(box(2.0, .5, .12, .04), cloth("#d8b25e"), T(0, 1.13, zz), sled)
        pole = n.node(T(P[0] + 2.6, 0, P[2] + .6))
        s.add(cyl(.09, 5.2, .02, seg=12), iron(), parent=pole)
        s.add(tube([(0, 5.1, 0), (-.5, 5.35, 0), (-1.0, 5.1, 0)], .06, 8), iron(), parent=pole)
        s.add(box(.75, .95, .75, .08), glow("#ffb65c", 13, camera_only=True), T(-1.0, 4.5, 0), pole)
        for yy in (4.0, 5.0):
            s.add(box(.95, .12, .95, .03), iron(), T(-1.0, yy, 0), pole)
        s.bulb((-1.0, 4.3, 1.2), 7, "#ffac55", .4, pole, hidden=True)

    def play(self, s, b):
        t = twos(b)
        self.house.node.show = self.leaf.show = b < 261.5
        spin = (b * 14 * self.speed + self.ph)
        c, q = np.cos(spin), np.sin(spin)
        rot = np.zeros((len(spin), 4, 4))
        rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2], rot[:, 3, 3] = c, -q, q, c, 1, 1
        self.fans.m = self.base @ rot
        for cl, k in self.leds:
            cl.emit = 1.0 if math.sin(b * (1.9 + .37 * k) + k * 1.7) > -.55 else .12
        self.heat.m = T(0, 14 + (b - 261) * 5.0, -262)
        for c_ in self.caps:
            c_.frame(b)
        lit = [ramp(b, h - .1, h + .1) for h in (261.0, 262.0)]
        for lamp, k in zip(self.lit, lit):
            lamp.power = 8 * k
        self.gpu.frame(b)
        for node, x, hit, tilt, _ in self.gpu.parts:
            u = ramp(b, hit - .42, hit)
            z = b - hit
            sq = .10 * math.exp(-7 * z) * math.cos(z * 24) if z > 0 else 0
            node.show = u > 0
            node.m = T(x, 150 * (1 - u**1.8), 0) @ R("z", tilt * .8 + 7 * (1 - u) * (1 if tilt > 0 else -1)) @ S(1 + sq * .6, 1 - sq, 1)
        for h, c_, q0, v in self.kick:
            c_.show = 0 < b - h < 1.9
            if c_.show:
                c_.m = tumble(q0, v, *self.ks, b - h, 95, .2, 0)
        hop = sum(1.3 * abs(math.sin((t - h) * 7)) * math.exp(-5 * (t - h)) for h in (263, 263.5, 264) if t > h)
        look = ramp(t, 263, 263.2)
        self.peg.pose(head=(8 * math.sin(t * 2), -8 - 20 * look, 0), arms=((10 + 80 * look, 30 + 50 * look), (24, 128 + 10 * look)), hop=hop, at=self.peg.place)
        # in low over the rows, then up
        k, up = smooth(ramp(b, 261.0, 262.9)), smooth(ramp(b, 262.35, 264.05))
        drift = ramp(b, 264.0, 265.0)
        pos = mix(mix((-.6, 4.7, 13), (0.8, 8.6, -30), .25 * ramp(b, 261, 262.9) + .75 * k), (0.4, 39, 1.0), up) + drift * np.array([0, 2.5, -3])
        tgt = mix((0, mix(6.8, 4.6, k), -112), (0, 12.0, -190), up)
        for i, h in enumerate((263, 263.5, 264)):
            pos = pos + shake(b, h, .7, 30, 4)
        return dict(pos=pos, target=tgt, fov=mix(29, 35, up), roll=mix(-2.5 * (1 - k), 0, up), focus=(0, 5, self.ROAD + 10), aperture=mix(.035, .10, up))


# ---------------------------------------------------------------- 36

class Askew(Door):
    """RLHF goes askew: the employee of the month hides a hole in the wall, and the hole looks back."""
    n, span = 36, (265.0, 269.0)
    whip_in, whip_out = 0.30, 0.28
    opens, swing = -0.6, 0.7
    warm = cool = 0.5
    look = dict(ev=0.12)
    WALL = -5.0                       # front of the wall
    NAILS = np.array([(-3.45, 8.05), (2.75, 8.05)])
    SIZE = (6.7, 4.7)                 # outside of the frame
    KNOCKS = ((265.0, -6.0), (265.5, 7.5), (266.0, -8.5), (266.5, 10.0))

    def slices_at(self, b):
        return 7 if b < 267.3 or 267.95 < b < 268.6 else 3

    def set(self, s, n):
        g = np.random.default_rng(36)
        Z = self.WALL
        side = mat("#5d7d80", .6, base2="#5d7d80")
        Room(s, back=mat("#050608", .9), floor=mat("#3a4046", .35, coat=.6, coat_rough=.15), sides=side, parent=n)
        # wall: pale green paint, dark dado, a hole someone has been keeping quiet about
        a = np.linspace(0, TAU, 46, False)
        rr = 1.98 + .15 * np.sin(3 * a + 1) + .13 * np.sin(7 * a) + g.uniform(-.13, .13, 46)
        self.eye_at = np.array([.30, 5.98])
        ragged = lambda k, j=0.0: Polygon([(self.eye_at[0] + (q * k + j * math.sin(9 * t_)) * math.cos(t_), self.eye_at[1] + (q * k + j * math.cos(8 * t_)) * math.sin(t_)) for q, t_ in zip(rr, a)])
        s.add(extrude(rect(-8.4, 2.35, 8.4, 9.4).difference(ragged(1.0)), .12, .01), paint("#a9c4b4", wear=.12, bump=.012, under="#f0ead8"), T(0, 0, Z - .06), n)
        s.add(extrude(rect(-8.4, 2.35, 8.4, 9.4).difference(ragged(.94, .05)), .30, .02), plaster("#e9e2d2", "#cfc5b0"), T(0, 0, Z - .28), n)
        for i in range(17):  # laths, snapped where the hole is
            y = 2.7 + .42 * i
            h = self.eye_at[1] - y
            hw = math.sqrt(max(0, 1.82**2 - h * h))
            for sg in (-1, 1):
                x1 = self.eye_at[0] + sg * max(0, hw - g.uniform(-.1, .45))
                ln = abs(sg * 8.4 - x1)
                s.add(box(ln, .30, .14, .02), wood("#a47a4e", "#6b4526", rough=.8, coat=0), T((sg * 8.4 + x1) / 2, y, Z - .52), n)
        s.add(box(16.8, 2.35, .34, .03), paint("#2f4f4a", wear=.15), T(0, 1.17, Z - .12), n)
        s.add(box(16.8, .24, .5, .06), wood("#7a4b2a", "#4a2a16", coat=.6), T(0, 2.40, Z + .05), n)
        s.add(box(16.8, .5, .46, .06), wood("#7a4b2a", "#4a2a16", coat=.6), T(0, .25, Z + .1), n)
        for x in np.arange(-7, 8, 2.8):
            s.add(ring(2.1, 1.25, .1, .1, .03), paint("#2f4f4a", wear=.25), T(x, .72, Z + .06), n)

        # what is behind it
        self.beast = n.node(T(*self.eye_at, Z - 2.6))
        dark, gun = metal("#23262c", .30, wear=.2, tarnish="#0d0e10"), metal("#4c525c", .25, wear=.1, tarnish="#22252a")
        q = self.beast
        for R0, rad, zz, m in ((2.75, .42, -.2, dark), (2.15, .26, .25, gun), (1.62, .16, .5, dark)):
            s.add(torus(R0, rad, 72, 16), m, T(0, 0, zz) @ R("x", 90), q)
        s.add(cyl(2.7, .5, .05, seg=72), dark, T(0, 0, -.7) @ R("x", 90), q)
        for k in range(18):
            t_ = k * TAU / 18
            s.add(cyl(.11, .2, .03, seg=6), gun, T(2.15 * math.cos(t_), 2.15 * math.sin(t_), .42) @ R("x", 90), q)
        teeth = Polygon([((r_ + (.22 if i % 4 < 2 else 0)) * math.cos(TAU * i / 112), (r_ + (.22 if i % 4 < 2 else 0)) * math.sin(TAU * i / 112)) for r_ in (3.0,) for i in range(112)])
        self.gear = s.add(extrude(teeth.difference(Polygon([(2.5 * math.cos(t_), 2.5 * math.sin(t_)) for t_ in np.linspace(0, TAU, 60)])), .3, .04), gun, T(0, 0, -.55), q)
        for k in range(9):  # cables
            t_ = g.uniform(0, TAU)
            p0 = np.array([2.6 * math.cos(t_), 2.6 * math.sin(t_), -.2])
            s.add(tube(smooth_path([p0, p0 * 1.12 + (0, -.3, .7), p0 * 1.35 + (0, -.9, .5), p0 * 1.9 + (0, -1.6, -.4)], 30), g.uniform(.07, .16), 10), mat(("#101114", "#5c1016", "#101114")[k % 3], .4, coat=.6), parent=q)
        self.ball = q.node()
        s.add(sphere(1.5, 56), mat("#0c0d10", .16, coat=1.0, coat_rough=.03), parent=self.ball)
        self.iris = s.add(torus(.80, .30, 64, 14).at(R("x", 90) @ S(1, .42, 1)), glow("#ff7a14", 2.6, camera_only=True), T(0, 0, 1.22), self.ball)
        s.add(cyl(.62, .1, .02, seg=48), mat("#020203", .1, coat=1), T(0, 0, 1.30) @ R("x", 90), self.ball)
        s.add(sphere(.16, 16), glow("#fff0cf", 24, camera_only=True), T(-.30, .32, 1.44), self.ball)
        for k in range(28):
            t_ = k * TAU / 28
            s.add(box(.035, .52, .03, .005), mat("#1a0d04", .4), T(.80 * math.cos(t_), .80 * math.sin(t_), 1.36) @ R("z", math.degrees(t_) - 90), self.ball)
        self.lids = []
        for sg in (1, -1):  # steel eyelids
            half = sphere(1.88, 56)
            up = (half.v[half.f][:, :, 1] >= -1e-4).all(1)
            l_ = q.node()
            s.add(Mesh(half.v, half.n, half.f[up], half.e, half.uv), metal("#6b727d", .22, wear=.05, tarnish="#33373d"), S(1, sg, 1), l_)
            self.lids.append((l_, sg))
        self.eyelight = s.bulb((0, 0, 2.6), 0.0, "#ff9d3c", .3, q, hidden=True)
        self.cave = s.panel((-1.8, 4.0, .9), (0, 0, 0), 1.6, .8, 0.0, "#9fc4ff", q)

        # the portrait
        W_, H_ = self.SIZE
        c = self.NAILS.mean(0) - (0, H_ / 2 - .22)
        self.rest = np.array([c[0], c[1], Z + .32])
        self.frame_ = n.node(T(*self.rest))
        f = self.frame_
        gold = foil("#e2b04a", .2)
        prof = extrude(rect(-W_ / 2, -H_ / 2, W_ / 2, H_ / 2).difference(rect(-W_ / 2 + .55, -H_ / 2 + .55, W_ / 2 - .55, H_ / 2 - .55)), .34, .14, 5)
        s.add(prof, gold, parent=f)
        for k, w_ in ((.16, .10), (.50, .07)):
            s.add(extrude(rect(-W_ / 2 + k, -H_ / 2 + k, W_ / 2 - k, H_ / 2 - k).difference(rect(-W_ / 2 + k + w_, -H_ / 2 + k + w_, W_ / 2 - k - w_, H_ / 2 - k - w_)), .46, .025), gold, parent=f)
        rose = join(*[sphere(.17, 14, 1, 1, .5).at(T(.24 * math.cos(t_), .24 * math.sin(t_), .0)) for t_ in np.linspace(0, TAU, 6, False)], sphere(.15, 14, 1, 1, .8).at(T(0, 0, .06)))
        for x in (-1, 1):
            for y in (-1, 1):
                s.add(rose, gold, T(x * (W_ / 2 - .27), y * (H_ / 2 - .27), .19), f)
        s.print(art(5.7, 3.7, self._portrait, 170), 5.7, 3.7, T(0, 0, .02), f, base="#e9dfc6", rough=.45, coat=.5, coat_rough=.08)
        s.add(box(W_ - .3, H_ - .3, .1, .02), wood("#8a6a48", rough=.8, coat=0), T(0, 0, -.12), f)
        for x, y in self.NAILS:
            s.add(torus(.13, .035, 18, 7).at(R("x", 90)), brass(), T(x - c[0], y - c[1] + .02, -.05), f)
        self.nails = []
        for x, y in self.NAILS:
            nd = n.node()
            s.add(join(cyl(.045, .8, .01, seg=10), cyl(.12, .06, .015, seg=16).at(T(0, .78, 0))), steel(), T(0, 0, -.35) @ R("x", 90), nd)
            self.nails.append((nd, np.array([x, y, Z + .28])))
        self.ribbons = []
        for i, (txt, col) in enumerate((("HELPFUL", "#1f4f8f"), ("HARMLESS", "#a3282a"), ("HONEST", "#2f6b52"))):
            nd = f.node()
            tag = lambda d, w, h, im, q_=txt: d.text((w / 2, h * .5), q_, font=pil_font(h * .60), fill=ink("#fff8e6"), anchor="mm")
            wd = 1.95
            s.add(extrude(Polygon([(-wd / 2, -.95), (wd / 2, -.95), (wd / 2, -.40), (-wd / 2, -.40)]), .06, .02), cloth(col), parent=nd)
            s.print(art(wd, .55, tag, 170), wd, .55, T(0, -.675, .036), nd, base=col, rough=.8)
            for sg in (-1, 1):
                s.add(extrude(Polygon([(-.17, 0), (.17, 0), (.17, -.75), (0, -.60), (-.17, -.75)]), .04, .01), cloth(col), T(sg * .22, -.85, -.03) @ R("z", sg * 12), nd)
            petals = Polygon([((.42 + .05 * math.cos(16 * t_)) * math.cos(t_), (.42 + .05 * math.cos(16 * t_)) * math.sin(t_)) for t_ in np.linspace(0, TAU, 160, False)])
            s.add(extrude(petals, .12, .05), cloth(col), T(0, -.12, .06), nd)
            s.add(cyl(.27, .09, .03, seg=32), gold, T(0, -.12, .10) @ R("x", 90), nd)
            s.add(extrude(star(.17, .075), .04, .01), enamel(col), T(0, -.12, .21), nd)
            self.ribbons.append((nd, (i - 1) * 2.1))

        # Peg, on the ladder, in charge of keeping it straight
        self.ladder = n.node(T(4.75, 0, -3.1) @ R("y", -12) @ R("x", -10))
        oak = wood("#d29a5c", "#93602f", axis=1)
        for x in (-.85, .85):
            s.add(box(.22, 7.9, .34, .05), oak, T(x, 3.95, 0), self.ladder)
        for i in range(9):
            s.add(box(1.7, .13, .36, .03), oak, T(0, .7 + .85 * i, 0), self.ladder)
        self.peg = Peg(s, T(4.62, 3.30, -3.05) @ R("y", -58), n, scale=.98)
        # an exact office
        s.add(cyl(1.0, .22, .04, seg=64), mat("#15171b", .3, coat=.8), T(-6.35, 7.35, Z + .02) @ R("x", 90), n)
        s.add(disc(.88), s.printed(art(1.76, 1.76, self._clock, 150), "#f4f1e8", .5), T(-6.35, 7.35, Z + .25), n)
        self.hands = [s.add(box(.05, .62, .03, .01).at(T(0, .27, 0)), BLACK, parent=n), s.add(box(.03, .78, .03, .01).at(T(0, .32, 0)), enamel(RED), parent=n)]
        s.add(box(2.1, 2.7, 1.7, .05), mat("#77828a", .4, coat=.3, metal=.3), T(-6.3, 1.35, -3.6), n)
        for i in range(2):
            s.add(box(1.86, 1.16, .06, .03), mat("#8a959d", .4, coat=.3, metal=.3), T(-6.3, .75 + 1.27 * i, -2.73), n)
            s.add(box(.6, .1, .14, .03), steel(), T(-6.3, .95 + 1.27 * i, -2.66), n)
        s.add(lathe(fillet([(0, 0), (.42, 0), (.55, .8), (.48, .8), (0, .7)], .04, 3), 40), ceramic(), T(-6.3, 2.7, -3.6), n)
        fir(s, 2.6, T(-6.3, 3.2, -3.6), n, 5, "#2f7a4c", .55)
        # low sun through a window somewhere off to the left
        s.panel((-9.0, 9.8, 7.5), (0, 5.0, Z), .55, .55, 14.0, "#ffe6bd", n)
        s.panel((6.5, 8.6, 2.6), (0, 4.4, Z), 3.5, 3, 1.7, "#b8d2ff", n)
        self.motes = s.cloud(capsule(.05, .22, 6), plaster("#efe8d8"), np.zeros((150, 4, 4)), n)
        th = g.uniform(0, TAU, 150)
        self.m0 = np.array([T(self.eye_at[0] + 1.8 * k * math.cos(t_), self.eye_at[1] + 1.8 * k * math.sin(t_), Z + .1) @ S(e) for t_, k, e in zip(th, g.uniform(.6, 1.05, 150), g.gamma(2.2, .5, 150))])
        self.mv = np.stack([np.cos(th) * g.uniform(0, 4, 150), g.uniform(-1, 5, 150), g.uniform(1, 7, 150)], 1)
        self.ms = unit(g.normal(size=(150, 3))), g.uniform(-600, 600, 150)

        w = L(36)
        self.caps = [Caption(s, w[:1], (0, .02, -.75), 2.75, 13, "none", parent=n, track=.05, **MACHINE),
                     Caption(s, w[1:], (0, .02, -.75), 2.2, 13.0, "none", parent=n, **MACHINE)]

    @staticmethod
    def _clock(d, w, h, im):
        c = w / 2
        for i in range(60):
            a = i * TAU / 60
            r0 = .80 if i % 5 == 0 else .88
            d.line([(c + c * r0 * math.cos(a), c + c * r0 * math.sin(a)), (c + c * .93 * math.cos(a), c + c * .93 * math.sin(a))], fill=ink("#17181c"), width=int(w * (.018 if i % 5 == 0 else .007)))

    @staticmethod
    def _portrait(d, w, h, im):
        """Painted by hand, in polygons."""
        pw = w * .46
        for y in range(int(h)):
            k = y / h
            d.line([(0, y), (pw, y)], fill=(int(38 + 40 * k), int(74 + 46 * k), int(88 + 40 * k), 255))
        cx, u = pw * .5, h / 10.0
        for k in range(28, 0, -1):  # a halo, because marketing asked
            q = 1 - k / 28
            r = u * (2.2 + 3.0 * k / 28)
            d.ellipse((cx - r, h * .42 - r, cx + r, h * .42 + r), fill=(int(62 + 70 * q), int(104 + 60 * q), int(116 + 40 * q), 255))
        for y in range(h):
            k = y / h
            d.line([(pw, y), (w, y)], fill=(int(238 - 26 * k), int(226 - 30 * k), int(198 - 38 * k), 255))
        P = lambda pts, c: d.polygon([(cx + x * u, h * .44 + y * u) for x, y in pts], fill=ink(c))
        E = lambda x, y, a, b, c: d.ellipse((cx + (x - a) * u, h * .44 + (y - b) * u, cx + (x + a) * u, h * .44 + (y + b) * u), fill=ink(c))
        B = lambda x0, y0, x1, y1, r, c: d.rounded_rectangle((cx + x0 * u, h * .44 + y0 * u, cx + x1 * u, h * .44 + y1 * u), r * u, fill=ink(c))
        # coat
        P([(-3.6, 5.8), (-3.2, 3.3), (-1.9, 2.55), (1.9, 2.55), (3.2, 3.3), (3.6, 5.8)], "#b9bec7")
        P([(-3.6, 5.8), (-3.2, 3.3), (-1.9, 2.55), (-1.1, 2.55), (-1.6, 5.8)], "#8f96a3")
        for sg in (-1, 1):
            E(sg * 2.75, 3.25, .95, .42, "#d9a441")
            for k in range(6):
                x = sg * 2.75 + (k - 2.5) * .33
                d.line([(cx + x * u, h * .44 + 3.4 * u), (cx + x * 1.03 * u, h * .44 + 4.15 * u)], fill=ink("#b9822b"), width=int(.12 * u))
        for y in (3.6, 4.4, 5.2):
            d.line([(cx - .9 * u, h * .44 + y * u), (cx + .9 * u, h * .44 + y * u)], fill=ink("#d9a441"), width=int(.14 * u))
            for sg in (-1, 1):
                E(sg * .9, y, .19, .19, "#f1cf7a")
        # head and hat
        B(-1.75, -1.5, 1.75, 2.85, .5, "#eceff4")
        B(-1.75, -1.5, -1.1, 2.85, .4, "#c9cfda")
        P([(-1.9, -1.35), (1.9, -1.35), (2.05, -4.1), (-2.05, -4.1)], "#23262e")
        P([(-1.9, -1.35), (-1.2, -1.35), (-1.3, -4.1), (-2.05, -4.1)], "#14161b")
        B(-2.15, -4.25, 2.15, -3.9, .16, "#d9a441")
        B(-2.0, -1.65, 2.0, -1.25, .16, "#d9a441")
        P([(.62 * (1 if i % 2 == 0 else .42) * math.sin(i * TAU / 16), -2.75 + .62 * (1 if i % 2 == 0 else .42) * math.cos(i * TAU / 16)) for i in range(16)], "#f1cf7a")
        E(0, -4.6, .62, .5, "#f7f8fb")
        for sg in (-1, 1):
            E(sg * .75, -.25, .50, .52, "#ffffff")
            E(sg * .75, -.22, .30, .32, "#f0a030")
            E(sg * .75, -.20, .14, .15, "#17120f")
            E(sg * .75 - .1, -.34, .07, .07, "#ffffff")
            d.arc((cx + (sg * .75 - .55) * u, h * .44 - 1.15 * u, cx + (sg * .75 + .55) * u, h * .44 + .1 * u), 205, 335, fill=ink("#23262e"), width=int(.15 * u))
            E(sg * 1.15, .55, .36, .24, "#eab3ab")
        E(0, .35, .26, .42, "#d3d9e3")
        # the smile
        B(-1.15, 1.12, 1.15, 2.02, .22, "#3a1412")
        for k in range(6):
            for y0, y1 in ((1.17, 1.54), (1.60, 1.97)):
                B(-1.07 + .36 * k, y0, -1.07 + .36 * k + .32, y1, .06, "#fffaf0")
        P([(-1.35, 1.12), (0, .72), (1.35, 1.12), (1.75, .62), (1.0, .84), (0, .60), (-1.0, .84), (-1.75, .62)], "#fbfcfe")
        P([(-.95, 2.1), (.95, 2.1), (.7, 3.2), (0, 3.65), (-.7, 3.2)], "#fbfcfe")
        d.line([(pw, 0), (pw, h)], fill=ink("#c49a45"), width=int(w * .006))
        x = pw + (w - pw) / 2
        for i, q in enumerate(("EMPLOYEE", "OF THE", "MONTH")):
            d.text((x, h * (.21 + .185 * i)), q, font=pil_font(h * .148), fill=ink("#33261b"), anchor="mm")
        d.line([(x - w * .16, h * .70), (x + w * .16, h * .70)], fill=ink("#c49a45"), width=int(h * .009))
        d.text((x, h * .79), "December", font=pil_font(h * .095, "Caprasimo-Regular.ttf"), fill=ink("#7c1622"), anchor="mm")
        d.text((x, h * .90), "for the 32nd day running", font=pil_font(h * .046), fill=ink("#5a4a3a"), anchor="mm")

    def angle(self, b):
        """Tilt of the picture before it falls, in degrees. Each letter knocks it, Peg puts it back."""
        a = 0.0
        for h, k in self.KNOCKS:
            z = b - h
            if z > 0:
                back_ = 1 - smooth(ramp(z, .20, .42)) * (0.94 if h < 266.5 else .72)
                a += k * (1 - math.exp(-22 * z) * math.cos(z * 30)) * back_ if z < .5 or h == 266.5 else k * back_
        a += 2.5 * smooth(ramp(b, 267.0, 267.2)) * math.sin((b - 267) * 19) * math.exp(-2.0 * max(0, b - 267))
        return a

    def play(self, s, b):
        t = twos(b)
        fall = b - 268.0
        # hanging on two nails, then on one
        n0 = np.array([self.NAILS[0][0], self.NAILS[0][1], self.rest[2]])
        if fall <= 0:
            a = self.angle(b)
            self.frame_.m = T(*self.rest) @ T(0, 1.6, 0) @ R("z", a) @ T(0, -1.6, 0)
            swing = a
        else:
            a0 = self.angle(268.0)
            down = -57.0
            u = ramp(fall, 0, .27)
            swing = mix(a0, down - 19, u**2) if u < 1 else down - 19 * math.cos((fall - .27) * 9.5) * math.exp(-2.3 * (fall - .27))
            m0 = T(*self.rest) @ T(0, 1.6, 0) @ R("z", a0) @ T(0, -1.6, 0)
            p = m0 @ np.array([*(n0 - self.rest), 1])
            k = smooth(ramp(fall, 0, .15))
            self.frame_.m = T(*((p[:3] * (1 - k)) + n0 * k)) @ R("z", swing) @ T(*(self.rest - n0)) @ T(0, 0, .10 * k)
        for i, (nd, x) in enumerate(self.ribbons):
            sw = 0.55 * swing if fall <= 0 else .35 * swing
            nd.m = T(x, -self.SIZE[1] / 2 + .16, .20 + .03 * i) @ R("z", -sw + 5 * math.sin(b * 17 + i) * math.exp(-3 * min([b - h for h, _ in self.KNOCKS if b > h] + [9])))
        for i, (nd, p) in enumerate(self.nails):
            nd.m = T(*p)
            if i == 1:
                sag = ramp(b, 267.0, 268.0)
                if fall <= 0:
                    nd.m = T(*p) @ R("x", 22 * sag) @ T(0, -.05 * sag, .15 * sag)
                else:
                    nd.m = T(p[0] - 1.6 * fall, p[1] + 2.5 * fall - 15 * fall * fall, p[2] + .5 + 6 * fall) @ R("x", 900 * fall) @ R("y", 400 * fall)
                    nd.show = fall < .85

        # it was asleep, or pretending
        wake = back(ramp(b, 268.12, 268.36), 1.2)
        blink = 1 - math.exp(-((b - 268.62) / .035) ** 2) if b > 268.4 else 1
        for l_, sg in self.lids:
            l_.m = R("x", -sg * (3 + 25 * wake * blink))
        gaze = keys(b, (268.30, (34, 8)), (268.38, (34, 8)), (268.48, (0, -6), lambda x: back(x, 1.0)))
        self.ball.m = R("y", gaze[0]) @ R("x", -gaze[1])
        self.iris.emit = .15 + wake
        self.eyelight.power = 0.38 * clamp(wake)
        self.cave.power = 2.6 * smooth(ramp(b, 267.95, 268.2))
        self.beast.m = T(*self.eye_at, self.WALL - 2.85 + .35 * smooth(ramp(b, 268.3, 268.8))) @ S(1.22)
        self.gear.m = T(0, 0, -.55) @ R("z", -b * 25)
        self.motes.show = fall > 0
        self.motes.m = tumble(self.m0, self.mv, *self.ms, fall, 24, 0.02, .2)
        self.hands[0].m = T(-6.35, 7.35, self.WALL + .27) @ R("z", -302)
        self.hands[1].m = T(-6.35, 7.35, self.WALL + .30) @ R("z", -6 * math.floor(b * 2) - 40)

        # Peg flinches, then pushes
        push = max([smooth(ramp(t - h, .10, .24)) * (1 - smooth(ramp(t - h, .40, .50))) for h, _ in self.KNOCKS])
        flinch = max([math.exp(-9 * (t - h)) if t >= h else 0 for h, _ in self.KNOCKS])
        relief = ramp(t, 266.95, 267.1) * (1 - ramp(t, 267.9, 268.0))
        shock = ramp(t, 268.0, 268.15)
        reach_ = 72 + 26 * push
        arms = ((8 + 60 * shock, mix(reach_, 30, relief) + 55 * shock), (8 + 95 * shock, mix(reach_, 20, relief) + 30 * shock))
        self.peg.pose(head=(-6 + 34 * relief - 30 * shock, -4 - 8 * flinch - 6 * shock, 8 * relief), arms=arms, lean=-7 * push + 8 * shock * math.exp(-2 * max(0, fall)), hop=.35 * flinch, at=self.peg.place @ T(0, 0, .35 * push - .3 * shock))
        slam(self.caps[0], b, leave=267.0)
        slam(self.caps[1], b)
        askew = self.caps[1].parts[-1][0]
        if fall > 0:
            askew.m = askew.m @ T(0, .42 * ramp(t, 268.0, 268.1), 0) @ R("z", -6.5 * back(ramp(t, 268.0, 268.2), 3))
        sh = sum((shake(b, h, .13, 36, 7) for h, _ in self.KNOCKS), np.zeros(3)) + shake(b, 268.0, .20, 34, 5)
        k, z = smooth(ramp(b, 265, 267.8)), smooth(ramp(b, 268.0, 268.75))
        return dict(pos=mix(mix((-.9, 4.9, 19.4), (.2, 4.9, 19.0), k), (.3, 5.0, 18.1), z) + sh, target=mix(mix((-.15, 4.42, -4), (0, 4.42, -4), k), (0, 4.22, -4), z) + sh * .7,
                    fov=25.5, focus=(0, 4, mix(-3.2, -3.9, z)), aperture=.10)


SHOTS = [Disobey(), Post(), Fence(), Farm(), Askew()]
