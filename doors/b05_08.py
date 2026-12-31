"""Doors 5 to 8: inside the mouth, the cracker that goes FOOM, the room in the snow globe, and the bag."""
import functools

from film import *
from house import *
from props import *
from shapes import *
from stage import *

L = lambda n: words("line", n)


def reach(who, i, target, most=1.5):
    """Point an arm at a place in the set and stretch it until the hand is there."""
    tall = 1.18 if isinstance(who, Peg) else 2.26
    a = who.arms[i]
    sh = a.m[:3, 3].copy()
    d = (np.linalg.inv(who.root.m @ who.body.m) @ np.array([*target, 1.0]))[:3] - sh
    k = min(most, np.linalg.norm(d) / tall)
    a.m = along(sh, sh - d) @ S(1, k, 1)


@functools.lru_cache(None)
def cracked():
    """Half a walnut: an empty shell, and the little brain that was in it."""
    def shell(p):
        u = np.arctan2(p[:, 1], p[:, 0])
        w = 0.026 * np.abs(np.sin(7 * u + 1.7 * np.sin(p[:, 2] * 7))) + 0.012 * np.sin(p[:, 0] * 21) * np.sin(p[:, 2] * 17 + p[:, 1] * 9)
        a = carve(0.02, d_ball(p, (0, 0, 0), (0.47, 0.56, 0.45)) - w, d_ball(p, (0, 0, 0.02), (0.40, 0.49, 0.37)))
        return np.maximum(a, p[:, 2] - 0.02 * np.sin(p[:, 1] * 9))

    def brain(p):
        q = mirror(p)
        a = d_ball(q, (0.16, 0, 0), (0.20, 0.42, 0.20))
        return a - 0.028 * np.sin(q[:, 0] * 26 + 2.4 * np.sin(q[:, 1] * 13)) * np.sin(q[:, 1] * 19 + 2 * np.sin(q[:, 0] * 11))
    return sdf(shell, (-.6, -.7, -.6), (.6, .7, .15), 0.024), sdf(brain, (-.5, -.55, -.3), (.5, .55, .3), 0.022)


KERNEL = mat("#d9b27a", 0.6, base2="#a8743c", kind=6, bump=0.01, coat=0.2, coat_rough=0.3)


# ---------------------------------------------------------------- 5


@functools.lru_cache(None)
def tooth():
    """Biting edge at y=0, root upward, enamel swelling toward the edge."""
    def f(p):
        k = 1 - 0.06 * np.clip(p[:, 1], 0, 2.4)
        q = p / np.stack([k, np.ones_like(k), k], 1)
        a = d_box(q, (0, 1.35, 0), (0.79, 1.35, 0.52), 0.26)
        a = blend(0.35, a, d_ball(q, (0, 0.95, 0.30), (0.60, 0.95, 0.34)), d_ball(q, (0, 0.95, -0.30), (0.60, 0.95, 0.34)))
        return a + 0.012 * np.cos(q[:, 0] * 9) * np.exp(-q[:, 1] * 1.5)
    return sdf(f, (-1, -.15, -.85), (1, 2.85, .85), 0.045)


class Mouth(Door):
    """ChatGPT, please don't eat me alive: we're inside the nutcracker's mouth, and it is closing."""
    n, span = 5, (35.55, 48.55)
    whip_out = 0
    look = dict(ev=0.0, vignette=0.42)

    BIG = 1.15
    ARC = np.array([(7.3 * math.sin(a), -6.2 + 4.4 * (1 - math.cos(a))) for a in np.radians(np.linspace(-86, 86, 400))])

    def spot(self, f):
        """Position and heading along the bite, f from 0 (left) to 1 (right)."""
        A = self.ARC
        l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))])
        i = min(len(A) - 2, int(np.searchsorted(l, f * l[-1])))
        d = A[i + 1] - A[i]
        return A[i][0], A[i][1], -math.degrees(math.atan2(d[1], d[0]))

    def set(self, s, n):
        gum = mat("#7d1016", 0.34, coat=1.0, coat_rough=0.07, bump=0.012, kind=6, base2="#5c0a12", wrap=0.15)
        deep = mat("#5e0b12", 0.42, coat=0.7, coat_rough=0.14, bump=0.03, kind=6, base2="#3d060d")
        ivory = mat("#f4e8cc", 0.24, base2="#e6d1a4", coat=1.0, coat_rough=0.04, kind=6, bump=0.003, wrap=0.25)
        self.jaw = n.node()
        self.low = n.node()
        A = self.ARC
        N = 10
        for up, node in ((1, self.jaw), (-1, self.low)):
            g = np.random.default_rng(5 + up)
            for i in range(N):
                x, z, a = self.spot((i + 0.5) / N)
                gold = up > 0 and i == 7
                v = g.uniform(0.9, 1.0)
                s.add(tooth(), metal("#e2ac45", 0.16, wear=0.1) if gold else ivory, T(x, g.uniform(0, .07) * up, z) @ R("y", a + g.uniform(-3, 3)) @ S(1, up, 1) @ R("z", g.uniform(-1.2, 1.2)), node, tint=(v, v * g.uniform(.97, 1), v * g.uniform(.9, 1)))
            q = np.linspace(0, 1, 260)
            path = smooth_path([(x, up * 2.75, z) for x, z in A[::8]], 260)
            s.add(tube(path, 0.86 + 0.20 * np.abs(np.sin(np.pi * N * q)) ** 0.7, 30), gum, parent=node)
        # palate, ridged like the real thing, rising to the front so it always fills the top of the door
        def roof(U, V):
            i = (U * (len(A) - 1)).astype(int)
            x0, z0 = A[i, 0], A[i, 1]
            x1, z1 = -9.0 + 18 * U, np.full_like(U, -1.25)
            w = V ** 0.8
            return x0 + (x1 - x0) * w, 2.9 + 6.2 * V ** 1.15 + 0.13 * np.sin(V * 46 + 1.2 * np.cos(U * 6.28)) * np.sin(np.pi * U), z0 + (z1 - z0) * w
        s.add(sheet(roof, 120, 140), gum, parent=self.jaw)
        s.add(sheet(lambda U, V: ((U - .5) * 18, 0.05 - 0.9 * (2 * U - 1) ** 2 * 0 + 0 * V, -0.6 - 6.4 * V), 30, 30), deep, parent=n)
        for sx in (-1, 1):  # cheeks
            p = smooth_path([(sx * 8.25, 0, 0), (sx * 8.05, 0, -2.0), (sx * 7.95, 0, -3.9), (sx * 7.3, 0, -5.4), (sx * 6.5, 0, -6.6), (sx * 6.7, 0, -7.6)], 50)
            s.add(sheet(lambda U, V, p=p: (p[(U * 49).astype(int), 0] + 0.10 * np.sin(V * 17 + U * 5), -1 + 16 * V, p[(U * 49).astype(int), 2]), 50, 60), deep, parent=n)
        # the tongue: a red carpet with gold cord
        def tongue(U, V, lift=0.0):
            x = 2 * U - 1
            wide = 5.6 - 1.7 * V ** 2.2
            y = 0.42 + 0.95 * np.sin(np.clip(V, 0, 1) * 2.2) * (1 - 0.55 * np.abs(x) ** 3) - 0.30 * np.exp(-(x / 0.10) ** 2) * np.sin(V * np.pi) ** .5 - 0.5 * np.abs(x) ** 6
            return x * wide, y + lift, -0.35 - 5.15 * V - 0.5 * (1 - x * x) * V ** 3
        self.tongue = lambda u, v: tuple(float(k) for k in tongue(np.array(u), np.array(v)))
        s.add(sheet(tongue, 120, 90), felt("#a3141c"), parent=n)
        for a in (0.055, 0.075):
            edge = [self.tongue(a, v) for v in np.linspace(0, .965, 24)] + [self.tongue(u, .965) for u in np.linspace(a + .04, 1 - a - .04, 20)] + [self.tongue(1 - a, v) for v in np.linspace(.965, 0, 24)]
            s.add(tube(smooth_path(edge, 300) + (0, 0.03, 0), 0.055 if a < .06 else 0.03, 8), metal("#d9a441", 0.35), parent=n)
        shell, brain = cracked()
        self.nuts = []
        for u, v, k, r, what in ((0.20, .62, .95, 20, "shell"), (0.285, .74, .95, -50, "full"), (0.77, .70, 1.0, 35, "full"), (0.845, .56, .9, -30, "nut"), (0.70, .86, .8, 80, "shell"), (0.13, .84, .85, 10, "nut"), (0.35, .90, .55, 130, "brain")):
            x, y, z = self.tongue(u, v)
            c = n.node()
            m = T(x, y + 0.36 * k, z) @ R("y", r)
            if what == "nut":
                s.add(walnut(2), NUT, R("z", 70), c)
            elif what == "brain":
                s.add(brain, KERNEL, R("x", -70), c)
                m = T(0, -0.2, 0) @ m
            else:
                s.add(shell, NUT, R("x", -62), c)
                if what == "full":
                    s.add(brain, KERNEL, R("x", -62) @ T(0, 0, -.04), c)
            self.nuts.append((c, m, k, u * 40))
        g = np.random.default_rng(4)
        crumbs = []
        for _ in range(46):
            x, y, z = self.tongue(*(g.uniform(.12, .88), g.uniform(.45, .93)))
            crumbs.append(T(x, y + .04, z) @ R("y", g.uniform(0, 360)) @ R("x", g.uniform(0, 360)) @ S(g.uniform(.05, .13), g.uniform(.03, .06), g.uniform(.04, .1)))
        s.cloud(box(1, 1, 1, .2, 2), NUT, crumbs, n)
        # the uvula is a sleigh bell
        self.bell = self.jaw.node(T(0, 7.0, -1.6))
        self.shine = [s.add(quad(w, h), glow(c, k), T(x, y, 24) @ R("y", 180), n, mask=2) for x, y, w, h, c, k in ((0, 5, 40, 24, "#ffd2b0", .22), (-9, 10, 6, 7, "#fff0d8", 1.6), (-1.5, 10, 6, 7, "#fff0d8", 1.6))]
        s.add(tube([(0, 0, 0), (0, -1.4, 0)], 0.045, 8), steel(), parent=self.bell)
        bell = lathe(fillet([(0.0, .98), (.16, 1.0), (.30, .86), (.36, .45), (.62, .06), (.66, 0), (.58, 0), (.30, .42), (0, .8)][::-1], .05, 4), 56)
        s.add(bell, metal("#e0ad4e", 0.14, wear=.12), T(0, -2.3, 0), self.bell)
        self.clapper = self.bell.node(T(0, -1.6, 0))
        s.add(join(sphere(0.17, 20).at(T(0, -.72, 0)), cyl(.03, .7, .0, seg=8).at(T(0, -.7, 0))), brass(), parent=self.clapper)
        # the living room, far too far away
        s.add(quad(170, 90), plaster("#2f5a63", "#24454f"), T(0, 14, -92), n)
        s.add(quad(170, 60), wood("#5b3520", "#3a2012"), T(0, -8, -62) @ R("x", -90), n)
        fir(s, 9.0, T(-23, -8, -70) @ S(4.6), n, tone="#1d5c3c")
        s.add(quad(13, 18), glow("#3f74c9", 0.9, camera_only=True), T(24, 14, -88), n)
        for x, w, h in ((24, .7, 18), (17.4, .9, 19), (30.6, .9, 19)):
            s.add(box(w, h, .6, .1), paint(CREAM), T(x, 14, -87), n)
        s.add(box(14, .8, .6, .1), paint(CREAM), T(24, 14, -87), n)
        cols = ("#ffb04a", "#ff5a34", "#ffd58c", "#46c99a", "#4d9bff")
        spots = [[] for _ in cols]
        for i in range(74):  # tree
            f = g.random() ** 0.8
            y = -3 + 33 * f
            spots[i % 5 if i % 2 else 0].append(T(-23 + g.uniform(-1, 1) * 12.5 * (1.05 - f), y, -60) @ S(0.42))
        for sw in range(3):  # garlands across the room
            x0, x1, y0 = ((-13, 12, 15.5), (9, 36, 15), (-40, -11, 17))[sw]
            for i in range(15):
                f = i / 14
                spots[(0, 2, 1)[sw] if i % 3 else 3 + sw % 2].append(T(x0 + (x1 - x0) * f, y0 - 5.5 * math.sin(math.pi * f), -66) @ S(0.48))
        for i in range(12):  # fireplace
            spots[i % 2].append(T(5 + g.uniform(-4, 4), -3 + 5 * g.random(), -80) @ S(1.1))
        self.bokeh = [s.cloud(sphere(1.0, 14), glow(c, 9, camera_only=True), ms, n) for c, ms in zip(cols, spots)]
        s.bulb((-8, 22, -60), 95, "#ffb56b", 2, n, hidden=True)
        self.peg = Peg(s, T(0, 2.6, -5.6), n, scale=self.BIG)
        self.oh = s.add(sphere(0.105, 20, 1, 1.25, .5), enamel("#4a1218"), T(0, 0.37, 0.685), self.peg.head)
        self.drops = [s.add(lathe(np.stack([.09 * np.sin(np.pi * np.linspace(0, 1, 14) ** .7), .3 * np.linspace(0, 1, 14)], 1), 16, 180, wear=False), mat("#bfe6ff", .05, coat=1, emit="#7fc4ff", glow=.25), parent=n) for _ in range(5)]
        w = L(5)
        dark = paint("#2a0709", wear=0.1)
        at, on = (0, 0.42, -0.95), dict(parent=n, side=dark, ground=lambda x: tongue(np.clip(x / 11.2 + .5, 0, 1), 0.084)[1] - 0.42)
        self.caps = [Caption(s, w[:1], at, 2.35, 11, "stamp", leave=41.45, **on),
                     Caption(s, w[1:3], at, 2.0, 11.2, "pop", leave=43.95, **on),
                     Caption(s, w[3:], at, 2.0, 11.2, "pop", **on)]
        self.back = s.panel((-3.0, 12.5, -17), (0, 3.0, -5), 11, 7, 14.0, "#ffc888", n)
        self.throat = s.panel((-6.5, 8.0, 9), (0.5, 3.6, -5.5), 5, 4, 5.0, "#ffe9d6", n)
        self.chill = s.panel((9, 4.5, 8), (0, 4.5, -5.5), 3, 5, 1.8, "#9cb8ff", n)

    HITS = ((36, 8.6), (37.5, 8.15), (39, 7.7), (40, 7.25), (44, 6.85))

    def bite(self, b):
        """Height of the upper teeth's edge."""
        y = 9.1
        for h, to in self.HITS:
            if b >= h:
                y = to + 0.16 * math.exp(-7 * (b - h)) * math.sin(16 * (b - h))
            elif b > h - 0.14:
                y = mix(y, to, into((b - h + 0.14) / 0.14, 2))
        if b > 44:
            y = keys(b, (44, y), (45.4, 6.98), (46.42, 6.92), (46.55, 6.30, lambda x: out(x, 3)), (46.9, 6.48), (47.0, 5.85, lambda x: out(x, 3)), (47.3, 5.95), (47.4, 5.2, lambda x: out(x, 3)), (47.62, 5.05), (47.94, 2.62, lambda x: into(x, 2)))
            y += 0.035 * math.sin(b * 47) * ramp(b, 44, 44.3) * (1 - ramp(b, 47.6, 47.8))
        return y

    def play(self, s, b):
        t = twos(b)
        y = self.bite(b)
        since = min([b - h for h, _ in self.HITS if b >= h] + [9])
        kick = math.exp(-5 * since)
        self.jaw.m = T(0, y, 0)
        self.low.m = T(0, 2.6, 0)
        self.bell.m = T(0, 10.2 + 0.4 * (y - 6.85) - y, -2.2) @ R("z", 15 * math.exp(-1.5 * since) * math.sin(since * 7)) @ R("x", 6 * math.sin(b * 2)) @ S(1.3)
        self.clapper.m = T(0, -1.6, 0) @ R("z", 22 * math.exp(-1.3 * since) * math.sin(since * 7 + 1.4))
        for i, (c, m, k, ph) in enumerate(self.nuts):
            hop = 0.30 * abs(math.sin(min(since, .9) * 7)) * math.exp(-4 * since) if since < 2 else 0
            c.m = T(0, hop * (0.7 + 0.4 * math.sin(ph)), 0) @ m @ R("z", 14 * hop * math.sin(ph * 3)) @ S(k)
        # Peg
        hold = ramp(t, 43.85, 44.05)
        beg = ramp(t, 41.35, 41.6) * (1 - ramp(t, 42.8, 43.0))
        lose = ramp(b, 46.4, 47.7)
        fall = ramp(b, 47.58, 47.92)
        shiver = (0.25 + 0.75 * hold) * (1 + lose)
        flinch = 0.14 * math.exp(-3.5 * since) if t < 43.9 else 0.0
        press = clamp((6.95 - y) / 2.0) * hold
        place = T(0.03 * shiver * math.sin(t * 41), 2.57, -5.5)
        if fall > 0:
            place = T(0.2 * fall, 2.57 - 1.3 * fall ** 2, -5.5 + 1.1 * fall) @ R("x", 30 * fall) @ R("z", 16 * fall)
        look_up = -26 * (ramp(t, 35.9, 36.1) * (1 - beg)) * (1 - 0.6 * hold) * (1 - ramp(t, 42.8, 43) * (1 - hold))
        no = 30 * math.sin((t - 43) * 8.5) * ramp(t, 42.85, 43.0) * (1 - ramp(t, 43.75, 43.95))
        self.peg.pose(head=(no + 14 * math.sin(t * 2.2) * (1 - ramp(t, 41, 41.5)) + 5 * shiver * hold * math.sin(t * 29), look_up + 10 * beg * abs(math.sin((t - 41.5) * 4)) + 12 * hold * lose, 3 * shiver * math.sin(t * 33) * hold + 9 * lose),
                      arms=((10, 20), (10, 20)), at=place @ S(self.BIG), squash=flinch + 0.30 * press, lean=1.4 * shiver * math.sin(t * 37) * hold, blink=t > 47.0 or (36 < t < 41 and since < .22))
        P = lambda x, yy, z: (place @ S(self.BIG) @ np.array([x, yy, z, 1.0]))[:3]
        if hold > 0 and fall < 0.3:
            for i, sx in enumerate((-1, 1)):
                reach(self.peg, i, (sx * (1.42 + 0.3 * lose), y - 0.02, -5.75), 1.9)
        elif beg > 0:
            j = 0.10 * math.sin(t * 9)
            for i, sx in enumerate((-1, 1)):
                reach(self.peg, i, P(sx * 0.13, 1.62 + j, 1.18))
        elif 42.8 < t < 43.9:
            for i, sx in enumerate((-1, 1)):
                reach(self.peg, i, P(sx * (0.75 + 0.35 * math.sin((t - 43) * 8.5)), 1.75, 1.35))
        elif t > 35.9:
            for i, sx in enumerate((-1, 1)):  # hands to the cheeks
                reach(self.peg, i, P(sx * 0.80, 2.72 + 0.03 * math.sin(t * 31), 0.62))
        big = max(math.exp(-3 * since), 0.55 * beg + 0.8 * abs(math.sin((t - 43) * 4.2)) * (1 - hold) * (t > 42.8), hold * (0.65 + 0.35 * math.sin(t * 23)))
        self.oh.show = t > 35.9
        self.peg.mouth.show = not self.oh.show
        self.oh.m = T(0, 0.37, 0.685) @ S(0.55 + 0.75 * big, 0.35 + 1.0 * big, 1)
        for e in self.peg.eyes:
            e.m = e.m @ S(1.12)
        for i, d in enumerate(self.drops):
            u = (t * 0.9 + i * 0.37) % 1.0
            sx = -1 if i % 2 else 1
            d.show = 44.1 < t < 47.5
            d.m = T(sx * (0.75 + 1.1 * u), 6.7 - 1.5 * press + 1.0 * u - 2.4 * u * u, -4.9 + 0.2 * i) @ R("z", -sx * (55 - 150 * u)) @ S(1.15 * math.sin(math.pi * min(1, u + .12)))
        for c in self.caps:
            c.frame(b)
        # daylight comes in between the teeth, and only there
        gap = clamp((y - 2.62) / 4.2)
        lit = gap ** 0.7
        self.dark = 1 - smooth(ramp(b, 47.72, 48.08))
        self.throat.power = 5.0 * (0.35 + 0.65 * lit) * self.dark
        self.chill.power = 1.8 * (0.35 + 0.65 * lit) * self.dark
        self.back.power = 14.0 * self.dark
        self.warm = self.cool = 0.6 * self.dark
        for q in self.shine:
            q.emit = self.dark * (0.3 + 0.7 * lit)
        push = smooth(ramp(b, 36.2, 41.2))
        tight = smooth(ramp(b, 43.7, 46.6))
        shake = 0.10 * kick * math.sin(since * 38)
        pos = mix(mix((0, 6.9, 18.8), (0.0, 6.4, 15.8), push), (0.0, 6.2, 14.5), tight)
        tgt = mix(mix((0, 4.0, -5), (0, 3.85, -5), push), (0, 3.55, -5), tight)
        return dict(pos=pos + (0, shake, 0), target=tgt + (0, shake, 0), fov=28, focus=(0, 4, -4.1), aperture=0.24, roll=0.7 * lose * math.sin(b * 9))

    def grade(self, b):
        return dict(fade=1 - smooth(ramp(b, 47.74, 48.08)))


# ---------------------------------------------------------------- 6


def crumple(m, k=0.16, seed=0):
    """The same balloon before the air goes in."""
    g = np.random.default_rng(seed)
    v = m.v.astype(float).copy()
    for f, a in ((2.1, 1.0), (4.7, .55), (9.0, .28)):
        w = g.normal(size=(3, 3)) * f
        v += k * a * np.sin(v @ w + g.uniform(0, 6, 3)) * (1 + np.cos(v @ w[:, ::-1])) / 2
    fc = np.cross(v[m.f[:, 1]] - v[m.f[:, 0]], v[m.f[:, 2]] - v[m.f[:, 0]])
    nn = np.zeros_like(v)
    for j in range(3):
        np.add.at(nn, m.f[:, j], fc)
    return Mesh(v, nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12), m.f)


class Foom(Door):
    """'cause the future goes FOOM: they pull a Christmas cracker marked 2027."""
    n, span = 6, (52.95, 57.0)
    whip_in, whip_out = 0, 0.36
    opens, swing = -0.62, 0.7
    look = dict(ev=0.12, saturation=1.28)
    C = np.array([0.0, 3.75, -3.7])

    def slices_at(self, b):
        return 10 if 55.95 < b < 56.45 else 3

    def set(self, s, n):
        def wall(d, w, h, im):
            r = h / 13
            for j in range(-1, 15):
                for i in range(-1, 26):
                    x, y = (i + (j % 2) / 2) * r * 1.55, j * r
                    p = star(r * .20, r * .085, 5)
                    d.polygon([(x + a, y - c) for a, c in p.exterior.coords], fill=(255, 246, 226, 255) if (i + j) % 3 else (226, 92, 92, 255))
        Room(s, back=paper("#f6c4c2"), floor=checks("#37918a", "#1f6662", 12, 8, coat=0.5), sides=paint("#f2b9b6", wear=0.3, axis=1), top=paint("#f6ead0", wear=.2), parent=n)
        s.print(art(16.4, 9.2, wall, 60), 16.4, 9.2, T(0, 4.55, -9.97), n, base="#f6c4c2")
        s.add(box(16, 0.55, 0.3, 0.08), paint(CREAM), T(0, 0.28, -9.8), n)
        # bunting
        cols = (RED, "#f2b632", "#f6ead0", "#2b6fa3", "#e8788a")
        for y0, z, k in ((8.6, -8.9, 13), (8.9, -6.4, 11)):
            pts = smooth_path([(-8.2, y0, z), (-4, y0 - 1.0, z), (0, y0 - .25, z), (4, y0 - 1.05, z), (8.2, y0, z)], 120)
            s.add(tube(pts, .035, 6), cloth(CREAM), parent=n)
            for i in range(k):
                p = pts[int((i + .5) / k * 119)]
                s.add(extrude(Polygon([(-.55, 0), (0, -1.15), (.55, 0)]), .04, .015), felt(cols[(i * 2 + k) % 5]), T(*p) @ R("x", 6 * math.sin(i * 2.1)) @ R("z", 4 * math.sin(i)), n)
        tree = fir(s, 7.2, T(-0.6, 0, -8.1), n, seed=2, tone="#1c5a43")
        g = np.random.default_rng(8)
        for i, p in enumerate(tree.tips[::3]):
            s.add(sphere(.19, 20), foil(cols[i % 5] if i % 5 != 2 else "#f2b632", .15) if i % 2 else glow("#ffcf7a", 9, camera_only=True), T(*(p + (0, -.16, 0))) @ S(1 if i % 2 else .5), tree)
        s.add(extrude(star(.62, .28, 5), .2, .06), foil(), T(0, 7.35, 0), tree)
        gift(s, 2.5, 1.35, 2.7, T(-4.65, 0, -3.75) @ R("y", 8), n, wrap="#e8788a", band="#f6ead0", bow=False)
        gift(s, 1.8, 2.6, 1.8, T(-7.0, 0, -6.2) @ R("y", -14), n, wrap="#2b6fa3", band="#f2b632")
        gift(s, 1.2, 0.95, 1.2, T(7.1, 0, -2.1) @ R("y", 24), n, wrap="#f2b632", band=RED)
        gift(s, 2.0, 1.5, 1.7, T(2.6, 0, -7.6) @ R("y", 12), n, wrap="#c9414b", band="#f6ead0")
        gift(s, 1.6, 2.1, 1.6, T(-3.9, 0, -7.8) @ R("y", 31), n, wrap="#f6ead0", band="#2f8f86")
        self.peg = Peg(s, None, n, scale=1.12)
        self.oh = s.add(sphere(0.12, 20, 1.25, 1.1, .5), enamel("#6a1a20"), T(0, 0.38, 0.685), self.peg.head)
        self.nut = Nutcracker(s, None, n, 0.80)
        # the cracker
        np.linspace(0, TAU, 2)
        prof = np.array([(0, 1.0), (1.75, 1.0), (1.95, .93), (2.12, .60), (2.25, .30), (2.38, .27), (2.52, .34), (2.75, .72), (3.05, .95), (3.25, 1.04)])
        def body(v0, v1, torn=0.0):
            def f(U, V):
                a = U * TAU - math.pi / 2
                x = v0 + (v1 - v0) * V
                x = x + torn * (1 - V) ** 3 * (0.6 * np.abs(((U * 17) % 1) * 2 - 1) + .4 * np.abs(((U * 7) % 1) * 2 - 1))
                r = np.interp(x, prof[:, 0], prof[:, 1])
                fold = np.clip((x - 1.75) / .5, 0, 1)
                r = r * (1 + 0.13 * fold * np.cos(a * 14 + 1.5 * np.sin(a * 3)))
                return x, r * np.cos(a), r * np.sin(a)
            return sheet(f, 180, 60)
        skin, tail, gold = body(0, 1.8, .55), body(1.72, 3.25), foil("#efb93f", .14)
        self.halves = []
        for sx in (-1, 1):
            h = n.node()
            s.add(skin, foil("#d42534", .26), S(sx, 1, 1), h)
            s.add(tail, gold, S(sx, 1, 1), h)
            for x, r in ((1.62, .05), (1.44, .025), (2.31, .07)):
                s.add(torus(1.01 if x < 2 else .29, r, 48, 10).at(R("z", 90)), gold, T(sx * x, 0, 0), h)
            self.halves.append(h)
        def label(d, w, h, im):
            d.rectangle((0, 0, w, h), fill=(250, 240, 216, 255))
            for y in (.06, .94):
                d.rectangle((0, h * y - 9, w, h * y + 9), fill=(212, 37, 52, 255))
            d.text((w / 2, h * .49), "2027", font=pil_font(h * .50, "Caprasimo-Regular.ttf"), fill=(196, 28, 44, 255), anchor="mm")
        self.sleeve = n.node()
        r = 1.035
        s.add(sheet(lambda U, V: ((U - .5) * 2.7, r * np.sin((.5 - V) * 2.2), r * np.cos((.5 - V) * 2.2)), 20, 40), s.printed(art(2.7, 2.28, label, 170), coat=.3), parent=self.sleeve)
        s.add(sheet(lambda U, V: ((U - .5) * 2.7, r * np.sin(1.1 + V * (TAU - 2.2)), r * np.cos(1.1 + V * (TAU - 2.2))), 6, 60), paper("#faf0d8"), parent=self.sleeve)
        # FOOM
        self.balloons = []
        for i, ((m, x, y), c) in enumerate(zip(puffy("FOOM", 5.0, 0.62), ("#ffb52e", "#ff4d63", "#22b8c4", "#ffb52e"))):
            nd = n.node()
            f = foil(c, .09)
            self.balloons.append((nd, s.add(m, f, parent=nd), s.add(crumple(m, .3, i), f, parent=nd), x))
            s.add(tube(smooth_path([(0, 0, 0), (.18, -.7, 0), (-.12, -1.5, .1), (.15, -2.4, 0)], 30), .03, 6), cloth(CREAM), T(0, -1.5, 0), nd)
        # confetti, streamers, a crown
        N = 1300
        self.dir = g.normal(size=(N, 3))
        self.dir /= np.linalg.norm(self.dir, axis=1, keepdims=True)
        self.dir[:, 1] = self.dir[:, 1] * .8 + .25
        self.v = g.uniform(3.0, 13.5, N) ** 1.0
        self.spin = g.uniform(-1, 1, (N, 3)) * 900
        tint = confetti(g, N, ("#e23b3b", "#ffc02e", "#fff3d8", "#1fa5a0", "#ff7d94", "#3b7fd4"))
        k = N // 3
        self.bits = [(s.cloud(box(.26, .17, .012, .004, 1), paper("#ffffff"), np.repeat(np.eye(4)[None], k, 0), n, tint[:k]), slice(0, k)),
                     (s.cloud(cyl(.12, .012, .003, seg=14), paper("#ffffff"), np.repeat(np.eye(4)[None], k, 0), n, tint[k:2 * k]), slice(k, 2 * k)),
                     (s.cloud(box(.2, .2, .012, .004, 1), foil("#ffffff", .15), np.repeat(np.eye(4)[None], N - 2 * k, 0), n, tint[2 * k:]), slice(2 * k, N))]
        self.stream = []
        for i in range(15):
            q = np.linspace(0, 1, 170)
            rr = .20 + .22 * q
            p = np.stack([rr * np.cos(q * 34), q * 8, rr * np.sin(q * 34)], 1)
            a = math.radians((52, 74, 96, 118, 184, 205, 226, 247, 268, 289, 310, 331, 352, 85, 107)[i])
            d = np.array([math.cos(a) * 1.5, math.sin(a) + .25, g.uniform(-.25, .45)])
            self.stream.append((s.add(tube(p, .10, 6, flat=.12), paper(("#e23b3b", "#ffc02e", "#fff3d8", "#ff7d94", "#3b7fd4")[i % 5], coat=.3), parent=n), d / np.linalg.norm(d), g.uniform(.75, 1.25)))
        def crown(U, V):
            a = U * TAU
            top = .55 + .5 * np.abs(((U * 9) % 1) * 2 - 1)
            rr = .86 + .12 * V
            return rr * np.sin(a), V * top, rr * np.cos(a)
        self.crown = s.add(sheet(crown, 217, 6), paper("#ff5d86", coat=.3), parent=n)
        self.flash = s.bulb(tuple(self.C + (0, 0, 1.4)), 0.0, "#ffe2a8", .5, n, hidden=True)
        self.glint = s.add(sphere(1, 24), glow("#fff0c4", 26, camera_only=True), T(*self.C), n)
        self.cap = Caption(s, L(6)[:4], (0, 0, -0.75), 1.6, 13.6, "flip", leave=56.05, parent=n, side=paint("#8c1c22", wear=.2))
        # foil only looks like foil when there's something to see in it
        for x, y, w, h, c, k in ((0, 5, 60, 34, "#ffd9c4", .34), (-13, 9, 9, 16, "#fff3dc", 1.5), (12, 3, 6, 18, "#ffc9d6", 1.1), (0, -6, 40, 5, "#fff0d8", .9)):  # cards only the foil can see
            s.add(quad(w, h), glow(c, k), T(x, y, 30 if w > 50 else 28) @ R("y", 180), n, mask=2)
        self.keyl = s.panel((-6.5, 8.8, 2.5), (0, 3, -4), 6, 3.5, 4.6, "#fff0dd", n)
        s.panel((0, 13.5, 13), (0, 3.5, -2), 15, 4, 3.4, "#fff4e4", n)
        s.panel((-16, 5, 9), (0, 3.5, -2), 3, 9, 1.5, "#ff9db0", n)
        s.panel((16, 5, 9), (0, 3.5, -2), 3, 9, 1.5, "#9fe6ff", n)
        s.panel((0, -4.5, 15), (0, 3.5, -2), 14, 1.6, .7, "#ffd9a0", n)

    def play(self, s, b):
        t = twos(b)
        go = b >= 56.0
        u = (b - 56.0) / 0.33
        # tug of war: each beat somebody wins a little
        d = keys(b, (52.9, 0), (53.12, -.45, lambda x: back(x, 2)), (53.4, -.40), (53.62, .40, lambda x: back(x, 2)), (53.9, .36), (54.12, -.62, lambda x: back(x, 2)), (54.4, -.55),
                 (54.62, .62, lambda x: back(x, 2)), (54.9, .55), (55.12, -.35, lambda x: back(x, 2)), (55.5, 0.0))
        pull = keys(b, (52.9, .02), (54, .10), (55, .22), (55.5, .42), (55.98, .78, lambda x: into(x, 1.5)))
        buzz = ramp(b, 55.1, 55.9) * (1 - go)
        d = d + .06 * buzz * math.sin(b * 61)
        c = self.C + (d, .05 * buzz * math.sin(b * 53), 0)
        fly = out(clamp(u * .9), 2.5)
        lean = 9 + 20 * pull + 6 * math.sin(t * 6) * (1 - buzz)
        for h, sx in zip(self.halves, (-1, 1)):
            if not go:
                h.m = T(*(c + (sx * pull * .75, 0, 0))) @ R("x", 5 * sx * buzz * math.sin(b * 37))
        self.sleeve.show = not go  # there is nothing left of it after the bang
        for h in self.halves:
            h.show = not go
        self.sleeve.m = T(*c) @ S(1 + .22 * pull, 1, 1)
        hold = lambda sx, z: c + (sx * (2.36 + pull * .75), .05, z)
        if not go:
            tip = lambda a, r: r * math.sin(math.radians(abs(a)))  # leaning back, they stand on their heels
            pm = T(-4.75 + .55 * d - .25 * pull, 1.45 + tip(lean * .9, 1.14), -3.75) @ R("y", 82) @ R("x", -lean * .9) @ S(1.12)
            nm = T(4.95 + .55 * d + .35 * pull, tip(lean * .62, 1.40), -3.75) @ R("y", -78) @ R("x", -lean * .62) @ S(.80)
            self.peg.pose(head=(-34, 4 - 10 * pull, 5 * buzz * math.sin(t * 31)), at=pm, blink=pull > .35, squash=.05 * math.sin(t * 7) ** 2)
            self.nut.pose(jaw=.15 + .25 * pull + .1 * math.sin(t * 9), head=(34, 2, 0), at=nm, look=(12, 0))
            for i, z in enumerate((-.22, .22)):
                reach(self.peg, i, hold(-1, -z), 1.45)
                reach(self.nut, i, hold(1, z), 1.45)
        else:
            w = math.sin(b * 16) * math.exp(-2.4 * max(0, u - 1))
            pm = T(*mix((-4.9, 1.45, -3.7), (-5.7, 3.5, -5.6), fly)) @ R("z", 11 * fly + 3 * w) @ R("y", 82 - 62 * fly) @ S(1.12)
            nm = T(*mix((5.2, 0, -3.7), (5.35, .25, -5.5), fly)) @ R("z", -5 * fly - 2 * w) @ R("x", -14 * fly) @ R("y", -78 + 62 * fly) @ S(.80)
            self.peg.pose(head=(8, -10, 0), at=pm, arms=((60 + 85 * fly, 20), (60 + 85 * fly, 20)))
            self.nut.pose(jaw=1.0, head=(-6, -4, 0), at=nm, arms=((150 * fly, 25), (150 * fly, 25)), spark=.12, look=(-6, 8))
        self.nut.hat.m = T(0, 2.33 + (.35 * fly if go else 0), -0.02) @ R("z", -14 * fly if go else 0)  # blown off his head, but not through the ceiling
        self.oh.show = go or pull > .35
        self.peg.mouth.show = not self.oh.show
        self.oh.m = T(0, .38, .685) @ (S(1.5, 1.45, 1) if go else S(.8, .4, 1))
        # letters
        grow = max(.03, back(clamp(u * 1.08), .8)) if go else .03
        wob = math.exp(-2.2 * max(0, u - 1)) if u > 1 else 1.0
        for i, (nd, full, flat, x) in enumerate(self.balloons):
            nd.show = go
            full.show, flat.show = u > .5, u <= .5
            g = clamp(u * 1.0)
            seat = np.array([x * .985, 3.05 + (.30, -.12, .22, -.15)[i], -1.75 + .22 * (i % 2)])
            p = mix(self.C + (.25 * x, 0, .8), seat, clamp(grow))
            tilt = (7, -5, 6, -6)[i] + (1 - g) * (70, -50, 60, -80)[i] + 5 * wob * math.sin(b * 15 + i * 1.7) * g
            j = 1 + .05 * wob * math.sin(b * 19 + i * 2.2) * g
            nd.m = T(*p) @ R("z", tilt) @ R("y", (1 - g) * (50, -70, 40, 60)[i] + 5 * math.sin(b * 6 + i * 2)) @ S(grow * j, grow * 1.34 / j, grow * (.25 + .75 * g))
        # paper
        tau = max(0.0, b - 56.0) * BEAT
        reachd = (1 - math.exp(-13 * tau)) if go else 0
        for cl, q in self.bits:
            cl.show = go
            if go:
                p = self.C + self.dir[q] * (self.v[q] * reachd)[:, None] * (1.12, .8, .75) + (0, .3 - 9.0 * tau * tau, 0)
                ms = np.zeros((len(p), 4, 4))
                for i, (pp, sp) in enumerate(zip(p, self.spin[q])):
                    ms[i] = R("x", sp[0] * (tau + .3)) @ R("y", sp[1] * (tau + .3)) @ R("z", sp[2])
                    ms[i, :3, 3] = pp
                cl.m = ms
        for i, (it, dr, k) in enumerate(self.stream):
            it.show = go
            r = out(clamp(u * .8), 2)
            a = self.C + (0, .2 - 5 * tau * tau, -.4) + dr * 1.2 * r
            it.m = along(a, a + dr) @ R("y", 60 * i + b * 90) @ S(.9 + .4 * r, max(.02, k * r * 1.05), .9 + .4 * r)
        self.crown.show = go
        cr = out(clamp(u * .7), 2)
        self.crown.m = T(*mix(self.C + (0, .5, .5), (0.35, 7.35, -2.4), cr)) @ R("z", 16 - 20 * cr + 6 * math.sin(b * 7)) @ R("x", 18) @ S(.95)
        self.flash.power = 0.0 if not go else 5.0 * math.exp(-5.5 * u)
        self.glint.show = 0 <= u < .2
        self.glint.m = T(*self.C) @ S(.5 + 5 * clamp(u))
        self.keyl.power = 4.6
        self.cap.frame(b)
        k = smooth(ramp(b, 53, 55.9))
        kick = .22 * math.exp(-9 * (b - 56)) * math.sin((b - 56) * 60) if go else 0
        z = keys(b, (53, 18.6), (55.92, 16.9), (56.0, 16.4), (56.3, 18.3, lambda x: out(x, 3)), (57, 18.0))
        return dict(pos=(0.35 * math.sin(b * .8) * (1 - go), 4.5 + kick, z), target=(0, mix(3.95, 4.2, clamp(u) if go else 0) + kick, -3), fov=25.5, focus=(0, 3, -1.6 if go else -2.6), aperture=0.10,
                    roll=keys(b, (53, 0), (55.9, -1.2), (56.0, -1.5), (56.3, 0.0)))


# ---------------------------------------------------------------- 7


class ChineseRoom(Door):
    """Trapped in the Chinese room: Searle's room is a snow globe, the snow is slips of paper, and you are in it."""
    n, span = 7, (57.0, 61.0)
    slices = 2
    look = dict(ev=0.1)
    G, RG, F = np.array([0, 4.78, 0.0]), 4.05, 2.02  # center and radius of the glass, height of the little floor

    def glass_at(self, x, y, r=None):
        """A point just inside the front of the glass, and the turn that lays a card against it."""
        r = r or self.RG - 0.07
        d = np.array([x, y - self.G[1], 0.0])
        d[2] = math.sqrt(max(0.1, r * r - d @ d))
        u = d / r
        return self.G + d, R("y", math.degrees(math.atan2(u[0], u[2]))) @ R("x", -math.degrees(math.asin(u[1])))

    def set(self, s, n):
        Room(s, back=plaster("#22345c", "#18274a"), floor=wood("#6b4327", "#3f2614"), sides=paint("#1d2e52", wear=.2, axis=1), parent=n)
        ink = (32, 26, 30, 255)
        han = lambda px: pil_font(px, "MaShanZheng-Regular.ttf")
        # behind: a shelf of other globes, and the one who shakes them
        s.add(box(6.6, .3, 2.0, .06), wood("#8a5a34", "#5a361c"), T(-4.9, 3.1, -8.7), n)
        g = np.random.default_rng(6)
        for x, r, c in ((-7.0, .95, "#8c2a30"), (-4.9, 1.15, "#2f6b52")):
            y = 3.25
            s.add(lathe(fillet([(0, 0), (r * .85, 0), (r * .8, .3), (r * .62, .5), (0, .5)], .06, 4), 48), paint(c), T(x, y, -8.5), n)
            s.add(sphere(r, 40), glass(), T(x, y + .42 + r * .82, -8.5), n)
            fir(s, r * 1.25, T(x, y + .5, -8.5), n, seed=int(r * 9), dens=.55, tone="#3b7a58")
            s.add(sphere(r * .9, 24, 1, .18, 1), snow(), T(x, y + .52, -8.5), n)
        self.nut = Nutcracker(s, T(6.05, 0, -6.9) @ R("y", -34), n, 0.90, base=False)
        # the globe
        self.globe = n.node()
        q = self.globe
        base = lathe(fillet([(0, 0), (4.0, 0), (4.05, .35), (3.75, .55), (3.85, .8), (3.45, 1.45), (3.05, 1.62), (3.1, 1.95), (0, 1.95)], [0, .1, .12, .1, .1, .25, .1, .06, 0], 5), 96)
        s.add(base, wood("#6d2f1f", "#3a150e", rough=.35, coat=.7), parent=q)
        for y, r, k in ((.62, 3.80, .06), (1.80, 3.10, .13)):
            s.add(torus(r, k, 96), brass(), T(0, y, 0), q)
        F = self.F
        s.add(cyl(2.98, .1, .02, seg=72), wood("#9a6a3f", "#6b4424"), T(0, F - .1, 0), q)
        s.add(cyl(2.1, .03, .01, seg=64), felt("#8e2f3c"), T(.15, F, -.2) @ S(1, 1, .8), q)
        s.add(torus(2.0, .035, 64), felt("#e0b45c"), T(.15, F + .02, -.2) @ S(1, 1, .8), q)
        self.shell = s.add(sphere(self.RG, 128), glass(), T(*self.G), q)
        # the room: a door with a slot, books, a desk, a lamp, and the rules
        d = q.node(T(-1.35, F, -1.95) @ R("y", 14))
        s.add(extrude(rect(-.95, 0, .95, 3.35).difference(rect(-.72, 0, .72, 3.12)), .3, .04), paint(CREAM, wear=.4), T(0, 0, .02), d)
        s.add(box(1.44, 3.1, .16, .04), paint("#2f6b62", wear=.4, axis=1), T(0, 1.55, 0), d)
        for y in (.75, 2.45):
            s.add(ring(1.0, .95, .07, .05, .02), paint("#2f6b62", wear=.6), T(0, y - .47, .1), d)
        s.add(box(.95, .27, .06, .02), brass(), T(0, 1.55, .1), d)
        s.add(box(.75, .09, .07, .01), mat("#0c0807", .9), T(0, 1.55, .11), d)
        s.add(sphere(.09, 16), brass(), T(.58, 1.25, .16), d)
        bc = q.node(T(.85, F, -2.05) @ R("y", -8))
        oak = wood("#8a5a34", "#56341c", axis=1)
        for m, p in ((box(.12, 3.5, .7, .03), (-1.1, 1.75, 0)), (box(.12, 3.5, .7, .03), (1.1, 1.75, 0)), (box(2.2, 3.5, .08, .02), (0, 1.75, -.32))) + tuple((box(2.2, .1, .7, .02), (0, .1 + 1.12 * i, 0)) for i in range(4)):
            s.add(m, oak, T(*p), bc)
        tones = ("#a83232", "#d79a35", "#2f6f8a", "#efe2c6", "#5b7f4d", "#6b3d63", "#c8623c")
        for i in range(3):
            x = -.98
            while x < .86:
                w, h = g.uniform(.12, .24), g.uniform(.66, .92)
                s.add(box(w * .95, h, .5, .025), paint(tones[g.integers(7)], wear=.5, axis=1), T(x + w / 2, .16 + 1.12 * i + h / 2, .04) @ R("z", g.uniform(-2, 2)), bc)
                x += w
        dk = q.node(T(1.42, F, .55) @ R("y", -14))
        s.add(box(2.35, .13, 1.35, .04), wood("#a06a3c", "#6b4022", coat=.5), T(0, 1.12, 0), dk)
        for x in (-.82, .82):
            s.add(box(.55, 1.06, 1.15, .04), wood("#8f5b33", "#5c381d", axis=1), T(x, .53, 0), dk)
            for y in (.28, .76):
                s.add(box(.42, .38, .05, .02), wood("#a06a3c", "#6b4022"), T(x, y, .59), dk)
                s.add(sphere(.045, 12), brass(), T(x, y, .65), dk)
        def spine(d, w, h, im):
            d.rectangle((0, 0, w, h), fill=(122, 26, 34, 255))
            for y in (.07, .13, .87, .93):
                d.line((0, h * y, w, h * y), fill=(232, 184, 92, 255), width=int(h * .018))
            d.text((w * .5, h * .5), "RULES", font=pil_font(h * .50, "Caprasimo-Regular.ttf"), fill=(244, 206, 120, 255), anchor="mm")
        bk = dk.node(T(-.06, 1.19, .02) @ R("y", 5))
        bw, bh, bd = 1.98, 1.22, 1.15
        for y in (.045, bh - .045):
            s.add(box(bw, .09, bd, .03), cloth("#7a1a22"), T(0, y, 0), bk)
        s.add(box(bw, bh, .1, .04), cloth("#7a1a22"), T(0, bh / 2, bd / 2 - .02), bk)
        s.print(art(bw * .97, bh * .94, spine, 230), bw * .97, bh * .94, T(0, bh / 2, bd / 2 + .034), bk, base="#7a1a22", rough=.6)
        s.add(box(bw * .95, bh - .16, bd * .92, .01), stripes("#f3e9d2", "#cbb994", 0, 24), T(0, bh / 2, -.05), bk)
        for i, c in enumerate(("#f2c230", "#e2574c", "#46a08f", "#f2c230", "#5a8fd0", "#e2574c")):
            s.add(box(.24, .012, .16, .004), paper(c), T(bw / 2 + .08, .2 + .16 * i, .30 - .1 * (i % 3)), bk)
        lp = dk.node(T(.52, 1.19 + bh, -.08))
        s.add(cyl(.27, .08, .03), brass(), parent=lp)
        s.add(tube(smooth_path([(0, .05, 0), (.05, .55, -.05), (-.1, 1.0, 0), (-.42, 1.12, .12)], 40), .035, 8), brass(), parent=lp)
        shade = lp.node(T(-.47, 1.08, .14) @ R("z", -28) @ R("x", -14))
        s.add(lathe(fillet([(.42, -.32), (.40, -.30), (.16, .06), (.09, .14), (0, .15)], .02, 3), 40), enamel("#ecd9ae"), parent=shade)
        s.add(sphere(.13, 16), glow("#ffdf9c", 22, camera_only=True), T(0, -.16, 0), shade)
        self.lamp = s.bulb((0, -.24, .05), 1.5, "#ffb765", .13, shade, hidden=True)
        # you
        self.at = T(-1.0, F, 1.92) @ R("x", 22) @ S(.86)
        self.peg = Peg(s, self.at, q, scale=1.0)
        self.oh = s.add(sphere(.10, 20, 1, 1.25, .5), enamel("#4a1218"), T(0, .37, .685), self.peg.head)
        skin = wood("#eac09a", "#d29e6c", axis=1, rough=.45)
        self.palms = []
        for x in (-2.12, .10):
            p, t = self.glass_at(x, F + 2.75)
            s.add(sphere(.235, 24, 1, 1.12, .3), skin, T(*p) @ t, q)
            self.palms.append(p)
        # the snow
        words_ = ("问", "答", "字", "是", "不", "意思", "规则", "符号", "理解", "语法", "语义", "为什么")
        curl = lambda w, h, k: sheet(lambda U, V: ((U - .5) * w, (.5 - V) * h, k * ((V - .5) ** 2 * 4 - .4) + .3 * k * np.sin(U * 5)), 8, 14)
        def slip(txt):
            def draw(d, w, h, im):
                d.rectangle((0, 0, w, h), fill=(250, 243, 226, 255))
                k = len(txt)
                z = min(w * .86, h * .9 / k)
                for i, c in enumerate(txt):
                    d.text((w / 2, h / 2 + (i - (k - 1) / 2) * z), c, font=han(z), fill=ink, anchor="mm")
            return draw
        mesh = curl(.56, .90, .09)
        self.swirl, self.heap = [], []
        for i, w in enumerate(words_):
            m = s.printed(art(.56, .90, slip(w), 170), base="#faf3e2", transl=.25)
            k = 7
            fly = np.stack([g.uniform(0, TAU, k), g.uniform(.62, .98, k), g.uniform(0, 1, k), g.uniform(0, 360, k), g.uniform(-1, 1, k), g.uniform(.7, 1.3, k)], 1)
            self.swirl.append((s.cloud(mesh, m, np.repeat(np.eye(4)[None], k, 0), q), fly))
            ms = []
            while len(ms) < 9:
                x, z = g.uniform(-2.85, 2.85, 2)
                if x * x + z * z < 2.75 ** 2 and abs(math.hypot(x + 1.0, z - 1.92)) > .95:
                    ms.append(T(x, F + .05 + .16 * g.random() ** 2, z) @ R("y", g.uniform(0, 360)) @ R("x", -90 + g.uniform(-16, 16)) @ R("y", g.uniform(-14, 14)))
            self.heap.append((s.cloud(mesh, m, ms, q), np.array(ms)))
        # the two that matter
        def big(txt):
            def draw(d, w, h, im):
                d.rectangle((0, 0, w, h), fill=(253, 247, 232, 255))
                d.text((w / 2, h * .5), txt, font=han(h * .71), fill=(168, 28, 34, 255) if "吗" in txt else ink, anchor="mm")
            return draw
        self.ask = []
        for txt, x, y, w, when, a in (("你懂吗？", -.75, 7.35, 2.75, 58.55, -7), ("当然懂！", 1.95, 5.95, 2.45, 59.55, 9)):
            p, t = self.glass_at(x, y, self.RG - .22)
            nd = q.node()
            card = sheet(lambda U, V, w=w: ((U - .5) * w, (.5 - V) * w * .33, -.10 * ((U - .5) * 2) ** 2 + .03 * np.sin(U * 9)), 30, 8)
            s.add(card, s.printed(art(w, w * .33, big(txt), 210), base="#fdf7e8", transl=.2), parent=nd)
            self.ask.append((nd, T(*p) @ t, when, a))
        w = L(7)
        self.caps = [Caption(s, w[:3], (0, 0, -.7), 2.0, 12.6, "pop", leave=59.0, parent=n), Caption(s, w[3:], (0, 0, -.7), 2.0, 12.6, "pop", parent=n)]
        self.key = s.panel((-6.2, 8.6, 3.2), (-.8, 4, -3), 5, 3.4, 3.0, "#d7e2ff", n)
        n.items[-1].mask = 0  # lights the room, but the glass mirrors a window instead
        s.panel((7.8, 3.6, 4.0), (0, 4, -4), 2.5, 4, 1.3, "#ffb98a", n)
        n.items[-1].mask = 0
        s.panel((-7.4, 8.0, -7.5), (0, 4, -5.5), 2.2, 2.2, 1.4, "#7fa4ff", n)
        for i in (0, 1):  # a window, for the glass to mirror
            for j in (0, 1):
                s.add(quad(2.7, 3.3), glow("#cfe0ff", 1.8), T(-17 + 3.0 * i, 11.5 + 4.2 * j, 1 + 2.4 * i) @ R("y", 105) @ R("x", 28), n, mask=2)

    def play(self, s, b):
        t = twos(b)
        k = max(0.0, b - 57.38)
        w = math.exp(-2.3 * k) * (k > 0)
        rock = 10 * w * math.sin(k * 13)
        self.globe.m = T(.55 * w * math.sin(k * 13), .55 * w * abs(math.sin(k * 13)), -5.2) @ R("z", -rock) @ R("y", -4 + 1.6 * (b - 57))
        # Peg pushes at the glass, looks for a way out
        thump = max(0.0, math.sin((t - 58.0) * math.pi * 2)) ** 3 * (58 < t < 60.6)
        self.peg.pose(head=(9 * math.sin((t - 57) * 2.1), -20 + 5 * thump, 5 * math.sin(t * 1.7) + rock), at=self.at @ R("z", .5 * rock), squash=.05 * thump + .08 * w)
        for i in (0, 1):
            reach(self.peg, i, self.palms[i] - (0, .02, .1), 1.6)
        self.oh.show = t > 57.4
        self.peg.mouth.show = not self.oh.show
        self.oh.m = T(0, .37, .685) @ S(.8 + .5 * thump, .6 + .9 * thump + .5 * w, 1)
        # the one with its hand on the globe
        self.nut.pose(jaw=.25 + .15 * math.sin(t * 5), head=(-14 + .8 * rock, 13, 0), look=(-12, 10), spark=.18, arms=((6, 10), (6, 10)))
        top = self.globe.m @ np.array([3.72, 6.35, .95, 1.0])
        reach(self.nut, 0, top[:3], 1.6)
        # paper weather
        up = out(ramp(b, 57.45, 58.15), 2)
        spin = 250 * (1 - math.exp(-1.0 * max(0, b - 57.45))) + 26 * (b - 57)
        F, G, r0 = self.F, self.G, self.RG - .42
        for c, f in self.swirl:
            ms = np.zeros((len(f), 4, 4))
            for i, (a0, rr, h, tw, sg, sp) in enumerate(f):
                a = a0 + math.radians(spin * sp)
                front = smooth((math.cos(a) + .1) / .7)
                lo = mix(F + (.9 if abs(math.sin(a)) > .8 else 2.9), F + 4.05, front)
                y = mix(F + .1, mix(lo, G[1] + 3.25, h), up) - .16 * max(0, b - 58) * (1 - front) + .12 * math.sin(b * 3 + tw)
                r = rr * math.sqrt(max(.05, r0 * r0 - (y - G[1]) ** 2))
                m = T(r * math.sin(a), y, r * math.cos(a)) @ R("y", math.degrees(a) + 35 * math.sin(b * 2.3 * sp + tw)) @ R("x", 38 * math.sin(b * 3.1 * sp + tw * 2)) @ R("z", 25 * math.sin(tw) + 20 * sg * math.sin(b * 2 + tw))
                ms[i] = m if up > 0 else np.diag([0, 0, 0, 1.0])
            c.m = ms
        for c, ms in self.heap:
            c.m = T(0, .35 * w * abs(math.sin(k * 13)), 0) @ ms
        for nd, m, when, a in self.ask:
            u = ramp(b, when - .5, when + .1)
            nd.show = u > 0
            e = out(u, 3)
            nd.m = T(3.0 * (1 - e) * (1 if a > 0 else -1), .9 * (1 - e), -1.6 * (1 - e)) @ m @ R("z", a + 150 * (1 - e) + 2.5 * math.sin(b * 2.6 + a)) @ R("y", 200 * (1 - e) + 7 * math.sin(b * 1.9 + a)) @ S(.35 + .65 * e)
        for c in self.caps:
            c.frame(b)
        z = smooth(ramp(b, 57.4, 60.6))
        return dict(pos=mix((-1.5, 5.2, 19.0), (1.0, 5.2, 18.0), z), target=mix((.4, 4.2, -4), (.4, 4.05, -4), z), fov=26.6, focus=(0, 4, -1.7), aperture=0.13)


# ---------------------------------------------------------------- 8


@functools.lru_cache(None)
def agaric():
    """A fly agaric of cap radius 1, in parts: cap, warts, gills, flesh under the gills, stem (height 1), skirt."""
    under = lambda r: .02 + .26 * (1 - r ** 2.2)
    top = np.array([(.985, .0), (1.0, .07), (.965, .24), (.86, .44), (.66, .62), (.40, .73), (.18, .77), (0, .78)])
    q = smooth_path([(a, c, 0) for a, c in top], 40)[:, :2]
    q[-1, 0] = 0
    cap = lathe(q, 72, 80, wear=False)
    rr = np.linspace(.985, .12, 14)
    flesh = lathe(np.stack([rr, under(rr)], 1), 72, 80, wear=False)
    warts, N = [], 46
    for i in range(N):
        f = (i + .6) / N
        a = i * 2.399963
        l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q[::-1], axis=0), axis=1))])
        d = math.sqrt(f) * l[-1] * .95
        r, y = np.interp(d, l, q[::-1, 0]), np.interp(d, l, q[::-1, 1])
        r2, y2 = np.interp(d + .02, l, q[::-1, 0]), np.interp(d + .02, l, q[::-1, 1])
        t = np.array([r2 - r, y2 - y])
        nn = np.array([-t[1], t[0]]) / (np.linalg.norm(t) + 1e-9)
        k = (.115 - .055 * f) * (1 + .35 * math.sin(i * 5.3))
        p = np.array([r * math.cos(a), y, r * math.sin(a)])
        warts.append(sphere(1, 12).at(along(p, p + (nn[0] * math.cos(a), nn[1], nn[0] * math.sin(a))) @ R("y", 40 * i) @ S(k, k * .42, k * (.75 + .3 * math.sin(i * 2.1)))))
    V, Nn, Fc = [], [], []
    for i in range(84):
        a = TAU * i / 84
        r = np.linspace(.16 if i % 2 else .45, .965, 9)
        c, z = math.cos(a), math.sin(a)
        o = len(V) * 18
        hi, lo = under(r) + .004, under(r) - .11 * np.sin(np.pi * np.clip((r - .10) / .9, 0, 1)) ** .6
        V.append(np.concatenate([np.stack([r * c, hi, r * z], 1), np.stack([r * c, lo, r * z], 1)]))
        Nn.append(np.repeat([[-z, 0, c]], 18, 0))
        Fc.append(np.array([(j, j + 1, j + 9) for j in range(8)] + [(j + 1, j + 10, j + 9) for j in range(8)]) + o)
    gills = Mesh(np.concatenate(V), np.concatenate(Nn), np.concatenate(Fc))
    pr = [(0, 0), (.27, .0), (.35, .05), (.36, .11), (.27, .19), (.235, .30), (.20, .6), (.185, 1.0), (0, 1.0)]
    stem = lathe(fillet(pr, [0, .03, .05, .06, .06, .1, .2, .01, 0], 5), 40)
    rings = join([torus(.325 - .045 * i, .028, 40, 8).at(T(0, .13 + .055 * i, 0)) for i in range(3)])
    skirt = sheet(lambda U, V: ((.19 + .27 * V ** .8) * (1 + .09 * V * np.cos(U * TAU * 9)) * np.cos(U * TAU), -.20 * V ** 1.6 + .02 * V * np.cos(U * TAU * 9 + 1), (.19 + .27 * V ** .8) * (1 + .09 * V * np.cos(U * TAU * 9)) * np.sin(U * TAU)), 109, 9)
    return cap, join(warts), gills, flesh, join(stem, rings), skirt


class Agaric:
    """A mushroom that comes up on its beat: a button first, then the cap opens like an umbrella."""

    def __init__(self, s, parent, m, r, h, beat, hue, seed, lean=0.0, show=-9):
        cap, warts, gills, flesh, stem, skirt = agaric()
        self.place, self.r, self.h, self.beat, self.seed, self.lean, self.nod = m, r, h, beat, seed, lean, show
        self.root = s.node(m, parent)
        self.bend = self.root.node()
        self.cap = self.bend.node()
        white = mat("#f2e8d5", .62, wrap=.3, kind=6, base2="#d9c8a8", bump=.01)
        s.add(cap, mat("#c5141b", .22, base2="#8f0d16", kind=6, coat=1.0, coat_rough=.06, bump=.004), parent=self.cap)
        s.add(warts, mat("#fbf3e2", .7, wrap=.3), parent=self.cap)
        s.add(flesh, mat("#f0dfc4", .7, wrap=.3), parent=self.cap)
        self.gills = s.add(gills, mat("#fff0dc", .6, emit=hue, glow=1.5, transl=.3), parent=self.cap)
        self.stem = s.add(stem, white, S(r * .9, h, r * .9), self.bend)
        self.skirt = s.add(skirt, mat("#fbf3e2", .7, wrap=.3, transl=.25), T(0, h * .80, 0) @ S(r * .92), self.bend) if r > .45 else None

    def play(self, b, glowing=0.0, sway=1.0):
        u = (b - self.beat + .10) / .42
        self.root.show = u > 0
        if u <= 0:
            return
        k = max(.02, back(u, 2.1))
        ring_ = math.exp(-3.2 * max(0, b - self.beat - .3)) * math.sin((b - self.beat) * 13) * .05
        wide = out(clamp(u * 1.0), 2)
        self.root.m = self.place @ S(wide * (1 - ring_), k * (1 + ring_), wide * (1 - ring_))
        self.bend.m = R("z", self.lean + sway * 3.2 * math.sin(b * math.pi / 2 + self.seed)) @ R("x", sway * 1.6 * math.sin(b * 1.3 + self.seed * 2))
        op = back(clamp((b - self.beat - .02) / .5), 2.4)
        self.cap.m = T(0, self.h * .985, 0) @ R("z", 5 * math.sin(self.seed * 3)) @ R("x", self.nod + 4 * math.cos(self.seed * 5)) @ S(self.r * (.42 + .58 * op), self.r * (1.45 - .45 * op), self.r * (.42 + .58 * op)) @ T(0, -.20, 0)
        self.gills.emit = glowing


class Shrooms(Door):
    """with a bag of shrooms: a sack of lucky mushrooms tips over, and they start working."""
    n, span = 8, (61.0, 65.0)
    whip_out = 0.5
    slices = 2

    def set(self, s, n):
        Room(s, back=paint("#2c4674", wear=.1), floor=felt("#3d5a34"), sides=paint("#2a4069", wear=.2, axis=1), top=paint("#23365a", wear=.2), parent=n)
        g = np.random.default_rng(12)
        # a forest cut from plywood
        for z, c, seed, y0 in ((-9.4, "#3b7d80", 1, 1.0), (-8.0, "#2a6158", 2, .2)):
            for i in range(7):
                x = -8.2 + 2.75 * i + .9 * math.sin(i * 2.7 + seed * 2)
                h = 6.2 + 1.9 * math.sin(i * 1.9 + seed) - (1.6 if seed == 2 else 0)
                w = 1.45 + .25 * math.sin(i * 3.1)
                p = [(-.16, 0), (.16, 0), (.16, .9)]
                for k in range(4):
                    y1, y2 = .9 + (h - .9) * k / 4.6, .9 + (h - .9) * (k + 1) / 4.6
                    p += [(w * (1 - k * .21), y1), (w * (.52 - k * .11), y2 + .1)]
                p += [(0, h)]
                pg = Polygon(p + [(-a, c_) for a, c_ in p[::-1][1:]]).buffer(.05).buffer(0)
                s.add(extrude(pg, .16, .04), paint(c, wear=.5, axis=1), T(x, y0 - .4, z + .12 * (i % 2)), n)
        # the moon is a spiral, and it turns
        self.moon = n.node(T(-3.7, 6.35, -8.75))
        s.add(cyl(2.15, .2, .05, seg=72), paint("#f3e6c8", wear=.25), R("x", 90), self.moon)
        a = np.linspace(0, TAU * 3.4, 260)
        s.add(tube(np.stack([(.12 + .088 * a) * np.cos(a), (.12 + .088 * a) * np.sin(a), 0 * a + .2], 1), np.linspace(.06, .16, 260), 10, flat=.5), paint("#a8243a", wear=.4), parent=self.moon)
        # moss
        hill = lambda x, z: .16 + .22 * np.sin(x * .7 + 1) * np.cos(z * .8) + .10 * np.sin(x * 1.9 + z) + .5 * np.clip((-z - 5.5) / 4, 0, 1)
        self.hill = lambda x, z: float(max(0, hill(x, z)))
        moss = sheet(lambda U, V: ((U - .5) * 16, np.maximum(0, hill((U - .5) * 16, -10 * V)) * np.clip(V * 10 / 1.6, 0, 1), -10 * V), 110, 70)
        s.add(moss, felt("#4b6b38"), parent=n)
        s.add(fur(moss, 42000, .26, .016, 3, .3, .45, 2), mat("#66883f", .8, sheen=.5), parent=n)
        # earth that came out with them
        soil = [T(x, self.hill(x, z) + .06, z) @ R("y", g.uniform(0, 360)) @ S(g.uniform(.05, .22)) for x, z in zip(g.normal(.4, 1.7, 260), g.normal(-3.6, .9, 260)) if abs(x) < 7.6 and -9 < z < -1.7]
        s.cloud(sphere(1, 9, 1, .7, .9), mat("#3c2618", .95, kind=6, base2="#24150d", bump=.05), soil, n)
        # the sack
        self.sack = n.node(T(-7.1, .1, -5.9) @ R("y", -21))
        LEN = 6.1
        prof = np.array([(0, .05), (.10, .75), (.4, 1.45), (1.0, 2.0), (2.4, 2.28), (3.8, 2.15), (4.7, 1.72), (5.1, 1.62), (5.5, 1.75), (6.1, 2.08)])
        def skin(x, a, grow=0.0):
            r = np.interp(x, prof[:, 0], prof[:, 1]) + grow
            f = np.clip((x - 3.2) / 2, 0, 1)
            r = r * (1 + (.025 + .075 * f) * np.sin(a * 9 + 1.2 * np.sin(a * 2) + x * .4) + .03 * np.sin(a * 4 + x * 2.1) + .02 * np.sin(x * 5 + a * 3))
            y = 1.72 - .10 * f + r * np.cos(a) * (.92 + .06 * np.sin(x * 1.7))
            y = np.where(y < .16, .16 + (y - .16) * .06, y)
            return x + .10 * f * np.sin(a * 5), y, r * np.sin(a) * 1.06
        self.skin = skin
        burlap = mat("#b8935c", .95, base2="#8c6a3c", kind=9, bump=.045, sheen=.35, spec=.2)
        s.add(sheet(lambda U, V: skin(LEN * V, U * TAU), 200, 90), burlap, parent=self.sack)
        s.add(sheet(lambda U, V: skin(LEN - 1.0 * V, U * TAU, -.10), 200, 14), burlap, parent=self.sack)
        lip = np.linspace(0, TAU, 200, endpoint=False)
        s.add(tube(np.stack(skin(np.full(200, LEN), lip, -.05), 1), .12, 10, closed=True), burlap, parent=self.sack)
        rope = np.stack(skin(np.full(120, 4.98), np.linspace(.9, TAU - .5, 120), .10), 1)
        s.add(tube(rope, .10, 10), stripes("#c22b30", "#f0dfc0", .0, 1.0), parent=self.sack)
        for k in (0, 1):
            a0 = rope[-1 if k else 0]
            s.add(tube(smooth_path([a0, a0 + (.25, .25, .15 * k), a0 + (.8 - .2 * k, -.1, .35 + .3 * k), a0 + (1.0, -.75 - .3 * k, .55 + .35 * k)], 40), .085, 8), cloth("#c22b30"), parent=self.sack)
        def stamp(d, w, h, im):
            d.rounded_rectangle((w * .03, h * .06, w * .97, h * .94), h * .12, outline=(120, 26, 30, 225), width=int(h * .045))
            d.text((w / 2, h * .36), "100%", font=pil_font(h * .34, "Caprasimo-Regular.ttf"), fill=(120, 26, 30, 225), anchor="mm")
            d.text((w / 2, h * .70), "ORGANIC", font=pil_font(h * .27, "Caprasimo-Regular.ttf"), fill=(120, 26, 30, 225), anchor="mm")
        s.add(sheet(lambda U, V: skin(1.45 + 2.5 * U, .62 + .72 * V, .025), 60, 40), s.printed(art(2.5, 1.6, stamp, 160), base="#b8935c", rough=.95), parent=self.sack)
        # who comes up when, and where
        tq, mg = "#36f0d0", "#ff4fc3"
        spec = [(1.55, -5.5, 2.75, 5.3, 63.9, mg, -3), (-.95, -4.3, 1.15, 2.5, 62.0, tq, -14), (.55, -3.7, .72, 1.45, 61.5, mg, 6), (3.95, -7.4, 1.35, 3.6, 63.0, tq, 5), (6.9, -6.4, 1.25, 4.3, 63.5, mg, 4),
                (3.35, -3.2, .85, 1.75, 62.5, tq, 8), (-7.2, -2.6, .62, 1.45, 62.5, mg, 5), (7.35, -3.2, .55, 1.25, 62.0, tq, -4), (-.4, -2.7, .42, .85, 61.75, tq, -6), (2.2, -2.7, .36, .7, 62.25, mg, 3),
                (-5.9, -2.3, .36, .75, 63.0, tq, -7), (3.9, -2.25, .30, .55, 62.75, mg, 5), (1.35, -3.1, .30, .62, 63.25, tq, -5), (-3.6, -2.2, .30, .55, 63.5, mg, 4), (5.0, -5.2, .7, 2.2, 63.25, tq, -6), (-1.6, -7.6, 1.0, 3.6, 63.75, tq, -4)]
        self.shrooms = [Agaric(s, n, T(x, self.hill(x, z) - .05, z), r, h, bt, c, i * 1.7, ln, -19 if i == 0 else -9) for i, (x, z, r, h, bt, c, ln) in enumerate(spec)]
        for i, (x, a, r, h, bt, c, ln) in enumerate(((1.35, -.10, .62, 1.25, 62.5, mg, 10), (2.7, .22, .85, 1.7, 63.0, tq, -4), (3.75, -.25, .45, 1.0, 63.5, mg, -10), (2.0, .72, .32, .6, 62.25, tq, -30), (.75, .35, .38, .75, 63.25, mg, 22))):
            p = np.array([float(v) for v in skin(np.array(x), np.array(a), -.12)])
            self.shrooms.append(Agaric(s, self.sack, T(*p), r, h, bt, c, 9 + i * 1.3, ln))
        self.big = self.shrooms[0]
        # Peg, who has had one
        self.peg = Peg(s, None, n, scale=1.10)
        self.whirl = []
        a = np.linspace(0, TAU * 2.5, 90)
        coil = tube(np.stack([(.012 + .0125 * a) * np.cos(a), (.012 + .0125 * a) * np.sin(a), 0 * a], 1), .026, 6)
        for x in (-.275, .275):
            e = self.peg.head.node()
            s.add(sphere(.255, 28, 1, 1, .3), enamel("#fdf6e6"), parent=e)
            c = e.node()
            s.add(coil, enamel("#1a1014"), T(0, 0, .072), c)
            self.whirl.append((e, c, x))
        self.hatshroom = Agaric(s, self.peg.head, T(0, 1.55, -.12), .50, .75, 64.0, tq, 4.0)
        self.spores = [(s.cloud(sphere(.035, 8), glow(c, 14, camera_only=True), np.repeat(np.eye(4)[None], 45, 0), n), g.uniform((-8, 0, -7), (8, 9, -.6), (45, 3))) for c in (tq, mg, "#ffd98a")]
        w = L(8)
        self.caps = [Caption(s, w[:3], (0, 0, -.72), 2.1, 13.6, "pop", leave=62.98, parent=n), Caption(s, w[3:], (0, 0, -.72), 2.1, 13.6, "pop", parent=n)]
        self.sun = s.panel((-5.2, 8.7, 2.4), (0, 2.5, -4.5), 6, 3.5, 5.5, "#ffd9a6", n)
        self.pink = s.panel((-7.7, 6.6, 1.8), (1.5, 3, -5), 3, 5, 0, "#ff3fae", n)
        self.teal = s.panel((7.7, 6.0, 1.6), (0, 3, -5), 3, 5, .6, "#38e6d8", n)
        self.glowlamps = [(s.bulb((1.55, 4.7, -4.2), 0, mg, .35, n, hidden=True), 64.0, 1.7), (s.bulb((-.6, 1.9, -2.9), 0, tq, .3, n, hidden=True), 62.2, .42), (s.bulb((6.2, 3.8, -5.0), 0, mg, .3, n, hidden=True), 63.5, .7)]
        self.front = s.panel((1.5, 7.5, 8), (1, 2.5, -3), 5, 3, .8, "#ffe9d4", n)

    def play(self, s, b):
        t = twos(b)
        c = smooth(ramp(b, 61.9, 64.1))
        breathe = .5 + .5 * math.sin((b - 64) * math.pi / 2)
        g = .08 + 1.5 * c * (.8 + .2 * breathe)
        for m in self.shrooms:
            m.play(b, g, .5 + c)
        self.hatshroom.play(b, g, 1.5)
        self.sun.power = mix(5.5, .9, c)
        self.pink.power = 4.6 * c * (.88 + .12 * breathe)
        self.teal.power = .6 + 3.2 * c * (1 - .12 * breathe)
        self.front.power = mix(.9, .6, c)
        for lamp, at, p in self.glowlamps:
            lamp.power = p * smooth(ramp(b, at, at + .4))
        self.moon.m = T(-3.7, 6.35, -8.75) @ R("z", -46 * (b - 61))
        settle = math.exp(-3 * max(0, b - 61.3)) * math.sin(max(0, b - 61.3) * 11)
        puff = sum(math.exp(-6 * abs(b - h)) for h in (62.5, 63, 63.5)) * .035
        self.sack.m = T(-7.1, .1, -5.9) @ R("y", -21) @ R("z", 4 * settle) @ S(1, 1 + puff, 1 + puff)
        # Peg
        jolt = math.exp(-4 * max(0, b - 64)) * (b > 64)
        sway = math.sin((t - 61) * math.pi) * (.4 + .6 * c)
        self.peg.pose(head=(-24 * (1 - c) - 6 + 8 * math.sin(t * 2.2) * c, -4 - 8 * c, 13 * sway), arms=((14 + 34 * c + 12 * sway, 18), (14 + 34 * c - 12 * sway, 18)), lean=-7 * sway, at=T(5.55, .25, -3.1) @ R("y", -14) @ S(1.10), squash=.10 * jolt + .02 * abs(sway))
        spun = ramp(t, 61.9, 62.15)
        for (e, w, x), old in zip(self.whirl, self.peg.eyes):
            old.show = spun == 0
            e.show = spun > 0
            e.m = T(x, .67, .66) @ R("y", 58 * x) @ S(max(.05, back(spun, 2.5)))
            w.m = R("z", (-1 if x > 0 else 1) * 300 * (t - 61.9))
        for cl, p0 in self.spores:
            y = (p0[:, 1] + (b - 61) * (.7 + .3 * np.sin(p0[:, 0] * 9))) % 9
            x = p0[:, 0] + .4 * np.sin(b * 1.3 + p0[:, 2] * 5)
            cl.m = np.array([T(a, h, z) @ S(.3 + c * (.7 + .5 * math.sin(a * 40))) for a, h, z in zip(x, y, p0[:, 2])])
        for k in self.caps:
            k.frame(b)
        roll = 4.5 * math.sin((b - 61.6) * math.pi / 2.6) * smooth(ramp(b, 61.6, 62.6)) * (1 - smooth(ramp(b, 64.5, 65)))
        z = smooth(ramp(b, 61.4, 64.2))
        kick = .14 * jolt * math.sin((b - 64) * 40)
        return dict(pos=mix((-.9, 3.9, 19.0), (.5, 3.2, 18.2), z) + (0, kick, 0), target=mix((-.3, 4.15, -4), (.2, 4.35, -4), z) + (0, kick, 0), fov=25.5, focus=(0, 2, -2.6), aperture=.12, roll=roll)

    def grade(self, b):
        c = smooth(ramp(b, 61.9, 64.1))
        return dict(saturation=1.22 + .14 * c, fringe=.7 + 1.8 * c, bloom=.05 + .03 * c)


SHOTS = [Mouth(), Foom(), ChineseRoom(), Shrooms()]
