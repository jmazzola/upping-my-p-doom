"""Doors 26 to 31: the shoe boxes. Paperclips, a vacation, four ways out, a candle that isn't, a right angle, and a very confident bird."""
from shapely.geometry import LineString

from film import *
from house import *
from props import *
from shapes import *
from stage import *

L = lambda n: words("line", n)
CARD = "#b78a56"
TAPE = mat("#d9cfae", 0.35, coat=0.4)
MARKER = (26, 21, 24, 255)
HAND = "CaveatBrush-Regular.ttf"


# ---------------------------------------------------------------- shoe-box carpentry

def flute(length):
    """The cut edge of corrugated cardboard: two liners and the wave between them."""
    def make():
        x = np.linspace(-length / 2, length / 2, int(length * 26))
        wave = LineString(np.stack([x, 0.115 * np.sin(x * TAU / 0.36)], 1)).buffer(0.018, cap_style=2)
        return join(extrude(wave, 0.05, 0.008, 1), *[box(length, 0.04, 0.05, 0.008, 1).at(T(0, y, 0)) for y in (-.15, .15)])
    return shared(("flute", length), make)


def carton(s, n, back, floor, sides=None, top=None):
    """A Room made from a shoe box: raw cut edges all around the opening."""
    r = Room(s, back=back, floor=floor, sides=sides or paper(CARD), top=top, parent=n)
    edge = paper("#c79d69")
    for y in (-0.26, H + 0.26):
        s.add(flute(W + 1.0), edge, T(0, y, 0.19), n)
    for x in (-W / 2 - 0.26, W / 2 + 0.26):
        s.add(flute(H), edge, T(x, H / 2, 0.19) @ R("z", 90), n)
    return r


def tape(s, n, w, m, h=0.85):
    return s.add(box(w, h, 0.02, 0.005), TAPE, m, n)


def scrawl(s, n, text, w, h, m, base=CARD, size=0.8, color=MARKER, ppc=70, **k):
    """Marker on a piece of cardboard."""
    def draw(d, W_, H_, im):
        d.multiline_text((W_ / 2, H_ / 2), text, font=pil_font(H_ * size / (1 + text.count("\n")), HAND), fill=color, anchor="mm", align="center", spacing=H_ * 0.02)
    return s.print(art(w, h, draw, ppc), w, h, m, n, base=base, rough=0.85, **k)


def many(p, rx, ry, k=1.0):
    """Stack of transforms from positions and two angles in radians, without a python loop."""
    c, d, e, f = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry)
    m = np.zeros((len(p), 4, 4))
    m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = e, f * d, f * c
    m[:, 1, 1], m[:, 1, 2] = c, -d
    m[:, 2, 0], m[:, 2, 1], m[:, 2, 2] = -f, e * d, e * c
    m[:, :3, :3] *= np.reshape(k, (-1, 1, 1))
    m[:, :3, 3], m[:, 3, 3] = p, 1
    return m


@functools.lru_cache(None)
def paperclip():
    def bend(cx, cy, r, a0, a1):
        return [(cx + r * math.cos(a), cy + r * math.sin(a), 0) for a in np.linspace(math.radians(a0), math.radians(a1), 7)]
    p = [(-.07, -.22, 0)] + bend(.015, .26, .085, 180, 0) + bend(-.03, -.36, .13, 0, -180) + bend(-.005, .38, .155, 180, 0) + [(.15, -.2, 0)]
    return tube(p, 0.024, 6)


@functools.lru_cache(None)
def brolly(r, h, n=8, sag=0.16, thick=0.03):
    """Umbrella canopy with scalloped panels, crown at the origin, hanging down by h."""
    def f(U, V):
        a = U * TAU
        k = np.abs(np.sin(a * n / 2))
        q = V * r * (1 - 0.10 * k * V)
        return q * np.cos(a), -h * V ** 1.7 + sag * k * V * (1 - 0.3 * V), q * np.sin(a)
    return sheet(f, n * 12 + 1, 16)


# ---------------------------------------------------------------- 26

class Paperclips(Door):
    """as paperclips fill the room: the level rises on every beat, and Peg has brought an umbrella."""
    n, span = 26, (212.35, 217.0)
    whip_in, whip_out = 0, 0.46
    opens, swing = -0.9, 0.9
    slices = 3
    look = dict(ev=0.1)
    #        beat, how full the room is
    FILL = ((212.0, 0.0), (212.4, .035), (212.85, .06), (213.05, .17), (213.4, .20), (213.55, .29), (213.9, .32), (214.05, .45), (214.45, .49), (214.55, .57),
            (214.9, .60), (215.05, .75), (215.42, .79), (215.55, .88), (215.85, .91), (216.02, 1.0))

    def set(self, s, n):
        def wallpaper(d, w, h, im):
            for i in range(0, 34):
                x = w * i / 34
                d.rectangle([x, 0, x + w / 68, h], fill=(150, 74, 84, 90))
                for j in range(14):
                    cx, cy, r = x + w / 136, h * (j + (i % 2) * .5) / 14, w / 330
                    for a in range(5):
                        q = TAU * a / 5
                        d.ellipse([cx + 1.5 * r * math.cos(q) - r, cy + 1.5 * r * math.sin(q) - r, cx + 1.5 * r * math.cos(q) + r, cy + 1.5 * r * math.sin(q) + r], fill=(238, 196, 178, 255))
        carton(s, n, paper(CARD), wood("#7a4d2e", "#4d2e1a", axis=0))
        rose = "#8f4350"
        s.print(art(15.4, 8.5, wallpaper, 80), 15.4, 8.5, T(0.15, 4.35, -9.97), n, base=rose, rough=0.8)
        s.add(box(15.9, 0.55, 0.22, 0.06), paint(CREAM, wear=0.5), T(0, 0.28, -9.85), n)
        for x, y, a in ((-7.3, 8.5, 38), (7.35, 8.55, -42), (7.2, .9, 50)):
            tape(s, n, 1.9, T(x, y, -9.9) @ R("z", a), 0.7)
        scrawl(s, n, "this side up", 5.2, 1.6, T(-7.96, 6.9, -4.6) @ R("y", 90), size=0.6)
        scrawl(s, n, "Dec 26", 4.2, 1.6, T(7.96, 6.6, -4.3) @ R("y", -90), size=0.7)
        # fireplace, with a chimney the clips come down
        cream = paint(CREAM, wear=0.55)
        fx = -5.15
        front = rect(-2.0, 0, 2.0, 3.55).difference(arch(2.3, 1.35))
        s.add(extrude(front, 1.3, 0.06), cream, T(fx, 0, -9.3), n)
        s.add(box(4.7, 0.32, 1.9, 0.08), cream, T(fx, 3.7, -9.15), n)
        s.add(box(2.6, 2.8, 0.1, 0.02), mat("#15100f", 0.9), T(fx, 1.4, -9.6), n)
        s.bulb((fx, 0.8, -8.6), 0.55, "#ff6a28", 0.2, n, hidden=True)
        for i in range(3):  # stockings
            sock = blob([(-.2, .5), (.2, .5), (.22, -.15), (.52, -.35), (.45, -.62), (-.05, -.6), (-.22, -.3)])
            s.add(extrude(sock, 0.16, 0.06), felt((RED, "#2f6b52", CREAM)[i]), T(fx - 1.35 + 1.35 * i, 3.05, -8.1) @ R("z", 4 - 4 * i), n)

        def stapler(d, w, h, im):  # the family portrait
            d.rectangle([0, 0, w, h], fill=(44, 58, 52, 255))
            d.ellipse([w * .1, h * .72, w * .9, h * .92], fill=(30, 38, 35, 255))
            d.rounded_rectangle([w * .14, h * .68, w * .88, h * .78], h * .03, fill=(150, 154, 160, 255))
            d.polygon([(w * .16, h * .66), (w * .2, h * .44), (w * .34, h * .36), (w * .86, h * .5), (w * .88, h * .6)], fill=(176, 36, 32, 255))
            for x in (.55, .68):
                d.ellipse([w * x, h * .47, w * x + w * .06, h * .47 + w * .06], fill=(250, 244, 230, 255))
                d.ellipse([w * x + w * .025, h * .485, w * x + w * .055, h * .485 + w * .03], fill=(20, 16, 16, 255))
        pic = n.node(T(fx - .35, 5.95, -9.8) @ R("z", -3))
        s.print(art(2.9, 2.3, stapler), 2.9, 2.3, T(0, 0, 0.08), pic)
        s.add(extrude(rect(-1.75, -1.45, 1.75, 1.45).difference(rect(-1.4, -1.1, 1.4, 1.1)), 0.24, 0.08), brass(), T(0, 0, .08), pic)
        # window with the moon in it
        def night(d, w, h, im):
            d.rectangle([0, 0, w, h], fill=(22, 40, 92, 255))
            g = np.random.default_rng(2)
            for _ in range(60):
                x, y, r = g.uniform(0, w), g.uniform(0, h), g.uniform(1, 4)
                d.ellipse([x - r, y - r, x + r, y + r], fill=(220, 230, 255, 255))
        win = n.node(T(5.0, 5.6, -9.86))
        s.print(art(3.6, 4.2, night), 3.6, 4.2, T(0, 0, 0.01), win, base="#16285c", emit="#1d3a8c", glow=0.35)
        s.add(cyl(0.82, 0.05, 0.02), glow("#e6eeff", 3.2), T(0.45, 0.75, 0.02) @ R("x", 90), win)
        s.add(extrude(rect(-2.1, -2.4, 2.1, 2.4).difference(rect(-1.75, -2.05, 1.75, 2.05)), 0.4, 0.08), cream, parent=win)
        s.add(join(box(3.6, 0.14, 0.2, 0.04), box(0.14, 4.2, 0.2, 0.04)), cream, T(0, 0, 0.08), win)
        for sx in (-1, 1):
            f = lambda U, V, sx=sx: (sx * (1.55 + 1.1 * U + .35 * U * V), 2.75 - 5.6 * V, 0.55 + 0.16 * np.sin(U * 21 + V))
            s.add(sheet(f, 60, 20), cloth("#c9a24a"), parent=win)
        s.add(cyl(0.07, 6.0, 0.02, seg=16), brass(), T(3.0, 2.85, 0.6) @ R("z", 90), win)
        # rug, sofa, lamp, tree
        s.add(cyl(4.6, 0.09, 0.03, seg=72), felt("#2c4a63"), T(0, 0, -4.9) @ S(1.25, 1, .72), n)
        s.add(cyl(3.9, 0.10, 0.03, seg=72), felt("#d9c39a"), T(0, 0.005, -4.9) @ S(1.25, 1, .72), n)
        s.add(cyl(3.5, 0.11, 0.03, seg=72), felt("#2c4a63"), T(0, 0.01, -4.9) @ S(1.25, 1, .72), n)
        vel = felt("#1f5a4c")
        so = n.node(T(0, 0, -6.6))
        s.add(box(6.6, 0.95, 2.6, 0.22), vel, T(0, 0.85, 0.2), so)
        for x in (-1.35, 1.35):
            s.add(box(2.66, 0.62, 2.35, 0.26, 5), vel, T(x, 1.50, 0.35), so)
        s.add(box(6.3, 3.1, 0.85, 0.4, 6), vel, T(0, 2.6, -0.95) @ R("x", -7), so)
        for x in (-3.35, 3.35):
            s.add(box(1.0, 1.9, 2.8, 0.45, 6), vel, T(x, 1.45, 0.2), so)
        for x in (-3.0, 3.0):
            for z in (-.8, 1.2):
                s.add(cyl(0.16, 0.42, 0.03, 0.22, seg=20), wood(), T(x, 0, z), so)
        s.add(box(1.5, 1.4, 0.5, 0.24, 6), cloth("#d99a2b"), T(2.15, 2.45, -0.1) @ R("z", 14) @ R("x", -16), so)
        lp = n.node(T(4.6, 0, -6.4))
        s.add(join(cyl(0.75, 0.18, 0.06), cyl(0.07, 5.2, 0.01, seg=16)), brass(), parent=lp)
        s.add(lathe(np.array([(1.35, 0), (0.72, 1.55)]), 48, wear=False), mat("#f1d6a0", 0.8, emit="#ffb765", glow=1.3), T(0, 5.05, 0), lp)
        s.add(torus(1.35, 0.05, 48), cloth(RED), T(0, 5.05, 0), lp)
        self.lamp = s.bulb((0, 5.0, 0), 3.0, "#ffb469", 0.35, lp, hidden=True)
        tr = fir(s, 5.7, T(-2.2, 0, -8.7) @ S(.8, 1, .75), n, 4)
        g = np.random.default_rng(8)
        for i in range(24):
            p = tr.tips[g.integers(len(tr.tips))]
            s.add(sphere(0.13, 16), (enamel(RED), foil(), enamel("#3b7fa0"))[i % 3], T(*(p - (0, .12, 0))), tr)
        s.add(extrude(star(0.42, 0.19), 0.12, 0.03), foil(), T(0, 5.85, 0) @ S(1.25, 1, 1), tr)
        # ceiling hatch
        self.hole = np.array([1.7, 9.0, -4.4])
        s.add(box(3.4, 0.06, 2.6, 0.02), mat("#0c0a0c", 0.9), T(1.7, 8.99, -4.4), n)
        s.add(box(3.4, 0.10, 1.5, 0.03), paper(CARD), T(1.7, 8.95, -5.7) @ R("x", -76) @ T(0, 0, 0.75), n)
        # you
        self.peg = Peg(s, T(0, 1.72, -5.75), n, scale=0.98)
        self.um = self.peg.body.node()
        s.add(cyl(0.045, 4.5, 0.01, seg=12), wood("#5c3a20", "#3a2412", axis=1), T(0, -0.4, 0), self.um)
        s.add(brolly(2.25, 1.0), enamel("#c3271f"), T(0, 4.1, 0), self.um)
        s.add(cyl(0.05, 0.4, 0.02, 0.02, seg=10), brass(), T(0, 4.05, 0), self.um)
        mug = self.peg.arms[0].node(T(0, -1.28, 0.22) @ R("x", 78))
        s.add(lathe(fillet([(0, 0), (.24, 0), (.27, .5), (.22, .5), (.2, .08), (0, .08)], .03, 3), 28), ceramic("#dfeaf0"), T(0, -.2, 0), mug)
        # the last of you
        self.wave = n.node()
        s.add(capsule(0.17, 1.6), paint(AMBER, wear=0.5, axis=1), T(0, -1.5, 0), self.wave)
        s.add(sphere(0.21, 24), wood("#e2b48a", "#c8935f", axis=1), T(0, 0.12, 0), self.wave)
        for i, a in enumerate((-38, -13, 12, 36)):
            s.add(capsule(0.055, 0.3, 12), wood("#e2b48a", "#c8935f", axis=1), T(0, 0.14, 0) @ R("z", -a) @ T(0, .1, 0), self.wave)
        # paperclips: each has its own place and lands there when the level reaches it
        k = 26000
        p = g.uniform((-7.85, 0.05, -9.7), (7.85, 7.9, -1.3), (k, 3))
        ridge = 5.0 + 1.9 * np.exp(-((p[:, 0] - 6.4) / 2.6) ** 2) + 1.6 * np.exp(-((p[:, 0] + 6.2) / 2.4) ** 2) + 0.3 * np.sin(p[:, 0] * 1.9) * np.sin(p[:, 2] * 1.3)
        ridge -= 0.38 * np.exp(-(((p[:, 0] - 0.1) / 1.1) ** 2)) * (p[:, 2] > -6.2)  # so your pompom can breathe
        ridge = np.minimum(ridge, (-1.15 - p[:, 2]) * 2.5)
        q = p[:, 1] / np.maximum(ridge, 1e-3)
        in_peg = (np.hypot(p[:, 0], p[:, 2] + 5.75) < 1.12) & (p[:, 1] > 1.6) & (p[:, 1] < 5.1)
        in_sofa = (np.abs(p[:, 0]) < 3.8) & (p[:, 2] < -5.1) & (p[:, 2] > -7.9) & (p[:, 1] < 1.75) | (np.abs(p[:, 0]) < 3.1) & (np.abs(p[:, 2] + 7.5) < .5) & (p[:, 1] < 4.0)
        ok = (q < 1) & ~in_peg & ~in_sofa
        p, q = p[ok], q[ok]
        k = len(p)
        lead = 0.14 * np.exp(-(((p[:, 0] + 5.1) / 2.6) ** 2 + ((p[:, 2] + 6.6) / 3) ** 2)) + 0.12 * np.exp(-(((p[:, 0] - 2.2) / 2.4) ** 2 + ((p[:, 2] + 4.2) / 2) ** 2))
        fb, fq = zip(*self.FILL)
        self.tf = np.interp(np.clip(q - lead, 0, 1), fq, fb) + g.uniform(-.07, .05, k)
        self.p, self.k = p, g.uniform(0.95, 1.35, k)
        self.a = g.uniform(0, TAU, (k, 2))
        self.w = g.uniform(-9, 9, (k, 2))
        self.hearth = (p[:, 0] < -1.8) & (g.random(k) < 0.85)
        shade = np.hypot(p[:, 0], p[:, 2] + 5.75) < 2.3  # the umbrella works
        self.seen = (g.random(k) < 0.42) & ~shade & (self.hearth | (p[:, 0] > -0.4))
        self.from_ = np.where(self.hearth[:, None], (fx, 1.3, -8.9) + g.uniform((-.8, -.6, 0), (.8, .8, .3), (k, 3)), self.hole + g.uniform((-1.5, 0, -1.1), (1.5, .6, 1.1), (k, 3)))
        v = g.uniform(0.75, 1.1, k) * (1 - 0.62 * np.clip((2.9 - p[:, 1]) / 1.4, 0, 1) * np.clip((p[:, 2] + 4.6) / 1.4, 0, 1))  # calmer behind the words
        self.clips = s.cloud(paperclip(), steel(c="#d3d8de", rough=0.17, wear=0.05), np.repeat(np.eye(4)[None], k, 0), n, np.stack([v, v, v * 1.03], 1))
        self.clips.mat = self.top_mat = s.mat(steel(c="#e2e6ea", rough=0.24, wear=0.0))
        k = 260  # these hit the umbrella: heading, radius and beat of landing, how they lie
        self.onto = np.stack([g.uniform(0, TAU, k), 1.7 * np.sqrt(g.uniform(0, 1, k)), np.sort(g.uniform(212.4, 216.6, k)), g.uniform(0, 360, k)], 1)
        self.top = s.cloud(paperclip(), steel(c="#d3d8de", rough=0.17, wear=0.05), np.repeat(np.eye(4)[None], k, 0), self.um)
        s.panel((5.0, 5.9, -9.2), (0.5, 3.0, -2), 3.4, 4.0, 5.0, "#7fa6ff", n)
        s.panel((4.2, 8.8, 0.6), (0.5, 2.0, -5), 7.0, 2.4, 2.6, "#9dbcff", n)
        s.panel((-3.6, 8.8, 0.4), (-2, 2, -5), 3.5, 2.2, 1.7, "#ffcaa0", n)
        w = L(26)
        self.caps = [Caption(s, w[:1], (-5.75, 0, -0.75), 2.0, 14.2, "none", leave=215.0, parent=n, **CARDBOARD),
                     Caption(s, w[1:2], (1.35, 0, -0.75), 2.0, 14.2, "flip", leave=215.0, parent=n, **CARDBOARD),
                     Caption(s, w[2:], (0, 0, -0.75), 2.15, 14.2, "flip", parent=n, **CARDBOARD)]
        self.caps[0].root.m = T(-5.75, self.caps[1].root.m[1, 3], -0.75)

    @staticmethod
    def slide(b, a, r0, at, lie):
        """A clip that drops on the umbrella, slides down it and falls off the edge."""
        t, rim = b - at, 2.32
        if not -.22 < t < 1.6:
            return np.zeros((4, 4))
        r = r0 + 2.6 * max(0, t) ** 2
        off = max(0.0, t - math.sqrt((rim - r0) / 2.6))  # beats since it left the edge
        v = min(1.0, r / 2.25)
        y = 4.16 - v ** 1.7 + .16 * abs(math.sin(4 * a)) * v * (1 - .3 * v) + (3.0 * (1 - ((t + .22) / .22) ** 2) if t < 0 else 0) - 1.6 * off - 7 * off * off
        r = min(r, rim + 1.2 * off)
        slope = -math.degrees(math.atan(1.7 * v ** .7 / 2.25)) * (t > 0)
        return T(r * math.cos(a), y, r * math.sin(a)) @ R("y", -math.degrees(a)) @ R("z", slope - 200 * off) @ R("y", lie + (400 * t if t < 0 else 60 * t)) @ R("x", 90) @ S(1.1)

    def play(self, s, b):
        t = twos(b)
        u = np.clip(1 - (self.tf - b) / 0.42, -1, 1)
        fly = np.maximum(u, 0)
        pos = self.from_ + (self.p - self.from_) * np.stack([fly, np.where(self.hearth, fly, fly ** 2), fly], 1)
        pos[:, 1] += np.where(self.hearth, 5.2 * fly * (1 - fly), 0)
        on = (u >= 1) | (self.seen & (u > 0))
        self.clips.m = many(pos, self.a[:, 0] + self.w[:, 0] * (1 - fly), self.a[:, 1] + self.w[:, 1] * (1 - fly), self.k * on)
        self.top.m = np.array([self.slide(b, *q) for q in self.onto])
        look = keys(t, (212.4, -8), (212.8, -8), (213.0, 16, lambda x: back(x)), (214.4, 16), (214.55, 6))
        bump = 0.05 * math.exp(-7 * (b % 1)) if b > 212.9 else 0
        sip = smooth(ramp(t, 213.9, 214.15)) * (1 - smooth(ramp(t, 214.6, 214.85)))
        under = 2.0 * smooth(ramp(t, 215.15, 215.75))  # first he goes under
        self.peg.pose(head=(keys(t, (212.4, 0), (212.9, -22), (213.4, -22), (213.6, 18), (214.0, 0)), look - 8 * sip, 0), arms=((10, 62 + 48 * sip), (20, 74)),
                      blink=213.35 < t < 213.6 or 214.95 < t < 215.15, squash=bump, at=T(0, -under, 0) @ self.peg.place)
        self.um.m = T(0.82, 1.55 + 1.15 * smooth(ramp(t, 214.9, 215.7)), 1.18) @ R("z", 9 + 2.0 * math.exp(-4 * (b % 1)) * math.sin(b * 25)) @ R("x", 13)
        up = back(ramp(t, 215.88, 216.1), 1.8)  # then, on "room", a hand
        self.wave.m = T(-2.45, 3.6 + 2.95 * up, -4.7) @ R("z", 6 + 24 * math.sin((t - 216.0) * TAU * 1.4))
        self.wave.show = t > 215.88
        for c in self.caps:
            c.frame(b)
        z = smooth(ramp(b, 212.4, 216.2))
        kick = 0.05 * math.exp(-9 * (b % 1)) * math.sin(b * 60) if b > 212.9 else 0
        return dict(pos=mix((-0.8, 5.4, 20.3), (0.4, 6.6, 19.4), z) + (0, kick, 0), target=mix((-0.1, 4.05, -4), (0.0, 3.75, -4), z), fov=25.5, focus=mix((0, 2, -3.2), (0, 4, -3.2), z), aperture=0.13)


# ---------------------------------------------------------------- 27

SEA = 0.27  # the whole beach is a raked stage


def shore(x):
    q = np.clip((-1.6 - x) / 5.5, 0, 1)
    return -6.9 + 4.1 * q * q * (3 - 2 * q) + 0.22 * np.sin(x * 1.3)


def sand_y(x, z):
    d = shore(x) - z  # positive under water
    dunes = 0.05 * np.sin(x * 2.1 + 1.4 * np.sin(z * 1.7)) + 0.03 * np.sin(x * 5.3 - z * 3.1)
    return 0.35 - SEA * z + dunes * (d < 0) - 1.15 * (1 - np.exp(-np.maximum(d, 0) * 0.75))


WRAP = 0.215  # how far the towel keeps from the middle of the bar, which is 0.17 thick


def towel(fold):
    """A towel over a bar along x, halves falling by `fold` degrees. One mesh per pose, swapped like replacement puppets."""
    a = math.radians(fold)

    def f(U, V):
        q = (V - 0.5) * 3.7
        bend = np.minimum(np.abs(q) / WRAP, a)  # around the bar first, then straight ahead
        free = np.abs(q) - WRAP * bend
        y = WRAP * (np.cos(bend) - 1) - free * math.sin(a) + 0.05 * np.sin(U * 13 + V * 5) * free
        z = np.sign(q) * (WRAP * np.sin(bend) + free * math.cos(a)) + 0.07 * np.sin(U * 10 + V * 3) * free
        return (U - 0.5) * 1.75, y, z
    return sheet(f, 40, 90)


class Vacation(Door):
    """Killswitch guys on PTO: the big red lever makes a very good towel rack."""
    n, span = 27, (217.0, 221.0)
    whip_out = 0.5
    slices = 4
    look = dict(ev=0.15, saturation=1.28)

    def set(self, s, n):
        sky = paint("#1d70b2", wear=0.12, bump=0.03)
        carton(s, n, sky, paper(CARD), sides=paint("#2f8cc4", wear=0.3, under=CARD, bump=0.03), top=paint("#2a86bb", wear=0.2, under=CARD))
        s.add(sheet(lambda U, V: (U, sand_y(U, -V), -V), 180, 120, (-8, 8), (0.02, 9.98)), mat("#e8c98c", 0.9, base2="#cfa562", bump=0.02, kind=6, spec=0.2), parent=n)
        s.add(box(15.96, 0.5, 0.12, 0.02), paper("#c79d69"), T(0, 0.19, -0.03), n)
        self.tide = n.node()

        def water(U, V):
            z = (shore(U) + 0.25) * (1 - V) - 9.98 * V
            y = 0.35 - SEA * z + 0.02 + V ** 0.5 * (0.055 * np.sin(U * 1.7 + z * 3.4) + 0.03 * np.sin(U * 4.1 - z * 2.3) + .02 * np.sin(z * 9 + U))
            return U, y, z
        s.add(sheet(water, 160, 70, (-8, 8)), glass("#25c3e8", thin=False, density=0.55), parent=self.tide)
        s.add(sheet(lambda U, V: (U, 0.012 + sand_y(U, (shore(U) - 0.12) * (1 - V) - 9.97 * V), (shore(U) - 0.12) * (1 - V) - 9.97 * V), 160, 60, (-8, 8)), mat("#e6fbff", 0.8), parent=n)
        g = np.random.default_rng(27)
        foam = []
        for row, (off, k, r) in enumerate(((0.16, 900, 0.11), (-0.75, 380, 0.075), (-1.7, 220, 0.06))):
            for i in range(k):
                x = g.uniform(-8, 8)
                z = shore(x) + off + 0.10 * math.sin(x * 4 + row) + g.normal() * (0.07 + 0.04 * row)
                if z > -9.8:
                    foam.append(T(x, 0.35 - SEA * z + 0.03, z) @ S(r * g.uniform(.5, 1.3), r * .55, r * g.uniform(.5, 1.2)))
        s.cloud(sphere(1.0, 12), snow("#ffffff"), foam, self.tide)
        # paper sky
        self.clouds = []
        puff = lambda w: unary_union([Polygon([(x * w + r * w * math.cos(a), y * w + r * w * math.sin(a)) for a in np.linspace(0, TAU, 28)]) for x, y, r in ((-.55, 0, .28), (-.2, .16, .36), (.22, .1, .33), (.56, -.02, .25))]).union(rect(-.55 * w, -.28 * w, .56 * w, -.05 * w))
        for x, y, z, w in ((6.7, 5.7, -9.5, 1.7), (-4.6, 5.3, -9.4, 1.6), (1.9, 5.6, -9.6, 1.3)):
            c = n.node(T(x, 9.0, z))
            s.add(extrude(puff(w), 0.12, 0.03), mat("#fbf7ee", .85, bump=.006, kind=3, emit="#dfeeff", glow=.22), T(0, y - 9.0, 0), c)
            s.add(cyl(0.02, 9.0 - y, 0.0, seg=6), cloth("#f3ead6"), T(0, y - 9.0, 0), c)
            self.clouds.append((c, T(x, 9.0, z)))
        self.sun = n.node()
        rays = Polygon([((1.62 if i % 2 else 1.12) * math.cos(TAU * i / 28), (1.62 if i % 2 else 1.12) * math.sin(TAU * i / 28)) for i in range(28)])
        s.add(extrude(rays, 0.09, 0.02), paper("#f59a23"), T(0, -2.0, 0), self.sun)
        s.add(cyl(1.02, 0.14, 0.03), mat("#ffd23e", 0.8, emit="#ffc933", glow=0.55, bump=0.006, kind=3), T(0, -2.0, 0.02) @ R("x", 90), self.sun)
        s.add(cyl(0.022, 2.0, 0.0, seg=6), cloth("#f3ead6"), T(0, -1.4, 0), self.sun)
        for x in (-0.36, 0.36):
            s.add(sphere(0.085, 14, 1, 1.3, .5), enamel("#7a3a10"), T(x, -1.85, 0.17), self.sun)
        s.add(tube(smooth_path([(-0.32, .1, 0), (0, -.08, 0), (0.32, .1, 0)], 16), 0.04, 8), enamel("#7a3a10"), T(0, -2.35, 0.17), self.sun)
        # the guys
        self.guys = []
        for i, (x, z, turn, fab, trunks, skin) in enumerate(((-4.35, -4.7, 13, ("#e4573d", CREAM), ("#2f9e6b", "#f7e08a"), "#d9a273"), (0.95, -4.8, -12, ("#f2b632", CREAM), ("#d6437c", "#ffd9e6"), "#b97a4d"))):
            ch = n.node(T(x, float(sand_y(np.array(x), np.array(z))) - 0.05, z) @ R("y", turn) @ S(0.76))
            fr = wood("#d8a566", "#9c6a38", rough=.5)
            for sx in (-1.32, 1.32):
                s.add(tube([(sx, 0.15, 2.35), (sx, 2.1, 0.0), (sx, 4.2, -2.55)], 0.115, 10), fr, parent=ch)
                s.add(tube([(sx * .9, -0.4, -1.9), (sx * .9, 0.9, -.3), (sx * .9, 2.0, 1.05)], 0.105, 10), fr, parent=ch)
            for y, z_, w in ((0.45, 2.0, 1.4), (4.05, -2.38, 1.4), (0.1, -1.3, 1.25), (1.9, 0.95, 1.25)):
                s.add(cyl(0.10, 2 * w, 0.02, seg=16), fr, T(w, y, z_) @ R("z", 90), ch)
            f = lambda U, V: ((U - .5) * 2.4, 0.5 + 3.6 * V - 0.62 * np.sin(V * math.pi) ** .8 * (1 - .25 * (2 * U - 1) ** 2), 2.0 - 4.4 * V - 0.35 * np.sin(V * math.pi))
            s.add(sheet(f, 30, 40), mat(fab[0], 0.85, base2=fab[1], kind=10, d=(5, 0, 0, .5), sheen=.3), parent=ch)
            at = T(0, 1.48, 1.12) @ R("x", -48)
            p = Peg(s, at, ch, body=skin, skin=skin, beanie=False, scale=0.95)
            for it in p.body.items[1:5]:
                it.show = False  # no hoodie today
            short = lathe(fillet([(0, -0.03), (1.10, -0.03), (1.12, 0.35), (1.0, 1.05), (0.9, 1.05)], .05, 4), 64)
            s.add(short, mat(trunks[0], 0.8, base2=trunks[1], kind=10, d=((14, 0, 0, .3) if i else (0, 5, 0, .35)), sheen=.3), parent=p.body)
            s.add(torus(1.0, 0.05, 48), cloth(CREAM), T(0, 1.04, 0), p.body)
            for sx in (-0.29, 0.29):
                s.add(sphere(0.25, 24, 1.05, 0.82, .42), mat("#141218", 0.08, coat=1), T(sx, 0.68, 0.72) @ R("y", sx * 60), p.head)
            s.add(box(0.2, 0.06, 0.06, 0.02), mat("#141218", 0.1, coat=1), T(0, 0.74, 0.79), p.head)
            if i:  # straw hat
                s.add(lathe(fillet([(0, 0.0), (1.35, 0.0), (1.38, 0.08), (0.75, 0.12), (0.62, 0.72), (0, 0.78)], .1, 4), 56), mat("#e3bd6d", 0.85, base2="#b98d3f", kind=9, bump=.02), T(0, 1.12, -0.22) @ R("x", -34) @ S(.88, 1, .88), p.head)
                s.add(torus(0.71, 0.08, 48), cloth(RED), T(0, 1.25, -0.30) @ R("x", -34) @ S(.88, 1, .88), p.head)
            else:  # it is still December
                s.add(tube(smooth_path([(0, .95, -.05), (0, 1.45, -.12), (.25, 1.85, -.25), (.75, 1.75, -.3), (1.0, 1.35, -.3)], 30), np.interp(np.linspace(0, 1, 30), [0, .2, .6, 1], [.74, .66, .36, .1]), 24), felt(RED), parent=p.head)
                s.add(torus(0.72, 0.17, 48), felt("#f7f2e6"), T(0, 1.03, -0.05) @ R("x", -7), p.head)
                s.add(sphere(0.2, 20), felt("#f7f2e6"), T(1.02, 1.25, -0.3), p.head)
            self.guys.append(p)
        # cocktail umbrella
        um = n.node(T(-1.45, 1.75, -6.9) @ R("z", 6) @ R("x", 9))
        s.add(cyl(0.075, 5.0, 0.02, seg=14), wood("#e3bd82", "#b98a50", axis=1), T(0, -0.6, 0), um)
        s.add(brolly(2.15, 0.95, 10, 0.1), mat("#ee4f7a", 0.7, base2="#ffe9a8", kind=10, d=(5, 0, 0, .5)), T(0, 4.4, 0), um)
        s.add(sphere(0.13, 16), wood("#e3bd82"), T(0, 4.45, 0), um)
        # the kill switch
        kx, kz = 5.95, -4.6
        self.ks = n.node(T(kx, float(sand_y(np.array(kx), np.array(kz))) - 0.25, kz) @ R("y", -13))
        k = self.ks
        s.add(box(3.1, 2.95, 2.2, 0.16, 5), enamel("#c4201c"), T(0, 1.47, 0), k)
        s.add(box(3.16, 0.5, 2.26, 0.05), mat("#f2c022", 0.45, base2="#17151a", kind=10, d=(7, 1.2, 0, .5), coat=.3), T(0, 0.5, 0), k)

        def label(d, w, h, im):
            d.rounded_rectangle([0, 0, w, h], h * .08, fill=(250, 244, 230, 255))
            d.rounded_rectangle([w * .025, h * .05, w * .975, h * .95], h * .06, outline=(30, 24, 26, 255), width=int(h * .035))
            f = pil_font(h * .325, "Caprasimo-Regular.ttf")
            d.text((w / 2, h * .28), "KILL", font=f, fill=(188, 24, 22, 255), anchor="mm")
            d.text((w / 2, h * .70), "SWITCH", font=f, fill=(188, 24, 22, 255), anchor="mm")
        s.print(art(2.75, 1.7, label, 130), 2.75, 1.7, T(0, 1.83, 1.115), k)
        scrawl(s, k, "back Jan 6!", 1.45, 0.62, T(0.76, 0.55, 1.16) @ R("z", 7), base="#ffe680", size=0.52, ppc=150)
        s.add(cyl(0.42, 0.3, 0.06), steel(), T(-1.15, 2.85, 0), k)
        self.lever = k.node(T(-1.15, 3.0, 0) @ R("z", 27))
        s.add(cyl(0.12, 2.0, 0.02), steel(), parent=self.lever)
        self.bar = self.lever.node(T(0, 2.0, 0) @ R("z", -27) @ T(-0.92, 0, 0))
        s.add(capsule(0.17, 2.3).at(T(1.15, 0, 0) @ R("z", 90)), enamel("#17151a"), parent=self.bar)
        for x in (-1.13, 1.13):
            s.add(sphere(0.23, 20), enamel("#c4201c"), T(x, 0, 0), self.bar)
        self.towels = [s.add(towel(a), mat(CREAM, 0.9, base2="#1f86a8", kind=10, d=(0, 7, 0, .5), sheen=.4, bump=.0), parent=n) for a in (4, 28, 55, 76, 90, 83, 87)]
        dr = k.node(T(0.75, 2.95, 0.15))
        s.add(lathe(fillet([(0, 0), (.36, 0), (.46, 1.15), (.41, 1.15), (.33, .1), (0, .1)], .03, 3), 36), glass("#ffffff"), parent=dr)
        s.add(cyl(0.33, 0.85, 0.02, 0.41), mat("#ff7a2e", 0.1, base2="#ffc02e", coat=1, wrap=.4, emit="#ff7a2e", glow=.12), T(0, 0.1, 0), dr)
        s.add(tube([(0.05, .2, 0), (.2, 1.0, 0), (.36, 1.75, 0), (.68, 1.95, 0)], 0.05, 8), plastic("#f7f2e6"), parent=dr)
        s.add(cyl(0.28, 0.07, 0.02), plastic("#ffe14d"), T(-0.42, 1.12, 0.1) @ R("z", 62), dr)
        # nobody is picking up
        ph = n.node(T(7.0, 0.75, -1.9) @ R("y", -30) @ R("z", 9))
        s.add(box(1.25, 0.6, 1.05, 0.18, 5), enamel("#c4201c"), T(0, 0.2, 0), ph)
        s.add(cyl(0.34, 0.1, 0.03), ceramic(), T(0, 0.52, 0.12), ph)
        self.hook = ph.node()
        s.add(tube(smooth_path([(-.72, .02, 0), (-.5, .2, 0), (.5, .2, 0), (.72, .02, 0)], 24), np.interp(np.linspace(0, 1, 24), [0, .14, .3, .7, .86, 1], [.2, .22, .11, .11, .22, .2]), 14), enamel("#a81815"), T(0, .66, -.2), self.hook)
        # something in the water
        self.fin = Nutcracker(s, T(), n, 0.5, base=False)
        self.ring = [s.add(torus(0.80 + .20 * i, 0.05 - .012 * i, 40, 8).at(S(1.2, .5, 1)), snow("#ffffff"), parent=n) for i in range(3)]
        # beach junk
        for x, z, c, a in ((-0.9, -2.6, "#f08a5d", 20), (3.6, -2.5, "#e4573d", 70)):
            pts = star(0.42, 0.17, 5)
            s.add(extrude(pts.buffer(0.07), 0.16, 0.07), mat(c, .8, bump=.03, kind=6, base2="#ffd1a1"), T(x, float(sand_y(np.array(x), np.array(z))) + .06, z) @ R("x", -76) @ R("z", a), n)
        cx, cz = 3.35, -6.5
        cy = float(sand_y(np.array(cx), np.array(cz)))
        sandm = mat("#dcb777", 0.9, base2="#c1965a", bump=0.03, kind=6, spec=.2)
        for dx, dz, r, h in ((0, 0, .62, 1.35), (-.72, .3, .42, .85), (.72, .3, .42, .85)):
            s.add(cyl(r, h, 0.05, r * .8), sandm, T(cx + dx, cy - .05, cz + dz), n)
            for i in range(7):
                s.add(box(.16, .18, .14, .02), sandm, T(cx + dx, cy - .02 + h, cz + dz) @ R("y", i * 360 / 7) @ T(0, .05, r * .7), n)
        s.add(cyl(.025, 1.0, 0, seg=6), wood(), T(cx, cy + 1.2, cz), n)
        s.add(extrude(Polygon([(0, 0), (.7, .2), (0, .42)]), .03, .01), paper(RED), T(cx, cy + 1.75, cz), n)
        # words: two in the sky, one in the sand, three on the way down
        w = L(27)
        self.caps = [Caption(s, w[:2], (1.75, 6.75, -5.4), 1.75, 11.6, "drop", parent=n, tilt=1.2, pole=2.4, string=cloth("#f3ead6"), **CARDBOARD),
                     Caption(s, w[2:3], (-5.75, 0.95, -1.7), 2.35, 5, "flip", parent=n, **CARDBOARD)]
        self.balls = []
        for i, (ch_, hit) in enumerate(w[3]["parts"]):
            r = 1.36
            nb = n.node()
            spin = nb.node()
            c = (("#e23b3b", "#ffd23e"), ("#1c9fb0", "#fff3d8"), ("#f0803c", "#ffffff"))[i]
            s.add(sphere(r, 56), mat(c[0], 0.28, base2=c[1], kind=10, d=(4, 0, 0, .5), coat=.8), R("x", 24) @ R("z", 18), spin)
            a = np.linspace(0, math.radians(47), 14)
            s.add(lathe(np.stack([r * 1.012 * np.sin(a[::-1]), r * 1.012 * np.cos(a[::-1])], 1), 48, wear=False), LETTER, R("x", 90), nb)
            s.add(font().solid(ch_, 1.75, 0.5, 0.04), enamel("#16305c"), T(0, -.62, r * .86), nb)
            self.balls.append((nb, spin, -2.45 + 2.9 * i, hit, r))
        s.panel((-3.6, 8.75, 0.8), (0.5, 1.5, -5.2), 3.0, 2.4, 11.0, "#fff0cf", n)
        s.panel((5.5, 8.7, -1.0), (1, 2, -5), 5, 3, 2.6, "#cfe8ff", n)
        s.panel((0, 8.9, -7.5), (0, 3, -9), 13, 1.5, 0.7, "#dff2ff", n)

    def play(self, s, b):
        t = twos(b)
        lap = math.sin(b * math.pi * 0.5)
        self.tide.m = T(0.06 * lap, 0.012 * lap, 0.10 * lap)
        for i, (c, m) in enumerate(self.clouds):
            c.m = m @ R("z", 2.4 * math.sin(t * 1.1 + i * 2))
        self.sun.m = T(-6.1, 9.0, -6.6) @ R("z", 5 * math.sin(t * math.pi / 2))
        toss = keys(t, (217.0, 0), (217.25, -0.5), (217.55, 1, lambda x: out(x, 2)), (218.4, 1), (219.0, 0))
        nod = 3 * math.sin(t * math.pi)
        a, c = self.guys
        a.pose(head=(8, 4 + nod, 5), arms=((20, 6), (24, -6 + 90 * smooth(ramp(t, 219.6, 219.9)) * (1 - ramp(t, 220.7, 221)))), at=a.place)
        c.pose(head=(-26 * ramp(t, 217.2, 217.5) * (1 - ramp(t, 218.6, 219)) + 8 * ramp(t, 218.6, 219), 2 + nod, -4), arms=((26, 4), (30 + 60 * max(0, toss), 10 + 105 * abs(toss))), at=c.place)
        # the towel flies, lands on 218, and swings
        bar = self.ks.m @ self.lever.m @ self.bar.m
        end = bar @ T(-0.05, WRAP, 0)
        u = ramp(t, 217.4, 218.0)
        go = np.array([2.55, 2.9, -3.8])
        p = mix(go, end[:3, 3], u) + (0, 2.3 * u * (1 - u), 0.4 * math.sin(u * math.pi))
        for q in self.towels:
            q.show = False
        after = t - 218.0
        if t < 217.4:
            i, m = 0, T(2.58, 2.55, -3.95) @ R("x", 78) @ S(.8)  # held up by one corner
        elif after < 0:
            i, m = (1 if u < .35 else 0 if u < .7 else 1), T(*p) @ R("y", -90 * (1 - u)) @ R("z", 25 * math.sin(u * 9))
        else:
            i = 2 if after < .1 else 3 if after < .2 else 4 if after < .36 else 5 if after < .6 else 6
            m = bar @ T(-0.05, 0, 0) @ R("x", 9 * math.exp(-1.6 * after) * math.sin(after * 8)) @ T(0, WRAP, 0)
        self.towels[i].show, self.towels[i].m = True, m
        self.lever.m = T(-1.15, 3.0, 0) @ R("z", 27 + (5 * math.exp(-4 * after) * math.sin(after * 18) if after > 0 else 0))
        for nb, spin, x, hit, r in self.balls:
            f = (b - (hit - 0.42)) / 0.42
            nb.show = f > 0
            y0 = float(sand_y(np.array(x), np.array(-1.75))) + r - 0.12
            if f < 1:
                y, q = y0 + 9.0 * (1 - f * f), 0
            else:
                d = b - hit
                h1 = 0.75 * max(0.0, 1 - ((d - .2) / .2) ** 2) if d < .4 else 0.2 * max(0.0, 1 - ((d - .5) / .1) ** 2)
                y, q = y0 + h1, 0.22 * math.exp(-22 * d) + .08 * math.exp(-22 * abs(d - .4))
            nb.m = T(x, y - q * r, -1.75) @ R("z", 26 * (1 - min(1, f)) + 5 * math.exp(-3 * max(0, b - hit)) * math.sin(9 * (b - hit))) @ S(1 + q * .6, 1 - q, 1 + q * .6)
        shake = 219.5 < t < 220.0 or 220.25 < t < 220.75
        self.hook.m = T(0, .10 * abs(math.sin(t * 40)), 0) @ R("z", 7 * math.sin(t * 47)) if shake else np.eye(4)
        # periscope
        x = keys(b, (218.2, -6.8), (218.9, -6.6, lambda v: v), (220.9, -5.5, lambda v: v))
        z = -8.3
        y = 0.35 - SEA * z
        self.fin.root.show = b > 218.2
        self.fin.pose(head=(18 * math.sin(t * 2.6), 0, 0), at=T(x, y - 2.95 - 2.2 * (1 - smooth(ramp(b, 218.2, 218.9))) + .06 * math.sin(b * 5), z) @ R("y", 34) @ S(0.5), look=(20, 0), spark=.12)
        for i, q in enumerate(self.ring):
            q.show, q.m = b > 218.2, T(x - .12 * i, y + 0.05, z) @ S(1 + .05 * math.sin(b * 7 + i))
        for c in self.caps:
            c.frame(b)
        k = smooth(ramp(b, 218.4, 219.2))
        return dict(pos=mix((0.9, 5.6, 18.6), (0, 5.7, 20.0), k), target=mix((0.7, 4.25, -4), (0, 4.2, -4), k), fov=25.5, focus=mix((0, 4, -4.3), (0, 3, -3.2), k), aperture=0.10)


# ---------------------------------------------------------------- 28


class NoExit(Door):
    """Now there's nowhere left to go: four doors, seen from above. Bricks, a friend, bricks, the same friend."""
    n, span = 28, (221.0, 225.0)
    whip_in, whip_out = 0.36, 0.27
    slices = 4
    look = dict(ev=0.35)
    OPEN = (221.5, 222.5, 223.5, 224.46)  # north, east, south, west
    TURN = (0, -90, 180, 90)
    HX, HZ = 4.5, 3.7

    def set(self, s, n):
        # stand the shoe box on end: the room's floor is the back of the box, and up is toward us
        rig = self.rig = n.node(T(0, 4.55, -9.6) @ R("x", 90) @ S(0.72))
        slate = paper("#232a38")
        s.add(box(30, 0.3, 26, 0.05), slate, T(0, -0.16, 0), rig)
        card, inner = paper("#c08f57"), paper("#cc9d66")

        def plan(d, w, h, im):
            ink = (34, 27, 28, 235)
            c = (w / 2, h / 2)
            for k in range(4):
                a = math.pi / 2 * k
                for i in range(5):
                    q0, q1 = w * (.205 + .042 * i), w * (.205 + .042 * i + .024)
                    d.line([(c[0] + q0 * math.cos(a), c[1] + q0 * math.sin(a)), (c[0] + q1 * math.cos(a), c[1] + q1 * math.sin(a))], fill=ink, width=int(w * .010))
                e = w * .435
                tip = (c[0] + e * math.cos(a), c[1] + e * math.sin(a))
                for da in (2.5, -2.5):
                    d.line([tip, (tip[0] + w * .04 * math.cos(a + da), tip[1] + w * .04 * math.sin(a + da))], fill=ink, width=int(w * .011))
            red = (188, 36, 30, 255)
            for q in range(3):
                g = w * (.175 + .006 * q)
                d.arc([c[0] - g, c[1] - g * .97, c[0] + g, c[1] + g * 1.02], 10 + 40 * q, 352 + 40 * q, fill=red, width=int(w * .011))
            d.multiline_text(c, "you are\nhere", font=pil_font(w * .085, HAND), fill=red, anchor="mm", align="center", spacing=0)
        g = np.random.default_rng(28)
        HX, HZ, hgt, op = self.HX, self.HZ, 2.7, 1.2
        im = art(2 * HX, 2 * HZ, plan, 100)
        sheet_ = s.printed(im, base="#cc9d66", rough=0.85)
        mk = lambda half: extrude(rect(-half - .12, 0, half + .12, hgt).difference(rect(-op, -.1, op, hgt + 1)), 0.24, 0.02)  # no wall above the doors: somebody's hat is taller than that
        walls = [mk(HX), mk(HZ)]
        leaf = box(2 * op - .06, hgt - .1, 0.16, 0.02)
        brick = box(0.74, 0.27, 0.36, 0.05)
        clay = mat("#b8472f", 0.85, base2="#7d3022", bump=0.03, kind=6, spec=.25)
        self.leaves, self.side = [], []
        hinges = (-1, -1, -1, 1)
        far = 2 * HX + 2.9
        for home in (0, -far, far):  # every room on this floor is the same room
            rm = rig.node(T(home, 0, 0))
            s.add(box(2 * HX, 0.1, 2 * HZ, 0.02), inner, T(0, 0.02, 0), rm)
            s.add(quad(2 * HX, 2 * HZ), sheet_, T(0, 0.075, 0) @ R("x", -90), rm)
            for i, a in enumerate(self.TURN):
                half, dist = (HX, HZ) if i % 2 == 0 else (HZ, HX)
                w = rm.node(R("y", a) @ T(0, 0, -dist - .12))
                s.add(walls[i % 2], card, parent=w)
                for d in (-1, 1):
                    s.add(flute(half + .12 - op), paper("#dcb680"), T(d * (half + .12 + op) / 2, hgt + .01, 0) @ R("x", -90) @ S(1, .78, 1), w)
                tape(s, w, 1.3, T(half - .7, hgt - .6 + .1 * (i % 2), .13) @ R("z", 84 + 6 * i), 0.55)
                hinge = hinges[i]
                lf = w.node(T(hinge * op, 0.03, 0.06))
                s.add(leaf, paper("#d6a86f"), T(-hinge * (op - .02), hgt / 2 - .03, 0), lf)
                s.add(sphere(0.18, 20), enamel(RED), T(-hinge * 2.05, 1.05, .2), lf)
                if home:
                    continue
                for zz, yy in ((.085, 0), (-.085, 180)):
                    scrawl(s, lf, "exit", 1.8, 1.0, T(-hinge * op, 1.45, zz) @ R("y", yy), base="#d6a86f", size=.95, color=(24, 104, 70, 255), ppc=110)
                self.side.append(w)
                self.leaves.append((lf, lf.m, hinge))
                if i == 0:  # bricked up
                    s.add(box(3.2, 2.65, 0.4, 0.02), mat("#b3aa9c", 0.95, bump=.03), T(0, 1.32, -.36), w)
                    ms, tint = [], []
                    for r_ in range(8):
                        for c in range(-2, 3):
                            ms.append(T(c * .78 + (.39 if r_ % 2 else 0) - .1, .17 + r_ * .325, -.24 + g.uniform(-.03, .05)) @ R("z", g.uniform(-1.6, 1.6)) @ R("y", g.uniform(-3, 3)))
                            tint.append([g.uniform(.75, 1.35)] * 3)
                    s.cloud(brick, clay, ms, w, np.array(tint))
        # the south door is only stacked, so it comes in with you
        self.fall = []
        for k in range(24):
            r_, c = k // 4, k % 4
            a = np.array([-.98 + .65 * c + (.2 if r_ % 2 else -.1), .16 + .36 * r_, HZ + .15])
            e = np.array([g.uniform(-1.3, 2.1), .22 + .3 * (k % 3 == 0) * (r_ < 4), HZ - .5 - 2.3 * g.random() ** 1.3])
            self.fall.append((a, e, g.uniform(-200, 200, 3), 0.05 * (5 - r_) + g.uniform(0, .08)))
        self.tumble = s.cloud(brick, clay, np.repeat(np.eye(4)[None], 24, 0), rig, np.array([[g.uniform(.75, 1.35)] * 3 for _ in range(24)]))
        # the builder left some over
        for x, z in ((-5.9, 3.1), (6.0, 3.0)):
            for j in range(9):
                s.add(brick, clay, T(x + g.uniform(-.6, .6), .25 + .3 * (j % 3), z + g.uniform(-.7, .7)) @ R("y", g.uniform(0, 180)), rig, tint=[g.uniform(.6, 1.1)] * 3)
        # a red carpet around the outside: this is how it gets to be behind every door
        cx, cz = HX + 1.45, HZ + 1.55
        run = [(cx, 0), (cx, -cz), (-cx, -cz), (-cx, 0)]
        d = [np.linalg.norm(np.subtract(b_, a_)) for a_, b_ in zip(run, run[1:])]
        self.run, self.dist = np.array(run, float), np.concatenate([[0], np.cumsum(d)])
        carpet = LineString(run).buffer(0.9, cap_style=2, join_style=2)
        s.add(extrude(carpet, 0.08, 0.02), felt("#7d1d2a"), T(0, .05, 0) @ R("x", -90) @ S(1, -1, 1), rig)
        self.nut = Nutcracker(s, T(), rig, 0.40, base=False)
        self.peg = Peg(s, T(), rig, scale=0.82)
        # words lie on a strip of cardboard in front
        s.add(box(24, 0.5, 3.3, 0.05), paper("#1a202c"), T(0, 1.7, 6.0), rig)
        s.add(flute(24), paper("#d9b27c"), T(0, 1.78, 4.38) @ R("x", -90) @ S(1, .8, 1), rig)
        w = L(28)
        flat = R("x", -90)
        self.caps = [Caption(s, w[:3], (0, 2.14, 6.25), 2.0, 13.7, "pop", leave=223.0, parent=rig, turn=flat, tilt=1.5, **CARDBOARD),
                     Caption(s, w[3:], (0, 2.14, 6.42), 2.35, 13.7, "pop", parent=rig, turn=flat, tilt=1.5, **CARDBOARD)]
        s.panel((-7.5, 13.0, -6.5), (0.6, 0, 0.4), 3.2, 3.2, 17.0, "#ffe3b8", rig)
        s.panel((10, 11, 6), (0, 0, 0), 6, 6, 4.0, "#86a9ff", rig)

    def play(self, s, b):
        t = twos(b)
        for i, (lf, m, hinge) in enumerate(self.leaves):
            a = 108 * back(ramp(b, self.OPEN[i] - .16, self.OPEN[i] + .10), 2.2)
            if i == 1:
                a *= 1 - smooth(ramp(b, 223.1, 223.3))
            lf.m = m @ R("y", hinge * a)
        # it: along the corridor, in the east at 222.5, around the back, in the west at 224.5
        wave = 150 + 24 * math.sin(t * TAU * 1.7)
        enter = lambda side, d, pop: self.side[side].m @ T(-.12 * d, 0, -1.4 + 3.1 * pop) @ R("y", -42 * d) @ R("x", -18 * pop)
        if b < 222.36:
            at = T(self.run[0][0], 0.1, -9.5 * (1 - ramp(b, 221.6, 222.3))) @ R("x", 14)
            show, bob, wave = b > 221.6, 0.35 * abs(math.sin(b * 14)), 20
        elif b < 223.2:
            pop = back(ramp(b, 222.40, 222.66), 1.8) * (1 - smooth(ramp(b, 223.0, 223.2)))
            at, show, bob = enter(1, -1, pop), True, 0
        elif b < 224.2:
            u = smooth(ramp(b, 223.2, 224.2)) * self.dist[-1]
            p = np.array([np.interp(u, self.dist, self.run[:, k]) for k in (0, 1)])
            e = np.array([np.interp(min(u + .3, self.dist[-1]), self.dist, self.run[:, k]) for k in (0, 1)]) - p
            at = T(p[0], 0.1, p[1]) @ R("y", math.degrees(math.atan2(e[0], e[1] + 1e-9))) @ R("x", 14)
            show, bob, wave = True, 0.35 * abs(math.sin(b * 14)), 20
        else:
            at, show, bob = enter(3, 1, back(ramp(b, 224.34, 224.54), 1.8)), True, 0
        self.nut.root.show = show
        left = b > 223.2
        arms = ((6, 0), (wave, 8)) if left else ((wave, 8), (6, 0))
        self.nut.pose(jaw=.15 + .3 * abs(math.sin(t * 6)), head=(8 * math.sin(t * 5), -12, 6 * math.sin(t * 5)), arms=arms, at=at @ S(0.40), hop=bob, spark=.15)
        ms = []
        for a, e, w, late in self.fall:
            u = ramp(b, 223.42 + late, 223.8 + late)
            y = a[1] + (e[1] - a[1]) * u * u + .5 * u * (1 - u)
            ms.append(T(a[0] + (e[0] - a[0]) * u, y, a[2] + (e[2] - a[2]) * out(u, 1.5)) @ R("y", w[0] * u) @ R("x", w[1] * u * (1 - u)) @ R("z", w[2] * .1 * u * (1 - u)))
        self.tumble.m = np.array(ms)
        # you: run, yank, recoil
        stops = ((221.0, 0.0, 0.35, 0), (221.38, 1.95, -1.7, 200), (222.38, 2.1, 2.3, 110), (223.38, -1.95, 2.1, 20), (224.34, -2.5, 2.45, 230))
        x, z, face = stops[0][1:]
        go = 0.0
        for q0, q1 in zip(stops, stops[1:]):
            u = ramp(t, max(q0[0] + .52, q1[0] - .46) if q0[0] > 221.0 else 221.1, q1[0])
            if u > 0:
                go = math.sin(u * math.pi)
                x, z = mix(q0[1], q1[1], smooth(u)), mix(q0[2], q1[2], smooth(u))
                dirn = math.degrees(math.atan2(q1[1] - q0[1], q1[2] - q0[2]))
                face = dirn if 0.05 < u < 0.92 else q1[3]
        shock = max((math.exp(-3.2 * (t - o - .06)) if t > o + .06 else 0) for o in self.OPEN)
        since = min((t - o for o in self.OPEN if t >= o), default=9)
        sad = smooth(ramp(since, .22, .4)) if since < 1 else 0
        face = mix(face, 0, sad) if abs(face) <= 180 else mix(face, 360, sad)
        hx, hz = x + 0.0, z
        hx -= 0.55 * shock * math.copysign(1, x) if abs(x) > .2 else 0
        hz -= 0.35 * shock * math.copysign(1, z)
        lean = R("x", -27) @ R("y", face) @ R("x", 16 * go)
        self.peg.pose(head=(0, -24 + 10 * sad, 10 * sad * math.sin(t * 9)), arms=((25 + 85 * shock, 35 + 40 * go), (25 + 85 * shock, 60 - 90 * go * math.sin(t * 30))),
                      hop=0.35 * abs(math.sin(t * 13)) * (go > .05) + .5 * shock, squash=-.1 * shock, at=T(hx, 0.08, hz) @ lean @ S(0.82))
        for c in self.caps:
            c.frame(b)
        push = smooth(ramp(b, 221.2, 224.4))
        bump = sum(0.10 * math.exp(-6 * (b - o)) * math.sin((b - o) * 34) for o in self.OPEN if b > o)
        P = lambda *v: (self.rig.m @ np.array([*v, 1.0]))[:3]
        return dict(pos=P(0.0, 13.6 - .7 * push, 7.6 - .3 * push) + (0, bump, 0), target=P(0, 0, 0.75) + (0, bump, 0), fov=45, roll=1.2 * math.sin(b * .9), focus=P(0, 1.9, 0.5), aperture=0.05)


# ---------------------------------------------------------------- 29


def bow(s, parent, m, k=1.0, c=RED):
    """A tied ribbon facing +z."""
    n = parent.node(m @ S(k))
    b = cloth(c, coat=0.35, coat_rough=0.3)
    for sx in (-1, 1):
        p = [(0, 0, 0), (sx * .32, .26, .05), (sx * .72, .30, .02), (sx * .78, -.02, 0), (sx * .4, -.12, .05), (0, 0, 0)]
        s.add(tube(smooth_path(p, 40), 0.15, 12, flat=0.22, twist=0), b, parent=n)
        s.add(tube(smooth_path([(0, 0, 0), (sx * .2, -.35, .05), (sx * .28, -.75, -.02), (sx * .42, -1.1, .04)], 24), 0.13, 12, flat=0.2), b, parent=n)
    s.add(sphere(0.17, 20, 1, 1, .8), b, T(0, 0, .06), n)
    return n


@functools.lru_cache(None)
def crown(r=0.80, n=9):
    """The paper hat out of a cracker."""
    def f(U, V):
        a = U * TAU
        q = np.abs((U * n) % 1 - .5) * 2
        rr = r * (1 + .05 * V) * (1 + .035 * np.sin(6 * a))
        return rr * np.cos(a), V * (0.34 + 0.36 * q), rr * np.sin(a)
    return sheet(f, n * 16 + 1, 6)


class Fuse(Door):
    """Too late now, we lit the fuse: the fourth candle on the wreath is not a candle."""
    n, span = 29, (225.0, 231.6)
    whip_out = 0.42
    slices = 2
    look = dict(ev=0.1)

    def set(self, s, n):
        wall = "#2c1a33"
        carton(s, n, paper(wall), felt("#5b1420"), sides=paint("#1b4149", wear=.8, under=CARD, coat=0, rough=.75), top=paper("#8a6238"))
        tape(s, n, 2.2, T(-7.3, 8.3, -9.9) @ R("z", 45))
        tape(s, n, 2.2, T(7.4, 8.4, -9.9) @ R("z", -40))
        scrawl(s, n, "Dec 29", 4.0, 1.6, T(7.96, 7.0, -3.9) @ R("y", -90), size=.7)
        # bunting that says what this was going to be
        path = smooth_path([(-6.9, 8.3, -9.3), (-3.4, 7.45, -9.1), (0, 7.2, -9.0), (3.4, 7.45, -9.1), (6.9, 8.3, -9.3)], 120)
        s.add(tube(path, 0.03, 6), cloth(CREAM), parent=n)
        text = "CAROL NIGHT"
        for i, ch in enumerate(text):
            if ch == " ":
                continue
            p = path[int((i + 1.0) / (len(text) + 1) * 119)]
            f = n.node(T(*p) @ R("z", -5 + 10 * (i % 2)))
            s.add(extrude(Polygon([(-.5, 0), (.5, 0), (.5, -1.05), (0, -1.35), (-.5, -1.05)]), 0.05, 0.01), paper((RED, "#e3a93a", "#2f6b52", "#d9c7a0")[i % 4]), parent=f)
            s.add(font().solid(ch, 0.78, 0.05, 0.01), paper("#fff6e2" if i % 4 != 3 else "#5b1420"), T(0, -.85, .05), f)
        # paper stars with a light inside
        self.stars = []
        for x, y, z, k in ((-5.7, 6.0, -8.2, 1.0), (5.9, 6.3, -8.6, .85)):
            nb = n.node(T(x, 9, z))
            s.add(cyl(.02, 9 - y, 0, seg=6), cloth(CREAM), T(0, y - 9, 0), nb)
            for a in (0, 22.5):
                s.add(extrude(star(1.15 * k, .5 * k, 8), .32 - .008 * a, .12), mat("#f6d9a4", .8, emit="#ffb055", glow=.55), T(0, y - 9, 0) @ R("z", a), nb)
            self.stars.append((nb, T(x, 9, z)))
        # an extinguisher, giftwrapped, out of reach
        ex = n.node(T(-1.78, 4.9, -9.6) @ R("z", 5))
        s.add(capsule(.42, 1.7), enamel("#c4201c"), T(0, -.6, 0), ex)
        s.add(cyl(.14, .3, .03), iron(), T(0, 1.05, 0), ex)
        s.add(tube(smooth_path([(0, 1.25, 0), (.45, 1.2, .1), (.6, .6, .1), (.52, .1, .15)], 20), .06, 8), iron(), parent=ex)
        bow(s, ex, T(0, .75, .42), .55, "#e3a93a")
        # wreath on a slab of wood
        self.w = n.node(T(0, 0, -4.9))
        s.add(cyl(5.3, .55, .14, seg=96), wood("#9a6a3e", "#5d3a1e", rough=.6), T(0, 0, 0) @ S(1, 1, .72), self.w)
        g = np.random.default_rng(29)
        ex_, ez, Rw, rw = 1.28, .84, 3.25, .55
        ms, tint = [], []
        for i in range(880):
            a, f = g.uniform(0, TAU), g.uniform(-.5, math.pi + .5)
            c = np.array([math.cos(a) * ex_, 0, math.sin(a) * ez])
            o = np.array([math.cos(a), 0, math.sin(a)])
            tan = np.array([-math.sin(a) * ex_, 0, math.cos(a) * ez])
            nrm = o * math.cos(f) + np.array([0, math.sin(f), 0])
            p = c * Rw + nrm * rw * g.uniform(.3, .9) + (0, .95, 0)
            d = tan * .8 + nrm * g.uniform(.25, .7) + g.normal(size=3) * .18
            ms.append(along(p, p + d) @ S(g.uniform(.42, .62)))
            v = g.uniform(.65, 1.25)
            tint.append((v, v, v * .9))
        s.cloud(needle_branch(2.0, 260, 1), mat("#235c38", .55, spec=.4), ms, self.w, np.array(tint))
        s.add(torus(Rw, .5, 72).at(S(ex_, 1, ez)), mat("#0d1f14", .9), T(0, .9, 0), self.w)
        for i in range(44):  # berries, nuts, ornaments
            a = TAU * i / 44 + g.uniform(-.06, .06)
            p = np.array([math.cos(a) * ex_ * (Rw + g.uniform(-.2, .55)), 1.60 + g.uniform(-.1, .12), math.sin(a) * ez * (Rw + g.uniform(-.1, .5))])
            k = i % 5
            if k in (0, 3):
                s.add(sphere(.27, 24), (enamel("#c4201c"), foil())[k // 3], T(*p), self.w)
            elif k == 1:
                s.add(walnut(i % 5), NUT, T(*p) @ R("x", 70 * i) @ S(.55), self.w)
            elif k == 2:
                for q in range(4):
                    s.add(sphere(.11, 14), enamel("#d8262a"), T(*(p + g.uniform(-.16, .16, 3))), self.w)
            else:
                s.add(cyl(.42, .09, .03), mat("#e08a24", .5, base2="#f2c26a", kind=6, wrap=.4, coat=.4), T(*p) @ R("x", 62) @ R("z", 20 * i), self.w)
        # three candles, burned down one Sunday at a time
        self.flames = []
        where = [(-3.75, 1.55, 1.7), (-2.0, -2.35, 2.5), (1.75, -2.45, 3.3)]
        for i, (x, z, h) in enumerate(where):
            s.add(cyl(.72, .16, .05), brass(), T(x, 1.3, z), self.w)
            c, fl, lamp = candle(s, h, .5, T(x, 1.4, z), self.w, "#f1e2c0", 2.4)
            bow(s, c, T(0, .5, .52), .8)
            for q in range(3):
                a = 1.2 + 1.9 * q + i
                s.add(capsule(.075, h * (.25 + .12 * q), 10), wax("#f1e2c0"), T(.49 * math.cos(a), h * (.72 - .13 * q), .49 * math.sin(a)), c)
            self.flames.append((fl, fl.m, lamp))
        # and the fourth
        sx, sz, sh = 3.55, 1.6, 3.15
        self.stick = self.w.node(T(sx, 1.4, sz))
        s.add(cyl(.72, .16, .05), brass(), T(0, -.1, 0), self.stick)

        def wrap(d, w, h, im):
            d.rectangle([0, 0, w, h], fill=(190, 28, 24, 255))
            for y in (.03, .97):
                d.rectangle([0, h * y - h * .012, w, h * y + h * .012], fill=(140, 16, 16, 255))
            d.rectangle([0, h * .20, w, h * .56], fill=(246, 234, 208, 255))
            for y in (.225, .535):
                d.line([(0, h * y), (w, h * y)], fill=(30, 22, 24, 255), width=int(h * .012))
            f = pil_font(h * .205, "Caprasimo-Regular.ttf")
            for x in (0, .5, 1):
                d.text((w * x, h * .38), "TNT", font=f, fill=(30, 22, 24, 255), anchor="mm")
        r_ = .66
        skin = sheet(lambda U, V: (r_ * np.sin(U * TAU), sh * (1 - V), r_ * np.cos(U * TAU)), 64, 4)
        skin.n = np.stack([skin.v[:, 0] / r_, 0 * skin.v[:, 0], skin.v[:, 2] / r_], 1).astype(np.float32)
        s.add(skin, s.printed(art(TAU * r_, sh, wrap, 110), base="#be1c18", rough=.55, coat=.25), R("y", 171), self.stick)
        s.add(lathe(fillet([(0, 0), (r_, 0), (r_, .05), (.1, .09), (0, .02)], .03, 3), 40), paper("#d9b98a"), T(0, sh - .03, 0), self.stick)
        bow(s, self.stick, T(0, .46, .72), .92)
        # the fuse: a cord of short pieces, burned ones shrivel
        top = np.array([sx, 1.4 + sh, sz - 4.9])
        self.free = np.array([5.05, 5.35, -2.75])
        pts = [self.free, (4.85, 5.95, -2.85), (4.2, 6.55, -3.0), (3.1, 6.75, -3.1), (2.2, 6.2, -3.0), (2.1, 5.35, -2.75), (2.85, 5.0, -2.55), (3.55, 5.45, -2.75), (3.6, 5.75, -3.1), top + (.02, .5, 0), top + (0, -.1, 0)]
        self.path = smooth_path(pts, 131)
        seg = capsule(0.085, 1.0, 10)
        self.cord0 = np.array([along(a, b_) @ S(1, 1.25 * np.linalg.norm(b_ - a), 1) for a, b_ in zip(self.path, self.path[1:])])
        self.cord = s.cloud(seg, mat("#e6d3a6", .9, bump=.02, kind=9), self.cord0, n, np.ones((130, 3)))
        self.tip = n.node()
        s.add(sphere(.13, 14), glow("#fff2cc", 110, camera_only=True), parent=self.tip)
        self.rays = s.cloud(capsule(.016, 1.0, 5), glow("#ffcf7a", 75, camera_only=True), np.repeat(np.eye(4)[None], 80, 0), self.tip)
        self.lamp = s.bulb((0, 0, .1), 4.0, "#ffd08a", .12, self.tip, hidden=True)
        self.puffs = [s.add(pompom(.27, 2200, 9 + i), felt("#b9b3ad"), parent=n) for i in range(6)]
        # the choir
        s.add(box(9.5, 1.0, 2.2, .06), paper("#b78a56"), T(0, .5, -9.0), n)
        self.choir = []
        for i, (x, y, z, a, c, hat, k) in enumerate(((-5.95, .2, -3.0, 52, "#3b6ea5", "#e3a93a", 1.02), (-3.6, 1.0, -8.75, 14, "#c9586f", "#2f8f74", 1.0), (0.0, 1.0, -9.0, 4, "#4f8a5b", "#d6437c", .9), (3.55, 1.0, -8.8, -10, "#7a5aa6", "#f2c022", 1.0),
                                                     (6.15, .65, -3.85, -52, AMBER, "#c4201c", 1.02))):
            p = Peg(s, T(x, y, z) @ R("y", a), n, body=c, beanie=i == 4, scale=k)
            s.add(crown(), mat(hat, .8, bump=.006, kind=3, wrap=.3), T(0, 1.12 if i < 4 else 1.18, -.04) @ R("x", -9) @ R("z", 6 - 4 * i) @ S(1.0 if i < 4 else 1.09), p.head)
            if i < 4:  # hair
                s.add(sphere(.76, 32, 1, .62, 1), felt(("#5b3420", "#e0b252", "#241a18", "#a8512a")[i]), T(0, .98, -.07) @ R("x", -10), p.head)
            o = s.add(sphere(.15, 18, 1, 1.2, .16), mat("#5a1414", .8), T(0, .36, .67), p.head)
            if i < 4:
                bk = p.body.node(T(0, 1.18, 1.28) @ R("x", -34))
                s.add(join(box(.62, .86, .06, .02).at(T(-.32, 0, 0) @ R("y", 14)), box(.62, .86, .06, .02).at(T(.32, 0, 0) @ R("y", -14))), paper("#f4ecd8"), parent=bk)
            self.choir.append((p, o))
        s.add(cyl(1.25, .65, .06), wood(), T(6.15, 0, -3.85), n)
        self.choir[4][0]
        self.match = n.node()
        s.add(box(.11, 1.7, .11, .02), wood("#e8c795", "#b98f58", axis=1), T(0, .85, 0), self.match)
        s.add(sphere(.13, 16, 1, 1.3, 1), mat("#2a1512", .9), T(0, 1.72, 0), self.match)
        self.mfl = self.match.node(T(0, 1.72, 0))
        a = np.linspace(0, 1, 16)
        s.add(lathe(np.stack([.13 * np.sin(np.pi * a ** .62) * (1 - .35 * a), .62 * a], 1), 18, 180, wear=False), glow("#ffb04e", 26, camera_only=True), parent=self.mfl)
        self.mlamp = s.bulb((0, .3, 0), 1.0, "#ff9d4f", .12, self.mfl, hidden=True)
        s.panel((-6.5, 8.6, 1.2), (0, 2.5, -5), 4, 3, 2.1, "#ffd2a6", n)
        s.panel((6.8, 8.7, -1.5), (1, 2.5, -7), 3.5, 3, 3.2, "#8fa6ff", n)
        w = L(29)
        self.caps = [Caption(s, w[:3], (0, 0, -0.75), 2.1, 13.8, "flip", leave=226.5, parent=n, **CARDBOARD),
                     Caption(s, w[3:], (0, 0, -0.75), 2.1, 13.8, "flip", parent=n, **CARDBOARD)]

    def play(self, s, b):
        t = twos(b)
        h = min(t, 228.0)  # on "fuse" nobody moves
        for i, (fl, m, lamp) in enumerate(self.flames):
            q = flicker(b, i * .37)
            fl.m = m @ R("z", 4 * math.sin(b * 5 + i * 2)) @ S(1, q, 1)
            lamp.power = 2.4 * q
        for i, (nb, m) in enumerate(self.stars):
            nb.m = m @ R("y", 14 * math.sin(h * .8 + i)) @ R("z", 1.5 * math.sin(h * 1.1 + i))
        # singing, until they see it: left, then the back row one by one
        notice = (227.3, 227.55, 227.75, 227.95)
        aim = (62, 34, 44, 24)
        for i, (p, o) in enumerate(self.choir[:4]):
            k = back(ramp(h, notice[i] - .12, notice[i] + .08), 1.6)
            sway = 7 * math.sin(h * math.pi / 1.0 + (0 if i % 2 else math.pi)) * (1 - ramp(h, notice[i] - .1, notice[i]))
            sing = abs(math.sin(h * math.pi)) if h < notice[i] else 0
            p.pose(head=(aim[i] * (.35 if i == 0 else .8) * k, -9 * (1 - k) + (-8 if i == 0 else 2) * k, .5 * sway), arms=((4 + 50 * k, 62 - 18 * k), (4 + 50 * k, 62 - 18 * k)), lean=sway * .55,
                   hop=.35 * k * math.exp(-9 * max(0, h - notice[i])), at=p.place)
            o.m = T(0, .36, .675) @ R("x", 24) @ S(.5 + .6 * sing + .35 * k, max(.12, 1.15 * sing if k <= 0 else .75), 1)
            for e, x in zip(p.eyes, (-.23, .23)):
                e.m = T(x, .66 + .03 * k, .715) @ S(1 + .55 * k)
        me, o = self.choir[4]
        low = smooth(ramp(t, 225.5, 226.92))
        away = back(ramp(t, 227.15, 227.45), 1.5)
        doubt = smooth(ramp(h, 227.8, 228.0))
        reach = 118 - 24 * low + 22 * away
        me.pose(head=(-4 + 10 * away - 14 * doubt, -12 + 6 * low - 4 * away, 5 * away), arms=((14 + 60 * away * (1 - doubt), 30 + 40 * away), (6 + 40 * away, reach)), at=me.place)
        o.m = T(0, .36, .675) @ R("x", 24) @ S(.7, .15 + .75 * doubt, 1)
        for e, x in zip(me.eyes, (-.23, .23)):
            e.m = T(x, .66, .715) @ S(1 + .4 * doubt)
        # match: its head follows a path down to the free end of the fuse
        head = mix(mix((4.4, 6.9, -2.2), self.free + (.02, -.05, .05), low), (6.9, 5.9, -2.3), away)
        hand = (me.root.m @ me.body.m @ me.arms[1].m @ np.array([0, -1.25, 0, 1]))[:3]
        self.match.m = along(hand, head) @ T(0, np.linalg.norm(head - hand) - 1.78, 0)
        lit = 1 - ramp(t, 227.25, 227.4)
        self.mfl.show = lit > 0
        self.mfl.m = T(0, 1.72, 0) @ np.block([[np.linalg.inv(self.match.m[:3, :3]), np.zeros((3, 1))], [np.zeros((1, 3)), 1]]) @ S(max(.01, lit) * flicker(b, .8))
        self.mlamp.power = 1.0 * lit
        # the spark
        u = keys(b, (227.0, 0.0, lambda v: v), (231.05, 1.0, lambda v: .75 * v + .25 * v * v))  # it burns for as long as she holds the word
        on = 227.0 <= b < 231.08
        i = min(129, int(u * 130))
        tint = np.ones((130, 3))
        m = self.cord0.copy()
        if b >= 227:
            tint[:i] = .05
            m[:i] = m[:i] @ S(.42, 1, .42)
        self.cord.m, self.cord.tint = m, tint
        self.tip.show = on
        f = u * 129.99
        at = self.path[int(f)] + (self.path[int(f) + 1] - self.path[int(f)]) * (f % 1)
        self.tip.m = T(*at)
        g = np.random.default_rng(int(b * 24))
        d = g.normal(size=(80, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        rr = .12 + .85 * g.random(80) ** 1.6
        burst = 1 + .9 * math.exp(-5 * max(0, b - 227))
        self.rays.m = np.array([along(q * a * .75 * burst, q * (a + 1)) @ S(1, l, 1) for q, a, l in zip(d, rr, g.uniform(.08, .30, 80))])
        self.lamp.power = 3.6 * (.85 + .3 * g.random()) * burst
        for i, p in enumerate(self.puffs):  # cotton-ball smoke
            age = (b - 227.15 - i * .667)
            born = np.interp(227.15 + i * .667, (227.0, 231.05), (0, 1))
            p.show = 0 < age < 1.5 or (i == 5 and 0 < age)
            q = self.path[int(born * 129)]
            p.m = T(q[0] + .3 * math.sin(i * 2.2 + age * 2), q[1] + .35 + 1.15 * age, q[2] - .1) @ R("y", 60 * i + 40 * age) @ S(max(.01, min(1, age * 4) * (1.15 - .6 * max(0, age - .4)) * (1 if age < 1.5 else 0)))
        for c in self.caps:
            c.frame(b)
        z = smooth(ramp(b, 226.4, 227.1))
        z2 = smooth(ramp(b, 227.9, 231.2))
        pos = mix(mix((-1.0, 5.9, 20.2), (.5, 5.7, 18.9), z), (1.0, 5.4, 18.2), z2)
        return dict(pos=pos, target=mix(mix((-.1, 4.1, -4), (.35, 4.05, -4), z), (.55, 3.72, -4), z2), fov=25.5, focus=(0, 3.4, -3.3), aperture=.11)


# ---------------------------------------------------------------- 30


@functools.lru_cache(None)
def quaver():
    head = Polygon([(.19 * math.cos(a) * 1.15, .15 * math.sin(a) + .05 * math.cos(a)) for a in np.linspace(0, TAU, 24)])
    return extrude(unary_union([head, rect(.15, 0, .21, .85), Polygon([(.15, .85), (.21, .85), (.48, .48), (.44, .30), (.38, .48), (.15, .66)])]), .09, .03)


class Orthogonal(Door):
    """Orthogonality thesis blues: a duo in a very small club, each with his own idea of down. Six syllables, fifteen degrees each."""
    n, span = 30, (231.6, 238.3)
    look = dict(ev=0.15, saturation=1.25)
    slices = 2
    extra = 1.5
    HITS = (232.5, 233.0, 233.5, 234.0, 234.25, 234.5)

    def set(self, s, n):
        boards = lambda ax: wood("#3c3350", "#1a1730", axis=ax, rough=.36, coat=.5)
        velvet = felt("#14285e")
        carton(s, n, paper(CARD), boards(0), top=paper("#8a6238"), sides=paper("#8a6238"))
        s.fog, s.fog_g = (.0050, .0062, .0085), .45
        s.add(sheet(lambda U, V: (-7.95 + 15.9 * U, 8.75 - 8.75 * V, -9.55 + .26 * np.sin(U * 92 + .7 * np.sin(V * 3)) * (.6 + .4 * V)), 420, 16), velvet, parent=n)
        s.add(cyl(.09, 15.9, .02, seg=16), brass(), T(7.95, 8.7, -9.35) @ R("z", 90), n)
        for it in self.leaf.items[-2:]:  # the hinge tape would cover the words on the wall
            it.show = False
        scrawl(s, n, "Dec 30", 4.0, 1.6, T(7.95, 1.9, -3.7) @ R("y", -90), base="#8a6238", size=.7)
        # `wall` is a second world: its floor is our left-hand wall, and its up is our right
        wall = self.wall = n.node(T(-W / 2, H / 2, 0) @ R("z", -90))
        s.add(box(H, .12, 9.9, .02), boards(0), T(0, .02, -4.97), wall)
        for w_, x0, x1 in ((n, -7.8, 7.8), (wall, -4.4, 4.4)):  # plank gaps, footlights
            for z in np.arange(-9.0, -.5, 1.25):
                s.add(box(x1 - x0, .02, .04, .005), mat("#0b0a14", .9), T((x0 + x1) / 2, .085 if w_ is wall else .005, z), w_)
        # a rug each
        for w_, x, z, k in ((n, 3.6, -5.2, 1.25), (wall, .1, -4.7, .92)):
            for q, c in ((3.0, "#5e1f3f"), (2.6, "#c78a35"), (2.45, "#5e1f3f"), (1.3, "#c78a35"), (1.15, "#27376f")):
                s.add(cyl(q, .06 + .012 * (3 - q), .02, seg=64), felt(c), T(x, .08, z) @ S(k, 1, k * .8), w_)

        def pendant(w_, x, z, ceiling, drop, power, c="#ffd3a0"):
            y = ceiling - drop
            lp = w_.node(T(x, y, z))
            s.add(cyl(.035, drop, 0, seg=8), plastic("#0d0d12"), parent=lp)
            s.add(lathe(np.array([(1.02, -.62), (.86, -.30), (.42, -.02), (.12, .10), (0, .12)]), 48, wear=False), enamel("#17457a"), parent=lp)
            s.add(lathe(np.array([(0, .06), (.38, -.06), (.82, -.33), (.98, -.62)])[::-1] * (1, 1), 48, wear=False), mat("#f2ead8", .6, emit=c, glow=1.6), T(0, -.02, 0), lp)
            s.add(torus(1.02, .035, 48), brass(), T(0, -.62, 0), lp)
            s.add(sphere(.26, 20), glow("#fff0cf", 22, camera_only=True), T(0, -.36, 0), lp)
            return s.bulb((0, -.45, 0), power, c, .22, lp, hidden=True, spot=(24, 50), aim=(0, -1, 0)), lp

        self.lampA, self.pa = pendant(n, 2.0, -4.9, 9.0, 1.15, 16.0)
        self.lampB, self.pb = pendant(wall, -.55, -4.7, 16.0, 7.9, 24.0)

        def table(w_, x, z, k=1.0, drinks=2, lean=0):
            tb = w_.node(T(x, .08, z) @ S(k))
            s.add(join(cyl(.72, .12, .04), cyl(.10, 1.75, .02), cyl(1.25, .12, .05).at(T(0, 1.72, 0))), wood("#6b3b2a", "#331a14", coat=.6), parent=tb)
            for i in range(drinks):
                g_ = tb.node(T(.62 * math.cos(2.4 * i + .5), 1.84, .62 * math.sin(2.4 * i + .5) + .1))
                s.add(lathe(np.array([(0, 0), (.27, .02), (.04, .06), (.035, .55), (.40, .98), (.38, .98), (.03, .60), (0, .59)]), 28), glass("#eaf4ff"), parent=g_)
                s.add(lathe(np.array([(0, .60), (.29, .88), (0, .88)]), 28), mat(("#e0355a", "#f0a12e")[i % 2], .1, coat=1, emit=("#e0355a", "#f0a12e")[i % 2], glow=.35), parent=g_)
                s.add(sphere(.08, 12), mat("#5f8f3a", .4, coat=.5), T(.08, .93, .02), g_)
            v = tb.node(T(-.2, 1.84, -.35))
            s.add(cyl(.24, .5, .04, .2, seg=28), glass("#7fc4ff"), parent=v)
            s.add(sphere(.13, 14, 1, 1.5, 1), glow("#ffb65c", 16, camera_only=True), T(0, .26, 0), v)
            return tb
        table(n, -3.3, -7.6, .92)
        table(wall, -3.15, -6.7, .86)
        table(wall, 2.35, -7.5, .8, 1)
        for w_, x, z, a in ((n, -5.0, -7.9, 60), (wall, -3.5, -8.6, 10)):  # chairs
            c = w_.node(T(x, .08, z) @ R("y", a) @ S(.85))
            s.add(join(cyl(.62, .14, .05).at(T(0, 1.0, 0)), *[tube([(.45 * a_, 0, .45 * b_), (.38 * a_, 1.05, .38 * b_)], .05, 8) for a_ in (-1, 1) for b_ in (-1, 1)],
                       tube(smooth_path([(-.5, 1.0, -.4), (-.46, 2.1, -.6), (0, 2.45, -.66), (.46, 2.1, -.6), (.5, 1.0, -.4)], 30), .055, 8)), wood("#7a4630", "#3c2018", coat=.5), parent=c)
        # upright piano, and you
        pn = self.piano = n.node(T(5.75, .08, -5.3) @ R("y", -104))
        lac = enamel("#7c1f2c")
        s.add(box(4.5, 3.9, 1.25, .08), lac, T(0, 1.95, 0), pn)
        s.add(box(4.75, .18, 1.5, .06), lac, T(0, 3.95, 0), pn)
        s.add(box(4.5, .30, 1.15, .06), lac, T(0, 1.72, 1.1), pn)
        for x in (-2.12, 2.12):
            s.add(box(.24, 1.6, .24, .06), lac, T(x, .8, 1.5), pn)
            s.add(box(.24, .62, 1.1, .06), lac, T(x, 2.05, 1.1), pn)
        s.add(box(3.7, 1.35, .05, .02), mat("#4c1019", .3, coat=1), T(0, 2.95, .64), pn)
        self.keys_ = []
        for i in range(22):
            self.keys_.append((s.add(box(.17, .12, .85, .025, 2), ceramic("#f6f1e4"), T(-1.89 + .18 * i, 1.94, 1.22), pn), T(-1.89 + .18 * i, 1.94, 1.22)))
            if i % 7 not in (2, 6):
                s.add(box(.10, .12, .5, .02, 2), enamel("#121015"), T(-1.80 + .18 * i, 2.03, 1.02), pn)
        s.print(art(1.5, 1.05, lambda d, w, h, im: [d.line([(w * .06, h * (.18 + .1 * j + .42 * k)), (w * .94, h * (.18 + .1 * j + .42 * k))], fill=(40, 40, 60, 255), width=3) for j in range(4) for k in range(2)]
                    + [d.ellipse([w * (.1 + .11 * i), h * (.2 + .42 * (i % 2) + .05 * (i % 4)), w * (.1 + .11 * i) + 26, h * (.2 + .42 * (i % 2) + .05 * (i % 4)) + 20], fill=(20, 20, 40, 255)) for i in range(8)], 130), 1.5, 1.05, T(0, 2.95, .74) @ R("x", -8), pn, base="#f6efdc")
        gl = pn.node(T(1.45, 4.04, .1))
        s.add(lathe(fillet([(0, 0), (.27, 0), (.31, .62), (.27, .62), (.24, .07), (0, .07)], .02, 3), 28), glass(), parent=gl)
        s.add(cyl(.24, .3, .01, .26), mat("#d98a2b", .1, coat=1, emit="#d98a2b", glow=.25), T(0, .07, 0), gl)
        st = pn.node(T(0, 0, 2.75))
        s.add(join(cyl(.75, .22, .07).at(T(0, .82, 0)), cyl(.12, .85, .02), cyl(.55, .1, .04)), wood("#6b3b2a", "#331a14", coat=.5), parent=st)
        self.peg = Peg(s, T(0, 1.04, 2.75) @ R("y", 180), pn, scale=.92)
        # the double bass, and it
        self.nut = Nutcracker(s, T(-.62, .14, -5.0) @ R("y", 10), wall, .52, base=False)
        self.bass = wall.node(T(1.05, .14, -4.05))
        half = [(0, .55), (.62, .60), (.98, .95), (.98, 1.45), (.62, 1.85), (.60, 2.1), (.82, 2.5), (.70, 2.95), (.30, 3.12), (0, 3.2)]
        body = blob(half + [(-x, y) for x, y in half[::-1][1:-1]], 10)
        amber = mat("#b5601f", .24, base2="#6e2f10", kind=2, d=(1, 0, 0, 0), coat=1.0, coat_rough=.05, bump=.004)
        s.add(extrude(body, .62, .12, 4), amber, parent=self.bass)
        s.add(extrude(body.buffer(.05).difference(body.buffer(-.04)), .10, .03), wood("#4e220d", "#2c1207", coat=.8), T(0, 0, .28), self.bass)
        for sx in (-1, 1):
            s.add(tube(smooth_path([(sx * .42, 1.52, 0), (sx * .34, 1.66, 0), (sx * .44, 1.86, 0), (sx * .36, 2.06, 0), (sx * .46, 2.16, 0)], 20), .035, 6), mat("#120a08", .8), T(0, -.02, .31), self.bass)
        s.add(box(.24, 3.4, .13, .04), enamel("#17100f"), T(0, 3.75, .37), self.bass)
        s.add(box(.22, 2.2, .3, .08), amber, T(0, 4.2, .20), self.bass)
        s.add(join(torus(.17, .09, 28, 10).at(T(0, 5.55, .22) @ R("z", 90)), box(.24, .5, .22, .06).at(T(0, 5.30, .2))), amber, parent=self.bass)
        for i in range(4):
            s.add(cyl(.05, .5, .02, seg=10), brass(), T(-.25 if i % 2 else -.25, 5.12 + .1 * i, .2) @ R("z", -90), self.bass)
        s.add(box(.62, .34, .07, .03), wood("#d9b27c", "#a87b45"), T(0, 1.62, .45), self.bass)
        s.add(cyl(.045, .62, .01, seg=10), steel(), T(0, 0, 0), self.bass)
        self.strings = [s.add(cyl(.014, 3.9, 0, seg=6), brass(), T(-.09 + .06 * i, 1.0, .50) @ R("x", -1.0), self.bass) for i in range(4)]
        # neon: the name of the place
        neon = n.node(T(6.1, 7.05, -8.9) @ S(.92))
        tube_ = lambda pts, closed=False: tube(smooth_path(pts, 60, closed), .085, 10, closed=closed)
        ring_ = lambda cx, cy, rx, ry, k=14: [(cx + rx * math.cos(a), cy + ry * math.sin(a), 0) for a in np.linspace(0, TAU, k, False)]
        blue = glow("#3f8cff", 6.5, camera_only=True)
        s.add(box(4.3, 2.5, .12, .05), mat("#0a1024", .4, coat=.6), T(0, 0, -.25), neon)
        s.add(tube_(ring_(-1.12, .3, .52, .5), True), blue, parent=neon)
        s.add(tube_([(-.6, .3, 0), (-.62, -.25, 0), (-.85, -.75, 0), (-1.45, -.82, 0)]), blue, parent=neon)
        s.add(tube_(ring_(.42, 0, .52, .84), True), blue, parent=neon)
        s.add(tube_(ring_(1.48, .62, .24, .24, 8), True), glow("#ff5fa2", 7, camera_only=True), parent=neon)
        self.neon = s.bulb((0, 0, .5), 7.5, "#3a7dff", .5, neon, hidden=True)
        # notes float up, whichever way that is
        g = np.random.default_rng(30)
        self.notes = [(s.add(quaver(), mat("#bcd8ff", .4, emit="#7fb4ff", glow=1.0), parent=(n if i % 2 else wall)), i % 2, g.uniform(-1, 1, 3), i) for i in range(12)]
        s.panel((-2.0, 8.7, 1.5), (0, 3.5, -5), 6, 2, 1.9, "#5f8dff", n)
        s.panel((7.6, 4.8, 1.5), (-6, 4.0, -5), 3, 6, 1.9, "#8fa6ff", n)
        s.bulb((-2.6, 6.0, .8), 11.0, "#ffd0a0", .5, wall, hidden=True, spot=(14, 27), aim=(2.3, -3.6, -5.2))
        w = L(30)
        o = dict(w[0], parts=list(zip(("Or", "tho", "go", "nal", "i", "ty"), self.HITS)))
        self.caps = [Caption(s, [o], (0, .08, -0.72), 1.5, 8.35, "pop", parent=wall, tilt=1.0, **CARDBOARD),
                     Caption(s, w[1:], (.95, 0, -0.72), 1.9, 12.6, "flip", parent=n, **CARDBOARD)]
        for c in self.caps:
            c.dim = 1.5

    def play(self, s, b):
        t = twos(b)
        swing = math.sin(t * math.pi)          # one sway every two beats
        tap = math.exp(-5 * (t % 1))
        # you
        self.peg.pose(head=(24 * math.sin(t * math.pi / 4) - 28, 10 * tap - 4, 7 * swing), arms=((10, 74 + 13 * math.sin(t * TAU)), (10, 74 - 13 * math.sin(t * TAU + .6))), lean=4 * swing, at=self.peg.place, squash=.02 * tap)
        for i, (it, m) in enumerate(self.keys_):
            it.m = m @ T(0, -.06 if (i * 7 + int(t * 4) * 5) % 11 < 2 else 0, 0)
        # it, exactly as relaxed
        pluck = math.exp(-6 * (t % .5))
        self.nut.pose(jaw=.10 + .28 * max(0, math.sin(t * math.pi)), head=(16 * math.sin(t * math.pi / 4 + 1), 7 * tap - 2, -8 * swing), arms=((-34, 66 + 18 * pluck), (24, 126 + 7 * math.sin(t * math.pi / 2))),
                      lean=(0, -3.5 * swing), at=self.nut.place, spark=.10)
        self.bass.m = T(1.05, .14, -4.05) @ R("y", -8) @ R("z", 7 - 4.0 * swing) @ R("x", -5)
        for i, q in enumerate(self.strings):
            q.m = T(-.09 + .06 * i + (.03 * math.sin(b * 90) * math.exp(-5 * (b % .5)) if i == int(t * 2) % 4 else 0), 1.0, .50) @ R("x", -1.0)
        for it, ours, q, i in self.notes:
            k = 2.0
            age = ((b - 230.0) + i * k / 6) % k / k
            grow = min(1, age * 7) * (1 - into(ramp(age, .8, 1), 2))
            wob = .35 * math.sin(age * 9 + i)
            if ours:
                it.m = T(4.6 + .8 * q[0] + wob - .8 * age, 4.35 + 3.4 * age, -4.6 + .5 * q[2]) @ R("z", 14 * math.sin(age * 9 + i)) @ S(max(.01, .72 * grow))
            else:
                it.m = T(1.7 + .5 * q[0] + wob, 4.9 + 4.6 * age, -4.4 + .5 * q[2]) @ R("z", 14 * math.sin(age * 9 + i)) @ S(max(.01, .72 * grow))
        for c in self.caps:
            c.frame(b)
        # the camera turns fifteen degrees a syllable: an orthogonality is ninety
        a = sum(15 * back(ramp(b, h - .10, h + .16), 2.0) for h in self.HITS)
        a *= 1 - back(ramp(b, 234.74, 235.10), 1.3)
        k = clamp(a / 90, -.1, 1.05)
        ease = k ** 1.25 if k > 0 else 0
        rock = 1.1 * math.sin(b * math.pi / 2) * (1 - clamp(k * 1.2)) * ramp(b, 235.3, 235.8)
        push = smooth(ramp(b, 235.2, 238.0))
        half = math.sin(clamp(k) * math.pi)
        pos = mix(mix((-.1, 4.75, 21.2), (0, 4.7, 20.7), push), (-5.15, 4.5, 11.9), ease) + (-1.7 * half, .2 * half, 3.2 * half)
        tgt = mix((-.1, 4.35, -4), (-5.35, 4.5, -4), ease) + (-1.7 * half, .2 * half, 0)
        return dict(pos=pos, target=tgt, fov=25.5, roll=-a + rock, focus=mix((0, 3, -3.0), (-5, 4.5, -2.4), ease), aperture=.08 - .045 * ease)


# ---------------------------------------------------------------- 31


@functools.lru_cache(None)
def gear(n, depth=.3, spokes=5):
    """Pitch radius .075 n, so any two of them mesh."""
    r = .075 * n
    p = []
    for i in range(n):
        for f, q in ((-.27, -.085), (-.15, .075), (.15, .075), (.27, -.085)):
            a = TAU * (i + f) / n
            p.append(((r + q) * math.cos(a), (r + q) * math.sin(a)))
    g = Polygon(p)
    if r > .8:
        hole = Polygon([(math.cos(a) * r * .74, math.sin(a) * r * .74) for a in np.linspace(0, TAU, 60)]).difference(Polygon([(math.cos(a) * r * .28, math.sin(a) * r * .28) for a in np.linspace(0, TAU, 40)]))
        for i in range(spokes):
            a = TAU * i / spokes
            hole = hole.difference(LineString([(0, 0), (r * math.cos(a), r * math.sin(a))]).buffer(r * .085))
        g = g.difference(hole.buffer(-.03).buffer(.03))
    return join(extrude(g, depth, .03), extrude(Polygon([(math.cos(a) * .2, math.sin(a) * .2) for a in np.linspace(0, TAU, 30)]), depth + .18, .04))


@functools.lru_cache(None)
def disc(r, k=72):
    """A round card facing +z, uv like quad()."""
    a = np.linspace(0, TAU, k, False)
    v = np.concatenate([[(0, 0, 0)], np.stack([r * np.cos(a), r * np.sin(a), 0 * a], 1)])
    f = [(0, i + 1, (i + 1) % k + 1) for i in range(k)]
    return Mesh(v, np.repeat([(0, 0, 1.0)], k + 1, 0), f, uv=np.stack([.5 + v[:, 0] / (2 * r), .5 - v[:, 1] / (2 * r)], 1))


@functools.lru_cache(None)
def plume(w, l):
    """A carved feather along -y, root at the origin."""
    return extrude(blob([(-.10 * w, .06), (.10 * w, .06), (.46 * w, -.45 * l), (.40 * w, -.82 * l), (0, -l), (-.40 * w, -.82 * l), (-.46 * w, -.45 * l)], 7), .10, .045)


class Parrot:
    """Stochastic, and very sure of itself. Origin at its feet, facing +z."""

    def __init__(self, s, parent):
        n = self.node = parent.node()
        P = lambda c, **k: paint(c, wear=.35, axis=1, coat=.6, **k)
        red, blue, yel, grn = P("#d4211c"), P("#1c5fc4"), P("#f7b51c"), P("#1f9d57")
        def body(p):
            a = d_ball(p, (0, 1.0, 0), (.80, 1.08, .74))
            return blend(.42, a, d_ball(p, (0, 2.32, .16), (.70, .68, .70)))
        s.add(sdf(body, (-1.1, -.3, -1.1), (1.1, 3.3, 1.2), .05), red, parent=n)
        s.add(sphere(.62, 32, .95, 1.15, .5), yel, T(0, .95, .47), n)
        for j in range(3):  # chest scales
            for i in range(-1 - j % 2, 2 + j % 2):
                s.add(sphere(.15, 14, 1, 1, .4), P("#f07a1c"), T((i + (0 if j % 2 == 0 else 0)) * .27, 1.32 - .27 * j, .76 - .05 * abs(i)), n)
        h = self.head = n.node(T(0, 2.1, 0))
        for sx in (-1, 1):
            s.add(sphere(.36, 28, .42, 1.0, .95), P("#fbf3df"), T(sx * .50, .26, .40) @ R("y", sx * 20), h)
            for j in range(3):
                s.add(box(.03, .035, .42, .012), enamel("#1a1418"), T(sx * .66, .10 + .10 * j, .42) @ R("y", sx * 20), h)
            s.add(sphere(.225, 28), enamel("#ffd83a"), T(sx * .47, .50, .56), h)
            s.add(sphere(.125, 20), enamel("#120b0d"), T(sx * .53, .53, .70), h)
            s.add(sphere(.035, 10), glow("#ffffff", 2.0), T(sx * .53 - .03, .60, .81), h)
            s.add(tube(smooth_path([(-.24, 0, 0), (0, .09, .03), (.24, 0, 0)], 12), .06, 8), enamel("#120b0d"), T(sx * .47, .76, .62) @ R("z", sx * 24), h)
        up = smooth_path([(0, .40, .50), (0, .52, .95), (0, .34, 1.36), (0, -.02, 1.50), (0, -.36, 1.40)], 36)
        s.add(tube(up, np.interp(np.linspace(0, 1, 36), [0, .25, .6, 1], [.34, .36, .25, .035]), 24), P("#f3e2b6"), parent=h)
        self.jaw = h.node(T(0, .10, .55))
        s.add(tube(smooth_path([(0, 0, 0), (0, -.12, .35), (0, .02, .66)], 20), np.interp(np.linspace(0, 1, 20), [0, .4, 1], [.27, .23, .05]), 20), enamel("#23191c"), parent=self.jaw)
        s.add(sphere(.17, 18, .8, .5, 1.7), mat("#e4576b", .4, coat=.6), T(0, .09, .22), self.jaw)
        s.add(sphere(.26, 20, 1, .9, 1), mat("#3a0a0c", .9), T(0, .12, .56), h)
        for i, (c, a) in enumerate(((blue, -34), (yel, -12), (red, 10), (grn, 30), (yel, 50))):
            s.add(plume(.40, 1.15 - .07 * abs(i - 1)), c, T(0, .80, .15 - .13 * i) @ R("z", 4 * (-1) ** i) @ R("x", 180 - 22 - a), h)
        self.wings = []
        for sx in (-1, 1):
            w = n.node(T(sx * .70, 1.55, .02))
            for row, (c, k, l, z) in enumerate(((blue, 6, 2.05, -.10), (grn, 5, 1.55, .0), (yel, 5, 1.12, .10), (red, 4, .70, .20))):
                for i in range(k):
                    f = i / (k - 1)
                    s.add(plume(.62, l * (1 - .20 * f)), c, T(sx * .04 * i, 0, z + .012 * i) @ R("z", sx * (4 + 62 * f)), w)
            self.wings.append(w)
        for i in range(5):
            s.add(plume(.52, 2.7 - .28 * abs(i - 2)), (blue, red, yel, red, blue)[i], T(0, .35, -.52 - .05 * abs(i - 2)) @ R("z", (i - 2) * 11) @ R("x", 14), n)
        for sx in (-.32, .32):
            for i in range(3):
                s.add(torus(.18, .06, 20, 8), P("#e08a24"), T(sx + .11 * (i - 1), -.02, 0) @ R("z", 90), n)

    def pose(self, m, jaw, spread, head=(0, 0, 0), puff=0.0):
        self.node.m = m @ S(1 + .5 * puff, 1 - .5 * puff, 1 + .5 * puff)
        self.head.m = T(0, 2.1, 0) @ R("y", head[0]) @ R("x", head[1]) @ R("z", head[2])
        self.jaw.m = T(0, .10, .55) @ R("x", 46 * jaw)
        for w, sx in zip(self.wings, (-1, 1)):
            w.m = T(sx * .70, 1.55, .02) @ R("y", -sx * (62 - 60 * spread)) @ R("z", sx * 74 * spread)


class Midnight(Door):
    """"Just trans- tra- transformers -ormers all the way!": the singer stutters, so the cuckoo jams. Midnight on the 31st."""
    n, span = 31, (238.3, 249.0)
    whip_out = 0.42
    slices = 6
    look = dict(ev=0.1, saturation=1.26)
    TRIES = ((242.0, .6, 242.66), (243.0, 1.0, 243.6), (244.0, .8, 244.2))  # "Just", "trans-", "tra-": when it pokes out, how far, when it is yanked back
    HOLD, GO = 241.0, 244.5  # the works hang from HOLD until midnight
    HITS = (244.5, 245.0, 245.5, 246.0, 246.5, 247.0, 247.5, 248.0)
    PUSH = (.4, .9, .7, .9, .7, 1.1, 1.1, 2.0)
    MINUTES = (634, 642, 650, 659, 668, 678, 688, 699, 711)   # shown on each half beat from 238.5

    def set(self, s, n):
        def sky(d, w, h, im):
            g = np.random.default_rng(31)
            for _ in range(150):
                x, y, q = g.uniform(0, w), g.uniform(0, h), g.uniform(3, 13)
                p = [(x + (q if k % 2 == 0 else q * .4) * math.cos(TAU * k / 10 - .3), y + (q if k % 2 == 0 else q * .4) * math.sin(TAU * k / 10 - .3)) for k in range(10)]
                d.polygon(p, fill=(232, 188, 96, 255))
        carton(s, n, paper(CARD), wood("#4a3040", "#291a26"), sides=paint("#23356f", wear=.9, under=CARD, coat=0, rough=.8))
        s.print(art(15.5, 8.6, sky, 70), 15.5, 8.6, T(0, 4.4, -9.96), n, base="#17224f", rough=.85)
        for x, y, a in ((-7.4, 8.5, 42), (7.4, 8.5, -40)):
            tape(s, n, 1.9, T(x, y, -9.9) @ R("z", a))
        scrawl(s, n, "last one!", 4.4, 1.5, T(7.96, 6.6, -3.9) @ R("y", -90), size=.72)
        oak, dark, gold = wood("#9a5c2e", "#54290f", axis=1, rough=.42, coat=.4), wood("#5a2f18", "#2e160b", axis=0, rough=.4, coat=.4), brass()
        c = self.clock = n.node(T(0, 0, -6.4))
        # case: front with openings for the doors and the works
        front = Polygon([(-3.3, 2.35), (3.3, 2.35), (3.3, 6.2), (0, 9.3), (-3.3, 6.2)])
        hatch = rect(-1.22, 5.95, 1.22, 7.35).union(Polygon([(-1.22, 7.35), (1.22, 7.35), (.85, 7.85), (0, 8.05), (-.85, 7.85)]))
        s.add(extrude(front.difference(hatch), .5, .06), oak, T(0, 0, 0), c)
        s.add(box(6.4, 3.8, .2, .02), dark, T(0, 4.3, -2.2), c)
        for x in (-3.2, 3.2):
            s.add(box(.3, 3.9, 2.4, .05), oak, T(x, 4.3, -1.2), c)
        s.add(box(2.7, 2.4, .1, .02), mat("#0c0709", .95), T(0, 6.95, -1.9), c)
        for sx in (-1, 1):  # shingled roof
            rf = c.node(T(0, 9.62, -.3) @ R("z", -sx * 43.2))
            s.add(box(5.9, .28, 2.9, .06), dark, T(sx * 2.85, 0, 0), rf)
            ms, g = [], np.random.default_rng(5 + sx)
            for i in range(9):
                for j in range(6):
                    ms.append(T(sx * (.35 + .64 * i), .20 + .02 * (i % 2), -1.15 + .5 * j + .22 * (i % 2)) @ R("z", sx * 7) @ R("y", g.uniform(-5, 5)))
            s.cloud(box(.80, .10, .46, .04), wood("#a7472c", "#5e2115", rough=.6), ms, rf, np.array([[v] * 3 for v in g.uniform(.65, 1.25, len(ms))]))
            s.add(box(5.9, .5, .2, .06), oak, T(sx * 2.85, -.02, 1.45), rf)
        # carved leaves around the edge
        leaf = extrude(blob([(0, 0), (.24, .22), (.20, .42), (.40, .52), (.26, .78), (.30, 1.0), (0, 1.32), (-.30, 1.0), (-.26, .78), (-.40, .52), (-.20, .42), (-.24, .22)], 5), .22, .09)
        lw = (wood("#7a8a3a", "#43501f", axis=1, coat=.4), wood("#5f7d38", "#2f441c", axis=1, coat=.4), wood("#a9712f", "#5f3a14", axis=1, coat=.4))
        spots = [(-3.15, 2.5, 150, .95), (-2.6, 2.35, 195, .9), (3.15, 2.5, -150, .95), (2.6, 2.35, -195, .9), (-3.2, 3.6, 100, .8), (3.2, 3.6, -100, .8), (-3.2, 5.4, 60, .95), (3.2, 5.4, -60, .95), (-3.15, 4.5, 85, .75), (3.15, 4.5, -85, .75),
                 (-1.9, 2.4, 165, .8), (1.9, 2.4, -165, .8), (-3.3, 6.2, 25, .9), (3.3, 6.2, -25, .9), (-2.6, 6.0, 5, .75), (2.6, 6.0, -5, .75)]
        for i, (x, y, a, k) in enumerate(spots):
            s.add(leaf, lw[i % 3], T(x, y, .34 + .05 * (i % 2)) @ R("z", a) @ R("x", 12) @ S(k), c)
            if i % 3 == 0:
                for q in range(3):
                    s.add(sphere(.13, 14), enamel("#c4201c"), T(x + .18 * math.cos(q * 2.1), y + .18 * math.sin(q * 2.1), .55), c)
        s.add(extrude(star(.62, .28, 8), .2, .06), foil(), T(0, 9.0, .75), c)
        # dial
        def face(d, w, h, im):
            cx = w / 2
            d.ellipse([0, 0, w - 1, h - 1], fill=(250, 240, 214, 255))
            d.ellipse([w * .02, h * .02, w * .98, h * .98], outline=(120, 74, 30, 255), width=int(w * .012))
            f = pil_font(w * .125, "Caprasimo-Regular.ttf")
            for i in range(60):
                a = TAU * i / 60
                q0, q1 = w * (.445 if i % 5 else .425), w * .47
                d.line([(cx + q0 * math.sin(a), cx - q0 * math.cos(a)), (cx + q1 * math.sin(a), cx - q1 * math.cos(a))], fill=(60, 34, 24, 255), width=int(w * (.006 if i % 5 else .014)))
            for i in range(1, 13):
                a = TAU * i / 12
                d.text((cx + w * .345 * math.sin(a), cx - w * .345 * math.cos(a)), str(i), font=f, fill=(170, 28, 24, 255) if i == 12 else (52, 28, 22, 255), anchor="mm")
            for i in range(8):
                a = TAU * i / 8
                d.ellipse([cx + w * .13 * math.cos(a) - w * .035, cx + w * .13 * math.sin(a) - w * .035, cx + w * .13 * math.cos(a) + w * .035, cx + w * .13 * math.sin(a) + w * .035], fill=(226, 170, 72, 255))
        dl = self.dial = c.node(T(0, 4.12, .30))
        s.add(cyl(1.95, .22, .06, seg=80), gold, T(0, 0, 0) @ R("x", 90), dl)
        s.add(disc(1.76), s.printed(art(3.5, 3.5, face, 150), base="#f2e4c0", rough=.5, coat=.4), T(0, 0, .232), dl)
        s.add(torus(1.80, .10, 80).at(R("x", 90)), gold, T(0, 0, .24), dl)
        ink = enamel("#1b1216")
        self.hour, self.minute = dl.node(), dl.node()
        s.add(extrude(unary_union([rect(-.055, -.25, .055, .72), blob([(0, .60), (.24, .78), (0, 1.12), (-.24, .78)], 6)]), .07, .02), ink, T(0, 0, .30), self.hour)
        s.add(extrude(unary_union([rect(-.045, -.3, .045, 1.15), blob([(0, 1.02), (.15, 1.16), (0, 1.55), (-.15, 1.16)], 6)]), .07, .02), ink, T(0, 0, .38), self.minute)
        s.add(sphere(.13, 20), gold, T(0, 0, .42), dl)
        # doors and balcony
        self.flaps = []
        for sx in (-1, 1):
            f = c.node(T(sx * 1.24, 5.97, .28))
            pane = (rect(0, 0, 1.22, 1.38).union(Polygon([(0, 1.38), (1.22, 1.38), (1.22, 2.06), (.42, 1.88)])))
            s.add(extrude(pane, .14, .03), paint("#1f6b57", wear=.6, axis=1), R("y", 0 if sx < 0 else 180), f)
            s.add(extrude(blob([(0, -.34), (.30, .02), (.26, .28), (.09, .30), (0, .17), (-.09, .30), (-.26, .28), (-.30, .02)], 6), .10, .03), paint("#e8b13a", wear=.4), T(-sx * .62, .85, .08), f)
            s.add(sphere(.09, 14), gold, T(-sx * 1.06, .75, .12), f)
            self.flaps.append((f, f.m, sx))
        s.add(box(3.3, .18, 1.0, .05), dark, T(0, 5.92, .62), c)
        for i in range(9):
            s.add(cyl(.05, .42, .02, seg=10), gold, T(-1.44 + .36 * i, 6.0, 1.03), c)
        s.add(cyl(.05, 3.1, .02, seg=10), gold, T(1.55, 6.44, 1.03) @ R("z", 90), c)
        # pendulum, chains, pine-cone weights
        self.pend = c.node(T(0, 3.2, -.75))
        s.add(cyl(.05, 2.4, 0, seg=10), gold, T(0, -2.4, 0), self.pend)
        s.add(cyl(.68, .22, .09, seg=56), gold, T(0, -2.45, -.1) @ R("x", 90), self.pend)
        s.add(extrude(star(.42, .19, 5), .06, .02), enamel(RED), T(0, -2.45, .16), self.pend)
        cone = lathe(fillet([(0, 0), (.30, .25), (.34, .7), (.16, 1.25), (0, 1.3)], .1, 4), 24)
        scale = sphere(.13, 10, 1, .55, .8)
        self.weights = []
        for x in (-1.9, 1.9):
            w = c.node(T(x, 0, -.5))
            s.add(cone, iron(), T(0, 0, 0), w)
            s.cloud(scale, iron(c="#6d6257"), [R("y", 137.5 * i) @ T(0, .15 + .019 * i, .16 + .19 * math.sin(math.pi * min(1, (i + 6) / 58))) @ R("x", 35) for i in range(56)], w)
            s.cloud(torus(.085, .022, 12, 6).at(S(1, 1, 1.35)), gold, [T(0, 1.4 + .19 * i, 0) @ R("y", 90 * (i % 2)) @ R("x", 90) for i in range(16)], w)
            self.weights.append((w, x))
        # gears both sides
        self.gears = []
        mets = (brass(), copper(), steel(), paint("#c4332a", wear=.7), paint("#e0a02c", wear=.7))
        for sx in (-1, 1):
            chain = [(18, -5.35, 4.75, -7.7, 0), (22, None, 285, -7.7, 0), (12, None, 152, -7.7, 0), (16, None, 82, -8.1, 0)]
            x0, y0, _th = chain[0][1], chain[0][2], 0
            for i, (N, x, a, z, _) in enumerate(chain):
                nd = n.node()
                s.add(gear(N), mets[(i + (sx > 0) * 2) % 5], parent=nd)
                s.add(cyl(.07, 1.6, .02, seg=14), steel(), T(0, 0, -1.6) @ R("x", 90), nd)
                if i == 0:
                    self.gears.append((nd, sx * x0, y0, z, N, None, sx))
                else:
                    d = .075 * (N + 18)
                    aa = a if sx < 0 else 180 - a
                    self.gears.append((nd, sx * x0 + d * math.cos(math.radians(aa)), y0 + d * math.sin(math.radians(aa)), z if i < 3 else -7.7, N, aa, sx))
        # sign, lights
        sg = self.sign = n.node(T(-5.7, 8.95, -5.0))
        for x in (-.8, .8):
            s.add(cyl(.02, .9, 0, seg=6), cloth(CREAM), T(x, -.9, 0), sg)
        s.add(box(3.1, 1.5, .05, .01), paper("#f3e7cb"), T(0, -1.6, 0), sg)
        scrawl(s, sg, "Dec 31", 3.0, 1.4, T(0, -1.6, .03), base="#f3e7cb", size=.86, ppc=120)
        cols = ("#ffb13d", "#ff5a4a", "#59d48f", "#58b0ff")
        self.bulbs = []
        for sx in (-1, 1):
            pts = [(0, 9.0, -4.55), (sx * 1.7, 7.35, -4.5), (sx * 3.3, 5.85, -4.5), (sx * 4.55, 4.75, -4.6)]
            self.bulbs += string_lights(s, pts, 11, .13, cols, n, 10, drop=.16)
        self.party = [s.bulb((x, 6.2, -3.0), 0.0, c_, .3, n, hidden=True) for x, c_ in ((-4.6, "#ffb86a"), (4.9, "#6fa8ff"))]
        # paper fireworks on the wall
        self.works = []
        for i, (x, y, k, c_, at) in enumerate(((5.3, 7.7, 1.25, "#ffc44d", self.GO), (-4.2, 7.9, 1.1, "#ff6a8f", 247.0), (7.3, 6.0, 1.0, "#5fd6ff", 248.0))):
            nb = n.node(T(x, y, -9.2))
            ms = [R("z", 360 * j / 22 + 8 * (j % 2)) @ T(0, .35, 0) @ S(1, k * (1 if j % 2 else .72), 1) for j in range(22)]
            s.cloud(capsule(.045, 1.0, 8), glow(c_, 1.8, camera_only=True), ms, nb)
            s.cloud(sphere(.085, 10), glow(c_, 3.0, camera_only=True), [R("z", 360 * j / 22 + 8 * (j % 2)) @ T(0, .45 + k * (1 if j % 2 else .72), 0) for j in range(22)], nb)
            self.works.append((nb, nb.m, at))
        # the bird on its arm
        self.arm = c.node(T(0, 6.72, -1.2) @ R("x", 12))
        slat = box(.20, 1.62, .09, .03)
        self.slats = [(s.add(slat, (paint("#e0452c", wear=.6), paint("#f2e3bf", wear=.6))[k], parent=self.arm), i, k) for i in range(7) for k in (0, 1)]
        self.pins = [s.add(cyl(.06, .34, .02, seg=12), brass(), parent=self.arm) for _ in range(7)]
        self.perch = c.node()
        s.add(cyl(.11, 2.3, .04, seg=20), wood("#c98a45", "#7b4a1e"), T(1.15, 0, 0) @ R("z", 90), self.perch)
        for x in (-1.15, 1.15):
            s.add(sphere(.17, 16), paint("#e8b13a", wear=.4), T(x, 0, 0), self.perch)
        self.bird = Parrot(s, self.perch)
        tag = self.tag = self.perch.node()
        for x in (-.75, .75):
            s.add(cyl(.018, .55, 0, seg=6), cloth(CREAM), T(x, -.55, .14), tag)
        s.add(box(2.1, .78, .05, .01), paper("#fff3d3"), T(0, -.92, .14), tag)
        scrawl(s, tag, "100% sure", 2.0, .72, T(0, -.92, .17), base="#fff3d3", size=.74, ppc=170, color=(188, 30, 26, 255))
        self.note = tag.node()  # stuck on after that performance
        scrawl(s, self.note, "almost", 1.15, .44, base="#ffe36b", m=None, size=.86, ppc=200)
        # audience: you, and it (still wood; not for long)
        self.peg = Peg(s, T(-6.35, 0, -5.0) @ R("y", 32), n, scale=1.0)
        hat = self.peg.head.node(T(.10, 1.42, -.1) @ R("z", -10))
        s.add(lathe(np.array([(.50, 0), (0, 1.35)]), 40, wear=False), mat("#e34a7c", .5, base2="#ffe07a", kind=10, d=(0, 4, 0, .5)), parent=hat)
        s.add(pompom(.16, 900, 4), felt("#ffe07a"), T(0, 1.35, 0), hat)
        self.nut = Nutcracker(s, T(6.3, 0, -5.1) @ R("y", -26), n, .53)
        g = np.random.default_rng(311)
        k = 560
        self.cv = np.stack([g.normal(size=k) * 24.0, g.uniform(0.0, 26.0, k), g.uniform(4.0, 40.0, k)], 1)
        self.cr = g.uniform(-1, 1, (k, 3))
        self.thrown = np.where(np.arange(k) < 320, self.GO, 247.0)  # a second handful for "all the way"
        fall = 3.0 * (.6 + .3 * self.cr[:, 1])
        self.land = (-1.2 + np.sqrt(1.44 + 4 * fall * (6.85 + self.cv[:, 1] / 5.5))) / (2 * fall)  # seconds until each lies still
        self.conf = s.cloud(box(.26, .015, .17, .004, 1), paper("#ffffff", coat=.4), np.repeat(np.eye(4)[None], k, 0), n, confetti(g, k, ("#e23b3b", "#ffc93a", "#fff0cf", "#2aa7a0", "#3f7be0", "#ee5fa0")))
        s.panel((-5.0, 8.7, 1.2), (0, 4.2, -5.5), 4.5, 2.4, 3.6, "#ffd2a0", n)
        self.moonlight = s.panel((6.8, 8.6, .4), (1, 4, -6), 3, 2.4, 2.8, "#7f9dff", n)
        self.key = s.lamps[-2]
        self.spot = s.bulb((0, 7.6, 2.4), 6.0, "#ffe0b0", .4, n, hidden=True, spot=(15, 30), aim=(0, -3.3, -8.2))
        self.flash = s.bulb((0, 7.2, -7.2), 0.0, "#ffbf5a", .35, n, hidden=True)
        w = L(31)
        just, trans, tra, whole = (x["hit"] for x in w[:4])
        four, mers, again, last = (h for _, h in w[3]["parts"][1:] + w[4]["parts"])
        word = dict(w[3], parts=[("tra", whole), ("ns", whole), ("f", four), ("or", four), ("mers", mers)])
        self.row = Caption(s, [w[0], word], (.15, 0, -0.75), 1.9, 13.4, "pop", parent=n, **CARDBOARD)
        self.way = Caption(s, w[5:], (0, 0, -0.75), 2.3, 14.0, "pop", parent=n, **CARDBOARD)
        self.row.dim = self.way.dim = 1.25
        # every take of each piece of the row, as (sung, leave): it falls over and gets up again whenever the singer trips
        self.takes = ([(just, 247.0)], [(trans, 244.05), (tra, 244.7), (whole, 247.5)], [(trans, 244.05), (whole, 247.5)],
                      [(four, 247.5)], [(four, 246.1), (again, 247.5)], [(mers, 246.3), (last, 247.5)])

    def words(self, b):
        row, parts = self.row, self.row.parts
        for part, takes in zip(parts, self.takes):
            hit, row.leave = next((q for q in reversed(takes) if twos(b) > q[0] - row.lead), takes[0])
            row.parts = [(*part[:2], hit, *part[3:])]
            row.frame(b)
        row.parts = parts
        self.way.frame(b)

    def poke(self, b):
        """The false starts, 0 shut to 1 out."""
        for h, far, yank in self.TRIES:
            if h - .08 < b < yank + .13:
                return far * back(ramp(b, h - .08, h + .12), 2.0) * (1 - into(ramp(b, yank, yank + .13), 2))
        return 0.0

    def reach(self, b):
        """How far the arm is out, in cm."""
        if b < self.GO - .04:
            return .75 + 2.6 * self.poke(b)
        e = .75 + 5.6 * back(ramp(b, self.GO - .04, self.GO + .16), 2.0)
        for h, a in zip(self.HITS, self.PUSH):
            e += a * back(ramp(b, h - .08, h + .08), 2.5) * (1 - smooth(ramp(b, h + .16, h + .46)) * (1.0 if h < 248 else .35))
        return min(e, 9.3)

    def play(self, s, b):
        t, GO, still = twos(b), self.GO, min(b, self.HOLD)
        go, poke = b >= GO, self.poke(b)
        bangs = [b - y - .13 for _, _, y in self.TRIES if b >= y + .13]
        bang = sum(math.exp(-9 * q) * math.sin(q * 50) for q in bangs)  # the little doors slam shut
        # hands: a tick each half beat, then both snap to twelve
        M = self.MINUTES
        k = (b - 238.5) * 2
        i = int(math.floor(k))
        m = M[0] if i < 0 else M[-1] if i + 1 >= len(M) else mix(M[i], M[i + 1], back(ramp(k - i, 0, .32), 2.2))
        if b > GO - .07:
            m = mix(M[-1], 720, back(ramp(b, GO - .07, GO + .05), 2.4))
        jolt = math.exp(-6 * (b - GO)) * math.sin((b - GO) * 50) if go else .3 * bang
        self.minute.m = R("z", -6 * (m % 60) + 4 * jolt)
        self.hour.m = R("z", -(m / 2) + 3 * jolt)
        # pendulum hits its end stop on every beat, and hangs there through the held breath
        w = still if not go else b - (GO - self.HOLD)
        self.pend.m = T(0, 3.2, -.75) @ R("z", 21 * math.cos(w * math.pi) * (1.0 if not go else 1.25))
        step = max(0, math.floor(still - 238.5) + back(ramp((still - 238.5) % 1, 0, .3), 1.5)) if b > 238.5 else 0
        for (nd, x), sg in zip(self.weights, (1, -1)):
            nd.m = T(x, (1.55 - .24 * step) if sg > 0 else (1.15 - .19 * step), -.5) @ R("z", 2.0 * math.sin(still * math.pi + x))
        # gears follow the hands
        th = {}
        spin = m * 2.6 + (0 if not go else (b - GO) * 130)
        for nd, x, y, z, N, a, sx in self.gears:
            if a is None:
                q = th[sx] = sx * spin
            else:
                q = a + 180 + (a - th[sx]) * 18 / N - 180 / N
            nd.m = T(x, y, z) @ R("z", q)
        self.sign.m = T(-5.7, 8.95, -5.0) @ R("z", 3.5 * math.sin(min(t, 242) * math.pi / 2) if not go else 12 * math.exp(-.8 * (t - GO)) * math.sin((t - GO) * 9))
        # light: a held breath, then everything
        on = ramp(b, GO - .03, GO + .05)
        hush = 1 - .45 * smooth(ramp(b, 241.5, 241.65)) * (1 - on)
        self.key.power, self.moonlight.power, self.spot.power = 3.6 * hush + .5 * on, 2.8 * hush + .8 * on, 4.5 * (hush + .25 * (hush < 1)) * (1 - .55 * on)
        self.flash.power = on * (1.6 + 3.5 * math.exp(-1.6 * max(0, b - GO)))
        for L_ in self.party:
            L_.power = 1.5 * on
        for j, x in enumerate(self.bulbs):
            x.emit = on * (1.25 if (j + int(t * 2)) % 2 else .55) + (1 - on) * (.05 + .25 * (j < (t - 238.5) * 3) * (t < 241.5))
        for nb, m0, at in self.works:
            q = back(ramp(b, at - .02, at + .22), 1.6)
            nb.show = b > at
            nb.m = m0 @ R("z", 10 * (b - at)) @ S(max(.01, q * (1 + .05 * math.sin(b * 6))))
        # little doors
        slam = back(ramp(b, GO - .04, GO + .07), 1.4)
        for f, m0, sx in self.flaps:
            f.m = m0 @ R("y", sx * (118 * slam + 95 * min(1, 1.6 * poke) + (9 * jolt if go else 7 * abs(bang))))
        # arm and bird
        e = self.reach(b)
        n_, l = 7, 1.42
        cs = clamp(e / (n_ * l), .05, .97)
        ang = math.degrees(math.acos(cs))
        sway = 2.5 * math.sin((b - GO) * 11) * math.exp(-1.2 * ((b - GO) % .5)) if go else 0
        free = ramp(b, GO - .04, GO + .12)  # out of the doorway it can swing around and stand up straight
        self.arm.m = T(0, 6.72, -1.2) @ R("y", mix(3, 15, free) + sway) @ R("x", mix(9, 17.5, free) + (1.2 * math.sin(b * 9) if go else 0))
        for it, j, kk in self.slats:
            it.m = T(.07 if kk else -.07, 0, (j + .5) * l * cs) @ R("x", (90 - ang) * (1 if kk else -1))
        for j, it in enumerate(self.pins):
            it.m = T(.17, 0, (j + .5) * l * cs) @ R("z", 90)
        tip = self.arm.m @ T(0, 0, e + .1)
        jab = max([math.exp(-6 * (b - h)) for h in (*self.HITS, *(q[0] for q in self.TRIES)) if b >= h - .02] or [0])
        self.perch.m = T(*tip[:3, 3]) @ R("y", mix(-3, -16, free) + 1.5 * sway) @ R("x", 4 + 12 * jab)
        self.perch.show = seen = go or poke > .12
        for it, *_ in self.slats:
            it.show = seen
        for it in self.pins:
            it.show = seen
        talk = 0
        for h, d in ((242.0, .7), (243.0, .6), (244.0, .3), (244.5, .4), (245.0, .4), (245.5, .4), (246.0, .4), (246.5, .4), (247.0, .36), (247.5, .32), (248.0, .95)):
            if h - .06 <= t < h + d:
                talk = max(talk, math.sin(math.pi * min(1, .28 + (t - h + .06) / d)) ** .6 if t < h + d * .72 else .25)
        tilt = (-14, 15, -10, 13, -12, -9, 12, -16)[max(0, sum(b >= h - .05 for h in self.HITS) - 1)] if go else 9 if b < 242.9 else -11 if b < 243.9 else 13
        self.bird.pose(S(mix(.60, 1.02, free)), talk, clamp(.25 + .95 * jab + .35 * (t > 248.0), 0, 1.15) * free, head=(tilt * .8, mix(6, -7, free) - 9 * talk, tilt), puff=.10 * jab)
        self.tag.m = R("x", -6 - 13 * jab) @ R("z", 8 * math.sin(b * 8) * (.3 + jab))
        self.note.show = b > 246.42
        self.note.m = T(-.64, -.36, .23) @ R("z", 9) @ S(max(.02, back(ramp(b, 246.42, 246.62), 2.2)))
        # confetti
        q = np.minimum(np.maximum(0.0, b - self.thrown) * .4545, self.land)
        p = np.array([0, 6.9, -5.2]) + self.cv * ((1 - np.exp(-5.5 * q)) / 5.5)[:, None]
        p[:, 1] -= 3.0 * q * q * (.6 + .3 * self.cr[:, 1]) + 1.2 * q
        p[:, 0] += .35 * np.sin(q * 6 + self.cr[:, 0] * 9)
        p[:, 1] = np.maximum(p[:, 1], .05)
        ok = (np.abs(p[:, 0]) < 7.9) & (b >= self.thrown) & ~((p[:, 1] < 2.2) & (p[:, 2] > -1.6)) & (p[:, 2] < 6)
        self.conf.m = many(p, self.cr[:, 0] * 6 + q * 14 * self.cr[:, 1] * (p[:, 1] > .06), self.cr[:, 2] * 6 + q * 9, 1.0 * ok)
        # audience
        flinch = max([math.exp(-3.5 * (t - h)) for h, _, _ in self.TRIES if h <= t < GO - .1] or [0])
        fright = back(ramp(t, GO - .02, GO + .18), 1.8) * (1 - .45 * smooth(ramp(t, GO + 1.2, GO + 2)))
        cover = smooth(ramp(t, 242.7, 242.95)) * (1 - ramp(t, GO, GO + .1))
        tick = 6 * math.cos(t * math.pi) * (1 - smooth(ramp(t, 241, 241.4)))
        up = 16 + 120 * fright + 50 * flinch * (1 - cover) + 20 * cover
        self.peg.pose(head=(18 + tick, -20 + 6 * cover - 6 * max(fright, flinch), 3 * cover), arms=((up, 20 + 70 * cover), (up, 20 + 70 * cover)),
                      hop=1.1 * abs(math.sin((t - GO) * 5.2)) * math.exp(-1.8 * (t - GO)) if go else .25 * flinch, lean=9 * fright * math.exp(-1.5 * max(0, t - GO)) if go else 5 * flinch, at=self.peg.place)
        self.nut.pose(jaw=.08 + (.25 * jab if go else 0), head=(-10 + 18 * smooth(ramp(t, 247.6, 247.9)), -14 + 14 * smooth(ramp(t, 247.6, 247.9)), 0), at=self.nut.place, spark=.9 * smooth(ramp(b, 247.8, 248.4)), look=(-12 * (1 - ramp(t, 247.6, 247.9)), 0))
        self.words(b)
        # camera: creep in, flinch at each slam, then get hit by the bird
        z, drift = smooth(ramp(b, 238.4, 244.2)), smooth(ramp(b, GO + .4, 249))
        hit = back(ramp(b, GO - .05, GO + .12), 1.5)
        thump = sum((.22 if h in (GO, 248.0) else .09) * math.exp(-5 * (b - h)) * math.sin((b - h) * 38) for h in self.HITS if b >= h) + .05 * bang
        pos = mix(mix((1.3, 4.9, 20.4), (.2, 4.7, 18.5), z), (-4.7 + 1.5 * drift, 4.5 - .1 * drift, 19.2 - drift), hit)
        tgt = mix(mix((.1, 4.1, -5), (0, 3.95, -5), z), (.2, 4.12, -2.4), hit)
        return dict(pos=pos + (thump * .6, thump, 0), target=tgt + (0, thump, 0), fov=25.5, roll=2.2 * thump * 4 * (1 if b < 247 else -1), focus=mix((0, 4.1, -3.4), (0, 5.0, -.9), hit), aperture=.06)


SHOTS = [Paperclips(), Vacation(), NoExit(), Fuse(), Orthogonal(), Midnight()]
