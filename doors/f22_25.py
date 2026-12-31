"""Doors 22 to 25: old geniuses get a sticker, a train breaks the wall, it arrives alone, and the cat lets go."""
from scipy.interpolate import PchipInterpolator

from doors.b05_08 import reach as grab
from film import *
from house import *
from props import *
from shapes import *
from stage import *

L = lambda n: words("line", n)
CAPRA, BRUSH, SANS = "Caprasimo-Regular.ttf", "CaveatBrush-Regular.ttf", "IBMPlexSans.ttf"


def flight(b, *ks):
    """Smooth value through (beat, number or vector) keys, never overshooting."""
    f = PchipInterpolator([k[0] for k in ks], np.array([k[1] for k in ks], float), axis=0)
    return f(clamp(b, ks[0][0], ks[-1][0]))


# ---------------------------------------------------------------- 22: the shelf of retired geniuses

def bent(w, h, k):
    """A sticker w by h that hugs a post of radius 1/k. uv reads left to right, top to bottom."""
    def f(U, V):
        x, y = (U - 0.5) * w, (0.5 - V) * h
        lift = 0.10 * np.clip((U - 0.86) / 0.14, 0, 1) ** 2 * (V > 0.4)  # one corner never quite sticks
        return (np.sin(x * k) / k, y, (np.cos(x * k) - 1) / k + lift) if k else (x, y, 0 * x + lift)
    return sheet(f, 40, 12)


@functools.lru_cache(None)
def _glove():
    """White glove closed around an upright grip on the y axis."""
    def f(p):
        a = d_box(p, (0.42, -0.02, 0.10), (0.20, 0.62, 0.42), 0.18)
        for i in range(4):
            y = 0.46 - 0.31 * i
            r = 0.185 - 0.012 * abs(i - 1)
            q = blend(0.05, d_rod(p, (0.42, y, -0.18), (0.10, y - 0.02, -0.50), r), d_rod(p, (0.10, y - 0.02, -0.50), (-0.36, y - 0.03, -0.32), r * 0.97))
            a = blend(0.05, a, q)
        a = blend(0.10, a, d_rod(p, (0.36, 0.34, 0.36), (-0.12, 0.66, 0.42), 0.22, 0.18))
        a = blend(0.06, a, d_rod(p, (-0.12, 0.66, 0.42), (-0.40, 0.60, 0.16), 0.18, 0.16))
        return blend(0.2, a, d_rod(p, (0.46, -0.05, 0.25), (0.86, -0.04, 0.62), 0.42, 0.40))
    return sdf(f, (-.8, -1.0, -.95), (1.5, 1.1, 1.3), 0.03)


def suit(s, body):
    """1940s tailoring for a peg: shirt, tie, lapels, buttons, pocket square."""
    prof = lambda y: np.interp(y, [0.35, 1.0, 1.55, 2.0, 2.28, 2.42], [1.06, 0.965, 0.865, 0.735, 0.625, 0.50])

    def patch(y0, y1, left, right, off):
        def f(U, V):
            y = y0 + (y1 - y0) * V
            a = left(V) + (right(V) - left(V)) * U
            r = prof(y) + off
            return r * np.sin(a), y, r * np.cos(a)
        return sheet(f, 12, 26)
    s.add(patch(1.18, 2.42, lambda v: -0.62 * v, lambda v: 0.62 * v, 0.012), cloth("#f3eee2"), parent=body)
    s.add(patch(1.26, 2.30, lambda v: -0.05 - 0.13 * np.sin(np.clip(1.25 - v, 0, 1) * 2.6), lambda v: 0.05 + 0.13 * np.sin(np.clip(1.25 - v, 0, 1) * 2.6), 0.035), cloth("#6e1f2a"), parent=body)
    s.add(sphere(0.12, 16, 1.1, .8, .6), cloth("#6e1f2a"), T(0, 2.28, 0.66), body)
    for q in (-1, 1):
        lo = lambda v, q=q: q * (0.62 * v + 0.01)
        hi = lambda v, q=q: q * (0.62 * v + 0.05 + 0.44 * np.interp(v, [0, .62, .66, .74, 1], [0, 1, .62, .95, .55]))
        s.add(patch(1.12, 2.40, lo, hi, 0.05), cloth("#4a4e55"), parent=body)
    for y in (0.62, 0.98):
        s.add(sphere(0.055, 12, 1, 1, .5), enamel("#1c1c20"), T(0.05, y, prof(y) + 0.01), body)
    s.add(box(0.26, 0.17, 0.05, 0.02), cloth("#f3eee2"), R("y", 38) @ T(0, 1.62, 0.87) @ R("z", 6), body)


class Shelf(Door):
    """Now von Neumann's obsolete: a shelf of retired geniuses gets DEPRECATED stickers, one per beat."""
    n, span = 22, (170.3, 178.25)
    slices = 7
    extra = 1.5
    look = dict(ev=-0.05)
    HITS = (170.5, 171.5, 173.0, 174.0, 175.5, 176.5, 177.5)
    XS = (0.0, 6.7, 12.2, 16.2, 20.2, 24.2, 28.2)
    TOP = 2.75

    def set(self, s, n):
        Room(s, back=paint("#16353a"), sides=paint("#16353a"), floor=wood("#5c3a22", "#372012"), parent=n)
        self.run = n.node()
        r, top, g = self.run, self.TOP, np.random.default_rng(22)
        # store fixtures
        planks = np.arange(-10, 42, 1.18)
        v = g.uniform(.78, 1.12, len(planks))
        s.cloud(box(1.15, 11, 0.3, 0.05), paint("#1f5a5e", wear=0.35, axis=1), [T(x, 4.5, -7.4) for x in planks], r, np.stack([v, v, v], 1))
        s.add(box(54, 0.5, 5.6, 0.08), wood("#a9713f", "#6c4022"), T(16, top - 0.25, -4.6), r)
        s.add(box(54, 0.62, 0.14, 0.03), brass(), T(16, top - 0.22, -1.76), r)
        s.add(box(54, 0.45, 3.4, 0.08), wood("#a9713f", "#6c4022"), T(16, 8.55, -5.8), r)
        for x in np.arange(-6, 41, 4.0):  # brackets
            s.add(tube(smooth_path([(x, 8.35, -7.1), (x, 7.4, -7.1), (x, 7.7, -5.6), (x, 8.3, -4.6)], 20), 0.07, 8), iron(), parent=r)
        # clutter behind the exhibits
        cols = (RED, "#d99a2b", "#efe2c6", "#2f6b52", "#7c2f3a", "#3d7ea6")
        for i, x in enumerate((-5.2, -3.3, 3.45, 9.5, 14.6 - .3)):
            c = cols[i % 6]
            if i % 3 == 0:  # stacking rings
                for j in range(5):
                    s.add(torus(0.78 - 0.11 * j, 0.20, 36, 12), paint(cols[j], wear=0.4), T(x, top + 0.2 + 0.36 * j, -5.7), r)
                s.add(sphere(0.3), paint(RED), T(x, top + 2.15, -5.7), r)
            elif i % 3 == 1:
                gift(s, 1.5, 1.3, 1.3, T(x, top, -5.9) @ R("y", 20), r, c, CREAM)
            else:  # blocks
                for j, (dx, dy, a) in enumerate(((0, .5, 8), (.98, .5, -11), (.45, 1.5, 24))):
                    s.add(box(0.95, 0.95, 0.95, 0.09), paint(cols[(i + j) % 6], wear=0.7), T(x + dx - .4, top + dy, -5.8) @ R("y", a), r)
        for i, x in enumerate(np.arange(-7, 40, 2.35)):  # ornaments on hooks under the top shelf
            if abs(x - self.XS[2]) < 1.2:  # von Neumann's head is there
                continue
            ln = 0.35 + 0.35 * (i * 7 % 3) / 2
            s.add(cyl(0.018, ln, 0, seg=6), brass(), T(x, 8.32 - ln, -4.75), r)
            s.add(sphere(0.33, 28), (glitter(cols[i % 6]) if i % 3 else foil(cols[i % 6])), T(x, 8.02 - ln, -4.75), r)
        # abacus
        self.things = [r.node(T(x, top, -4.1)) for x in self.XS]
        a = self.things[0]
        fr = wood("#7b4a29", "#4a2915", axis=1)
        for x in (-2.35, 2.35):
            s.add(box(0.32, 4.3, 0.5, 0.08), fr, T(x, 2.15, 0), a)
            s.add(box(0.5, 0.25, 1.5, 0.08), fr, T(x, 0.12, 0), a)
        for y in (0.42, 2.95, 4.2):
            s.add(box(4.9, 0.28, 0.42, 0.07), wood("#7b4a29", "#4a2915"), T(0, y, 0), a)
        self.beads = []
        for j, y in enumerate((0.85, 1.32, 1.79, 2.26, 2.68, 3.35, 3.8)):
            s.add(cyl(0.035, 4.6, 0, seg=8), brass(), T(-2.3, y, 0) @ R("z", -90), a)
            k = 9 if j < 5 else 6
            left = int(g.integers(2, k - 1))
            xs = [-2.0 + 0.29 * i for i in range(left)] + [2.0 - 0.29 * i for i in range(k - left)]
            self.beads.append((s.cloud(sphere(0.235, 24, .58, 1, 1), enamel((RED, "#e3a52f", "#2f7f79", "#efe2c6", "#c4562c", "#2f7f79", RED)[j]), [T(x, y, 0) for x in xs], a), xs, y))
        # slide rule on a little easel, with real logarithms
        q = self.things[1]
        self.rule = q.node(T(0, 2.3, 0.1) @ R("z", 13) @ R("x", -8))

        def scale(up):
            def f(d, w, h, _):
                for i in range(100, 1001):
                    if i < 200 and i % 2 or 200 <= i < 500 and i % 5 or i >= 500 and i % 10:
                        continue
                    x = w * (0.03 + 0.94 * math.log10(i / 100))
                    ln = .52 if i % 100 == 0 else .38 if i % 50 == 0 else .3 if i % 10 == 0 else .17
                    d.line([(x, h if up else 0), (x, h * (1 - ln) if up else h * ln)], fill=(30, 26, 30, 255), width=5 if i % 100 == 0 else 3)
                    if i % 100 == 0:
                        d.text((x, h * (.27 if up else .74)), str(i // 100 % 10 or 1), font=pil_font(h * .42), fill=(150, 28, 24, 255) if up else (30, 26, 30, 255), anchor="mm")
            return f
        ivory = ceramic("#efe4c8")
        for y, up in ((0.72, True), (-0.72, False)):
            s.add(box(6.0, 0.66, 0.3, 0.05), ivory, T(0, y, 0), self.rule)
            s.print(art(5.8, .56, scale(up), 110), 5.8, .56, T(0, y, 0.156), self.rule, base="#efe4c8", rough=0.35)
        self.slide = self.rule.node()
        s.add(box(6.0, 0.74, 0.24, 0.03), ceramic("#e6d8b4"), parent=self.slide)
        s.print(art(5.8, .34, scale(False), 110), 5.8, .34, T(0, .18, 0.126), self.slide, base="#e6d8b4", rough=0.35)
        s.print(art(5.8, .34, scale(True), 110), 5.8, .34, T(0, -.18, 0.126), self.slide, base="#e6d8b4", rough=0.35)
        for y in (1.08, -1.08):
            s.add(box(1.1, 0.14, 0.52, 0.04), steel(), T(1.75, y, 0.05), self.rule)
        s.add(box(0.95, 2.1, 0.05, 0.02), glass(), T(1.75, 0, 0.27), self.rule)
        s.add(box(0.02, 2.0, 0.02, 0.004), mat("#b3231f"), T(1.75, 0, 0.30), self.rule)
        for x in (-1.5, 1.5):
            s.add(tube([(x, 0, 0.5), (x * .55, 3.4, -0.7)], 0.09, 8), wood("#7b4a29", "#4a2915", axis=1), parent=q)
        s.add(tube([(0, 0, -1.9), (0, 3.4, -0.7)], 0.09, 8), wood("#7b4a29", "#4a2915", axis=1), parent=q)
        s.add(box(3.6, 0.14, 0.5, 0.04), wood("#7b4a29", "#4a2915"), T(0, 1.02, 0.25) @ R("z", 13), q)
        # the peg in the gray suit
        v = self.things[2]
        s.add(box(3.1, 1.12, 2.3, 0.1), wood("#4d2c1b", "#2d180e"), T(0, 0.56, 0), v)
        s.add(box(3.35, 0.16, 2.5, 0.06), wood("#4d2c1b", "#2d180e"), T(0, 1.12, 0), v)
        s.add(box(2.7, 0.74, 0.08, 0.04), brass(rough=0.3), T(0, 0.55, 1.17), v)
        s.print(art(2.6, .66, lambda d, w, h, _: d.text((w / 2, h * .5), "J. v. Neumann", font=pil_font(h * .46, CAPRA), fill=(32, 18, 8, 255), anchor="mm"), 150), 2.6, .66, T(0, .55, 1.216), v, base="#e2b454", rough=0.35)
        for x in (-1.24, 1.24):
            s.add(sphere(0.055, 12), brass(), T(x, .55, 1.22), v)
        self.john = Peg(s, T(0, 1.2, 0), v, body="#6d727b", scale=0.94, beanie=False)
        for it in self.john.body.items[1:]:
            it.show = False
        suit(s, self.john.body)
        # last season's nutcrackers
        self.nuts = []
        w, h, d = 3.15, 4.95, 2.5
        face = rect(-w / 2, 0, w / 2, h).difference(rect(-w / 2 + .32, .62, w / 2 - .32, h - 1.02).buffer(.12))
        panel = extrude(face, 0.1, 0.025)
        def lettering(text, size, name, **k):
            def f(dr, W_, H_, _):  # as large as asked, or as large as fits
                q = min(1, W_ * .97 / dr.textlength(text, font=pil_font(H_ * size, name, **k)))
                dr.text((W_ / 2, H_ * .5), text, font=pil_font(H_ * size * q, name, **k), fill=(255, 240, 205, 255), anchor="mm")
            return f
        # all four released in the same September, all four marked deprecated by Artificial Analysis before the year was out
        shelf = (("FABLE 5.1", "RELEASED SEPT 1"), ("GPT-6 ASTRA", "RELEASED SEPT 3"), ("GPT-6 SOL", "RELEASED SEPT 22"), ("OPUS 5.5", "RELEASED SEPT 22"), ("OPUS 5.6", "RESERVED"))
        for i, (x, (model, note)) in enumerate(zip((*self.XS[3:], 32.2), shelf)):
            m = self.things[3 + i] if i < 4 else r.node(T(x, top, -4.1))
            c = ("#23456b", "#2f6b52", "#6b2b4a", "#23456b", "#c08a2c")[i]
            card = paper(c, coat=0.08)
            for a_, p in ((box(w, h, .1, .02), (0, h / 2, -d / 2)), (box(.1, h, d, .02), (-w / 2, h / 2, 0)), (box(.1, h, d, .02), (w / 2, h / 2, 0)), (box(w, .1, d, .02), (0, .05, 0)), (box(w, .1, d, .02), (0, h, 0))):
                s.add(a_, card, T(*p), m)
            s.add(box(w - .2, h - .2, .04, .01), paper("#f0dfae"), T(0, h / 2, -d / 2 + .1), m)
            s.add(panel, card, T(0, 0, d / 2), m)
            s.print(art(2.85, .82, lettering(model, .80, CAPRA), 160), 2.85, .82, T(0, h - .50, d / 2 + .066), m, base=c)
            s.print(art(2.6, .36, lettering(note, .82, SANS, wght=700), 160), 2.6, .36, T(0, .30, d / 2 + .066), m, base=c)
            if i < 4:
                s.add(box(w - .5, h - 1.5, .02, .005), glass(), T(0, 2.25, d / 2 - .08), m)
                self.nuts.append(Nutcracker(s, T(0, .1, -.15), m, 0.375, base=False))
        # stickers, one per exhibit
        st = art(3.1, .88, self._sticker, 150)
        mt = s.printed(st, base="#d3201c", rough=0.38, coat=0.5)
        place = ((0.1, 2.15, .42, 0), (-.5, 2.35, .62, 0), (0, 1.2 + 1.02 * .94, 1.06, .72), *((0, 1.42, 1.40, 0),) * 4)
        tilt = (-9, 21, -7, -11, 8, -8, 10)
        self.stick, self.at = [], []
        flat = bent(2.9, .82, 0)
        for t, (x, y, z, k), ang in zip(self.things, place, tilt):
            m = T(x, y, z) @ R("z", ang)
            self.stick.append((s.add(bent(2.5, .74, k) if k else flat, mt, m, t), m))
            self.at.append(np.array([x, top + y, -4.1 + z]))
        # the hand that does it
        self.arm = n.node()
        shell, dark = plastic("#f2c230", 0.3, coat=0.5), plastic("#26272c", 0.4)
        k = self.arm
        s.add(box(0.86, 0.95, 1.7, 0.16), shell, T(0, 0.25, 1.35), k)
        s.add(box(0.98, 0.42, 0.75, 0.1), dark, T(0, 0.05, 0.42), k)
        s.add(cyl(0.60, 0.5, 0.06), shell, T(-.25, 1.0, 1.35) @ R("z", -90), k)
        s.add(cyl(0.40, 0.56, 0.03), paper("#d3201c"), T(-.28, 1.0, 1.35) @ R("z", -90), k)
        s.add(cyl(0.14, 0.62, 0.02), dark, T(-.31, 1.0, 1.35) @ R("z", -90), k)
        s.add(box(0.46, 1.9, 0.6, 0.14), dark, T(0, -0.95, 1.72) @ R("x", -10), k)
        s.add(tube(smooth_path([(0, -.2, 1.05), (0, -.75, .98), (0, -1.2, 1.2)], 14), 0.07, 8), dark, parent=k)
        hand = k.node(T(0, -0.98, 1.72) @ S(1.12))
        s.add(_glove(), cloth("#f6f4ee", wrap=0.2), parent=hand)
        p, d_ = np.array([0.74, -0.04, 0.52]), np.array([0.80, 0.02, 0.60])
        s.add(lathe(fillet([(0.44, 0), (0.62, 0.05), (0.60, 0.5), (0.45, 0.5)], .05, 3), 40), cloth("#f6f4ee"), along(p, p + d_), hand)
        s.add(cyl(0.72, 0.62, 0.08), paint("#efe6d3", wear=.42), along(p + d_ * .42, p + d_ * 2), hand)
        s.add(torus(0.70, 0.07, 44), brass(), along(p + d_ * 1.05, p + d_ * 2), hand)
        s.add(lathe(fillet([(0, 0), (.68, 0), (.69, .15), (.72, 1.2), (.85, 10.9), (.85, 11), (0, 11)], [0, .05, 0, 0, 0, .05, 0], 4), 48), paint(RED, wear=0.42, axis=1), along(p + d_ * 1.05, p + d_ * 2), hand)
        self.loose = s.add(bent(2.5, .74, 0), mt, T(0, 0.02, 0.02), k)
        # the ledge the words stand on
        s.add(box(16, 2.4, 0.9, 0.08), wood("#3f2517", "#25140b"), T(0, 1.2, -0.75), n)
        w = L(22)
        self.caps = [Caption(s, w[:3], (0, 2.4, -0.62), 1.02, 8.4, "stamp", leave=175.45, parent=n),
                     Caption(s, w[3:], (0, 2.4, -0.62), 1.28, 8.4, "stamp", parent=n)]
        s.panel((-5.0, 9.6, 6.5), (0, 4.3, -4), 5, 4, 6.4, "#ffdcae", n)
        s.panel((7.5, 5.5, 3.5), (0, 4, -4), 2.5, 5, 1.6, "#8fc3e8", n)
        n.items[-1].mask = 0  # its reflection would hide what is in the boxes
        s.bulb((-3, 7.4, -5.8), 0.9, "#ffb768", 0.25, n, hidden=True)
        s.bulb((3.4, 7.4, -5.8), 0.9, "#ffb768", 0.25, n, hidden=True)

    @staticmethod
    def _sticker(d, w, h, im):
        d.rounded_rectangle([0, 0, w - 1, h - 1], h * .16, fill=(206, 24, 22, 255))
        d.rounded_rectangle([h * .07, h * .07, w - h * .07, h * .93], h * .11, outline=(255, 244, 226, 255), width=int(h * .045))
        f = pil_font(h * .56, SANS, wght=700)
        k = w * .86 / d.textlength("DEPRECATED", font=f)
        d.text((w / 2, h * .5), "DEPRECATED", font=pil_font(h * .56 * k, SANS, wght=700), fill=(255, 248, 232, 255), anchor="mm")

    def shutter_at(self, b):
        return 2.0  # the shelf jerks along between bright gaps: smear it, or it strobes

    def play(self, s, b):
        X = keys(b, (170.3, -1.6), (170.5, 0.0, out), (170.98, .1), (171.38, 6.6), (171.8, 6.8), (172.35, 12.1), (173.42, 12.3), (173.82, 16.1),
                 (174.55, 16.4), (174.98, 20.0), (175.86, 20.3), (176.24, 24.1), (176.86, 24.3), (177.24, 28.1), (178.25, 28.9))
        roll = 2.4 * math.sin((b - 171.2) * 0.9)
        A = T(0, 4.4, -4) @ R("z", roll) @ T(0, -4.4, 4)
        self.run.m = A @ T(-X, 0, 0)
        # exhibits jolt when hit
        for i, (t, h) in enumerate(zip(self.things, self.HITS)):
            q = b - h
            j = math.exp(-4.5 * q) * math.cos(17 * q) if q > 0 else 0
            t.m = T(self.XS[i], self.TOP, -4.1) @ R("x", -7 * j) @ R("z", 1.6 * j)
            it, m = self.stick[i]
            it.show = q >= 0
            it.m = m @ S(1 + 0.16 * math.exp(-9 * max(q, 0)))
        q = b - 170.5
        for k, (c, xs, y) in enumerate(self.beads):
            j = 0.5 * math.exp(-1.7 * max(q, 0)) * math.sin(9 * q + k) if q > 0 else 0
            nl = sum(x < 0 for x in xs)
            c.m = np.array([T(x + (max(0, j) if i < nl else min(0, j)) * .6, y, 0) for i, x in enumerate(xs)])
        self.slide.m = T(0.35 + 0.95 * clamp(spring(b - 171.5, 1.4, 4)), 0, 0)
        t = twos(b)
        up = ramp(t, 172.3, 172.8)
        hit = math.exp(-3 * max(0, t - 173)) if t > 173 else 0
        self.john.pose(head=(24 * up * (1 - ramp(t, 172.95, 173.05)), -12 * up + 30 * ramp(t, 173.1, 173.5), 6 * hit), arms=((8 + 40 * hit, 6), (8 + 40 * hit, 6)), squash=0.10 * hit, blink=173 <= t < 173.3, at=self.john.place)
        for i, nt in enumerate(self.nuts):
            h = self.HITS[3 + i]
            sh = ramp(t, h - .02, h + .1) * (1 - .55 * ramp(t, h + .4, h + .9))
            nt.pose(jaw=.95 * sh, look=(20 * (1 - ramp(t, h - .1, h)), 0), spark=.03, arms=((4 + 14 * sh, 0), (4 + 14 * sh, 0)))
        # the hand: wind up, slap, away
        rest = np.array([6.6, 6.6, 1.0])
        pos, ang, lead = rest.copy(), 0.0, 0.2
        self.loose.show = True
        for h, X_, at in zip(self.HITS, self.XS, self.at):
            q = b - h
            if -.55 < q < .5:
                hit = (A @ np.array([X_ - X + at[0], at[1], at[2] + .04, 1]))[:3]
                k = into(ramp(q, -lead, 0), 2) if q < 0 else 1 - out(ramp(q, .08, .36), 2)
                wind = smooth(ramp(q, -.5, -lead)) * (1 - ramp(q, -lead, 0)) if q < 0 else 0
                pos = mix(rest, hit, k) + np.array([.5, .7, .5]) * wind
                ang = 1 - k
                if q >= 0:
                    self.loose.show = q > .4
        bob = 0.10 * math.sin(t * 2.6)
        self.arm.m = T(pos[0], pos[1] + bob * ang, pos[2]) @ R("y", 6 + 26 * ang) @ R("x", -4 + 16 * ang) @ R("z", 24 - 8 * ang)
        for c in self.caps:
            c.frame(b)
        z = smooth(ramp(b, 171, 177.5))
        shake = sum(.045 * math.exp(-9 * (b - h)) * math.sin(60 * (b - h)) for h in self.HITS if b > h)
        return dict(pos=(-.5 + .7 * z, 5.5 + shake, 12.5 - .4 * z), target=(0, 4.82 + shake, -4), fov=25.5, focus=(0, 4.4, -2.7), aperture=0.10)


# ---------------------------------------------------------------- 23 and 24: one world, two compartments

M24 = np.linalg.inv(spot_of(23)) @ spot_of(24)  # door 24's space, seen from door 23
K24 = float(np.cbrt(np.linalg.det(M24[:3, :3])))
W24 = np.linalg.inv(M24)
put = lambda m, p: (m @ np.array([*p, 1.0]))[:3]
SKYBLUE, GRASS = "#6fb3d2", "#5f9440"
ZT, YT, YD = -6.8, 1.0, 0.95  # line of the back straight, height of the sunny track, height of the dark one
ENG = 1.4                     # engine scale in door 23's space
BANG = 180.0


def jag(g, z0, z1, h, teeth=6, deep=0.75):
    """Board from z0 to z1 whose z1 end has been snapped."""
    s = 1 if z1 > z0 else -1
    ys = np.linspace(0, h, teeth * 2 + 1)
    ys[1:-1] += g.uniform(-.3, .3, len(ys) - 2) * h / teeth / 2
    zs = [z1 + s * (g.uniform(.1, deep) if i % 2 else -g.uniform(0, .35)) for i in range(len(ys))]
    return Polygon([(z0, 0)] + list(zip(zs, ys)) + [(z0, h)]).buffer(0)


class Boards:
    """A side wall of planks, whole until something comes through it."""
    HALFW = (0, 1.75, 2.45, 2.15, 2.5, 1.75, 0.8, 0, 0, 0)

    def __init__(self, s, n, x, zc, colors, raw, seed):
        g = np.random.default_rng(seed)
        self.whole, self.broken = n.node(), n.node()
        turn = T(x, 0, 0) @ R("y", -90)
        spikes = []
        for i, w in enumerate(self.HALFW):
            h, y, m = 0.95, 0.95 * i, colors(i)
            full = box(0.4, h - .03, D, 0.03)
            s.add(full, m, T(x, y + h / 2, -D / 2), self.whole)
            if not w:
                s.add(full, m, T(x, y + h / 2, -D / 2), self.broken)
                continue
            for z0, z1, q in ((-D, zc - w * g.uniform(.85, 1.1), 1), (0, zc + w * g.uniform(.85, 1.1), -1)):
                s.add(extrude(jag(g, z0, z1, h - .03), 0.4, 0.03), m, turn @ T(0, y, 0), self.broken)
                s.add(extrude(jag(g, z1 - q * 1.0, z1 + q * .16, h - .10, 7, 1.0), 0.24, 0.02), raw, turn @ T(0, y + .035, 0), self.broken)
                for _ in range(6):
                    a = np.array([x - g.uniform(0, .2), y + g.uniform(.1, .85), z1 + q * g.uniform(-.2, .3)])
                    spikes.append(along(a, a + (-g.uniform(.4, 1.3), g.uniform(-.35, .35), q * g.uniform(0, .8))) @ S(g.uniform(.6, 1.5), g.uniform(.4, 1.25), g.uniform(.5, 1)))
        s.cloud(cyl(0.06, 1, 0.0, 0.004, 5), raw, spikes, self.broken)

    def at(self, burst):
        self.whole.show, self.broken.show = not burst, burst


class Debris:
    """Planks and chips that fly from a hole to places picked in advance."""

    def __init__(self, s, n, hole, rests, mats, seed, chips=120):
        g = np.random.default_rng(seed)
        self.items, self.data = [], []
        shapes = [extrude(jag(g, -g.uniform(.5, 1.2), g.uniform(.4, 1.0), g.uniform(.28, .6)), 0.2, 0.03) for _ in range(6)]
        for i, q in enumerate(rests):
            self.items.append(s.add(shapes[i % 6], mats[i % len(mats)], parent=n))
        self.chips = s.cloud(box(0.22, 0.05, 0.05, 0.01), wood("#e6bd84", "#b98650"), np.repeat(np.eye(4)[None], chips, 0), n)
        for i in range(len(rests) + chips):
            q = rests[i] if i < len(rests) else rests[int(g.integers(len(rests)))] + (g.normal(0, .8), -.05, g.normal(0, .8))
            p = np.array(hole) + (0, g.uniform(-1.6, 2.2), g.uniform(-1.6, 1.6))
            flat = R("y", g.uniform(0, 360)) @ R("x", -90)
            k = 1.0 if i < len(rests) else g.uniform(.5, 1.8)
            self.data.append((p, np.array(q), g.uniform(.45, 1.25), g.uniform(.3, 2.2), g.normal(size=3), g.uniform(300, 900), flat @ S(k)))

    def frame(self, t):
        ms = []
        for p, q, tf, h, ax, sp, flat in self.data:
            u = clamp(t / tf)
            c = p + (q - p) * u
            c[1] = p[1] + (q[1] - p[1]) * u + 4 * h * u * (1 - u)
            ms.append(T(*c) @ R(ax, sp * (1 - u)) @ flat if t > 0 else np.diag([0, 0, 0, 1.0]))
        n = len(self.items)
        for it, m in zip(self.items, ms):
            it.m, it.show = m, t > 0
        self.chips.m = np.array(ms[n:])


def scenery(kind):
    """Painted backdrop: "back" wall or the "tunnel" on the right-hand wall."""
    def f(d, w, h, im):
        for y in range(h):
            t = y / h
            d.line([(0, y), (w, y)], fill=(int(92 + 120 * t), int(166 + 62 * t), int(206 + 22 * t), 255))
        g = np.random.default_rng(4 if kind == "back" else 9)
        if kind == "back":
            cx, cy = w * .22, h * .27
            for i in range(24):
                a = TAU * i / 24
                r0, r1 = h * .115, h * (.20 if i % 2 else .165)
                d.line([(cx + r0 * math.cos(a), cy + r0 * math.sin(a)), (cx + r1 * math.cos(a), cy + r1 * math.sin(a))], fill=(250, 200, 70, 255), width=int(h * .014))
            d.ellipse([cx - h * .095, cy - h * .095, cx + h * .095, cy + h * .095], fill=(252, 206, 78, 255))
        for x, y, r in ((.46, .22, .05), (.72, .15, .06), (.90, .33, .045)) if kind == "back" else ((.25, .16, .05), (.75, .10, .045)):
            for k in range(5):
                q = r * h * (1 - .22 * abs(k - 2))
                X = x * w + (k - 2) * r * h * .95
                d.ellipse([X - q, y * h - q, X + q, y * h + q * .7], fill=(250, 247, 236, 255))
        for j, (c, y0, amp) in enumerate((((132, 176, 150), .50, .07), ((112, 164, 92), .60, .06), ((84, 142, 66), .70, .05))):
            ph = g.uniform(0, 6, 3)
            pts = [(x, h * (y0 - amp * (math.sin(x / w * 5 + ph[0]) + .5 * math.sin(x / w * 11 + ph[1])))) for x in range(0, w + 8, 8)]
            d.polygon(pts + [(w, h), (0, h)], fill=(*c, 255))
            for _ in range(16 if j else 0):
                x = g.uniform(0, w)
                y = h * (y0 - amp * (math.sin(x / w * 5 + ph[0]) + .5 * math.sin(x / w * 11 + ph[1]))) + h * .015
                r = h * g.uniform(.018, .035)
                d.polygon([(x - r, y), (x + r, y), (x, y - 3.2 * r)], fill=(46, 98, 62, 255))
        if kind != "back":  # the tunnel that isn't
            cx, base, r = w * .70, h * .90, h * .205
            top = h * .60
            hill = [(cx + math.cos(a) * w * .36, base - max(0, math.sin(a)) ** .7 * h * .62) for a in np.linspace(0, math.pi, 60)]
            d.polygon(hill + [(cx - w * .36, h), (cx + w * .36, h)], fill=(72, 126, 58, 255))
            for q, c in ((1.24, (206, 196, 176, 255)), (1.0, (18, 15, 20, 255))):
                d.pieslice([cx - r * q, top - r * q, cx + r * q, top + r * q], 180, 360, fill=c)
                d.rectangle([cx - r * q, top - 2, cx + r * q, h], fill=c)
            for a in np.linspace(180, 360, 12):
                a = math.radians(a)
                d.line([(cx + r * math.cos(a), top + r * math.sin(a)), (cx + 1.24 * r * math.cos(a), top + 1.24 * r * math.sin(a))], fill=(120, 108, 94, 255), width=int(h * .008))
            for k in range(1, 6):
                for q in (-1, 1):
                    y = top + (h - top) * k / 6
                    d.line([(cx + q * r, y), (cx + q * 1.24 * r, y)], fill=(120, 108, 94, 255), width=int(h * .008))
            for q in (-1, 1):  # painted rails going nowhere
                d.line([(cx + q * r * .46, h * .90), (cx + q * r * .07, h * .66)], fill=(176, 182, 188, 255), width=int(h * .012))
            for k in range(6):
                t = 1 - .72 ** k
                y, q = h * (.885 - .22 * t), r * (.62 - .52 * t)
                d.line([(cx - q, y), (cx + q, y)], fill=(122, 82, 50, 255), width=max(3, int(h * .02 * (1 - t))))
    return f


class Line:
    """Doors 23 and 24 as one place, so the train can go from one to the other. `n` is door 23's space."""

    def __init__(self, s, n):
        self.s, self.sun, self.dark = s, n.node(), n.node(M24)
        self._track()
        self._sunny()
        self._between(n)
        self._dark()
        self._train(n)
        self._debris(n)
        d = self.dark
        self.sunlight = s.panel((4.5, 10.5, 5.0), (-1, 1.5, -5), 5, 4, 1.0, "#ffe9bd", self.sun)
        self.skylight = s.panel((-5.0, 8.6, 1.5), (1, 2, -6), 6, 3, 2.0, "#bfe2ff", self.sun)
        self.shaft = s.panel((13.2, 7.2, -5.3), (3.0, 1.0, -5.0), 3.0, 2.4, 0.0, "#ffd694", d)
        self.moon = s.panel((-3.0, 8.8, -1.6), (-2, 2, -6), 5, 1.6, 0.0, "#6f93d8", d)
        self.under = s.bulb((-4.0, 0.7, -1.6), 0.0, "#5a86c9", 0.3, d, hidden=True)

    # ---- where everything runs

    def _track(self):
        arc = lambda cx, a0, a1: [(cx + 1.9 * math.cos(a), YT, -4.9 + 1.9 * math.sin(a)) for a in np.radians(np.linspace(a0, a1, 50))]
        line = lambda x0, x1, z, k=40: [(x, YT, z) for x in np.linspace(x0, x1, k)]
        self.d24 = smooth_path([(9.5, YD, -6.45), (7.5, YD, -6.45), (5, YD, -6.38), (2, YD, -6.05), (-1.0, YD, -5.45), (-3.6, YD, -4.85), (-7.5, YD, -4.0)], 160)
        inside = np.array([put(M24, p) for p in self.d24])
        leap = smooth_path([(-8.0, YT, ZT), (-10.4, YT + .35, ZT), (-13.0, YT + .1, ZT), tuple(inside[8])], 60)
        parts = [line(4, -4.3, ZT), arc(-4.3, -90, -270)[1:], line(-4.3, 1.0, -3.0)[1:], arc(1.0, 90, -90)[1:], line(1.0, -8.0, ZT)[1:], leap[1:], inside[9:]]
        self.p = np.concatenate([np.array(q, float) for q in parts])
        self.l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))])
        ends = np.cumsum([len(q) for q in parts]) - 1
        self.front, self.switch = self.l[ends[1]], self.l[ends[2]]
        self.wall = self.l[ends[4]] - 1.66 * ENG
        stop = put(M24, (-1.0, YD, -5.45))
        self.stop = self.l[ends[5] + int(np.argmin(np.linalg.norm(self.p[ends[5]:] - stop, axis=1)))]
        main = np.concatenate([np.array(q, float) for q in (parts[0], parts[1], parts[2], line(1.0, 9.0, -3.0)[1:])])
        self.pm, self.lm = main, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(main, axis=0), axis=1))])

    def go(self, b):
        """Distance run by the engine."""
        ease = lambda x: x
        return keys(b, (178.2, self.front - 5.2, ease), (178.8, self.front + .4, ease), (179.5, self.switch, ease), (BANG, self.wall, lambda x: into(x, 1.25)), (181.9, self.stop, lambda x: out(x, 2)))

    # ---- door 23: a sunny day

    def _sunny(self):
        s, n = self.s, self.sun
        r = Room(s, back=paint(SKYBLUE), floor=wood("#8a5c36", "#5b3a20"), sides=paint(SKYBLUE, wear=.3), parent=n)
        r.left.show = False
        s.print(art(17, 9.2, scenery("back"), 60), 17, 9.2, T(0, 4.6, -9.96), n, rough=.6)
        s.print(art(10, 9.0, scenery("tunnel"), 70), 10, 9.0, T(7.97, 4.5, -5) @ R("y", -90), n, rough=.6)
        blue, green = paint(SKYBLUE, wear=.35, axis=2), paint("#6fa353", wear=.35, axis=2)
        pine = wood("#edc68e", "#c08d55", axis=0, rough=.7, coat=0)
        self.wall23 = Boards(s, n, -8.2, ZT, lambda i: green if i < 4 else blue, pine, 23)
        run = np.concatenate([self.pm[::4], self.p[(self.p[:, 0] > -8.1)][::4]])[:, [0, 2]]

        def ground(U, V):
            d = np.sqrt(((np.stack([U, V], -1)[..., None, :] - run) ** 2).sum(-1)).min(-1)
            far = np.clip((d - 1.05) / 1.3, 0, 1)
            far = far * far * (3 - 2 * far)
            h = 2.3 * np.exp(-((U - 5.6) ** 2 / 7 + (V + 9.4) ** 2 / 3)) + 1.5 * np.exp(-((U + 1.5) ** 2 / 9 + (V + 9.9) ** 2 / 2)) + .35 + .12 * np.sin(U * 1.7 + V)
            return YT - .03 + far * h
        self.ground = ground
        s.add(sheet(lambda U, V: (U, ground(U, -V), -V), 150, 90, (-8, 8), (1.25, 10)), felt(GRASS), parent=n)
        s.add(box(16, YT - .02, .3, .03), wood("#5e3b22", "#3a2212"), T(0, YT / 2 - .02, -1.35), n)
        steel_ = steel()
        ties = wood("#7a5232", "#4a2f1a")
        rails(s, self.pm[(np.arange(len(self.pm)) % 6 == 0)], 0.9 * ENG * .72, n, .62, steel_, ties)
        hair = np.array([(1.0 + 1.9 * math.cos(a), YT, -4.9 + 1.9 * math.sin(a)) for a in np.radians(np.linspace(80, -90, 24))])
        rails(s, hair, 0.9 * ENG * .72, n, .62, steel_, ties)
        # trees, cottage, sheep, flowers
        g = np.random.default_rng(8)
        gy = lambda x, z: float(ground(np.array([[x]]), np.array([[z]]))[0, 0])
        for x, z, h in ((6.9, -8.4, 2.3), (5.4, -8.9, 2.8), (4.2, -8.4, 1.9), (-2.4, -8.9, 2.2), (-1.1, -9.2, 2.7), (0.4, -9.0, 1.9), (-6.6, -9.1, 2.0), (6.9, -5.6, 1.9), (5.9, -6.6, 2.2), (-3.4, -4.9, 1.2), (0.6, -5.0, 1.15)):
            y = gy(x, z)
            c = paint(("#2f6b3f", "#3f8048", "#28583a")[int(g.integers(3))], wear=.5, axis=1)
            s.add(cyl(.1 * h / 2, h * .3, .02), wood("#7a5232", "#4a2f1a", axis=1), T(x, y - .05, z), n)
            for k in range(3):
                s.add(cyl(h * (.27 - .06 * k), h * .42, .04, .02, 32), c, T(x, y + h * (.2 + .24 * k), z), n)
        cot = n.node(T(4.6, gy(4.6, -5.9), -5.9) @ R("y", -24))
        s.add(box(1.7, 1.2, 1.3, .06), paint(CREAM, wear=.6), T(0, .6, 0), cot)
        for q in (-1, 1):
            s.add(box(1.2, .14, 1.7, .04), paint(RED, wear=.6), T(q * .44, 1.52, 0) @ R("z", -q * 40), cot)
        s.add(extrude(Polygon([(-.8, 0), (.8, 0), (0, .68)]), 1.24, .02), paint(CREAM, wear=.4), T(0, 1.18, 0), cot)
        s.add(box(.34, .62, .06, .02), paint("#23566b"), T(-.35, .33, .66), cot)
        s.add(box(.36, .34, .06, .02), glow("#ffd27a", 1.2), T(.4, .66, .65), cot)
        self.sheep = []
        for x, z, a in ((-2.2, -4.7, 30), (-1.2, -5.2, -30), (-0.35, -4.7, 60)):
            q = n.node(T(x, gy(x, z), z) @ R("y", a))
            s.add(join([sphere(.17, 14).at(T(*p)) for p in ((0, .42, 0), (.15, .45, .08), (-.15, .45, .06), (.0, .52, .1), (0, .5, -.18), (.13, .42, -.2), (-.13, .42, -.2), (.14, .34, -.05), (-.14, .34, -.05), (0, .36, .16))]), felt("#f5efe0"), parent=q)
            for lx, lz in ((-.12, .14), (.12, .14), (-.12, -.18), (.12, -.18)):
                s.add(cyl(.035, .26, .005, seg=8), mat("#2a2320"), T(lx, 0, lz), q)
            hd = q.node(T(0, .56, .26))
            s.add(sphere(.115, 16, .9, 1, 1.25), mat("#2a2320", .5), parent=hd)
            for e in (-.05, .05):
                s.add(sphere(.026, 8), enamel("#ffffff"), T(e, .04, .115), hd)
            self.sheep.append(hd)
        fl = []
        while len(fl) < 170:
            x, z = g.uniform(-7.8, 7.8), g.uniform(-9.6, -1.6)
            if np.sqrt(((run - (x, z)) ** 2).sum(1)).min() > .95:
                fl.append(T(x, gy(x, z) + .06, z))
        s.cloud(sphere(.065, 8), mat("#ffffff", .6), fl, n, np.array([rgb((CREAM, "#f4c542", "#e2574c", "#f0f0ff")[i % 4]) for i in range(170)]))
        # signal: the arm drops on "Sharp"
        sg = n.node(T(5.0, YT, -1.95))
        s.add(cyl(.3, .22, .05), iron(), parent=sg)
        s.add(cyl(.11, 4.6, .02), paint("#efe6d3", wear=.6, axis=1), parent=sg)
        s.add(sphere(.17), brass(), T(0, 4.7, 0), sg)
        self.sem = sg.node(T(0, 4.05, .16))
        s.add(box(1.9, .42, .07, .03), paint(RED, wear=.5), T(-.85, 0, 0), self.sem)
        s.add(box(.2, .43, .075, .02), paint(CREAM), T(-1.45, 0, 0), self.sem)
        self.eye = s.add(sphere(.17, 20), glow("#66ff9a", 5, camera_only=True), T(.28, 0, .02), self.sem)
        lv = n.node(T(3.75, YT, -1.85))
        s.add(box(.9, .28, .5, .06), iron(), T(0, .14, 0), lv)
        self.lever = lv.node(T(0, .2, 0))
        s.add(join(cyl(.065, 1.55, .02, seg=12), sphere(.17, 20).at(T(0, 1.6, 0))), steel(), parent=self.lever)
        s.add(sphere(.19, 20), enamel(RED), T(0, 1.6, 0), self.lever)
        # the switch: two blades and a board that flips on "left"
        self.blades = [s.add(tube(smooth_path([(-.9, YT + .16, -3 + q), (.6, YT + .16, -3 + q), (1.5, YT + .16, -3 + q)], 12), .045, 8), steel(rough=.15), parent=n) for q in (-.36, .36)]
        bd = n.node(T(1.7, YT, -1.9))
        s.add(cyl(.07, 1.5, .02), iron(), parent=bd)
        self.board = bd.node(T(0, 2.05, 0))

        def arrow(left):
            def f(d, w, h, _):
                d.ellipse([w * .02, h * .02, w * .98, h * .98], fill=(250, 240, 214, 255))
                d.ellipse([w * .08, h * .08, w * .92, h * .92], fill=(28, 74, 112, 255) if not left else (190, 40, 30, 255))
                c, k = (255, 246, 224, 255), int(w * .11)
                if left:
                    d.line([(w * .66, h * .78), (w * .66, h * .42), (w * .40, h * .42)], fill=c, width=k, joint="curve")
                    d.polygon([(w * .42, h * .20), (w * .42, h * .64), (w * .16, h * .42)], fill=c)
                else:
                    d.line([(w * .22, h * .5), (w * .62, h * .5)], fill=c, width=k)
                    d.polygon([(w * .58, h * .27), (w * .58, h * .73), (w * .84, h * .5)], fill=c)
            return f
        s.add(cyl(.72, .1, .03), paint(CREAM, wear=.6), T(0, 0, -.05) @ R("x", 90), self.board)
        s.print(art(1.36, 1.36, arrow(False), 120), 1.36, 1.36, T(0, 0, .058), self.board)
        s.print(art(1.36, 1.36, arrow(True), 120), 1.36, 1.36, T(0, 0, -.058) @ R("y", 180), self.board)

    # ---- the thickness of the calendar

    def _between(self, n):
        s = self.s
        x0, x1 = put(M24, (8.4, 0, 0))[0], -8.4
        raw = wood("#a57a4c", "#6d4a2b", axis=1, rough=.75, coat=0)
        c, w = (x0 + x1) / 2, x1 - x0
        s.add(box(w, .3, 10, .03), wood("#7d5836", "#4f351f", rough=.8, coat=0), T(c, -.5, -5), n)
        s.add(box(w, 11, .3, .03), wood("#7d5836", "#4f351f", axis=1, rough=.8, coat=0), T(c, 4.5, -10.3), n)
        s.add(box(w, .3, 10, .03), raw, T(c, 9.6, -5), n)
        for x, z in ((x1 - 1.4, -9.4), (x1 - 4.6, -9.4), (x1 - 1.4, -2.6), (x1 - 4.6, -2.6)):
            s.add(box(.7, 10, .9, .05), raw, T(x, 4.5, z), n)
        s.add(box(w, .7, .5, .05), wood("#a57a4c", "#6d4a2b", rough=.75, coat=0), T(c, 7.2, -9.5), n)
        for i, col in enumerate((RED, "#d99a2b", "#1f5a5c")):  # wiring
            s.add(tube(smooth_path([(x1, 6.4 - .3 * i, -9.0), (c + 1, 5.6 - .4 * i, -8.8), (c - 1, 6.1 - .3 * i, -9.0), (x0, 5.5 - .2 * i, -8.9)], 40), .06, 8), plastic(col), parent=n)
        s.print(art(3, 1.1, lambda d, w, h, _: d.text((w / 2, h / 2), "DO NOT DRILL", font=pil_font(h * .55, BRUSH), fill=(60, 30, 20, 255), anchor="mm"), 90), 3, 1.1, T(c, 4.0, -10.13) @ R("z", 4), n, base="#8a643f")

    # ---- door 24: nobody opened this yet

    def _dark(self):
        s, n = self.s, self.dark
        wall = wood("#3a3442", "#241f2c", axis=0, rough=.7, coat=.05)
        r = Room(s, back=wall, floor=wood("#4a3a38", "#2a2022", rough=.55), sides=wood("#3a3442", "#241f2c", axis=2, rough=.7, coat=.05), parent=n)
        r.right.show = False
        side = wood("#453a45", "#29222d", axis=2, rough=.7, coat=.05)
        self.wall24 = Boards(s, n, 8.2, -6.45, lambda i: side, wood("#f0ca92", "#c4925a", axis=0, rough=.7, coat=0), 24)
        # wainscot rails so the back wall isn't bare
        for y in (0.35, 3.6, 8.75):
            s.add(box(16, .3, .16, .04), wood("#2e2835", "#1c1822"), T(0, y, -9.9), n)
        # the old line: ballast, rails, ties
        p = self.d24
        d = np.gradient(p, axis=0)
        x = np.cross(d, (0, 1, 0))
        x /= np.linalg.norm(x, axis=1, keepdims=True)

        def bank(U, V):
            i = np.clip((U * (len(p) - 1)).astype(int), 0, len(p) - 1)
            o = (V - .5) * 3.5
            c = p[i] + x[i] * o[..., None]
            h = np.clip((1.72 - np.abs(o)) / .62, 0, 1)
            return c[..., 0], h * (YD - .02) + .03 * np.sin(U * 90 + V * 40) * h, c[..., 2]
        s.add(sheet(bank, 120, 26), plaster("#55505a", "#37323c"), parent=n)
        g = np.random.default_rng(24)
        st = []
        for _ in range(900):
            i, o = int(g.integers(0, 150)), g.uniform(-1.55, 1.55)
            c = p[i] + x[i] * o
            st.append(T(c[0], min(1, (1.72 - abs(o)) / .62) * YD, c[2]) @ R(g.normal(size=3), g.uniform(0, 360)) @ S(*g.uniform(.05, .13, 3)))
        v = g.uniform(.6, 1.3, 900)
        s.cloud(box(1.6, 1.6, 1.6, .3, 1), plaster("#6d6870", "#4a4650"), st, n, np.stack([v, v, v], 1))
        rails(s, p[::8], 0.9 * ENG * .72 / K24, n, .6, steel(rough=.2, wear=.6), wood("#54402f", "#2f2219"))
        # ties left in a pile. Words stand on it.
        for j, (y, k) in enumerate(((.2, 3), (.6, 2), (1.0, 2), (1.4, 1))):
            for i in range(k):
                s.add(box(.36, .38, 3.5 - .1 * j, .05), wood(("#6a4a30", "#5b4029", "#73533a")[(i + j) % 3], "#33231a", axis=2, rough=.75, coat=0), T(.0 + (i - (k - 1) / 2) * .42, y, -2.45) @ R("y", (-6, -10, -8, -8)[j]), n)
        # chalkboard: a pair, and a pointer to nothing

        def chalk(d, w, h, im):
            g = np.random.default_rng(3)
            c = (238, 238, 226, 255)
            for _ in range(60):
                x, y = g.uniform(0, w), g.uniform(0, h)
                d.line([(x, y), (x + g.uniform(-.2, .2) * w, y + g.uniform(-.05, .05) * h)], fill=(255, 255, 255, 10), width=int(h * .05))
            k = int(h * .018)
            x0, x1, x2, y0, y1 = w * .07, w * .34, w * .61, h * .16, h * .56
            for a, b_ in (((x0, y0), (x2, y0 + 6)), ((x2, y0 + 4), (x2 - 5, y1)), ((x2, y1), (x0, y1 - 5)), ((x0, y1), (x0 + 5, y0)), ((x1, y0), (x1 + 4, y1))):
                d.line([a, b_], fill=c, width=k)
            f = pil_font(h * .27)
            d.text(((x0 + x1) / 2, (y0 + y1) / 2), "car", font=f, fill=(255, 206, 112, 255), anchor="mm")
            d.text(((x1 + x2) / 2, (y0 + y1) / 2), "cdr", font=f, fill=c, anchor="mm")
            y = (y0 + y1) / 2 + 4
            d.line([(x2, y), (w * .87, y + 6)], fill=c, width=k)
            d.line([(w * .82, y - h * .07), (w * .875, y + 6), (w * .82, y + h * .08)], fill=c, width=k, joint="curve")
            d.text((w * .945, y), "?", font=pil_font(h * .24, BRUSH), fill=(238, 238, 226, 120), anchor="mm")
            m = (x0 + x1) / 2  # the car, drawn by someone in a hurry
            d.line([(m, y1), (m, h * .70)], fill=c, width=k)
            d.line([(m - h * .045, h * .655), (m, h * .70), (m + h * .045, h * .655)], fill=c, width=k)
            d.rectangle([m - w * .055, h * .77, m + w * .05, h * .87], outline=c, width=k)
            d.rectangle([m + w * .02, h * .70 + 8, m + w * .05, h * .87], outline=c, width=k)
            d.line([(m - w * .035, h * .77), (m - w * .035, h * .72)], fill=c, width=k * 2)
            for q in (-.035, 0, .035):
                d.ellipse([m + w * q - h * .03, h * .86, m + w * q + h * .03, h * .92], outline=c, width=k)
        bd = n.node(T(3.3, 6.15, -9.75) @ R("z", -1.2))
        s.add(box(7.7, 4.1, .2, .05), wood("#8a5a34", "#55341c"), parent=bd)
        s.print(art(7.2, 3.6, chalk, 110), 7.2, 3.6, T(0, 0, .105), bd, base="#1f302c", rough=.85)
        s.add(box(3.0, .14, .4, .03), wood("#8a5a34", "#55341c"), T(0, -2.05, .25), bd)
        for i, c in enumerate(("#f3f1e6", "#ffce70")):
            s.add(cyl(.06, .6, .01, seg=10), mat(c, .9), T(-.5 + .8 * i, -1.92, .28) @ R("z", 90), bd)
        # it was waiting here
        self.nut = Nutcracker(s, T(-6.0, YD - .05, -4.35) @ R("y", 74), n, 0.78, base=False)
        # Peg, train engineer
        self.peg = Peg(s, T(2.35, 0, -2.75), n, scale=0.86, beanie=False)
        h, cap = self.peg.head, cloth("#27405e")
        s.add(lathe(fillet([(.70, 0), (.77, 0), (.79, .30), (.98, .52), (.86, .74), (0, .82)], [0, .04, .08, .14, .2, 0], 5), 56), cap, T(0, .95, -.05) @ R("x", -8), h)
        s.add(torus(.78, .035, 48), brass(), T(0, 1.18, -.03) @ R("x", -8), h)
        vis = Polygon([(.78 * math.cos(a), .78 * math.sin(a) + .02) for a in np.linspace(.2, math.pi - .2, 24)] + [(.72 * math.cos(a), .42 * math.sin(a)) for a in np.linspace(math.pi - .3, .3, 24)]).buffer(.03)
        s.add(extrude(vis, .06, .02), enamel("#15161a"), T(0, .98, .22) @ R("x", 72), h)
        s.add(extrude(star(.17, .08, 6), .05, .015), brass(), T(0, 1.24, .79) @ R("x", -8), h)
        self.lan = self.peg.arms[0].node(T(0, -1.22, 0.05))
        s.add(torus(.24, .025, 28, 8), brass(), T(0, -.12, 0) @ R("x", 90), self.lan)
        for y, r in ((-.42, .24), (-1.08, .28)):
            s.add(cyl(r, .14, .03, r * .8), iron(), T(0, y, 0), self.lan)
        s.add(cyl(.21, .56, .02), glass(), T(0, -.96, 0), self.lan)
        s.add(sphere(.10, 14, 1, 1.6, 1), glow("#ffc36a", 22, camera_only=True), T(0, -.72, 0), self.lan)
        self.lantern = s.bulb((0, -.72, .1), 0.0, "#ffab55", .14, self.lan, hidden=True)

    # ---- the rolling stock

    def _train(self, n):
        s = self.s
        self.train = Train(s, 2, n)
        e = self.train.cars[0]
        self.beam = s.bulb((0, 1.0, 1.72), 0.0, "#ffe2a8", .13, e, hidden=True, spot=(13, 27), aim=(0, 0, 1))
        plate = art(1.4, .62, lambda d, w, h, _: (d.rounded_rectangle([h * .07, h * .07, w - h * .07, h * .93], h * .12, outline=(40, 22, 8, 255), width=int(h * .05)),
                                                  d.text((w / 2, h * .45), "car", font=pil_font(h * .80), fill=(34, 18, 6, 255), anchor="mm")), 170)
        for q in (1, -1):
            m = T(q * .60, 1.02, .42) @ R("y", 90 * q)
            s.add(box(1.5, .72, .08, .03), brass(), m, e)
            s.print(plate, 1.4, .62, m @ T(0, 0, .045), e, base="#e6b850", rough=.32)
        for i, w in enumerate(self.train.cars[1:]):
            for j, (x, z, c) in enumerate(((0, -.5, RED), (.05, .45, "#2f6b52"))):
                gift(s, .72, .6 + .15 * j, .7, T(x, .52, z) @ R("y", 12 * j - 6 + 9 * i), w, (c, "#3d7ea6")[(i + j) % 2], CREAM)
        # what is left of the coupling: a chain that ends, and a tag
        s.add(join(box(.3, .3, .1, .04), cyl(.05, .56, .01).at(T(0, 0, -.02) @ R("x", -90))), brass(), T(0, 1.42, -1.31), e)
        self.chain = [e.node(T(0, 1.42, -1.82))]
        link = tube(smooth_path([(-.075, .0, 0), (-.075, -.17, 0), (0, -.25, 0), (.075, -.17, 0), (.075, .0, 0), (0, .08, 0)], 28, closed=True), .032, 8, closed=True)
        for i in range(4):
            c = self.chain[-1]
            s.add(link if i < 3 else tube(smooth_path([(-.075, .06, 0), (-.085, -.1, 0), (-.17, -.24, 0)], 12), .032, 8), steel(wear=.6), R("y", 90 * (i % 2)), c)
            self.chain.append(c.node(T(0, -.24, 0)))
        self.tag = self.chain[3].node()
        card = Polygon([(-.5, -.62), (.5, -.62), (.5, .08), (.28, .28), (-.28, .28), (-.5, .08)])
        t = self.tag.node()
        s.add(extrude(card, .03, .008), paper("#f3e6c6"), parent=t)
        s.print(art(.96, .60, lambda d, w, h, _: d.text((w / 2, h * .48), "nil", font=pil_font(h * .82), fill=(150, 26, 22, 255), anchor="mm"), 200), .96, .60, T(0, -.26, .02), t, base="#f3e6c6")
        s.add(torus(.06, .02, 20, 8), brass(), T(0, .14, .01) @ R("x", 90), t)
        self.tagcard = t

    def _debris(self, n):
        s, g = self.s, np.random.default_rng(5)
        rest = []
        p = self.d24
        while len(rest) < 44:
            q = np.array([g.uniform(-4.5, 7.6), .10, g.uniform(-9.4, -1.6)])  # clear of the track, the pile, the words and whoever stands there
            if np.linalg.norm(p[:, [0, 2]] - q[[0, 2]], axis=1).min() < 2.3 or abs(q[0]) < 1.4 and q[2] > -5 or math.hypot(q[0] + 3.75, q[2] + 2.75) < 2.1:
                continue
            rest.append(q)
        pine = wood("#edc68e", "#c08d55", rough=.7, coat=0)
        dark = wood("#4a3e4a", "#2c2530", rough=.7, coat=.05)
        self.fly2 = Debris(s, self.dark, (8, 3.0, -6.45), rest, (pine, dark, pine), 6, 160)
        gap = [np.array([g.uniform(-14.4, -9.2), -.25, z]) for z in g.uniform(-9.3, -3.2, 20)]
        self.fly1 = Debris(s, n, (-8.3, 3.2, ZT), gap, (paint(SKYBLUE, wear=.8), pine, paint("#6fa353", wear=.8)), 7, 90)

    # ---- everything, at beat b

    def pose(self, b):
        s, t = self.s, twos(b)
        d = self.go(b)
        sharp = back(ramp(b, 178.42, 178.62), 2.5)
        self.sem.m = T(0, 4.05, .16) @ R("z", 42 * sharp)
        self.lever.m = T(0, .2, 0) @ R("z", -32 + 64 * sharp)
        left = back(ramp(b, 179.36, 179.52), 2)
        self.board.m = T(0, 2.05, 0) @ R("y", 180 * left)
        for it in self.blades:
            it.m = T(-.9, 0, -3) @ R("y", 7 * left) @ T(.9, 0, 3)
        for i, hd in enumerate(self.sheep):
            hd.m = T(0, .56, .26) @ R("y", keys(t, (178.6, -50), (179.4, 60), (179.7, 60), (180, -70))) @ R("x", -22 * ramp(t, 180, 180.2))
        # engine
        m = on_rail(self.p, self.l, d, .19)
        lean = 13 * math.sin(math.pi * ramp(b, 179.45, 179.85))
        hop = .16 * abs(math.sin((b - 180.7) * 9)) * math.exp(-3 * (b - 180.7)) if b > 180.7 else 0
        endo = 15 * out(ramp(b, 181.75, 181.98), 2) * (1 - into(ramp(b, 182.25, 182.6), 2))
        endo += -2.5 * math.exp(-6 * (b - 182.6)) * math.sin(18 * (b - 182.6)) if b > 182.6 else 0
        c = m @ T(0, hop, 0) @ R("z", lean) @ T(0, 0, .85 * ENG) @ R("x", endo) @ T(0, 0, -.85 * ENG) @ S(ENG)
        self.train.cars[0].m = c
        self.train.roll(d / ENG)
        # the cars keep going straight, into a tunnel made of paint
        for i, w in enumerate(self.train.cars[1:]):
            gap = 2.62 * ENG * (i + 1) + .1
            hit = (179.95, 180.12)[i]
            at0 = self.switch - gap
            x = self.lm[-1] - 1.0 - (1.55, 4.55)[i]
            dw = d - gap if b < 179.5 else keys(b, (179.5, at0, lambda x: x), (hit, x, lambda x: x), (hit + .35, x - (.55, .4)[i], lambda x: out(x, 2)))
            q = b - hit
            tip = (26 * clamp(spring(q, .9, 3.2)) if i == 1 else 7 * math.exp(-4 * q) * math.sin(14 * q)) if q > 0 else 0
            w.m = on_rail(self.pm, self.lm, dw, .19) @ T(0, 0, ENG) @ R("x", tip) @ T(0, 0, -ENG) @ S(ENG)
        sw = 22 * math.exp(-.35 * max(0, b - 182)) * math.sin(b * 5.2) + 3 * math.sin(b * 1.7)
        for i, q in enumerate(self.chain):
            q.m = (T(0, 1.42, -1.82) if i == 0 else T(0, -.24, 0)) @ R("x", (sw if i == 0 else sw * .35) + (-30 if b < 181.9 else 0) * (i == 0))
        self.tag.m = T(.09, .06, 0) @ R("y", 90)
        self.tagcard.m = R("z", 22 - .5 * sw) @ S(.86) @ T(.06, -.14, 0)
        # walls
        two = 180.36
        self.wall23.at(b >= BANG)
        self.wall24.at(b >= two)
        self.fly1.frame(b - BANG)
        self.fly2.frame(b - two)
        # the one who was waiting
        on = ramp(b, 182.85, 183.08)
        grin = ramp(t, 183.35, 183.6)
        after = smooth(ramp(t, 186.6, 187.4))
        blink = 0 if 191.0 < t < 191.15 else 1
        self.nut.pose(jaw=.26 * grin * (1 - .4 * after), head=(0 - 22 * after, 8 - 15 * grin * (1 - .5 * after), 5 * back(ramp(t, 184.3, 184.6)) * (1 - after)), spark=(1.0 - .72 * after) * on * blink,
                      arms=((6, 0), (6, 0)), look=(0 - 8 * after, 0))
        # the engineer comes around behind his engine, takes the track in one jump, just clear of its nose, and looks back
        w = ramp(t, 186.55, 187.5)
        x, y, z = mix(-3.9, -3.75, w) - .15 * math.sin(math.pi * w), 0, mix(-7.7, -2.75, w)
        face = keys(t, (187.4, 10), (187.9, 30), (188.2, 64, lambda x: back(x, 1.2)))
        sad = smooth(ramp(t, 194.1, 194.8))
        reach = smooth(ramp(t, 193.0, 193.5)) * (1 - sad)
        nod = 6 * math.sin(t * 2) * ramp(t, 189, 190) * (1 - ramp(t, 192.5, 193))
        self.peg.pose(head=(keys(t, (187.2, 0), (187.5, -20), (189.2, 14), (192.5, 0), (193.2, 16)), 24 * sad + nod, 0), arms=((22, 50 - 8 * sad), (10 + 20 * reach, 10 + 78 * reach)), at=T(x, y, z) @ S(.86) @ R("y", face),
                      hop=2.9 * math.sin(w * math.pi) ** .7 if 0 < w < 1 else 0, lean=-3 * reach)
        self.peg.root.show = b > 186.2
        plumb = np.eye(4)
        plumb[:3, :3] = self.peg.arms[0].m[:3, :3].T
        self.lan.m = T(0, -1.22, 0.05) @ plumb @ R("z", 7 * math.sin(t * 3.1))  # hangs straight down, whatever the arm does
        # light
        dusk = 1 - .93 * smooth(ramp(b, 193.2, 195.2))
        inside = ramp(b, 180.4, 181.2)
        self.sunlight.power, self.skylight.power = 13.0 * dusk, 3.6 * dusk
        self.shaft.power = 16.0 * ramp(b, 180.4, 180.8) * dusk * keys(b, (181, .45), (182.7, .45), (183.2, 1))
        self.beam.power = (0 if b < 179.9 else keys(b, (180, 1.2), (182.6, 1.0), (183, .85), (186, .7), (187.5, .30), (193, .30), (195, .12)))
        up = math.radians(keys(b, (181.9, -6), (182.45, -8), (183.0, 43, lambda x: back(x, 1.0)), (186.2, 43), (187.4, 20)))
        self.beam.axis = (0, math.sin(up), math.cos(up))
        self.moon.power = 2.4 * inside * keys(b, (181, .10), (182.7, .10), (183.1, .55), (185.6, .75), (186.8, 1)) * mix(1, .72, 1 - dusk)
        self.under.power = .10 * inside
        self.lantern.power = .75 * ramp(b, 186.6, 187.2) * flicker(b) * (1 - .55 * smooth(ramp(b, 193.5, 195.3)))
        s.fog = tuple(np.array((.0055, .0055, .0060)) * inside)

    def camera(self, b):
        """Camera in door 24's space, from the moment it is through the wall."""
        o = lambda p: tuple(put(W24, p))
        e = 186.86
        pos = flight(b, (180.3, o((2.0, 5.5, 17.2))), (180.6, o((1.4, 4.9, 4.5))), (180.88, o((-3.2, 4.2, -5.4))), (181.15, o((-8.6, 3.6, -6.8))), (181.6, o((-13.6, 3.35, -6.8))),
                     (182.05, (5.7, 2.45, -3.4)), (182.7, (4.3, 1.95, -2.15)), (185.95, (3.35, 1.85, -1.95)), (186.35, (1.2, 3.6, 7.0)), (e, (-1.9, 5.6, 17.9)), (190, (-1.7, 5.5, 17.5)), (195.6, (-.9, 5.3, 16.6)))
        tgt = flight(b, (180.3, o((-2.0, 3.7, -5.2))), (180.6, o((-6.8, 3.4, -6.8))), (180.88, o((-12, 3.0, -6.8))), (181.15, o((-19, 2.2, -6.7))), (181.6, o((-23.5, 2.4, -6.5))),
                     (182.05, (-4.0, 2.5, -4.6)), (182.7, (-6.0, 4.0, -4.15)), (185.95, (-6.0, 4.25, -4.15)), (186.35, (-2.6, 3.8, -4.6)), (e, (.25, 3.8, -4.6)), (190, (.35, 3.8, -4.6)), (195.6, (.6, 3.7, -4.8)))
        fov = float(flight(b, (180.3, 25.5), (180.6, 33), (180.88, 42), (181.6, 46), (182.85, 45), (185.95, 44), (186.35, 34), (e, 25.8), (195.6, 25.8)))
        foc = flight(b, (180.3, o((0, 2.5, -2.8))), (181.15, o((-14.5, 2, -6.8))), (182.25, (-1.5, 2, -4)), (183, (-3.4, 3, -3.6)), (185.95, (-2.4, 3, -3.4)), (186.35, (-1, 2, -2.5)), (e, (0, 2, -3.0)), (195.6, (0, 2, -4.4)))
        ap = float(np.interp(b, [180.3, 181, 182.5, 186, 186.8], [.10 / K24, .04, .022, .022, .12]))
        return dict(pos=pos, target=tgt, fov=fov, focus=foc, aperture=ap)


class Left(Door):
    """Sharp left turn and there you are: the train goes through the wall, into a door nobody has opened."""
    n, span = 23, (178.25, 186.0)
    whip_out = 0
    slices = 6
    look = dict(ev=0.12)

    def slices_at(self, b):
        return self.slices if b < 183.2 else 1

    def set(self, s, n):
        self.line = Line(s, n)
        w = L(23)
        d = self.line.dark
        self.caps = [Caption(s, w[:3], (-1.0, 0, -0.72), 1.8, 11.0, "pop", parent=n),
                     Caption(s, w[3:4], put(W24, (-15.0, .98, ZT + .1)), 1.55, 4, "pop", leave=182.0, parent=d, turn=R("y", 90)),
                     Caption(s, w[4:5], (0, 1.61, -2.45), 1.2, 3.3, "pop", parent=d, turn=R("y", 82), depth=.22, leave=183.0),
                     Caption(s, w[5:], (0, 1.61, -2.05), 1.2, 3.1, "pop", parent=d, turn=R("y", 82), depth=.22, leave=186.2)]
        self.front = [L_.p for L_ in self.room]

    def play(self, s, b):
        self.line.pose(b)
        for c in self.caps:
            c.frame(b)
        # late in the shot the living room is seen from the next door over, and that door starts to open
        late = b > 181.5
        for lamp, p in zip(self.room, self.front):
            lamp.p = tuple(put(M24, p)) if late else p
        self.house.doors[24].m = T(-W / 2 + .08, .08, .3) @ R("y", -Lonely.angle(b))
        if b < 180.3:
            k = smooth(ramp(b, 178.6, 180.0))
            pos, tgt = mix((-1.0, 5.6, 18.4), (2.0, 5.5, 17.2), k), mix((.5, 3.9, -4), (-2.0, 3.7, -5.2), k)
            c = dict(pos=pos, target=tgt, fov=25.5, focus=(0, 2.5, -2.8), aperture=.10)
        else:
            c = self.line.camera(b)
            c = {**c, "pos": put(M24, c["pos"]), "target": put(M24, c["target"]), "focus": put(M24, c["focus"]), "aperture": c["aperture"] * K24}
        for h, a in ((BANG, .34), (180.36, .16), (181.9, .10)):
            if b > h:
                k = a * math.exp(-5 * (b - h))
                c["pos"] = np.asarray(c["pos"]) + (0, k * math.sin(55 * (b - h)), 0)
                c["target"] = np.asarray(c["target"]) + (0, k * math.sin(55 * (b - h) + .5), 0)
        return c


class Lonely(Door):
    """Without a single cdr: the engine is a `car`, its coupling ends in nil, and the letters roll away."""
    n, span = 24, (186.0, 195.6)
    whip_in = 0
    opens, swing = -0.35, 0.75
    look = dict(ev=0.12)

    @classmethod
    def angle(cls, b):
        return 128 * back(ramp(b, cls.span[0] + cls.opens, cls.span[0] + cls.opens + cls.swing), 0.9)

    def set(self, s, n):
        self.line = Line(s, n.node(W24))
        w = L(24)
        self.caps = [Caption(s, w[:3], (.1, 0, -.42), 1.75, 12.6, "rise", leave=190.1, parent=n)]
        # c, d and r come as cars
        self.cdr = Caption(s, w[3:], (0, 0, 0), 2.75, 9, "none", parent=n, depth=.42)
        self.cars = []
        for i in range(3):
            q = n.node()
            s.add(box(1.0, .2, 1.62, .05), paint(("#7c2f3a", "#2c5f86", "#2f6b52")[i], wear=.6, axis=2), T(0, .46, 0), q)
            ws = []
            for z in (-.48, .48):
                for x in (-.44, .44):
                    k = q.node(T(x, .17, z))
                    s.add(join(cyl(.17, .12, .03, seg=28).at(R("z", 90) @ T(0, -.06, 0)), box(.14, .25, .05, .01)), paint(CREAM, wear=.5), parent=k)
                    ws.append((k, k.m))
            hook = q.node(T(0, .44, .82))
            for j in range(2):
                s.add(torus(.10, .03, 24, 8), steel(), T(0, 0, .04 + .13 * j) @ R("z" if j else "x", 90), hook)
            self.cars.append((q, ws, hook))
        self.pl = self.line.d24
        self.ll = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.pl, axis=0), axis=1))])
        at = lambda x: float(self.ll[int(np.argmin(np.abs(self.pl[:, 0] - x)))])
        self.spots = [at(x) for x in (3.1, 4.75, 6.3)]  # clear of the splinters

    def play(self, s, b):
        self.line.pose(b)
        # next door closes again, and takes the daylight with it
        shut = smooth(ramp(b, 193.2, 195.0))
        self.house.doors[23].m = T(-W / 2 + .08, .08, .3) @ R("y", -128 * (1 - shut))
        for c in self.caps:
            c.frame(b)
        self.cdr.frame(b)
        for i, ((node, _, hit, _, faces), (q, ws, hook)) in enumerate(zip(self.cdr.parts, self.cars)):
            go = (194.0, 193.5, 193.0)[i]
            d = keys(b, (hit - 1.0, -3.4), (hit, self.spots[i], lambda x: out(x, 1.6)), (hit + .16, self.spots[i] - .10), (hit + .4, self.spots[i]))
            for j in range(i + 1, 3):  # bumped by the next one
                h = (190, 191, 192)[j]
                if b > h:
                    d += .10 * math.exp(-6 * (b - h)) * math.sin(math.pi * min(1, (b - h) * 5))
            away = ramp(b, go, go + 1.0)
            d -= (.12 * back(clamp(away * 6)) + 7.5 * into(away, 2.2)) if away > 0 else 0
            m = on_rail(self.pl, self.ll, max(d, 0), .19)
            if d < 0:
                m = T(-d, 0, 0) @ m
            q.m = m
            for k, km in ws:
                k.m = km @ R("x", math.degrees(d / .17))
            sway = 2.5 * math.sin(b * 7 + i) * (1 if away > 0 or b < hit else math.exp(-3 * (b - hit)))
            node.m = m @ T(0, .56, 0) @ R("y", 90) @ R("z", sway)
            node.show = q.show = hit - 1.0 < b and d > -3.3
            hook.show = i > 0 and not away
            for f in faces:
                f.emit = (.42 if b < hit else .78 + 1.5 * math.exp(-2.4 * (b - hit))) * (1 - .75 * away)
        return self.line.camera(b)


# ---------------------------------------------------------------- 25: Gato

@functools.lru_cache(None)
def _cat_body():
    def f(p):
        a = d_ball(p, (0, 1.65, -.05), (1.42, 1.85, 1.25))
        a = blend(.35, a, d_ball(p, (0, 2.65, .10), (1.02, 1.0, .95)))
        q = mirror(p)
        a = blend(.25, a, d_ball(q, (.98, .82, .30), (.72, .85, 1.0)))
        a = blend(.12, a, d_ball(q, (.72, .28, 1.22), (.44, .29, .52)))
        leg = d_rod(p, (-.58, 2.45, .72), (-.42, .42, 1.32), .42, .30)  # the leg that still is one
        a = blend(.14, a, leg)
        a = blend(.10, a, d_ball(p, (-.42, .27, 1.52), (.40, .28, .46)))
        for x in (-.55, -.29):
            a = carve(.05, a, d_rod(p, (x, .40, 1.98), (x, .10, 1.96), .035))
        for i in range(12):  # tail around the feet
            t0, t1 = i / 12, (i + 1) / 12
            c = lambda t: (-1.0 - .75 * math.sin(t * 2.3), .30 + .05 * t, -1.0 + 2.5 * t)
            a = blend(.12, a, d_rod(p, c(t0), c(t1), .30 - .04 * t0, .30 - .04 * t1))
        return a
    return sdf(f, (-2.3, -.1, -1.6), (2.0, 3.9, 2.3), 0.045)


@functools.lru_cache(None)
def _cat_head():
    def f(p):
        a = d_ball(p, (0, 0, 0), (1.62, 1.30, 1.28))
        q = mirror(p)
        a = blend(.25, a, d_ball(q, (.80, -.30, .30), (.80, .70, .82)))
        e = np.array(q)
        e[:, 2] *= 2.0
        ear = d_rod(e, (.88, .72, 0), (1.22, 1.72, 0), .62, .10)
        ear = carve(.10, ear, d_rod(e, (.92, .82, .85), (1.20, 1.52, .55), .40, .06))
        a = blend(.22, a, ear * .6)
        a = blend(.16, a, d_ball(q, (.24, -.42, 1.12), (.34, .26, .28)))
        return a
    return sdf(f, (-1.9, -1.5, -1.5), (1.9, 2.1, 1.7), 0.04)


def oval(w, h, k=48):
    """Flat oval card facing +z, ready for printed art."""
    a = np.linspace(0, TAU, k, endpoint=False)
    c, q = np.cos(a), np.sin(a)
    v = np.concatenate([[(0, 0, 0)], np.stack([c * w / 2, q * h / 2, 0 * a], 1)])
    uv = np.concatenate([[(.5, .5)], np.stack([.5 + c / 2, .5 - q / 2], 1)])
    return Mesh(v, [(0, 0, 1)] * (k + 1), [(0, i + 1, (i + 1) % k + 1) for i in range(k)], uv=uv)


def reach(a, h, l1, l2, up=(0, 1, .15)):
    """Elbow of a two-link arm from a to h."""
    d = h - a
    D_ = min(np.linalg.norm(d), l1 + l2 - .02)
    n = d / np.linalg.norm(d)
    u = np.asarray(up, float) - np.dot(up, n) * n
    u /= np.linalg.norm(u)
    c = clamp((l1 * l1 + D_ * D_ - l2 * l2) / (2 * l1 * D_), -1, 1)
    return a + n * l1 * c + u * l1 * math.sqrt(1 - c * c)


class Gato(Door):
    """Gato, please don't let me go: a lucky cat with a robot arm pushes you off the edge, like every cat."""
    n, span = 25, (195.6, 208.85)
    whip_out = 0
    warm, cool = 0.10, 0.22
    look = dict(ev=0.2, saturation=1.14)
    Y, EDGE = 2.9, 3.75
    L1, L2 = 2.35, 2.55
    PUSH = ((196.0, 2.35), (197.5, 2.85), (199.0, 3.35), (201.0, 3.95))

    def set(self, s, n):
        kraft = paper("#b5885a")
        E, Y = self.EDGE, self.Y
        t = .22
        # the shoe box, cut away on the right
        cut = Polygon([(-8.3, -.1), (E + .05, -.1), (E - .05, 2.0), (E + .22, 4.2), (E - .06, 6.1), (E + .16, 7.7), (E + .02, 9.2), (-8.3, 9.2)])
        s.add(extrude(cut, t, .03), kraft, T(0, 0, -9.0), n)
        s.add(box(t, 9.2, 9, .02), kraft, T(-8.1, 4.5, -4.5), n)
        s.add(box(8.1 + E, t, 9, .02), kraft, T((E - 8.1) / 2, 9.1, -4.5), n)
        s.add(box(8.1 + E, Y - .42, 7.0, .04), paper("#8f6841"), T((E - 8.1) / 2, (Y - .42) / 2, -5.45), n)
        top = 8.1 + E
        for y in (Y - .03, Y - .39):
            s.add(box(top + .1, .06, 7.2, .015), kraft, T((E - 8.1) / 2 + .05, y, -5.45), n)
        s.add(sheet(lambda U, V: (U, Y - .21 + .14 * np.sin(U * 9.5), V), 700, 2, (-8.0, E + .04), (-9.0, -1.92)), paper("#a3784c"), parent=n)
        # corrugation shows along the torn edge of the back wall too
        s.add(tube([(E + .03 + .05 * math.sin(y * 13), y, -8.98) for y in np.linspace(Y, 9, 240)], .04, 6), paper("#d0a878"), parent=n)
        tape = mat("#e2d6ae", .3, coat=.6, trans=0)
        for x, y, z, a, l in ((-7.0, 8.5, -8.86, 38, 2.6), (E - .55, 8.6, -8.86, -30, 1.9)):
            s.add(box(l, .8, .02, .005), tape, T(x, y, z) @ R("z", a), n)
        s.add(box(2.3, .02, .8, .005), tape, T(E - 1.0, Y + .012, -7.8) @ R("y", 14), n)
        s.add(box(1.6, .72, .02, .005), tape, T(-6.9, 1.5, -1.93) @ R("z", 6), n)

        def doodle(d, w, h, im):
            g = np.random.default_rng(25)
            ink, k = (38, 26, 24, 235), int(h * .011)

            def stroke(pts, c=ink, kk=k):
                p = smooth_path([(x * w + g.normal() * 3, y * h + g.normal() * 3, 0) for x, y in pts], 50)
                d.line([tuple(q[:2]) for q in p], fill=c, width=kk, joint="curve")
            # the calendar, with its new box
            u = lambda *ps: [(.022 + (x - .05) * .72, y) for x, y in ps]
            stroke(u((.06, .92), (.06, .60), (.06, .57))), stroke(u((.06, .57), (.135, .43), (.21, .57))), stroke(u((.21, .57), (.21, .92))), stroke(u((.05, .92), (.22, .92)))
            for i in range(3):
                for j in range(3):
                    x, y = .08 + .04 * i, .61 + .10 * j
                    stroke(u((x, y), (x + .025, y), (x + .025, y + .06), (x, y + .06), (x, y)), kk=int(k * .7))
            stroke(u((.215, .72), (.265, .72), (.265, .84), (.215, .84)), (170, 30, 26, 235))
            # you and the cat
            v = lambda *ps: [(x - .10, y) for x, y in ps]
            stroke(v((.33, .70), (.31, .67), (.33, .63), (.35, .67), (.33, .70))), stroke(v((.33, .70), (.33, .84))), stroke(v((.30, .92), (.33, .84), (.36, .92))), stroke(v((.29, .78), (.33, .75), (.40, .77)))
            stroke(v((.41, .92), (.41, .80), (.44, .76), (.475, .80), (.475, .92))), stroke(v((.415, .75), (.41, .66), (.43, .69), (.455, .69), (.475, .66), (.47, .75), (.44, .775), (.415, .75)))
            r = (178, 32, 28, 235)
            stroke(v((.385, .56), (.365, .51), (.375, .48), (.385, .50), (.395, .48), (.405, .51), (.385, .56)), r, int(k * 1.3))
            d.text((w * .215, h * .14), "MERRY", font=pil_font(h * .155, BRUSH), fill=r, anchor="mm")
            d.text((w * .215, h * .285), "XMAS!!", font=pil_font(h * .155, BRUSH), fill=r, anchor="mm")
            # printed by the shoe people
            c = (92, 52, 34, 190)
            f = pil_font(h * .070, SANS, wght=700)
            x0, y0 = w * .81, h * .24
            d.rectangle([x0 - w * .125, y0 - h * .125, x0 + w * .125, y0 + h * .125], outline=c, width=k)
            d.text((x0, y0 - h * .052), "HANDLE", font=f, fill=c, anchor="mm")
            d.text((x0, y0 + h * .052), "WITH CARE", font=f, fill=c, anchor="mm")
        s.print(art(11.2, 6.0, doodle, 100), 11.2, 6.0, T((E - 8.0) / 2 - .1, Y + 3.05, -8.87), n, base="#b5885a", rough=.85)
        # the cat
        self.cat = n.node(T(-1.75, Y, -4.7) @ R("y", 9) @ S(.86))
        c, china = self.cat, ceramic("#f7f3ea")
        s.add(_cat_body(), china, parent=c)
        s.add(torus(.80, .13, 56).at(S(1, 1.3, 1)), enamel(RED), T(0, 3.22, .10) @ R("x", 12), c)
        self.bell = c.node(T(0, 3.02, .98))
        s.add(sphere(.27, 28), brass(rough=.14), T(0, -.2, .05), self.bell)
        s.add(torus(.275, .03, 36, 8), brass(rough=.14), T(0, -.2, .05), self.bell)
        s.add(box(.05, .2, .05, .01), mat("#1a0f08"), T(0, -.36, .27), self.bell)
        s.add(sphere(.05, 12), mat("#1a0f08"), T(0, -.27, .31), self.bell)
        coin = c.node(T(-.18, 1.72, 1.25) @ R("x", -10) @ R("z", 8))
        s.add(cyl(.60, .12, .04).at(S(.72, 1, 1.15)), foil("#e9b84e", .18), T(0, 0, -.06) @ R("x", 90), coin)
        face = art(.8, 1.2, lambda d, w, h, _: (d.ellipse([w * .06, h * .05, w * .94, h * .95], outline=(110, 60, 14, 255), width=int(w * .035)), d.text((w / 2, h * .5), "福", font=pil_font(w * .62, "MaShanZheng-Regular.ttf"), fill=(130, 36, 18, 255), anchor="mm")), 160)
        s.add(oval(.8, 1.2), s.printed(face, base="#eec15c", rough=.3, coat=.5), T(0, 0, .065), coin)
        self.head = c.node()
        h = self.head
        s.add(_cat_head(), china, parent=h)
        pink = mat("#d97a72", .4, coat=.6)
        for x in (-1, 1):
            s.add(sphere(.5, 24, .52, .95, .16), mat("#c8453b", .4, coat=.8), T(x * 1.07, 1.13, .20) @ R("z", -x * 19) @ R("x", -10), h)
            s.add(sphere(.24, 20, 1, .7, .2), mat("#eeb0a2", .5, coat=.8), T(x * 1.05, -.32, .98) @ R("y", x * 42), h)
            for j in (-1, 0, 1):
                s.add(tube(smooth_path([(x * .62, -.34 - .10 * j, 1.18), (x * 1.3, -.28 - .20 * j, 1.15), (x * 1.95, -.36 - .28 * j, .85)], 16), np.linspace(.018, .008, 16), 6), enamel("#2a2224"), parent=h)
        s.add(sphere(.12, 20, 1.25, .8, .7), pink, T(0, -.24, 1.36), h)
        for x in (-1, 1):
            s.add(tube(smooth_path([(0, -.33, 1.40), (x * .03, -.44, 1.41), (x * .18, -.52, 1.40), (x * .34, -.44, 1.33)], 16), .02, 6), enamel("#3a2426"), parent=h)
        a = np.linspace(0, math.pi / 2, 12)
        cup = lathe(np.stack([np.cos(a), np.sin(a)], 1), 36, 180, wear=False)
        self.eyes, self.lids, self.glint = [], [], []
        for x in (-.62, .62):
            q = h.node(T(x, .14, .99) @ R("y", x * 32) @ S(.35, .33, .24))
            s.add(sphere(1.0, 32), enamel("#e7b23c"), parent=q)
            s.add(torus(1.0, .06, 40, 8), enamel("#2a1c18"), R("x", 90), q)
            e = q.node()
            s.add(sphere(1.0, 24, .36, .66, .26), enamel("#0d0908"), T(0, 0, .80), e)
            self.glint.append(s.add(sphere(.13, 12, 1, 1, .5), glow("#ffffff", 1.6, "#ffffff"), T(-.27, -.10, 1.01), q))
            lid = q.node()
            s.add(cup, china, S(1.12), lid)
            s.add(torus(1.12, .05, 40, 8), enamel("#4a3a36"), parent=lid)
            self.eyes.append(e), self.lids.append(lid)
        # the arm: brass, two links, a paw
        br, cu, ir = brass(rough=.2), copper(), iron(rough=.35)
        self.joint = [n.node() for _ in range(3)]
        for q, r in zip(self.joint, (.46, .38, .28)):
            s.add(cyl(r, r * 1.5, .05), br, T(0, 0, -r * .75) @ R("x", 90), q)
            s.add(cyl(r * .62, r * 1.7, .04), ir, T(0, 0, -r * .85) @ R("x", 90), q)
            s.add(cyl(r * .26, r * 1.9, .02, seg=6), br, T(0, 0, -r * .95) @ R("x", 90), q)
        self.links = []
        for ln, r in ((self.L1, .20), (self.L2, .16)):
            q = n.node()
            s.add(cyl(r, ln, .04, r * .85), br, parent=q)
            for y in (.24, .5, .78):
                s.add(torus(r * 1.05, .035, 32, 8), cu, T(0, ln * y, 0), q)
            s.add(cyl(r * .42, ln * .62, .02), steel(rough=.12), T(r * 1.55, ln * .18, 0), q)
            s.add(cyl(r * .62, ln * .30, .03), ir, T(r * 1.55, ln * .18, 0), q)
            for y in (.18, .80):
                s.add(box(r * 1.9, .12, .16, .03), ir, T(r * .8, ln * y, 0), q)
            s.add(tube(smooth_path([(-r, .3, .1), (-r * 2.1, ln * .4, .16), (-r * 1.5, ln * .7, .12), (-r, ln * .92, .08)], 24), .04, 8), plastic("#a3231f"), parent=q)
            self.links.append(q)
        self.hand = n.node()  # +x along the fingers, -y is the palm
        k = self.hand
        s.add(box(.72, .34, .92, .12), br, T(.36, .04, 0), k)
        s.add(sphere(.40, 28, 1.05, .30, .98), mat("#e79a93", .35, coat=.8), T(.38, -.13, 0), k)
        self.fingers = []
        for z in (-.33, 0, .33):
            f1 = k.node(T(.70, .03, z))
            s.add(join(capsule(.115, .52, 16).at(R("z", -90)), sphere(.135, 16)), br, parent=f1)
            f2 = f1.node(T(.46, 0, 0))
            s.add(join(capsule(.10, .42, 16).at(R("z", -90)), sphere(.12, 16)), cu, parent=f2)
            s.add(sphere(.165, 20, 1.15, .95, .95), china, T(.40, 0, 0), f2)
            self.fingers.append((f1, f2, z))
        self.peg = Peg(s, None, n, scale=.84)
        self.oh = s.add(sphere(.09, 16, .85, 1.15, .5), mat("#3a1512", .6), T(0, .38, .69), self.peg.head)
        # outside: snow, and a long way down
        g = np.random.default_rng(12)
        ps, cs = [], []
        pal = ("#ffb347", "#ff5a4a", "#6fdc8c", "#59b4ff", "#ffd98a", "#ff8fc0")
        for i in range(170):
            z = g.uniform(-75, -38)
            ps.append(T(g.uniform(.06, .60) * (15 - z), 5 - (15 - z) * g.uniform(.06, .34), z) @ S(g.uniform(.10, .30)))
            cs.append(int(g.choice(6, p=[.32, .16, .12, .12, .22, .06])))
        for i, c in enumerate(pal):  # a glow takes its color from the material, so one crowd per color
            s.cloud(sphere(1, 12), glow(c, 60, camera_only=True), [p for p, q in zip(ps, cs) if q == i], n)
        self.f0 = np.concatenate([g.uniform((E + .3, -3, -14), (14, 11, .5), (260, 3)), g.uniform((E + .2, -3, -6), (9, 11, 3), (60, 3))])
        self.fs = g.uniform(.6, 1.5, 320)
        self.flakes = s.cloud(sphere(.05, 8), snow(emit="#8fb4ff", glow=.06), np.repeat(np.eye(4)[None], 320, 0), n)
        s.add(snowdrift(2.4, .5, 1.5, 3), snow(), T(E - 1.0, Y - .01, -8.1), n)
        # one warm bulb, one moon
        s.add(tube(smooth_path([(-6.5, 9.1, -4.4), (-6.4, 8.4, -4.35), (-6.5, 7.9, -4.4)], 14), .035, 6), plastic("#1c1a1a"), parent=n)
        s.add(cyl(.17, .34, .03), brass(), T(-6.5, 7.45, -4.4), n)
        self.fil = s.add(sphere(.30, 24, 1, 1.15, 1), glow("#ffc878", 13, camera_only=True), T(-6.5, 7.15, -4.4), n)
        self.warm_ = s.bulb((-6.5, 7.1, -4.1), 1.7, "#ffbd78", .3, n, hidden=True)
        self.moon = s.panel((13.5, 11.5, 3.5), (.5, 4.2, -4.5), 4, 4, 13.0, "#9dbcff", n)
        self.kick = s.panel((-6.5, 6.0, 5.0), (0, 4, -4), 3, 3, .9, "#ffc48c", n)
        w = L(25)
        self.caps = [Caption(s, w[:2], (-1.35, .25, -1.25), 1.7, 8.4, "rise", leave=202.9, parent=n, **CARDBOARD),
                     Caption(s, w[2:], (-1.35, .25, -1.25), 1.55, 8.5, "rise", parent=n, **CARDBOARD)]

    def slices_at(self, b):
        return 4 if 207.2 < b < 208.3 else super().slices_at(b)

    def grade(self, b):
        return dict(fade=1 - .97 * smooth(ramp(b, 208.15, 208.74)))

    def play(self, s, b):
        t, Y, E = twos(b), self.Y, self.EDGE
        # where Peg stands: a shove on each beat, and stillness between
        x = 1.85
        for h, to in self.PUSH:
            x = mix(x, to, back(ramp(t, h - .02, h + .22), .8))
        tip = into(ramp(t, 201.05, 201.5), 1.6)       # over the edge
        hang = out(ramp(t, 201.4, 201.85), 2)         # caught by the paw
        shove = max(math.exp(-5 * (t - h)) if t >= h else ramp(t, h - .28, h) * -.7 for h, _ in self.PUSH if t < h + .7 or h == 201.0)
        # paw: palm behind him while pushing, then stretched out over the drop
        R_ = 1.05 * .84
        back_off = 0
        for h, _ in self.PUSH:
            if h - .5 < t < h:
                back_off = math.sin(math.pi * ramp(t, h - .5, h)) * .45
        push = np.array([x - R_ - .36 - back_off, Y + 1.62, -3.75])
        out_ = np.array([4.25, Y + .98 - .10 * ramp(t, 203.7, 203.9), -3.75])
        lucky = np.array([1.15, Y + 3.75, -3.9])
        op = back(ramp(t, 206.96, 207.12), 1.4)
        home = smooth(ramp(t, 207.75, 208.35))
        first = 1 - smooth(ramp(t, 195.55, 195.9))
        H_ = mix(mix(push, lucky, first), out_, hang) if t < 207.7 else mix(out_, lucky, home)
        ang = mix(mix(-66, 88, first), 4, hang) if t < 207.7 else mix(4, 86, home)
        over = 180 * (1 - first) * (1 - hang) if t < 207.7 else 0  # it pushes the way cats do: paw hanging down, palm out
        ang -= 16 * op * (1 - home)
        sway = 4.2 * math.sin((t - 201.9) * 2.6) * math.exp(-.22 * max(0, t - 201.9)) * hang
        self.hand.m = T(*H_) @ R("z", ang + sway * .2) @ R("x", over)
        for f1, f2, z in self.fingers:
            curl = mix(8 + 10 * max(0, -shove), 44, hang) if t < 207.7 else mix(44, 30, home)
            curl = mix(curl, -26, op * (1 - home))
            f1.m = T(.70, .03, z) @ R("y", -z * 40 * op * (1 - home)) @ R("z", -curl)
            f2.m = T(.46, 0, 0) @ R("z", -curl * 1.15)
        sh = (self.cat.m @ np.array([1.26, 2.68, .55, 1]))[:3]
        el = reach(sh, H_, self.L1, self.L2, mix((0, .75, .70), (1, -.3, .2), max(first, home)))  # around the front of the whiskers
        for q, p in zip(self.joint, (sh, el, H_)):
            q.m = T(*p)
        self.links[0].m, self.links[1].m = along(sh, el, (0, 0, 1)), along(el, H_, (0, 0, 1))
        # Peg
        fall = max(0.0, b - 207.0)
        if fall and not hasattr(self, "hook"):
            self.play(s, 207.0)  # where he let go
            return self.play(s, b)
        if fall == 0:  # the paw's middle finger is the hook he hangs from
            f1, f2, _ = self.fingers[1]
            self.hook = (self.hand.m @ f1.m @ f2.m @ np.array([.36, -.14, 0, 1]))[:3]
        if hang <= 0:
            at = T(x, Y, -3.75) @ (T(E - x, 0, 0) @ R("z", -46 * tip) @ T(x - E, 0, 0) if tip else np.eye(4)) @ T(.55 * tip, 0, 0)
            turn = -62
        else:
            dangle = sway - 22  # one hand holds on, so the rest of him swings in under it
            hung = T(*self.hook) @ R("z", dangle) @ T(1.06, -2.96, -.05)
            a0 = T(E, Y, -3.75) @ R("z", -46) @ T(.2 + .55, 0, 0)
            at = hung.copy()
            at[:3, 3] = mix(a0[:3, 3], hung[:3, 3], hang)
            at[:3, :3] = (R("z", mix(-46, dangle, hang)))[:3, :3]
            turn = mix(-62, -14, hang)
        at = T(0.10 * fall, -4.3 * fall * fall, 0) @ at @ R("z", -9 * fall)
        cling = smooth(ramp(t, 196.1, 196.6))
        kick = 5 * math.sin(t * 6.5) * hang * (1 - ramp(t, 205.2, 206.2)) * (1 if fall == 0 else 0)
        wav = 30 * math.sin(t * 9) * tip * (1 - hang)
        help_ = 22 * math.sin(t * 7.5) * hang
        arms = tuple((mix(6, o, hang), mix(mix(10, 74, cling), 178, hang) + w_) for o, w_ in ((13, wav), (58 + help_, -wav)))
        look_up = smooth(ramp(t, 202.4, 203))
        yaw = mix(mix(0, 8, cling), mix(-20, -34, ramp(t, 203, 203.4)), hang)
        pit = mix(-14, -20 * look_up, hang) - 6 * fall
        startled = any(h <= t < h + .35 for h, _ in self.PUSH)
        self.peg.pose(head=(yaw, pit, 4 * max(0, shove)), arms=arms, lean=-9 * max(0, shove) * (1 - tip) + kick, squash=.06 * max(0, shove), at=at @ S(.84) @ R("y", turn),
                      blink=(200.2 < t < 200.35 or 204.9 < t < 205.05))
        hold = hang * (1 - ramp(b, 207.0, 207.3))
        if hold > 0:
            free = (self.peg.root.m @ self.peg.body.m @ self.peg.arms[0].m @ np.array([0, -1.18, 0, 1]))[:3]
            grab(self.peg, 0, mix(free, self.hook, hold), 1.9)
        self.oh.show = startled or t > 201.0
        self.oh.m = T(0, .38, .69) @ S(1.0 + .5 * (201 < t < 202.3) + .25 * (fall > 0))
        self.peg.mouth.show = not self.oh.show
        self.peg.root.show = at[1, 3] > -7
        # the cat: him, blink, us
        gaze = keys(t, (195.9, (4, 2)), (196.3, (24, 6)), (202.6, (24, 6)), (203.3, (31, 15)), (205.0, (31, 15)), (205.55, (2, 1)), (206.7, (2, 1)), (206.95, (4, 2)), (207.25, (31, 16)), (207.8, (31, 17)), (208.2, (0, 1)))
        gaze = np.asarray(gaze, float)
        self.head.m = T(0, 3.95, .22) @ R("y", gaze[0] * .8) @ R("x", gaze[1] * .8) @ R("z", 5 * smooth(ramp(t, 205.9, 206.3)) * (1 - ramp(t, 206.9, 207.1)))
        shut = 0
        for h, d in ((198.3, .22), (204.2, .42), (206.2, .34)):
            shut = max(shut, 1 - abs(clamp((t - h) / d, -1, 1)) ** 4)
        for e, l_ in zip(self.eyes, self.lids):
            e.m = R("y", gaze[0] * .9) @ R("x", gaze[1] * .8)
            l_.m = R("x", mix(-13, 84, shut))
        for g in self.glint:
            g.show = shut < .5
        self.bell.m = T(0, 3.02, .98) @ R("z", 14 * max(0, shove) * math.sin(t * 16))
        # weather and light
        y = (self.f0[:, 1] + 3 - b * .55 * self.fs) % 14 - 3
        self.flakes.m = np.array([T(px + .3 * math.sin(b * .7 + i), yy, pz) @ S(q) for i, ((px, _, pz), yy, q) in enumerate(zip(self.f0, y, self.fs))])
        dim = 1 - smooth(ramp(b, 207.85, 208.65))
        self.warm_.power = 1.7 * dim * (1 + .03 * math.sin(b * 7))
        self.fil.emit = .05 + .95 * dim
        self.moon.power = 13.0 * (.25 + .75 * dim)
        self.kick.power = .9 * dim
        for c in self.caps:
            c.dim = .92 * (.3 + .7 * dim)
            c.frame(b)
        k = smooth(ramp(b, 196.5, 206.8))
        return dict(pos=mix((.1, 5.9, 17.9), (.75, 5.6, 16.1), k), target=mix((.35, 3.9, -4), (.62, 3.8, -4), k), fov=25.5, focus=(0, 4, -3.0), aperture=.17)


SHOTS = [Shelf(), Left(), Lonely(), Gato()]
