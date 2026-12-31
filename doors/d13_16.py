"""Doors 13 to 16: the workshop gets optimized, you become building material, you're locked in, and it was a prank all along."""
from scipy.spatial import cKDTree
from shapely import affinity, contains_xy
from shapely.geometry import Point

from film import *
from house import *
from props import *
from shapes import *
from stage import *

L = lambda n: words("line", n)
SANS = "IBMPlexSans.ttf"


def sung(word, *parts):
    """The same printed word, arriving a syllable at a time: sung(w, ("op", 101), ("ti", 101.5), ...)."""
    assert "".join(p for p, _ in parts) == word["text"], word["text"]
    return {**word, "hit": parts[0][1], "parts": list(parts)}


def lerp_rows(a, b, u):
    return a + (b - a) * u[:, None]


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)


def places(p, k=1.0):
    """Matrices that put a copy at each row of p, scaled by k."""
    m = np.zeros((len(p), 4, 4))
    m[:, 0, 0] = m[:, 1, 1] = m[:, 2, 2] = k
    m[:, :3, 3], m[:, 3, 3] = p, 1
    return m


def face(s, peg):
    """Eyebrows for a Peg, and a way to use them: feel(worry 0..1, shock 0..1) after each pose()."""
    ink = enamel("#3a1c12")
    brow = tube(smooth_path([(-.13, -.01, 0), (0, .03, .02), (.13, -.01, 0)], 10), [.022, .03, .034, .036, .036, .036, .036, .034, .03, .022], 8)
    pair = [(x, s.add(brow, ink, parent=peg.head)) for x in (-.27, .27)]
    gape = s.add(sphere(.1, 20, 1, 1.25, .4), enamel("#3a120d"), T(0, .36, .69), peg.head)

    def feel(worry=0.0, shock=0.0):
        for x, it in pair:
            it.show = max(worry, shock) > .05
            it.m = T(x, .93 + .10 * shock, .90) @ R("x", -7) @ R("z", (-24 if x > 0 else 24) * worry)
        gape.show = shock > .3
        gape.m = T(0, .36, .69) @ S(max(.01, shock))
        peg.mouth.show = not gape.show
        peg.mouth.m = T(0, .38, .705) @ S(1.35) @ R("z", 180) if worry > .5 else T(0, .40, .70)
        for e in peg.eyes:
            e.m = e.m @ S(1 + .30 * shock)
    return feel


# ---------------------------------------------------------------- 13

GRAB = (101.0, 101.5, 102.0, 103.0, 106.5)     # op ti mi zing, and you last
STATION = (-6.0, -3.0, 0.0, 3.0, 6.0)
RUSH = ((104.0, 2.0), (104.5, 2.7), (105.0, 3.4), (105.5, 4.0), (106.5, 4.3))   # stations per beat, one gear per syllable


def traveled(b):
    """How far the belt has moved, in stations: one step a beat, until it stops stopping."""
    if b < 104:
        n = math.floor(b)
        return n - 98 + smooth(ramp(b - n, 0.0, 0.42))
    d = 6.0
    for (a, v), (z, _) in zip(RUSH, RUSH[1:] + ((999, 0),)):
        d += v * max(0.0, min(b, z) - a)
    return d


class RobotArm:
    """Two brass links and a pincer, solved so the pincer lands where it's told."""
    A, B = 2.55, 2.45

    def __init__(self, s, x, parent):
        self.x, n = x, parent
        gold, red, st = metal("#e6b04a", .34, wear=.15), enamel("#c42a24"), steel()
        plate = lambda l, w0, w1: extrude(unary_union([Polygon([(-w0, 0), (w0, 0), (w1, l), (-w1, l)]), Point(0, 0).buffer(w0 * 1.12), Point(0, l).buffer(w1 * 1.15)])
                                          .difference(unary_union([Point(0, l * f).buffer(w0 * k) for f, k in ((.28, .52), (.5, .44), (.7, .36))])), 0.30, 0.05)
        self.up, self.fore = n.node(), n.node()
        s.add(shared("arm13a", lambda: plate(self.A, .52, .40)), gold, parent=self.up)
        s.add(shared("arm13b", lambda: plate(self.B, .42, .27)), gold, parent=self.fore)
        s.add(tube([(0.0, .15, .24), (.12, 1.0, .34), (0, 2.1, .24)], .05, 8), plastic("#1c1b1f"), parent=self.up)
        disc = cyl(1.0, 1.0, 0.12, seg=40).at(R("x", 90) @ T(0, -.5, 0))
        for p, y, r in ((self.up, 0, .50), (self.up, self.A, .43), (self.fore, self.B, .28)):
            s.add(disc, red, T(0, y, 0) @ S(r, r, .52), p)
            s.add(disc, st, T(0, y, 0) @ S(r * .42, r * .42, .60), p)
        self.hand = n.node()
        s.add(cyl(.17, .42, .04), st, T(0, -.42, 0), self.hand)
        s.add(box(.62, .16, .34, .05), gold, T(0, -.48, 0), self.hand)
        self.claw = [self.hand.node() for _ in range(2)]
        for q, k in zip(self.claw, (-1, 1)):
            s.add(tube(smooth_path([(0, 0, 0), (k * .16, -.24, 0), (k * .10, -.52, 0), (-k * .02, -.66, 0)], 12), [.085] * 8 + [.075, .065, .055, .045], 8), st, parent=q)
        self.post = s.add(cyl(.24, 1.0, .02), st, parent=n)
        self.nodes = (self.up, self.fore, self.hand)

    def pose(self, k, phase, power, low=0.0):
        """k: 0 folded away behind the beam, 1 at work. phase counts wrapped packages. low: 1 keeps the elbow down, under whoever hangs there."""
        on = k > 0.001
        for q in self.nodes:
            q.show = on
        self.post.show = on
        if not on:
            return
        w = TAU * phase
        sh = np.array([self.x, mix(6.35, 5.62, clamp(k)), -7.2])
        work = np.array([self.x + (.35 + .5 * power) * math.sin(w), 3.72 + (.42 + .28 * power) * math.cos(w), -4.1 + .30 * math.sin(2 * w)])
        stow = np.array([self.x - .7, 6.35, -7.8])
        p = mix(stow, work, k) + (0, 0.9 * math.sin(math.pi * clamp(k)), 0)
        v = p - sh
        d = min(np.linalg.norm(v), self.A + self.B - .02)
        v /= np.linalg.norm(v)
        a = (self.A**2 - self.B**2 + d * d) / (2 * d)
        hint = np.array([1.0, mix(.45 * clamp(k), -.9, low), .1])
        hint -= v * (hint @ v)
        elbow = sh + v * a + hint / np.linalg.norm(hint) * math.sqrt(max(0, self.A**2 - a * a))
        tip = sh + v * d
        self.up.m, self.fore.m = along(sh, elbow, (.3, 0, 1)), along(elbow, tip, (.3, 0, 1))
        self.hand.m = T(*tip)
        g = 14 + 16 * math.cos(w)
        for q, e in zip(self.claw, (-1, 1)):
            q.m = T(e * .2, -.52, 0) @ R("z", e * g)
        self.post.m = T(self.x, sh[1], -7.2) @ S(1, .9, 1)


def hat13(s, peg, kind):
    """Everyone at the bench came in their own hat."""
    h = peg.head.node(T(0, .98, -.03) @ R("x", -7))
    if kind == "elf":
        c = felt("#3f8f4a")
        s.add(tube(smooth_path([(0, -.1, 0), (0, .45, 0), (.16, 1.0, 0), (.62, 1.35, 0)], 30), np.linspace(.80, .06, 30) ** .8, 28), c, parent=h)
        s.add(torus(.76, .13, 48), felt("#d8413a"), T(0, -.02, 0), h)
        s.add(sphere(.13, 16), brass(), T(.66, 1.33, 0), h)
    elif kind == "hard":
        c = enamel("#f0c02e")
        s.add(sphere(.84, 40, 1, .82, 1.04), c, T(0, .0, 0), h)
        s.add(cyl(1.0, .09, .03), c, T(0, -.12, .12), h)
        s.add(box(.24, .10, 1.5, .05), c, T(0, .68, 0), h)
    elif kind == "party":
        s.add(lathe(fillet([(0, 0), (.62, 0), (.03, 1.45), (0, 1.45)], .02, 3), 48), stripes("#f3e6cf", "#d94b72", 0, 2.1), T(0, .12, 0), h)
        s.add(pompom(.24, 900, 8), felt("#6fd0c4"), T(0, 1.62, 0), h)
    elif kind == "santa":
        s.add(tube(smooth_path([(0, -.1, 0), (0, .5, 0), (-.25, .95, 0), (-.78, .95, .1), (-.98, .55, .2)], 30), np.linspace(.80, .13, 30), 28), felt("#c22a2a"), parent=h)
        s.add(torus(.74, .17, 48), felt(CREAM), T(0, -.02, 0), h)
        s.add(pompom(.26, 900, 9), felt(CREAM), T(-1.0, .42, .22), h)


def employee(d, w, h, im):
    f = lambda k, q=700: pil_font(h * k, SANS, wght=q)
    d.rectangle((0, 0, w, h), fill=(240, 228, 200, 255))
    d.text((w / 2, h * .11), "EMPLOYEE", font=f(.125), fill=(150, 30, 28, 255), anchor="mm")
    d.text((w / 2, h * .22), "OF THE MONTH", font=f(.085), fill=(60, 50, 50, 255), anchor="mm")
    d.rectangle((w * .12, h * .31, w * .88, h * .88), fill=(120, 170, 180, 255))
    g = (205, 150, 50, 255)
    p = [(w * .30, h * .88), (w * .30, h * .66), (w * .60, h * .46), (w * .70, h * .66)]
    d.line(p, fill=g, width=int(w * .085), joint="curve")
    for x, y in p[1:]:
        d.ellipse((x - w * .06, y - w * .06, x + w * .06, y + w * .06), fill=(170, 35, 30, 255))
    d.line([p[3], (w * .62, h * .76)], fill=(90, 90, 95, 255), width=int(w * .04))
    d.line([p[3], (w * .78, h * .76)], fill=(90, 90, 95, 255), width=int(w * .04))
    d.text((w / 2, h * .94), "again", font=pil_font(h * .08, "CaveatBrush-Regular.ttf"), fill=(60, 50, 50, 255), anchor="mm")


def dial13(d, w, h, im):
    c, r = w / 2, w * .47
    d.ellipse((c - r, c - r, c + r, c + r), fill=(244, 236, 214, 255))
    for i, (t, col) in enumerate((("slow", (60, 110, 90)), ("quick", (90, 130, 70)), ("hasty", (205, 150, 40)), ("silly", (205, 95, 35)), ("stop", (175, 30, 28)))):
        a0 = 180 + 36 * i
        d.arc((c - r * .92, c - r * .92, c + r * .92, c + r * .92), a0 + 1.5, a0 + 34.5, fill=(*col, 255), width=int(r * .2))
        a, q = math.radians(a0 + 18), r * (.54, .59, .61, .59, .54)[i]
        d.text((c + q * math.cos(a), c + q * math.sin(a)), t, font=pil_font(h * .062, SANS, wght=700), fill=(*col, 255), anchor="mm")
    d.text((c, c + r * .45), "BELT", font=pil_font(h * .10, SANS, wght=700), fill=(50, 45, 45, 255), anchor="mm")


class Optimizing(Door):
    """And you're optimizing, accelerating: Santa's bench loses a worker per syllable, and then the packages go too."""
    n, span = 13, (98.35, 108.1)
    look = dict(ev=0.12)

    def slices_at(self, b):
        return max(super().slices_at(b), 6 if b > 104 else 3 if b > 100.4 else 1)

    def set(self, s, n):
        blue, red = paint("#2f6286", wear=0.25, bump=0.03), paint("#b02a25", wear=0.55)
        room = Room(s, back=blue, floor=wood("#6d4a33", "#432a1b"), sides=paint("#1d3b57", wear=0.3), parent=n)
        room.top.show = False     # an open slot over the bench, where the hooks come from
        lid = wood("#54382a", "#33211a")
        s.add(box(17, .4, 4.3, .03), lid, T(0, 9.2, -2.15), n)
        s.add(box(17, .4, 3.0, .03), lid, T(0, 9.2, -8.5), n)
        for z in (-4.35, -6.95):
            s.add(box(16.4, .34, .16, .04), brass(), T(0, 8.86, z), n)
        # wall: panels, rivets, pipes
        for x in np.arange(-8, 8.1, 4):
            s.add(box(.34, 9, .16, .04), paint("#2f5a80", wear=0.4, axis=1), T(x, 4.5, -9.92), n)
        s.cloud(sphere(.09, 12), brass(), [T(x, y, -9.82) for x in np.arange(-8, 8.1, 4) for y in np.arange(.6, 9, .8)], n)
        for pts, r in (([(-8, 6.3, -9.3), (-6.9, 6.3, -9.3), (-6.7, 6.5, -9.3), (-6.7, 9.2, -9.3)], .20), ([(-8, 5.7, -9.2), (-6.3, 5.7, -9.2), (-6.05, 5.95, -9.2), (-6.05, 9.2, -9.2)], .14)):
            s.add(tube(smooth_path(pts, 50), r, 16), copper(), parent=n)
        for x, y in ((-6.7, 7.6), (-6.05, 8.1)):
            s.add(cyl(.28, .26, .05), brass(), T(x, y, -9.25), n)
        # the sign
        sign = n.node(T(-.55, 7.90, -9.55) @ R("z", -.8) @ S(.82))
        s.add(box(9.6, 2.75, .28, .1), paint(CREAM, wear=0.5), parent=sign)

        def words_(d, w, h, im):
            f = pil_font(h * .335, SANS, wght=700, wdth=88)
            for k, t in enumerate(("DAYS SINCE LAST", "BREAKTHROUGH")):
                d.text((w * .03, h * (.28 + .42 * k)), t, font=f, fill=(34, 40, 56, 255), anchor="lm")
        s.print(art(6.9, 2.4, words_, 80), 6.9, 2.4, T(-1.1, 0, .15), sign, base=CREAM)
        cards = art(2.0, 2.3, lambda d, w, h, im: (d.rectangle((0, 0, w, h), fill=(26, 26, 32, 255)), d.text((w / 2, h * .5), "0", font=pil_font(h * 1.02, SANS, wght=700), fill=(250, 240, 214, 255), anchor="mm")), 90)
        hh = cards.height // 2
        top, low = cards.crop((0, 0, cards.width, hh)), cards.crop((0, hh, cards.width, 2 * hh))
        f = sign.node(T(3.52, 0, .2))
        s.add(box(2.3, 2.6, .3, .08), iron(), T(0, 0, -.1), f)
        s.print(top, 2.0, 1.13, T(0, .59, .1), f)
        s.print(low, 2.0, 1.13, T(0, -.59, .1), f)
        self.flap = f.node()
        s.print(top, 2.0, 1.13, T(0, .59, .012), self.flap)
        s.print(low, 2.0, 1.13, T(0, .59, -.012) @ R("x", 180), self.flap)
        for x in (-1.04, 1.04):
            s.add(cyl(.09, .16, .02), brass(), T(x, -.08, .13), f)
        # dial and poster
        dial = n.node(T(6.5, 7.75, -9.7) @ S(.86))
        s.add(cyl(1.32, .2, .06), brass(), R("x", 90), dial)
        s.print(art(2.4, 2.4, dial13, 90), 2.4, 2.4, T(0, 0, .22), dial)
        self.needle = dial.node(T(0, 0, .27))
        s.add(extrude(Polygon([(-.09, -.25), (.09, -.25), (.02, .95), (-.02, .95)]), .05, .01), enamel("#a3201d"), parent=self.needle)
        s.add(sphere(.13, 16), brass(), parent=self.needle)
        s.print(art(1.9, 2.4, employee, 90), 1.9, 2.4, T(4.5, 4.4, -9.8) @ R("z", 2.5), n)
        # the beam the arms live behind
        s.add(box(16.4, .80, .3, .08), red, T(0, 6.30, -6.95), n)
        s.cloud(sphere(.1, 12), brass(), [T(x, y, -6.79) for x in np.arange(-7.8, 8, .75) for y in (6.05, 6.55)], n)
        # the bench
        s.add(box(16.4, 1.35, 2.2, .06), wood("#7a5236", "#4d3020"), T(0, .67, -6.1), n)
        dark = paint("#1b2c40", wear=0.35)
        s.add(box(16.2, 1.2, .3, .05), dark, T(0, .6, -2.95), n)
        for z in (-2.72, -5.05):
            s.add(box(16.4, .52, .24, .07), red, T(0, 1.5, z), n)
        s.cloud(cyl(.13, .12, .03, seg=6).at(R("x", 90)), brass(), [T(x, 1.5, -2.62) for x in np.arange(-7.5, 8, 1.5)], n)
        self.slats = s.cloud(box(.50, .12, 2.1, .04), mat("#3a3436", .55, spec=.6), np.repeat(np.eye(4)[None], 34, 0), n)
        s.cloud(cyl(.22, 2.1, .03).at(R("x", 90) @ T(0, -1.05, 0)), steel(), [T(x, 1.46, -3.88) for x in np.arange(-7.5, 8, 1.0)], n)
        # packages, each batch more optimized than the last
        self.items = []
        g = np.random.default_rng(13)
        looks = (("#c8332d", "#f0d48a"), ("#2f7d5b", "#f3e6cf"), ("#e6a12f", "#8f2430"), ("#7e4a86", "#f0c95a"), ("#e8dcc0", "#c8332d"))
        self.kind = lambda i: 0 if i <= 6 else 1 if i <= 9 else 2 if i <= 11 else 3
        for i in range(-5, 31):
            k, node = self.kind(i), n.node()
            c, r = looks[i % 5]
            if k == 0:
                gift(s, 1.65, 1.35, 1.45, R("y", g.uniform(-9, 9)), node, c, r)
            elif k == 1:
                s.add(box(1.35, 1.05, 1.2, .05), paper("#b88a58"), T(0, .53, 0) @ R("y", g.uniform(-7, 7)), node)
                s.add(box(.3, 1.07, 1.22, .02), mat("#d8c79c", .35, coat=.4), T(0, .53, 0), node)
            elif k == 2:
                s.add(box(.72, .72, .72, .05), paper("#c79b67"), T(0, .37, 0) @ R("y", g.uniform(-12, 12)), node)
            else:
                rb, tie = cloth("#e8352f", coat=.35), cloth(CREAM, coat=.3)      # all that is left is the bow, standing up
                for e in (-1, 1):
                    s.add(shared("bow13", lambda: extrude(blob([(0, .05), (.20, .10), (.52, .40), (.80, .36), (.76, 0), (.80, -.32), (.52, -.34), (.20, -.10), (0, -.05)]), .26, .11, 5)), rb, T(0, .52, 0) @ S(e, 1, 1), node)
                    s.add(box(.17, .46, .08, .03), rb, T(e * .20, .24, .08) @ R("z", e * 28), node)
                s.add(sphere(.15, 20, .8, 1.1, 1), tie, T(0, .52, .08), node)
            self.items.append((i, node))
        # the shift
        crew = (("#8a3f63", "elf", "#f0c9a2"), ("#3f7fa6", "hard", "#a8714a"), ("#6d8f3c", "santa", "#e2b48a"), ("#c4574a", "party", "#7d4e33"))
        self.crew, self.hooks = [], []
        for x, q in zip(STATION, crew + (None,)):
            m = T(x, 1.35, -5.7)
            if q:
                p = Peg(s, m, n, body=q[0], skin=q[2], scale=1.05, beanie=False)
                hat13(s, p, q[1])
            else:
                p = Peg(s, m, n, scale=1.05)
                self.feel = face(s, p)
                self.sweat = s.add(lathe(fillet([(0, 0), (.085, .05), (.07, .14), (0, .30)], .03, 3), 20), mat("#8fd4f2", .08, coat=1, emit="#8fd4f2", glow=.25), parent=p.head)
            self.crew.append(p)
            h = n.node()
            st = steel(rough=.2)
            s.add(tube(smooth_path([(0, .9, 0), (0, .45, 0), (.02, .28, -.1), (.02, -.06, -.12), (0, -.24, .16), (0, -.08, .42), (0, .1, .46)], 40), .085, 10), st, parent=h)
            s.add(sphere(.24, 24), red, T(0, 1.0, 0), h)
            s.add(cyl(.05, 14, .01, seg=10), mat("#2a2a2e", .5, .6), T(0, 1.1, 0), h)
            self.hooks.append(h)
        self.arms = [RobotArm(s, x, n) for x in STATION]
        w = L(13)
        self.caps = [Caption(s, [w[0], w[1], sung(w[2], ("op", 101), ("ti", 101.5), ("miz", 102), ("ing,", 103))], (0, 0, -.75), 1.7, 14.4, "pop", leave=104.0, parent=n),
                     Caption(s, [sung(w[3], ("ac", 104), ("cel", 104.5), ("er", 105), ("at", 105.5), ("ing", 106.5))], (0, 0, -.75), 2.15, 14.2, "pop", parent=n)]
        s.panel((-2, 12.5, -4.9), (0, 3, -4.6), 14, 1.8, 2.6, "#ffe3b8", n)
        s.panel((-6.5, 8.6, 1.8), (0, 3.2, -4.8), 7, 3, 5.2, "#ffd9ae", n)
        s.panel((7.8, 5.5, 1.5), (1, 3.5, -6), 3, 6, 2.6, "#a9c8ff", n)
        s.bulb((-.5, 8.6, -7.6), .7, "#ffdca8", .25, n, hidden=True)

    def play(self, s, b):
        t = twos(b)
        d = traveled(b)
        rush = ramp(b, 104, 106.6)
        o = (d * 3) % .54
        self.slats.m = np.array([T(-9.0 + .54 * i + o, 1.77, -3.88) for i in range(34)])
        for i, q in self.items:
            x = -6 + 3 * (d - i)
            q.show = -9.6 < x < 9.6
            wob = .035 * rush * math.sin(b * 60 + i)
            q.m = T(x, 1.84 + abs(wob), -3.88) @ R("z", 60 * wob)
        # split flap: another breakthrough, back to zero
        a = 0.0
        for h in GRAB[:4] + (104.0, 104.5, 105.0, 105.5, 106.0, 106.5, 107.0):
            if h <= b < h + .34:
                a = 180 * into(ramp(b, h, h + .34), 2)
        self.flap.m = T(0, 0, .13) @ R("x", a)
        self.needle.m = T(0, 0, .27) @ R("z", keys(b, (103.9, 72), (104.15, 40), (104.45, 38), (104.65, 8), (104.95, 6), (105.15, -28), (105.45, -30), (105.65, -56), (106.4, -58), (106.7, -80)) + 2.5 * math.sin(b * 23) * (.3 + rush))
        phase = d
        for i, (p, hook, arm, h, x) in enumerate(zip(self.crew, self.hooks, self.arms, GRAB, STATION)):
            me = i == 4
            u = t - h
            work = TAU * traveled(t) + i * .6
            fore = 62 + 20 * math.sin(work)
            arms = ((4 + 5 * math.sin(work), fore), (4 - 5 * math.sin(work), 62 - 20 * math.sin(work)))
            gone = [g for g in GRAB[:i] if g <= t]
            head = [5 * math.sin(work * .5), 17, 0]
            if gone and u < -.3:       # look at the empty place, then work faster
                since = t - gone[-1]
                k = smooth(ramp(since, .02, .16)) * (1 - smooth(ramp(since, .75, 1.0)))
                head = [mix(head[0], -52, k), mix(17, 4, k), 5 * k]
            y, sway, squash = 0.0, 0.0, 0.0
            if me and t > 101:
                shiver = .8 * ramp(t, 101, 103) + 1.6 * rush
                head[2] += shiver * math.sin(t * 29)
                if t > 104:
                    head = [10 * math.sin(work * .25), 14, shiver * 2 * math.sin(t * 29)]
            if -.42 < u < 0:
                head = [0, -20 * smooth(ramp(u, -.42, -.2)), 0]
                squash = .07 * smooth(ramp(u, -.16, -.02))
            if u >= 0:
                f = t * 13 + i
                arms = ((58 + 22 * math.sin(f), 40 + 45 * math.cos(f * 1.1)), (58 - 22 * math.sin(f * .9), 40 + 45 * math.sin(f * 1.2)))
                head = [18 * math.sin(f * .7), 10, 8 * math.sin(f * .8)]
                sway = 9 * math.sin(t * 7 + i) * min(1, u * 3)
            v = b - h
            if v >= 0:
                y = 3.25 * back(ramp(v, 0, .55), 1.0) if me else 9.5 * into(ramp(v, 0, .62), 1.7)
            p.pose(head=head, arms=arms, hop=y, squash=squash, at=p.place @ T(0, 4.2, 0) @ R("z", sway) @ T(0, -4.2, 0) if sway else p.place)
            if me:
                self.feel(smooth(ramp(t, 101.0, 101.3)), smooth(ramp(t, 106.35, 106.5)))
            p.root.show = y < 9
            drop = 0 if v > -.12 else 8 * (1 - out(ramp(v, -.62, -.12), 2.2))
            hook.m = T(x, 1.35 + 2.75 * 1.05 + y + drop, -5.7 - .95) @ R("z", sway * .4)
            hook.show = -.65 < v and y < 9
            k = back(ramp(v, .50, .85), 1.5) if v > .5 else 0.0  # not before there is room
            arm.pose(k, phase + i * .31, rush, smooth(ramp(b, 106.35, 106.6)) if i > 2 else 0.0)
        q = (t * 1.7) % 1.0
        self.sweat.m = T(.50, .92 - .5 * q * q, .55) @ S(clamp(6 * q) * (1 if t > 101 else 0) + 1e-3)
        for c in self.caps:
            c.frame(b)
        z = smooth(ramp(b, 103.4, 107.0))
        shake = .035 * rush * math.sin(b * 47)
        return dict(pos=mix((-.3, 5.3, 19.6), (.35, 5.2, 18.6), z) + (0, shake, 0), target=mix((-.1, 4.35, -4), (.15, 4.35, -4), z) + (0, shake * .6, 0), fov=25.5, focus=(0, 3.6, -4.2), aperture=.10)


# ---------------------------------------------------------------- 14

PEARL = 0.092


def on_surface(mesh, n, g, m=None):
    """Random points spread evenly over a mesh."""
    v = mesh.v if m is None else mesh.at(m).v
    a, b, c = (v[mesh.f[:, k]].astype(float) for k in range(3))
    ar = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    i = g.choice(len(ar), n, p=ar / ar.sum())
    u, w = g.random(n), g.random(n)
    f = u + w > 1
    u[f], w[f] = 1 - u[f], 1 - w[f]
    return a[i] + (b[i] - a[i]) * u[:, None] + (c[i] - a[i]) * w[:, None], ar.sum()


def settle(cand, k, g, rounds=14):
    """Pick k points out of a dense cloud so they sit like beads: evenly, touching."""
    c = cand[g.choice(len(cand), min(k, len(cand)), replace=False)]
    for _ in range(rounds):
        i = cKDTree(c).query(cand)[1]
        cnt = np.bincount(i, minlength=len(c))
        s = np.stack([np.bincount(i, cand[:, j], len(c)) for j in range(3)], 1)
        c = np.where(cnt[:, None] > 0, s / np.maximum(cnt, 1)[:, None], c)
    return cand[cKDTree(cand).query(c)[1]]


class Atoms(Door):
    """I feel my atoms rearranging: Peg is made of sugar pearls, and something needs them for door 15."""
    n, span = 14, (108.1, 115.7)
    look = dict(ev=0.15)
    whip_out = .36      # hold the finished door as long as we can
    SC, WIDE, TALL, FOOT = 1.56, 12.7, 6.95, 1.72

    def slices_at(self, b):
        return max(super().slices_at(b), 4 if b > 112.1 else 2 if b > 108.9 else 1)

    def pearls(self, s, n):
        """Match every pearl of Peg with a place on the door, color by color."""
        g = np.random.default_rng(14)
        ghost = self.ghost = Peg(s, T(0, self.FOOT, -4.2), n, scale=self.SC)
        ghost.root.show = False
        r = PEARL / self.SC
        cell = (2 * r) ** 2 * .866 * 1.02
        bi, hi = ghost.body.items, ghost.head.items
        groups = {k: [] for k in ("amber", "teal", "skin", "cream")}   # (part, points)

        def lay(col, part, meshes, keep=None):
            pts, area = [], 0.0
            for mesh, m in meshes:
                p, ar = on_surface(mesh, 26000, g, m)
                pts.append(p[:max(1, int(26000 * ar / 14))] if len(meshes) > 1 else p)
                area += ar
            p = np.concatenate(pts)
            if keep is not None:
                ok = keep(p)
                area *= ok.mean()
                p = p[ok]
            groups[col].append((part, settle(p, int(area / cell), g)))

        lay("amber", 0, [(bi[0].mesh, bi[0].m)], lambda p: p[:, 1] < 2.36)
        lay("amber", 0, [(bi[1].mesh, bi[1].m)], lambda p: np.linalg.norm(p - (0, 3.11, 0), axis=1) > .73)
        for a in (0, 1):
            it = ghost.arms[a].items
            lay("amber", 2 + a, [(it[0].mesh, it[0].m)], lambda p: p[:, 1] > -1.05)
            lay("skin", 2 + a, [(it[1].mesh, it[1].m)])
        lay("skin", 1, [(hi[0].mesh, hi[0].m)], lambda p: p[:, 1] < .90 + .10 * p[:, 2])
        lay("teal", 1, [(hi[6].mesh, hi[6].m)], lambda p: p[:, 1] > 1.12)
        lay("teal", 1, [(hi[7].mesh, hi[7].m)], lambda p: np.hypot(p[:, 0], p[:, 2]) > .76)
        lay("cream", 1, [(sphere(.27, 24), T(0, 1.86, -.12))])
        part = {k: np.concatenate([np.full(len(p), i) for i, p in v]) for k, v in groups.items()}
        home = {k: np.concatenate([p for _, p in v]) for k, v in groups.items()}
        # drawstrings are cream beads in the hoodie
        am = home["amber"]
        string = np.zeros(len(am), bool)
        for x in (-1, 1):
            line = smooth_path([(x * .13, 2.28, .60), (x * .17, 2.02, .80), (x * .195, 1.62, .90)], 14)
            string[np.unique(cKDTree(am).query(line)[1])] = True
        string &= part["amber"] == 0
        home["cream"], part["cream"] = np.concatenate([home["cream"], am[string]]), np.concatenate([part["cream"], part["amber"][string]])
        home["amber"], part["amber"] = am[~string], part["amber"][~string]
        # face: two eyes, two cheeks, a mouth
        eyes = np.array([(-.24, .66, .735), (.24, .66, .735)])
        mouth = np.array([(-.12, .345, .655), (-.045, .32, .675), (.045, .32, .675), (.12, .345, .655)])
        sk = home["skin"]
        far = cKDTree(np.concatenate([eyes, mouth])).query(sk)[0] > np.where(sk[:, 1] > .55, .098, .058)
        far |= part["skin"] != 1
        sk, ps = sk[far], part["skin"][far]
        cheek = (cKDTree(np.array([(-.44, .45, .59), (.44, .45, .59)])).query(sk)[0] < .115) & (ps == 1)
        home["pink"], part["pink"] = sk[cheek], ps[cheek]
        home["skin"], part["skin"] = sk[~cheek], ps[~cheek]
        # the door, bead by bead
        W_, H_, p2 = self.WIDE, self.TALL, 2 * PEARL
        ys = np.arange(PEARL, H_, p2 * .866)
        lat = np.concatenate([np.stack([np.arange(-W_ / 2 + (PEARL if j % 2 else 2 * PEARL), W_ / 2, p2), np.full(len(np.arange(-W_ / 2 + (PEARL if j % 2 else 2 * PEARL), W_ / 2, p2)), y)], 1) for j, y in enumerate(ys)])
        ed = np.minimum(W_ / 2 - np.abs(lat[:, 0]), np.minimum(lat[:, 1], H_ - lat[:, 1]))
        f = font()
        gl, wd = f.layout("15", 6.3)
        num = unary_union([affinity.translate(affinity.scale(p, 6.3, 6.3, origin=(0, 0)), x - wd / 2, (H_ - 6.3 * f.cap) / 2) for q, x, _ in gl for p in f.polygons(q)])
        in_num, in_frame = contains_xy(num, lat[:, 0], lat[:, 1]), ed < .62
        knob = np.array([W_ / 2 - 1.45, H_ / 2, .78])
        flat = lambda q, z: np.concatenate([q, np.full((len(q), 1), z)], 1)
        rest = ~in_num & ~in_frame
        aim = {"amber": flat(lat[rest], 0), "teal": np.concatenate([flat(lat[in_num], .20)]), "skin": flat(lat[in_frame], .22)}
        n_knob = len(home["cream"])
        ball, _ = on_surface(sphere(.62, 40), 9000, g)
        kn = settle(ball, max(n_knob, 150), g)
        aim["cream"] = kn + knob
        aim["pink"] = np.array([(x + dx, -.17 + dy, .55) for x in (-.36, .36) for dx, dy in ((0, 0), (.1, .09), (-.1, .09), (.1, -.09), (-.1, -.09), (0, .18), (0, -.18), (.2, 0), (-.2, 0), (.2, .1))][:max(1, len(home["pink"]))]) + knob
        P0, PT, P1, C, K, kind, inner = [], [], [], [], [], [], []
        col = {"amber": AMBER, "teal": "#1c6a6c", "skin": "#f0b688", "cream": "#f7ecd6", "pink": "#e0705f"}
        for q, k in enumerate(("amber", "skin", "teal", "cream", "pink")):
            a, pa, z = home[k], part[k], aim[k]
            under = np.zeros(max(len(a), len(z)), bool)
            under[len(a):] = True
            if len(a) < len(z):     # fill him in: a second layer under the first
                more = len(z) - len(a)
                deep = {0: (0, 1.2, 0), 1: (0, .75, 0) if k != "teal" else (0, 1.1, 0), 2: (0, -.6, 0), 3: (0, -.6, 0)}
                i = g.choice(len(a), more, replace=more > len(a))
                c = np.array([deep[int(x)] for x in pa[i]], float)
                body = pa[i] == 0
                c[body, 1] = a[i][body, 1]
                b_ = c + (a[i] - c) * g.uniform(.45, .84, more)[:, None]
                a, pa = np.concatenate([a, b_]), np.concatenate([pa, pa[i]])
            elif len(z) < len(a):   # or thicken the door
                i = g.choice(len(z), len(a) - len(z), replace=len(a) > 2 * len(z))
                z = np.concatenate([z, z[i] - (0, 0, p2 * .9)])
            # neighbors leave together and land together, so they fly as ribbons
            i = np.argsort(a[:, 1] + (pa == 1) * 2.4 + (pa > 1) * 1.7 + g.normal(0, .16, len(a)))
            j = np.argsort((z[:, 0] if k != "skin" else np.arctan2(z[:, 1] - H_ / 2, z[:, 0])) + g.normal(0, .35, len(z)))
            P0.append(a[i]), PT.append(pa[i]), P1.append(z[j]), kind.append(np.full(len(a), q)), inner.append(under[i])
            C.append(np.array(rgb(col[k]))[None] * g.uniform(.86, 1.10, (len(a), 1))), K.append(np.full(len(a), PEARL))
        blk = np.array(rgb("#1a1210"))
        for pts, z, size in ((eyes, [(-.22, .12, .60), (.22, .12, .60)], .165), (mouth, [(-.12, -.27, .58), (-.04, -.23, .60), (.04, -.23, .60), (.12, -.27, .58)], .052)):
            inner.append(np.zeros(len(pts), bool))
            P0.append(pts), PT.append(np.ones(len(pts), int)), P1.append(np.array(z) + knob), C.append(np.repeat(blk[None], len(pts), 0)), K.append(np.full(len(pts), size)), kind.append(np.full(len(pts), 5))
        self.p0, self.pt, self.p1 = np.concatenate(P0), np.concatenate(PT).astype(int), np.concatenate(P1) + (0, self.FOOT, -4.5)
        self.k, self.kindof, col = np.concatenate(K), np.concatenate(kind), np.concatenate(C)
        self.inner = np.concatenate(inner)
        N = len(self.p0)
        self.band = np.arange(N) % 5        # which of five ribbons a pearl flies in
        self.rank = np.zeros(N)
        for q in range(6):
            i = self.kindof == q
            self.rank[i] = (np.arange(i.sum()) + .5) / i.sum()
        go = np.array([112.20, 112.95, 113.15, 113.35, 113.5, 113.6])[self.kindof]
        wide = np.array([.75, .45, .35, .25, .1, .0])[self.kindof]
        self.go = go + wide * self.rank + g.uniform(-.05, .05, N)
        land = np.array([113.95, 114.3, 114.5, 114.8, 114.85, 114.9])[self.kindof] + np.array([.45, .2, .12, .1, .05, .05])[self.kindof] * self.rank
        self.fly = land - self.go
        self.rnd = g.uniform(-1, 1, (N, 4))
        self.beads = s.cloud(sphere(1.0, 18), mat("#ffffff", .34, coat=1.0, coat_rough=.07, wrap=.18), places(self.p0), n, col)

    def set(self, s, n):
        wall = plaster("#6a2038", "#4c1428")
        Room(s, back=wall, sides=plaster("#571a30", "#3f1122"), floor=wood("#4a2430", "#2c141c"), parent=n)
        # confectioner's counter
        s.add(box(15.8, 1.35, 5.6, .06), paint("#43101f", wear=.35), T(0, .67, -4.4), n)
        for x in np.arange(-6.5, 7, 2.6):
            s.add(box(2.25, .95, .1, .05), paint("#521628", wear=.5), T(x, .66, -1.58), n)
        s.add(box(16, .32, 6.0, .08), mat("#efe7e2", .22, base2="#b9a9a8", coat=.8, coat_rough=.06, kind=6, scale=.6), T(0, 1.52, -4.4), n)
        s.add(cyl(2.35, .06, .02), foil("#d9b36a"), T(0, 1.67, -4.2), n)

        def plan(d, w, h, im):
            d.rectangle((0, 0, w, h), fill=(38, 74, 116, 255))
            ink, _thin = (226, 236, 244, 255), (130, 164, 198, 255)
            for i in range(1, 16):
                d.line([(w * i / 16, 0), (w * i / 16, h)], fill=(52, 90, 134, 255), width=2)
                d.line([(0, h * i / 11), (w, h * i / 11)], fill=(52, 90, 134, 255), width=2)
            d.rectangle((w * .08, h * .20, w * .62, h * .76), outline=ink, width=9)
            d.rectangle((w * .12, h * .26, w * .58, h * .70), outline=ink, width=5)
            d.text((w * .35, h * .48), "15", font=pil_font(h * .36, "Caprasimo-Regular.ttf"), fill=ink, anchor="mm")
            c = w * .81
            d.ellipse((c - h * .10, h * .20, c + h * .10, h * .40), outline=ink, width=7)
            d.polygon([(c - h * .08, h * .40), (c + h * .08, h * .40), (c + h * .15, h * .76), (c - h * .15, h * .76)], outline=ink, width=7)
            d.line([(w * .715, h * .5), (w * .65, h * .5)], fill=ink, width=8)
            d.polygon([(w * .635, h * .5), (w * .67, h * .455), (w * .67, h * .545)], fill=ink)
            d.text((w * .08, h * .10), "NEXT DOOR", font=pil_font(h * .105, SANS, wght=700), fill=ink, anchor="lm")
            d.text((w * .08, h * .88), "material: 1 person", font=pil_font(h * .10, SANS, wght=600), fill=ink, anchor="lm")
        pl = n.node(T(5.35, 6.35, -9.85) @ R("z", -2.2))
        s.print(art(6.0, 4.1, plan, 90), 6.0, 4.1, None, pl)
        for x, y in ((-2.85, 1.9), (2.85, 1.9), (-2.85, -1.9), (2.85, -1.9)):
            s.add(sphere(.13, 16), brass(), T(x, y, .05), pl)
        # shelf of decorations
        s.add(box(6.6, .24, 1.8, .05), wood("#8c5a3c", "#5a3422"), T(-4.9, 5.0, -9.0), n)
        g = np.random.default_rng(41)
        for x, c, tag in ((-7.0, "#7fd0c0", "legs"), (-4.95, "#f2b9c4", "smiles"), (-2.9, "#f5e6c0", "elbows")):
            j = n.node(T(x, 5.12, -8.9))
            s.add(lathe(fillet([(0, .02), (.80, .02), (.84, 1.5), (.62, 1.85), (.62, 2.0)], [0, .12, .3, .1, 0], 5), 48, wear=False), glass(), parent=j)
            s.add(cyl(.70, .26, .06), brass(), T(0, 1.98, 0), j)
            p = g.uniform(-1, 1, (900, 3))
            p = p[np.hypot(p[:, 0], p[:, 2]) < 1][:430] * (.70, .62, .70) + (0, .74, 0)
            s.cloud(sphere(.092, 10), mat(c, .3, coat=1), places(p), j, np.repeat(g.uniform(.8, 1.1, (len(p), 1)), 3, 1))
            s.print(art(1.15, .55, lambda d, w, h, im, tag=tag: (d.rectangle((0, 0, w, h), fill=(246, 236, 214, 255)), d.text((w / 2, h / 2), tag, font=pil_font(h * .72, "CaveatBrush-Regular.ttf"), fill=(50, 26, 34, 255), anchor="mm")), 110), 1.15, .55, T(0, .85, .86), j)
        self.pearls(s, n)
        w = L(14)
        self.caps = [Caption(s, w[:4], (0, 0, -.75), 1.85, 13.4, "pop", leave=112.3, parent=n),
                     Caption(s, [sung(w[4], ("re", 112.5), ("ar", 113.5), ("rang", 114), ("ing", 114.5))], (0, 0, -.75), 2.0, 14.4, "pop", parent=n)]
        s.panel((-6.8, 8.7, 1.4), (0, 4.6, -4.4), 5, 3.4, 3.6, "#ffe4c4", n)
        s.panel((7.8, 7.4, -1.0), (0, 4.6, -4.4), 2.4, 5, 1.0, "#c4d2ff", n)
        s.panel((0, 8.9, -8.6), (0, 4.6, -4.4), 9, 1.4, 1.9, "#ff9fb0", n)

    def play(self, s, b):
        t = twos(b)
        # him: looks at his hands, shivers, comes apart
        look = smooth(ramp(t, 108.25, 108.7))
        lift = smooth(ramp(t, 108.35, 108.9))
        G = self.ghost
        fear = smooth(ramp(t, 110.0, 110.3))
        G.pose(head=(mix(-16 * look, 0, fear), mix(17 * look, -4, fear), 5 * look), arms=((mix(8, 20, lift) + 26 * fear, 70 * lift - 40 * fear), (mix(8, 20, lift) + 26 * fear, 78 * lift - 48 * fear)))
        M = np.stack([G.root.m @ G.body.m @ q for q in (np.eye(4), G.head.m, G.arms[0].m, G.arms[1].m)])
        q = M[self.pt]
        p = np.einsum("nij,nj->ni", q[:, :3, :3], self.p0) + q[:, :3, 3]
        r = self.rnd
        # feel: a wave runs up him
        w = t - 109
        if 0 < w < 1.6:
            front = p[:, 1] - self.FOOT - 9 * w
            amp = .16 * math.exp(-1.5 * w) + .13 * np.exp(-((front / 1.1) ** 2))
            p = p + amp[:, None] * np.stack([np.sin(t * 34 + p[:, 1] * 3.1), .5 * np.sin(t * 29 + p[:, 0] * 4), .6 * np.sin(t * 31 + p[:, 1] * 2.3)], 1)
        # atoms: gaps open, twice
        gap = .42 * back(ramp(b, 110 - .06, 110.3), 2.2) + .40 * back(ramp(b, 110.5 - .06, 110.85), 2.2) + .10 * ramp(b, 111, 112.4)
        if gap > 0:
            c = np.stack([.25 * p[:, 0], self.FOOT + .35 + .88 * (p[:, 1] - self.FOOT), -4.2 + 0 * p[:, 0]], 1)
            p = p + (p - c) * gap * (.62, .42, .62) + r[:, :3] * .13 * gap
            hang = np.stack([np.sin(b * 1.9 + r[:, 0] * 9), np.sin(b * 2.3 + r[:, 1] * 9), np.sin(b * 2.1 + r[:, 2] * 9)], 1)
            p = p + .06 * gap * hang
        # rearranging: out of him, around the room, into the wall of beads
        u = np.clip((b - self.go) / self.fly, 0, 1)
        on = u > 0
        if on.any():
            e = ease(u ** .92)
            z0, z1 = p, self.p1
            cz, sx = -4.6, 1.75
            a0, a1 = np.arctan2(z0[:, 2] - cz, z0[:, 0] / sx), np.arctan2(z1[:, 2] - cz + .4, z1[:, 0] / sx)
            r0, r1 = np.hypot(z0[:, 2] - cz, z0[:, 0] / sx), np.hypot(z1[:, 2] - cz + .4, z1[:, 0] / sx)
            turn = (a1 - a0) % TAU
            turn = np.where(turn < .7 * np.pi, turn + TAU, turn)      # everyone goes at least a third of the way around
            a = a0 + turn * e
            swell = np.sin(np.pi * e)
            w = np.sqrt(swell) * .92       # mid-flight they sort themselves into a funnel of ribbons
            rad = (r0 + (r1 - r0) * e) * (1 - w) + w * (1.35 + .42 * self.band + .22 * r[:, 0])
            y = (z0[:, 1] + (z1[:, 1] - z0[:, 1]) * e) * (1 - w) + w * (2.75 + 1.22 * self.band + .50 * np.sin(a + self.band * 1.3) + .20 * r[:, 1])
            z = np.clip(cz + rad * np.sin(a) * .95 - .4 * e, -9.6, -1.35)
            path = np.stack([sx * rad * np.cos(a), y, z], 1)
            path += (swell * .09)[:, None] * np.stack([np.sin(a * 7 + r[:, 2] * 6), np.sin(a * 6 + r[:, 3] * 6), np.cos(a * 7 + r[:, 2] * 6)], 1)
            k = ease((u - .80) / .20)      # the last stretch drops straight into place
            path = lerp_rows(path, z1, k)
            path[:, 1] = np.clip(path[:, 1], 1.8, 8.8)
            path[:, 0] = np.clip(path[:, 0], -7.8, 7.8)
            p = np.where(on[:, None], path, p)
        # it knocks once when the last bead is home
        h = b - 115.0
        if h > 0:
            p = p + np.array([0, 0, .16 * math.exp(-7 * h) * math.sin(h * 26)])
        m = places(p)
        m[:, 0, 0] = m[:, 1, 1] = m[:, 2, 2] = self.k * (1 - (.24 + .40 * self.inner) * clamp(gap) * (1 - ease((b - self.go) / self.fly)))
        self.beads.m = m
        for c in self.caps:
            c.frame(b)
        z = smooth(ramp(b, 108.2, 110.4)) * (1 - smooth(ramp(b, 111.9, 113.6)))
        return dict(pos=mix((.3, 5.0, 20.0), (-.4, 5.0, 18.7), z), target=mix((0, 4.5, -4), (0, 4.35, -4), z), fov=25.5, focus=(0, 4.8, -3.6), aperture=.11)


# ---------------------------------------------------------------- 15

KNOCKS = (118.0, 119.0, 120.0, 121.0)


def stencil(text, size, x, y, bridge=.13, track=.02):
    """Letters as one shape for cutting out of a door, with thin bridges so the middles don't fall out."""
    f = font()
    g, w = f.layout(text, size, track)
    out_ = []
    for name, gx, c in g:
        for p in f.polygons(name):
            q = affinity.translate(affinity.scale(p, size, size, origin=(0, 0)), x + gx, y)
            for hole in list(q.interiors):
                h = Polygon(hole)
                a, (_, lo, _, hi) = h.centroid.x, h.bounds
                up = q.intersection(rect(a - .01, hi, a + .01, 99)).area < q.intersection(rect(a - .01, -99, a + .01, lo)).area
                q = q.difference(rect(a - bridge / 2, hi - .05, a + bridge / 2, 99) if up else rect(a - bridge / 2, -99, a + bridge / 2, lo + .05))
            out_.append((c, q.buffer(-.045).buffer(.045).simplify(.004)))      # no slivers a saw couldn't cut
    return out_, w


class Sydney(Door):
    """Sydney, please let me free: the inside of door 15. The words are the only way the light gets in."""
    n, span = 15, (115.7, 128.65)
    whip_in = whip_out = 0      # we are already inside: the first cut goes through the door
    opens, swing = -9, .1
    warm = cool = 0.0
    look = dict(ev=.25, vignette=.42, bloom=.09)
    extra = 1.6
    OUT = "#fff1d6"

    def slices_at(self, b):
        return 3 if b < 116.3 or any(abs(b - k) < .25 for k in (117.5, 123, 123.8, 125.5, 127)) else 1

    def set(self, s, n):
        self.leaf.show = False
        g = self.g = n.node(R("y", 180))     # from in here, x runs right and z comes toward us
        plank = lambda ax, c="#5b3b2a", k="#38231a": wood(c, k, axis=ax, rough=.7, coat=0)
        deep = 24
        for k in range(8):
            s.add(box(1.98, .4, deep, .05), plank(2, ("#5b3b2a", "#654230")[k % 2]), T(-7 + 2 * k, -.17, deep / 2), g)
        s.add(box(17, .4, deep, .02), plank(2), T(0, 9.16, deep / 2), g)
        for x in (-8.15, 8.15):
            for k in range(5):
                s.add(box(.4, 1.78, deep, .05), plank(2, ("#4a3a3a", "#54423e")[k % 2]), T(x, .9 + 1.8 * k, deep / 2), g)
        s.add(box(17, 9.6, .4, .02), plank(0), T(0, 4.5, deep), g)
        # the door
        self.door = g.node(T(7.92, .08, 0))
        d = self.door.node(T(-7.92, 0, 0))
        cuts, self.plates = [], []
        rows = (("Sydney,", 3.25, None, 6.05, ((0, 3, 116.0), (3, 7, 117.5))),
                ("please let", 2.5, -7.1, 3.62, ((0, 6, 123.0), (7, 10, 123.8))),
                ("me free", 2.72, None, .80, ((0, 2, 125.5), (3, 7, 127.0))))
        for text, size, x, y, plates in rows:
            w = font().layout(text, size, .02)[1]
            x = x if x is not None else (-w / 2 if text[0] == "S" else 7.35 - w)
            shapes, _ = stencil(text, size, x, y)
            cuts += [q for _, q in shapes]
            for a, z, hit in plates:
                u = unary_union([q for c, q in shapes if a <= c < z]).bounds
                p = d.node()
                m = T((u[0] + u[2]) / 2, (u[1] + u[3]) / 2, -.45)
                s.add(box(u[2] - u[0] + .24, u[3] - u[1] + .22, .12, .03), wood("#33201a", "#1f1310", rough=.85, coat=0), m, p)
                self.plates.append((p, hit))
        self.key = np.array([6.72, 4.42])
        k = Point(*self.key).buffer(.66, 40).union(Polygon([(self.key[0] - .26, self.key[1] - .3), (self.key[0] + .26, self.key[1] - .3), (self.key[0] + .42, self.key[1] - 1.42), (self.key[0] - .42, self.key[1] - 1.42)]))
        slab = rect(-7.88, 0, 7.88, 8.84).difference(unary_union(cuts)).difference(k)
        s.add(extrude(slab, .34, .02), wood("#6b4430", "#3c241a", axis=0, rough=.62, coat=.05), T(0, 0, -.2), d)
        s.add(extrude(k.buffer(.17).difference(k), .14, .04), brass(), T(0, 0, 0), d)
        for y in (.30, 8.52):
            s.add(box(15.6, .34, .16, .05), iron(), T(0, y, .02), d)
            s.cloud(sphere(.1, 12), brass(), [T(x, y, .12) for x in np.arange(-7.3, 7.4, 1.46)], d)
        # tally marks: he has been counting doors
        ch = mat("#d8d0c0", .9)
        marks = []
        for j in range(3):
            for i in range(5 if j < 2 else 4):
                z, y = 1.3 + 1.35 * j + .2 * i, 6.3
                marks.append(along((-7.98, y - .5, z), (-7.98, y + .5, z + .05)) if i < 4 else along((-7.98, y - .42, z - .95), (-7.98, y + .42, z - .05)))
        s.cloud(box(.05, 1.0, .07, .02).at(T(0, .5, 0)), ch, marks, g)
        # what's left of him in there
        self.peg = Peg(s, T(-5.2, .03, .95), g, scale=.79)
        self.feel = face(s, self.peg)
        self.near = s.bulb((-1.8, 7.8, 5.2), 1.5, "#cfe0ff", .3, g, hidden=True, spot=(9, 17), aim=(-3.35, -6.3, -4.2))
        for i, (x, z) in enumerate(((-2.9, 2.3), (-2.2, 1.7), (-3.2, 1.5))):
            s.add(walnut(i), NUT, T(x, .24, z) @ R("x", 60 * i) @ R("z", 40 + 70 * i) @ S(.46), g)
        # the eye
        self.eye = g.node()
        s.add(sphere(1.75, 48), mat("#fbf3e2", .3, coat=1, coat_rough=.04, emit="#ffe2b8", glow=.20), parent=self.eye)
        self.iris = self.eye.node()
        a = np.linspace(0, TAU, 60, False)
        s.add(sphere(.74, 40, 1, 1, .32), mat("#c8641a", .3, coat=1, emit="#ff8a1e", glow=1.0), T(0, 0, 1.62), self.iris)
        s.cloud(capsule(.018, .34, 6), mat("#5e2c08", .5, emit="#ffd070", glow=.7), [T(.36 * math.cos(x), .36 * math.sin(x), 1.86) @ R("z", math.degrees(x) - 90) @ R("x", -22) @ S(1, .9 + .3 * math.sin(7 * x), 1) for x in a], self.iris)
        s.add(sphere(.36, 32, 1, 1, .3), enamel("#0a0504"), T(0, 0, 1.84), self.iris)
        s.add(sphere(1.93, 48), glass(), parent=self.eye)
        skin = paint("#e8b48c", wear=.2)
        half = lathe(np.stack([2.05 * np.cos(np.linspace(0, math.pi / 2, 20)), 2.05 * np.sin(np.linspace(0, math.pi / 2, 20))], 1), 48)
        self.lids = [s.add(half, skin, parent=self.eye) for _ in range(2)]
        self.glint = s.bulb((self.key[0] - .5, self.key[1] + 1.0, 2.2), .0, "#fff0d8", .12, g, hidden=True)
        # dust
        r = np.random.default_rng(15)
        self.mote = r.uniform(-1, 1, (420, 5))
        self.dust = s.cloud(sphere(1.0, 8), mat("#e9d9bd", .9), places(self.mote[:, :3], 0), g)
        # outside
        self.sky_ = s.add(quad(90, 70), glow(self.OUT, 3.4), T(0, 10, -11), g, mask=1)
        self.sun = s.bulb((1.5, 19.5, -13.0), 90, "#fff0d6", .75, g, hidden=True)
        self.flood = s.panel((-2, 9, -14), (-1, 3, 4), 16, 12, .0, "#ffe9c8", g)
        self.fill = s.panel((-3, 8.5, 15), (0, 3.5, 0), 9, 5, 2.4, "#7f9cff", g)
        self.crack = s.bulb((-4.6, .8, -1.6), .9, "#ffdfae", .2, g, hidden=True)
        s.fog = (.0042,) * 3

    def grade(self, b):
        k = smooth(ramp(b, 127.15, 128.35))
        return dict(lift=tuple(np.array((.004, .004, .007)) * (1 - k) + np.array((.97, .945, .89)) * k ** 1.6), vignette=.42 * (1 - k), grain=.022 * (1 - .7 * k), ev=.25 + .5 * k)

    def play(self, s, b):
        t = twos(b)
        for p, hit in self.plates:
            f = ramp(b, hit - .17, hit + .16)
            p.m = T(0, -11 * into(f, 1.8), 0)
            p.show = f < 1
        # knocking
        hitk, thump = 0.0, 0.0
        for k in KNOCKS:
            for q, w in ((0.0, 1.0), (.25, .7)):
                hitk = max(hitk, w * (1 - ramp(abs(t - k - q), 0, .12)))
                thump += w * math.exp(-9 * (b - k - q)) * math.sin((b - k - q) * 40) if b > k + q else 0
        going = b > 127
        free = smooth(ramp(b, 127.05, 128.5))
        self.door.m = T(7.92, .08, 0) @ R("y", -112 * free ** 1.15 + .12 * thump)
        # Peg, slumped, then knocking, then looked at, then up on his feet
        up = back(ramp(t, 127.1, 127.6), 1.5) if going else 0
        slump = .13 * (1 - smooth(ramp(t, 117.3, 117.8)) * .7) * (1 - up)
        busy = smooth(ramp(t, 117.45, 117.85)) * (1 - smooth(ramp(t, 121.4, 121.7)))
        seen = smooth(ramp(t, 121.55, 121.85))
        turn = mix(mix(18, 150, busy), 40, seen)       # three quarters turned to the door, fist where we can see it
        head = mix(mix((8, 24, 6), (-30, -10, 0), busy), (42, -22, 0), seen)
        beg = seen * (1 - up)
        ar = mix(mix((14, 12), (16, 12), busy), (26, 60 + 8 * math.sin(t * 9)), beg)
        al = mix(mix((14, 12), (14, 142 - 52 * hitk), busy), (26, 60 + 8 * math.sin(t * 9 + 1)), beg)
        if going:
            ar, al, head, turn = mix(ar, (112, 20), up), mix(al, (112, 20), up), mix(head, (30, -16, 0), up), mix(40, 150, up)
        self.peg.pose(head=tuple(head), arms=(tuple(al), tuple(ar)), squash=slump + .03 * hitk, turn=turn, lean=3 * (1 - up) * (1 - busy), hop=.55 * abs(math.sin((t - 127.3) * 6)) * (t > 127.3),
                      at=self.peg.place @ R("x", -(2 + 6 * hitk) * busy))
        self.feel(1 - up)
        # the eye finds the keyhole
        come = back(ramp(b, 121.35, 121.75), 1.2) * (1 - into(ramp(b, 126.35, 126.7), 2))
        self.eye.m = T(self.key[0] + .83 + 4.2 * (1 - come), self.key[1] - .13 + .7 * (1 - come), -1.85) @ S(.70)
        self.eye.show = come > .01
        yaw, pitch = (keys(t, *k) for k in (
            ((121.8, 0), (121.95, 16), (122.2, 16), (122.3, -15), (122.5, -15), (122.62, -11), (124.2, -11), (124.35, 0), (125.0, 0), (125.1, -11), (127, -11)),
            ((121.8, 0), (121.95, -8), (122.2, -8), (122.3, 0), (122.5, 0), (122.62, 13), (124.2, 13), (124.35, -4), (125.0, -4), (125.1, 13), (127, 13))))
        self.iris.m = R("y", yaw - 24) @ R("x", pitch)      # at rest it looks through the hole at us
        blink = max(1 - ramp(abs(t - 122.95), .02, .14), 1 - ramp(abs(t - 125.65), .02, .14))
        for l, k in zip(self.lids, (1, -1)):
            l.m = R("x", (-52 if k > 0 else 232) + k * 52 * blink)
        self.glint.power = .10 * clamp(come)
        # dust off the lintel, once per knock
        m, q = self.mote, len(self.mote) // 4
        pos, size = np.zeros((len(m), 3)), np.zeros(len(m))
        for i, k in enumerate(KNOCKS):
            j = slice(i * q, (i + 1) * q)
            u = b - k - .02 - .25 * (m[j, 3] > .3)
            v = np.maximum(u, 0)
            pos[j, 0] = m[j, 0] * 7.4 + .25 * np.sin(v * 2 + m[j, 4] * 7)
            pos[j, 1] = 8.75 - (1.5 + .9 * m[j, 3]) * v - 1.2 * (1 - np.exp(-3 * v))
            pos[j, 2] = .35 + (m[j, 2] + 1) * .9 + .3 * v
            size[j] = np.where((u > 0) & (pos[j, 1] > .05), .022 + .016 * np.abs(m[j, 1]), 0)
        pm = places(pos)
        pm[:, 0, 0] = pm[:, 1, 1] = pm[:, 2, 2] = size
        self.dust.m = pm
        # one long bloom
        self.crack.power = .9 * (1 - ramp(b, 127.0, 127.3))
        self.sun.power = 90 * (1 + 1.6 * free)
        self.flood.power = 55 * free
        self.sky_.emit = 1 + 2.2 * free
        k = out(ramp(b, 115.7, 116.15), 3)
        push = smooth(ramp(b, 117.8, 121.3)) * (1 - smooth(ramp(b, 122.4, 123.1)))
        near = smooth(ramp(b, 126.9, 128.6))
        pos = np.array(mix((.2, 5.7, 14.6), (-.1, 5.3, 13.5), push)) + (0, 2.6 * (1 - k), -.6 * near)
        tgt = np.array(mix((0, 3.95, 0), (0, 3.95, 0), push)) + (0, 4.0 * (1 - k), 0) + (0, .03 * thump, 0)
        loc = lambda p: (-p[0], p[1], -p[2])
        return dict(pos=loc(pos), target=loc(tgt), fov=42, focus=loc((0, 4.2, .1)), aperture=.05)


# ---------------------------------------------------------------- 16

BOOM = 136.0


def nut_label(d, w, h, im):
    red, cream, dark, teal = (190, 40, 36, 255), (250, 238, 210, 255), (52, 28, 30, 255), (28, 104, 108, 255)
    d.rectangle((0, 0, w, h), fill=teal)
    d.rectangle((0, h * .055, w, h * .085), fill=(240, 180, 60, 255))
    d.rectangle((0, h * .915, w, h * .945), fill=(240, 180, 60, 255))
    c = w / 2
    d.ellipse((c - w * .225, h * .13, c + w * .225, h * .76), fill=cream)
    f = lambda k, name="Caprasimo-Regular.ttf": pil_font(h * k, name)
    d.text((c, h * .305), "MIXED", font=f(.205), fill=red, anchor="mm")
    d.text((c, h * .495), "NUTS", font=f(.235), fill=red, anchor="mm")
    d.text((c, h * .655), "may contain traces of basilisk", font=pil_font(h * .050, SANS, wght=600), fill=dark, anchor="mm")
    d.rounded_rectangle((c - w * .125, h * .775, c + w * .125, h * .885), h * .02, fill=red)
    d.text((c, h * .829), "DO NOT OPEN", font=pil_font(h * .078, SANS, wght=700), fill=cream, anchor="mm")


def can_label(name, back_, ink):
    def draw(d, w, h, im):
        d.rectangle((0, 0, w, h), fill=back_)
        d.rectangle((0, h * .28, w, h * .76), fill=(248, 238, 214, 255))
        # once, on the side that faces us: w goes all the way around, so half of it is already the edge
        d.text((w * .5, h * .52), name, font=pil_font(min(h * .30, w * .40 / len(name)), "Caprasimo-Regular.ttf"), fill=ink, anchor="mm")
    return draw


def wrap(r, h, arc=360.0):
    """Paper around a can: uv runs left to right and top to bottom, the middle of the art faces +z."""
    a = math.radians(arc)
    return sheet(lambda U, V: (r * np.sin((U - .5) * a), h * (1 - V), r * np.cos((U - .5) * a)), 90, 2)


def stitch():
    """One knitted V."""
    leg = lambda k: sphere(1.0, 12).at(T(k * .27, 0, 0) @ R("z", k * -27) @ S(.31, .74, .22))
    return join(leg(-1), leg(1))


def snake_head():
    def f(p):
        q = mirror(p)
        a = blend(.35, d_ball(p, (0, .55, 0), (1.02, 1.05, .80)), d_ball(p, (0, 1.45, .06), (.92, .85, .55)))
        a = blend(.25, a, d_ball(q, (.52, .75, -.55), (.42, .46, .42)))
        return carve(.08, a, d_ball(p, (0, 2.2, .42), (.80, 1.55, .20)), d_ball(q, (.25, 2.28, -.22), (.07, .12, .09)))
    return sdf(f, (-1.3, -.75, -1.35), (1.3, 2.6, 1.1), .045)


class Boom(Door):
    """I hear the basilisk boom: a can marked DO NOT OPEN, and the oldest prank there is."""
    n, span = 16, (132.6, 137.0)
    whip_in = 0
    whip_out = .42
    opens = -2.0
    look = dict(ev=.1)
    CAN, TOP = np.array([1.45, 1.42, -5.3]), 4.35      # where the can stands, and how tall it is

    def slices_at(self, b):
        return 6 if BOOM - .06 < b < BOOM + .7 else 1

    def set(self, s, n):
        Room(s, back=plaster("#dd93a8", "#cc7d95"), sides=plaster("#c4748c", "#b0627b"), floor=wood("#8a5a42", "#5c3829"), parent=n)
        # pantry: tiled backsplash, shelf, neighbors of the can
        s.cloud(box(1.22, 1.22, .12, .05), ceramic("#f4e3d4"), [T(-7.6 + 1.27 * i, 2.0 + 1.27 * j, -9.92) for i in range(13) for j in range(3)], n, np.array([(1, .97, .93) if (i * 7 + j * 3) % 5 else (.42, .72, .68) for i in range(13) for j in range(3)]))
        s.add(box(16, .28, 1.9, .06), wood("#a56a45", "#6f4229"), T(0, 5.95, -9.0), n)
        for x in (-6, 0, 6):
            s.add(tube(smooth_path([(x, 5.8, -8.2), (x, 5.3, -8.6), (x, 5.0, -9.8)], 12), .08, 8), brass(), parent=n)
        shelf = ((-6.9, .78, 1.8, "SALT", (60, 110, 140, 255), "#e6e1d6"), (-5.0, .95, 2.35, "PECANS", (150, 70, 40, 255), "#d9b36a"), (-2.75, .85, 1.55, "GPUS", (56, 120, 72, 255), "#d9d9dc"), (3.9, .9, 1.7, "HOPE", (222, 160, 50, 255), "#d9d9dc"), (5.85, 1.0, 2.4, "CASHEWS", (90, 60, 120, 255), "#d9b36a"))
        for x, r, h, name, c, m_ in shelf:
            q = n.node(T(x, 6.09, -8.95) @ R("y", -x * 1.6))
            s.add(cyl(r, h, .06), steel(rough=.3), parent=q)
            s.add(cyl(r * 1.03, .16, .04), metal(m_, .25), T(0, h - .1, 0), q)
            s.add(wrap(r * 1.012, h * .84), s.printed(art(TAU * r, h * .84, can_label(name, c, (60, 34, 34, 255)), 120)), T(0, h * .05, 0), q)
        # counter with drawers
        s.add(box(16, 1.3, 5.4, .06), paint("#7d2f3c", wear=.45), T(0, .65, -5.0), n)
        for x in (-6.2, -2.07, 2.07, 6.2):
            s.add(box(3.8, .98, .12, .06), paint("#8d3745", wear=.6), T(x, .64, -2.27), n)
        s.add(box(16, .22, 5.8, .06), wood("#c58a57", "#8a5631"), T(0, 1.31, -5.0), n)
        for i, (x, z) in enumerate(((5.0, -3.6), (5.7, -4.5), (6.4, -3.4), (4.6, -4.6))):
            s.add(walnut(i), NUT, T(x, 1.72, z) @ R("x", 80 * i) @ R("y", 50 * i) @ S(.62), n)
        # the can
        self.can = n.node()
        st = steel(rough=.22)
        R_ = self.R = 2.05
        s.add(lathe(fillet([(0, 0), (R_, 0), (R_ + .07, .07), (R_, .14), (R_, self.TOP - .14), (R_ + .07, self.TOP - .07), (R_, self.TOP), (R_ - .12, self.TOP), (R_ - .12, .2), (0, .2)], .035, 3), 72), st, parent=self.can)
        s.add(wrap(R_ + .015, self.TOP - .42), s.printed(art(TAU * R_, self.TOP - .42, nut_label, 100), rough=.5, coat=.35), T(0, .21, 0), self.can)
        self.lid = n.node()
        rr = np.linspace(R_ - .05, 0, 26)
        self.dome = self.lid.node()
        s.add(lathe(np.stack([rr, .5 * (1 + np.cos(np.pi * rr / R_))], 1), 64, 180), metal("#e2b04a", .2), parent=self.dome)
        s.add(lathe(fillet([(R_ - .1, -.02), (R_ + .11, -.42), (R_ + .15, -.42), (R_ + .15, .03), (R_ - .1, .06)], .05, 4), 72), metal("#e2b04a", .22), parent=self.lid)
        s.add(cyl(R_ - .05, .04, .01), metal("#b98d38", .3), T(0, -.06, 0), self.lid)
        self.peg = Peg(s, T(-1.95, 1.42, -4.75), n, scale=1.08)
        self.feel = face(s, self.peg)
        # the snake: wire, then wool, then a face
        g = np.random.default_rng(16)
        self.wire = [s.add(torus(.60, .055, 32, 8), steel(rough=.18), parent=n) for _ in range(17)]
        self.rows, self.round = 66, 18
        k, j = np.meshgrid(np.arange(self.rows), np.arange(self.round), indexing="ij")
        dia = (np.abs(((k + 7) % 14) - 7) + np.abs(((j + 4.5) % 9) - 4.5) * 1.5)
        lime, gold_, coral, dark = (np.array(rgb(c)) for c in ("#5fae3c", "#f4c63d", "#e8566a", "#1f6b3c"))
        col = np.where((dia < 2.2)[..., None], coral, np.where((dia < 4.4)[..., None], gold_, np.where((k % 14 == 0)[..., None], dark, lime)))
        self.wool = s.cloud(stitch(), cloth("#ffffff", scale=1.6), np.repeat(np.eye(4)[None], self.rows * self.round, 0), n, (col * g.uniform(.88, 1.08, (*k.shape, 1))).reshape(-1, 3))
        self.core = s.cloud(cyl(1.0, 1.0, .02, seg=32), cloth("#2c6b2c"), np.repeat(np.eye(4)[None], self.rows, 0), n)
        hd = self.head = n.node()
        green = cloth("#5fae3c", scale=1.6)
        s.add(snake_head(), green, parent=hd)
        s.add(sphere(1.0, 32, .74, .95, .12), felt("#8f1f33"), T(0, 1.10, .42), hd)
        jaw = hd.node(T(0, .35, .50) @ R("x", 30))
        s.add(sphere(1.0, 40, .82, 1.0, .24), cloth("#f0d07a"), T(0, .85, .10), jaw)
        s.add(sphere(1.0, 32, .70, .88, .12), felt("#8f1f33"), T(0, .86, -.10), jaw)
        self.tongue = hd.node(T(0, 1.0, .52))
        fork = Polygon([(-.2, 0), (.2, 0), (.19, 1.7), (.52, 2.45), (.30, 2.52), (0, 1.98), (-.30, 2.52), (-.52, 2.45), (-.19, 1.7)]).buffer(.05)
        s.add(extrude(fork, .09, .03), felt("#ff4a63"), parent=self.tongue)
        for x in (-1, 1):     # buttons, sewn on with a cross
            e = hd.node(T(x * .56, 1.12, -.86) @ R("x", -131) @ R("y", x * 14))
            s.add(cyl(.40, .13, .05), plastic("#1b1722", .55), R("x", 90), e)
            s.add(torus(.33, .05, 32).at(R("x", 90)), plastic("#2a2436", .5), T(0, 0, .13), e)
            for a in (45, -45):
                s.add(capsule(.03, .34, 8).at(T(0, -.17, 0)), cloth("#f6ead0"), T(0, 0, .155) @ R("z", a), e)
        crown = Polygon([(-.55, 0), (.55, 0), (.66, .62), (.32, .34), (0, .78), (-.32, .34), (-.66, .62)])
        s.add(extrude(crown, .14, .03), felt("#f6c437"), T(0, .30, -.72) @ R("x", -90 - 15), hd)
        # confetti
        N = 420
        self.cv = np.stack([g.normal(0, 1.0, N) * 6.5, g.uniform(4, 19, N), g.uniform(-3, 13, N)], 1)
        self.cs, self.cr = g.uniform(.6, 1.4, N), g.uniform(0, 360, (N, 3))
        self.bits = s.cloud(box(.26, .02, .18, .005), paper("#ffffff"), np.repeat(np.eye(4)[None], N, 0), n, confetti(g, N, ("#e8566a", "#f4c63d", CREAM, "#2c8f8b", "#5fae3c")))
        w = L(16)
        self.caps = [Caption(s, [*w[:3], sung(w[3], ("bas", 134), ("i", 134.5), ("lisk", 135))], (0, 0, -.75), 1.8, 13.6, "pop", leave=136.12, parent=n)]
        self.boom = Caption(s, w[4:], (1.55, .1, -.55), 4.1, 11.4, "none", parent=n, depth=.6)
        # each letter flies on its own
        whole = self.boom.parts[0][0]
        self.letters = []
        for i, (it_face, it_side) in enumerate(zip(whole.items[::2], whole.items[1::2])):
            q = self.boom.root.node()
            q.items = [it_face, it_side]
            self.letters.append((q, it_face, it_side, it_face.m))
        whole.items = []
        s.panel((-6.5, 8.7, 2.2), (0, 3.6, -4.5), 6, 3.4, 3.4, "#fff0dc", n)
        s.panel((7.8, 6.5, 1.0), (1, 4, -5), 3, 5, 1.9, "#a8d0ff", n)
        s.bulb((0, 8.4, -7.3), .8, "#ffe2c8", .3, n, hidden=True)
        s.panel((-4.5, 9.5, 11), (1, 5.5, 2.5), 4, 3, 1.5, "#fff2e0", n)      # for the face, once it's out here

    def curve(self, t, a, wag):
        """The snake's line at time a after the boom: up out of the can and at the camera."""
        P = np.array([(1.45, 3.2, -5.3), (1.5, 6.2, -5.2), (2.7, 7.8, -4.4), (4.9, 7.7, -2.8), (5.4, 6.9, -.6), (3.7, 6.5, 1.0), (1.4, 6.4, 1.8), (.3, 5.8, 3.3)])
        if not hasattr(self, "_c"):
            self._c = smooth_path(P, 200)
        c = self._c
        u = np.asarray(t) * 199
        i = np.clip(np.floor(u).astype(int), 0, 198)
        p = c[i] + (c[i + 1] - c[i]) * (u - i)[:, None]
        k = np.clip(np.asarray(t), 0, 1.3)
        p[:, 0] += wag * k * np.sin(k * 7 - a * 13)
        p[:, 1] += .5 * wag * k * np.cos(k * 6 - a * 11)
        return p

    def play(self, s, b):
        t = twos(b)
        a = b - BOOM
        # the can: something in there breathes, then pushes
        push, kick = 0.0, 0.0
        for h, v in ((134.0, .42), (134.5, .72), (135.0, 1.12)):
            if b > h:
                push = v * (1 + .55 * math.exp(-5 * (b - h)) * math.cos((b - h) * 17))
                kick += math.exp(-8 * (b - h)) * math.sin((b - h) * 34)
        strain = ramp(b, 135.3, 136) ** 2
        rattle = .05 * strain * math.sin(b * 80)
        sq = .11 * math.exp(-7 * a) * math.cos(a * 22) if a > 0 else 0
        place = T(*self.CAN) @ T(rattle, 0, 0) @ R("z", 1.8 * kick + 14 * rattle) @ S(1 + .5 * sq, 1 - sq, 1 + .5 * sq)
        self.can.m = place
        if a < 0:
            self.lid.m = place @ T(0, self.TOP + .05 * abs(kick) + .10 * strain, 0) @ R("x", 3 * kick)
            self.dome.m = S(1, max(.03, push * (1 + .25 * strain)), 1)
        else:
            f = min(a, 1.2)
            self.lid.m = T(self.CAN[0] + 7.5 * f, self.CAN[1] + self.TOP + 26 * f - 11 * f * f, self.CAN[2] + 4 * f) @ R("z", -500 * f) @ R("x", 260 * f)
            self.dome.m = S(1, 1.2, 1)
        self.lid.show = a < .9
        # Peg: ear on the can, eyes to us
        lean = keys(t, (132.6, -9), (133.0, -11), (133.9, -11), (134.05, -7), (134.3, -11), (134.55, -6), (134.8, -10), (135.05, -4), (135.4, -9), (135.95, -10))
        cup = mix(120, 128, .5 + .5 * math.sin(t * 5))
        if a < 0:
            blink = 133.3 < t < 133.45
            self.peg.pose(head=(-14 + 10 * smooth(ramp(t, 135.2, 135.5)), 2 - 6 * ramp(t, 134, 135.4), -13), arms=((10, 14), (30, cup)), lean=lean, blink=blink, hop=.10 * abs(kick), at=self.peg.place)
        else:
            c = twos(b) - BOOM
            f = clamp(c / .55)
            x, y = mix(-1.95, -5.2, out(f, 2)), 1.42 + 7.0 * f * (1 - f) * 1.25
            roll = 96 * out(f, 1.4)
            land = c - .55
            y += .35 * abs(math.sin(land * 9)) * math.exp(-5 * land) if land > 0 else 0
            wave = 25 * math.sin(c * 22)
            lift = 1.0 * smooth(f)          # lying down, the back of the coat is the floor
            self.peg.pose(head=(0, 6, 10 * math.sin(c * 14)), arms=((70 + wave, 40), (70 - wave, 40)), at=T(x, y + lift, -3.9 + .5 * f) @ R("y", 28 * f) @ R("x", -62 * f) @ R("z", .35 * roll) @ S(1.08))
        self.feel(smooth(ramp(t, 135.0, 135.3)) * (a < 0), float(a >= 0))
        # the snake
        on = a > 0
        for q in (self.wool, self.core, self.bits):
            q.show = on
        self.head.show = on
        for w in self.wire:
            w.show = on
        if on:
            e = max(.02, back(ramp(a, 0, .34), 1.5) + .05 * math.exp(-7 * a) * math.sin(a * 24))
            wag = .45 * math.exp(-5 * a) + .03
            u = np.linspace(0, 1, self.rows + 26) * e
            p = self.curve(u, a, wag)
            tan = np.gradient(p, axis=0)
            ln = np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
            tan /= ln
            X = np.array([1.0, 0, 0]) - tan * tan[:, :1]
            X /= np.linalg.norm(X, axis=1, keepdims=True)
            Z = np.cross(X, tan)
            F = np.zeros((len(p), 4, 4))
            F[:, :3, 0], F[:, :3, 1], F[:, :3, 2], F[:, :3, 3], F[:, 3, 3] = X, tan, Z, p, 1
            for i, w in enumerate(self.wire):
                w.m = F[int(3 + 1.36 * i)] @ R("x", 13) @ S(1 + .012 * i)
            G = F[25:25 + self.rows]
            step = ln[25:25 + self.rows, 0]
            f = np.linspace(0, 1, self.rows)
            rad = .70 + .16 * np.sin(np.pi * np.clip(f * 1.1, 0, 1)) + .07 * np.sin(f * self.rows * TAU / 6.2)
            rad *= np.clip(.55 + f * 8, 0, 1)
            C = G.copy()
            C[:, :3, 0] *= rad[:, None]
            C[:, :3, 2] *= rad[:, None]
            C[:, :3, 1] *= (step * 1.05)[:, None]
            self.core.m = C
            th = TAU * (np.arange(self.round) + .5) / self.round
            ring_ = np.zeros((self.round, 4, 4))
            wide = TAU / self.round
            # stitch frame: x around the snake, y along it, z out
            ring_[:, 0, 0], ring_[:, 2, 0] = np.cos(th) * wide, -np.sin(th) * wide
            ring_[:, 1, 1] = 1
            ring_[:, 0, 2], ring_[:, 2, 2] = np.sin(th) * wide, np.cos(th) * wide
            ring_[:, 0, 3], ring_[:, 2, 3], ring_[:, 3, 3] = np.sin(th) * 1.0, np.cos(th) * 1.0, 1
            D = G.copy()
            D[:, :3, 0] *= rad[:, None]
            D[:, :3, 2] *= rad[:, None]
            D[:, :3, 1] *= step[:, None]
            self.wool.m = np.einsum("aij,bjk->abik", D, ring_).reshape(-1, 4, 4)
            end = F[-1].copy()
            nod = 12 + 9 * math.exp(-7 * a) * math.sin(a * 17)
            self.head.m = end @ R("x", nod) @ S(1.02)
            self.tongue.m = T(0, 1.0, .52) @ R("x", 14 + 10 * math.sin(a * 19)) @ S(.9, .66 * clamp(a * 4), 1)
            v = 1 - math.exp(-2.6 * a)
            q = np.array([1.45, 5.9, -5.0]) + self.cv * v / 2.6 * (1.15, 1.0, 1.0) + np.array([0, -5.5, 0]) * a * a
            m = np.zeros((len(q), 4, 4))
            sp = np.radians(self.cr + 420 * a * self.cs[:, None])
            ca, sa, cb, sb = np.cos(sp[:, 0]), np.sin(sp[:, 0]), np.cos(sp[:, 1]), np.sin(sp[:, 1])
            m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = ca, -sa * cb, sa * sb
            m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = sa, ca * cb, -ca * sb
            m[:, 2, 1], m[:, 2, 2] = sb, cb
            m[:, :3, :3] *= (self.cs * np.clip(a * 12, 0, 1))[:, None, None]
            m[:, :3, 3], m[:, 3, 3] = q, 1
            self.bits.m = m
        for c in self.caps:
            c.frame(b)
        # the word comes out of the can too
        for i, (q, face, side, m0) in enumerate(self.letters):
            u = ramp(b, BOOM - .04, BOOM + .20 + .035 * i)
            q.show = b > BOOM - .04
            x = m0[0, 3]
            k = back(u, 1.8)
            hop = .22 * math.exp(-3.2 * a) * abs(math.sin(a * 9 + i)) if a > .2 else 0
            q.m = T(mix(-.1, 0, k) + x * (min(k, 1) - 1) * .75, max(0, 1 - k) * 4.2 + hop + .12, max(0, 1 - k) * -4.2) @ T(self.boom.parts[0][1], 0, 0) @ T(x, 0, 0) @ R("z", (-5, 4, -3, 6)[i] + 200 * (1 - k)) @ S(max(.02, k)) @ T(-x, 0, 0)
            face.emit = .78 + 1.3 * math.exp(-2.2 * max(0, a))
        z = smooth(ramp(b, 132.6, 135.6))
        jolt = .30 * math.exp(-5 * a) * math.sin(a * 38) if a > 0 else 0
        wide_ = out(ramp(b, BOOM, BOOM + .3), 3)
        pos = mix(mix((-.2, 5.2, 19.6), (.1, 5.0, 18.3), z), (-.1, 4.9, 19.9), wide_)
        tgt = mix(mix((-.1, 4.15, -4), (.1, 3.95, -4), z), (.0, 4.3, -3), wide_)
        return dict(pos=pos + (jolt * .5, jolt, 0), target=tgt + (jolt * .3, jolt * .7, 0), fov=25.5, focus=mix((0, 4, -3.2), (1, 4, -.2), wide_), aperture=mix(.10, .075, wide_))


SHOTS = [Optimizing(), Atoms(), Sydney(), Boom()]
