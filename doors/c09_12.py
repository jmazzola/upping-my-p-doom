"""Doors 9 to 12: a charming shadow and what casts it, ornaments that watch, a stable run, and the carousel that won't slow down."""
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box as rect
from shapely.ops import unary_union

from film import *
from house import *
from props import *
from shapes import *
from stage import *

L = lambda n: words("line", n)


# ---------------------------------------------------------------- helpers

def look_at(p, q, up=(0, 1, 0)):
    """Rotation that turns +z from p toward q."""
    z = np.asarray(q, float) - np.asarray(p, float)
    z /= np.linalg.norm(z) + 1e-12
    x = np.cross(up, z)
    x /= np.linalg.norm(x) + 1e-12
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = x, np.cross(z, x), z
    return m


def limb(a, b, ra, rb=None):
    """2D capsule from a to b."""
    return unary_union([Point(a).buffer(ra), Point(b).buffer(ra if rb is None else rb)]).convex_hull


@functools.lru_cache(None)
def eyeball():
    """Unit ball whose front half carries a flat picture, 2 by 2."""
    m = sphere(1.0, 48)
    return Mesh(m.v, m.n, m.f, m.e, np.stack([(m.v[:, 0] + 1) / 2, (1 - m.v[:, 1]) / 2], 1))


@functools.lru_cache(None)
def lid():
    """Upper half of a shell around a unit ball, with a thick rim."""
    a = np.linspace(0, math.pi / 2, 16)
    return join(lathe(np.stack([1.07 * np.cos(a), 1.07 * np.sin(a)], 1), 48, 180, wear=False), torus(1.045, 0.05, 48, 10))


def iris_art(size, ring_, inner, outer, pupil, seed=0, veins=None):
    """An iris painted with short strokes. size is its radius on a unit eyeball."""
    g = np.random.default_rng(seed)

    def draw(d, w, h, im):
        c, r = w / 2, size * w / 2
        if veins:
            for i in range(26):
                a, x = g.uniform(0, TAU), 0.98
                p = []
                while x > size * 1.12:
                    p.append((c + x * c * math.cos(a), c + x * c * math.sin(a)))
                    a, x = a + g.normal() * 0.07, x - g.uniform(.03, .07)
                    if g.random() < .10:
                        break
                if len(p) > 1:
                    d.line(p, fill=(*veins, 150), width=max(2, w // 170))
        d.ellipse((c - r, c - r, c + r, c + r), fill=(*ring_, 255))
        for i in range(520):
            a, u = g.uniform(0, TAU), g.uniform(0, 1)
            r0, r1 = r * (.30 + .3 * u), r * (.62 + .30 * g.random())
            k = g.uniform(.65, 1.25)
            col = tuple(int(clamp((inner[j] * (1 - u) + outer[j] * u) * k, 0, 255)) for j in range(3))
            d.line([(c + r0 * math.cos(a), c + r0 * math.sin(a)), (c + r1 * math.cos(a + .05), c + r1 * math.sin(a + .05))], fill=(*col, 255), width=max(2, int(w * .008)))
        pupil(d, c, r)
    return art(2, 2, draw, 230)


# ---------------------------------------------------------------- door 9

@functools.lru_cache(None)
def _link():
    return capsule(1.0, 3.0, 24).at(T(0, -1.5, 0))


@functools.lru_cache(None)
def _sucker():
    return lathe(fillet([(0, .02), (.34, .06), (.62, .42), (.95, .40), (1.0, .1), (.8, -.35), (0, -.4)], .12, 4)[::-1] * (1, 1), 20)


class Arm:
    """A tentacle that can take any curve: overlapping links along a path, with suckers on the belly."""

    def __init__(self, s, parent, skin, cup, r0, r1, n=54, mask=7, root="#1b3b40", tip="#8a4a86", suck=True):
        u = np.linspace(0, 1, n)
        self.n, self.r = n, (r0 + (r1 - r0) * u ** 0.85) * np.minimum(1, (1 - u) * 14 + .45)
        a, b = np.array(rgb(root)), np.array(rgb(tip))
        g = np.random.default_rng(int(r0 * 1e4) + n)
        tint = (a + (b - a) * (u[:, None] ** 1.7)) * (1 + .22 * np.sin(u * 60 + g.uniform(0, 6))[:, None])
        zero = np.repeat(np.eye(4)[None], n, 0)
        self.links = s.cloud(_link(), skin, zero, parent, tint, mask)
        self.at = [(i, q) for i in range(4, n - 3) for q in (-1, 1)] if suck else []
        self.cups = s.cloud(_sucker(), cup, np.repeat(np.eye(4)[None], len(self.at), 0), parent, None, mask) if suck else None

    def set(self, pts, belly=(0, -1, 0)):
        p = smooth_path(pts, self.n)
        d = np.gradient(p, axis=0)
        step = np.linalg.norm(d, axis=1)
        d /= step[:, None] + 1e-9
        w = np.asarray(belly, float)
        w = np.broadcast_to(w, p.shape) - d * (d @ w if w.ndim == 1 else (d * w).sum(1))[:, None]
        w = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-9)
        x = np.cross(d, w)
        m = np.zeros((self.n, 4, 4))
        m[:, 3, 3] = 1
        m[:, :3, 0], m[:, :3, 1], m[:, :3, 2], m[:, :3, 3] = x * self.r[:, None], d * step[:, None], w * self.r[:, None], p
        self.links.m = m
        if self.cups:
            i = np.array([a for a, _ in self.at])
            q = np.array([b for _, b in self.at])[:, None]
            o = w[i] * .86 + x[i] * q * .50
            o /= np.linalg.norm(o, axis=1, keepdims=True)
            t = np.cross(o, d[i])
            k = np.minimum(self.r[i] * .44, step[i] * .62)[:, None]
            c = np.zeros((len(i), 4, 4))
            c[:, 3, 3] = 1
            c[:, :3, 0], c[:, :3, 1], c[:, :3, 2], c[:, :3, 3] = t * k, o * k, np.cross(t, o) * k, p[i] + o * self.r[i][:, None] * .98
            self.cups.m = c
        return p


class Lies(Door):
    """See through the shoggoth's lies: a charming shadow on a paper screen, and the thing that is holding it up."""
    n, span = 9, (65.0, 73.0)
    look = dict(ev=0.25)
    warm = cool = .55
    SCREEN, LAMP = -3.4, np.array([-0.9, 7.7, -17.6])
    HEAP = np.array([-2.3, 1.75, -11.7])
    EYE = np.array([7.35, 5.5, -4.2])  # where the camera ends up

    def lift(self, z, m2):
        """Stand a shape drawn on the screen at depth z, so that its shadow lands exactly where it was drawn."""
        k = (z - self.LAMP[2]) / (self.SCREEN - self.LAMP[2])
        return T(*self.LAMP) @ S(k) @ T(*-self.LAMP) @ T(0, 0, self.SCREEN) @ m2

    def show(self, z, m2, b):
        """While we watch the screen the cards stand square to the lamp. Behind it, they are turned to face the visitor."""
        k = smooth(ramp(b, 69.7, 70.3))
        return self.lift(z, m2) * (1 - k) + k * (T(-2.0, 5.85, -11.0) @ R("y", 50) @ S(.68) @ T(.75, -5.2, 0) @ T(0, 0, (z + 9.5) * .45) @ m2)

    def set(self, s, n):
        g = np.random.default_rng(9)
        Room(s, back=plaster("#2b2440", "#1a1730"), sides=plaster("#3a2a48", "#251c36"), floor=wood("#5a3c30", "#33211c", axis=2), depth=19.6, parent=n)
        # the front of the little theater
        x0, x1, y0, y1 = -6.3, 4.5, 2.0, 8.2
        plum = paint("#4b1f3f", wear=0.35, axis=0)
        gold = brass()
        s.add(extrude(rect(-8, 0, 5.1, 9).difference(rect(x0, y0, x1, y1)), 0.3, 0.05), plum, T(0, 0, self.SCREEN + .15), n)
        s.add(extrude(rect(x0 - .42, y0 - .42, x1 + .42, y1 + .42).difference(rect(x0, y0, x1, y1)), .45, .12), wood("#c08a4c", "#80522a"), T(0, 0, self.SCREEN + .35), n)
        s.add(extrude(rect(x0 - .06, y0 - .06, x1 + .06, y1 + .06).difference(rect(x0 + .05, y0 + .05, x1 - .05, y1 - .05)), .5, .03), gold, T(0, 0, self.SCREEN + .37), n)
        s.add(quad(x1 - x0 + .1, y1 - y0 + .1), paper("#f6dfae", transl=0.62), T((x0 + x1) / 2, (y0 + y1) / 2, self.SCREEN), n)
        for i, x in enumerate(np.linspace(-6.0, 4.2, 9)):
            s.add(extrude(star(.27, .115, 5), .08, .03), gold, T(x, .98 + .12 * (i % 2), self.SCREEN + .34) @ R("z", 9 * (i % 3 - 1)), n)
        # curtains
        velvet = felt("#7d1f33")
        fold = lambda k, w, a: sheet(lambda U, V: ((U - .5) * w, V * 8.9, a * np.sin(U * k * TAU) * (.65 + .35 * V) + .05 * np.sin(U * 31 + V * 4)), 150, 16)
        s.add(fold(4, 1.5, .24), velvet, T(-7.3, 0, -2.5), n)
        self.drape = s.add(fold(7, 3.3, .22), velvet, parent=n)
        s.add(tube([(-8, 8.75, -2.5), (8, 8.75, -2.5)], .1, 12), gold, parent=n)
        # the gentleman, drawn on the screen in screen centimeters, feet at the origin, facing right
        pants = unary_union([limb((-.28, .25), (-.12, 2.3), .20, .34), limb((.38, .25), (.12, 2.3), .20, .34), limb((-.28, .13), (.12, .10), .13, .09), limb((.40, .13), (.84, .10), .13, .09)])
        coat = unary_union([blob([(-.52, 2.1), (.42, 2.05), (.55, 2.9), (.66, 3.55), (.42, 4.12), (-.18, 4.2), (-.55, 3.6), (-.46, 2.8)]), blob([(-.45, 2.5), (.05, 2.2), (-.30, 1.5), (-.86, .98), (-.80, 1.7)]),
                            limb((-.30, 3.8), (-.92, 3.05), .22, .17), limb((-.92, 3.05), (-.42, 2.55), .17, .13)])
        face = unary_union([Point(.10, 4.92).buffer(.50), limb((.05, 4.3), (.05, 4.6), .2), blob([(.45, 5.10), (.80, 4.90), (.72, 4.80), (.48, 4.78)]), blob([(.2, 4.6), (.52, 4.55), (.50, 4.38), (.2, 4.42)]),
                            LineString(smooth_path([(.42, 4.70, 0), (.66, 4.62, 0), (.88, 4.72, 0), (.90, 4.88, 0), (.80, 4.90, 0)], 20)[:, :2]).buffer(.045), Polygon([(.30, 4.18), (.66, 4.34), (.62, 4.0)]), Polygon([(.30, 4.18), (.02, 4.34), (.06, 4.0)])])
        hat = unary_union([limb((-.72, 5.26), (.86, 5.30), .075), Polygon([(-.42, 5.28), (.54, 5.30), (.63, 6.42), (-.52, 6.38)])])
        arm = unary_union([limb((0, 0), (.80, -.42), .23, .17), limb((.80, -.42), (1.62, .02), .17, .12), limb((1.50, -.06), (1.66, .06), .19), limb((1.66, .02), (2.12, .12), .085, .06), limb((1.66, -.03), (2.14, -.0), .08, .055),
                           limb((1.64, -.08), (2.05, -.13), .075, .05), limb((1.58, .08), (1.72, .36), .075, .055)])
        pot = unary_union([Point(.0, 1.62).buffer(.36), rect(-.2, 1.2, .2, 1.5), limb((-.3, 1.55), (-.72, 1.86), .10, .055), Point(.40, 1.66).buffer(.22).difference(Point(.42, 1.66).buffer(.13)), Point(0, 2.03).buffer(.08),
                           limb((-.85, 1.16), (1.05, 1.16), .05), limb((.1, .1), (.1, 1.16), .06), limb((-.35, .06), (.1, .35), .05), limb((.55, .06), (.1, .35), .05), Polygon([(.62, 1.2), (.90, 1.2), (.96, 1.48), (.56, 1.48)])])
        card = lambda p, m=paper("#b98c58"): s.add(extrude(p, .10, .015), m, parent=n)
        self.cards = dict(legs=card(pants), coat=card(coat, paper("#b3824f")), face=card(face, paper("#dcb488")), hat=card(hat, paper("#96643a")), arm=card(arm, paper("#c4955f")), tea=card(pot))
        self.held = dict(legs=(-10.2, (-.1, 1.2)), coat=(-9.4, (-.35, 3.2)), face=(-9.05, (-.3, 4.9)), hat=(-9.7, (0, 6.1)), arm=(-8.9, (.75, -.4)), tea=(-9.3, (.1, .5)))
        # the speech bubble. Its shadow comes from a stencil by the screen; the card itself hangs in a tentacle
        bub = unary_union([limb((-1.25, .05), (1.25, .05), 1.02), Polygon([(-1.7, -.6), (-1.0, -.9), (-2.25, -1.65)])])
        pil_font(100, "Caprasimo-Regular.ttf")
        word = lambda t, y: [affinity.translate(affinity.scale(p, .84, .84, origin=(0, 0)), x * .84 - w * .42, y) for q, w in [font().layout(t, 1.0)] for nme, x, _ in q for p in font().polygons(nme)]
        ink = word("How can", .20) + word("I help?", -.68)
        self.stencil = s.add(extrude([p for p in [bub.difference(bub.buffer(-.10))] + ink], .02, .002), mat("#000000"), parent=n, mask=4)

        def says(d, w, h, im):
            ppc = w / 5
            q = [(w / 2 + x * ppc, h / 2 - y * ppc) for x, y in bub.exterior.coords]
            d.polygon(q, fill=(240, 226, 190, 255))
            d.line(q, fill=(35, 26, 30, 255), width=int(.10 * ppc))
            ff = pil_font(.84 * ppc, "Caprasimo-Regular.ttf")
            d.text((w / 2, h / 2 - .20 * ppc), "How can", font=ff, fill=(35, 26, 30, 255), anchor="ms")
            d.text((w / 2, h / 2 + .68 * ppc), "I help?", font=ff, fill=(35, 26, 30, 255), anchor="ms")
        self.bubble = n.node()
        q = extrude(bub, .10, .015)
        q = Mesh(q.v, q.n, q.f, q.e, np.stack([q.v[:, 0] / 5 + .5, .5 - q.v[:, 1] / 4], 1))
        s.add(q, s.printed(art(5, 4, says, 110), base="#eadcb8"), parent=self.bubble, mask=3)
        # what is behind it
        skin = mat("#ffffff", .34, coat=1.0, coat_rough=.05, bump=.035, kind=6, scale=1.6, spec=.6)
        cup = mat("#b9788c", .4, coat=1.0, coat_rough=.08, wrap=.3)
        H = self.HEAP
        s.add(sphere(1.0, 48, 2.35, 1.95, 1.9), mat("#0c1a1e", .35, coat=1.0, coat_rough=.06, bump=.05, kind=6), T(*H), n)
        self.coils = []
        for i in range(17):  # the knot
            a0, way = i * 2.4 + g.uniform(-.3, .3), (-1, 1)[i % 2]
            y, turn, tilt = g.uniform(.3, 3.3), g.uniform(2.6, 4.2), g.uniform(-.9, .9)
            pts = []
            for j in range(8):
                u = j / 7
                a = a0 + way * turn * u
                yy = y + tilt * math.sin(a * 1.0 + i) + .25 * math.sin(3 * u + i)
                k = math.sqrt(max(.15, 1 - ((yy - 1.6) / 2.5) ** 2)) + .06 * math.sin(i * 1.7 + j)
                pts.append(H * (1, 0, 1) + (2.5 * k * math.cos(a), max(.34, yy), 2.15 * k * math.sin(a)))
            self.coils.append((Arm(s, n, skin, cup, g.uniform(.44, .60), .12, 58), np.array(pts), i))
        self.spill = []
        for i, (a, l) in enumerate(((.05, 3.0), (.55, 3.4), (1.0, 2.6), (1.55, 2.9), (2.2, 3.2), (-.5, 2.6), (2.9, 2.6))):  # over the floor
            d = np.array([math.cos(a), 0, math.sin(a)])
            sd = np.array([-d[2], 0, d[0]]) * (1 if i % 2 else -1)
            b = H * (1, 0, 1)
            pts = [b + d * 1.2 + (0, 1.6, 0), b + d * 2.2 + (0, 1.0, 0), b + d * 2.9 + (0, .38, 0), b + d * (2.6 + l * .55) + sd * .35 + (0, .30, 0), b + d * (2.6 + l * .85) + sd * 1.0 + (0, .34, 0),
                   b + d * (2.5 + l * .75) + sd * 1.7 + (0, .55, 0), b + d * (2.4 + l * .50) + sd * 1.45 + (0, .85, 0), b + d * (2.5 + l * .58) + sd * 1.0 + (0, .95, 0)]
            self.spill.append((Arm(s, n, skin, cup, .50, .07, 62), np.array(pts), i))
        self.grip = {k: Arm(s, n, skin, cup, .34, .06, 60, mask=3) for k in (*self.held, "bubble")}
        self.roots = dict(legs=(-4.1, 2.5, -12.0), coat=(-3.4, 3.0, -12.6), face=(-4.5, 2.3, -11.4), hat=(-2.6, 3.1, -13.0), arm=(-2.0, 3.1, -12.4), bubble=(.0, 2.4, -12.9), tea=(-.7, 2.8, -12.2))
        # eyes, bulging out between the coils toward the camera
        allp = np.concatenate([np.stack([np.append(q, 0) for q in smooth_path(p, 58)]) for _, p, _ in self.coils])
        rad = np.concatenate([a.r for a, _, _ in self.coils])
        slot = lambda d, c, r: (d.rounded_rectangle((c - r * .60, c - r * .20, c + r * .60, c + r * .20), int(r * .19), fill=(8, 6, 8, 255)), d.ellipse((c - r * .5, c - r * .62, c - r * .2, c - r * .32), fill=(255, 250, 230, 255)))
        irises = [s.printed(iris_art(.60, ring_, a, b, slot, i, (150, 40, 40)), base="#e6d9a4", rough=.25, coat=1.0, coat_rough=.03, emit="#ffffff", glow=.35)
                  for i, (ring_, a, b) in enumerate((((60, 24, 8), (255, 196, 40), (214, 84, 16)), ((22, 44, 20), (226, 240, 90), (70, 150, 50)), ((70, 10, 20), (255, 150, 90), (190, 30, 40))))]
        lidm = mat("#33585a", .34, coat=1.0, coat_rough=.05, bump=.04, kind=6, scale=1.6)
        view = self.EYE - H
        view /= np.linalg.norm(view)
        right, taken, spots = np.cross((0, 1, 0), view), [], []
        right /= np.linalg.norm(right)
        up = np.cross(view, right)
        sizes = [.88] + [.54] * 4 + [.40] * 9 + [.28] * 20 + [.19] * 34
        for k, r in enumerate(sizes):
            for _ in range(400):
                a, q = g.uniform(0, TAU), math.sqrt(g.random())
                px, py = (.1, .75) if k == 0 else (2.75 * q * math.cos(a), 2.0 * q * math.sin(a) + .1)
                if all(math.hypot(px - x, py - y) > (r + rr) * 1.03 for x, y, rr in taken):
                    c = H + right * px + up * py
                    v = allp[:, :3] - c
                    t = v @ view
                    d2 = (v * v).sum(1) - t * t
                    hit = t + np.sqrt(np.maximum(0, rad ** 2 - d2))
                    near = d2 < (rad * .95) ** 2
                    if k == 0 or near.any() and hit[near].max() > .7:
                        c = c + view * (2.35 if k == 0 else hit[near].max() - .1 * r)
                        if c[1] > r * 1.2:
                            taken.append((px, py, r))
                            spots.append((c, r))
                            break
        self.eyes = []
        for k, (c, r) in enumerate(spots):
            self.eyes.append(self.eye(s, n, irises[(k * 7) % 3 if k else 0], lidm, c, r, 0 if k == 0 else 1 if k < 6 else 2 if k < 20 else 3, g.uniform(-25, 25)))
        self.rows = [(j, q, self.eye(s, n, irises[(j + q) % 3], lidm, (0, 0, 0), .24 - .003 * q, 3, 0)) for j in range(len(self.spill)) for q in (16, 24, 31, 37)]
        self.stalks = []
        for i, (x, y, z, r) in enumerate(((-5.6, 4.3, -12.6, .36), (1.5, 5.0, -13.0, .44), (1.9, 4.0, -11.6, .33), (-6.0, 2.9, -11.6, .30), (.4, 4.3, -13.6, .28))):
            a = Arm(s, n, skin, cup, .36, .17, 44, mask=3, suck=False)
            self.stalks.append((a, np.array([(H[0] + (x - H[0]) * .35, 2.0, z), (x * .8 + H[0] * .2, 2.7, z + .3), (x + .35 * (-1) ** i, (2.6 + y) / 2, z), (x, y, z)]), self.eye(s, n, irises[i % 3], lidm, (x, y, z), r, 3, 0)))
        # the projector: a cookie tin with a lens, and the light itself
        p = n.node(T(*self.LAMP) @ look_at(self.LAMP, (-.9, 5.1, -3.4)))
        s.add(cyl(.95, 1.7, .08), copper(), T(0, 0, -2.1) @ R("x", 90), p)
        for z, r in ((-2.05, 1.0), (-.45, 1.0)):
            s.add(torus(r, .08, 48), gold, T(0, 0, z) @ R("x", 90), p)
        s.add(cyl(.55, .5, .05), gold, T(0, 0, -.55) @ R("x", 90), p)
        s.add(sphere(.42, 32, 1, 1, .35), glow("#ffe7b0", 24, camera_only=True), T(0, 0, -.05), p)
        for i in range(8):
            s.add(box(.1, .5, .05, .02), mat("#160d0a"), R("z", 45 * i) @ T(0, .72, -.41), p)
        s.add(box(2.6, .3, 2.0, .06), wood(), T(self.LAMP[0], self.LAMP[1] - 1.25, self.LAMP[2] - 1.0), n)
        for x in (-1.1, 1.1):
            s.add(box(.3, 6.4, .3, .05), wood(axis=1), T(self.LAMP[0] + x, 3.2, self.LAMP[2] - 1.2), n)
        self.beam = s.bulb(self.LAMP, 17, "#ffd08a", .11, n, hidden=True, spot=(40, 56), aim=np.array([-.9, 5.0, -3.4]) - self.LAMP)
        self.back = [(s.panel((3.0, 8.6, -6.0), (-1.5, 2, -10), 4.5, 2.2, 1.7, "#a9bbe0", n), 1.7), (s.panel((5.4, .9, -5.2), (-2.5, 1.8, -11), 3.0, 1.6, 1.1, "#74d0b4", n), 1.1),
                     (s.bulb((1.2, 5.6, -14.6), 2.3, "#ffab5c", .5, n, hidden=True), 2.3)]
        s.panel((-5, 8.6, 1.6), (2.5, 0, -2), 5, 2, .62, "#ffbf8a", n)
        # backstage clutter
        for i, (x, y, z, w) in enumerate(((6.4, 0, -15.6, 2.0), (-6.4, 0, -16.6, 2.4), (6.2, 1.6, -15.6, 1.4))):
            s.add(box(w, w * .8, w, .05), paper(("#a97c4a", "#97703f")[i % 2]), T(x, y + w * .4, z) @ R("y", 17 * i - 20), n)
        s.print(art(2.4, .9, lambda d, w, h, _: d.text((w / 2, h / 2), "PERSONAS", font=pil_font(h * .55), fill=(40, 24, 20, 255), anchor="mm"), 140), 2.4, .9, T(2.65, 1.12, -14.2) @ R("y", 22) @ T(0, 0, 1.02), n, base="#a97c4a")
        s.add(box(2.9, 1.7, 2.0, .05), paper("#a97c4a"), T(2.65, .85, -14.2) @ R("y", 22), n)
        # yesterday's faces, hung up to dry
        heart = blob([(0, -.75), (.72, .05), (.62, .62), (.22, .66), (0, .38), (-.22, .66), (-.62, .62), (-.72, .05)])
        angel = unary_union([Polygon([(-.7, -1.1), (.7, -1.1), (.15, .3), (-.15, .3)]), Point(0, .45).buffer(.32), blob([(.1, .1), (.9, .55), (1.0, -.1), (.2, -.4)]), blob([(-.1, .1), (-.9, .55), (-1.0, -.1), (-.2, -.4)]), affinity.scale(Point(0, 1.02).buffer(.34), 1, .35).difference(affinity.scale(Point(0, 1.02).buffer(.24), 1, .3))])
        pup = unary_union([limb((-.6, 0), (.4, 0), .35), Point(.75, .5).buffer(.36), limb((.9, .42), (1.15, .38), .17), limb((.55, .7), (.42, .25), .15), *[limb((x, -.1), (x, -.8), .13) for x in (-.75, -.45, .3, .55)], limb((-.8, .2), (-1.15, .75), .09)])
        doc = unary_union([limb((0, -.9), (0, .1), .42, .34), Point(0, .72).buffer(.36), rect(-.38, .95, .38, 1.2), Point(.62, -.3).buffer(.16), limb((.2, .1), (.62, -.3), .05)])
        s.add(tube(smooth_path([(-8, 7.7, -18.6), (-4.4, 7.0, -18.6), (-1.2, 7.3, -18.6), (3, 6.9, -18.6), (8, 7.8, -18.6)], 60), .035, 6), cloth("#c9b18c"), parent=n)
        for x, p, c in ((-6.0, heart, RED), (-4.3, pup, "#9a7142"), (-2.35, angel, "#b5a886"), (2.4, doc, "#7f9a98"), (4.4, heart, "#a87a22"), (6.3, pup, "#8c6a58")):
            s.add(extrude(p, .07, .015), paper(c), T(x, 5.95, -18.55) @ R("z", 6 * math.sin(x * 3)) @ S(.95), n)
            s.add(box(.12, .5, .16, .03), wood(), T(x, 6.95, -18.55), n)
        self.peg = Peg(s, T(6.4, 0, -1.9) @ R("y", 205), n, scale=.98)
        w = L(9)
        self.caps = [Caption(s, w[:3], (-1.25, .12, -.75), 1.75, 11.6, "flip", leave=66.98, parent=n), Caption(s, w[3:], (-1.25, .12, -.75), 1.75, 12.0, "flip", parent=n)]

    def eye(self, s, n, iris, lidm, c, r, group, roll):
        a = n.node(T(*c) @ look_at(c, self.EYE) @ R("z", roll) @ S(r))
        ball = s.add(eyeball(), iris, parent=a, mask=3)
        return dict(node=a, ball=ball, roll=roll, r=r, group=group, lids=[s.add(lid(), lidm, parent=a, mask=3) for _ in range(2)], seed=len(getattr(self, "eyes", [])) * .37)

    def play(self, s, b):
        t = twos(b)
        # the show
        for q, p in self.back:  # keep the shadow deep until we are behind the screen
            q.power = p * mix(.12, 1, smooth(ramp(b, 69.0, 70.2)))
        nod = keys(t, (65.0, 0), (65.9, 0), (66.45, 27, lambda x: back(x, 1.2)), (67.0, 25), (67.5, -2, lambda x: back(x, 1.3)), (68.0, 9, lambda x: back(x, 2)), (69.2, 7))
        give = keys(t, (65.0, -58), (66.6, -58), (67.5, -66), (68.0, 9, lambda x: back(x, 1.8)), (68.8, 6))
        tip = keys(t, (72.02, 0), (72.3, 1, lambda x: back(x, 2)))  # hello
        base = T(-3.65, 2.12) @ S(.90)
        bow = base @ T(0, 2.3) @ R("z", -nod) @ T(0, -2.3)
        idle = .8 * math.sin(t * TAU / 2)
        m2 = dict(legs=base, coat=bow, face=bow @ T(0, 4.3) @ R("z", -nod * .3) @ T(0, -4.3), arm=bow @ T(.15, 3.75) @ R("z", give + idle))
        m2["tea"] = T(1.35, 2.14) @ S(1.02)
        m2["hat"] = m2["face"] @ T(-.1 * tip, .46 * tip, 0) @ R("z", 16 * tip)
        H, sway = self.HEAP, lambda i, k=1.0: k * np.array([math.sin(t * 1.9 + i * 2.1), .6 * math.sin(t * 2.3 + i * 1.3), math.cos(t * 1.7 + i * 2.9)])
        for k, it in self.cards.items():
            z, at = self.held[k]
            it.m = self.show(z, m2[k], b)
            self.hold(k, it.m @ np.array([*at, 0, 1]), sway(len(k)))
        pop = back(ramp(t, 65.35, 65.75), 1.8) if t > 65.35 else 0
        bm = T(2.05, 6.55) @ R("z", 2.0 * math.sin(t * 2.2)) @ S(max(.001, pop))
        self.stencil.m = T(0, 0, -3.62) @ bm
        self.bubble.m = self.show(-9.9, bm, b)
        self.hold("bubble", self.bubble.m @ np.array([-1.75, -1.2, 0, 1]), sway(5))
        flow = np.linspace(0, 1, 8)[:, None]
        for a, p, i in self.coils:
            a.set(p + flow * sway(i, .10), belly=(np.array([0, .35, 0]) + H * (1, 0, 1) - smooth_path(p, a.n)) * (-1 if i % 4 == 0 else 1))
        for a, p, i in self.spill:
            q = p + flow ** 2 * sway(i + 40, .30)
            q[3:, 1] = np.maximum(q[3:, 1], .16)
            q = a.set(q)
            for j, k, e in self.rows:
                if j == i:
                    c = q[k] + (.15, a.r[k] * .92, .1)
                    e["node"].m = T(*c) @ look_at(c, self.EYE) @ S(e["r"])
                    self.stare(e, t)
        cam = np.array(self.EYE)
        for a, p, e in self.stalks:
            q = p + np.linspace(0, 1, 4)[:, None] ** 1.5 * sway(e["r"] * 90, .28)
            a.set(q)
            e["node"].m = T(*q[-1]) @ look_at(q[-1], cam) @ S(e["r"])
            self.stare(e, t)
        for e in self.eyes:
            self.stare(e, t)
        lean = keys(t, (68.2, 0), (68.75, 1, lambda x: back(x, 1.6)))
        self.peg.pose(head=(10 - 34 * lean, -10, -6 * lean), arms=((10, 20), (12 + 30 * lean, 60 * lean + 20)), lean=-13 * lean, at=self.peg.place)
        pull = smooth(ramp(b, 68.55, 69.35))
        self.drape.m = T(8.0 - 1.62 * (1 - .74 * pull), 0, -2.5) @ S(1 - .74 * pull, 1, 1 + .9 * pull)
        for c in self.caps:
            c.frame(b)
        u = keys(b, (65, 0), (68.6, .015, lambda x: x), (70.5, 1.0), (73, 1.02))
        at = lambda p: np.array([np.interp(u * (len(p) - 1), range(len(p)), np.array(p)[:, i]) for i in range(3)])
        if not hasattr(self, "path"):
            self.path = smooth_path([(-.35, 4.6, 20.2), (2.6, 4.9, 14.5), (6.4, 5.2, 7.5), (7.0, 5.35, .5), self.EYE], 200)
            self.aim = smooth_path([(-.35, 4.35, -3.4), (-.2, 4.5, -3.4), (.6, 4.6, -5.0), (-.2, 4.3, -9.0), (-1.3, 3.75, -11.7)], 200)
        push = ramp(b, 70.5, 73)
        pos, tgt = at(self.path), at(self.aim)
        return dict(pos=pos + (tgt - pos) * .10 * push, target=tgt, fov=25.5 + 17.5 * smooth(u), focus=mix((0, 4.5, -2.2), H + (1.4, .8, 1.6), smooth(ramp(b, 69.2, 70.2))), aperture=mix(.12, .07, smooth(u)))

    def hold(self, k, p, sw):
        r = np.array(self.roots[k], float)
        p = np.array(p[:3])
        m = mix(r, p, .5)
        out_ = np.array([-.55 if p[0] < -1 else .55, 0, 0])
        self.grip[k].set([r - (0, .6, 0), r + (0, .3, 0) + sw * .05, m + out_ * 1.3 + (0, -.1, -.35) + sw * .12, p + out_ * .9 + (0, -.55, -.30), p + out_ * .5 + (0, .05, -.22), p + out_ * .05 + (0, .28, .16), p - out_ * .2 + (0, .02, .22)], belly=(p - m) * (0, 0, 0) + (0, 0, 1))

    def stare(self, e, t):
        hit = (70.5, 71.0, 71.5, 72.0)[e["group"]] - .06 + (e["seed"] % .16 if e["group"] else 0)
        k = back(ramp(t, hit, hit + .28), 1.5)
        dart = 9 * jitter(e["seed"], t, 2.0) * (1 - ramp(t, 72.0, 72.2))
        e["ball"].m = R("y", dart) @ R("x", .6 * dart)
        e["lids"][0].m = R("x", -4 - 58 * k)
        e["lids"][1].m = R("x", 4 + 48 * k) @ R("z", 180)


# ---------------------------------------------------------------- door 10

@functools.lru_cache(None)
def bough(seed=0):
    """A flat spray of fir along +y, 3.4 long, twigs to both sides."""
    out_ = [needle_branch(3.4, 330, seed)]
    for i, y in enumerate(np.linspace(.35, 2.6, 8)):
        q = 1 if (i + seed) % 2 else -1
        out_.append(needle_branch(1.7, 170, seed + 3).at(T(0, y, 0) @ R("z", q * -50) @ R("x", 8 * math.sin(i * 2.3)) @ S(1, 1.0 - .20 * y, 1)))
    return join(out_)


@functools.lru_cache(None)
def ornament():
    """(shell with a round window facing +z, gilt rim, cap and loop)."""
    a = np.radians(np.linspace(180, 50, 34))
    p = np.stack([np.sin(a), np.cos(a)], 1)
    p[0, 0] = 0
    shell = lathe(np.concatenate([p, p[::-1] * .955]), 72, 60, wear=False).at(R("x", 90))
    e = math.radians(50)
    rim = torus(.985 * math.sin(e), .045, 72, 12).at(T(0, 0, .985 * math.cos(e)) @ R("x", 90))
    cap = join(cyl(.24, .20, .04, seg=28).at(T(0, .95, 0)), torus(.10, .022, 24, 8).at(T(0, 1.24, 0) @ R("x", 90)), torus(.235, .03, 28, 8).at(T(0, 1.0, 0)))
    return shell, rim, cap


def hourglass(left):
    """A pupil that is a sand clock with this much time left, 0 to 1."""
    def f(d, c, r):
        X = lambda x, y: (c + x * r, c - y * r)
        half = [(.44, .70), (.44, .54), (.33, .27), (.06, .0), (.33, -.27), (.44, -.54), (.44, -.70)]
        prof = smooth_path([(x, y, 0) for x, y in half], 60)[:, :2]
        d.polygon([X(x, y) for x, y in prof] + [X(-x, y) for x, y in prof[::-1]], fill=(10, 5, 8, 255))
        for y in (.74, -.74):
            d.rounded_rectangle((*X(-.56, y + .09), *X(.56, y - .09)), int(r * .07), fill=(10, 5, 8, 255))
        wide = lambda y: float(np.interp(y, prof[::-1, 1], prof[::-1, 0])) - .13
        sand = (214, 128, 38, 255)
        top = [y for y in np.linspace(.10, .10 + .40 * left, 12)]
        d.polygon([X(wide(y), y) for y in top] + [X(-wide(y), y) for y in top[::-1]], fill=sand)
        d.line([X(0, .1), X(0, -.5)], fill=sand, width=max(2, int(r * .045)))
        k = -.56 + .26 * (1 - left)
        low = np.linspace(-.56, k, 10)
        d.polygon([X(wide(y) * (1 - .55 * i / 9), y) for i, y in enumerate(low)] + [X(-wide(y) * (1 - .55 * i / 9), y) for i, y in list(enumerate(low))[::-1]], fill=sand)
    return f


class Eyes(Door):
    """With your shinigami eyes: the ornaments turn around, and their pupils are hourglasses."""
    n, span = 10, (73.0, 83.6)
    look = dict(ev=.35, bloom=.07)
    warm = cool = .4
    HIDE = np.array([4.25, .55, -5.2])

    def set(self, s, n):
        g = np.random.default_rng(10)
        dark = mat("#04100e", .95, spec=.1)
        Room(s, back=dark, sides=dark, floor=wood("#1a1512", "#0e0b0a"), depth=14, parent=n)
        s.fog = (.0005, .0005, .0006)
        trunk = np.array([-1.0, 0, -11.5])
        s.add(lathe([(0, 0), (1.0, 0), (.72, 1.5), (.62, 9.5)], 40), wood("#4a3222", "#23160e", axis=1, bump=.08), T(*trunk), n)
        # (x, y, z, radius, color, when it turns)
        ruby, gilt, sea, blue, rust, plum, ice = range(7)
        hero = [(-4.7, 5.55, -4.6, 1.22, ruby, 74.0), (-1.55, 3.75, -4.0, 1.10, gilt, 74.5), (1.55, 6.15, -4.8, 1.25, blue, 75.0), (4.75, 5.15, -4.2, 1.18, plum, 75.5)]
        more = [(-6.6, 3.0, -5.2, .82, sea), (-3.6, 2.75, -5.4, .70, ice), (-1.9, 6.75, -5.8, .92, rust), (1.25, 3.35, -5.2, .78, ruby), (3.2, 7.65, -6.0, .66, gilt), (6.8, 7.2, -5.4, .74, sea), (6.75, 3.45, -5.0, .80, rust),
                (-6.9, 7.5, -5.8, .78, blue), (-4.0, 7.9, -6.4, .62, plum), (.0, 5.0, -6.9, .66, plum), (-3.0, 4.9, -7.2, .70, blue), (2.75, 3.95, -6.2, .58, ice), (6.2, 1.55, -5.6, .55, ruby), (-5.6, 1.4, -4.6, .60, gilt), (2.2, 1.95, -4.4, .60, sea),
                (-.45, 1.75, -5.6, .56, blue), (-7.2, 5.1, -7.4, .66, rust), (7.2, 5.4, -7.6, .60, blue), (-.2, 8.1, -5.4, .58, ice), (5.0, 8.2, -4.6, .52, ruby)]
        while len(more) < 46:  # smaller ones, further in
            p = (g.uniform(-7.3, 7.3), g.uniform(1.0, 8.2), g.uniform(-10.5, -7.6), g.uniform(.30, .52), int(g.integers(7)))
            if all(math.dist(p[:3], q[:3]) > (p[3] + q[3]) * 1.25 for q in hero + more) and abs(p[0] - self.HIDE[0]) + abs(p[1] - self.HIDE[1] - 2) > 2.2:
                more.append(p)
        balls = hero + [(*p, 76.0 + .16 * g.random()) for p in more]
        shine = [mat(c, r, 1.0, coat=1.0, coat_rough=.03, bump=.0, kind=0) for c, r in (("#b5101f", .10), ("#e0a02c", .14), ("#0f8a6c", .10), ("#1d4fb0", .10), ("#d2602a", .16), ("#7c2a86", .10), ("#c9d6de", .08))]
        gilt_ = brass(wear=0.0)
        tones = [((110, 20, 10), (255, 205, 60), (240, 110, 20)), ((10, 60, 50), (190, 255, 190), (30, 170, 120)), ((20, 30, 90), (170, 225, 255), (50, 120, 230)), ((90, 10, 40), (255, 170, 170), (225, 40, 60)), ((60, 20, 90), (240, 190, 255), (150, 70, 210)), ((80, 50, 10), (255, 245, 170), (225, 170, 40))]
        looks = [s.printed(iris_art(.66, *tones[i % 6], hourglass((.95, .55, .25, .75, .12, .40, .06, .62)[i]), i + 20), base="#f4ead2", rough=.2, coat=1.0, coat_rough=.02, emit="#ffffff", glow=.42) for i in range(8)]
        shell, rim, cap = ornament()
        needles = mat("#1c5a45", .5, spec=.45, coat=.15, coat_rough=.4)
        sets = [[], [], []]
        self.balls = []
        for i, (x, y, z, r, c, hit) in enumerate(balls):
            hang = np.array([x, y + r * 1.32, z])
            a = n.node(T(x, y, z))
            s.add(shell, shine[c], S(r), a)
            s.add(rim, gilt_, S(r), a)
            s.add(cap, gilt_, S(r), a)
            sock = a.node(S(r * .905))
            ball = s.add(eyeball(), looks[i % 8 if i > 3 else (0, 1, 3, 2)[i]], parent=sock)
            lids = [s.add(lid(), shine[c], parent=sock) for _ in range(2)]
            s.add(tube([hang - (0, r * .06, 0), hang + (0, .42, 0)], .014, 5), gilt_, parent=n)
            self.balls.append(dict(node=a, ball=ball, lids=lids, p=np.array([x, y, z]), r=r, hit=hit, i=i, ph=g.uniform(0, 6)))
            d = hang + (0, .5, 0) - trunk * (1, 0, 1) - (0, y + 1.6 + g.uniform(-.4, .6), 0)
            d /= np.linalg.norm(d)
            sets[i % 3].append(along(hang + (0, .46, 0) - d * 2.9, hang + (0, .46, 0)) @ S(clamp(.75 + r * .3, .7, 1.15)))
        for i in range(230):  # the rest of the tree
            y, a = g.uniform(-.5, 9.6), g.uniform(-.35, math.pi + .35)
            o = trunk + (0, y, 0) + np.array([math.cos(a), 0, math.sin(a)]) * g.uniform(.2, 4.2)
            d = np.array([math.cos(a), g.uniform(-.45, .12), math.sin(a)])
            tip = o + d * 3.4
            if tip[2] > -5.2 or np.linalg.norm(tip - self.HIDE - (0, 2.6, 0)) < 1.9:
                continue
            sets[i % 3].append(along(o, o + d) @ R("y", g.uniform(-40, 40)) @ S(g.uniform(.85, 1.2)))
        for i in range(66):  # and what presses in from the sides and above
            q, z = i % 3, g.uniform(-9, -2.6)
            o = (np.array([-8.6, g.uniform(.6, 9.5), z]), np.array([8.6, g.uniform(.6, 9.5), z]), np.array([g.uniform(-8, 8), 9.8, z]))[q]
            d = (np.array([.5, -.35, .75]), np.array([-.5, -.35, .75]), np.array([g.uniform(-.4, .4), -.42, .7]))[q] + g.normal(size=3) * .15
            sets[i % 3].append(along(o - d * .8, o + d) @ R("y", g.uniform(30, 90)) @ S(g.uniform(.7, 1.0)))
        for o, d, k in (((-8.4, 9.3, -1.6), (.75, -.5, -.2), 1.0), ((-8.3, 7.4, -2.6), (.8, -.35, .1), .9), ((8.5, 9.4, -1.8), (-.75, -.45, -.1), 1.05), ((8.4, 7.2, -2.8), (-.8, -.3, .1), .8), ((-2.6, 9.9, -2.4), (.3, -.7, .0), .8), ((3.4, 10.0, -2.6), (-.3, -.75, .1), .8),
                        ((-8.6, 1.4, -3.4), (.9, -.2, .1), .95), ((8.6, 1.0, -3.2), (-.9, -.15, .1), .95), ((-5.0, -.1, -4.6), (.6, .22, .5), .8), ((1.0, -.3, -5.2), (-.5, .25, .6), .85), ((5.0, -.3, -5.0), (-.4, .3, .5), .8)):
            sets[int(k * 100) % 3].append(along(o, np.add(o, d)) @ R("y", 62) @ S(k))
        for i in range(13):  # trimmings on the floor, a dark bed for the words
            o = np.array([-8.2 + 1.25 * i, .12, g.uniform(-3.4, -2.2)])
            sets[i % 3].append(along(o, o + (g.uniform(-.6, .6), .02, -1)) @ R("y", g.uniform(-12, 12)) @ S(.9))
            o = np.array([-8.0 + 1.25 * i, .15, g.uniform(-6.0, -4.6)])
            sets[i % 3].append(along(o, o + (g.uniform(-.9, .9), .06, .6)) @ S(.9))
        h = self.HIDE  # the pair of branches somebody hides behind
        for o, d, k in ((h + (-2.7, 1.5, 1.2), (1, .06, .05), .85), (h + (2.7, 1.45, 1.3), (-1, .10, .0), .85), (h + (-2.3, .8, 1.5), (1, .08, .1), .85), (h + (2.5, .7, 1.6), (-1, .1, 0), .85), (h + (-1.9, .1, 1.7), (1, .06, 0), .8), (h + (2.0, -.1, 1.7), (-1, .1, 0), .8)):
            sets[1].append(along(o, np.add(o, d)) @ S(k))
        for q, ms in enumerate(sets):
            v = g.uniform(.6, 1.15, len(ms))
            s.cloud(bough(q), needles, ms, n, np.stack([v, v, v * .95], 1))
        for j, p in enumerate(([(-8, 6.2, -3.6), (-5.6, 7.3, -4.2), (-3.0, 6.0, -5.0), (-.2, 6.9, -4.6), (2.9, 7.4, -4.4), (5.6, 6.5, -4.6), (8, 7.9, -4)],
                               [(-8, 3.2, -4.0), (-5.3, 3.6, -4.2), (-3.0, 4.2, -5.4), (.2, 4.4, -5.2), (3.0, 3.2, -4.8), (5.9, 4.1, -5.0), (8, 2.6, -4)],
                               [(-7.6, 1.6, -7.5), (-4, 3.4, -8.5), (-1, 6.4, -9.2), (2, 5.4, -9), (4.6, 6.4, -8.4), (7.6, 4.0, -8)],
                               [(-7.6, 6.6, -9), (-4, 5.6, -9.6), (-1, 3.0, -9), (2, 2.6, -8), (5, 4.6, -8.8), (7.6, 6.8, -9.4)])):
            string_lights(s, around(p, ((h[0], h[2] + .6, 1.5, 2.2, 4.9),)), (26, 26, 22, 22)[j], .085, ("#ffc470",), n, 16, drop=.10)  # behind whoever looks out
        self.glow = [s.bulb(p, w, "#ffae58", .22, n, hidden=True) for p, w in (((-6.4, 6.7, -3.4), .9), ((-2.9, 5.6, -4.4), .8), ((3.0, 5.0, -3.6), 1.0), ((6.4, 6.4, -3.6), .8), ((-1.0, 5.6, -8.2), 1.0), ((4.4, 5.8, -8.0), .9), ((-5.6, 2.4, -6.4), .7))]
        s.panel((3, 8.8, .8), (0, 4, -6), 7, 2.2, 2.6, "#86a8ff", n)
        self.peg = Peg(s, T(*h), n, scale=.80)
        w = L(10)
        self.caps = [Caption(s, w[:3], (0, .12, -.75), 1.7, 14.0, "flip", leave=75.98, parent=n), Caption(s, w[3:], (0, .3, -.75), 2.5, 9, "stamp", leave=78.05, parent=n)]

    def play(self, s, b):
        t = twos(b)
        if not hasattr(self, "path"):
            self.path = smooth_path([(0, 4.6, 19.6), (0, 4.65, 18.4), (-2.6, 5.1, 11.0), (-.6, 4.9, 6.6), (2.6, 4.2, 5.4), (3.7, 4.0, 5.0)], 240)
            self.aim = smooth_path([(0, 4.35, -4), (0, 4.4, -4), (-1.9, 4.6, -5), (.4, 4.6, -5), (3.0, 4.1, -5.4), (3.6, 4.0, -5.6)], 240)
        u = keys(b, (73, 0), (76.6, .10, lambda x: x), (81.0, .93), (83.6, 1.0, lambda x: x))
        at = lambda p: np.array([np.interp(u * 239, np.arange(240), p[:, i]) for i in range(3)])
        pos, tgt = at(self.path), at(self.aim)
        # somebody looks out, and is seen
        up = keys(t, (78.6, 0), (79.1, 1, lambda x: back(x, 1.5)), (80.9, 1), (82.0, 0, lambda x: smooth(x)))
        self.peg.root.show = 78.5 < t < 82.1
        face = self.HIDE + (0, 2.6, 1.6)
        self.peg.pose(head=(keys(t, (79.2, 0), (79.45, -34, lambda x: back(x, 1.5)), (80.0, -34), (80.25, 26, lambda x: back(x, 1.5)), (80.6, 26), (80.8, 0)), keys(t, (80.9, 0), (81.5, 12)), 0),
                      arms=((8, 70), (8, 70)), blink=79.7 < t < 79.85, at=T(*(self.HIDE + (0, -2.6 + 2.6 * up, 0))) @ R("y", -8) @ S(.80))
        seen = smooth(ramp(t, 80.4, 80.65)) * (1 - smooth(ramp(t, 81.75, 82.0)))
        for e in self.balls:
            hit, i, p = e["hit"], e["i"], e["p"]
            d = pos - p
            yaw = math.degrees(math.atan2(d[0], d[2]))
            pitch = -math.degrees(math.atan2(d[1], math.hypot(d[0], d[2])))
            q = face - p
            y2, p2 = math.degrees(math.atan2(q[0], q[2])), -math.degrees(math.atan2(q[1], math.hypot(q[0], q[2])))
            dy, dp = seen * clamp((y2 - yaw + 180) % 360 - 180, -44, 44), seen * clamp(p2 - pitch, -34, 34)
            k = back(ramp(t, hit - .12, hit + .24), 1.5)
            ring = 9 * math.exp(-1.6 * max(0, t - hit)) * math.sin((t - hit) * 5.5) if t > hit else 0
            swing = 1.6 * math.sin(t * 1.1 + e["ph"])
            body = yaw * .85 + dy * .45 + (1 - k) * (-180 if i % 2 else 180) + ring + swing
            e["node"].m = T(*p) @ T(0, e["r"] * 1.3, 0) @ R("z", 1.2 * math.sin(t * .9 + e["ph"]) + ring * .3) @ T(0, -e["r"] * 1.3, 0) @ R("y", body) @ R("x", (pitch * .7 + dp * .35) * k)
            e["ball"].m = R("y", clamp((yaw * .15 + dy * .55) * k - ring * .8, -34, 34)) @ R("x", (pitch * .3 + dp * .6) * k)
            # they blink together, a third at a time, on the beat; then close in a wave from left to right
            q = (t - 77.0) % 1.0
            shut = max(0, 1 - abs(q - .14) / .17) if 77.0 < t < 82.0 and int(t - 77.0) % 3 == i % 3 and seen < .1 else 0.0
            wave = 82.12 + .5 * clamp((p[0] - .5) / 8.0) + .03 * (i % 4)
            shut = max(shut, smooth(ramp(t, wave, wave + .22)))
            wide = 1 + .10 * math.exp(-2.0 * max(0, t - hit)) - .16 * seen
            e["lids"][0].m = R("x", -58 * wide * (1 - shut))
            e["lids"][1].m = R("x", 50 * wide * (1 - shut)) @ R("z", 180)
        for c in self.caps:
            c.frame(b)
        near = smooth(ramp(b, 76.8, 80.0))
        return dict(pos=pos, target=tgt, fov=mix(25.5, 31.0, near), focus=mix((0, 4, -2.6), (3.0, 4, -5.0), near), aperture=mix(.12, .16, near))


@functools.lru_cache(None)
def paper_star(n=5, inner=.42, puff=.26):
    """A star of radius 1 with creased, puffed-out arms, like the ones folded from strips of paper."""
    a = math.pi / 2 + np.arange(2 * n) * math.pi / n
    k = np.where(np.arange(2 * n) % 2 == 0, 1, inner)
    p = np.stack([k * np.cos(a), k * np.sin(a), 0 * a], 1)
    q = np.roll(p, -1, 0)
    v = np.concatenate([np.stack([0 * p + (0, 0, puff), p, q], 1), np.stack([0 * p - (0, 0, puff), q, p], 1)])
    f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    return Mesh(v.reshape(-1, 3), np.repeat(f / np.linalg.norm(f, axis=1, keepdims=True), 3, 0), np.arange(3 * len(v)).reshape(-1, 3))


# ---------------------------------------------------------------- door 11

@functools.lru_cache(None)
def _horse():
    def f(p):
        a = d_box(p, (-.1, 0, 0), (1.62, .84, .74), .62)
        a = blend(.35, a, d_ball(p, (-1.15, .12, 0), (.92, .98, .80)), d_ball(p, (1.02, .10, 0), (.86, .98, .78)))
        a = blend(.40, a, d_rod(p, (1.05, .55, 0), (1.72, 2.05, 0), .82, .50))
        a = blend(.22, a, d_rod(p, (1.72, 2.12, 0), (2.62, 1.72, 0), .50, .33))
        q = p.copy()
        q[:, 2] = np.abs(q[:, 2])
        a = blend(.08, a, d_rod(q, (1.52, 2.45, .22), (1.50, 2.92, .27), .15, .05))
        a = blend(.10, a, d_box(p, (1.18, 1.85, 0), (.26, .80, .13), .12))
        return blend(.20, a, d_rod(p, (-1.95, .55, 0), (-2.42, -.15, 0), .22, .30), d_rod(p, (-2.42, -.15, 0), (-2.40, -.85, 0), .30, .12))
    m = sdf(f, (-3, -1.3, -1.1), (3.2, 3.2, 1.1), .045)
    return Mesh(m.v, m.n, m.f, m.e, np.stack([(m.v[:, 0] + 3) / 6.2, 1 - (m.v[:, 1] + 1.3) / 4.5], 1))


@functools.lru_cache(None)
def _leg():
    def f(p):
        a = d_rod(p, (0, 0, 0), (0, -1.05, 0), .50, .33)
        return blend(.12, a, d_rod(p, (0, -1.0, 0), (.02, -1.72, 0), .31, .36))
    return sdf(f, (-.7, -2.3, -.7), (.7, .7, .7), .045)


def harness(d, w, h, im):
    """Curled brushwork: saddle, bridle, mane and a flower."""
    k = w / 6.2
    X = lambda x, y: ((x + 3) * k, h - (y + 1.3) * k)
    white, gold, blue, green, black = (248, 238, 214, 255), (240, 178, 48, 255), (38, 84, 140, 255), (38, 112, 74, 255), (28, 22, 26, 255)

    def stroke(pts, r0, r1, c):
        p = smooth_path([(x, y, 0) for x, y in pts], 70)[:, :2]
        for i, (x, y) in enumerate(p):
            r = (r0 + (r1 - r0) * i / 69) * k
            q = X(x, y)
            d.ellipse((q[0] - r, q[1] - r, q[0] + r, q[1] + r), fill=c)

    def petal(x, y, a, l, r, c):
        stroke([(x, y), (x + l * .5 * math.cos(a), y + l * .5 * math.sin(a)), (x + l * math.cos(a), y + l * math.sin(a))], r * .35, r, c)
    saddle = [(-.62, .98), (.62, .98), (.72, .30), (.42, -.32), (0, -.56), (-.42, -.32), (-.72, .30)]
    d.polygon([X(x, y) for x, y in smooth_path([(x, y, 0) for x, y in saddle], 120, True)[:, :2]], fill=blue)
    stroke(saddle + saddle[:1], .055, .055, white)
    stroke([(x * .74, .18 + (y - .18) * .74) for x, y in saddle + saddle[:1]], .035, .035, gold)
    for a in range(0, 360, 60):
        petal(0, .22, math.radians(a + 30), .30, .085, white if a % 120 else gold)
    d.ellipse((*X(-.08, .30), *X(.08, .14)), fill=(200, 40, 34, 255))
    for x in (-.85, .85):  # strap curls
        q = 1 if x > 0 else -1
        stroke([(x, .75), (x + q * .32, .62), (x + q * .48, .30), (x + q * .28, .12), (x + q * .16, .30)], .07, .035, white)
        stroke([(x, .45), (x + q * .14, .0), (x + q * .42, -.30), (x + q * .62, -.12)], .065, .03, gold)
        stroke([(x, .20), (x - q * .0, -.30), (x + q * .22, -.58)], .06, .025, green)
    for a in range(0, 360, 45):  # rump flower
        petal(-1.62, .42, math.radians(a), .30, .08, white)
    d.ellipse((*X(-1.72, .52), *X(-1.52, .32)), fill=gold)
    stroke([(.72, 1.02), (1.35, .72), (1.86, .92)], .085, .085, green)  # collar
    for i in range(6):
        x, y = np.array(smooth_path([(.72, 1.02, 0), (1.35, .72, 0), (1.86, .92, 0)], 6))[i][:2]
        d.ellipse((*X(x - .05, y + .05), *X(x + .05, y - .05)), fill=white)
    stroke([(1.55, 2.42), (1.78, 2.05), (1.74, 1.62)], .05, .05, gold)
    stroke([(2.18, 2.22), (2.24, 1.88), (2.16, 1.44)], .05, .05, gold)
    stroke([(1.76, 1.98), (2.22, 1.80)], .045, .045, gold)
    for i, (x, y) in enumerate(((.98, 2.62), (.90, 2.32), (.82, 2.02), (.74, 1.70), (.62, 1.38))):  # mane
        stroke([(x, y), (x + .30, y - .02), (x + .50, y - .26)], .11, .03, black)
    d.ellipse((*X(1.83, 2.24), *X(2.05, 2.00)), fill=white)
    d.ellipse((*X(1.89, 2.20), *X(2.03, 2.04)), fill=black)
    d.ellipse((*X(2.70, 1.86), *X(2.80, 1.75)), fill=black)
    stroke([(2.62, 1.52), (2.76, 1.50), (2.88, 1.58)], .03, .02, black)
    for y in (.45, .15, -.15, -.45, -.75):  # tail
        stroke([(-2.75, y + .2), (-2.5, y), (-2.2, y + .1)], .035, .03, black)


class Run(Door):
    """We had a stable training run: a wooden horse on a treadmill, in a stable, with a flat loss."""
    n, span = 11, (83.6, 90.3)
    slices = 2
    whip_out = .36  # "run" is sung right at the end
    look = dict(ev=.15)
    BELT = 1.62

    def set(self, s, n):
        g = np.random.default_rng(11)
        beam = wood("#9a6536", "#5f3a1c", axis=1, rough=.62, coat=0)
        room = Room(s, sides=wood("#7d5a3c", "#4b3120", axis=2, rough=.7, coat=0), floor=wood("#7a5538", "#573619", axis=2, rough=.7, coat=0), top=wood("#5f3d22", "#3c2512", axis=2, rough=.7, coat=0), parent=n)
        room.back.show = False
        # the back wall: boards around an open door, and the evening outside
        dx0, dx1, top = -3.7, 1.5, 6.55
        for i, x in enumerate(np.arange(-7.6, 8.2, .92)):
            mid = dx0 - .3 < x < dx1 + .3
            y0 = top if mid else 0
            s.add(box(.88, 9.2 - y0, .3, .05), paint(("#5d7f88", "#547680", "#668890")[i % 3], wear=.75, axis=1, rough=.6, coat=.05, under="#9a7650"), T(x, (9.2 + y0) / 2, -9.6 - .04 * (i % 2)), n)
        for x in (dx0 - .1, dx1 + .1):
            s.add(box(.55, top + .2, .55, .06), beam, T(x, top / 2, -9.35), n)
        s.add(box(dx1 - dx0 + 1.4, .55, .6, .06), wood("#9a6536", "#5f3a1c", rough=.62, coat=0), T((dx0 + dx1) / 2, top + .1, -9.32), n)

        def dusk(d, w, h, im):
            a = np.array([(30, 48, 96), (84, 92, 150), (214, 140, 130), (250, 196, 130)], float)
            y = np.linspace(0, 1, h)
            im.paste(Image.fromarray(np.repeat(np.stack([np.interp(y, (0, .4, .72, 1), a[:, c]) for c in range(3)], 1)[:, None], w, 1).astype(np.uint8)))
            q = np.random.default_rng(4)
            for _ in range(60):
                x, yy, r = q.uniform(0, w), q.uniform(0, h * .5), q.uniform(1, 3.4) * h / 700
                d.ellipse((x - r, yy - r, x + r, yy + r), fill=(255, 244, 214, 255))
        s.print(art(14, 10, dusk, 60), 14, 10, T(-1.2, 5.2, -21), n, base="#000000", emit="#ffffff", glow=.95)
        for i, (x, z, w, h, r) in enumerate(((-5, -17, 11, 3.0, 0), (3.5, -16, 11, 2.4, 0), (-1, -13, 14, 1.0, 0))):
            s.add(sphere(1.0, 40, w / 2, h, 2.4), snow("#c9d6ee"), T(x, -.6, z), n)
        for x, z, k in ((-3.3, -14.6, 2.6), (.6, -15.2, 3.0), (-.6, -17.4, 2.2)):
            fir(s, k, T(x, .9, z), n, int(z * 3) % 7, "#1d4a44", dens=.7)
        self.flakes = s.cloud(sphere(.05, 8), snow(), np.repeat(np.eye(4)[None], 60, 0), n)
        self.f0 = g.uniform((-4, 0, -14), (2, 9, -10.2), (60, 3))
        # half door, sign
        for sx, x in ((1, dx0 + .1), (-1, dx1 - .1)):
            q = n.node(T(x, 0, -9.1) @ R("y", -sx * 98))
            for i in range(3):
                s.add(box(.80, 5.9, .18, .04), paint("#2c6a5c", wear=.6, axis=1), T(sx * (.45 + .84 * i), 3.0, 0), q)
            for y in (1.0, 5.0):
                s.add(box(2.5, .4, .14, .04), paint(CREAM, wear=.5), T(sx * 1.3, y, sx * .14), q)
        self.sign = n.node(T(-1.45, 8.55, -8.7))
        s.add(box(4.7, 1.35, .22, .10), paint("#7a2430", wear=.55), T(0, -.95, 0), self.sign)
        s.add(font().solid("STABLE", 1.08, .16, .015, .04), paint("#f3d9a0", wear=.25), T(0, -1.36, .17), self.sign)
        for x in (-2.0, 2.0):
            s.add(tube([(x, -.3, 0), (x, .5, 0)], .035, 6), iron(), parent=self.sign)
        # the treadmill
        tm = n.node(T(.75, 0, -4.7) @ R("y", -7))
        teal, cream, st = paint("#d9982f", wear=.5), paint(CREAM, wear=.5), steel()
        r, hl, y = .34, 3.45, self.BELT - .42
        for z in (-1.28, 1.28):
            s.add(box(8.2, .66, .30, .10), teal, T(0, y, z), tm)
            for x in np.linspace(-3.2, 3.2, 5):
                s.add(sphere(.10, 14, 1, 1, .5), brass(), T(x, y, z + math.copysign(.16, z)), tm)
            for x in (-3.3, 3.3):
                s.add(box(.5, y, .5, .08), cream, T(x, y / 2, z), tm)
        for x in (-hl, hl):
            s.add(cyl(r - .06, 2.3, .02), st, T(x, y, -1.15) @ R("x", 90), tm)
        self.loop, self.r, self.hl = 4 * hl + TAU * r, r, hl
        self.nslat = 46
        self.belt = s.cloud(box(self.loop / self.nslat * .86, .09, 2.2, .03), mat("#ffffff", .7, kind=2, base2="#b9b0a4", bump=.01), np.repeat(np.eye(4)[None], self.nslat, 0), tm, np.array([rgb("#3b2c28") if i % 4 else rgb("#d6a94e") for i in range(self.nslat)]))
        self.tm, self.y = tm, y
        # display on its post
        for z in (-1.28, 1.28):
            s.add(tube([(3.75, y, z), (4.35, 2.25, z - math.copysign(.3, z))], .11, 12), st, parent=tm)
        con = tm.node(T(4.55, 3.15, 1.0) @ R("y", -9) @ R("x", -9))
        s.add(box(3.5, 1.95, .55, .16), paint("#2c5f57", wear=.45), parent=con)
        s.add(box(3.16, 1.56, .08, .03), mat("#0b1210", .25, coat=1), T(0, .03, .27), con)

        def loss(d, w, h, im):
            c = (150, 255, 190, 255)
            d.text((w * .06, h * .24), "loss", font=pil_font(h * .27), fill=(96, 190, 140, 255), anchor="lm")
            d.text((w * .95, h * .24), "0.031", font=pil_font(h * .36), fill=c, anchor="rm")
            d.text((w * .06, h * .80), "stable", font=pil_font(h * .27), fill=c, anchor="lm")
            q = np.random.default_rng(2)
            p = [(w * (.52 + .43 * i / 30), h * (.80 - .22 * math.exp(-i / 4) + .012 * q.normal())) for i in range(31)]
            d.line(p, fill=c, width=int(h * .035), joint="curve")
        s.print(art(3.0, 1.4, loss, 170), 3.0, 1.4, T(0, .03, .315), con, base="#0b1210", emit="#ffffff", glow=2.4, coat=1.0)
        self.led = s.add(sphere(.09, 16), glow("#6dffa0", 9, camera_only=True), T(1.55, .86, .30), con)
        # the horse
        self.horse = tm.node()
        red = "#c0281f"
        s.add(_horse(), s.printed(art(6.2, 4.5, harness, 150), base=red, rough=.36, coat=.5, coat_rough=.12), parent=self.horse)
        self.legs = []
        for x, z, ph in ((1.05, .47, 0), (1.05, -.47, 1), (-1.22, .47, 1), (-1.22, -.47, 0)):
            q = self.horse.node(T(x, -.45, z))
            s.add(_leg(), paint(red, wear=.5, axis=1, rough=.36, coat=.5), parent=q)
            s.add(torus(.355, .05, 36, 10), paint("#f0e4c8", wear=.4), T(.01, -1.38, 0), q)
            s.add(cyl(.41, .38, .07, .35), paint("#2a2226", wear=.7), T(.03, -2.06, 0), q)
            if z > 0:
                s.add(sphere(.15, 20, 1, 1, .5), brass(), T(0, 0, .50), q)
            self.legs.append((q, q.m, ph))
        # the carrot it will never reach
        rod = [(.95, 2.2, .1), (1.6, 3.35, .1), (3.0, 3.75, .1), (4.15, 3.45, .1)]
        s.add(tube(smooth_path(rod, 40), np.linspace(.07, .035, 40), 8), wood("#c99a5a", "#8d6236"), parent=self.horse)
        self.bait = self.horse.node(T(4.15, 3.45, .1))
        s.add(tube([(0, 0, 0), (0, -.62, 0)], .016, 5), cloth(CREAM), parent=self.bait)
        car = self.bait.node(T(0, -.62, 0))
        s.add(lathe(fillet([(0, -1.35), (.05, -1.33), (.20, -.7), (.27, -.12), (.16, 0), (0, .0)], [0, .02, .3, .1, .05, 0], 5), 28), paint("#ee7a1e", wear=.15, rough=.5), parent=car)
        for a in range(5):
            s.add(tube(smooth_path([(0, -.03, 0), (.08, .2, 0), (.2, .36, 0)], 12), np.linspace(.035, .06, 12), 6), felt("#3f8a3f"), R("y", 72 * a), car)
        s.print(art(1.25, .5, lambda d, w, h, _: (d.rounded_rectangle((0, 0, w - 1, h - 1), int(h * .2), fill=(244, 232, 204, 255)), d.text((w / 2, h / 2), "reward", font=pil_font(h * .56), fill=(50, 30, 26, 255), anchor="mm")), 240), 1.25, .5, T(.36, -.72, .30) @ R("z", -5), car, base=CREAM)
        # hay
        hay = mat("#dcb45c", .65, wrap=.2)
        straw = capsule(.022, 1.0, 5)
        bale = [box(3.0, 1.55, 1.8, .14), fur(box(3.0, 1.55, 1.8, .14), 5200, .42, .018, 3, droop=.1, jitter=.9)]
        for x, y_, z, a in ((-6.0, .78, -7.6, 8), (-6.2, 2.33, -7.8, -10), (-3.9, .78, -8.0, 80), (6.0, .78, -8.0, -6), (6.4, 2.33, -8.1, 14), (6.2, 3.88, -8.0, -4)):
            q = n.node(T(x, y_, z) @ R("y", a))
            s.add(bale[0], mat("#c79a45", .8, base2="#a67a30", kind=6), parent=q)
            s.add(bale[1], hay, parent=q)
            for xx in (-.8, .8):
                s.add(box(.05, 1.6, 1.86, .02), cloth("#8c3b2c"), T(xx, 0, 0), q)
        ms = []
        for i in range(2300):
            x, z = g.uniform(-8, 8), g.uniform(-9.4, -.25)
            pile = .9 * math.exp(-((x + 5.2) ** 2 / 3 + (z + 5.8) ** 2 / 1.6)) + .8 * math.exp(-((x - 6.6) ** 2 / 2 + (z + 5.9) ** 2 / 2))
            if z > -1.6 and g.random() < .6:
                continue
            ms.append(T(x, .04 + g.uniform(0, 1) * (pile + .05), z) @ R("y", g.uniform(0, 360)) @ R("z", 90 + g.normal() * (5 + 24 * min(1, pile))) @ S(1, g.uniform(.5, 1.5), 1))
        v = g.uniform(.6, 1.15, len(ms))
        s.cloud(straw, hay, ms, n, np.stack([v, v * .97, v * .9], 1))
        # on the wall
        def tally(d, w, h, im):
            d.rectangle((0, 0, w, h), fill=(34, 48, 44, 255))
            c = (226, 226, 210, 255)
            d.text((w / 2, h * .16), "epochs", font=pil_font(h * .17, "CaveatBrush-Regular.ttf"), fill=c, anchor="mm")
            for k in range(8):
                x0, y0_ = w * (.10 + .215 * (k % 4)), h * (.36 + .30 * (k // 4))
                for j in range(4):
                    d.line([(x0 + j * w * .038, y0_), (x0 + j * w * .038 + 3, y0_ + h * .2)], fill=c, width=int(w * .012))
                d.line([(x0 - w * .02, y0_ + h * .16), (x0 + w * .14, y0_ + h * .04)], fill=c, width=int(w * .012))
        s.add(box(2.9, 2.1, .18, .06), wood(), T(5.3, 6.6, -9.35), n)
        s.print(art(2.6, 1.8, tally, 130), 2.6, 1.8, T(5.3, 6.6, -9.25), n)
        shoe = tube(smooth_path([(-.32, -.5, 0), (-.46, 0, 0), (-.3, .45, 0), (0, .58, 0), (.3, .45, 0), (.46, 0, 0), (.32, -.5, 0)], 40), .09, 10, flat=.5)
        for x, y_ in ((-6.9, 5.4), (2.9, 7.3), (7.3, 8.0)):
            s.add(shoe, iron(), T(x, y_, -9.35) @ R("z", 180 + 8 * x), n)
        for x in (-7.4, 7.4):  # frame of the barn
            s.add(box(.7, 9, .7, .08), beam, T(x, 4.5, -5.6), n)
            s.add(box(.45, 3.4, .45, .06), beam, T(x * .87, 7.6, -5.6) @ R("z", 45 * (-1 if x > 0 else 1) * -1), n)
        s.add(box(16, .7, .8, .08), wood("#9a6536", "#5f3a1c", rough=.62, coat=0), T(0, 8.75, -5.6), n)
        # oats
        sack = lathe(fillet([(0, 0), (.95, 0), (1.12, .9), (.95, 1.75), (.62, 2.0), (.80, 2.25), (0, 2.1)], [0, .3, .5, .4, .1, .1, 0], 6), 40)
        s.add(sack, cloth("#b99a6b"), T(-7.05, 1.5, -3.6) @ S(.78, .8, .72), n)
        s.add(box(1.7, 1.5, 1.6, .06), wood(), T(-7.05, .75, -3.6), n)
        s.print(art(1.5, .5, lambda d, w, h, _: d.text((w / 2, h / 2), "TOKENS", font=pil_font(h * .7), fill=(50, 34, 28, 255), anchor="mm"), 170), 1.5, .5, T(-7.03, 2.36, -2.76) @ R("y", 4) @ S(.82), n, base="#b99a6b")
        # lantern
        self.lan = n.node(T(-5.35, 8.6, -4.6))
        s.add(tube([(0, 0, 0), (0, -.75, 0)], .03, 6), iron(), parent=self.lan)
        q = self.lan.node(T(0, -2.55, 0))
        s.add(join(cyl(.62, .22, .05), lathe(fillet([(.66, 1.42), (.62, 1.55), (.25, 1.9), (0, 1.92)], .05, 3), 40), *[tube([(.52 * math.cos(a), .2, .52 * math.sin(a)), (.52 * math.cos(a), 1.45, .52 * math.sin(a))], .035, 6) for a in np.linspace(.4, .4 + TAU, 6, False)]), iron(rough=.4), parent=q)
        s.add(cyl(.46, 1.2, .02), glass("#ffe9c0"), T(0, .22, 0), q)
        a = np.linspace(0, 1, 18)
        s.add(lathe(np.stack([.17 * np.sin(np.pi * a ** .62) * (1 - .35 * a), .8 * a], 1), 20, 180, wear=False), glow("#ffc061", 30, camera_only=True), T(0, .32, 0), q)
        self.flame = s.bulb((0, .7, 0), 7.5, "#ffb35a", .16, q, hidden=True)
        s.panel((4.5, 8.6, 1.4), (1.0, 2.5, -4.5), 5, 2.4, 2.1, "#ffdcb0", n)
        s.panel((-1.1, 6.4, -11.4), (.4, 2.6, -4.5), 4.4, 3.5, 5.0, "#8fb2ff", n)
        self.motes = s.cloud(sphere(.022, 6), mat("#ffdf9e", .9, emit="#ffc877", glow=.9), np.repeat(np.eye(4)[None], 170, 0), n)
        self.m0 = g.uniform((-7, .8, -8), (7.5, 8.5, -1.5), (170, 3))
        s.fog = (.0032, .0027, .0020)
        # the coach
        self.peg = Peg(s, T(-5.05, 0, -2.9) @ R("y", 38), n, scale=1.12)
        s.add(tube(smooth_path([(-.42, 2.42, .42), (-.25, 1.9, .86), (0, 1.62, 1.0), (.25, 1.9, .86), (.42, 2.42, .42)], 30), .03, 6), cloth("#1f5a5c"), parent=self.peg.body)
        s.add(join(cyl(.17, .24, .04).at(T(0, 0, -.12) @ R("x", 90)), box(.30, .14, .2, .03).at(T(.2, .1, 0))), foil(), T(0, 1.46, 1.08), self.peg.body)
        w_ = self.peg.body.node(T(1.28, 2.12, 1.58) @ R("y", -42) @ R("x", -6) @ S(1.12))
        s.add(cyl(.56, .18, .06), brass(), T(0, 0, -.09) @ R("x", 90), w_)
        s.add(cyl(.10, .24, .03), brass(), T(0, .54, 0), w_)

        def dial(d, w, h, im):
            for i in range(12):
                a = i * TAU / 12
                d.line([(w / 2 + .38 * w * math.cos(a), h / 2 + .38 * w * math.sin(a)), (w / 2 + .46 * w * math.cos(a), h / 2 + .46 * w * math.sin(a))], fill=(30, 26, 28, 255), width=int(w * .03))
        face = extrude(Point(0, 0).buffer(.48), .02, .004)
        face = Mesh(face.v, face.n, face.f, face.e, np.stack([face.v[:, 0] / .96 + .5, .5 - face.v[:, 1] / .96], 1))
        s.add(face, s.printed(art(1, 1, dial, 200), base="#fbf3df", rough=.4), T(0, 0, .105), w_)
        self.hand = s.add(box(.05, .42, .02, .005), paint(RED, wear=0), T(0, 0, .13), w_)
        w = L(11)
        self.caps = [Caption(s, w[:4], (0, .1, -.75), 1.75, 14.0, "flip", leave=87.45, parent=n), Caption(s, w[4:], (0, .1, -.75), 1.9, 12.5, "flip", parent=n)]
        for c in self.caps:
            c.dim = 1.5

    def play(self, s, b):
        t = twos(b)
        # every half beat a pair of hooves comes down
        th = 27 * math.cos(TAU * t)
        up = abs(math.sin(TAU * t))
        leg = 2.06
        self.horse.m = T(-.35, self.BELT + .47 + leg * math.cos(math.radians(th)) + .20 * up, 0) @ R("z", 3.6 * math.sin(TAU * t + .6))
        for q, m, ph in self.legs:
            q.m = m @ R("z", th if ph else -th)
        self.bait.m = T(4.15, 3.45, .1) @ R("z", 13 * math.sin(TAU * t - .9) - 3)
        d0 = (b * 3.75) % self.loop
        ms, r, hl = [], self.r + .04, self.hl
        for i in range(self.nslat):
            d = (d0 + i * self.loop / self.nslat) % self.loop
            if d < 2 * hl:
                ms.append(T(hl - d, self.y + r, 0))
            elif d < 2 * hl + math.pi * self.r:
                a = (d - 2 * hl) / self.r
                ms.append(T(-hl, self.y, 0) @ R("z", math.degrees(a)) @ T(0, r, 0))
            elif d < 4 * hl + math.pi * self.r:
                ms.append(T(-hl + d - 2 * hl - math.pi * self.r, self.y - r, 0))
            else:
                a = math.pi + (d - 4 * hl - math.pi * self.r) / self.r
                ms.append(T(hl, self.y, 0) @ R("z", math.degrees(a)) @ T(0, r, 0))
        self.belt.m = np.array(ms)
        beatn = t % 1.0
        self.led.emit = .35 + .65 * math.exp(-3 * beatn)
        self.lan.m = T(-5.35, 8.6, -4.6) @ R("z", 2.6 * math.sin(math.pi * t))
        self.flame.power = 7.5 * (1 + .25 * (flicker(b, .3) - 1))
        self.sign.m = T(-1.45, 8.55, -8.7) @ R("x", 1.5 * math.sin(math.pi * t + 1))
        # the coach beats time with one arm and holds the watch in the other
        nod = math.cos(TAU * t * 2)
        go = keys(t, (89.3, 0), (89.6, 1, lambda x: back(x, 2)))
        self.peg.pose(head=(14, -6 + 5 * nod, 3 * math.sin(math.pi * t)), arms=((12 + 30 * go, 62 + 26 * nod + 45 * go), (24, 88)), hop=.10 * max(0, nod) + .5 * go * abs(math.sin((t - 89.4) * 5)) * math.exp(-1.2 * max(0, t - 89.4)), at=self.peg.place)
        self.hand.m = T(0, 0, .13) @ R("z", -90 * math.floor(t * 2 + .25) / 2 - 20) @ T(0, .16, 0)
        k = b * .10
        q = self.m0
        self.motes.m = np.array([T(x + .5 * math.sin(k * 3 + i), .6 + (y + k * (.4 + .3 * math.sin(i))) % 8.0, z + .3 * math.cos(k * 2 + i * 1.7)) @ S(.6 + .8 * ((i * .37) % 1)) for i, (x, y, z) in enumerate(q)])
        y = (self.f0[:, 1] - b * .9) % 9
        self.flakes.m = np.array([T(x + .25 * math.sin(b + i), yy, z) for i, ((x, _, z), yy) in enumerate(zip(self.f0, y))])
        for c in self.caps:
            c.frame(b)
        u = smooth(ramp(b, 83.6, 90.3))
        return dict(pos=mix((-1.6, 4.9, 20.0), (1.5, 4.55, 18.2), u), target=mix((-.15, 4.4, -4), (.25, 4.25, -4), u), fov=25.5, focus=(0, 3.5, -3.2), aperture=.13)


# ---------------------------------------------------------------- door 12

def bake(fill):
    """Build a prop on a spare stage and boil it down to a few meshes, so that it can be copied as a crowd."""
    tmp = Stage()
    fill(tmp)
    groups, stack = {}, [(tmp.root, np.eye(4))]
    while stack:
        q, M = stack.pop()
        W_ = M @ q.m
        for it in q.items:
            if it.show and it.mask and np.abs(np.linalg.det((W_ @ it.m)[:3, :3])) > 1e-12:
                groups.setdefault((it.mat, tuple(it.tint), it.emit, it.mask), []).append(it.mesh.at(W_ @ it.m))
        stack += [(k, W_) for k in q.kids]
    return [(join(ms), tmp.mats[k[0]], *k[1:]) for k, ms in groups.items()]


def crowd(s, baked, ms, parent):
    out_ = []
    for mesh, material, tint, emit, mask in baked:
        c = s.cloud(mesh, material, ms, parent, np.repeat([tint], len(ms), 0), mask)
        c.emit = emit
        out_.append(c)
    return out_


def ape(s):
    """A walking ape, 1.7 tall, facing +x."""
    def f(p):
        q = p.copy()
        q[:, 2] = np.abs(q[:, 2])
        a = blend(.25, d_ball(p, (-.38, .88, 0), (.46, .44, .40)), d_ball(p, (.22, 1.08, 0), (.52, .46, .47)))
        a = blend(.16, a, d_ball(p, (.72, 1.42, 0), (.31, .31, .28)), d_ball(p, (.66, 1.66, 0), (.20, .12, .12)))
        a = blend(.10, a, d_rod(q, (.32, 1.18, .42), (.56, .66, .50), .19, .15), d_rod(q, (.56, .66, .50), (.70, .14, .42), .15, .13))
        a = blend(.10, a, d_rod(q, (-.46, .72, .28), (-.22, .42, .40), .22, .16), d_rod(q, (-.22, .42, .40), (-.46, .12, .38), .15, .12), d_rod(q, (-.46, .10, .38), (-.18, .09, .42), .10, .09))
        return blend(.05, a, d_ball(q, (.66, 1.44, .30), (.08, .11, .06)))
    s.add(sdf(f, (-1, -.05, -.75), (1.2, 1.9, .75), .035), wood("#7a4a2a", "#432414", axis=1, rough=.4, coat=.4))
    skin = wood("#e0b184", "#c08f60", axis=1, rough=.45, coat=.3)
    s.add(sphere(1, 28, .20, .17, .20), skin, T(.95, 1.31, 0))
    s.add(sphere(1, 24, .12, .13, .19), skin, T(.90, 1.50, 0))
    for z in (-.085, .085):
        s.add(sphere(.042, 14), enamel("#140d0a"), T(1.0, 1.53, z))
    s.add(tube(smooth_path([(1.10, 1.25, -.11), (1.15, 1.22, 0), (1.10, 1.25, .11)], 12), .014, 6), enamel("#4a2318"))


def typist(s):
    p = Peg(s, scale=1.0)
    p.pose(head=(0, 16, 0), arms=((-6, 62), (-6, 62)))
    q = s.node(T(0, 1.50, 1.42))
    s.add(box(1.25, .09, .85, .03), steel(), parent=q)
    lap = q.node(T(0, .04, .42) @ R("x", 18))
    s.add(box(1.25, .85, .07, .03), steel(), T(0, .42, 0), lap)
    s.add(sphere(.10, 16, 1, 1, .4), glow("#bfe4ff", 5, camera_only=True), T(0, .45, .045), lap)
    s.add(quad(1.1, .7), glow("#a9d8ff", 2.2), T(0, .43, -.042) @ R("y", 180), lap)


class Begun(Door):
    """But now the singularity's begun: a candle carousel that runs away with itself."""
    n, span = 12, (90.3, 98.35)
    look = dict(ev=-.05)
    warm = cool = .6
    AXIS, POINT = np.array([0, 0, -5.4]), np.array([0, 6.98, -5.4])
    W0, RATE, WMAX = 42.0, .625, 1300.0

    def slices_at(self, b):
        return max(super().slices_at(b), 2 if b < 92.5 else 4 if b < 94.2 else 8)

    def grade(self, b):
        k = smooth(ramp(b, 93, 97.4))
        return dict(bloom=.055 + .07 * k, ev=-.05 - .95 * k)  # stop the lens down as the point heats up

    def spin(self, b):
        """Degrees turned by beat b: steady until "now", then exponential."""
        t = b - 91.0
        if t <= 0:
            return self.W0 * t
        end = math.log(self.WMAX / self.W0) / self.RATE
        e = min(t, end)
        return self.W0 * (math.exp(self.RATE * e) - 1) / self.RATE + self.WMAX * (t - e)

    def set(self, s, n):
        g = np.random.default_rng(12)
        Room(s, back=paint("#1d3358", wear=.25, axis=1, bump=.03), sides=paint("#1a2c4d", wear=.3, axis=1), floor=wood("#5b3826", "#321d14"), top=paint("#16233f", wear=.2), parent=n)
        gold, cream, green, red = brass(), paint(CREAM, wear=.45), paint("#2a6350", wear=.5), paint(RED, wear=.5)
        ms = []
        while len(ms) < 60:
            x, y = g.uniform(-7.6, 7.6), g.uniform(1.2, 8.7)
            if all(math.hypot(x - m[0, 3], y - m[1, 3]) > 1.0 for m in ms):
                ms.append(T(x, y, -9.95) @ R("z", g.uniform(0, 72)) @ S(g.uniform(.4, 1.1)))
        s.cloud(extrude(star(.24, .10, 5), .05, .015), gold, ms, n)
        fixed = n.node(T(*self.AXIS))
        # the frame: stepped base, four curved ribs, rings
        octo = lambda r: Polygon([(r * math.cos(a), r * math.sin(a)) for a in np.linspace(TAU / 16, TAU + TAU / 16, 8, False)])
        s.add(extrude(octo(4.15), .32, .08), green, T(0, .16, 0) @ R("x", -90), fixed)
        s.add(extrude(octo(3.95), .22, .06), cream, T(0, .42, 0) @ R("x", -90), fixed)
        ribs = smooth_path([(3.45, .5, 0), (3.40, 1.6, 0), (3.02, 2.75, 0), (2.62, 3.7, 0), (2.10, 4.65, 0), (1.72, 5.5, 0), (1.05, 6.45, 0), (.50, 7.18, 0)], 90)
        for a in (45, 135, 225, 315):
            q = fixed.node(R("y", a))
            s.add(tube(ribs, np.interp(np.linspace(0, 1, 90), [0, 1], [.17, .10]), 14), red, parent=q)
            for y, r in ((2.75, 3.02), (4.65, 2.10)):
                s.add(sphere(.24, 24), gold, T(r, y, 0), q)
            s.add(sphere(.25, 24), gold, T(3.45, .72, 0), q)
        for y, r in ((2.62, 3.02), (4.52, 2.12)):
            s.add(torus(r, .085, 96, 12), cream, T(0, y, 0), fixed)
        s.add(join(torus(.52, .08, 40)), gold, T(0, 7.18, 0), fixed)
        # everything that turns
        self.rotor = fixed.node()
        s.add(cyl(.10, 8.0, .02), gold, T(0, .4, 0), self.rotor)
        for y, r, c in ((.80, 2.95, red), (2.90, 2.55, green), (4.80, 1.68, red)):
            s.add(cyl(r, .17, .06, seg=80), c, T(0, y - .17, 0), self.rotor)
            k = int(r * 13)
            s.cloud(sphere(.075, 12), gold, [R("y", 360 * i / k) @ T(r, y - .085, 0) for i in range(k)], self.rotor)
        ring_ = lambda k, r, y, sc, turn=0, off=0: [R("y", 360 * (i + off) / k) @ T(0, y, r) @ R("y", turn) @ S(sc) for i in range(k)]
        crowd(s, bake(ape), ring_(7, 2.25, .80, .92), self.rotor)
        crowd(s, bake(typist), ring_(6, 1.80, 2.90, .385, 0, .5), self.rotor)
        nuts = crowd(s, bake(lambda q: Nutcracker(q, base=False).pose(jaw=.35)), ring_(5, 1.12, 4.80, .168), self.rotor)
        self.irises = [c for c in nuts if s.mats[c.mat]["emit"][:3].any()]
        blade = blob([(.28, -.10), (1.2, -.30), (2.5, -.52), (3.35, -.42), (3.55, 0), (3.35, .42), (2.5, .52), (1.2, .30), (.28, .10)])
        fan = self.rotor.node(T(0, 7.72, 0))
        s.cloud(extrude(blade, .07, .025), wood("#d8a868", "#a87440", rough=.5), [R("y", 36 * i) @ R("x", -90 + 30) for i in range(10)], fan)
        s.add(sphere(.42, 32, 1, .62, 1), red, parent=fan)
        s.add(sphere(.16, 20), gold, T(0, .32, 0), fan)
        # candles
        self.candles = []
        for i, a in enumerate((8, 40, 140, 172, 235, 305)):
            p = np.array([3.62 * math.cos(math.radians(a)), .52, 3.62 * math.sin(math.radians(a))])
            s.add(lathe(fillet([(0, 0), (.42, 0), (.46, .12), (.30, .16), (.30, .34), (0, .34)], .03, 3), 32), gold, T(*p), fixed)
            node, fl, lamp = candle(s, 1.05, .23, T(*p) @ T(0, .10, 0), fixed, power=.5)
            lamp.r = .16
            self.candles.append((fl, fl.m, lamp, p))
        # paper stars on threads, a few gifts, things that will be pulled
        self.hung = []
        for i, (x, y, z, r, c) in enumerate(((-6.3, 6.2, -6.8, .80, CREAM), (6.2, 6.7, -7.2, .85, AMBER), (-4.7, 7.5, -8.4, .55, RED), (4.6, 4.6, -8.6, .50, CREAM), (6.9, 3.6, -5.6, .55, RED), (-6.9, 3.4, -5.4, .50, AMBER), (-4.4, 4.4, -8.8, .45, "#6fb0b8"), (4.4, 8.0, -7.4, .42, "#6fb0b8"))):
            q = n.node(T(x, 9.2, z))
            s.add(tube([(0, 0, 0), (0, y - 9.2 + r, 0)], .015, 5), cloth(CREAM), parent=q)
            body = q.node(T(0, y - 9.2, 0))
            s.add(paper_star(), paper(c, transl=.35), R("y", 20 * i) @ S(r), body)
            self.hung.append((q, body, np.array([x, 9.2, z]), 9.2 - y, i))
        self.gifts = []
        for x, z, w_, h, c, b_, a in ((-6.2, -7.6, 2.0, 1.5, "#2f6f6a", "#e8c25a", 14), (-6.7, -5.0, 1.3, 1.0, RED, CREAM, -12), (6.3, -7.4, 1.9, 1.9, "#7a2f4a", "#e8c25a", -16), (6.6, -4.9, 1.4, .9, AMBER, RED, 20)):
            q = gift(s, w_, h, w_, T(x, 0, z) @ R("y", a), n, c, b_)[0]
            self.gifts.append((q, q.m, x, z))
        # the point
        self.core = n.node(T(*self.POINT))
        self.hot = s.add(sphere(1.0, 40), glow("#fff3e0", 60, camera_only=True), parent=self.core, mask=3)
        self.lamp = s.bulb((0, 0, 0), 0.0, "#ffe6cc", .30, self.core, hidden=True)
        self.sparks = s.cloud(capsule(.015, 1.0, 5).at(T(0, -.5, 0)), glow("#ffb468", 11, camera_only=True), np.repeat(np.eye(4)[None], 130, 0), n)
        self.p0 = g.random((130, 5))
        self.fill = [(s.panel((-6.8, 8.6, .8), (0, 3.5, -5.5), 4.5, 3, 2.4, "#ffd3a0", n), 2.4), (s.panel((7.6, 6.0, -1.5), (0, 3.5, -6), 2.5, 5, 1.7, "#7f9dff", n), 1.7)]
        s.add(box(13.6, .30, .62, .06), green, T(0, .15, -.75), n)
        w = L(12)
        self.caps = [Caption(s, w[:3], (0, .30, -.75), 1.8, 12.2, "flip", leave=92.98, parent=n), Caption(s, w[3:4], (0, .30, -.75), 2.0, 12.0, "pop", leave=96.42, parent=n)]
        self.last = Caption(s, w[4:], (0, 0, 0), 1.85, 9, "pop", parent=n.node())
        self.lastn = self.last.root
        self.last0 = self.last.root.m

    def play(self, s, b):
        t = twos(b)
        k = smooth(ramp(b, 91.0, 97.4)) ** 2.2           # how far gone it is, 0 to 1
        self.rotor.m = R("y", self.spin(b))
        leap = back(ramp(t, 90.9, 91.2), 3.0) if t > 90.9 else 0
        for i, (fl, m, lamp, p) in enumerate(self.candles):
            f = flicker(b, i * .37)
            lean = np.array([-p[2], 0, p[0]]) / 3.62 * (.06 + .30 * k) - p * (1, 0, 1) / 3.62 * (.38 * k)
            tall = (1 + 1.0 * leap + .75 * k) * (1 + .5 * (f - 1))
            fl.m = m @ along((0, 0, 0), np.array([0, 1.0, 0]) + lean) @ S(1 + .22 * leap - .25 * k, tall, 1 + .22 * leap - .25 * k)
            lamp.power = .5 * (1 + .85 * leap + .8 * k) / max(.5, (1 + .22 * leap) ** (4 / 3) * tall ** (2 / 3)) * (1 + .4 * (f - 1))
        for c in self.irises:
            c.emit = .3 + 9 * k
        # hanging things lean in
        for q, body, o, l, i in self.hung:
            d = self.POINT - (o - (0, l, 0))
            d /= np.linalg.norm(d)
            v = np.array([0, -1.0, 0]) + d * 2.4 * k + np.array([math.sin(t * 1.3 + i), 0, math.cos(t * 1.1 + i)]) * (.03 + .05 * k)
            q.m = T(*o) @ along((0, 0, 0), -v)
            body.m = T(0, -l, 0) @ R("y", 25 * math.sin(t * .7 + i) + 500 * k * k)
        r = .04 + .42 * k
        self.hot.m = S(max(1e-4, r * smooth(ramp(b, 92.4, 93.4)) * (1 + .04 * math.sin(b * 31) * (1 - k))))
        self.lamp.power = 15 * k
        for q, p in self.fill:
            q.power = p * (1 - .55 * k)
        # sparks wind in along a spiral
        flow, on = .16 * (b - 91) + 1.5 * k * max(0, b - 93), smooth(ramp(b, 91.0, 95.5))
        ms = []
        for i, (u0, a0, r0, y0, z0) in enumerate(self.p0):
            if i > on * 130:
                ms.append(np.zeros((4, 4)) + np.diag([0, 0, 0, 1.0]))
                continue

            def at(u):
                rr = (3.4 + 3.0 * r0) * (1 - u) ** .8
                a = a0 * TAU - 5.5 * u - math.radians(self.spin(b)) * .06
                return self.POINT + (rr * math.cos(a), (.6 + 7.4 * y0 - self.POINT[1]) * (1 - u) ** 1.3, rr * math.sin(a) * .8)
            u = (u0 + flow * (.6 + .5 * z0)) % 1.0
            p, q = at(u), at(min(1, u + .008 + .022 * k))
            l = np.linalg.norm(q - p)
            fade = min(1, u * 8)
            ms.append(along((p + q) / 2, q) @ S(fade, max(.05, l) * fade, fade) if l > 1e-6 else np.diag([0, 0, 0, 1.0]))
        self.sparks.m = np.array(ms)
        for c in (*self.caps, self.last):
            c.dim = 2.3 * 2 ** (1.25 * smooth(ramp(b, 93, 97.4)))  # keep the words bright as the lens stops down
            c.frame(b)
        for q, m, x, z in self.gifts:
            q.m = T(-x * .22 * k, .9 * k, 0) @ m @ R("z", (16 if x > 0 else -16) * k)
        self.lastn.m = T(0, 2.86 + .85 * ramp(b, 96.4, 98.2) + .05 * math.sin(t * 2.1), -1.2) @ R("x", -3) @ self.last0
        z = keys(b, (90.3, 0), (95.75, .07), (97.1, .90), (98.4, 1.12, lambda x: x))
        shake = .035 * k * np.array([jitter(1, b, 9), jitter(2, b, 9), 0])
        return dict(pos=mix((0, 4.5, 17.6), (0, 4.4, 9.8), z) + shake, target=mix((0, 3.95, -5), (0, 5.95, -6), z) + shake, fov=25.5, focus=mix((0, 3.4, -3.4), (0, 5.4, -4.6), z), aperture=.12)


SHOTS = [Lies(), Eyes(), Run(), Begun()]
