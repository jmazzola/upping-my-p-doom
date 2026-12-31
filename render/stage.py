"""The set: materials, a scene graph, lights, printed labels, and wooden letters that land on the beat."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine import INST, LIGHT, MAT, TLASI
from shapes import FONTS, R, S, T, box, font, quad, sphere, tube

# ---------------------------------------------------------------- color and materials


def rgb(c):
    """"#rrggbb" to linear light. Tuples pass through as linear."""
    if not isinstance(c, str):
        return tuple(float(x) for x in c)
    v = np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4))


def mat(base, rough=0.5, metal=0.0, base2=None, emit=None, glow=0.0, spec=0.5, coat=0.0, coat_rough=0.08, sheen=0.0,
        trans=0.0, thin=False, wrap=0.0, transl=0.0, bump=0.0, scale=1.0, kind=0, wear=0.0, d=(0, 0, 0, 0), camera_only=False):
    m = np.zeros(1, MAT)
    e = np.array(rgb(emit if emit is not None else base)) * glow
    m["base"], m["base2"] = (*rgb(base), rough), (*rgb(base2 if base2 is not None else base), metal)
    m["emit"], m["a"] = (*e, float(camera_only)), (spec, coat, coat_rough, sheen)
    m["b"], m["c"], m["d"] = (trans, float(thin), wrap, transl), (bump, scale, kind, wear), d
    return m[0]


def paint(c, wear=0.45, rough=0.38, coat=0.3, under="#b98a58", axis=0, **k):
    """Hand-brushed paint that has rubbed through on the edges."""
    return mat(c, rough, base2=under, coat=coat, coat_rough=0.16, bump=k.pop("bump", 0.02), kind=1, wear=wear, d=(axis, 0, 0, 0), **k)


def wood(c="#b9834e", dark="#7d4d28", rough=0.5, axis=0, coat=0.15, **k):
    """axis is the grain direction: 0 x, 1 y, 2 z."""
    return mat(c, rough, base2=dark, coat=coat, coat_rough=0.3, bump=k.pop("bump", 0.016), kind=2, d=(axis, k.pop("cx", 0.0), k.pop("cy", 0.0), 0), **k)


def metal(c="#d9a441", rough=0.26, axis=0, tarnish="#5d4220", wear=0.35, **k):
    return mat(c, rough, 1.0, base2=tarnish, bump=k.pop("bump", 0.004), kind=5, wear=wear, d=(axis, 0, 0, 0), **k)


def glow(c, power=6.0, base="#000000", **k):
    return mat(base, 0.6, emit=c, glow=power, **k)


BRASS = dict(c="#d8a545", rough=0.24)
brass = lambda **k: metal(**{**BRASS, **k})
steel = lambda **k: metal(**{"c": "#aeb3b8", "tarnish": "#6b6e72", "rough": 0.28, **k})
copper = lambda **k: metal(**{"c": "#d17a4c", "tarnish": "#5a3324", "rough": 0.25, **k})
iron = lambda **k: metal(**{"c": "#4a4b4e", "tarnish": "#2a2524", "rough": 0.5, "wear": 0.7, **k})
foil = lambda c="#e9b84e", rough=0.12: mat(c, rough, 1.0, bump=0.012, kind=6, base2=c, scale=1.4)
paper = lambda c="#efe6d2", **k: mat(c, 0.85, bump=0.006, kind=3, **{"transl": 0.0, "spec": 0.3, **k})
felt = lambda c, **k: mat(c, 0.95, sheen=0.8, bump=0.02, kind=4, spec=0.2, **k)
plaster = lambda c="#d9d2c4", c2="#c3b8a6", **k: mat(c, 0.85, base2=c2, bump=0.03, kind=6, spec=0.3, **k)
snow = lambda c="#eef3fb", **k: mat(c, 0.75, bump=0.05, kind=7, wrap=0.35, spec=0.3, **k)
ginger = lambda c="#a4622c", dark="#6a3916", **k: mat(c, 0.82, base2=dark, bump=0.035, kind=8, spec=0.35, **k)
cloth = lambda c, **k: mat(c, 0.9, sheen=0.35, bump=0.012, kind=9, spec=0.25, **k)
enamel = lambda c, **k: mat(c, 0.3, coat=1.0, coat_rough=0.05, **k)
ceramic = lambda c="#f3efe6", **k: mat(c, 0.35, coat=1.0, coat_rough=0.04, bump=0.002, kind=6, base2=c, **k)
plastic = lambda c, rough=0.35, **k: mat(c, rough, **k)
wax = lambda c="#efe3c4", **k: mat(c, 0.42, coat=0.25, coat_rough=0.3, wrap=0.45, **k)
glitter = lambda c, spread=0.5, metal_=1.0: mat(c, 0.22, metal_, kind=14, d=(spread, 0, 0, 0))
glass = lambda tint="#ffffff", thin=True, density=0.3: mat(tint, 0.03, trans=1.0, thin=thin, d=(density, 0, 0, 0))
stripes = lambda a, b, u=0.0, v=1.0, duty=0.5, **k: mat(a, 0.35, base2=b, coat=0.6, coat_rough=0.1, kind=10, d=(u, v, 0, duty), **k)
checks = lambda a, b, nx, ny, **k: mat(a, k.pop("rough", 0.4), base2=b, kind=11, d=(nx, ny, 0, 0), **k)

CREAM = "#f6ead0"
RED = "#b3231f"
GREEN = "#1f4a35"
AMBER = "#ee9c33"
NIGHT = "#141c30"
LETTER = mat(CREAM, 0.45, emit="#ffdfa8", glow=0.62, coat=0.4, coat_rough=0.2)
# letters for the two later phases: Caption(..., **CARDBOARD) for doors 25-31, **MACHINE for 32 on
CARDBOARD = dict(side=paper("#8a5f35"))
MACHINE = dict(face=mat("#eef4ff", 0.3, emit="#d5e6ff", glow=0.66, coat=1.0, coat_rough=0.05), side=mat("#0c0d10", 0.16, coat=1.0, coat_rough=0.04))


# ---------------------------------------------------------------- printed art

class Atlas:
    """Everything printed: labels, posters, dials. Drawn with PIL, packed on shelves."""

    def __init__(self, size=4096):
        self.size, self.img = size, Image.new("RGBA", (size, size), (0, 0, 0, 0))
        self.x = self.y = self.shelf = 2

    def put(self, art):
        w, h = art.size
        if self.x + w + 4 > self.size:
            self.x, self.y, self.shelf = 2, self.y + self.shelf + 4, 0
        if self.y + h + 4 > self.size:
            raise RuntimeError("label atlas is full")
        self.img.paste(art, (self.x, self.y))
        r = (self.x / self.size, self.y / self.size, w / self.size, h / self.size)
        self.x, self.shelf = self.x + w + 4, max(self.shelf, h)
        return r


def pil_font(px, name="IBMPlexMono-SemiBold.ttf", **axes):
    f = ImageFont.truetype(str(FONTS / name), int(px))
    if axes:
        f.set_variation_by_axes([axes.get("wght", 400), axes.get("wdth", 100)])
    return f


def art(w, h, draw, ppc=90, bg=None):
    """Draw a label w by h centimeters. draw(d, W, H, img) paints on it."""
    s = 2
    im = Image.new("RGBA", (int(w * ppc * s), int(h * ppc * s)), bg or (0, 0, 0, 0))
    draw(ImageDraw.Draw(im), im.width, im.height, im)
    return im.resize((im.width // s, im.height // s), Image.LANCZOS)


# ---------------------------------------------------------------- scene graph

I4 = np.eye(4)


class Node:
    def __init__(self, m=None, parent=None):
        self.m = I4 if m is None else m
        self.kids, self.items, self.show = [], [], True
        if parent is not None:
            parent.kids.append(self)

    def node(self, m=None):
        return Node(m, self)


class Item:
    __slots__ = ("mesh", "mat", "m", "tint", "emit", "mask", "grain", "seed", "light", "show")


class Cloud:
    """Many copies of one mesh. m is (n, 4, 4), tint is (n, 3) or None."""
    __slots__ = ("mesh", "mat", "m", "tint", "emit", "mask", "grain", "seed", "light", "show")


class Lamp:
    __slots__ = ("node", "p", "r", "u", "v", "color", "power", "spot", "axis", "show", "kind")


class Stage:
    def __init__(self):
        self.root, self.mats, self.lamps, self.atlas = Node(), [], [], Atlas()
        self._mat, self._mesh, self._n = {}, {}, 0
        self.sky, self.ground, self.soft = (0.012, 0.016, 0.03), (0.006, 0.005, 0.004), 0.6
        self.fog, self.fog_g = (0.0, 0.0, 0.0), 0.35

    def mat(self, m):
        k = m.tobytes()
        if k not in self._mat:
            self._mat[k] = len(self.mats)
            self.mats.append(m)
        return self._mat[k]

    def _seed(self):
        self._n += 1
        return (self._n * 0.61803398875) % 1.0

    def node(self, m=None, parent=None):
        return Node(m, parent or self.root)

    def add(self, mesh, material, m=None, parent=None, tint=(1, 1, 1), emit=1.0, mask=7, grain=1.0):
        it = Item()
        it.mesh, it.mat, it.m, it.tint, it.emit = mesh, self.mat(material), I4 if m is None else m, tint, emit
        it.mask, it.grain, it.seed, it.light, it.show = mask, grain, self._seed(), 0, True
        # glass lets light rays through, so bulbs behind it still light the set
        if material["b"][0] > 0.5 and mask == 7:
            it.mask = 3
        self._mesh[id(mesh)] = mesh
        (parent or self.root).items.append(it)
        return it

    def cloud(self, mesh, material, ms, parent=None, tint=None, mask=7, grain=1.0):
        c = Cloud()
        c.mesh, c.mat, c.m, c.tint, c.emit = mesh, self.mat(material), np.asarray(ms, float), tint, 1.0
        c.mask, c.grain, c.light, c.show = mask, grain, 0, True
        c.seed = np.random.default_rng(self._n).random(len(ms))
        self._n += 1
        self._mesh[id(mesh)] = mesh
        (parent or self.root).items.append(c)
        return c

    def print(self, image, w, h, m=None, parent=None, base=CREAM, **k):
        """A printed card w by h cm, facing +z."""
        r = self.atlas.put(image)
        return self.add(quad(w, h), mat(base, k.pop("rough", 0.7), kind=12, d=r, **k), m, parent)

    def printed(self, image, base=CREAM, rough=0.7, **k):
        """Material that wraps an image over a mesh's 0..1 uv."""
        return mat(base, rough, kind=12, d=self.atlas.put(image), **k)

    def _lamp(self, parent, **k):
        L = Lamp()
        L.node, L.show, L.spot, L.axis, L.u, L.v, L.r, L.kind = parent or self.root, True, None, (0, -1, 0), (0, 0, 0), (0, 0, 0), 0.1, 0
        for a, b in k.items():
            setattr(L, a, b)
        self.lamps.append(L)
        return L

    def bulb(self, p, power=3.0, color="#ffb46b", r=0.25, parent=None, hidden=False, spot=None, aim=(0, -1, 0)):
        """Round lamp. power is roughly the light arriving 10 cm away. spot=(inner, outer) degrees narrows it."""
        L = self._lamp(parent, p=p, r=r, color=rgb(color), power=power, spot=spot, axis=aim)
        it = self.add(sphere(1.0, 24), mat("#000000"), T(*p) @ S(r), parent, mask=2 if hidden else 3)
        it.light = len(self.lamps)
        return L

    def panel(self, p, aim, w, h, power=3.0, color="#ffffff", parent=None, hidden=True, up=(0, 1, 0)):
        """Rectangular softbox at p facing the point aim."""
        p, aim = np.asarray(p, float), np.asarray(aim, float)
        n = (aim - p) / np.linalg.norm(aim - p)
        x = np.cross(up if abs(np.dot(up, n)) < 0.99 else (1, 0, 0), n)
        x /= np.linalg.norm(x)
        y = np.cross(n, x)
        L = self._lamp(parent, p=p, u=x * w / 2, v=y * h / 2, axis=n, color=rgb(color), power=power, kind=1)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, n, p
        it = self.add(quad(w, h), mat("#000000"), m, parent, mask=2 if hidden else 3)
        it.light = len(self.lamps)
        return L

    # -------------------------------------------------------- to the GPU

    @property
    def meshes(self):
        return list(self._mesh.values())

    def snapshot(self, engine):
        """Flatten the graph into instance and light tables."""
        singles, clouds, world = [], [], {}
        stack = [(self.root, I4)]
        while stack:
            n, M = stack.pop()
            if not n.show:
                continue
            W = M @ n.m if n.m is not I4 else M
            world[id(n)] = W
            for it in n.items:
                if it.show and it.mask:
                    (clouds if isinstance(it, Cloud) else singles).append((it, W))
            stack.extend((k, W) for k in n.kids)
        # lamps first: hidden ones drop out and the rest are renumbered
        rows, number = [], {}
        for i, L in enumerate(self.lamps):
            W = world.get(id(L.node))
            if W is None or not L.show or L.power <= 1e-6:
                continue
            a = np.zeros(1, LIGHT)
            sc = np.cbrt(abs(np.linalg.det(W[:3, :3])))
            p, n = W[:3, :3] @ np.asarray(L.p, float) + W[:3, 3], W[:3, :3] @ np.asarray(L.axis, float)
            n /= np.linalg.norm(n)
            u, v = W[:3, :3] @ np.asarray(L.u, float), W[:3, :3] @ np.asarray(L.v, float)
            r = L.r * sc
            area = math.pi * r * r if L.kind == 0 else 4 * np.linalg.norm(np.cross(u, v))
            c = np.array(L.color) * L.power * 100 * sc * sc / area
            inner, outer = (math.cos(math.radians(x)) for x in L.spot) if L.spot else (-2, -1)
            a["p"], a["u"], a["v"] = (*p, r), (*u, L.kind), (*v, outer)
            a["n"], a["e"] = (*n, inner), (*c, c @ (0.2126, 0.7152, 0.0722))
            rows.append(a)
            number[i + 1] = len(rows)
        singles = [(it, W) for it, W in singles if not it.light or it.light in number]
        n = len(singles) + sum(len(c.m) for c, _ in clouds)
        inst, tl = np.zeros(n, INST), np.zeros(n, TLASI)
        k = len(singles)
        if k:
            W = np.stack([w for _, w in singles]) @ np.stack([it.m for it, _ in singles])
            inst["r"][:k] = W[:, :3]
            inst["ids"][:k] = [(*engine.table[id(it.mesh)][:2], it.mat, number.get(it.light, 0)) for it, _ in singles]
            inst["tint"][:k] = [(*it.tint, it.emit) for it, _ in singles]
            inst["xtra"][:k, :2] = [(it.seed, it.grain) for it, _ in singles]
            tl["blas"][:k] = [engine.addr[id(it.mesh)] for it, _ in singles]
            tl["id_mask"][:k] = [it.mask << 24 for it, _ in singles]
        for c, W in clouds:
            q = slice(k, k + len(c.m))
            inst["r"][q] = (W @ c.m)[:, :3]
            inst["ids"][q] = (*engine.table[id(c.mesh)][:2], c.mat, 0)
            inst["tint"][q, :3] = 1 if c.tint is None else c.tint
            inst["tint"][q, 3] = c.emit
            inst["xtra"][q, 0], inst["xtra"][q, 1] = c.seed, c.grain
            tl["blas"][q], tl["id_mask"][q] = engine.addr[id(c.mesh)], c.mask << 24
            k += len(c.m)
        # squash to zero scale means "not on set"
        ok = np.abs(np.linalg.det(inst["r"][:, :, :3].astype(float))) > 1e-12
        who = np.array([(id(it), id(it.mesh)) for it, _ in singles], np.int64).reshape(-1, 2)[ok[:len(singles)]]
        inst, tl = inst[ok], tl[ok]
        # grain follows the size an object is drawn at
        inst["xtra"][:, 1] *= np.cbrt(np.abs(np.linalg.det(inst["r"][:, :, :3].astype(float))))
        tl["xf"], tl["id_mask"] = inst["r"], tl["id_mask"] | np.arange(len(inst), dtype=np.uint32)
        return dict(inst=inst, tlas=tl, who=who, lights=np.concatenate(rows) if rows else np.zeros(0, LIGHT),
                    sky=(*self.sky, self.soft), ground=(*self.ground, 0), fog=(*self.fog, self.fog_g))


LOOK = dict(ev=0.0, denoise=0.55, bloom=0.05, halation=0.012, contrast=1.22, saturation=1.22, vignette=0.34, grain=0.022,
            gain=(1.0, 1.0, 1.0), lift=(0.004, 0.004, 0.007), fringe=0.7, fade=1.0)


# ---------------------------------------------------------------- motion

def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def ramp(b, b0, b1):
    return clamp((b - b0) / (b1 - b0)) if b1 != b0 else float(b >= b0)


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def out(x, p=3):
    return 1 - (1 - clamp(x)) ** p


def into(x, p=3):
    return clamp(x) ** p


def back(x, k=1.9):
    """Overshoot, then settle."""
    x = clamp(x) - 1
    return 1 + (k + 1) * x**3 + k * x * x


def spring(x, f=2.2, damp=4.5):
    """0 to 1 with a ringing tail; x in beats after the hit."""
    return 0.0 if x <= 0 else 1 - math.exp(-damp * x) * math.cos(2 * math.pi * f * x)


def mix(a, b, t):
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t if not np.isscalar(a) else a + (b - a) * t


def keys(b, *ks):
    """Smooth value through (beat, value) or (beat, value, ease) keys. The ease shapes the move into that key."""
    if b <= ks[0][0]:
        return ks[0][1]
    for p, q in zip(ks, ks[1:]):
        if b < q[0]:
            e = q[2] if len(q) > 2 else smooth
            return mix(p[1], q[1], e((b - p[0]) / (q[0] - p[0])))
    return ks[-1][1]


def jitter(seed, b, rate=2.0):
    """Smooth noise in -1..1."""
    x = b * rate + seed * 91.7
    i = math.floor(x)
    h = lambda n: (math.sin(n * 127.1 + seed * 311.7) * 43758.5453) % 1.0
    return 2 * mix(h(i), h(i + 1), smooth(x - i)) - 1


FPS = 24
STEP = 132 / 60 / 12  # beats per twelfth of a second


def twos(b):
    """Hold each pose for two frames, like a puppet moved by hand."""
    return (math.floor(b / STEP + 1e-6) + 0.5) * STEP


# ---------------------------------------------------------------- lyrics

class Caption:
    """Some words of a line as solid letters that arrive when they are sung.

    words   from lyrics.words(...), any slice
    at      center of the baseline
    size    em height in cm; shrinks to fit `width`
    style   "pop" "flip" "drop" "stamp" "rise" "none"
    leave   beat by which the row has cleared (None = stays)
    bevel   width of the rounded edge as a share of the size; the thinnest strokes are only 0.027 wide
    ground  for floors that aren't flat: their height above `at` under each x. Words lean along it
    pole    height above `at` of something to hang from: every word gets two strings of its own, and "flip" swings on them

    Letters are little lightboxes: a word flares as it is sung, then rests at a glow.
    """

    def __init__(self, stage, words, at=(0, 0, 0), size=1.5, width=15.0, style="pop", leave=None, face=None, side=None, depth=0.34,
                 bevel=0.012, parent=None, align="center", turn=None, lead=0.16, name="Caprasimo-Regular.ttf", space=0.26, tilt=2.2, track=0.0, ground=None,
                 pole=None, string=None):
        f = font(name)
        self.lit = face is None or bool(face["emit"][:3].any())
        face = LETTER if face is None else face
        side = paint(RED, wear=0.3) if side is None else side
        rows, x = [], 0.0
        for w in words:
            g, adv = f.layout("".join(p for p, _ in w["parts"]), 1.0, track)
            ends = np.cumsum([len(p) for p, _ in w["parts"]])
            rows.append((w, g, x, ends))
            x += adv + space
        total = x - space
        size = min(size, width / total)
        self.size, self.width = size, total * size
        x0 = {"center": -self.width / 2, "left": 0.0, "right": -self.width}[align]
        floor = min(0.0, *(p.bounds[1] for _, g, _, _ in rows for n, _, _ in g for p in f.polygons(n))) * size
        self.root = stage.node(T(*at) @ (I4 if turn is None else turn) @ T(0, -floor), parent)  # stand on the descenders
        self.style, self.leave, self.lead, self.parts, self.dim = style, leave, lead, [], 1.0
        self.hold = {}  # where each part stays put while it pops in: a later syllable by its left edge, clear of the letters before it
        self.pivot = pole + floor if pole else 0.0
        rng = np.random.default_rng(int(abs(words[0]["hit"]) * 100) + len(words))
        for w, g, x, ends in rows:
            for k, (piece, hit) in enumerate(w["parts"]):
                a = ends[k - 1] if k else 0
                gl = [(n, gx) for n, gx, c in g if a <= c < ends[k] and f.polygons(n)]
                if not gl:
                    continue
                lo = min(gx + min(p.bounds[0] for p in f.polygons(n)) for n, gx in gl)
                hi = max(gx + max(p.bounds[2] for p in f.polygons(n)) for n, gx in gl)
                c = (lo + hi) / 2
                at_x, lean, lift = x0 + (x + c) * size, rng.uniform(-tilt, tilt), 0.0
                edge = np.concatenate([np.asarray(p.exterior.coords) + (gx - c, 0) for n, gx in gl for p in f.polygons(n)]) * size
                if style != "none" and not pole:  # the others are moved by their door
                    lean, lift = stand(edge, at_x, lean, floor, ground)
                node, faces = self.root.node(T(0, lift)).node(), []
                if pole:  # tied near both ends to whatever stands tallest there, and plumb although the word leans
                    r, reach = R("z", lean)[:2, :2], 0.2 * (hi - lo) * size
                    for end in (edge[:, 0] < -reach, edge[:, 0] > reach):
                        knot = edge[end][edge[end][:, 1].argmax()]
                        top = ((r @ knot)[0], self.pivot) @ r
                        stage.add(tube([(*knot - (0, 0.02 * size), 0), (*top, 0)], max(0.012, 0.01 * size), 8), cloth("#c9b485") if string is None else string, parent=node)
                for n, gx in gl:
                    fm, sm = letter(f, n, size, depth, bevel * size)
                    faces.append(stage.add(fm, face, T((gx - c) * size), node))
                    stage.add(sm, side, T((gx - c) * size), node)
                self.parts.append((node, at_x, hit, lean, faces))
                self.hold[id(node)] = (lo - hi) / 2 * size if k else 0.0

    def frame(self, b):
        smooth_b, b = b, twos(b)
        for i, (node, x, hit, tilt, faces) in enumerate(self.parts):
            t = b - (hit - self.lead)
            if self.lit:
                k = 0.72 + 1.5 * math.exp(-2.4 * max(0.0, smooth_b - hit))
                for f in faces:
                    f.emit = k * self.dim
            gone = 0.0 if self.leave is None else ramp(b, self.leave - 0.55 + 0.01 * i, self.leave - 0.22 + 0.01 * i)
            node.show = t > 0 and gone < 1
            if not node.show:
                continue
            h = self.size
            u = t / (self.lead * 2.1)
            m = T(x)
            swing = lambda a: T(0, self.pivot) @ R("x", a) @ T(0, -self.pivot)
            if self.style == "pop":
                s, wide = max(0.02, back(u, 2.4)), 0.25 * (1 - clamp(u))
                m = m @ R("z", tilt * (2 - min(1, u))) @ T(-self.hold[id(node)] * wide) @ S(1 + wide, s, 1)
            elif self.style == "flip":
                m = m @ swing(92 * (1 - back(u, 2.0))) @ R("z", tilt)
            elif self.style == "drop":
                y = (1 - into(u, 2)) * h * 3.2 if u < 1 else abs(math.sin((u - 1) * 3.4)) * 0.22 * h * math.exp(-1.6 * (u - 1))
                q = 0.16 * math.exp(-5 * max(0, u - 1)) if u >= 1 else 0
                m = m @ T(0, y) @ R("z", tilt * (1 + (2.5 if u < 1 else 0))) @ S(1 + q, 1 - q, 1)
            elif self.style == "stamp":
                s = 1 + 1.3 * (1 - out(u, 2)) if u < 1 else 1 - 0.05 * math.exp(-4 * (u - 1))
                m = m @ T(0, 0, (s - 1) * h) @ R("z", tilt) @ S(s)
            elif self.style == "rise":
                m = m @ T(0, -(1 - back(u, 1.4)) * h * 1.15) @ R("z", tilt)
            if gone > 0:  # back into the floor it came from, or over backward
                m = T(0, -1.2 * h * into(gone, 2)) @ m if self.style == "rise" else m @ swing(-95 * into(gone, 2))
            node.m = m


def at_lens(cam, d):
    """Where to put something so that it hangs d in front of the lens, square to the picture."""
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = cam["x"][:3], cam["y"][:3], -cam["z"][:3], cam["o"][:3] + d * cam["z"][:3]
    return m


def stand(edge, x, lean, floor, ground=None):
    """Lean and lift that put a word's lowest corner on the ground instead of in it.

    edge is its outline around the point it turns about, which sits at x on the row's baseline.
    """
    level = lambda q: floor + (ground(q) if ground else 0 * q)
    if ground:
        q = x + np.linspace(edge[:, 0].min(), edge[:, 0].max(), 9)
        lean = lean / 2 + math.degrees(math.atan(np.polyfit(q, level(q), 1)[0]))
    c, s = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    return lean, max(0.0, float(np.max(level(x + edge @ (c, -s)) - edge @ (s, c))))


_letters = {}


def letter(f, name, size, depth, bevel):
    """Front face and body of a letter as two meshes, so they can wear different paint."""
    k = (id(f), name, round(size, 4), depth, bevel)
    if k not in _letters:
        m = f.glyph(name, size, depth, bevel)
        from shapes import Mesh
        front = (m.n[m.f] @ np.array([0, 0, 1.0]) > 0.9).all(1)
        pick = lambda sel: Mesh(m.v, m.n, m.f[sel], m.e, m.uv)
        _letters[k] = pick(front), pick(~front)
    return _letters[k]


# ---------------------------------------------------------------- the compartment behind a door

W, H, D = 16.0, 9.0, 10.0  # opening width and height, depth


class Room:
    """The box behind a door: opening 16 by 9 at z=0, floor at y=0, back wall at z=-depth."""

    def __init__(self, s, back=None, sides=None, floor=None, top=None, depth=D, parent=None, frame=None):
        sides = sides or wood("#8d5f38", "#5d3a1e", axis=2)
        self.node = s.node(parent=parent)
        t = 0.4
        n = self.node
        self.back = s.add(box(W + 1, H + 1, t, 0.02), back or sides, T(0, H / 2, -depth - t / 2), n)
        self.left = s.add(box(t, H + 1, depth, 0.02), sides, T(-W / 2 - t / 2, H / 2, -depth / 2), n)
        self.right = s.add(box(t, H + 1, depth, 0.02), sides, T(W / 2 + t / 2, H / 2, -depth / 2), n)
        self.floor = s.add(box(W + 1, t, depth, 0.02), floor or sides, T(0, -t / 2, -depth / 2), n)
        self.top = s.add(box(W + 1, t, depth, 0.02), top or sides, T(0, H + t / 2, -depth / 2), n)
