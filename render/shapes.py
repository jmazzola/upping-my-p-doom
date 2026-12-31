"""Geometry. Every shape in the film is built here, in centimeters, from numbers.

A Mesh carries, per vertex: position v, normal n, texture coordinate uv, and e, which is 1 on
convex edges and 0 on flats. Painted wood wears through where e is high.
"""
import functools
import hashlib
import inspect
import math
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
import uharfbuzz as hb
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from shapely.geometry import Polygon
from skimage import measure

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "out" / "cache"
FONTS = ROOT / "fonts"
TAU = 2 * math.pi


class Mesh:
    __slots__ = ("v", "n", "f", "e", "uv")

    def __init__(self, v, n, f, e=None, uv=None):
        self.v = np.asarray(v, np.float32).reshape(-1, 3)
        self.n = np.asarray(n, np.float32).reshape(-1, 3)
        self.f = np.asarray(f, np.uint32).reshape(-1, 3)
        k = len(self.v)
        self.e = np.zeros(k, np.float32) if e is None else np.broadcast_to(np.asarray(e, np.float32), (k,)).copy()
        self.uv = np.zeros((k, 2), np.float32) if uv is None else np.asarray(uv, np.float32).reshape(-1, 2)

    def at(self, m):
        """A transformed copy. m is a 4x4 matrix."""
        m = np.asarray(m, float)
        a = m[:3, :3]
        n = self.n @ (np.linalg.det(a) * np.linalg.inv(a))
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        return Mesh(self.v @ a.T + m[:3, 3], n * np.sign(np.linalg.det(a)), self.f, self.e, self.uv)

    def lean(self):
        """The same surface without the vertices no triangle uses."""
        u, i = np.unique(self.f, return_inverse=True)
        return Mesh(self.v[u], self.n[u], i.reshape(-1, 3), self.e[u], self.uv[u])

    @property
    def lo(self):
        return self.v.min(0)

    @property
    def hi(self):
        return self.v.max(0)


def join(*meshes):
    ms = [m for g in meshes for m in (g if isinstance(g, (list, tuple)) else [g])]
    off = np.cumsum([0] + [len(m.v) for m in ms])
    return Mesh(np.concatenate([m.v for m in ms]), np.concatenate([m.n for m in ms]),
                np.concatenate([m.f + o for m, o in zip(ms, off)]), np.concatenate([m.e for m in ms]), np.concatenate([m.uv for m in ms]))


# ---------------------------------------------------------------- matrices

def T(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def S(x=1.0, y=None, z=None):
    return np.diag([x, x if y is None else y, x if z is None else z, 1.0])


def R(axis, deg):
    """Rotation about "x", "y", "z" or a vector, in degrees."""
    a = math.radians(deg)
    u = np.array({"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis] if isinstance(axis, str) else axis, float)
    u /= np.linalg.norm(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    m = np.eye(4)
    m[:3, :3] += math.sin(a) * K + (1 - math.cos(a)) * K @ K
    return m


def along(a, b, up=(0, 1, 0)):
    """Moves the origin to a and turns +y to point at b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    y = (b - a) / (np.linalg.norm(b - a) + 1e-12)
    u = np.asarray(up, float) if abs(np.dot(y, up)) < 0.999 else np.array([1.0, 0, 0])
    x = np.cross(u, y)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, np.cross(x, y), a
    return m


# ---------------------------------------------------------------- hard surfaces

def _grid_faces(nu, nv, flip=False):
    i = (np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)[None]).reshape(-1)
    f = np.concatenate([np.stack([i, i + nv, i + 1], 1), np.stack([i + 1, i + nv, i + nv + 1], 1)])
    return f[:, ::-1] if flip else f


@functools.lru_cache(None)
def box(w, h, d, r=0.05, seg=3, wear=0.12):
    """Rounded box centered on the origin."""
    half = np.array([w, h, d]) / 2
    r = min(r, half.min() * 0.98)
    wear = max(wear, r)

    def line(k):
        flat = half[k] - r
        arc = flat + r * np.tan(np.linspace(0, math.pi / 4, seg + 1))
        inner = [x for x in (flat - wear, 0.0) if 0 <= x < flat]
        pos = np.unique(np.round(np.concatenate([inner, arc]), 6))
        return np.unique(np.concatenate([-pos, pos]))

    V, N, F, E, U, off = [], [], [], [], [], 0
    for ax in range(3):
        a, b = (ax + 1) % 3, (ax + 2) % 3
        A, B = line(a), line(b)
        for s in (-1, 1):
            p = np.zeros((len(A), len(B), 3))
            p[..., ax], p[..., a], p[..., b] = s * half[ax], A[:, None], B[None]
            inner = np.clip(p, -(half - r), half - r)
            n = p - inner
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
            q = inner + r * n
            ed = np.maximum(np.clip(1 - (half[a] - r - np.abs(p[..., a])) / wear, 0, 1), np.clip(1 - (half[b] - r - np.abs(p[..., b])) / wear, 0, 1))
            V.append(q.reshape(-1, 3)), N.append(n.reshape(-1, 3)), E.append(ed.reshape(-1))
            U.append(np.stack([(p[..., a] / half[a] + 1) / 2, (p[..., b] / half[b] + 1) / 2], -1).reshape(-1, 2))
            F.append(_grid_faces(len(A), len(B), s < 0) + off)
            off += A.size * B.size
    return Mesh(np.concatenate(V), np.concatenate(N), np.concatenate(F), np.concatenate(E), np.concatenate(U))


def fillet(pts, r, seg=5):
    """Round the inner corners of an open (radius, y) profile. r may be one number or one per point."""
    pts = [np.asarray(p, float) for p in pts]
    rs = [r] * len(pts) if np.isscalar(r) else list(r)
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        u, v = a - b, c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        k = min(rs[i], lu * 0.49, lv * 0.49)
        if k < 1e-5 or abs(np.dot(u, v) / (lu * lv)) > 0.9999:
            out.append(b)
            continue
        p, q = b + u / lu * k, b + v / lv * k
        t = np.linspace(0, 1, seg + 1)[:, None]
        w = 0.75  # rational arc, close to a circle at right angles
        num = (1 - t) ** 2 * p + 2 * w * t * (1 - t) * b + t**2 * q
        out.extend(num / ((1 - t) ** 2 + 2 * w * t * (1 - t) + t**2))
    out.append(pts[-1])
    return np.array(out)


def lathe(profile, seg=56, crease=38, arc=360.0, wear=True):
    """Spin a (radius, y) profile, listed bottom to top, about the y axis."""
    p = np.asarray(profile, float)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6])
    p = p[keep]
    d = np.diff(p, axis=0)
    sn = np.stack([d[:, 1], -d[:, 0]], 1) / np.linalg.norm(d, axis=1, keepdims=True)  # outward
    sl = np.concatenate([[0], np.cumsum(np.linalg.norm(d, axis=1))])
    rows = []  # radius, y, normal, wear, length
    for i in range(len(p)):
        a, b = sn[max(0, i - 1)], sn[min(len(sn) - 1, i)]
        turn = math.degrees(math.acos(np.clip(a @ b, -1, 1)))
        convex = a[0] * b[1] - a[1] * b[0] > 0
        e = min(1.0, turn / 18) if convex and wear else 0.0
        if turn < crease:
            m = (a + b) / np.linalg.norm(a + b)
            rows.append((*p[i], *m, e, sl[i], 0))
        else:
            rows.append((*p[i], *a, e, sl[i], 1))
            rows.append((*p[i], *b, e, sl[i], 0))
    rows = np.array(rows)
    t = np.linspace(0, math.radians(arc), seg + 1)
    c, s = np.cos(t), np.sin(t)
    k = len(rows)
    V = np.stack([rows[:, 0, None] * c, np.repeat(rows[:, 1, None], seg + 1, 1), rows[:, 0, None] * s], -1)
    N = np.stack([rows[:, 2, None] * c, np.repeat(rows[:, 3, None], seg + 1, 1), rows[:, 2, None] * s], -1)
    U = np.stack([np.repeat(t[None] / TAU, k, 0), np.repeat(rows[:, 5, None], seg + 1, 1)], -1)
    F = _grid_faces(k, seg + 1)
    strip = F[:, 0] // (seg + 1)
    strip = np.minimum(strip, F.min(1) // (seg + 1))
    F = F[rows[strip, 6] == 0]
    m = Mesh(V, N, F, np.repeat(rows[:, 4], seg + 1), U)
    area = np.linalg.norm(np.cross(m.v[m.f[:, 1]] - m.v[m.f[:, 0]], m.v[m.f[:, 2]] - m.v[m.f[:, 0]]), axis=1)
    m.f = m.f[area > 1e-10]
    return m


@functools.lru_cache(None)
def cyl(r, h, bevel=0.04, r2=None, seg=48):
    """Capped cylinder or cone from y=0 to y=h."""
    r2 = r if r2 is None else r2
    return lathe(fillet([(0, 0), (r, 0), (r2, h), (0, h)], bevel, 4), seg)


@functools.lru_cache(None)
def sphere(r=1.0, seg=40, sx=1.0, sy=1.0, sz=1.0):
    a = np.linspace(-math.pi / 2, math.pi / 2, seg // 2 + 1)
    m = lathe(np.stack([np.cos(a), np.sin(a)], 1), seg, 180, wear=False)
    m.n = m.v / np.linalg.norm(m.v, axis=1, keepdims=True)
    return m.at(S(r * sx, r * sy, r * sz))


@functools.lru_cache(None)
def capsule(r, h, seg=28):
    """Round-ended rod from y=0 to y=h, ends included."""
    a = np.linspace(-math.pi / 2, 0, seg // 4 + 1)
    lo = np.stack([r * np.cos(a), r + r * np.sin(a)], 1)
    hi = np.stack([r * np.cos(a[::-1]), h - r - r * np.sin(a[::-1])], 1)
    return lathe(np.concatenate([lo, hi]), seg, 80, wear=False)


@functools.lru_cache(None)
def torus(R_, r, seg=56, ring=18, arc=360.0):
    a, b = np.linspace(0, math.radians(arc), seg + 1), np.linspace(0, TAU, ring + 1)
    A, B = np.meshgrid(a, b, indexing="ij")
    n = np.stack([np.cos(A) * np.cos(B), np.sin(B), np.sin(A) * np.cos(B)], -1)
    v = np.stack([np.cos(A) * R_, 0 * A, np.sin(A) * R_], -1) + r * n
    return Mesh(v, n, _grid_faces(seg + 1, ring + 1, True), uv=np.stack([A / TAU, B / TAU], -1))


def smooth_path(pts, n=80, closed=False):
    """Centripetal Catmull-Rom through the points, evenly resampled."""
    p = np.asarray(pts, float)
    q = np.concatenate([p[-1:], p, p[:2]]) if closed else np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    out = []
    for i in range(1, len(q) - 2):
        t = np.linspace(0, 1, 24, endpoint=False)[:, None]
        a, b, c, d = q[i - 1], q[i], q[i + 1], q[i + 2]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - 3 * c + d - a) * t**3))
    out = np.concatenate(out + [q[-2:-1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))])
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, out[:, k]) for k in range(3)], 1)


def tube(path, r, seg=12, closed=False, caps=True, twist=0.0, flat=1.0):
    """Sweep a circle (or an ellipse, flat < 1) along a path. r may vary per point. uv.x is length in cm."""
    p = np.asarray(path, float)
    n = len(p)
    r = np.broadcast_to(np.asarray(r, float), (n,))
    d = np.gradient(p, axis=0) if not closed else np.roll(p, -1, 0) - np.roll(p, 1, 0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    u = np.zeros((n, 3))
    a = np.array([0, 1.0, 0]) if abs(d[0, 1]) < 0.9 else np.array([1.0, 0, 0])
    u[0] = np.cross(d[0], a)
    u[0] /= np.linalg.norm(u[0])
    for i in range(1, n):
        w = u[i - 1] - d[i] * (u[i - 1] @ d[i])
        u[i] = w / (np.linalg.norm(w) + 1e-12)
    w = np.cross(d, u)
    if closed:  # spread the leftover rotation so the seam meets
        t = np.cross(d[0], u[0])
        k = u[-1] - d[0] * (u[-1] @ d[0])
        twist += -math.degrees(math.atan2(k @ t, k @ u[0]))
        p, r, u, w, d = (np.concatenate([q, q[:1]]) for q in (p, r, u, w, d))
        n += 1
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    th = np.linspace(0, TAU, seg + 1)[None] + np.radians(twist) * np.linspace(0, 1, n)[:, None]
    c, s = np.cos(th)[..., None], np.sin(th)[..., None]
    v = p[:, None] + r[:, None, None] * (c * u[:, None] + flat * s * w[:, None])
    nn = flat * c * u[:, None] + s * w[:, None]
    nn /= np.linalg.norm(nn, axis=-1, keepdims=True)
    uv = np.stack([np.repeat(L[:, None], seg + 1, 1), np.repeat(np.linspace(0, 1, seg + 1)[None], n, 0)], -1)
    m = [Mesh(v, nn, _grid_faces(n, seg + 1, True), uv=uv)]
    if caps and not closed:
        for i, sg in ((0, -1), (n - 1, 1)):
            ring = v[i, :-1]
            f = [[0, k + 1, (k + 1) % seg + 1] for k in range(seg)]
            m.append(Mesh(np.concatenate([p[i:i + 1], ring]), np.repeat((sg * d[i])[None], seg + 1, 0), np.array(f)[:, ::1 if sg > 0 else -1]))
    return join(m)


def sheet(fn, nu=40, nv=40, u=(0, 1), v=(0, 1)):
    """A surface from fn(U, V) -> (x, y, z). uv is (U, V) scaled to 0..1."""
    a, b = np.linspace(*u, nu), np.linspace(*v, nv)
    U, V = np.meshgrid(a, b, indexing="ij")
    p = np.stack(np.broadcast_arrays(*fn(U, V)), -1).astype(float)
    du, dv = np.gradient(p, axis=0), np.gradient(p, axis=1)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    uv = np.stack([(U - u[0]) / (u[1] - u[0]), (V - v[0]) / (v[1] - v[0])], -1)
    return Mesh(p, n, _grid_faces(nu, nv), uv=uv)


@functools.lru_cache(None)
def quad(w=1.0, h=1.0):
    """Flat card in the xy plane facing +z. uv runs left to right, top to bottom, ready for printed art."""
    x, y = w / 2, h / 2
    return Mesh([(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)], [(0, 0, 1)] * 4, [(0, 1, 2), (0, 2, 3)], uv=[(0, 1), (1, 1), (1, 0), (0, 0)])


# ---------------------------------------------------------------- flat shapes and type

def _ring(pts, bevel):
    """Corner-split outline: positions, normals either side, and the inset direction."""
    p = np.asarray(pts, float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    keep = np.linalg.norm(p - np.roll(p, 1, 0), axis=1) > 1e-6
    p = p[keep]
    d = np.roll(p, -1, 0) - p
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n1 = np.stack([d[:, 1], -d[:, 0]], 1)  # outgoing edge, outward for a counter-clockwise ring
    n0 = np.roll(n1, 1, 0)
    m = n0 + n1
    c = np.maximum(0.35, np.linalg.norm(m, axis=1, keepdims=True) / 2)
    m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12) / c
    soft = (n0 * n1).sum(1) > math.cos(math.radians(32))
    avg = (n0 + n1) / (np.linalg.norm(n0 + n1, axis=1, keepdims=True) + 1e-12)
    return p, np.where(soft[:, None], avg, n0), np.where(soft[:, None], avg, n1), m


def extrude(poly, depth, bevel=0.03, seg=3, back=True):
    """Extrude shapely polygons along z, front face at z=depth/2, with rounded edges."""
    polys = [poly] if isinstance(poly, Polygon) else list(getattr(poly, "geoms", poly))
    out = []
    a = np.linspace(0, math.pi / 2, seg + 1)
    b = min(bevel, depth * 0.45)
    prof = [(b * (1 - math.cos(t)), depth / 2 - b * (1 - math.sin(t)), math.cos(t), math.sin(t)) for t in a[::-1]]
    if back:
        prof += [(i, -z, c, -s) for i, z, c, s in prof[::-1]]
    else:
        prof.append((0, -depth / 2, 1, 0))
    prof = np.array(prof)
    for pg in polys:
        rings = [np.array(pg.exterior.coords)[:, :2]] + [np.array(r.coords)[:, :2] for r in pg.interiors]
        area = lambda q: 0.5 * np.sum(q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1])
        rings = [r if (area(r) > 0) == (i == 0) else r[::-1] for i, r in enumerate(rings)]
        caps, ends, off = [], [], 0
        for r in rings:
            p, n0, n1, m = _ring(r, b)
            k = len(p)
            j = np.arange(k)
            jn = (j + 1) % k
            q = p[None] - prof[:, 0][:, None, None] * m[None]
            A = np.concatenate([q[:, j], np.repeat(prof[:, 1][:, None, None], k, 1)], -1)
            B = np.concatenate([q[:, jn], np.repeat(prof[:, 1][:, None, None], k, 1)], -1)
            NA = np.concatenate([n1[j][None] * prof[:, 2][:, None, None], np.repeat(prof[:, 3][:, None, None], k, 1)], -1)
            NB = np.concatenate([n0[jn][None] * prof[:, 2][:, None, None], np.repeat(prof[:, 3][:, None, None], k, 1)], -1)
            P = len(prof)
            v = np.stack([A, B], 2).reshape(-1, 3)
            n = np.stack([NA, NB], 2).reshape(-1, 3)
            i = (np.arange(P - 1)[:, None] * k * 2 + 2 * j[None]).reshape(-1)
            f = np.concatenate([np.stack([i, i + 2 * k, i + 1], 1), np.stack([i + 1, i + 2 * k, i + 2 * k + 1], 1)])
            e = np.repeat(np.where(prof[:, 0] > b * 0.02, 1.0, 0.55), 2 * k)
            out.append(Mesh(v, n, f, e, v[:, :2]))
            caps.append(p - b * m)
            off += k
            ends.append(off)
        cv = np.concatenate(caps)
        tri = earcut.triangulate_float64(cv, np.array(ends, np.uint32)).reshape(-1, 3)
        t = cv[tri]
        ccw = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]) > 0
        tri = np.where(ccw[:, None], tri, tri[:, ::-1])
        z = np.full((len(cv), 1), depth / 2)
        out.append(Mesh(np.concatenate([cv, z], 1), np.repeat([[0, 0, 1.0]], len(cv), 0), tri, 0.0, cv))
        if back:
            out.append(Mesh(np.concatenate([cv, -z], 1), np.repeat([[0, 0, -1.0]], len(cv), 0), tri[:, ::-1], 0.0, cv))
    return join(out)


def arch(w, h, x=0.0, y=0.0, n=32):
    """Doorway outline: w wide, straight to height h, then a half circle."""
    r = w / 2
    a = np.linspace(0, math.pi, n)
    return Polygon([(x - r, y), (x + r, y)] + [(x + r * math.cos(t), y + h + r * math.sin(t)) for t in a])


def blob(pts, n=14):
    """Smooth closed polygon through points."""
    p = smooth_path([(x, y, 0) for x, y in pts], len(pts) * n, closed=True)
    return Polygon(p[:, :2]).buffer(0)


class _Outline(BasePen):
    def __init__(self, gs, steps):
        super().__init__(gs)
        self.steps, self.rings = steps, []

    def _moveTo(self, p):
        self.rings.append([p])

    def _lineTo(self, p):
        self.rings[-1].append(p)

    def _curveToOne(self, b, c, d):
        a = self.rings[-1][-1]
        for t in np.linspace(0, 1, self.steps + 1)[1:]:
            self.rings[-1].append(tuple((1 - t) ** 3 * a[k] + 3 * (1 - t) ** 2 * t * b[k] + 3 * (1 - t) * t * t * c[k] + t**3 * d[k] for k in (0, 1)))

    def _qCurveToOne(self, b, c):
        a = self.rings[-1][-1]
        for t in np.linspace(0, 1, self.steps + 1)[1:]:
            self.rings[-1].append(tuple((1 - t) ** 2 * a[k] + 2 * (1 - t) * t * b[k] + t * t * c[k] for k in (0, 1)))


class Font:
    def __init__(self, file):
        self.path = FONTS / file
        self.tt = TTFont(self.path)
        self.em = self.tt["head"].unitsPerEm
        self.gs = self.tt.getGlyphSet()
        self.names = self.tt.getGlyphOrder()
        self.hb = hb.Font(hb.Face(hb.Blob.from_file_path(str(self.path))))
        os2 = self.tt["OS/2"]
        self.cap = getattr(os2, "sCapHeight", 0) / self.em or 0.7
        self._poly, self._mesh = {}, {}

    def polygons(self, glyph):
        """Outlines in em units, holes resolved."""
        if glyph not in self._poly:
            pen = _Outline(self.gs, 7)
            self.gs[glyph].draw(pen)
            ps = [Polygon(np.array(r) / self.em).buffer(0) for r in pen.rings if len(r) > 2]
            ps = sorted((p for p in ps if p.area > 1e-7), key=lambda p: -p.area)
            out = []
            for p in ps:
                for i, q in enumerate(out):
                    if q.contains(p.representative_point()):
                        out[i] = q.difference(p)
                        break
                else:
                    out.append(p)
            flat = []
            for p in out:
                flat += list(getattr(p, "geoms", [p]))
            self._poly[glyph] = [p.simplify(0.0006) for p in flat if p.area > 1e-7]
        return self._poly[glyph]

    def layout(self, text, size=1.0, track=0.0):
        """[(glyph, x)], width. size is the em in cm."""
        b = hb.Buffer()
        b.add_str(text)
        b.guess_segment_properties()
        hb.shape(self.hb, b, {"kern": True, "liga": False})
        x, out = 0.0, []
        for i, p in zip(b.glyph_infos, b.glyph_positions):
            out.append((self.names[i.codepoint], (x + p.x_offset) / self.em * size, i.cluster))
            x += p.x_advance + track * self.em
        return out, (x - track * self.em) / self.em * size

    def glyph(self, name, size, depth, bevel):
        k = (name, round(size, 4), round(depth, 4), round(bevel, 4))
        if k not in self._mesh:
            ps = self.polygons(name)
            if not ps:
                self._mesh[k] = None
            else:
                from shapely import affinity
                self._mesh[k] = extrude([affinity.scale(p, size, size, origin=(0, 0)) for p in ps], depth, bevel)
        return self._mesh[k]

    def solid(self, text, size=1.0, depth=0.2, bevel=0.03, track=0.0, center=True):
        """One mesh for a whole string. Baseline at y=0, centered on x."""
        g, w = self.layout(text, size, track)
        ms = [self.glyph(n, size, depth, bevel) for n, _, _ in g]
        return join([m.at(T(x - (w / 2 if center else 0))) for m, (_, x, _) in zip(ms, g) if m is not None])


@functools.lru_cache(None)
def font(name="Caprasimo-Regular.ttf"):
    return Font(name)


# ---------------------------------------------------------------- sculpted shapes

def sdf(fn, lo, hi, res=0.05, name=None):
    """Mesh the zero level of a signed distance function fn(P) with P of shape (n, 3). Cached on disk."""
    src = inspect.getsource(fn) + repr((lo, hi, res, [c.cell_contents for c in fn.__closure__ or () if isinstance(c.cell_contents, (int, float, str, tuple))]))
    f = CACHE / f"sdf_{hashlib.sha1(src.encode()).hexdigest()[:16]}.npz"
    if f.exists():
        z = np.load(f)
        return Mesh(z["v"], z["n"], z["f"], z["e"])
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / res).astype(int) + 1
    ax = [lo[k] + res * np.arange(n[k]) for k in range(3)]
    vol = np.empty(n, np.float32)
    for i, x in enumerate(ax[0]):
        Y, Z = np.meshgrid(ax[1], ax[2], indexing="ij")
        vol[i] = fn(np.stack([np.full(Y.size, x), Y.ravel(), Z.ravel()], 1)).reshape(Y.shape)
    v, faces, _, _ = measure.marching_cubes(vol, 0.0, spacing=(res,) * 3)
    v = v + lo
    h = res * 0.35
    g = np.stack([fn(v + h * d) - fn(v - h * d) for d in np.eye(3)], 1)
    nn = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
    k = res * 2.2  # convexity: how far the surface falls away along the normal's neighbors
    curv = (sum(fn(v + k * d) + fn(v - k * d) for d in np.eye(3)) - 6 * fn(v)) / (k * k)
    e = np.clip(curv * 0.16 - 0.25, 0, 1)
    fc = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    if (fc * nn[faces[:, 0]]).sum() < 0:
        faces = faces[:, ::-1]
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, v=v.astype("f4"), n=nn.astype("f4"), f=faces.astype("u4"), e=e.astype("f4"))
    return Mesh(v, nn, faces, e)


def _len(p):
    return np.sqrt((p * p).sum(-1))


def d_sphere(p, c, r):
    return _len(p - np.asarray(c, float)) - r


def d_ball(p, c, r):
    """Ellipsoid with radii r."""
    q = (p - np.asarray(c, float)) / np.asarray(r, float)
    k0, k1 = _len(q), _len(q / np.asarray(r, float))
    return k0 * (k0 - 1) / (k1 + 1e-9)


def d_rod(p, a, b, ra, rb=None):
    """Capsule from a to b, tapering from ra to rb."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    h = np.clip(((p - a) @ d) / (d @ d), 0, 1)
    return _len(p - a - h[:, None] * d) - (ra + (((ra if rb is None else rb) - ra) * h))


def d_box(p, c, half, r=0.0):
    q = np.abs(p - np.asarray(c, float)) - (np.asarray(half, float) - r)
    return _len(np.maximum(q, 0)) + np.minimum(q.max(-1), 0) - r


def blend(k, *ds):
    """Smooth union with radius k."""
    a = ds[0]
    for b in ds[1:]:
        h = np.maximum(k - np.abs(a - b), 0) / k
        a = np.minimum(a, b) - h * h * h * k / 6
    return a


def carve(k, a, *ds):
    """Smooth subtraction of every d from a."""
    for b in ds:
        a = -blend(k, -a, b)
    return a


def mirror(p):
    q = p.copy()
    q[:, 0] = np.abs(q[:, 0])
    return q


def puffy(text, size=4.0, fat=0.5, name="Caprasimo-Regular.ttf", res=0.05, crease=0.35):
    """Foil-balloon letters: outlines blown up into pillows with puckered seams. Baseline y=0, centered, one mesh per letter.

    Returns [(mesh centered on its own middle, x, y)]."""
    from scipy import ndimage
    from shapely import contains_xy
    f = font(name)
    g, w = f.layout(text, size)
    out = []
    for n, x, _ in g:
        ps = f.polygons(n)
        if not ps:
            continue
        key = CACHE / f"puffy_{hashlib.sha1(repr((name, n, size, fat, res, crease, 3)).encode()).hexdigest()[:16]}.npz"
        lo = np.min([p.bounds[:2] for p in ps], 0) * size
        hi = np.max([p.bounds[2:] for p in ps], 0) * size
        mid = (lo + hi) / 2
        if not key.exists():
            pad = 0.25
            X, Y = np.meshgrid(np.arange(lo[0] - pad, hi[0] + pad, res), np.arange(lo[1] - pad, hi[1] + pad, res), indexing="ij")
            inside = np.zeros(X.shape, bool)
            for p in ps:
                inside |= contains_xy(p, X / size, Y / size)
            d = ndimage.gaussian_filter(ndimage.distance_transform_edt(inside) * res, 1.2)
            gx, gy = np.gradient(ndimage.gaussian_filter(d, 3.0), res)
            r = max(0.25, float(d.max()))
            around = np.arctan2(gy, gx)
            along_ = X * np.sin(around) - Y * np.cos(around)
            pucker = crease * 0.10 * np.sin(along_ * 13 + 2 * np.sin(along_ * 3.1)) * np.exp(-((d / (0.32 * r)) ** 2)) * r
            hgt = fat * 1.45 * np.sqrt(d * r) * (1 - 0.22 * d / r) + pucker * np.clip(d / 0.06, 0, 1)  # thin strokes stay round
            zs = np.arange(-fat * r * 1.6 - 2 * res, fat * r * 1.6 + 2 * res, res)
            vol = np.abs(zs)[None, None] - hgt[..., None]
            vol = np.where(inside[..., None], vol, np.maximum(vol, 0.5 * res))
            v, fc, _, _ = measure.marching_cubes(vol, 0.0, spacing=(res,) * 3)
            v = v + (X[0, 0], Y[0, 0], zs[0])
            hx, hy = np.gradient(hgt, res)
            i = [np.clip((v[:, 0] - X[0, 0]) / res, 0, X.shape[0] - 1), np.clip((v[:, 1] - Y[0, 0]) / res, 0, X.shape[1] - 1)]
            nx, ny = ndimage.map_coordinates(hx, i, order=1), ndimage.map_coordinates(hy, i, order=1)
            nn = np.stack([-nx, -ny, np.sign(v[:, 2])], 1)
            nn /= np.linalg.norm(nn, axis=1, keepdims=True)
            c = np.cross(v[fc[:, 1]] - v[fc[:, 0]], v[fc[:, 2]] - v[fc[:, 0]])
            if (c * nn[fc[:, 0]]).sum() < 0:
                fc = fc[:, ::-1]
            CACHE.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(key, v=(v - (*mid, 0)).astype("f4"), n=nn.astype("f4"), f=fc.astype("u4"))
        z = np.load(key)
        out.append((Mesh(z["v"], z["n"], z["f"]), x + mid[0] - w / 2, mid[1]))
    return out


# ---------------------------------------------------------------- crowds

def fur(mesh, count, length, r=0.012, seed=0, droop=0.25, jitter=0.35, seg=3, where=None):
    """Tapered hairs standing on a mesh, as one mesh."""
    g = np.random.default_rng(seed)
    a, b, c = (mesh.v[mesh.f[:, k]] for k in range(3))
    ar = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if where is not None:
        ar = ar * where((a + b + c) / 3)
    i = g.choice(len(ar), count, p=ar / ar.sum())
    u, v = g.random(count), g.random(count)
    s = u + v > 1
    u[s], v[s] = 1 - u[s], 1 - v[s]
    w = np.stack([1 - u - v, u, v], 1)
    p = (np.stack([a[i], b[i], c[i]], 1) * w[..., None]).sum(1)
    n = (np.stack([mesh.n[mesh.f[i, k]] for k in range(3)], 1) * w[..., None]).sum(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    d = n + jitter * g.normal(size=(count, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    L = length * g.uniform(0.6, 1.15, count)
    x = np.cross(d, g.normal(size=(count, 3)))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(d, x)
    V, N = [], []
    for k in range(seg + 1):
        t = k / seg
        q = p + d * (L * t)[:, None] + np.array([0, -1.0, 0]) * (droop * L * t * t)[:, None]
        rr = r * (1 - 0.85 * t)
        for j in range(3):
            o = x * math.cos(TAU * j / 3) + y * math.sin(TAU * j / 3)
            V.append(q + rr * o), N.append(o)
    V, N = np.stack(V, 1), np.stack(N, 1)
    f = []
    for k in range(seg):
        for j in range(3):
            q, m = k * 3 + j, k * 3 + (j + 1) % 3
            f += [(q, m, q + 3), (m, m + 3, q + 3)]
    F = (np.array(f)[None] + (np.arange(count) * V.shape[1])[:, None, None]).reshape(-1, 3)
    return Mesh(V, N, F, uv=np.repeat(np.stack([np.zeros(V.shape[1]), np.repeat(np.linspace(0, 1, seg + 1), 3)], 1)[None], count, 0))
