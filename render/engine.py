"""Drives the path tracer: meshes and instances in, 16-bit frames out."""
import math
from pathlib import Path

import numpy as np
import slangpy as spy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

INST = np.dtype([("r", "f4", (3, 4)), ("ids", "u4", 4), ("tint", "f4", 4), ("xtra", "f4", 4)])
TLASI = np.dtype([("xf", "f4", (3, 4)), ("id_mask", "u4"), ("sbt", "u4"), ("blas", "u8")])
LIGHT = np.dtype([("p", "f4", 4), ("u", "f4", 4), ("v", "f4", 4), ("n", "f4", 4), ("e", "f4", 4)])
CAM = np.dtype([("o", "f4", 4), ("x", "f4", 4), ("y", "f4", 4), ("z", "f4", 4), ("lens", "f4", 4)])
PARAMS = np.dtype([("ca", CAM), ("cb", CAM), ("sky", "f4", 4), ("ground", "f4", 4), ("fog", "f4", 4),
                   ("size", "u4", 4), ("cfg", "u4", 4), ("k", "f4", 4)])
FILM = np.dtype([("size", "u4", 4), ("a", "f4", 4), ("b", "f4", 4), ("gain", "f4", 4), ("lift", "f4", 4), ("nlm", "f4", 4)])
MAT = np.dtype([(n, "f4", 4) for n in ("base", "base2", "emit", "a", "b", "c", "d")])

RO = spy.BufferUsage.shader_resource
RW = RO | spy.BufferUsage.unordered_access
AS_IN = spy.BufferUsage.acceleration_structure_build_input


class Engine:
    def __init__(self):
        self.dev = spy.Device(
            type=spy.DeviceType.vulkan, enable_debug_layers=False,
            compiler_options={"include_paths": [HERE], "optimization": spy.SlangOptimizationLevel.high,
                              "floating_point_mode": spy.SlangFloatingPointMode.fast})
        d = self.dev
        self.trace = d.create_compute_pipeline(d.load_program("trace.slang", ["main"]))
        self.film = {n: d.create_compute_pipeline(d.load_program("film.slang", [n]))
                     for n in ("resolve", "spreadVariance", "denoise", "toTexture", "down", "up", "develop")}
        clamp = spy.TextureAddressingMode.clamp_to_edge
        self.linear = d.create_sampler(address_u=clamp, address_v=clamp, address_w=clamp)
        self.atlas = None
        self.size = None
        self.blas, self.cap = {}, 0
        self.tlas = self.scratch = None
        self.tlas_sizes = (0, 0)

    # ------------------------------------------------------------ buffers

    def _buf(self, data, usage=RO, struct=None):
        data = np.ascontiguousarray(data)
        raw = data.view(np.uint8).reshape(-1)
        return self.dev.create_buffer(size=max(16, raw.nbytes), struct_size=struct or 4, usage=usage | spy.BufferUsage.copy_destination, data=raw)

    def _resize(self, w, h):
        if self.size == (w, h):
            return
        self.size, n = (w, h), w * h
        mk = lambda s: self.dev.create_buffer(size=n * s, struct_size=s, usage=RW | spy.BufferUsage.copy_source | spy.BufferUsage.copy_destination)
        self.acc = [mk(16) for _ in range(4)]
        self.irr = {k: mk(16) for k in ("irrA", "irrB", "feat", "alb", "clean")}
        self.out = mk(8)
        self.mips, a, b = [], w // 2, h // 2
        for _ in range(8):
            if min(a, b) < 6:
                break
            self.mips.append(self.dev.create_texture(width=a, height=b, format=spy.Format.rgba16_float,
                                                     usage=spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access))
            a, b = a // 2, b // 2

    # ------------------------------------------------------------ geometry

    def load(self, meshes, mats, atlas=None):
        """Upload every mesh a shot uses and build its acceleration structures."""
        d = self.dev
        d.wait()
        self.blas.clear()
        # The Vulkan layer counts max(vertices, indices) / 3 triangles, so spare vertices would pull in the next mesh.
        lean = [m if len(m.v) <= 3 * len(m.f) else m.lean() for m in meshes]
        v0 = i0 = 0
        self.table = {}
        self.ball = {id(m): (*((m.lo + m.hi) / 2), *((m.hi - m.lo) / 2)) for m in meshes}  # middle and half size
        for m, k in zip(meshes, lean):
            self.table[id(m)] = (v0, i0, len(k.v), len(k.f))
            v0, i0 = v0 + len(k.v), i0 + 3 * len(k.f)
        pos = np.concatenate([k.v for k in lean]).astype(np.float32)
        att = np.zeros((v0, 2, 4), np.float32)
        att[:, 0, :3] = np.concatenate([k.n for k in lean])
        att[:, 0, 3] = np.concatenate([k.e for k in lean])
        att[:, 1, :2] = np.concatenate([k.uv for k in lean])
        idx = np.concatenate([k.f for k in lean]).astype(np.uint32)
        self.vpos = self._buf(pos, RO | AS_IN)
        self.vatt = self._buf(att, struct=16)
        self.index = self._buf(idx, RO | AS_IN)
        self.mats = self._buf(mats, struct=MAT.itemsize)
        img = atlas if atlas is not None else np.zeros((4, 4, 4), np.uint8)
        self.atlas = d.create_texture(width=img.shape[1], height=img.shape[0], format=spy.Format.rgba8_unorm_srgb,
                                      usage=spy.TextureUsage.shader_resource, data=img)
        descs, need, offs = [], 0, []
        for m in meshes:
            a, i, nv, nf = self.table[id(m)]
            b = spy.AccelerationStructureBuildDesc({
                "inputs": [spy.AccelerationStructureBuildInputTriangles({
                    "vertex_buffers": [spy.BufferOffsetPair(self.vpos, a * 12)], "vertex_format": spy.Format.rgb32_float,
                    "vertex_count": nv, "vertex_stride": 12, "index_buffer": spy.BufferOffsetPair(self.index, i * 4),
                    "index_format": spy.IndexFormat.uint32, "index_count": nf * 3,
                    "flags": spy.AccelerationStructureGeometryFlags.opaque})],
                "flags": spy.AccelerationStructureBuildFlags.prefer_fast_trace})
            s = d.get_acceleration_structure_sizes(b)
            descs.append((m, b, s))
            offs.append(need)
            need += (s.scratch_size + 255) & ~255
        _batch, _start = [], 0
        limit = 512 << 20
        scratch = d.create_buffer(size=min(max(need, 256), max(limit, max(s.scratch_size for _, _, s in descs) + 256)),
                                  usage=spy.BufferUsage.unordered_access)
        enc, used = d.create_command_encoder(), 0
        for m, b, s in descs:
            sz = (s.scratch_size + 255) & ~255
            if used + sz > scratch.size:
                d.submit_command_buffer(enc.finish())
                d.wait()
                enc, used = d.create_command_encoder(), 0
            a = d.create_acceleration_structure(size=s.acceleration_structure_size)
            enc.build_acceleration_structure(desc=b, dst=a, src=None, scratch_buffer=spy.BufferOffsetPair(scratch, used))
            self.blas[id(m)] = a
            used += sz
        d.submit_command_buffer(enc.finish())
        d.wait()
        ref = lambda a: int(np.frombuffer(spy.AccelerationStructureInstanceDesc({"acceleration_structure": a.handle}).to_numpy().tobytes(), "u8")[7])
        self.addr = {k: ref(a) for k, a in self.blas.items()}

    def _tlas(self, enc, inst):
        n = len(inst)
        if n > self.cap:
            self.cap = max(1024, int(n * 1.3))
            self.ibuf = self.dev.create_buffer(size=self.cap * 64, usage=AS_IN | spy.BufferUsage.copy_destination | RO)
        enc.upload_buffer_data(self.ibuf, 0, np.ascontiguousarray(inst).view(np.uint8).reshape(-1))
        b = spy.AccelerationStructureBuildDesc({
            "inputs": [spy.AccelerationStructureBuildInputInstances({"instance_buffer": spy.BufferOffsetPair(self.ibuf, 0), "instance_stride": 64, "instance_count": n})],
            "flags": spy.AccelerationStructureBuildFlags.prefer_fast_trace})
        s = self.dev.get_acceleration_structure_sizes(b)
        if s.acceleration_structure_size > self.tlas_sizes[0] or s.scratch_size > self.tlas_sizes[1]:
            self.dev.wait()
            self.tlas_sizes = (int(s.acceleration_structure_size * 1.3), int(s.scratch_size * 1.3))
            self.tlas = self.dev.create_acceleration_structure(size=self.tlas_sizes[0])
            self.scratch = self.dev.create_buffer(size=self.tlas_sizes[1], usage=spy.BufferUsage.unordered_access)
        enc.build_acceleration_structure(desc=b, dst=self.tlas, src=None, scratch_buffer=spy.BufferOffsetPair(self.scratch, 0))

    # ------------------------------------------------------------ drawing

    def expose(self, w, h, poses, spp, seed, bounces=5, clamp=10.0, time=0.0):
        """poses: one snapshot per shutter slice, each {inst, tlas, lights, cam_a, cam_b, sky, ground, fog}."""
        self._resize(w, h)
        d = self.dev
        enc = d.create_command_encoder()
        for b in self.acc:
            enc.clear_buffer(b)
        d.submit_command_buffer(enc.finish())
        per = max(1, min(spp // len(poses), int(8 * (1920 * 1080) / (w * h)) or 1))
        done = 0
        for si, p in enumerate(poses):
            todo = max(2, int(round(spp / len(poses))))
            ib, lb = self._buf(p["inst"], struct=INST.itemsize), self._buf(p["lights"] if len(p["lights"]) else np.zeros(1, LIGHT), struct=LIGHT.itemsize)
            enc = d.create_command_encoder()
            self._tlas(enc, p["tlas"])
            while todo > 0:
                n = min(per, todo)
                P = np.zeros(1, PARAMS)
                for k in ("ca", "cb"):
                    P[k] = p[k]
                P["sky"], P["ground"], P["fog"] = p["sky"], p["ground"], p["fog"]
                P["size"] = (w, h, done, n)
                P["cfg"] = (len(p["lights"]), bounces, seed, 0)
                P["k"] = (clamp, si / len(poses), (si + 1) / len(poses), time)
                with enc.begin_compute_pass() as cp:
                    c = spy.ShaderCursor(cp.bind_pipeline(self.trace))
                    c.PB, c.tlas = self._buf(P, struct=PARAMS.itemsize), self.tlas
                    c.vpos, c.vatt, c.index, c.insts, c.mats, c.lights = self.vpos, self.vatt, self.index, ib, self.mats, lb
                    c.atlas, c.atlasSampler = self.atlas, self.linear
                    c.accA, c.accB, c.accAlb, c.accNrm = self.acc
                    cp.dispatch([w, h, 1])
                d.submit_command_buffer(enc.finish())
                enc = d.create_command_encoder()
                done, todo = done + n, todo - n
        d.submit_command_buffer(enc.finish())

    def develop(self, look, seed=0):
        """Denoise and print the exposed frame. Returns height x width x 3, uint16."""
        w, h = self.size
        d, f = self.dev, np.zeros(1, FILM)
        f["size"] = (w, h, seed, max(1, round(h / 1080 * 1.15)))
        f["a"] = (2.0 ** look["ev"], look["denoise"], look["bloom"], look["halation"])
        f["b"] = (look["contrast"], look["saturation"], look["vignette"], look["grain"])
        f["gain"] = (*look["gain"], look["fade"])
        f["lift"] = (*look["lift"], look["fringe"] * h / 1080)
        f["nlm"] = (max(3, round(6 * h / 1080)), 0, 0, 0)
        fb = self._buf(f, struct=FILM.itemsize)
        enc = d.create_command_encoder()

        def run(name, size, **kw):
            with enc.begin_compute_pass() as cp:
                c = spy.ShaderCursor(cp.bind_pipeline(self.film[name]))
                for k, v in kw.items():
                    c[k] = v
                cp.dispatch([size[0], size[1], 1])
        A = dict(zip(("accA", "accB", "accAlb", "accNrm"), self.acc))
        I = self.irr
        run("resolve", (w, h), FB=fb, **A, irrA=I["irrA"], irrB=I["irrB"], feat=I["feat"], alb=I["alb"])
        run("spreadVariance", (w, h), FB=fb, irrA=I["irrA"], irrB=I["irrB"])
        run("denoise", (w, h), FB=fb, irrA=I["irrA"], irrB=I["irrB"], feat=I["feat"], alb=I["alb"], clean=I["clean"])
        m = self.mips
        run("toTexture", (m[0].width, m[0].height), FB=fb, clean=I["clean"], dst=m[0])
        for a, b in zip(m, m[1:]):
            run("down", (b.width, b.height), src=a, dst=b, linearClamp=self.linear)
        for a, b in zip(m[::-1], m[::-1][1:]):
            run("up", (b.width, b.height), src=a, dst=b, linearClamp=self.linear)
        run("develop", (w, h), FB=fb, clean=I["clean"], src=m[0], linearClamp=self.linear, outRgb=self.out)
        d.submit_command_buffer(enc.finish())
        px = self.out.to_numpy().view(np.uint16).reshape(h, w, 4)
        return px[..., :3]


def camera(pos, target, fov=30.0, roll=0.0, focus=None, aperture=0.0, up=(0, 1, 0)):
    """fov is vertical, in degrees. focus is a point or a distance; it defaults to the target."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = target - pos
    dist = np.linalg.norm(z)
    z /= dist
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, z)
    a = math.radians(roll)
    x, y = x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a)
    f = dist if focus is None else (float(focus) if np.isscalar(focus) else float(np.dot(np.asarray(focus, float) - pos, z)))
    c = np.zeros(1, CAM)
    c["o"][0, :3], c["x"][0, :3], c["y"][0, :3], c["z"][0, :3] = pos, x, y, z
    c["x"][0, 3] = math.tan(math.radians(fov) / 2)
    c["lens"][0] = (aperture, max(0.01, f), 0, 0)
    return c[0]
