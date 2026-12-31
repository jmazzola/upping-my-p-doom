// Path tracer. One compute dispatch adds `spp` samples per pixel to the accumulation buffers.
// Units are centimeters: a calendar door is about 16 by 9.

struct Inst
{
    float4 r0, r1, r2; // object to world, rows
    uint4 ids;         // first vertex, first index, material, light + 1
    float4 tint;       // rgb multiplies the base color, a multiplies emission
    float4 xtra;       // x seed, y grain scale, zw atlas offset
};
struct Mat
{
    float4 base;  // rgb, roughness
    float4 base2; // rgb, metallic
    float4 emit;  // rgb, 1 = only the camera and mirrors see it
    float4 a;     // specular, coat, coat roughness, sheen
    float4 b;     // transmission, 1 = thin shell, wrap, translucency
    float4 c;     // bump, texture scale, texture kind, wear
    float4 d;     // texture parameters
};
struct Light
{
    float4 p; // position, radius
    float4 u; // half axis, kind: 0 sphere, 1 rectangle
    float4 v; // half axis, spot outer cosine (-1 = no spot)
    float4 n; // axis, spot inner cosine
    float4 e; // radiance, luminance
};
struct Cam
{
    float4 o, x, y, z; // position; right, up and forward (w: tan half fov, aspect, unused)
    float4 lens;       // aperture radius, focus distance, blade rotation, unused
};
struct Params
{
    Cam ca, cb; // shutter open and close
    float4 sky, ground; // environment radiance, sky.w = horizon softness
    float4 fog;         // rgb scattering per cm, w = anisotropy
    uint4 size;         // width, height, sample base, samples in this dispatch
    uint4 cfg;          // lights, max bounces, seed, unused
    float4 k;           // indirect clamp, shutter slice start, shutter slice end, texture time
};

RaytracingAccelerationStructure tlas;
StructuredBuffer<float> vpos;
StructuredBuffer<float4> vatt; // normal + edge, uv
StructuredBuffer<uint> index;
StructuredBuffer<Inst> insts;
StructuredBuffer<Mat> mats;
StructuredBuffer<Light> lights;
Texture2D<float4> atlas;
SamplerState atlasSampler;
StructuredBuffer<Params> PB;
static Params P;
RWStructuredBuffer<float4> accA, accB, accAlb, accNrm;

static const float PI = 3.14159265358979;

// ---------------------------------------------------------------- random numbers
// Sobol points with hash-based Owen scrambling (Burley 2020), padded in pairs.

uint hash1(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
uint hash2(uint a, uint b) { return hash1(a ^ (b * 0x9e3779b9u + 0x7f4a7c15u + (a << 6) + (a >> 2))); }
uint owen(uint x, uint seed)
{
    x = reversebits(x);
    x += seed; x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u;
    return reversebits(x);
}
uint sobol1(uint i) { uint r = 0; for (uint v = 1u << 31; i != 0; i >>= 1, v ^= v >> 1) if ((i & 1) != 0) r ^= v; return r; }
struct Rng
{
    uint seed, idx, dim;
    [mutating] float2 next2()
    {
        uint s = hash2(seed, dim++);
        uint i = owen(idx, s);
        uint2 u = uint2(owen(reversebits(i), hash2(s, 1)), owen(sobol1(i), hash2(s, 2)));
        return min(float2(u) * 2.3283064365386963e-10, 0.99999994);
    }
    [mutating] float next() { return next2().x; }
};

// ---------------------------------------------------------------- noise

uint3 pcg3(uint3 v)
{
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
float3 rnd3(int3 p) { return float3(pcg3(uint3(p))) * 2.3283064365386963e-10; }
float vnoise(float3 p)
{
    int3 i = int3(floor(p)); float3 f = p - floor(p);
    f = f * f * f * (f * (f * 6 - 15) + 10);
    float n000 = rnd3(i).x, n100 = rnd3(i + int3(1, 0, 0)).x, n010 = rnd3(i + int3(0, 1, 0)).x, n110 = rnd3(i + int3(1, 1, 0)).x;
    float n001 = rnd3(i + int3(0, 0, 1)).x, n101 = rnd3(i + int3(1, 0, 1)).x, n011 = rnd3(i + int3(0, 1, 1)).x, n111 = rnd3(i + int3(1, 1, 1)).x;
    return lerp(lerp(lerp(n000, n100, f.x), lerp(n010, n110, f.x), f.y), lerp(lerp(n001, n101, f.x), lerp(n011, n111, f.x), f.y), f.z);
}
float fbm(float3 p, int o) { float s = 0, a = 0.5, w = 0; for (int i = 0; i < o; i++) { s += a * vnoise(p); w += a; p = p * 2.03 + 17.1; a *= 0.5; } return s / w; }
// distance to the nearest random point, and that cell's id
float2 cells(float3 p)
{
    int3 i = int3(floor(p)); float best = 9, id = 0;
    for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++)
    {
        int3 c = i + int3(x, y, z); float3 r = rnd3(c);
        float d = length(float3(c) + r - p);
        if (d < best) { best = d; id = r.x; }
    }
    return float2(best, id);
}

// ---------------------------------------------------------------- surfaces

struct Surf
{
    float3 p, ng, n;
    float3 diff, f0, emit, tint;
    float rough, metal, coat, coatR, sheen, trans, wrap, transl;
    bool thin, camOnly;
};

float3 axisSwap(float3 p, float axis) { return axis < 0.5 ? p.yzx : (axis < 1.5 ? p.zxy : p); } // grain runs along .z afterward

// Height field for bump mapping, in the same units as the color textures below.
float height(uint kind, float3 q, float2 uv, float4 d, float edge)
{
    switch (kind)
    {
    case 1: { float3 g = axisSwap(q, d.x); return 0.7 * fbm(g * float3(9, 9, 0.9), 3) + 0.3 * vnoise(q * 1.3); }            // brushed paint
    case 2: { float3 g = axisSwap(q, d.x); return 0.6 * fbm(g * float3(26, 26, 0.8), 3) + 0.4 * vnoise(g * float3(5, 5, .3)); } // raw wood
    case 3: return fbm(q * float3(22, 22, 22), 3);                                                                     // paper
    case 4: return 0.6 * vnoise(q * 34) + 0.4 * vnoise(q * 11);                                                        // felt
    case 5: { float3 g = axisSwap(q, d.x); return vnoise(g * float3(70, 70, 0.7)); }                                   // brushed metal
    case 6: return fbm(q * 3.1, 5);                                                                                    // plaster, clay
    case 7: return 0.75 * fbm(q * 2.2, 5) + 0.25 * vnoise(q * 30);                                                     // snow
    case 8: { float2 c = cells(q * 5.5); return smoothstep(0.12, 0.42, c.x) * 0.5 + 0.5 * fbm(q * 7, 4); }             // gingerbread
    case 9: { float2 w = q.xy * 9; float a = sin(w.x * PI) * sin(w.y * PI); return 0.5 + 0.5 * a * ((int(floor(w.x)) + int(floor(w.y))) % 2 == 0 ? 1 : -1); } // weave
    case 14: return vnoise(q * 3) * 0.3;
    default: return vnoise(q * 2.0);
    }
}

Surf shade(Inst I, Mat M, float3 pw, float3 po, float3 no, float3 ngw, float2 uv, float edge, float3 wo, bool fine)
{
    Surf s;
    s.p = pw; s.ng = ngw;
    float3x3 m = float3x3(I.r0.xyz, I.r1.xyz, I.r2.xyz);
    float3 cx = float3(m[0][0], m[1][0], m[2][0]), cy = float3(m[0][1], m[1][1], m[2][1]), cz = float3(m[0][2], m[1][2], m[2][2]);
    float3x3 cof = float3x3(cross(cy, cz), cross(cz, cx), cross(cx, cy)); // rows are the cofactor columns
    float grain = I.xtra.y;
    float3 q = po * grain * M.c.y + frac(I.xtra.x * float3(1.0, 7.31, 13.7)) * 40.0;
    uint kind = uint(M.c.z + 0.5);
    float3 base = M.base.rgb, base2 = M.base2.rgb;
    float rough = M.base.a, metal = M.base2.a, wear = M.c.w;
    float coat = M.a.y;
    float3 emit = M.emit.rgb;
    float3 nObj = no;

    if (!fine) // light that has already bounced once only needs the average color
    {
        if (kind == 2) { base = lerp(base, base2, 0.3); kind = 0; }
        else if (kind == 8) { base = lerp(base, base2, 0.35); kind = 0; }
        else if (kind == 5 || kind == 6) { base = lerp(base, base2, 0.15 + 0.1 * wear); kind = 0; }
        else if (kind != 10 && kind != 11 && kind != 12) { base *= kind == 1 ? 1.0 : 0.95; kind = 0; }
    }
    else if (M.c.x > 0 && kind != 0)
    {
        const float e = 0.012;
        float h0 = height(kind, q, uv, M.d, edge);
        float3 g = float3(height(kind, q + float3(e, 0, 0), uv, M.d, edge), height(kind, q + float3(0, e, 0), uv, M.d, edge), height(kind, q + float3(0, 0, e), uv, M.d, edge)) - h0;
        g = g / e * M.c.x;
        nObj = normalize(no - (g - no * dot(g, no)));
    }

    float3 col = base;
    switch (kind)
    {
    case 1:
    {
        float3 g = axisSwap(q, M.d.x);
        float strokes = fbm(g * float3(7, 7, 0.6), 3), patch = fbm(q * 0.55, 3);
        col = base * (0.86 + 0.2 * strokes + 0.12 * patch);
        float chip = smoothstep(0.60, 0.68, edge * 0.62 + 0.55 * fbm(q * 1.9, 4) * (0.45 + edge));
        float speck = smoothstep(0.80, 0.84, fbm(q * 4.3 + 9, 3));
        float w = saturate((chip + 0.6 * speck * edge) * wear);
        float3 wood = base2 * (0.75 + 0.5 * vnoise(g * float3(20, 20, 0.8)));
        col = lerp(col, wood, w);
        rough = lerp(rough * (0.85 + 0.3 * strokes), 0.72, w);
        coat *= 1 - w; metal *= 1 - w;
        break;
    }
    case 2:
    {
        float3 g = axisSwap(q, M.d.x);
        float2 c = g.xy + 2.4 * float2(vnoise(g * float3(.5, .5, .12)), vnoise(g * float3(.5, .5, .12) + 9)) + float2(M.d.y, M.d.z);
        float r = length(c) * 3.4 + 0.5 * vnoise(g * float3(3, 3, 0.4));
        float ring = frac(r); ring = smoothstep(0.0, 0.75, ring) * (1 - smoothstep(0.86, 1.0, ring));
        float fib = fbm(g * float3(24, 24, 0.7), 3);
        float pore = smoothstep(0.66, 0.8, vnoise(g * float3(46, 46, 1.6)));
        col = lerp(base, base2, saturate(0.42 * ring + 0.9 * (fib - 0.42) + 0.35 * pore));
        col *= 0.92 + 0.16 * vnoise(q * 0.4);
        rough = saturate(rough * (0.85 + 0.35 * fib));
        break;
    }
    case 3: col = base * (0.93 + 0.11 * fbm(q * 14, 3)); break;
    case 4: col = base * (0.72 + 0.45 * fbm(q * 16, 3)); break;
    case 5:
    {
        float3 g = axisSwap(q, M.d.x);
        rough = saturate(rough * (0.7 + 0.6 * vnoise(g * float3(50, 50, 0.6))) + 0.16 * smoothstep(0.5, 0.75, fbm(q * 0.9, 4)));
        col = lerp(base, base2, saturate(wear * smoothstep(0.55, 0.8, fbm(q * 1.4 + 4, 4) + 0.12 * (1 - edge))));
        break;
    }
    case 6: col = lerp(base, base2, saturate(1.5 * (fbm(q * 1.2, 5) - 0.35))); break;
    case 7:
    {
        float2 c = cells(q * 13.0); // a few grains catch the light
        if (c.y > 0.93 && c.x < 0.34) { float3 r = rnd3(int3(int(c.y * 1e6), 3, 5)) * 2 - 1; nObj = normalize(nObj + 0.9 * r); rough = 0.12; metal = 0.0; coat = 1; }
        col = base * (0.94 + 0.08 * vnoise(q * 1.5));
        break;
    }
    case 8: { col = lerp(base, base2, saturate(0.55 * edge + 0.9 * (fbm(q * 2.1, 4) - 0.4))); break; }
    case 9: col = base * (0.8 + 0.3 * vnoise(q * 9)); break;
    case 10: { float t = frac(uv.x * M.d.x + uv.y * M.d.y + M.d.z); col = smoothstep(0, 0.02, t) * smoothstep(M.d.w + 0.02, M.d.w, t) > 0.5 ? base2 : base; break; } // stripes
    case 11: { int2 t = int2(floor(uv * M.d.xy)); col = ((t.x + t.y) & 1) == 0 ? base : base2; break; } // checks
    case 12: // printed: atlas over the base color, d = atlas rectangle
    {
        float4 t = atlas.SampleLevel(atlasSampler, M.d.xy + (uv + I.xtra.zw) * M.d.zw, 0);
        col = lerp(base * (fine ? 0.95 + 0.08 * fbm(q * 14, 3) : 1.0), t.rgb, t.a);
        emit *= t.rgb * t.a;
        break;
    }
    case 13: { float2 c = cells(q * 2.6); float3 r = rnd3(int3(int(c.y * 1e6), 1, 2)); col = c.x < 0.36 ? lerp(base2, r, 0.35) : base; break; } // terrazzo
    case 14: { float2 c = cells(q * 11.0); float3 r = rnd3(int3(int(c.y * 1e6), 8, 1)) * 2 - 1; nObj = normalize(nObj + M.d.x * r); col = base * (0.75 + 0.5 * c.y); break; } // glitter
    default: break;
    }
    col *= I.tint.rgb;

    float3 n = normalize(mul(nObj, cof));
    if (dot(ngw, wo) < 0) s.ng = -ngw;
    if (dot(n, s.ng) < 0) n = -n;
    float nv = dot(n, wo); // keep the shading normal visible, or grazing bumps turn black
    if (nv < 0.02) n = normalize(n + wo * (0.02 - nv));
    s.n = n;
    float f = 0.08 * M.a.x;
    s.f0 = lerp(float3(f), col, metal);
    s.diff = col * (1 - metal);
    s.rough = clamp(rough, 0.03, 1); s.metal = metal;
    s.coat = coat; s.coatR = max(0.02, M.a.z); s.sheen = M.a.w;
    s.trans = M.b.x; s.thin = M.b.y > 0.5; s.wrap = M.b.z; s.transl = M.b.w;
    s.emit = emit * I.tint.a; s.camOnly = M.emit.a > 0.5; s.tint = col;
    return s;
}

// ---------------------------------------------------------------- reflectance

float lum(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
float3 schlick(float3 f0, float c) { float x = saturate(1 - c); float x2 = x * x; return f0 + (1 - f0) * (x2 * x2 * x); }
float ggxD(float nh, float a) { float a2 = a * a, d = nh * nh * (a2 - 1) + 1; return a2 / (PI * d * d); }
float ggxG1(float c, float a) { float a2 = a * a; return 2 * c / (c + sqrt(a2 + (1 - a2) * c * c)); }
void frame(float3 n, out float3 t, out float3 b)
{
    float s = n.z >= 0 ? 1.0 : -1.0, a = -1 / (s + n.z), c = n.x * n.y * a;
    t = float3(1 + s * n.x * n.x * a, s * c, -s * n.x); b = float3(c, s + n.y * n.y * a, -n.y);
}
float3 toWorld(float3 v, float3 n) { float3 t, b; frame(n, t, b); return v.x * t + v.y * b + v.z * n; }

struct Lobes { float coat, spec, diff, back; };
Lobes lobes(Surf s, float nv)
{
    Lobes l;
    float Fc = s.coat * schlick(float3(0.04), nv).x;
    l.coat = Fc;
    l.spec = lum(schlick(s.f0, nv)) * (1 - Fc);
    float d = lum(s.diff) * (1 - Fc) + 1e-4;
    l.diff = d * (1 - s.transl); l.back = d * s.transl;
    float t = l.coat + l.spec + l.diff + l.back;
    l.coat /= t; l.spec /= t; l.diff /= t; l.back /= t;
    return l;
}
// returns f * cos, and the pdf of sample() picking wi
float3 evalBsdf(Surf s, float3 wo, float3 wi, Lobes l, out float pdf)
{
    float nl = dot(s.n, wi), nv = max(1e-3, dot(s.n, wo));
    pdf = 0;
    if (dot(s.ng, wi) * dot(s.ng, wo) <= 0 || nl <= 0)
    {
        if (s.transl <= 0 || nl >= 0) return 0;
        pdf = l.back * -nl / PI;
        return s.transl * s.diff * -nl / PI;
    }
    float3 h = normalize(wi + wo);
    float nh = saturate(dot(s.n, h)), vh = saturate(dot(wo, h));
    float Fc = s.coat * schlick(float3(0.04), vh).x;
    float3 r = 0;
    if (s.coat > 0)
    {
        float a = s.coatR * s.coatR, D = ggxD(nh, a), G = ggxG1(nl, a) * ggxG1(nv, a);
        r += Fc * D * G / (4 * nv);
        pdf += l.coat * D * ggxG1(nv, a) / (4 * nv);
    }
    float a = max(0.0012, s.rough * s.rough), D = ggxD(nh, a), G = ggxG1(nl, a) * ggxG1(nv, a);
    float3 F = schlick(s.f0, vh);
    r += (1 - Fc) * F * D * G / (4 * nv);
    pdf += l.spec * D * ggxG1(nv, a) / (4 * nv);
    float w = s.wrap, cw = saturate((nl + w) / (1 + w)) / (1 + w);
    float fuzz = s.sheen * pow(1 - nv, 2.5) + s.sheen * pow(1 - nl, 2.5) * 0.5;
    r += (1 - Fc) * (1 - F) * (1 - s.transl) * s.diff * (1 + 1.6 * fuzz) * cw / PI;
    pdf += l.diff * nl / PI;
    return r;
}
float3 sampleVndf(float3 v, float a, float2 u)
{
    float3 vh = normalize(float3(a * v.xy, v.z));
    float phi = 2 * PI * u.x, z = (1 - u.y) * (1 + vh.z) - vh.z, st = sqrt(saturate(1 - z * z));
    float3 h = float3(st * cos(phi), st * sin(phi), z) + vh;
    return normalize(float3(a * h.xy, max(1e-6, h.z)));
}
float3 sampleBsdf(Surf s, float3 wo, Lobes l, float pick, float2 u)
{
    if (pick < l.coat + l.spec)
    {
        float a = pick < l.coat ? s.coatR * s.coatR : max(0.0012, s.rough * s.rough);
        float3 t, b; frame(s.n, t, b);
        float3 v = float3(dot(wo, t), dot(wo, b), max(1e-3, dot(wo, s.n)));
        float3 h = sampleVndf(v, a, u);
        return reflect(-wo, h.x * t + h.y * b + h.z * s.n);
    }
    float r = sqrt(u.x), p = 2 * PI * u.y;
    float3 d = float3(r * cos(p), r * sin(p), sqrt(saturate(1 - u.x)));
    if (pick >= 1 - l.back) d.z = -d.z;
    return toWorld(d, s.n);
}

// ---------------------------------------------------------------- lights

float spot(Light L, float3 toLight) { return L.v.w <= -1 ? 1 : smoothstep(L.v.w, L.n.w, dot(-toLight, L.n.xyz)); }
float lightWeight(Light L, float3 p, float3 n, bool both)
{
    float3 d = L.p.xyz - p; float d2 = max(1e-4, dot(d, d)), dist = sqrt(d2); d /= dist;
    if (L.u.w < 0.5)
    {
        float r = L.p.w, c = dot(n, d); c = both ? abs(c) : c;
        return L.e.w * PI * r * r / max(d2, r * r) * (0.03 + saturate(c + r / dist)) * (0.02 + spot(L, d));
    }
    float ext = length(L.u.xyz) + length(L.v.xyz), c = dot(n, d); c = both ? abs(c) : c;
    float side = saturate(dot(-d, L.n.xyz) + ext / dist);
    return L.e.w * 4 * length(cross(L.u.xyz, L.v.xyz)) / max(d2, 0.25 * ext * ext) * (0.03 + saturate(c + ext / dist)) * side;
}
int pickLight(float3 p, float3 n, bool both, float u, out float W, out float w)
{
    W = 0; w = 0; int k = -1;
    for (uint i = 0; i < P.cfg.x; i++)
    {
        float wi = lightWeight(lights[i], p, n, both); W += wi;
        if (wi > 0) { float t = wi / W; if (u < t) { k = int(i); w = wi; u = u / t; } else u = (u - t) / max(1e-7, 1 - t); }
    }
    return k;
}
bool sampleLight(Light L, float3 p, float2 u, out float3 wi, out float dist, out float3 Le, out float pdf)
{
    wi = 0; dist = 0; Le = 0; pdf = 0;
    if (L.u.w < 0.5)
    {
        float3 c = L.p.xyz - p; float d2 = dot(c, c), r2 = L.p.w * L.p.w;
        if (d2 <= r2 * 1.0001) return false;
        float s2 = r2 / d2, cm = sqrt(1 - s2), om = s2 / (1 + cm);
        float ct = 1 - u.x * om, st = sqrt(saturate(1 - ct * ct)), ph = 2 * PI * u.y;
        wi = toWorld(float3(st * cos(ph), st * sin(ph), ct), c / sqrt(d2));
        float b = dot(c, wi); dist = b - sqrt(max(0, b * b - d2 + r2));
        pdf = 1 / (2 * PI * om); Le = L.e.rgb * spot(L, wi);
        return true;
    }
    float3 x = L.p.xyz + L.u.xyz * (2 * u.x - 1) + L.v.xyz * (2 * u.y - 1), d = x - p;
    float d2 = dot(d, d); dist = sqrt(d2); wi = d / dist;
    float cl = dot(-wi, L.n.xyz); if (cl <= 1e-4) return false;
    pdf = d2 / (cl * 4 * length(cross(L.u.xyz, L.v.xyz))); Le = L.e.rgb;
    return true;
}
float lightPdf(Light L, float3 p, float3 wi, float dist)
{
    if (L.u.w < 0.5) { float3 c = L.p.xyz - p; float d2 = dot(c, c), s2 = min(0.9999, L.p.w * L.p.w / d2); return (1 + sqrt(1 - s2)) / (2 * PI * s2); }
    float cl = dot(-wi, L.n.xyz); return cl <= 1e-4 ? 0 : dist * dist / (cl * 4 * length(cross(L.u.xyz, L.v.xyz)));
}

// ---------------------------------------------------------------- rays

float3 offset(float3 p, float3 n) { return p + n * max(2e-4, 3e-6 * max(abs(p.x), max(abs(p.y), abs(p.z)))); }
bool visible(float3 p, float3 d, float t)
{
    RayDesc r; r.Origin = p; r.Direction = d; r.TMin = 0; r.TMax = t * 0.9995;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 4, r); q.Proceed();
    return q.CommittedStatus() == COMMITTED_NOTHING;
}
float3 environment(float3 d) { return lerp(P.ground.rgb, P.sky.rgb, smoothstep(-P.sky.w, P.sky.w, d.y)); }

float3 fogLight(float3 o, float3 d, float tmax, inout Rng g)
{
    float3 sig = P.fog.rgb; float ext = max(sig.x, max(sig.y, sig.z));
    if (ext <= 0) return 0;
    tmax = min(tmax, 400);
    float W, w; float2 u = g.next2();
    int k = pickLight(o + d * min(tmax, 12) * 0.5, -d, true, u.x, W, w);
    if (k < 0) return 0;
    Light L = lights[k];
    float delta = dot(L.p.xyz - o, d), D = max(0.05, length(o + delta * d - L.p.xyz));
    float ta = atan2(-delta, D), tb = atan2(tmax - delta, D), tt = D * tan(lerp(ta, tb, u.y));
    float t = clamp(delta + tt, 0, tmax), pt = D / ((tb - ta) * (D * D + tt * tt));
    float3 x = o + d * t, wi, Le; float dist, pdf;
    if (!sampleLight(L, x, g.next2(), wi, dist, Le, pdf) || !visible(x, wi, dist)) return 0;
    float a = P.fog.w, c = dot(d, wi), ph = (1 - a * a) / (4 * PI * pow(max(1e-3, 1 + a * a - 2 * a * c), 1.5));
    return min(sig * ph * Le * exp(-ext * (t + dist * 0.5)) / (pdf * pt * w / W), 6);
}

struct First { float3 alb, nrm; float depth; bool set; };

float3 tracePath(float3 o, float3 d, inout Rng g, out First aov)
{
    aov.alb = 0; aov.nrm = 0; aov.depth = 0; aov.set = false;
    float3 L = 0, T = 1, pPrev = 0, nPrev = 0, absorb = 0;
    float pdfPrev = 0, WPrev = 1, traveled = 0;
    bool spec = true, viaDelta = false, bothPrev = false, inside = false;
    uint mask = 1, solid = 0;
    for (uint b = 0; b < P.cfg.y + 8; b++)
    {
        RayDesc r; r.Origin = o; r.Direction = d; r.TMin = 0; r.TMax = 1e5;
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(tlas, RAY_FLAG_NONE, mask, r); q.Proceed();
        bool hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
        float t = hit ? q.CommittedRayT() : 1e4;
        if (b == 0 && any(P.fog.rgb > 0)) { L += fogLight(o, d, t, g); T *= exp(-max(P.fog.r, max(P.fog.g, P.fog.b)) * min(t, 400)); }
        traveled += t;
        if (!hit)
        {
            float3 e = T * environment(d); L += spec ? e : min(e, P.k.x);
            if (!aov.set) { aov.alb = 1; aov.depth = traveled; aov.set = true; }
            break;
        }
        Inst I = insts[q.CommittedInstanceID()];
        if (inside) T *= exp(-absorb * t);
        if (I.ids.w > 0)
        {
            Light Li = lights[I.ids.w - 1];
            float3 Le = Li.e.rgb * (Li.u.w < 0.5 ? spot(Li, d) : (dot(-d, Li.n.xyz) > 0 ? 1 : 0));
            if (spec) L += T * Le;
            else if (!viaDelta)
            {
                float pl = lightPdf(Li, pPrev, d, t) * lightWeight(Li, pPrev, nPrev, bothPrev) / WPrev;
                L += min(T * Le * pdfPrev * pdfPrev / (pdfPrev * pdfPrev + pl * pl), P.k.x);
            }
            if (!aov.set) { aov.alb = 1; aov.nrm = -d; aov.depth = traveled; aov.set = true; }
            break;
        }
        uint prim = q.CommittedPrimitiveIndex(); float2 bc = q.CommittedTriangleBarycentrics();
        uint i0 = index[I.ids.y + prim * 3] + I.ids.x, i1 = index[I.ids.y + prim * 3 + 1] + I.ids.x, i2 = index[I.ids.y + prim * 3 + 2] + I.ids.x;
        float3 a0 = float3(vpos[i0 * 3], vpos[i0 * 3 + 1], vpos[i0 * 3 + 2]), a1 = float3(vpos[i1 * 3], vpos[i1 * 3 + 1], vpos[i1 * 3 + 2]), a2 = float3(vpos[i2 * 3], vpos[i2 * 3 + 1], vpos[i2 * 3 + 2]);
        float3 w3 = float3(1 - bc.x - bc.y, bc.x, bc.y);
        float3 po = a0 * w3.x + a1 * w3.y + a2 * w3.z;
        float4 A0 = vatt[i0 * 2], A1 = vatt[i1 * 2], A2 = vatt[i2 * 2];
        float4 ne = A0 * w3.x + A1 * w3.y + A2 * w3.z;
        float2 uv = vatt[i0 * 2 + 1].xy * w3.x + vatt[i1 * 2 + 1].xy * w3.y + vatt[i2 * 2 + 1].xy * w3.z;
        float3 pw = float3(dot(I.r0, float4(po, 1)), dot(I.r1, float4(po, 1)), dot(I.r2, float4(po, 1)));
        float3 e1 = a1 - a0, e2 = a2 - a0;
        float3 E1 = float3(dot(I.r0.xyz, e1), dot(I.r1.xyz, e1), dot(I.r2.xyz, e1)), E2 = float3(dot(I.r0.xyz, e2), dot(I.r1.xyz, e2), dot(I.r2.xyz, e2));
        float3 ngw = normalize(cross(E1, E2));
        float3 no = normalize(ne.xyz);
        // mirrored instances flip the winding; trust the stored normals
        float3 nw = float3(dot(I.r0.xyz, no), dot(I.r1.xyz, no), dot(I.r2.xyz, no));
        if (dot(ngw, nw) < 0) ngw = -ngw;
        bool front = dot(ngw, d) < 0;
        float3 wo = -d;
        Mat M = mats[I.ids.z];
        Surf s = shade(I, M, pw, po, no, ngw, uv, ne.w, wo, spec);

        if (any(s.emit > 0) && (spec || !s.camOnly)) L += spec ? T * s.emit : min(T * s.emit, P.k.x);

        if (s.trans > 0 && g.next() < s.trans)
        {
            float ior = 1.5, c = abs(dot(s.n, wo));
            float u = g.next();
            if (!aov.set && b > 5) { aov.alb = 1; aov.nrm = s.n; aov.depth = traveled; aov.set = true; }
            if (s.thin)
            {
                float F = 0.04 + 0.96 * pow(1 - c, 5); F = 2 * F / (1 + F);
                float pr = clamp(F, 0.08, 0.92);
                if (u < pr) { T *= F / pr; d = reflect(d, s.n); o = offset(pw, s.ng); mask = 2; if (!spec) viaDelta = true; }
                else { T *= s.tint * (1 - F) / (1 - pr); o = offset(pw, -s.ng); } // straight through, light sampling already saw this
                continue;
            }
            float eta = front ? 1 / ior : ior, k = 1 - eta * eta * (1 - c * c);
            float F = 1;
            if (k > 0) { float ct = sqrt(k), n1 = front ? 1 : ior, n2 = front ? ior : 1; float rs = (n1 * c - n2 * ct) / (n1 * c + n2 * ct), rp = (n1 * ct - n2 * c) / (n1 * ct + n2 * c); F = 0.5 * (rs * rs + rp * rp); }
            mask = 2; if (!spec) viaDelta = true;
            if (u < F) { d = reflect(d, s.n); o = offset(pw, s.ng); }
            else { d = normalize(refract(d, s.n, eta)); o = offset(pw, -s.ng); inside = front; absorb = -log(max(s.tint, 1e-3)) * M.d.x; }
            continue;
        }
        if (!aov.set) { aov.alb = max(s.diff + s.f0 * (s.metal > 0.5 ? 1 : 0), 0.02); aov.nrm = s.n; aov.depth = traveled; aov.set = true; }

        float nv = max(1e-3, dot(s.n, wo));
        Lobes lb = lobes(s, nv);
        bool both = s.transl > 0;
        float3 pf = offset(pw, s.ng), pb = offset(pw, -s.ng);
        float2 u0 = g.next2(), u1 = g.next2(), u2 = g.next2();
        float W, w; int k = pickLight(pw, s.n, both, u0.x, W, w);
        if (k >= 0)
        {
            float3 wi, Le; float dist, pl;
            if (sampleLight(lights[k], pw, u1, wi, dist, Le, pl) && any(Le > 0))
            {
                float pb0; float3 f = evalBsdf(s, wo, wi, lb, pb0);
                if (any(f > 0) && visible(dot(wi, s.ng) > 0 ? pf : pb, wi, dist))
                {
                    pl *= w / W;
                    float3 c = T * f * Le * pl / (pl * pl + pb0 * pb0);
                    L += b == 0 || spec ? c : min(c, P.k.x);
                }
            }
        }
        float3 wi = sampleBsdf(s, wo, lb, u0.y, u2);
        float pdf; float3 f = evalBsdf(s, wo, wi, lb, pdf);
        if (pdf <= 1e-7 || !any(f > 0)) break;
        T *= f / pdf;
        spec = false; viaDelta = false; pdfPrev = pdf; pPrev = pw; nPrev = s.n; bothPrev = both; WPrev = max(W, 1e-9);
        o = dot(wi, s.ng) > 0 ? pf : pb; d = wi; mask = 2; inside = false;
        if (++solid >= P.cfg.y) break;
        if (solid > 2) { float pr = clamp(max(T.x, max(T.y, T.z)), 0.05, 0.97); if (g.next() > pr) break; T /= pr; }
    }
    return L;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    P = PB[0];
    uint2 size = P.size.xy;
    if (any(id.xy >= size)) return;
    uint px = id.y * size.x + id.x;
    float4 cA = 0, cB = 0, alb = 0, nrm = 0;
    for (uint k = 0; k < P.size.w; k++)
    {
        uint n = P.size.z + k;
        Rng g; g.seed = hash2(hash2(px, P.cfg.z), n & 1); g.idx = n >> 1; g.dim = 0; // two independent halves
        float2 j = g.next2(), l = g.next2();
        j = float2(j.x < 0.5 ? sqrt(2 * j.x) - 1 : 1 - sqrt(2 - 2 * j.x), j.y < 0.5 ? sqrt(2 * j.y) - 1 : 1 - sqrt(2 - 2 * j.y)) * 0.85;
        float sh = lerp(P.k.y, P.k.z, g.next());
        float3 co = lerp(P.ca.o.xyz, P.cb.o.xyz, sh), cx = normalize(lerp(P.ca.x.xyz, P.cb.x.xyz, sh)), cy = normalize(lerp(P.ca.y.xyz, P.cb.y.xyz, sh)), cz = normalize(lerp(P.ca.z.xyz, P.cb.z.xyz, sh));
        float th = lerp(P.ca.x.w, P.cb.x.w, sh), ap = lerp(P.ca.lens.x, P.cb.lens.x, sh), fd = lerp(P.ca.lens.y, P.cb.lens.y, sh);
        float2 s = (float2(id.xy) + 0.5 + j) / float2(size) * 2 - 1;
        float3 dir = cz + cx * s.x * th * float(size.x) / float(size.y) - cy * s.y * th;
        float r = sqrt(l.x) * ap, ph = 2 * PI * l.y;
        float3 lo = cx * r * cos(ph) + cy * r * sin(ph);
        float3 o = co + lo, d = normalize(dir * fd - lo);
        First aov; float3 c = tracePath(o, d, g, aov);
        if (any(isnan(c)) || any(isinf(c))) c = 0;
        if ((n & 1) == 0) cA += float4(c, 1); else cB += float4(c, 1);
        alb += float4(aov.alb, 1); nrm += float4(aov.nrm, aov.depth);
    }
    accA[px] += cA; accB[px] += cB; accAlb[px] += alb; accNrm[px] += nrm;
}
