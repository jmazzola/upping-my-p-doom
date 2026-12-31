// Everything after the light is gathered: denoise, bloom, tone curve, grain.
// The denoiser is non-local means between two independent halves of the samples.
// It has no learned weights: it averages pixels whose neighborhoods agree to within the measured noise.

struct Film
{
    uint4 size;   // width, height, frame seed, grain cell size in pixels
    float4 a;     // exposure multiplier, denoise strength, bloom, halation
    float4 b;     // contrast, saturation, vignette, grain
    float4 gain;  // rgb white balance, w = fade (1 = none)
    float4 lift;  // rgb added to the shadows, w = lens fringing in pixels
    float4 nlm;   // window radius, unused
};
StructuredBuffer<Film> FB;
RWStructuredBuffer<float4> accA, accB, accAlb, accNrm;
RWStructuredBuffer<float4> irrA, irrB, feat, alb, clean;
RWStructuredBuffer<uint2> outRgb;
Texture2D<float4> src;
RWTexture2D<float4> dst;
SamplerState linearClamp;

static Film F;
static const float PI = 3.14159265358979;
uint at(int2 p) { p = clamp(p, 0, int2(F.size.xy) - 1); return uint(p.y) * F.size.x + uint(p.x); }
float lum(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

// Now and then a sample finds a lamp by luck and leaves one blazing pixel, which the denoiser would smear into a square.
// So neither half may be more than twice as bright as the other half says, or as the third brightest value next door.
float3 calm(float3 c, float other, float around)
{
    float l = lum(c), most = 2 * max(other, around);
    return l > most ? c * (most / l) : c;
}

[shader("compute")] [numthreads(8, 8, 1)]
void resolve(uint3 id: SV_DispatchThreadID)
{
    F = FB[0]; if (any(id.xy >= F.size.xy)) return;
    uint i = id.y * F.size.x + id.x;
    float3 A = accA[i].rgb / max(1, accA[i].a), B = accB[i].rgb / max(1, accB[i].a), top = 0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++)
    {
        if (x == 0 && y == 0) continue;
        uint j = at(int2(id.xy) + int2(x, y));
        float v[2] = { lum(accA[j].rgb) / max(1, accA[j].a), lum(accB[j].rgb) / max(1, accB[j].a) };
        for (int k = 0; k < 2; k++)
            top = v[k] > top.x ? float3(v[k], top.xy) : v[k] > top.y ? float3(top.x, v[k], top.y) : float3(top.xy, max(top.z, v[k]));
    }
    float la = lum(A), lb = lum(B);
    A = calm(A, lb, top.z); B = calm(B, la, top.z);
    float n = max(1, accAlb[i].a);
    float3 a = max(accAlb[i].rgb / n, 0.02);
    float4 nd = accNrm[i] / n;
    alb[i] = float4(a, 1);
    float3 ia = A / a, ib = B / a;
    float3 d = (ia - ib) * 0.5;
    irrA[i] = float4(ia, dot(d, d) / 3); // variance of the mean, one noisy estimate per pixel
    irrB[i] = float4(ib, 0);
    feat[i] = nd;
}

[shader("compute")] [numthreads(8, 8, 1)]
void spreadVariance(uint3 id: SV_DispatchThreadID)
{
    F = FB[0]; if (any(id.xy >= F.size.xy)) return;
    float v = 0, w = 0;
    for (int y = -3; y <= 3; y++) for (int x = -3; x <= 3; x++) { float g = exp(-(x * x + y * y) / 8.0); v += g * irrA[at(int2(id.xy) + int2(x, y))].a; w += g; }
    irrB[at(int2(id.xy))].a = v / w;
}

[shader("compute")] [numthreads(8, 8, 1)]
void denoise(uint3 id: SV_DispatchThreadID)
{
    F = FB[0]; if (any(id.xy >= F.size.xy)) return;
    int2 p = int2(id.xy); uint i = at(p);
    float3 A0 = irrA[i].rgb, B0 = irrB[i].rgb;
    if (F.a.y <= 0) { clean[i] = float4((A0 + B0) * 0.5 * alb[i].rgb, 1); return; }
    float vp = irrB[i].a; float4 fp = feat[i]; float3 ap = alb[i].rgb;
    float3 sa = 0, sb = 0; float wa = 0, wb = 0, k2 = F.a.y * F.a.y;
    int R = int(F.nlm.x);
    // a rotated lattice covers a wide window with few taps
    for (int y = -R; y <= R; y++) for (int x = -R; x <= R; x++)
    {
        if (((x + 2 * y) & 1) != 0 && (abs(x) > 2 || abs(y) > 2)) continue;
        int2 q = p + int2(x, y);
        if (any(q < 0) || any(q >= int2(F.size.xy))) continue;
        uint j = at(q);
        float4 fq = feat[j]; float3 da = alb[j].rgb - ap, dn = fq.xyz - fp.xyz;
        float wf = dot(da, da) * 160 + dot(dn, dn) * 7 + abs(fp.w - fq.w) / (0.012 * fp.w * (1 + 0.4 * length(float2(x, y))) + 1e-3) * 0.6;
        if (wf > 6) continue;
        float dA = 0, dB = 0; float vq = irrB[j].a;
        for (int v = -1; v <= 1; v++) for (int u = -1; u <= 1; u++)
        {
            uint m = at(p + int2(u, v)), n = at(q + int2(u, v));
            float3 ea = irrA[m].rgb - irrA[n].rgb, eb = irrB[m].rgb - irrB[n].rgb;
            float s = irrB[m].a + irrB[n].a; // both halves are twice as noisy as the mean
            dA += (dot(ea, ea) / 3 - 2 * s) / (1e-5 + k2 * 2 * s);
            dB += (dot(eb, eb) / 3 - 2 * s) / (1e-5 + k2 * 2 * s);
        }
        float g = exp(-wf - (x * x + y * y) / (0.9 * R * R));
        float WA = g * exp(-max(0, dB / 9)), WB = g * exp(-max(0, dA / 9)); // weigh each half by the other
        sa += WA * irrA[j].rgb; wa += WA; sb += WB * irrB[j].rgb; wb += WB;
    }
    float3 c = 0.5 * (sa / max(wa, 1e-6) + sb / max(wb, 1e-6));
    clean[i] = float4(c * ap, 1);
}

[shader("compute")] [numthreads(8, 8, 1)]
void toTexture(uint3 id: SV_DispatchThreadID)
{
    F = FB[0]; uint2 s; dst.GetDimensions(s.x, s.y); if (any(id.xy >= s)) return;
    // half size, with a soft knee so only light sources and glints bloom
    float3 c = 0; for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) c += min(clean[at(int2(id.xy) * 2 + int2(x, y))].rgb * F.a.x, 60);
    dst[id.xy] = float4(c * 0.25, 1);
}
[shader("compute")] [numthreads(8, 8, 1)]
void down(uint3 id: SV_DispatchThreadID)
{
    uint2 s; dst.GetDimensions(s.x, s.y); if (any(id.xy >= s)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(s), t = 0.5 / float2(s);
    float3 c = 0; c += src.SampleLevel(linearClamp, uv, 0).rgb * 4;
    c += src.SampleLevel(linearClamp, uv + float2(-t.x, -t.y), 0).rgb + src.SampleLevel(linearClamp, uv + float2(t.x, -t.y), 0).rgb + src.SampleLevel(linearClamp, uv + float2(-t.x, t.y), 0).rgb + src.SampleLevel(linearClamp, uv + float2(t.x, t.y), 0).rgb;
    dst[id.xy] = float4(c / 8, 1);
}
[shader("compute")] [numthreads(8, 8, 1)]
void up(uint3 id: SV_DispatchThreadID)
{
    uint2 s; dst.GetDimensions(s.x, s.y); if (any(id.xy >= s)) return;
    uint2 q; src.GetDimensions(q.x, q.y);
    float2 uv = (float2(id.xy) + 0.5) / float2(s), t = 1.0 / float2(q);
    float3 c = 0; float w = 0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { float g = (2 - abs(x)) * (2 - abs(y)); c += g * src.SampleLevel(linearClamp, uv + float2(x, y) * t, 0).rgb; w += g; }
    dst[id.xy] = float4(lerp(dst[id.xy].rgb, c / w, 0.62), 1);
}

uint pcg(uint v) { v = v * 747796405u + 2891336453u; uint w = ((v >> ((v >> 28) + 4)) ^ v) * 277803737u; return (w >> 22) ^ w; }
float gauss(uint2 p, uint s) { uint a = pcg(p.x + pcg(p.y + pcg(s))), b = pcg(a), c = pcg(b); return (float(a) + float(b) + float(c)) * 2.3283e-10 * 0.6667 - 1; }
float grainAt(float2 p, uint s)
{
    int2 i = int2(floor(p)); float2 f = p - floor(p); f = f * f * (3 - 2 * f);
    return lerp(lerp(gauss(uint2(i), s), gauss(uint2(i + int2(1, 0)), s), f.x), lerp(gauss(uint2(i + int2(0, 1)), s), gauss(uint2(i + 1), s), f.x), f.y) * 1.5;
}
float3 curve(float3 x)
{
    // log exposure, then an S curve with a long shoulder (sixth-order fit of the AgX base curve)
    const float3x3 I = float3x3(0.842479, 0.0784336, 0.0792237, 0.0423282, 0.8784686, 0.0791661, 0.0423757, 0.0784336, 0.879143);
    const float3x3 O = float3x3(1.196879, -0.0980209, -0.0990297, -0.0528969, 1.1519031, -0.0989612, -0.0529716, -0.0980435, 1.1510737);
    x = mul(I, max(x, 1e-10));
    x = saturate((log2(x) + 12.47393) / 16.5);
    float3 x2 = x * x, x4 = x2 * x2;
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    x = pow(saturate(x), F.b.x);
    x = max(0, lerp(float3(lum(x)), x, F.b.y));
    return saturate(mul(O, x));
}
float3 pixel(float2 p)
{
    int2 i = int2(floor(p)); float2 f = p - floor(p);
    return lerp(lerp(clean[at(i)].rgb, clean[at(i + int2(1, 0))].rgb, f.x), lerp(clean[at(i + int2(0, 1))].rgb, clean[at(i + 1)].rgb, f.x), f.y);
}

[shader("compute")] [numthreads(8, 8, 1)]
void develop(uint3 id: SV_DispatchThreadID)
{
    F = FB[0]; if (any(id.xy >= F.size.xy)) return;
    float2 size = float2(F.size.xy), uv = (float2(id.xy) + 0.5) / size, c = uv * 2 - 1; c.x *= size.x / size.y;
    float r2 = dot(c, c) / (1 + size.x * size.x / (size.y * size.y));
    float3 x = clean[at(int2(id.xy))].rgb;
    if (F.lift.w > 0) // lateral fringing, only visible toward the corners
    {
        float2 d = (uv * 2 - 1) * r2 * F.lift.w;
        x.r = pixel(float2(id.xy) + d).r; x.b = pixel(float2(id.xy) - d).b;
    }
    x *= F.a.x;
    float3 bloom = src.SampleLevel(linearClamp, uv, 0).rgb;
    x = lerp(x, bloom, F.a.z) + bloom * float3(1, 0.25, 0.06) * F.a.w;
    x *= F.gain.rgb * (1 - F.b.z * smoothstep(0.15, 1.15, r2)) * F.gain.w;
    x = curve(x);
    x = x + F.lift.rgb * (1 - x) * F.gain.w;
    float g = grainAt((float2(id.xy) + 0.5) / float(max(1, F.size.w)), F.size.z);
    x += g * F.b.w * (0.35 + 0.65 * (1 - abs(2 * lum(x) - 0.9))) * F.gain.w;
    uint3 o = uint3(saturate(x) * 65535 + 0.5);
    outRgb[id.y * F.size.x + id.x] = uint2(o.x | (o.y << 16), o.z | (65535u << 16));
}
