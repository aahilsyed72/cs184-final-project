// Metal compute kernels for the black hole renderer. The GpuParams struct and the
// BH_* status codes come from gpu_shared.h, which CMake pastes in front of this file.
//
// Kernels (all produce the same image as the CPU renderer, up to precision):
//   render_mega    one thread per pixel, float, traces each ray start to finish
//   render_df64    same, but in emulated double precision (float-float pairs);
//                  Apple GPUs have no hardware FP64
//   wave_init / wave_step / wave_resolve
//                  "wavefront" version: every pass advances each live ray by at most
//                  `budget` steps, then live rays are compacted into a new list, so
//                  SIMD groups stay full instead of waiting on a few slow rays
//   render_lut     no integration at all: looks up each ray's fate, exit direction
//                  and orbit shape in a table precomputed on the CPU (possible
//                  because a Schwarzschild hole is spherically symmetric)

#include <metal_stdlib>
using namespace metal;

static inline float3 v3(constant float* a) { return float3(a[0], a[1], a[2]); }

// =====================================================================  sky
static inline float2 dir_to_equirect(float3 d) {
    float u = (atan2(d.y, d.x) + M_PI_F) / (2.0f * M_PI_F);
    float v = acos(clamp(d.z, -1.0f, 1.0f)) / M_PI_F;
    return float2(u, v);
}

static inline float3 texel(device const float* sky, int w, int h, int x, int y) {
    x = ((x % w) + w) % w;
    y = clamp(y, 0, h - 1);
    device const float* p = sky + 3 * (y * w + x);
    return float3(p[0], p[1], p[2]);
}

// Bilinear with longitude wrap, matching EquirectMap::sample on the CPU.
static inline float3 sample_equirect(device const float* sky, int w, int h, float3 d) {
    float2 uv = dir_to_equirect(d);
    float fx = uv.x * w - 0.5f, fy = uv.y * h - 0.5f;
    int x0 = int(floor(fx)), y0 = int(floor(fy));
    float tx = fx - x0, ty = fy - y0;
    float3 a = mix(texel(sky, w, h, x0, y0), texel(sky, w, h, x0 + 1, y0), tx);
    float3 b = mix(texel(sky, w, h, x0, y0 + 1), texel(sky, w, h, x0 + 1, y0 + 1), tx);
    return mix(a, b, ty);
}

static inline float3 checker_sky(float3 d) {
    float2 uv = dir_to_equirect(d);
    int iu = int(floor(uv.x * 36.0f)), iv = int(floor(uv.y * 18.0f));
    float3 c = ((iu + iv) & 1) ? float3(0.9f) : float3(0.08f, 0.08f, 0.12f);
    if (fabs(uv.y - 0.5f) < 0.002f) c = float3(0.9f, 0.1f, 0.1f);
    if (fabs(uv.x - 0.5f) < 0.002f || uv.x < 0.001f || uv.x > 0.999f) c = float3(0.1f, 0.8f, 0.2f);
    return c;
}

static inline float3 sky_color(constant GpuParams& P, device const float* sky, float3 d) {
    return P.sky_checker ? checker_sky(d) : sample_equirect(sky, P.sky_w, P.sky_h, d);
}

// =====================================================================  disk shading (disk.h)
static inline float disk_temperature(float r, constant GpuParams& P) {
    if (r <= P.disk_inner || r > P.disk_outer) return 0.0f;
    float q = r / P.disk_inner;
    const float pq = 49.0f / 36.0f;
    float profile = (1.0f - rsqrt(q)) / (q * q * q);
    float peak = (1.0f - rsqrt(pq)) / (pq * pq * pq);
    return P.disk_peak_T * pow(profile / peak, 0.25f);
}

static inline float srgb8_to_linear(float c) {
    float s = clamp(c / 255.0f, 0.0f, 1.0f);
    return s <= 0.04045f ? s / 12.92f : pow((s + 0.055f) / 1.055f, 2.4f);
}

// Tanner Helland's temperature -> sRGB fit, same as blackbody_color() on the CPU.
static inline float3 blackbody(float kelvin) {
    if (kelvin <= 0.0f) return float3(0.0f);
    float t = clamp(kelvin, 1000.0f, 40000.0f) / 100.0f;
    float r = t <= 66.0f ? 255.0f : 329.698727446f * pow(t - 60.0f, -0.1332047592f);
    float g = t <= 66.0f ? 99.4708025861f * log(t) - 161.1195681661f
                         : 288.1221695283f * pow(t - 60.0f, -0.0755148492f);
    float b = t >= 66.0f ? 255.0f
            : (t <= 19.0f ? 0.0f : 138.5177312231f * log(t - 10.0f) - 305.0447927307f);
    return float3(srgb8_to_linear(r), srgb8_to_linear(g), srgb8_to_linear(b));
}

// disk_doppler_factor() in disk.h. `tangent` is the ray's dx/dλ at the hit
// (pointing away from the camera); its length does not matter.
static inline float doppler_factor(float3 hit, float3 tangent) {
    float r = length(hit);
    float3 radial = hit / r;
    float rp = dot(tangent, radial);
    float3 local = (tangent - radial * rp) + radial * (rp / sqrt(1.0f - 1.0f / r));
    float3 photon = -normalize(local);
    float speed = 1.0f / sqrt(2.0f * (r - 1.0f));
    float3 vel = float3(-hit.y / r, hit.x / r, 0.0f) * speed;
    float gamma = 1.0f / sqrt(1.0f - speed * speed);
    return 1.0f / (gamma * (1.0f - dot(vel, photon)));
}

static inline float3 shade_disk(float3 hit, float3 tangent, constant GpuParams& P) {
    float r = length(hit.xy);
    if (P.disk_shading == 0) {
        bool bright = fmod(floor(r), 2.0f) >= 1.0f;
        return bright ? float3(1.0f, 0.6f, 0.2f) : float3(0.2f, 0.05f, 0.01f);
    }
    float T = disk_temperature(r, P);
    if (T <= 0.0f) return float3(0.0f);
    if (P.disk_redshift) T *= sqrt((1.0f - 1.0f / r) / (1.0f - 1.0f / P.camera_radius));
    if (P.disk_doppler) T *= doppler_factor(hit, tangent);
    float rel = T / P.disk_peak_T;
    return blackbody(T) * (rel * rel * rel * rel);
}

// =====================================================================  camera (Camera::ray_dir)
static inline float3 camera_dir(constant GpuParams& P, float sx, float sy) {
    float ndx = (2.0f * sx / P.width - 1.0f) * P.aspect * P.tan_half_fov;
    float ndy = (1.0f - 2.0f * sy / P.height) * P.tan_half_fov;
    float3 n = normalize(v3(P.cam_fwd) + v3(P.cam_right) * ndx + v3(P.cam_up) * ndy);
    if (!P.static_observer) return n;
    float3 pos = v3(P.cam_pos);
    float r = length(pos);
    float3 rh = pos / r;
    float nr = dot(n, rh);
    float3 nt = n - rh * nr;
    return normalize(rh * (nr * sqrt(1.0f - 1.0f / r)) + nt);
}

// =====================================================================  float integrator (geodesic.h)
struct Trace {
    float3 x, v;
    float h2;   // |x × v|², conserved along the ray
    int steps;
};

static inline float3 accel(float3 x, float h2) {
    float r2 = dot(x, x);
    float r5 = r2 * r2 * sqrt(r2);
    return x * (-1.5f * h2 / r5);
}

static inline void rk4(thread float3& x, thread float3& v, float h2, float dl) {
    float3 k1x = v,                      k1v = accel(x, h2);
    float3 k2x = v + k1v * (0.5f * dl),  k2v = accel(x + k1x * (0.5f * dl), h2);
    float3 k3x = v + k2v * (0.5f * dl),  k3v = accel(x + k2x * (0.5f * dl), h2);
    float3 k4x = v + k3v * dl,           k4v = accel(x + k3x * dl, h2);
    x += (k1x + 2.0f * k2x + 2.0f * k3x + k4x) * (dl / 6.0f);
    v += (k1v + 2.0f * k2v + 2.0f * k3v + k4v) * (dl / 6.0f);
}

static inline Trace start_ray(constant GpuParams& P, float sx, float sy) {
    Trace s;
    s.x = v3(P.cam_pos);
    s.v = camera_dir(P, sx, sy);
    float3 L = cross(s.x, s.v);
    s.h2 = dot(L, L);
    s.steps = 0;
    return s;
}

// Disk-plane test for one step, same rules as intersect_disk() in disk.h:
// straight-line crossing, or bisection along the curved RK4 step.
static inline bool intersect_disk(float3 p0x, float3 p0v, float3 p1x, float3 p1v, float h2, float dl,
                                  constant GpuParams& P, thread float3& hit, thread float3& tangent) {
    float z0 = p0x.z, z1 = p1x.z;
    bool crossed = (z0 > 0.0f && z1 <= 0.0f) || (z0 < 0.0f && z1 >= 0.0f);
    if (!crossed) return false;
    float t = z0 / (z0 - z1);
    float3 c = p0x + (p1x - p0x) * t;
    float3 tg = p0v + (p1v - p0v) * t;
    if (P.disk_bisection) {
        float lo = 0.0f, hi = dl;
        float3 tx = p1x, tv = p1v;
        if (z1 != 0.0f) {
            for (int i = 0; i < 24; ++i) {
                float mid = 0.5f * (lo + hi);
                tx = p0x; tv = p0v;
                rk4(tx, tv, h2, mid);
                if (fabs(tx.z) < 1e-10f) break;
                if ((tx.z > 0.0f) == (z0 > 0.0f)) lo = mid; else hi = mid;
            }
        }
        c = tx; tg = tv;
    }
    c.z = 0.0f;
    float r = length(c.xy);
    if (!(r >= P.disk_inner && r <= P.disk_outer)) return false;
    hit = c;
    tangent = tg;
    return true;
}

// Advance a ray by at most `budget` steps. Same termination order as trace_ray().
static inline int advance(thread Trace& s, constant GpuParams& P, int budget,
                          thread float3& hit, thread float3& tangent) {
    for (int k = 0; k < budget; ++k) {
        if (s.steps >= P.max_steps) return BH_MAXSTEPS;
        float r = length(s.x);
        if (r < P.r_horizon) return BH_CAPTURED;
        if (r > P.r_escape && dot(s.x, s.v) > 0.0f) return BH_ESCAPED;
        float dl = P.adaptive ? clamp(P.step_scale * r, P.dl_min, P.dl_max) : P.fixed_dl;
        float3 px = s.x, pv = s.v;
        rk4(s.x, s.v, s.h2, dl);
        s.steps++;
        if (P.disk_enabled && intersect_disk(px, pv, s.x, s.v, s.h2, dl, P, hit, tangent))
            return BH_DISK;
    }
    return BH_ACTIVE;
}

static inline float3 shade_result(int st, float3 v, float3 hit, float3 tangent,
                                  constant GpuParams& P, device const float* sky) {
    if (st == BH_DISK) return shade_disk(hit, tangent, P);
    if (st == BH_ESCAPED) return sky_color(P, sky, normalize(v));
    return float3(0.0f);  // captured or stuck: black
}

// Per-pixel outcome counts packed into one uint: 8 bits each for
// captured | escaped | disk | max-steps.
static inline uint pack_status(int st) { return 1u << (8 * (st - 1)); }

// =====================================================================  1. megakernel
kernel void render_mega(constant GpuParams& P [[buffer(0)]],
                        device const float* sky [[buffer(1)]],
                        device float4* out [[buffer(2)]],
                        device uint* counts [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(P.width) || gid.y >= uint(P.height)) return;
    float3 acc = 0.0f;
    float steps = 0.0f;
    uint packed = 0;
    for (int sy = 0; sy < P.grid; ++sy)
        for (int sx = 0; sx < P.grid; ++sx) {
            Trace s = start_ray(P, gid.x + (sx + 0.5f) / P.grid, gid.y + (sy + 0.5f) / P.grid);
            float3 hit = 0.0f, tangent = 0.0f;
            int st = advance(s, P, P.max_steps + 1, hit, tangent);
            steps += s.steps;
            acc += shade_result(st, s.v, hit, tangent, P, sky);
            packed += pack_status(st);
        }
    float spp = float(P.grid * P.grid);
    uint idx = gid.y * uint(P.width) + gid.x;
    out[idx] = float4(acc * (P.exposure / spp), steps / spp);
    counts[idx] = packed;
}

// =====================================================================  2. wavefront
// State per sample: X = (position, h2), V = (direction, steps as int bits).
kernel void wave_init(constant GpuParams& P [[buffer(0)]],
                      device float4* X [[buffer(1)]],
                      device float4* V [[buffer(2)]],
                      device uint* list [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= uint(P.n_samples)) return;
    uint spp = uint(P.grid * P.grid);
    uint pix = i / spp, s = i % spp;
    uint px = pix % uint(P.width), py = pix / uint(P.width);
    int sx = int(s) % P.grid, sy = int(s) / P.grid;
    Trace t = start_ray(P, px + (sx + 0.5f) / P.grid, py + (sy + 0.5f) / P.grid);
    X[i] = float4(t.x, t.h2);
    V[i] = float4(t.v, as_type<float>(0));
    list[i] = i;
}

kernel void wave_step(constant GpuParams& P [[buffer(0)]],
                      device const float* sky [[buffer(1)]],
                      device float4* X [[buffer(2)]],
                      device float4* V [[buffer(3)]],
                      device const uint* list_in [[buffer(4)]],
                      device uint* list_out [[buffer(5)]],
                      device atomic_uint* n_out [[buffer(6)]],
                      device float4* C [[buffer(7)]],
                      device uchar* status [[buffer(8)]],
                      constant uint& n_in [[buffer(9)]],
                      uint t [[thread_position_in_grid]]) {
    bool valid = t < n_in;
    bool alive = false;
    uint i = 0;
    if (valid) {
        i = list_in[t];
        float4 xa = X[i], va = V[i];
        Trace s;
        s.x = xa.xyz; s.h2 = xa.w; s.v = va.xyz; s.steps = as_type<int>(va.w);
        float3 hit = 0.0f, tangent = 0.0f;
        int st = advance(s, P, P.budget, hit, tangent);
        if (st == BH_ACTIVE) {
            alive = true;
            X[i] = float4(s.x, s.h2);
            V[i] = float4(s.v, as_type<float>(s.steps));
        } else {
            C[i] = float4(shade_result(st, s.v, hit, tangent, P, sky), float(s.steps));
            status[i] = uchar(st);
        }
    }
    // Compact the survivors: one atomic per SIMD group instead of one per ray.
    uint mine = alive ? 1u : 0u;
    uint total = simd_sum(mine);
    uint offset = simd_prefix_exclusive_sum(mine);
    uint base = 0;
    if (simd_is_first() && total > 0) base = atomic_fetch_add_explicit(n_out, total, memory_order_relaxed);
    base = simd_broadcast_first(base);
    if (alive) list_out[base + offset] = i;
}

kernel void wave_resolve(constant GpuParams& P [[buffer(0)]],
                         device const float4* C [[buffer(1)]],
                         device const uchar* status [[buffer(2)]],
                         device float4* out [[buffer(3)]],
                         device uint* counts [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(P.width) || gid.y >= uint(P.height)) return;
    uint spp = uint(P.grid * P.grid);
    uint pix = gid.y * uint(P.width) + gid.x;
    float4 acc = 0.0f;
    uint packed = 0;
    for (uint s = 0; s < spp; ++s) {
        acc += C[pix * spp + s];
        packed += pack_status(status[pix * spp + s]);
    }
    out[pix] = float4(acc.xyz * (P.exposure / float(spp)), acc.w / float(spp));
    counts[pix] = packed;
}

// =====================================================================  3. lookup table
// For a camera at radius r0, a ray is fully described by its launch angle
// alpha from the outward radial direction rhat. It moves in the plane spanned
// by rhat and e2 (the part of the launch direction perpendicular to rhat), at
// orbit angle phi measured from rhat. The table holds, per alpha:
//   meta = (phi at termination, exit direction angle psi, fate, unused)
//   u[j] = 1/r at phi = j * phi_max / (m - 1)
// Disk hits are where the orbit plane meets z = 0: phi = phi_n + k*pi.

struct LutRow { int i0; float f; bool blend; int nearest; };

static inline float lut_u(device const float* utab, constant GpuParams& P, LutRow L, float phi) {
    float tj = phi / P.lut_phi_max * float(P.lut_m - 1);
    int j0 = min(int(tj), P.lut_m - 2);
    float g = tj - j0;
    if (!L.blend) {
        device const float* row = utab + L.nearest * P.lut_m;
        return mix(row[j0], row[j0 + 1], g);
    }
    device const float* r0 = utab + L.i0 * P.lut_m;
    device const float* r1 = r0 + P.lut_m;
    return mix(mix(r0[j0], r0[j0 + 1], g), mix(r1[j0], r1[j0 + 1], g), L.f);
}

kernel void render_lut(constant GpuParams& P [[buffer(0)]],
                       device const float* sky [[buffer(1)]],
                       device float4* out [[buffer(2)]],
                       device uint* counts [[buffer(3)]],
                       device const float4* meta [[buffer(4)]],
                       device const float* utab [[buffer(5)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(P.width) || gid.y >= uint(P.height)) return;
    float3 pos = v3(P.cam_pos);
    float3 rh = normalize(pos);
    float3 acc = 0.0f;
    uint packed = 0;
    for (int sy = 0; sy < P.grid; ++sy)
        for (int sx = 0; sx < P.grid; ++sx) {
            float3 d = camera_dir(P, gid.x + (sx + 0.5f) / P.grid, gid.y + (sy + 0.5f) / P.grid);
            float ca = dot(d, rh);
            float3 perp = d - rh * ca;
            float sa = length(perp);
            float3 e2;
            if (sa > 1e-7f) e2 = perp / sa;
            else e2 = normalize(fabs(rh.x) < 0.9f ? cross(rh, float3(1, 0, 0)) : cross(rh, float3(0, 1, 0)));
            float alpha = atan2(sa, ca);  // well conditioned near 0 and pi, unlike acos

            float ta = clamp((alpha - P.lut_a0) / (P.lut_a1 - P.lut_a0) * float(P.lut_n - 1),
                             0.0f, float(P.lut_n - 1));
            LutRow L;
            L.i0 = min(int(ta), P.lut_n - 2);
            L.f = ta - L.i0;
            L.nearest = L.f < 0.5f ? L.i0 : L.i0 + 1;
            float4 m0 = meta[L.i0], m1 = meta[L.i0 + 1];
            // Never blend across the shadow edge: neighbours with different fates
            // use the nearest entry instead.
            L.blend = (m0.z == m1.z);
            float4 m = L.blend ? mix(m0, m1, L.f) : meta[L.nearest];
            int st = L.blend ? int(m0.z) : int(m.z);
            float phi_end = m.x, psi = m.y;

            float3 hit = 0.0f, tangent = 0.0f;
            if (P.disk_enabled) {
                float a = rh.z, b = e2.z;  // z(phi) = r (a cos phi + b sin phi)
                if (fabs(a) + fabs(b) > 1e-7f) {
                    float phin = atan2(-a, b);
                    if (phin < 0.0f) phin += M_PI_F;
                    for (float ph = phin; ph < phi_end && ph < P.lut_phi_max; ph += M_PI_F) {
                        if (ph < 1e-6f) continue;  // the camera itself sits on the plane
                        float u = lut_u(utab, P, L, ph);
                        float r = 1.0f / u;
                        if (r >= P.disk_inner && r <= P.disk_outer) {
                            float3 er = cos(ph) * rh + sin(ph) * e2;
                            float3 ephi = -sin(ph) * rh + cos(ph) * e2;
                            hit = r * er;
                            hit.z = 0.0f;
                            // Ray tangent for Doppler: dx/dphi = (dr/dphi) e_r + r e_phi,
                            // with dr/dphi = -u'/u^2 from a central difference in the table.
                            float dp = P.lut_phi_max / float(P.lut_m - 1);
                            float du = (lut_u(utab, P, L, min(ph + dp, P.lut_phi_max)) -
                                        lut_u(utab, P, L, max(ph - dp, 0.0f))) / (2.0f * dp);
                            tangent = (-du / (u * u)) * er + r * ephi;
                            st = BH_DISK;
                            break;
                        }
                    }
                }
            }
            float3 exit_dir = cos(psi) * rh + sin(psi) * e2;
            acc += shade_result(st, exit_dir, hit, tangent, P, sky);
            packed += pack_status(st);
        }
    float spp = float(P.grid * P.grid);
    uint idx = gid.y * uint(P.width) + gid.x;
    out[idx] = float4(acc * (P.exposure / spp), 0.0f);
    counts[idx] = packed;
}

// =====================================================================  4. emulated double (df64)
// A value is an unevaluated sum hi + lo of two floats, giving ~48 bits of
// mantissa (double has 53). These error-free transformations need exact IEEE
// float add/multiply, so this kernel is compiled in a separate library with
// fast math turned off.
typedef float2 df;

static inline df quick_two_sum(float a, float b) { float s = a + b; return df(s, b - (s - a)); }
static inline df two_sum(float a, float b) {
    float s = a + b, bb = s - a;
    return df(s, (a - (s - bb)) + (b - bb));
}
static inline df two_prod(float a, float b) { float p = a * b; return df(p, fma(a, b, -p)); }
static inline df dadd(df a, df b) {
    df s = two_sum(a.x, b.x), t = two_sum(a.y, b.y);
    s.y += t.x;
    s = quick_two_sum(s.x, s.y);
    s.y += t.y;
    return quick_two_sum(s.x, s.y);
}
static inline df dsub(df a, df b) { return dadd(a, df(-b.x, -b.y)); }
static inline df dmul(df a, df b) {
    df p = two_prod(a.x, b.x);
    p.y += a.x * b.y + a.y * b.x;
    return quick_two_sum(p.x, p.y);
}
static inline df dmulf(df a, float b) {
    df p = two_prod(a.x, b);
    p.y += a.y * b;
    return quick_two_sum(p.x, p.y);
}
static inline df ddiv(df a, df b) {
    float q1 = a.x / b.x;
    df r = dsub(a, dmulf(b, q1));
    float q2 = r.x / b.x;
    r = dsub(r, dmulf(b, q2));
    float q3 = r.x / b.x;
    return dadd(quick_two_sum(q1, q2), df(q3, 0.0f));
}
static inline df dsqrt(df a) {
    if (a.x <= 0.0f) return df(0.0f);
    float x = rsqrt(a.x), y = a.x * x;  // y ~ sqrt(a), then one Newton correction
    df d = dsub(a, two_prod(y, y));
    return dadd(df(y, 0.0f), df(d.x * (x * 0.5f), 0.0f));
}

struct dv3 { df x, y, z; };
static inline dv3 dv(constant float* hi, constant float* lo) {
    return {df(hi[0], lo[0]), df(hi[1], lo[1]), df(hi[2], lo[2])};
}
static inline dv3 vadd(dv3 a, dv3 b) { return {dadd(a.x, b.x), dadd(a.y, b.y), dadd(a.z, b.z)}; }
static inline dv3 vsub(dv3 a, dv3 b) { return {dsub(a.x, b.x), dsub(a.y, b.y), dsub(a.z, b.z)}; }
static inline dv3 vmul(dv3 a, df s) { return {dmul(a.x, s), dmul(a.y, s), dmul(a.z, s)}; }
static inline df vdot(dv3 a, dv3 b) { return dadd(dadd(dmul(a.x, b.x), dmul(a.y, b.y)), dmul(a.z, b.z)); }
static inline dv3 vcross(dv3 a, dv3 b) {
    return {dsub(dmul(a.y, b.z), dmul(a.z, b.y)),
            dsub(dmul(a.z, b.x), dmul(a.x, b.z)),
            dsub(dmul(a.x, b.y), dmul(a.y, b.x))};
}
static inline dv3 vnormalize(dv3 a) { return vmul(a, ddiv(df(1.0f, 0.0f), dsqrt(vdot(a, a)))); }
static inline float3 vhi(dv3 a) { return float3(a.x.x, a.y.x, a.z.x); }

static inline dv3 accel_d(dv3 x, df h2) {
    df r2 = vdot(x, x);
    df r5 = dmul(dmul(r2, r2), dsqrt(r2));
    return vmul(x, ddiv(dmulf(h2, -1.5f), r5));
}

static inline void rk4_d(thread dv3& x, thread dv3& v, df h2, df dl) {
    df hdl = dmulf(dl, 0.5f);
    dv3 k1x = v,                    k1v = accel_d(x, h2);
    dv3 k2x = vadd(v, vmul(k1v, hdl)), k2v = accel_d(vadd(x, vmul(k1x, hdl)), h2);
    dv3 k3x = vadd(v, vmul(k2v, hdl)), k3v = accel_d(vadd(x, vmul(k2x, hdl)), h2);
    dv3 k4x = vadd(v, vmul(k3v, dl)),   k4v = accel_d(vadd(x, vmul(k3x, dl)), h2);
    df sixth = ddiv(dl, df(6.0f, 0.0f));
    df two = df(2.0f, 0.0f);
    x = vadd(x, vmul(vadd(vadd(k1x, vmul(k2x, two)), vadd(vmul(k3x, two), k4x)), sixth));
    v = vadd(v, vmul(vadd(vadd(k1v, vmul(k2v, two)), vadd(vmul(k3v, two), k4v)), sixth));
}

static inline dv3 camera_dir_d(constant GpuParams& P, float sx, float sy) {
    df tanf = df(P.tan_half_fov, P.tan_half_fov_lo);
    df aspect = df(P.aspect, P.aspect_lo);
    df one = df(1.0f, 0.0f);
    df ndx = dmul(dmul(dsub(ddiv(df(2.0f * sx, 0.0f), df(float(P.width), 0.0f)), one), aspect), tanf);
    df ndy = dmul(dsub(one, ddiv(df(2.0f * sy, 0.0f), df(float(P.height), 0.0f))), tanf);
    dv3 n = vnormalize(vadd(vadd(dv(P.cam_fwd, P.cam_fwd_lo), vmul(dv(P.cam_right, P.cam_right_lo), ndx)),
                            vmul(dv(P.cam_up, P.cam_up_lo), ndy)));
    if (!P.static_observer) return n;
    dv3 pos = dv(P.cam_pos, P.cam_pos_lo);
    df r = dsqrt(vdot(pos, pos));
    dv3 rh = vmul(pos, ddiv(one, r));
    df nr = vdot(n, rh);
    dv3 nt = vsub(n, vmul(rh, nr));
    df corr = dsqrt(dsub(one, ddiv(one, r)));
    return vnormalize(vadd(vmul(rh, dmul(nr, corr)), nt));
}

static inline bool intersect_disk_d(dv3 p0x, dv3 p0v, dv3 p1x, dv3 p1v, df h2, float dl,
                                    constant GpuParams& P, thread float3& hit, thread float3& tangent) {
    float z0 = p0x.z.x + p0x.z.y, z1 = p1x.z.x + p1x.z.y;  // sign test only
    bool crossed = (z0 > 0.0f && z1 <= 0.0f) || (z0 < 0.0f && z1 >= 0.0f);
    if (!crossed) return false;
    dv3 c, tg;
    if (P.disk_bisection) {
        float lo = 0.0f, hi = dl;
        c = p1x; tg = p1v;
        if (z1 != 0.0f) {
            for (int i = 0; i < 24; ++i) {
                float mid = 0.5f * (lo + hi);
                c = p0x; tg = p0v;
                rk4_d(c, tg, h2, df(mid, 0.0f));
                if (fabs(c.z.x) < 1e-10f) break;
                if ((c.z.x > 0.0f) == (z0 > 0.0f)) lo = mid; else hi = mid;
            }
        }
    } else {
        df t = ddiv(p0x.z, dsub(p0x.z, p1x.z));
        c = vadd(p0x, vmul(vsub(p1x, p0x), t));
        tg = vadd(p0v, vmul(vsub(p1v, p0v), t));
    }
    float r = dsqrt(dadd(dmul(c.x, c.x), dmul(c.y, c.y))).x;
    if (!(r >= P.disk_inner && r <= P.disk_outer)) return false;
    hit = float3(c.x.x, c.y.x, 0.0f);
    tangent = vhi(tg);
    return true;
}

kernel void render_df64(constant GpuParams& P [[buffer(0)]],
                        device const float* sky [[buffer(1)]],
                        device float4* out [[buffer(2)]],
                        device uint* counts [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(P.width) || gid.y >= uint(P.height)) return;
    float3 acc = 0.0f;
    float steps_sum = 0.0f;
    uint packed = 0;
    for (int sy = 0; sy < P.grid; ++sy)
        for (int sx = 0; sx < P.grid; ++sx) {
            dv3 x = dv(P.cam_pos, P.cam_pos_lo);
            dv3 v = camera_dir_d(P, gid.x + (sx + 0.5f) / P.grid, gid.y + (sy + 0.5f) / P.grid);
            dv3 L = vcross(x, v);
            df h2 = vdot(L, L);
            int st = BH_MAXSTEPS, steps = 0;
            float3 hit = 0.0f, tangent = 0.0f;
            for (; steps < P.max_steps; ) {
                float r = dsqrt(vdot(x, x)).x;
                if (r < P.r_horizon) { st = BH_CAPTURED; break; }
                if (r > P.r_escape && vdot(x, v).x > 0.0f) { st = BH_ESCAPED; break; }
                float dl = P.adaptive ? clamp(P.step_scale * r, P.dl_min, P.dl_max) : P.fixed_dl;
                dv3 px = x, pv = v;
                rk4_d(x, v, h2, df(dl, 0.0f));
                ++steps;
                if (P.disk_enabled && intersect_disk_d(px, pv, x, v, h2, dl, P, hit, tangent)) {
                    st = BH_DISK;
                    break;
                }
            }
            steps_sum += steps;
            acc += shade_result(st, vhi(v), hit, tangent, P, sky);
            packed += pack_status(st);
        }
    float spp = float(P.grid * P.grid);
    uint idx = gid.y * uint(P.width) + gid.x;
    out[idx] = float4(acc * (P.exposure / spp), steps_sum / spp);
    counts[idx] = packed;
}
