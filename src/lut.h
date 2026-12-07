#pragma once
// Deflection lookup table for the GPU's --gpu lut mode.
//
// A Schwarzschild hole is spherically symmetric, so for a camera at radius r0
// every ray is the same 2D orbit up to a rotation. The only thing that differs
// between pixels is the launch angle alpha between the ray and the outward
// radial direction. So we trace n launch angles once, in the plane, and store
// for each one:
//   - fate (captured / escaped / stuck) and the orbit angle phi where it ended
//   - psi: the direction angle the ray leaves in, if it escaped
//   - u = 1/r sampled at m evenly spaced orbit angles in [0, phi_max], so the
//     GPU can find where the orbit crosses the disk plane
// The renderer then needs no integration per pixel, just a table lookup.
// The table only depends on r0 (and the step settings), so it can be reused
// for any camera orientation at that radius.

#include "geodesic.h"
#include "gpu/gpu_render.h"

#include <algorithm>
#include <cmath>

// Hermite interpolation of u(phi) between two RK4 steps, using du/dphi
// computed from the state: du/dphi = -(x . v) / (r h).
inline void build_lut(LutTable& L, double r0, double a0, double a1, int n, int m, double phi_max,
                      const TraceParams& tp) {
    L.n = n; L.m = m; L.a0 = a0; L.a1 = a1; L.phi_max = phi_max;
    L.meta.assign(size_t(n) * 4, 0.0f);
    L.u.assign(size_t(n) * m, 0.0f);
    const double dphi_grid = phi_max / (m - 1);

#pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n; ++i) {
        const double a = a0 + (a1 - a0) * i / (n - 1);
        RayState s{Vec3(Real(r0), 0, 0), Vec3(Real(std::cos(a)), Real(std::sin(a)), 0)};
        const double h = r0 * std::sin(a);  // |x × v| for this start, constant along the ray
        float* row = &L.u[size_t(i) * m];
        row[0] = float(1.0 / r0);
        int j = 1;
        double phi = 0.0;
        auto du_dphi = [&](const RayState& st) {
            const double r = length(st.x);
            return h > 1e-12 ? -double(dot(st.x, st.v)) / (r * h) : 0.0;
        };
        RayState end;
        RayResult res = trace_ray(
            s, tp,
            [&](const RayState& p, const RayState& c) {
                const double cr = double(p.x.x) * c.x.y - double(p.x.y) * c.x.x;
                const double dt = double(p.x.x) * c.x.x + double(p.x.y) * c.x.y;
                const double phi1 = phi + std::atan2(cr, dt);
                const double span = phi1 - phi;
                if (span > 0) {
                    const double u0 = 1.0 / length(p.x), u1 = 1.0 / length(c.x);
                    const double d0 = du_dphi(p) * span, d1 = du_dphi(c) * span;
                    while (j < m && j * dphi_grid <= phi1) {
                        const double t = (j * dphi_grid - phi) / span;
                        const double t2 = t * t, t3 = t2 * t;
                        row[j++] = float((2 * t3 - 3 * t2 + 1) * u0 + (t3 - 2 * t2 + t) * d0 +
                                         (-2 * t3 + 3 * t2) * u1 + (t3 - t2) * d1);
                    }
                }
                phi = phi1;
                return false;
            },
            &end);
        // After the ray ends, fill with a value no disk test can accept:
        // r = 1 inside the horizon, r = infinity after escaping.
        int fate = res == RayResult::Captured ? BH_CAPTURED
                 : res == RayResult::Escaped ? BH_ESCAPED : BH_MAXSTEPS;
        const float fill = fate == BH_ESCAPED ? 0.0f : 1.0f;
        for (; j < m; ++j) row[j] = fill;
        L.meta[4 * size_t(i) + 0] = float(phi);
        L.meta[4 * size_t(i) + 1] = float(std::atan2(double(end.v.y), double(end.v.x)));
        L.meta[4 * size_t(i) + 2] = float(fate);
    }
}
