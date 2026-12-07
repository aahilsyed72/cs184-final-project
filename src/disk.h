#pragma once

#include "geodesic.h"
#include "sky.h"  // Color stores linear RGB.
#include <cmath>
#include <algorithm>
#include <cassert>

enum class DiskShading { Stripes, Blackbody };
enum class DiskHitMethod { Linear, Bisection };

// A thin, opaque ring in the z = 0 plane. Distances use r_s = 1.
struct DiskParams {
    double inner_radius = 3.0;
    double outer_radius = 15.0;
    bool enabled = true;  // false (--disk none): no disk, the original Stage 1 scene
    bool redshift = false;  // Turn on with --redshift. Off keeps the old colors.
    bool doppler = false;   // Turn on with --doppler to include disk motion.
    DiskHitMethod hit_method = DiskHitMethod::Linear;
    DiskShading shading = DiskShading::Blackbody;
    double peak_temperature = 6500.0;  // Kelvin; chosen for visible warm/white colors.
};

// Find a plane crossing, then check whether it falls inside the disk.
// Bisection needs the full step length and the ray's original h2. A miss
// leaves `hit` unchanged, so tracing can continue to later crossings.
inline bool intersect_disk(const RayState& prev, const RayState& cur,
                           Vec3& hit, const DiskParams& disk = DiskParams{},
                           Vec3* hit_tangent = nullptr, double step_length = 0.0,
                           double h2 = 0.0, int* extra_steps = nullptr) {
    const double z0 = prev.x.z;
    const double z1 = cur.x.z;

    // Include a step ending on the plane, but exclude one starting there:
    // this avoids counting the same crossing twice. Coplanar segments have
    // no unique crossing and are ignored by this zero-thickness model.
    const bool crossed = (z0 > 0.0 && z1 <= 0.0) ||
                         (z0 < 0.0 && z1 >= 0.0);
    if (!crossed) return false;

    const double t = z0 / (z0 - z1);
    Vec3 candidate = prev.x + (cur.x - prev.x) * t;
    Vec3 tangent = prev.v + (cur.v - prev.v) * t;
    if (disk.hit_method == DiskHitMethod::Bisection) {
        assert(step_length > 0.0);
        // Search the curved path, not the line between the endpoints.
        // Each trial starts at prev and takes a shorter RK4 step. Use the
        // same conserved h2 as the full ray, not a newly estimated value.
        double low = 0.0;
        double high = step_length;
        RayState trial = cur;
        if (z1 != 0.0) {
            for (int i = 0; i < 24; ++i) {
                const double middle = (low + high) / 2.0;
                trial = prev;
                rk4_step(trial, h2, middle);
                if (extra_steps) ++(*extra_steps);
                if (std::abs(trial.x.z) < 1e-10) break;
                const bool same_side = (trial.x.z > 0.0) == (z0 > 0.0);
                if (same_side) low = middle;
                else high = middle;
            }
        }
        candidate = trial.x;
        tangent = trial.v;
    }
    candidate.z = 0.0;
    const double r = std::hypot(candidate.x, candidate.y);
    if (!(r >= disk.inner_radius && r <= disk.outer_radius)) return false;

    hit = candidate;
    // Estimate the ray tangent at the same point as the position. This still
    // points from the camera into the scene, not in the light's travel direction.
    if (hit_tangent) *hit_tangent = tangent;
    return true;
}

// Diagnostic concentric stripes, each one Schwarzschild radius wide.
// These are deliberately simple colors for checking lensing and disk hits.
inline Color shade_disk_stripes(const Vec3& hit) {
    const double r = std::hypot(hit.x, hit.y);
    const bool bright = std::fmod(std::floor(r), 2.0) >= 1.0;
    return bright ? Color{1.0f, 0.6f, 0.2f}
                  : Color{0.2f, 0.05f, 0.01f};
}

// Thin-disk temperature profile, normalized so its maximum is peak_temperature.
// T^4 is proportional to r^-3 * (1 - sqrt(r_in/r)); its peak is at
// r = (49/36) * r_in. The exact inner edge has zero temperature.
inline double disk_temperature(double r, const DiskParams& disk = DiskParams{}) {
    if (r <= disk.inner_radius || r > disk.outer_radius) return 0.0;
    const double q = r / disk.inner_radius;
    const double peak_q = 49.0 / 36.0;
    const double profile = (1.0 - 1.0 / std::sqrt(q)) / (q * q * q);
    const double peak_profile = (1.0 - 1.0 / std::sqrt(peak_q)) /
                                (peak_q * peak_q * peak_q);
    return disk.peak_temperature * std::pow(profile / peak_profile, 0.25);
}

// Tanner Helland's approximate temperature-to-sRGB fit (1000-40000 K):
// https://tannerhelland.com/2012/09/18/convert-temperature-rgb-algorithm-code.html
// This is an appearance approximation, not spectral radiometry. Convert the
// fitted sRGB channels to linear RGB before the renderer averages samples.
inline Color blackbody_color(double kelvin) {
    if (kelvin <= 0.0) return {};
    const double t = std::clamp(kelvin, 1000.0, 40000.0) / 100.0;
    const double red = t <= 66.0 ? 255.0
        : 329.698727446 * std::pow(t - 60.0, -0.1332047592);
    const double green = t <= 66.0
        ? 99.4708025861 * std::log(t) - 161.1195681661
        : 288.1221695283 * std::pow(t - 60.0, -0.0755148492);
    const double blue = t >= 66.0 ? 255.0 : (t <= 19.0 ? 0.0
        : 138.5177312231 * std::log(t - 10.0) - 305.0447927307);
    auto linear = [](double channel) -> float {
        const double s = std::clamp(channel / 255.0, 0.0, 1.0);
        return float(s <= 0.04045 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4));
    };
    return {linear(red), linear(green), linear(blue)};
}

// Gravity's frequency shift from the disk to a stationary camera.
// Both radii must be outside the horizon (r > 1). Disk motion is separate.
inline double gravitational_redshift(double emission_radius, double camera_radius) {
    const double at_disk = 1.0 - 1.0 / emission_radius;
    const double at_camera = 1.0 - 1.0 / camera_radius;
    return std::sqrt(at_disk / at_camera);
}

// The disk rotates counterclockwise when viewed from +z. Speed is measured
// by a nearby stationary observer, in units where the speed of light is 1.
// For a circular Schwarzschild orbit: speed = 1 / sqrt(2 * (r - 1)).
// Our disk starts at r = 3, so these are stable circular orbits.
inline Vec3 disk_velocity(const Vec3& hit) {
    const double r = std::hypot(hit.x, hit.y);
    const double speed = 1.0 / std::sqrt(2.0 * (r - 1.0));
    const Vec3 tangent{Real(-hit.y / r), Real(hit.x / r), Real(0)};
    return tangent * speed;
}

inline double disk_doppler_factor(const Vec3& hit, const Vec3& hit_tangent) {
    const double r = length(hit);
    const Vec3 radial = hit / r;

    // Undo the camera's local-to-coordinate correction at the hit point.
    // Local radial distances are longer by 1/sqrt(1 - 1/r).
    const double radial_part = dot(hit_tangent, radial);
    const Vec3 sideways = hit_tangent - radial * radial_part;
    const Vec3 local_tangent = sideways +
        radial * (radial_part / std::sqrt(1.0 - 1.0 / r));

    // We trace backwards. Flip the tangent to get the actual light direction
    // leaving the disk toward the camera along the curved path.
    const Vec3 photon_direction = -normalize(local_tangent);
    const Vec3 velocity = disk_velocity(hit);
    const double speed_squared = dot(velocity, velocity);
    const double gamma = 1.0 / std::sqrt(1.0 - speed_squared);
    return 1.0 / (gamma * (1.0 - dot(velocity, photon_direction)));
}

inline Color shade_disk(const Vec3& hit, const DiskParams& disk, double camera_radius,
                        const Vec3& hit_tangent) {
    if (disk.shading == DiskShading::Stripes) return shade_disk_stripes(hit);
    const double radius = std::hypot(hit.x, hit.y);
    const double emitted_temperature = disk_temperature(radius, disk);
    if (emitted_temperature <= 0.0 || disk.peak_temperature <= 0.0) return {};

    double observed_temperature = emitted_temperature;
    if (disk.redshift) {
        const double g = gravitational_redshift(radius, camera_radius);
        observed_temperature *= g;
    }
    if (disk.doppler) {
        const double doppler_factor = disk_doppler_factor(hit, hit_tangent);
        observed_temperature *= doppler_factor;
    }

    // Use the shifted temperature for both color and brightness. Since we
    // raise it to the fourth power here, don't apply either factor^4 again.
    // This keeps our existing approximate RGB shading, not a spectral model.
    const double relative_temperature = observed_temperature / disk.peak_temperature;
    return blackbody_color(observed_temperature) * float(std::pow(relative_temperature, 4.0));
}
