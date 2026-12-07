#pragma once
// Parameter block shared by the C++ host and the Metal kernels. CMake pastes
// this file in front of kernels.metal, so it must compile as both C++ and MSL.
// Only 4-byte scalars and arrays of them, so the two layouts are identical.

// Ray outcomes (also the per-sample status codes on the GPU).
#define BH_ACTIVE 0
#define BH_CAPTURED 1
#define BH_ESCAPED 2
#define BH_DISK 3
#define BH_MAXSTEPS 4

struct GpuParams {
    // Camera basis. *_lo hold the rounding error of the double value (hi + lo),
    // used only by the emulated-double (df64) kernel.
    float cam_pos[3], cam_fwd[3], cam_right[3], cam_up[3];
    float cam_pos_lo[3], cam_fwd_lo[3], cam_right_lo[3], cam_up_lo[3];
    float tan_half_fov, aspect, tan_half_fov_lo, aspect_lo;
    int width, height, grid, static_observer;

    // Integrator (same meaning as TraceParams in geodesic.h).
    int adaptive, max_steps;
    float step_scale, fixed_dl, dl_min, dl_max;
    float r_horizon, r_escape;

    // Disk (DiskParams in disk.h). disk_shading: 0 = stripes, 1 = blackbody.
    // disk_bisection: 0 = straight-line crossing, 1 = bisection on the curved step.
    int disk_enabled, disk_shading, disk_redshift, disk_doppler, disk_bisection;
    float disk_inner, disk_outer, disk_peak_T, camera_radius;

    // Sky: equirect buffer of sky_w x sky_h linear RGB floats, or the checkerboard.
    int sky_checker, sky_w, sky_h;
    float exposure;

    // Wavefront mode: max RK4 steps per ray per pass, and number of samples.
    int budget, n_samples;

    // Lookup-table mode: lut_n launch angles in [lut_a0, lut_a1], lut_m samples
    // of u = 1/r over orbit angle [0, lut_phi_max].
    int lut_n, lut_m;
    float lut_a0, lut_a1, lut_phi_max;
};
