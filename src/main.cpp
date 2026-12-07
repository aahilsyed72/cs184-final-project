// Schwarzschild black hole renderer — CS 184 final project.
//
// For every pixel: build a camera ray, integrate it as a null geodesic
// (geodesic.h), and color it by what happens:
//   captured (r < 1)  -> black (this is the shadow)
//   escaped  (r > 50) -> look up the sky in the ray's final direction
//   max steps         -> black (ray stuck orbiting near the photon sphere)

#include "disk.h"
#include "geodesic.h"
#include "heatmap.h"
#include "lut.h"
#include "sky.h"
#include "vec3.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "gpu/gpu_render.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// ---------------------------------------------------------------- options
struct Options {
    Vec3 pos{0, -20, 2};
    Vec3 lookat{0, 0, 0};
    Vec3 up{0, 0, 1};
    double fov_deg = 40;  // vertical field of view
    double inclination_deg = -1;  // Unset: keep the original camera position.
    int width = 1280, height = 720;
    int spp = 1;          // samples per pixel (stratified sqrt(spp) x sqrt(spp) grid)
    std::string sky = "stars";  // "stars" | "checker" | path to an equirect image
    std::string out = "renders/out.png";
    double exposure = 1.0;
    int threads = 0;      // 0 = OpenMP default (all cores)
    bool flatcam = false; // skip the static-observer correction (for comparison)
    std::string heatmap_out;          // if set, also write a step-count heatmap here
    double heat_lo = 0, heat_hi = 0;  // heatmap color range (0 = auto from data)
    std::string csv_out;              // if set, append a timing row to this CSV
    std::string hits_out;             // optional per-ray data for disk accuracy comparisons
    std::string gpu;                  // "" = CPU; else mega | df64 | wave | lut
    int repeat = 1;                   // >1: one warm-up run, then report the median of N timed runs
    int wave_budget = 32;             // --gpu wave: RK4 steps per ray per pass
    int lut_n = 4096, lut_m = 1024;   // --gpu lut: launch angles x orbit-angle samples
    std::string bench_csv;            // if set, append one row (CPU or GPU) for the GPU benchmarks
    TraceParams trace;
    DiskParams disk;
};

static void usage() {
    std::printf(
        "usage: blackhole [options]\n"
        "  --pos x,y,z         camera position          (default 0,-20,2)\n"
        "  --lookat x,y,z      look-at point            (default 0,0,0)\n"
        "  --up x,y,z          up vector                (default 0,0,1)\n"
        "  --inclination deg   angle from +z, 0 face-on, 90 edge-on; aims at origin\n"
        "                      uses --pos distance, places camera in the negative-y half-plane\n"
        "  --fov deg           vertical FOV             (default 40)\n"
        "  --res WxH           resolution               (default 1280x720)\n"
        "  --spp n             samples per pixel        (default 1; use 4 or 9 to antialias)\n"
        "  --sky S             stars | checker | path/to/equirect.(png|jpg|hdr)\n"
        "  --disk MODE         blackbody | stripes | none (default blackbody)\n"
        "  --redshift          apply gravitational redshift to blackbody disk colors\n"
        "  --doppler           include disk motion in blackbody color and brightness\n"
        "  --disk-hit METHOD   linear | bisection (default linear)\n"
        "  --hits file.csv     save per-ray hit data (requires --spp 1)\n"
        "  --exposure e        brightness multiplier    (default 1)\n"
        "  --step k            adaptive step factor, dλ = k*r (default 0.02)\n"
        "  --fixed dl          use a FIXED step dλ = dl instead of adaptive (e.g. 0.03)\n"
        "  --heatmap file.png  also write a per-pixel step-count heatmap (log scale, with legend)\n"
        "  --heat-range lo,hi  fix the heatmap color range (default: auto from data)\n"
        "  --csv file.csv      append timing/step stats as a CSV row\n"
        "  --rmax R            escape radius            (default 50)\n"
        "  --maxsteps N        max integration steps    (default 20000)\n"
        "  --threads N         OpenMP threads (1 = single-threaded)\n"
        "  --flatcam           launch rays in coordinate directions (no local-frame correction)\n"
        "  --gpu MODE          render on the GPU (Metal): mega | df64 | wave | lut\n"
        "                        mega: one float thread per pixel   df64: emulated double\n"
        "                        wave: bounded passes + ray compaction   lut: deflection table\n"
        "  --wave-budget N     steps per ray per pass for --gpu wave (default 32)\n"
        "  --lut-size N,M      table size for --gpu lut (default 4096,1024)\n"
        "  --repeat N          time N runs after a warm-up and report the median\n"
        "  --bench-csv f.csv   append a timing row (backend, mode, median/min time) to f.csv\n"
        "  -o file.png         output path              (default renders/out.png)\n");
}

static Vec3 parse_vec(const char* s) {
    double x, y, z;
    if (std::sscanf(s, "%lf,%lf,%lf", &x, &y, &z) != 3) {
        std::fprintf(stderr, "bad vector '%s' (expected x,y,z)\n", s);
        std::exit(1);
    }
    return Vec3(Real(x), Real(y), Real(z));
}

static Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--pos") o.pos = parse_vec(next());
        else if (a == "--lookat") o.lookat = parse_vec(next());
        else if (a == "--up") o.up = parse_vec(next());
        else if (a == "--fov") o.fov_deg = std::atof(next());
        else if (a == "--inclination") {
            const char* value = next();
            char* end = nullptr;
            o.inclination_deg = std::strtod(value, &end);
            if (end == value || *end != '\0' || !std::isfinite(o.inclination_deg) ||
                o.inclination_deg < 0.0 || o.inclination_deg > 90.0) {
                std::fprintf(stderr, "--inclination must be a number from 0 to 90 degrees\n");
                std::exit(1);
            }
        }
        else if (a == "--res") {
            if (std::sscanf(next(), "%dx%d", &o.width, &o.height) != 2) { std::fprintf(stderr, "bad --res\n"); std::exit(1); }
        }
        else if (a == "--spp") o.spp = std::max(1, std::atoi(next()));
        else if (a == "--sky") o.sky = next();
        else if (a == "--disk") {
            const std::string mode = next();
            if (mode == "blackbody") o.disk.shading = DiskShading::Blackbody;
            else if (mode == "stripes") o.disk.shading = DiskShading::Stripes;
            else if (mode == "none") o.disk.enabled = false;
            else {
                std::fprintf(stderr, "bad --disk mode '%s' (expected blackbody, stripes or none)\n", mode.c_str());
                std::exit(1);
            }
        }
        else if (a == "--redshift") o.disk.redshift = true;
        else if (a == "--doppler") o.disk.doppler = true;
        else if (a == "--hits") o.hits_out = next();
        else if (a == "--disk-hit") {
            const std::string method = next();
            if (method == "linear") o.disk.hit_method = DiskHitMethod::Linear;
            else if (method == "bisection") o.disk.hit_method = DiskHitMethod::Bisection;
            else {
                std::fprintf(stderr, "--disk-hit expects linear or bisection\n");
                std::exit(1);
            }
        }
        else if (a == "--exposure") o.exposure = std::atof(next());
        else if (a == "--step") o.trace.step_scale = std::atof(next());
        else if (a == "--rmax") o.trace.r_escape = std::atof(next());
        else if (a == "--maxsteps") o.trace.max_steps = std::atoi(next());
        else if (a == "--threads") o.threads = std::atoi(next());
        else if (a == "--flatcam") o.flatcam = true;
        else if (a == "--fixed") { o.trace.adaptive = false; o.trace.fixed_dl = std::atof(next()); }
        else if (a == "--heatmap") o.heatmap_out = next();
        else if (a == "--heat-range") {
            if (std::sscanf(next(), "%lf,%lf", &o.heat_lo, &o.heat_hi) != 2) { std::fprintf(stderr, "bad --heat-range\n"); std::exit(1); }
        }
        else if (a == "--csv") o.csv_out = next();
        else if (a == "--gpu") {
            o.gpu = next();
            if (o.gpu != "mega" && o.gpu != "df64" && o.gpu != "wave" && o.gpu != "lut") {
                std::fprintf(stderr, "--gpu expects mega, df64, wave or lut\n");
                std::exit(1);
            }
        }
        else if (a == "--wave-budget") o.wave_budget = std::max(1, std::atoi(next()));
        else if (a == "--lut-size") {
            if (std::sscanf(next(), "%d,%d", &o.lut_n, &o.lut_m) != 2 || o.lut_n < 2 || o.lut_m < 4) {
                std::fprintf(stderr, "bad --lut-size (expected N,M)\n");
                std::exit(1);
            }
        }
        else if (a == "--repeat") o.repeat = std::max(1, std::atoi(next()));
        else if (a == "--bench-csv") o.bench_csv = next();
        else if (a == "-o") o.out = next();
        else if (a == "-h" || a == "--help") { usage(); std::exit(0); }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); std::exit(1); }
    }
    // Apply after parsing so --pos/--lookat ordering does not change the result.
    if (o.inclination_deg >= 0.0) {
        const double radius = length(o.pos);
        if (!std::isfinite(radius) || radius <= o.trace.r_horizon) {
            std::fprintf(stderr, "--inclination requires a camera distance outside the horizon\n");
            std::exit(1);
        }
        const double angle = o.inclination_deg * M_PI / 180.0;
        o.pos = Vec3(0, -radius * std::sin(angle), radius * std::cos(angle));
        o.lookat = Vec3(0, 0, 0);
        o.up = Vec3(0, 0, 1);
    }
    if (!o.gpu.empty() && !o.hits_out.empty()) {
        std::fprintf(stderr, "--hits is CPU only\n");
        std::exit(1);
    }
    if (!o.hits_out.empty() && o.spp != 1) {
        std::fprintf(stderr, "--hits requires --spp 1 so each row describes one ray\n");
        std::exit(1);
    }
    return o;
}

// ---------------------------------------------------------------- camera
// Pinhole camera: an orthonormal basis (right, cam_up, forward) built from
// pos / lookat / up. Pixel (px, py) maps to a point on an image plane one
// unit in front of the eye.
struct Camera {
    Vec3 pos, forward, right, cam_up;
    double tan_half_fov, aspect;

    Camera(const Options& o) {
        pos = o.pos;
        forward = normalize(o.lookat - o.pos);
        Vec3 up = o.up;
        if (length(cross(forward, up)) < 1e-6) up = Vec3(0, 1, 0);  // looking straight along up
        right = normalize(cross(forward, up));
        cam_up = cross(right, forward);
        tan_half_fov = std::tan(o.fov_deg * M_PI / 360.0);
        aspect = double(o.width) / o.height;
    }

    bool static_observer = true;

    // (sx, sy) are continuous pixel coordinates, (0,0) = top-left corner.
    Vec3 ray_dir(double sx, double sy, int W, int H) const {
        double ndc_x = (2.0 * sx / W - 1.0) * aspect * tan_half_fov;
        double ndc_y = (1.0 - 2.0 * sy / H) * tan_half_fov;
        Vec3 n = normalize(forward + right * ndc_x + cam_up * ndc_y);
        if (!static_observer) return n;
        // The pinhole gives a direction n in the *local frame* of an observer
        // hovering at radius r. Near the hole, local radial lengths are
        // stretched by 1/sqrt(1 - 1/r) compared with the coordinate r, so the
        // matching coordinate direction has its radial part scaled by
        // sqrt(1 - 1/r). With this, the shadow's angular radius comes out to
        // exactly sin(a) = (3*sqrt(3)/2 / r) * sqrt(1 - 1/r)  (Synge 1966).
        double r = length(pos);
        Vec3 rhat = pos / r;
        double nr = dot(n, rhat);
        Vec3 nt = n - rhat * nr;
        return normalize(rhat * (nr * std::sqrt(1.0 - 1.0 / r)) + nt);
    }
};

// ---------------------------------------------------------------- color output
static unsigned char to_srgb8(float lin) {
    lin = std::max(0.0f, lin);
    float s = lin <= 0.0031308f ? 12.92f * lin : 1.055f * std::pow(lin, 1.0f / 2.4f) - 0.055f;
    return (unsigned char)std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f);
}

static bool load_equirect(const std::string& path, EquirectMap& m) {
    int n;
    // stbi_loadf returns linear floats: LDR files (png/jpg) get their sRGB
    // gamma (2.2) removed automatically, and .hdr files are already linear.
    float* data = stbi_loadf(path.c_str(), &m.w, &m.h, &n, 3);
    if (!data) return false;
    m.rgb.assign(data, data + size_t(m.w) * m.h * 3);
    stbi_image_free(data);
    return true;
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
    Options opt = parse_args(argc, argv);

#ifdef _OPENMP
    if (opt.threads > 0) omp_set_num_threads(opt.threads);
    int nthreads = omp_get_max_threads();
#else
    int nthreads = 1;
#endif

    // Sky
    bool use_checker = (opt.sky == "checker");
    EquirectMap sky;
    if (!use_checker) {
        if (opt.sky == "stars") sky = make_procedural_stars();
        else if (!load_equirect(opt.sky, sky)) {
            std::fprintf(stderr, "could not load sky image '%s'\n", opt.sky.c_str());
            return 1;
        }
    }
    auto sample_sky = [&](const Vec3& d) { return use_checker ? checker_sky(d) : sky.sample(d); };

    Camera cam(opt);
    // Every pixel uses the same camera, so calculate its radius just once.
    const double camera_radius = length(cam.pos);
    if (opt.disk.redshift && (!std::isfinite(camera_radius) || camera_radius <= 1.0)) {
        std::fprintf(stderr, "--redshift needs a camera outside the horizon (radius > 1)\n");
        return 1;
    }
    cam.static_observer = !opt.flatcam;
    const int W = opt.width, H = opt.height;
    const int grid = std::max(1, (int)std::lround(std::sqrt((double)opt.spp)));
    const int spp = grid * grid;
    std::vector<Color> img(size_t(W) * H);
    std::vector<float> steps_px(size_t(W) * H);  // average RK4 steps per sample, per pixel
    struct HitRecord {
        int outcome = 0;  // 0 captured, 1 sky, 2 step limit, 3 disk
        Vec3 position;
        int steps = 0;
        int extra_steps = 0;
    };
    std::vector<HitRecord> hit_records;
    if (!opt.hits_out.empty()) hit_records.resize(size_t(W) * H);

    const DiskParams& disk = opt.disk;
    long n_captured = 0, n_escaped = 0, n_maxsteps = 0, n_disk = 0;
    long long total_steps = 0;
    long long total_hit_steps = 0;

    // One CPU frame. Returns the time of the ray-tracing loop only (not sky
    // generation/loading or PNG writing).
    auto render_cpu = [&]() -> double {
    long c_captured = 0, c_escaped = 0, c_maxsteps = 0, c_disk = 0;
    long long c_steps = 0, c_hit_steps = 0;
    auto t0 = std::chrono::steady_clock::now();

    // Rows are independent, so we parallelize over them. schedule(dynamic)
    // matters: rows through the shadow and photon ring take many more steps
    // than rows of empty sky, so a static split leaves threads idle.
    // The counters are combined with an OpenMP reduction: each thread keeps a
    // private copy and they are summed at the end (no locks or atomics).
#pragma omp parallel for schedule(dynamic, 1) \
    reduction(+ : c_captured, c_escaped, c_maxsteps, c_disk, c_steps, c_hit_steps)
    for (int py = 0; py < H; ++py) {
        for (int px = 0; px < W; ++px) {
            Color acc;
            long long pixel_steps = 0;
            for (int sy = 0; sy < grid; ++sy)
                for (int sx = 0; sx < grid; ++sx) {
                    double fx = px + (sx + 0.5) / grid, fy = py + (sy + 0.5) / grid;
                    RayState s{cam.pos, cam.ray_dir(fx, fy, W, H)};
                    const Vec3 angular_momentum = cross(s.x, s.v);
                    const double h2 = dot(angular_momentum, angular_momentum);
                    RayState end;
                    bool disk_hit = false;
                    Vec3 hit_position;
                    Vec3 hit_tangent;
                    int nsteps = 0;
                    int hit_steps = 0;
                    RayResult res = trace_ray(
                        s, opt.trace,
                        [&](const RayState& prev, const RayState& cur) {
                            if (!disk.enabled) return false;
                            disk_hit = intersect_disk(prev, cur, hit_position, disk, &hit_tangent,
                                                      ray_step_size(prev, opt.trace), h2, &hit_steps);
                            return disk_hit;  // Opaque disk: stop at the first valid hit.
                        }, &end,
                        &nsteps);
                    pixel_steps += nsteps;
                    c_hit_steps += hit_steps;
                    if (!hit_records.empty()) {
                        const int outcome = disk_hit ? 3 : (res == RayResult::Captured ? 0 :
                            (res == RayResult::Escaped ? 1 : 2));
                        hit_records[size_t(py) * W + px] = {outcome, hit_position, nsteps, hit_steps};
                    }
                    // Callback termination returns MaxSteps, so check the disk flag first.
                    if (disk_hit) {
                        acc += shade_disk(hit_position, disk, camera_radius, hit_tangent);
                        ++c_disk;
                    } else if (res == RayResult::Escaped) {
                        acc += sample_sky(normalize(end.v));
                        ++c_escaped;
                    } else if (res == RayResult::Captured) {
                        ++c_captured;  // black
                    } else {
                        ++c_maxsteps;  // black
                    }
                }
            size_t idx = size_t(py) * W + px;
            img[idx] = acc * float(opt.exposure / spp);
            steps_px[idx] = float(double(pixel_steps) / spp);
            c_steps += pixel_steps;
        }
    }

    double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    n_captured = c_captured; n_escaped = c_escaped; n_maxsteps = c_maxsteps; n_disk = c_disk;
    total_steps = c_steps; total_hit_steps = c_hit_steps;
    return t;
    };

    // ------------------------------------------------------------ GPU frame
    std::string backend = "cpu";
    double gpu_kernel_s = 0, lut_build_s = 0;
    int gpu_passes = 0;
    std::function<double()> render_frame = render_cpu;
#ifdef BLACKHOLE_HAVE_METAL
    std::unique_ptr<GpuRenderer> gpu;
    GpuParams gp{};
    GpuMode gmode = GpuMode::Mega;
    LutTable lut;
    if (!opt.gpu.empty()) {
        std::string err;
        gpu = GpuRenderer::create(err);
        if (!gpu) { std::fprintf(stderr, "GPU init failed: %s\n", err.c_str()); return 1; }
        backend = "gpu-" + opt.gpu;
        gmode = opt.gpu == "df64" ? GpuMode::DF64 : opt.gpu == "wave" ? GpuMode::Wavefront
              : opt.gpu == "lut" ? GpuMode::Lut : GpuMode::Mega;
        if (!use_checker) gpu->set_sky(sky.rgb.data(), sky.w, sky.h);

        auto split = [](double v, float& hi, float& lo) { hi = float(v); lo = float(v - double(hi)); };
        auto split3 = [&](const Vec3& v, float* hi, float* lo) {
            split(v.x, hi[0], lo[0]); split(v.y, hi[1], lo[1]); split(v.z, hi[2], lo[2]);
        };
        split3(cam.pos, gp.cam_pos, gp.cam_pos_lo);
        split3(cam.forward, gp.cam_fwd, gp.cam_fwd_lo);
        split3(cam.right, gp.cam_right, gp.cam_right_lo);
        split3(cam.cam_up, gp.cam_up, gp.cam_up_lo);
        split(cam.tan_half_fov, gp.tan_half_fov, gp.tan_half_fov_lo);
        split(cam.aspect, gp.aspect, gp.aspect_lo);
        gp.width = W; gp.height = H; gp.grid = grid; gp.static_observer = cam.static_observer;
        gp.adaptive = opt.trace.adaptive; gp.max_steps = opt.trace.max_steps;
        gp.step_scale = float(opt.trace.step_scale); gp.fixed_dl = float(opt.trace.fixed_dl);
        gp.dl_min = float(opt.trace.dl_min); gp.dl_max = float(opt.trace.dl_max);
        gp.r_horizon = float(opt.trace.r_horizon); gp.r_escape = float(opt.trace.r_escape);
        gp.disk_enabled = disk.enabled;
        gp.disk_shading = disk.shading == DiskShading::Blackbody ? 1 : 0;
        gp.disk_redshift = disk.redshift; gp.disk_doppler = disk.doppler;
        gp.disk_bisection = disk.hit_method == DiskHitMethod::Bisection;
        gp.disk_inner = float(disk.inner_radius); gp.disk_outer = float(disk.outer_radius);
        gp.disk_peak_T = float(disk.peak_temperature); gp.camera_radius = float(camera_radius);
        gp.sky_checker = use_checker; gp.sky_w = sky.w; gp.sky_h = sky.h;
        gp.exposure = float(opt.exposure);
        gp.budget = opt.wave_budget;

        // Launch-angle range the table must cover: alpha (angle from the outward
        // radial) is smallest/largest on the image border, unless the view
        // contains the radial direction itself (alpha = 0 or pi).
        double a_lo = M_PI, a_hi = 0.0;
        if (gmode == GpuMode::Lut) {
            const Vec3 rh = cam.pos / Real(camera_radius);
            auto take = [&](double sx, double sy) {
                const Vec3 d = cam.ray_dir(sx, sy, W, H);
                const double a = std::atan2(double(length(cross(d, rh))), double(dot(d, rh)));
                a_lo = std::min(a_lo, a); a_hi = std::max(a_hi, a);
            };
            for (int i = 0; i <= 4 * W; ++i) { take(i / 4.0, 0); take(i / 4.0, H); }
            for (int i = 0; i <= 4 * H; ++i) { take(0, i / 4.0); take(W, i / 4.0); }
            auto in_view = [&](const Vec3& n) {
                const double f = dot(n, cam.forward);
                if (f <= 0) return false;
                return std::fabs(dot(n, cam.right) / f) <= cam.aspect * cam.tan_half_fov &&
                       std::fabs(dot(n, cam.cam_up) / f) <= cam.tan_half_fov;
            };
            if (in_view(rh)) a_lo = 0.0;
            if (in_view(-rh)) a_hi = M_PI;
            const double pad = 1e-3 * (a_hi - a_lo) + 1e-5;
            a_lo = std::max(0.0, a_lo - pad);
            a_hi = std::min(M_PI, a_hi + pad);
        }

        render_frame = [&, a_lo, a_hi]() -> double {
            double t_lut = 0;
            if (gmode == GpuMode::Lut) {
                // Rebuilt every frame: the table depends on the camera radius, which
                // changes every frame in a flythrough. Its cost is part of the frame.
                auto t0 = std::chrono::steady_clock::now();
                build_lut(lut, camera_radius, a_lo, a_hi, opt.lut_n, opt.lut_m, 4 * M_PI, opt.trace);
                t_lut = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                gp.lut_n = lut.n; gp.lut_m = lut.m;
                gp.lut_a0 = float(lut.a0); gp.lut_a1 = float(lut.a1); gp.lut_phi_max = float(lut.phi_max);
            }
            GpuFrame f;
            std::string err;
            if (!gpu->render(gp, gmode, gmode == GpuMode::Lut ? &lut : nullptr, f, err)) {
                std::fprintf(stderr, "GPU render failed: %s\n", err.c_str());
                std::exit(1);
            }
            for (size_t i = 0; i < img.size(); ++i) {
                img[i] = {f.rgba[4 * i], f.rgba[4 * i + 1], f.rgba[4 * i + 2]};
                steps_px[i] = f.rgba[4 * i + 3];
            }
            n_captured = f.counts[0]; n_escaped = f.counts[1]; n_disk = f.counts[2]; n_maxsteps = f.counts[3];
            total_steps = 0;
            for (float st : steps_px) total_steps += (long long)std::llround(double(st) * spp);
            total_hit_steps = 0;
            gpu_kernel_s = f.gpu_s;
            lut_build_s = t_lut;
            gpu_passes = f.passes;
            return t_lut + f.wall_s;
        };
    }
#else
    if (!opt.gpu.empty()) { std::fprintf(stderr, "this build has no GPU backend (macOS/Metal only)\n"); return 1; }
#endif

    // With --repeat N: one untimed warm-up, then the median of N timed frames.
    std::vector<double> times;
    if (opt.repeat > 1) render_frame();
    for (int r = 0; r < opt.repeat; ++r) times.push_back(render_frame());
    std::vector<double> sorted_times = times;
    std::sort(sorted_times.begin(), sorted_times.end());
    double secs = sorted_times[sorted_times.size() / 2];
    const double min_secs = sorted_times.front();
    if (!opt.hits_out.empty()) {
        std::FILE* f = std::fopen(opt.hits_out.c_str(), "w");
        if (!f) {
            std::fprintf(stderr, "cannot write hit data: %s\n", opt.hits_out.c_str());
            return 1;
        }
        std::fprintf(f, "pixel,outcome,x,y,z,trace_steps,hit_steps\n");
        for (size_t i = 0; i < hit_records.size(); ++i) {
            const HitRecord& h = hit_records[i];
            std::fprintf(f, "%zu,%d,%.17g,%.17g,%.17g,%d,%d\n", i, h.outcome,
                         h.position.x, h.position.y, h.position.z, h.steps, h.extra_steps);
        }
        std::fclose(f);
    }

    std::vector<unsigned char> out(size_t(W) * H * 3);
    for (size_t i = 0; i < img.size(); ++i) {
        out[3 * i + 0] = to_srgb8(img[i].r);
        out[3 * i + 1] = to_srgb8(img[i].g);
        out[3 * i + 2] = to_srgb8(img[i].b);
    }
    if (!stbi_write_png(opt.out.c_str(), W, H, 3, out.data(), W * 3)) {
        std::fprintf(stderr, "failed to write %s\n", opt.out.c_str());
        return 1;
    }

    const std::string mode = opt.trace.adaptive ? "adaptive" : "fixed";
    const double step_param = opt.trace.adaptive ? opt.trace.step_scale : opt.trace.fixed_dl;
    long total = n_captured + n_escaped + n_maxsteps + n_disk;
    double steps_per_sec = total_steps / secs;
    double mean_steps = double(total_steps) / total;
    std::printf("disk refinement: %lld extra RK4 steps, %.3f extra steps/ray, %.3f total force evaluations/ray\n",
                total_hit_steps, double(total_hit_steps) / total,
                4.0 * (total_steps + total_hit_steps) / total);
    float max_px_steps = *std::max_element(steps_px.begin(), steps_px.end());

    if (!opt.heatmap_out.empty()) {
        char title[64];
        std::snprintf(title, sizeof title, "%s %g", opt.trace.adaptive ? "ADAPT" : "FIXED", step_param);
        int hw;
        std::vector<uint8_t> hm = heatmap::render(steps_px, W, H, opt.heat_lo, opt.heat_hi, title, hw);
        if (!stbi_write_png(opt.heatmap_out.c_str(), hw, H, 3, hm.data(), hw * 3)) {
            std::fprintf(stderr, "failed to write %s\n", opt.heatmap_out.c_str());
            return 1;
        }
        std::printf("wrote heatmap %s\n", opt.heatmap_out.c_str());
    }

    if (!opt.csv_out.empty()) {
        std::FILE* probe = std::fopen(opt.csv_out.c_str(), "r");
        bool need_header = true;
        if (probe) { need_header = std::fgetc(probe) == EOF; std::fclose(probe); }
        std::FILE* f = std::fopen(opt.csv_out.c_str(), "a");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", opt.csv_out.c_str()); return 1; }
        if (need_header)
            std::fprintf(f, "width,height,spp,threads,step_mode,step_param,render_s,total_steps,"
                            "steps_per_s,mean_steps_per_ray,max_steps_pixel,captured_pct,maxstep_rays\n");
        std::fprintf(f, "%d,%d,%d,%d,%s,%g,%.4f,%lld,%.4e,%.1f,%.0f,%.3f,%ld\n", W, H, spp, nthreads,
                     mode.c_str(), step_param, secs, total_steps, steps_per_sec, mean_steps,
                     max_px_steps, 100.0 * n_captured / total, n_maxsteps);
        std::fclose(f);
    }

    if (!opt.bench_csv.empty()) {
        std::FILE* probe = std::fopen(opt.bench_csv.c_str(), "r");
        bool need_header = true;
        if (probe) { need_header = std::fgetc(probe) == EOF; std::fclose(probe); }
        std::FILE* f = std::fopen(opt.bench_csv.c_str(), "a");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", opt.bench_csv.c_str()); return 1; }
        if (need_header)
            std::fprintf(f, "backend,width,height,spp,threads,step_mode,step_param,disk,repeats,"
                            "median_s,min_s,gpu_kernel_s,lut_build_s,passes,mean_steps_per_ray,"
                            "captured_pct,maxstep_rays,image\n");
        const char* disk_desc = !disk.enabled ? "none"
            : (disk.shading == DiskShading::Stripes ? "stripes" : "blackbody");
        std::fprintf(f, "%s,%d,%d,%d,%d,%s,%g,%s,%d,%.5f,%.5f,%.5f,%.5f,%d,%.1f,%.3f,%ld,%s\n",
                     backend.c_str(), W, H, spp, backend == "cpu" ? nthreads : 0, mode.c_str(),
                     step_param, disk_desc, opt.repeat, secs, min_secs, gpu_kernel_s, lut_build_s,
                     gpu_passes, mean_steps, 100.0 * n_captured / total, n_maxsteps, opt.out.c_str());
        std::fclose(f);
    }

    if (backend == "cpu")
        std::printf("wrote %s  (%dx%d, %d spp, %d threads, %s step %g)  %.3f s\n", opt.out.c_str(), W, H,
                    spp, nthreads, mode.c_str(), step_param, secs);
    else
        std::printf("wrote %s  (%dx%d, %d spp, %s, %s step %g)  %.4f s  (GPU kernels %.4f s%s)\n",
                    opt.out.c_str(), W, H, spp, backend.c_str(), mode.c_str(), step_param, secs,
                    gpu_kernel_s, lut_build_s > 0 ? ", incl. table build" : "");
    if (lut_build_s > 0) std::printf("lookup table: built in %.4f s\n", lut_build_s);
    if (gpu_passes > 0) std::printf("wavefront: %d passes\n", gpu_passes);
    std::printf("rays: %ld captured (%.2f%%), %ld escaped, %ld hit disk, %ld hit max steps\n", n_captured,
                100.0 * n_captured / total, n_escaped, n_disk, n_maxsteps);
    std::printf("steps: %lld total, %.1f per ray, %.3g steps/s\n", total_steps, mean_steps,
                steps_per_sec);
    return 0;
}
