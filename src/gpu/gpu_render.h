#pragma once
// Plain C++ interface to the Metal backend (implemented in gpu_metal.mm), so
// main.cpp never sees Objective-C.

#include "gpu_shared.h"

#include <memory>
#include <string>
#include <vector>

enum class GpuMode {
    Mega,       // one thread per pixel, float
    DF64,       // one thread per pixel, emulated double (float-float)
    Wavefront,  // bounded passes with compaction of the live rays
    Lut,        // precomputed deflection table, no per-pixel integration
};

// Table for GpuMode::Lut, built on the CPU by build_lut() in lut.h.
struct LutTable {
    int n = 0, m = 0;
    double a0 = 0, a1 = 0, phi_max = 0;
    std::vector<float> meta;  // 4 floats per launch angle: phi_end, psi_end, fate, 0
    std::vector<float> u;     // n * m samples of 1/r
};

struct GpuFrame {
    std::vector<float> rgba;  // per pixel: linear RGB (exposure applied) and mean steps/sample
    long counts[4] = {0, 0, 0, 0};  // captured, escaped, disk, max-steps (per sample)
    double gpu_s = 0;   // sum of command-buffer GPU execution times
    double wall_s = 0;  // CPU wall clock from first encode to last completion
    int passes = 0;     // wavefront: number of step passes
};

class GpuRenderer {
public:
    // Returns nullptr (and sets err) if there is no Metal device or the shaders fail to compile.
    static std::unique_ptr<GpuRenderer> create(std::string& err);
    virtual ~GpuRenderer() = default;
    virtual std::string device_name() const = 0;
    // Upload an equirect sky of w x h linear RGB floats. Not needed for the checker sky.
    virtual void set_sky(const float* rgb, int w, int h) = 0;
    virtual bool render(const GpuParams& p, GpuMode mode, const LutTable* lut, GpuFrame& out,
                        std::string& err) = 0;
};
