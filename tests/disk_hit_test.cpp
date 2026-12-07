#include "disk.h"
#include <cassert>
#include <iostream>

int main() {
    DiskParams linear, refined;
    refined.hit_method = DiskHitMethod::Bisection;
    // One curved step crosses the disk. Compare it to many tiny RK4 steps.
    RayState start{{5, 0, 0.2}, {0.3, 0.7, -0.8}};
    Vec3 angular = cross(start.x, start.v);
    double h2 = dot(angular, angular);
    RayState end = start;
    rk4_step(end, h2, 0.5);
    Vec3 line_hit, curve_hit, reference_hit, tangent;
    int extra = 0;
    assert(intersect_disk(start, end, line_hit, linear, &tangent, 0.5, h2));
    assert(intersect_disk(start, end, curve_hit, refined, &tangent, 0.5, h2, &extra));
    assert(extra > 0 && extra <= 24);
    RayState reference = start;
    bool found = false;
    for (int i = 0; i < 100000; ++i) {
        RayState previous = reference;
        rk4_step(reference, h2, 1e-5);
        if (intersect_disk(previous, reference, reference_hit, linear)) {
            found = true;
            break;
        }
    }
    assert(found);
    double line_error = length(line_hit - reference_hit);
    double curve_error = length(curve_hit - reference_hit);
    std::cout << "Single crossing: linear error " << line_error
              << ", bisection error " << curve_error << '\n';
    assert(curve_error < line_error);
    assert(curve_error < 1e-5);

    // Endpoint, same-side and coplanar cases need no extra RK4 evaluations.
    extra = 0;
    RayState a{{5,0,1},{0,0,-1}}, b{{5,0,0},{0,0,-1}};
    assert(intersect_disk(a,b,curve_hit,refined,&tangent,1,0,&extra));
    assert(extra == 0 && curve_hit.z == 0);
    assert(!intersect_disk(b,b,curve_hit,refined,&tangent,1,0,&extra));
    assert(!intersect_disk(a,a,curve_hit,refined,&tangent,1,0,&extra));
    // Crossing the central hole must not stop later disk crossings.
    a.x = {2,0,1}; b.x = {2,0,-1};
    assert(!intersect_disk(a,b,curve_hit,refined,&tangent,2,0,&extra));
    a.x = {5,0,1}; b.x = {5,0,-1};
    assert(intersect_disk(a,b,curve_hit,refined,&tangent,2,0,&extra));
    // Also handle below-to-above crossings.
    a = {{5,0,-1},{0,0,1}}; b = {{5,0,1},{0,0,1}};
    assert(intersect_disk(a,b,curve_hit,refined,&tangent,2,0,&extra));
    assert(std::abs(curve_hit.x-5) < 1e-12);
}
