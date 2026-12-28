// Copyright (c) 2026, SBEL GPU Development Team
// SPDX-License-Identifier: BSD-3-Clause
#include <cmath>
#include <iostream>

#include "DEM/API.h"

using namespace deme;

// A torque-free symmetric top precesses in its body frame when spun off a principal axis.
int main() {
    DEMSolver solver(1);
    solver.SetVerbosity("ERROR");
    solver.InstructBoxDomainDimension(2, 2, 2);
    solver.SetTimeStepSize(1e-4);
    solver.SetCDUpdateFreq(1);
    solver.SetInitBinNumTarget(16);
    solver.SetGravitationalAcceleration(make_float3(0, 0, 0));
    auto mat = solver.LoadMaterial({{"E", 1e5f}, {"nu", .25f}, {"CoR", .5f}, {"mu", 0.f}, {"Crr", 0.f}});

    // Two touching solid spheres of total mass 1 kg. The parallel-axis contribution is zero along local z.
    const float radius = .1f;
    const float axial = .4f * radius * radius;
    const float transverse = axial + radius * radius;
    auto top = solver.LoadClumpType(1.f, make_float3(transverse, transverse, axial), {radius, radius},
                                    {make_float3(0, 0, -radius), make_float3(0, 0, radius)}, mat);
    auto body = solver.AddClumps(top, make_float3(0, 0, 0));
    const float3 initial = make_float3(1, 0, 7);
    body->SetAngVel(initial);
    auto tracker = solver.Track(body);
    solver.Initialize();
    solver.DoDynamicsThenSync(.1);

    // Euler's torque-free equations keep wz constant and rotate (wx, wy) at -5 rad/s for this top.
    const double time = solver.GetSimTime();
    const double phase = (axial - transverse) / transverse * initial.z * time;
    const double expected_x = initial.x * std::cos(phase);
    const double expected_y = initial.x * std::sin(phase);
    const float3 actual = tracker->AngVelLocal();
    // Allow first-order integration error at this step size while resolving the ~0.48 rad/s change in wy.
    constexpr double tolerance = 1e-3;
    const bool pass = std::abs(time - .1) < 2e-4 && std::abs(actual.x - expected_x) < tolerance &&
                      std::abs(actual.y - expected_y) < tolerance && std::abs(actual.z - initial.z) < tolerance;
    std::cout << (pass ? "PASS" : "FAIL") << " torque-free rotation at t=" << time << " s, local omega (rad/s)"
              << " expected (" << expected_x << ", " << expected_y << ", " << initial.z << "), got (" << actual.x
              << ", " << actual.y << ", " << actual.z << ")\n";
    return pass ? 0 : 1;
}
