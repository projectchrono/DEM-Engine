// Copyright (c) 2026, SBEL GPU Development Team
// SPDX-License-Identifier: BSD-3-Clause

#include "DEM/API.h"

#include <cmath>
#include <iostream>
#include <string>

using namespace deme;

// DoDynamics must make the number of steps the user asked for, although the workers store the timestep as a float while
// the requested duration is a double. The count is read from the simulation time, which grows by the stored timestep.
int main() {
    DEMSolver solver;
    solver.SetVerbosity("ERROR");
    solver.InstructBoxDomainDimension(2., 2., 2.);
    solver.SetGravitationalAcceleration(make_float3(0.f));
    auto material = solver.LoadMaterial({{"E", 1.e7f}, {"nu", 0.3f}, {"CoR", 0.5f}});
    auto sphere = solver.LoadSphereType(1.f, 0.05f, material);
    solver.AddClumps(sphere, make_float3(0.f));
    solver.SetTimeStepSize(1.e-5);
    solver.Initialize();

    bool passed = true;
    // As a float, 1e-6, 5e-6, 1e-5 and 1e-4 become smaller, and 3e-6 and 2e-3 become larger.
    for (const double step : {1.e-6, 3.e-6, 5.e-6, 1.e-5, 1.e-4, 2.e-3}) {
        solver.DoDynamicsThenSync(0.0);
        solver.UpdateStepSize(step);
        const auto check = [&](const std::string& request, long long expected, const auto& advance) {
            const double before = solver.GetSimTime();
            advance();
            const long long made =
                std::llround((solver.GetSimTime() - before) / static_cast<double>(static_cast<float>(step)));
            if (made != expected) {
                std::cerr << "FAIL: timestep " << step << ", " << request << " made " << made << " step(s) instead of "
                          << expected << "\n";
                passed = false;
            }
        };
        check("DoStepDynamics()", 1, [&]() { solver.DoStepDynamics(); });
        for (const int n : {1, 2, 7, 100, 3000}) {
            check("DoDynamics(" + std::to_string(n) + " * step)", n, [&]() { solver.DoDynamics(n * step); });
        }
        // Durations that the user keeps as floats, e.g., a frame time.
        check("DoDynamics((float)step)", 1, [&]() { solver.DoDynamics(static_cast<float>(step)); });
        check("DoDynamics((float)(100 * step))", 100, [&]() { solver.DoDynamics(static_cast<float>(100 * step)); });
        // Any other duration is still rounded up to whole steps.
        check("DoDynamics(0.5 * step)", 1, [&]() { solver.DoDynamics(0.5 * step); });
        check("DoDynamics(2.01 * step)", 3, [&]() { solver.DoDynamics(2.01 * step); });
        check("DoDynamics(0)", 0, [&]() { solver.DoDynamics(0.0); });
    }
    std::cout << (passed ? "PASS" : "FAIL") << ": number of steps made by DoDynamics" << std::endl;
    return passed ? 0 : 1;
}
