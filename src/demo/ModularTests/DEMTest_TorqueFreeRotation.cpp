// Copyright (c) 2026, SBEL GPU Development Team
// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "DEM/API.h"
#include "kernel/DEMHelperKernels.cuh"

using namespace deme;

namespace {
// Use a positive comparison so non-finite values always fail the test.
void near(float3 actual, float3 expected, float tolerance, const char* quantity) {
    if (!(length(actual - expected) <= tolerance)) {
        std::cerr << quantity << " expected (" << expected.x << ", " << expected.y << ", " << expected.z << "), got ("
                  << actual.x << ", " << actual.y << ", " << actual.z << ")\n";
        throw std::runtime_error(quantity);
    }
}

// Check all velocity pass-on strategies against the same analytical symmetric-top solution.
// The first run uses the solver defaults and also checks long-term invariants for a triaxial body.
void run(const std::string& scheme, bool jit_moi, bool gyro) {
    DEMSolver solver(1);
    solver.SetVerbosity("ERROR");
    solver.InstructBoxDomainDimension(8, 8, 8);
    constexpr double step = 1e-4;
    solver.SetTimeStepSize(step);
    solver.SetCDUpdateFreq(1);
    solver.SetInitBinNumTarget(16);
    solver.SetGravitationalAcceleration(make_float3(0, 0, 0));
    solver.SetJitifyMassProperties(jit_moi);
    if (!scheme.empty()) {
        solver.SetIntegrator(scheme);
        solver.SetUseGyroscopicTerm(gyro);
    }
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

    // Both isotropic inertia and principal-axis spin must give exactly zero gyroscopic coupling.
    auto sphere = solver.LoadSphereType(1.f, radius, mat);
    auto ball = solver.AddClumps(sphere, make_float3(1, 0, 0));
    ball->SetAngVel(initial);
    auto ball_tracker = solver.Track(ball);
    auto aligned = solver.AddClumps(top, make_float3(2, 0, 0));
    aligned->SetAngVel(make_float3(0, 0, 7));
    auto aligned_tracker = solver.Track(aligned);

    // Prescribe x and z starting from rest. The y equation receives -5 from gyro, +3 from
    // the family, and a one-step +8 from the tracker. Prescribed axes ignore accelerations.
    auto driven = solver.AddClumps(top, make_float3(-1, 0, 0));
    driven->SetFamily(1);
    solver.SetFamilyPrescribedAngVel(1, "1", "none", "7", false);
    solver.AddFamilyPrescribedAngAcc(1, "2", "3", "4");
    auto driven_tracker = solver.Track(driven);

    // Three isotropic members form a symmetric top about their central master.
    const float offset = .25f;
    auto group = solver.LoadCombinedClumpType({sphere, sphere, sphere},
                                              {make_float3(0), make_float3(0, 0, offset), make_float3(0, 0, -offset)});
    auto combined = solver.Track(solver.AddCombinedFromTemplate(group, make_float3(-2, 0, 0)));

    // Explicit principal moments decouple the inertia test from contact geometry.
    const float3 inertia = make_float3(.03f, .04f, .05f);
    const float3 spin = make_float3(1, 2, 7);
    auto asymmetric = solver.LoadClumpType(1.f, inertia, {radius}, {make_float3(0)}, mat);
    auto tumbler = solver.AddClumps(asymmetric, make_float3(0, 2, 0));
    tumbler->SetAngVel(spin);
    auto tumbling = solver.Track(tumbler);

    solver.Initialize();
    combined->SetAngVel(initial);
    driven_tracker->AddAngAcc(make_float3(0, 8, 0));
    solver.DoDynamicsThenSync(.1);
    const double time = solver.GetSimTime();
    if (!(std::abs(time - .1) < 2 * step))
        throw std::runtime_error("unexpected elapsed time");

    // Euler's torque-free equations keep wz constant and rotate (wx, wy) at -5 rad/s for this top.
    const auto solution = [&](double iz, double ix) {
        const double phase = gyro ? (iz - ix) / ix * initial.z * time : 0.;
        return make_float3(std::cos(phase), std::sin(phase), initial.z);
    };
    const auto actual = tracker->AngVelLocal();
    near(actual, solution(axial, transverse), 1e-3f, "free top");
    near(tracker->ContactAngAccLocal(), make_float3(0), 0.f, "contact angular acceleration");
    near(ball_tracker->AngVelLocal(), initial, 0.f, "sphere");
    near(aligned_tracker->AngVelLocal(), make_float3(0, 0, 7), 0.f, "principal axis");
    near(driven_tracker->AngVelLocal(), make_float3(1, (gyro ? -2 : 3) * time + 8 * step, 7), 2e-5f, "driven top");
    const float3 group_spin = solution(3 * axial, 3 * axial + 2 * offset * offset);
    near(combined->AngVelLocal(), group_spin, 1e-3f, "combined master");
    near(combined->AngVelLocal(1), group_spin, 1e-3f, "combined member");

    // Extended Taylor uses the midpoint spin for the quaternion. Its normalized quaternion
    // increment is the Cayley rotation paired with the implicit midpoint momentum update.
    if (scheme.empty()) {
        const float3 momentum = inertia * spin;
        const float twice_energy = dot(spin, momentum);
        float max_energy_error = 0.f;
        float max_momentum_error = 0.f;
        solver.SetTimeStepSize(.005);
        for (int sample = 0; sample < 10; ++sample) {
            solver.DoDynamicsThenSync(1.);
            const float3 w = tumbling->AngVelLocal();
            float3 angular_momentum = inertia * w;
            const float energy_error = std::abs(dot(w, angular_momentum) / twice_energy - 1.f);
            applyOriQToVector3(angular_momentum, tumbling->OriQ());
            const float momentum_error = length(angular_momentum - momentum) / length(momentum);
            if (!(energy_error < 1e-4f && momentum_error < 1e-4f))
                throw std::runtime_error("rotational energy or global angular momentum drift");
            max_energy_error = std::max(max_energy_error, energy_error);
            max_momentum_error = std::max(max_momentum_error, momentum_error);
        }
        std::cout << "Peak relative errors over 10 seconds, energy=" << max_energy_error
                  << ", global angular momentum=" << max_momentum_error << std::endl;
    }
    std::cout << "PASS torque-free rotation, " << (scheme.empty() ? "default" : scheme) << ", JIT MOI=" << jit_moi
              << ", gyro=" << gyro << ", local omega at t=" << time << " (" << actual.x << ", " << actual.y << ", "
              << actual.z << ")" << std::endl;
}
}  // namespace

int main() {
    try {
        run("", true, true);
        run("forward_euler", false, true);
        run("centered_difference", true, true);
        run("extended_taylor", false, false);
    } catch (const std::exception& e) {
        std::cerr << "FAIL torque-free rotation: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
