//  Copyright (c) 2021, SBEL GPU Development Team
//  Copyright (c) 2021, University of Wisconsin - Madison
//
// SPDX-License-Identifier: BSD-3-Clause

// =============================================================================
// Hopper discharge with analytical sphere particles and low-poly mesh cylinders.
// Cylinders have a regular 32-sided cross section, centered flat-end fans, and 128 triangles each.
// Spheres and cylinders settle together above a fixed mesh plug. Disabling the
// plug's contacts and output opens the outlet for discharge into the lower bin.
// Run with --smoke-test for a small bed and a short, self-checking discharge.
// =============================================================================

#include "DEM/API.h"
#include "DEM/utils/Samplers.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace deme;

int main(int argc, char* argv[]) {
    const bool smoke_test = argc == 2 && std::string(argv[1]) == "--smoke-test";
    if (argc > 1 && !smoke_test) {
        std::cout << "Usage: DEMdemo_HopperSphereMeshedCylinder [--smoke-test]" << std::endl;
        return std::string(argv[1]) == "--help" ? 0 : 1;
    }
    std::cout << "==== DEME demo/test: DEMdemo_HopperSphereMeshedCylinder ====" << std::endl;

    DEMSolver DEMSim;
    DEMSim.UseFrictionalHertzianModel();
    DEMSim.SetVerbosity("INFO");
    DEMSim.SetOutputFormat("CSV");
    DEMSim.SetOutputContent(OUTPUT_CONTENT::XYZ | OUTPUT_CONTENT::VEL | OUTPUT_CONTENT::FAMILY);
    DEMSim.SetMeshOutputFormat("VTK");
    // Attach each triangle's owner family so cylinders, hopper walls, and the gate can be colored separately.
    DEMSim.SetMeshOutputContent({"FAMILY"});
    DEMSim.SetNoForceRecord();
    // Cylinders collide with spheres, other cylinders, the mesh gate, and analytical bin walls.
    DEMSim.SetMeshUniversalContact(true);
    DEMSim.SetMeshParticlesLowPoly(true);
    // Keep a short, fixed contact-detection update interval during settling and discharge. This allows
    // asynchronous overlap while limiting look-ahead margin growth and the resulting candidate triangle pairs.
    // Disable adaptation so the interval stays at 3 rather than growing as the solver tunes its workload.
    DEMSim.SetCDUpdateFreq(3);
    DEMSim.DisableAdaptiveUpdateFreq();

    const size_t total_cylinders = smoke_test ? 24 : 5250;
    const size_t total_spheres = smoke_test ? 16 : 3500;
    const double radius_cylinder = 0.002;
    const double cylinder_length = 0.008;
    const double density_cylinder = 1128;
    const double radius_sphere = 0.003;
    const double density_sphere = 1592;
    const double step_size = 5e-6;
    const double hopper_width = 0.04;
    const double gate_width = 0.1295;
    constexpr unsigned int cylinder_family = 100;
    constexpr unsigned int sphere_family = 99;
    constexpr unsigned int fixed_family = 10;
    constexpr unsigned int closed_gate_family = 3;
    constexpr unsigned int disabled_gate_family = 4;

    const float E = 1e6;
    const float CoR = 0.3;
    const float mu = 0.4;
    const float Crr = 0.2;
    const float Cspin = 0.4;
    auto mat_flume = DEMSim.LoadMaterial({{"E", E}, {"nu", 0.3}, {"CoR", CoR}});
    auto mat_walls = DEMSim.LoadMaterial({{"E", E}, {"nu", 0.3}, {"CoR", CoR}});
    auto mat_spheres =
        DEMSim.LoadMaterial({{"E", E}, {"nu", 0.3}, {"CoR", CoR}, {"mu", mu}, {"Crr", Crr}, {"Cspin", Cspin}});
    auto mat_cylinders =
        DEMSim.LoadMaterial({{"E", E}, {"nu", 0.3}, {"CoR", CoR}, {"mu", mu}, {"Crr", Crr}, {"Cspin", Cspin}});
    // Apply the wall/flume contact coefficients to both particle materials.
    for (const auto& wall : {mat_walls, mat_flume}) {
        for (const auto& particle : {mat_spheres, mat_cylinders}) {
            DEMSim.SetMaterialPropertyPair("CoR", wall, particle, CoR);
            DEMSim.SetMaterialPropertyPair("mu", wall, particle, mu);
            DEMSim.SetMaterialPropertyPair("Crr", wall, particle, Crr);
            DEMSim.SetMaterialPropertyPair("Cspin", wall, particle, Cspin);
        }
    }

    DEMSim.InstructBoxDomainDimension({-0.10, 0.10}, {-0.02, 0.02}, {-0.50, 1.0});
    DEMSim.InstructBoxDomainBoundingBC("top_open", mat_walls);
    DEMSim.SetTimeStepSize(step_size);
    DEMSim.SetGravitationalAcceleration(make_float3(0, 0, -9.81));
    DEMSim.SetMaxVelocity(25.);
    DEMSim.SetFamilyFixed(fixed_family);
    DEMSim.SetFamilyFixed(closed_gate_family);
    // Keep the disabled plug stationary, non-contacting, and absent from output for every family in the solver.
    DEMSim.SetFamilyFixed(disabled_gate_family);
    DEMSim.DisableFamilyOutput(disabled_gate_family);
    for (unsigned int family = 0; family < NUM_AVAL_FAMILIES; family++) {
        DEMSim.DisableContactBetweenFamilies(disabled_gate_family, family);
    }

    // The three rectangular mesh pieces form the hopper floor and its removable central plug.
    const auto funnel_file = GetDEMEDataFile("mesh/funnel_left.obj");
    const float4 funnel_rotation = make_float4(std::sqrt(0.5f), 0, 0, std::sqrt(0.5f));
    auto left = DEMSim.AddWavefrontMeshObject(funnel_file, mat_flume);
    left->SetContactRadius(0.f);  // Container geometry retains zero contact curvature.
    left->Move(make_float3(-hopper_width / 2, 0, -0.01), funnel_rotation);
    left->SetFamily(fixed_family);
    auto right = DEMSim.AddWavefrontMeshObject(funnel_file, mat_flume);
    right->SetContactRadius(0.f);  // Container geometry retains zero contact curvature.
    right->Move(make_float3(gate_width + hopper_width / 2, 0, -0.01), funnel_rotation);
    right->SetFamily(fixed_family);
    auto gate = DEMSim.AddWavefrontMeshObject(funnel_file, mat_flume);
    gate->SetContactRadius(0.f);  // Container geometry retains zero contact curvature.
    gate->Move(make_float3(gate_width / 2, 0, -0.011), funnel_rotation);
    gate->SetFamily(closed_gate_family);
    auto gate_tracker = DEMSim.Track(gate);
    // The floor pieces overlap the closed gate; their mutual contacts do not contribute to the bed dynamics.
    DEMSim.DisableContactBetweenFamilies(fixed_family, closed_gate_family);
    DEMSim.DisableContactBetweenFamilies(fixed_family, fixed_family);

    // The template is centered on its principal axes, with its long axis along X.
    // Explicit circular-cylinder mass properties describe the nominal particle dimensions and density.
    auto cylinder_type = DEMSim.LoadMeshType(GetDEMEDataFile("mesh/cyl_x_r1_h2_32sides.obj"), mat_cylinders, false);
    cylinder_type->Scale(make_float3(cylinder_length / 2, radius_cylinder, radius_cylinder));
    const float cylinder_mass = PI * radius_cylinder * radius_cylinder * cylinder_length * density_cylinder;
    const float axial_moi = 0.5 * cylinder_mass * radius_cylinder * radius_cylinder;
    const float transverse_moi =
        cylinder_mass * (3 * radius_cylinder * radius_cylinder + cylinder_length * cylinder_length) / 12;
    cylinder_type->SetMass(cylinder_mass);
    cylinder_type->SetMOI(make_float3(axial_moi, transverse_moi, transverse_moi));
    cylinder_type->SetConvex(true);
    cylinder_type->SetFamily(cylinder_family);

    const float sphere_mass = 4. / 3. * PI * radius_sphere * radius_sphere * radius_sphere * density_sphere;
    auto sphere_type = DEMSim.LoadSphereType(sphere_mass, radius_sphere, mat_spheres);

    // Build the complete bed before Initialize so mesh topology and mass tables are available during JIT compilation.
    // Bounding-sphere spacing leaves gaps for every cylinder orientation. Sorting fills the lower layers first.
    const float half_width = smoke_test ? 0.02f : 0.10f;
    const float half_depth = smoke_test ? 0.013f : 0.02f;
    const float cylinder_bound = std::sqrt(cylinder_length * cylinder_length / 4 + radius_cylinder * radius_cylinder);
    const float cylinder_spacing = 2.2f * cylinder_bound;
    GridSampler cylinder_sampler(cylinder_spacing);
    auto cylinder_positions = cylinder_sampler.SampleBox(
        make_float3(0, 0, 0.41),
        make_float3(half_width - cylinder_spacing / 2, half_depth - cylinder_spacing / 2, 0.39));
    std::stable_sort(cylinder_positions.begin(), cylinder_positions.end(),
                     [](const float3& a, const float3& b) { return a.z < b.z; });
    if (cylinder_positions.size() < total_cylinders) {
        DEME_ERROR("Cylinder loading region is too small for %zu particles.", total_cylinders);
    }
    cylinder_positions.resize(total_cylinders);
    // Normalizing four independent Gaussian samples gives uniform rotations; a fixed seed keeps runs reproducible.
    std::mt19937 orientation_rng(42);
    std::normal_distribution<float> orientation_component(0.f, 1.f);
    std::shared_ptr<DEMTracker> first_cylinder_tracker;
    for (const auto& pos : cylinder_positions) {
        auto cylinder = DEMSim.AddMeshFromTemplate(cylinder_type, pos);
        float4 orientation;
        float norm;
        do {
            orientation = make_float4(orientation_component(orientation_rng), orientation_component(orientation_rng),
                                      orientation_component(orientation_rng), orientation_component(orientation_rng));
            norm = std::sqrt(orientation.x * orientation.x + orientation.y * orientation.y +
                             orientation.z * orientation.z + orientation.w * orientation.w);
        } while (norm == 0.f);
        cylinder->SetInitQuat(
            make_float4(orientation.x / norm, orientation.y / norm, orientation.z / norm, orientation.w / norm));
        if (!first_cylinder_tracker) {
            first_cylinder_tracker = DEMSim.Track(cylinder);
        }
    }

    // Place analytical spheres above the cylinders with a gap; both particle types move from the first step.
    const float sphere_bottom = cylinder_positions.back().z + cylinder_bound + radius_sphere + 0.01;
    const float sphere_top = 0.95f;
    GridSampler sphere_sampler(2.2 * radius_sphere);
    auto sphere_positions =
        sphere_sampler.SampleBox(make_float3(0, 0, (sphere_bottom + sphere_top) / 2),
                                 make_float3(half_width - 1.1 * radius_sphere, half_depth - 1.1 * radius_sphere,
                                             (sphere_top - sphere_bottom) / 2));
    std::stable_sort(sphere_positions.begin(), sphere_positions.end(),
                     [](const float3& a, const float3& b) { return a.z < b.z; });
    if (sphere_positions.size() < total_spheres) {
        DEME_ERROR("Sphere loading region is too small for %zu particles.", total_spheres);
    }
    sphere_positions.resize(total_spheres);
    auto spheres = DEMSim.AddClumps(sphere_type, sphere_positions);
    spheres->SetFamily(sphere_family);
    spheres->SetVel(make_float3(0, 0, -0.8));
    auto max_speed = DEMSim.CreateInspector("max_absv");
    DEMSim.Initialize();

    // Mesh instances were added consecutively; a single bulk velocity update initializes their downward motion.
    const auto first_cylinder = first_cylinder_tracker->GetOwnerID();
    DEMSim.SetOwnerVelocity(first_cylinder, std::vector<float3>(total_cylinders, make_float3(0, 0, -0.8)));
    const float gate_initial_z = gate_tracker->Pos().z;
    std::cout << "Particles: " << total_cylinders << " meshed cylinders (" << cylinder_type->GetNumTriangles()
              << " triangles each), " << total_spheres << " analytical spheres" << std::endl;

    auto out_dir = std::filesystem::current_path() / "DemoOutput_HopperSphereMeshedCylinder";
    if (smoke_test) {
        out_dir += "_smoke";
    }
    std::filesystem::create_directories(out_dir);
    unsigned int frame = 0;
    double elapsed = 0;
    // Write matching CSV and VTK frames through every phase; the disabled plug is filtered from mesh output.
    auto write_frame = [&]() {
        char sphere_file[100], mesh_file[100];
        std::snprintf(sphere_file, sizeof(sphere_file), "DEMdemo_spheres_%04u.csv", frame);
        std::snprintf(mesh_file, sizeof(mesh_file), "DEMdemo_mesh_%04u.vtk", frame);
        DEMSim.WriteSphereFile(out_dir / sphere_file);
        DEMSim.WriteMeshFile(out_dir / mesh_file);
        std::cout << "Frame " << frame++ << ": t = " << elapsed << " s, max speed = " << max_speed->GetValue()
                  << std::endl;
        // Report host and device memory at output intervals throughout settling and discharge.
        DEMSim.ShowMemStats();
    };
    // Advance each phase in integer step counts, with output at regular simulation-time intervals.
    const unsigned int output_steps = static_cast<unsigned int>(std::llround(0.05 / step_size));
    auto run_phase = [&](const char* name, unsigned int steps) {
        std::cout << name << std::endl;
        while (steps > 0) {
            const auto chunk = std::min(steps, output_steps);
            const double duration = chunk * static_cast<double>(step_size);
            DEMSim.DoDynamicsThenSync(duration);
            elapsed += duration;
            steps -= chunk;
            write_frame();
        }
    };
    auto steps_for = [&](double duration) { return static_cast<unsigned int>(std::llround(duration / step_size)); };
    const auto start = std::chrono::high_resolution_clock::now();
    write_frame();
    run_phase("Settling spheres and cylinders", steps_for(smoke_test ? 0.16 : 0.70));

    const auto discharge_steps = steps_for(smoke_test ? 0.14 : 7.50);
    // Settling ends synchronized. Switch the plug to its disabled family before any discharge step or output.
    DEMSim.ChangeFamily(closed_gate_family, disabled_gate_family);
    write_frame();
    run_phase("Discharging with the plug disabled", discharge_steps);
    DEMSim.WaitForPendingOutput();

    if (smoke_test) {
        // Check the representation, free cylinder motion, finite particle states, and stationary disabled plug.
        bool valid = DEMSim.GetNumClumps() == total_spheres && cylinder_type->GetNumTriangles() == 128;
        const auto positions = DEMSim.GetOwnerPosition(0, static_cast<bodyID_t>(DEMSim.GetNumOwners()));
        const auto velocities = DEMSim.GetOwnerVelocity(0, static_cast<bodyID_t>(DEMSim.GetNumOwners()));
        for (size_t i = 0; i < positions.size(); i++) {
            valid = valid && std::isfinite(positions[i].x) && std::isfinite(positions[i].y) &&
                    std::isfinite(positions[i].z) && std::isfinite(velocities[i].x) && std::isfinite(velocities[i].y) &&
                    std::isfinite(velocities[i].z);
        }
        valid = valid && gate_tracker->GetFamily() == disabled_gate_family &&
                std::abs(gate_tracker->Pos().z - gate_initial_z) < 1e-4 &&
                first_cylinder_tracker->Pos().z < cylinder_positions.front().z - radius_cylinder;
        std::cout << (valid ? "PASS" : "FAIL") << ": hopper mesh-cylinder smoke test" << std::endl;
        if (!valid) {
            return 1;
        }
    }
    const std::chrono::duration<double> wall_time = std::chrono::high_resolution_clock::now() - start;
    std::cout << "Simulated " << elapsed << " s in " << wall_time.count() << " s wall time" << std::endl;
    DEMSim.ShowTimingStats();
    DEMSim.ShowMemStats();
    std::cout << "DEMdemo_HopperSphereMeshedCylinder exiting..." << std::endl;
    return 0;
}
