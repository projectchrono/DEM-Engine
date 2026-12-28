//  Copyright (c) 2026, SBEL GPU Development Team
//  Copyright (c) 2026, University of Wisconsin - Madison
//
//	SPDX-License-Identifier: BSD-3-Clause

// =============================================================================
// Regression test for per-patch mesh material assignment after patch splitting.
//
// A 12-triangle box split with SplitIntoConvexPatches(15.0f) produces 6 patches
// of 2 triangles each, so patches 3..5 only appear after the first 6 triangles.
// Verifies that:
//   1. Every triangle of a uniform-material split mesh receives the assigned
//      wall material (not material 0) in VTK output and produces the requested
//      sliding friction on an affected face.
//   2. Distinct per-patch materials assigned via SetMaterial(vector) map each
//      triangle to its patch's assigned material regardless of triangle order.
// =============================================================================

#include "DEM/API.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace deme;

namespace {

// Write a 12-triangle axis-aligned box with 2 consecutive triangles per face so
// patches 3..5 do not appear among the first 6 triangles.
void writeBoxObj(const std::filesystem::path& path) {
    std::ofstream out(path);
    const double xs[2] = {-0.06, 0.06};
    const double ys[2] = {-0.03, 0.03};
    const double zs[2] = {-0.008, 0.0};
    for (double x : xs) {
        for (double y : ys) {
            for (double z : zs) {
                out << "v " << x << " " << y << " " << z << "\n";
            }
        }
    }
    const int faces[12][3] = {
        {0, 1, 3}, {0, 3, 2}, {4, 6, 7}, {4, 7, 5}, {0, 4, 5}, {0, 5, 1},
        {2, 3, 7}, {2, 7, 6}, {0, 2, 6}, {0, 6, 4}, {1, 5, 7}, {1, 7, 3},
    };
    for (const auto& f : faces) {
        out << "f " << (f[0] + 1) << " " << (f[1] + 1) << " " << (f[2] + 1) << "\n";
    }
}

// Parse SCALARS material entries from a legacy ASCII VTK mesh file.
std::vector<int> readVtkMaterials(const std::filesystem::path& path) {
    std::ifstream in(path);
    std::string line;
    bool found = false;
    while (std::getline(in, line)) {
        if (line.find("SCALARS material") != std::string::npos) {
            std::getline(in, line);  // LOOKUP_TABLE default
            found = true;
            break;
        }
    }
    std::vector<int> mats;
    if (!found) {
        return mats;
    }
    while (std::getline(in, line)) {
        if (line.empty() || line.find("SCALARS") != std::string::npos || line.find("VECTORS") != std::string::npos) {
            break;
        }
        std::istringstream iss(line);
        double v = 0.0;
        while (iss >> v) {
            mats.push_back(static_cast<int>(std::llround(v)));
        }
    }
    return mats;
}

}  // namespace

int main() {
    auto fail = [](const std::string& msg) {
        std::cerr << "FAIL: " << msg << std::endl;
        return 1;
    };

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "deme_test_mesh_patch_materials";
    std::filesystem::create_directories(tmp_dir);
    const std::filesystem::path box_path = tmp_dir / "box.obj";
    writeBoxObj(box_path);

    DEMSolver solver;
    solver.SetVerbosity("ERROR");
    solver.SetMeshOutputFormat("VTK");
    solver.SetMeshOutputContent({"XYZ", "MAT"});

    // Material 0: grain (mu=0.45). Material 1: wall (mu=0.20). Material 2: alternate patch (mu=0.60).
    auto mat_grain = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.35f}, {"mu", 0.45f}, {"Crr", 0.05f}});
    auto mat_wall = solver.LoadMaterial({{"E", 3.5e9f}, {"nu", 0.35f}, {"CoR", 0.35f}, {"mu", 0.20f}, {"Crr", 0.05f}});
    auto mat_alt = solver.LoadMaterial({{"E", 3.5e9f}, {"nu", 0.35f}, {"CoR", 0.35f}, {"mu", 0.60f}, {"Crr", 0.05f}});
    solver.SetMaterialPropertyPair("mu", mat_grain, mat_wall, 0.20f);
    solver.SetMaterialPropertyPair("CoR", mat_grain, mat_wall, 0.35f);
    solver.SetMaterialPropertyPair("Crr", mat_grain, mat_wall, 0.05f);
    solver.SetMaterialPropertyPair("mu", mat_grain, mat_alt, 0.60f);

    // Case 1: Uniform wall material on a 6-patch split box.
    auto uniform_tmpl = solver.LoadMeshType(box_path.string(), mat_wall);
    const unsigned int n_patches = uniform_tmpl->SplitIntoConvexPatches(15.0f);
    if (n_patches != 6) {
        return fail("expected 6 convex patches on box mesh, got " + std::to_string(n_patches));
    }
    auto uniform_plate = solver.AddMeshFromTemplate(uniform_tmpl, make_float3(0.f, -0.05f, 0.f));
    uniform_plate->SetFamily(2);
    uniform_plate->SetContactRadius(0.f);
    uniform_plate->SetMass(1.f);
    uniform_plate->SetMOI(make_float3(1.f, 1.f, 1.f));

    // Case 2: Per-patch distinct materials on a second 6-patch split box.
    auto mixed_tmpl = solver.LoadMeshType(box_path.string(), mat_wall);
    if (mixed_tmpl->SplitIntoConvexPatches(15.0f) != 6) {
        return fail("expected 6 convex patches on mixed-material box mesh");
    }
    const std::vector<std::shared_ptr<DEMMaterial>> per_patch_mats = {
        mat_wall, mat_alt, mat_wall, mat_alt, mat_wall, mat_alt,
    };
    mixed_tmpl->SetMaterial(per_patch_mats);
    const std::vector<patchID_t> mixed_patch_ids = mixed_tmpl->GetPatchIDs();
    auto mixed_plate = solver.AddMeshFromTemplate(mixed_tmpl, make_float3(0.f, 0.05f, 0.f));
    mixed_plate->SetFamily(2);
    mixed_plate->SetContactRadius(0.f);
    mixed_plate->SetMass(1.f);
    mixed_plate->SetMOI(make_float3(1.f, 1.f, 1.f));

    // Flat 5-sphere clump (cannot roll) sliding on the top face (z=0) of the uniform plate.
    const std::vector<float> radii(5, 0.001f);
    const std::vector<float3> offsets = {
        make_float3(0.f, 0.f, 0.f),      make_float3(0.005f, 0.f, 0.f),  make_float3(-0.005f, 0.f, 0.f),
        make_float3(0.f, 0.005f, 0.f),   make_float3(0.f, -0.005f, 0.f),
    };
    auto clump = solver.LoadClumpType(1.5e-4f, make_float3(2e-9f, 2e-9f, 4e-9f), radii, offsets, mat_grain);
    auto batch = solver.AddClumps(clump, make_float3(-0.04f, -0.05f, 0.00101f));
    batch->SetFamily(1);
    auto grain = solver.Track(batch);

    solver.SetFamilyFixed(2);
    solver.DisableContactBetweenFamilies(2, 2);
    solver.InstructBoxDomainDimension({-0.2f, 0.2f}, {-0.2f, 0.2f}, {-0.1f, 0.1f});
    solver.SetGravitationalAcceleration(make_float3(9.81f, 0.f, -9.81f));  // 45-degree slope
    solver.SetTimeStepSize(25e-6f);
    solver.SetMaxVelocity(5.f);
    solver.SetInitBinSize(0.02f);
    solver.Initialize();

    // Check material indices exported for every triangle of both meshes.
    const std::filesystem::path vtk_path = tmp_dir / "walls.vtk";
    const std::filesystem::path sync_path = tmp_dir / "sync.vtk";
    solver.WriteMeshFile(vtk_path);
    solver.WriteMeshFile(sync_path);  // Ensure threaded writer flushes walls.vtk before reading.

    const std::vector<int> mats = readVtkMaterials(vtk_path);
    if (mats.size() != 24) {
        return fail("expected 24 triangle material entries in VTK, got " + std::to_string(mats.size()));
    }
    for (size_t i = 0; i < 12; ++i) {
        if (mats[i] != 1) {
            return fail("uniform split mesh triangle " + std::to_string(i) + " has material " +
                        std::to_string(mats[i]) + " instead of 1");
        }
    }
    for (size_t i = 0; i < 12; ++i) {
        const int expected = (mixed_patch_ids[i] % 2 == 0) ? 1 : 2;
        if (mats[12 + i] != expected) {
            return fail("mixed-material split mesh triangle " + std::to_string(i) + " (patch " +
                        std::to_string(mixed_patch_ids[i]) + ") has material " + std::to_string(mats[12 + i]) +
                        " instead of " + std::to_string(expected));
        }
    }

    // Check physical sliding friction on the top face (triangles 10-11, patch index >= 3).
    solver.DoDynamicsThenSync(0.02f);
    const float v0 = grain->Vel().x;
    solver.DoDynamicsThenSync(0.03f);
    const float v1 = grain->Vel().x;
    const float measured_mu = 1.0f - (v1 - v0) / (0.03f * 9.81f);
    std::cout << "Measured sliding friction on split-box top face: " << measured_mu << " (expected 0.20)" << std::endl;
    if (std::fabs(measured_mu - 0.20f) > 0.02f) {
        return fail("measured friction " + std::to_string(measured_mu) + " differs from requested 0.20");
    }

    std::filesystem::remove_all(tmp_dir);
    std::cout << "PASS: DEMTest_MeshPatchMaterials" << std::endl;
    return 0;
}
