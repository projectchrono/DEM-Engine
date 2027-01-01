//  Copyright (c) 2026, SBEL GPU Development Team
//  Copyright (c) 2026, University of Wisconsin - Madison
//
//	SPDX-License-Identifier: BSD-3-Clause

// =============================================================================
// Deterministic consistency and regression test for fused CSR patch-based
// contact aggregation across all three mesh contact types:
//   - Kernel-level CPU double-precision oracle (forced thread, forced block,
//     and default dispatch with NaN-poisoned output buffers):
//       * exact cancellation counterexamples (+Z,+Z,-Z,-Z with 1e-4,2e-4,1e-4,2e-4;
//         4x +Z followed by 4x -Z with area 1e-4)
//       * near-cancellation with genuine small nonzero resultant
//       * invariance under neighboring patch fan-out crossing the block-kernel threshold
//       * tilted/opposed normals, zero-weight (0,0,0) CP, separated negative
//         penetration, SAT-rejected -DEME_HUGE_FLOAT, PV weights, 10k-patch random
//   - Comparator and NaN-poisoning planted counterexamples
//   - End-to-end synchronized physics scenes:
//       * TRIANGLE_TRIANGLE_CONTACT (face-face sliding, tilted drop, stacked
//         dynamic-dynamic cubes, PV tracking, in-place & out-of-place acc,
//         extra-margin zero-area fallback)
//       * SPHERE_TRIANGLE_CONTACT (isolated clump on subdivided plate + load
//         attribution assertion + planted negative control without plate support)
//       * TRIANGLE_ANALYTICAL_CONTACT (isolated mesh cube on BC plane + load
//         attribution assertion)
//       * Empty / repopulated contact lifecycle & no-mesh sphere-only scene
//
// Optional CLI flags record and compare golden end-to-end observables:
//   DEMTest_PatchAggregationConsistency [--dump-golden FILE | --check-golden FILE]
// =============================================================================

#include "DEM/API.h"
#include "DEM/Defines.h"
#include "DEM/Structs.h"
#include "algorithms/DEMStaticDeviceSubroutines.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace deme;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

// True relative + quantity-specific absolute comparison (no artificial 1.0 floor).
bool isNear(double actual, double expected, double rel_tol, double abs_tol) {
    if (!std::isfinite(actual) || !std::isfinite(expected)) {
        return false;
    }
    const double diff = std::abs(actual - expected);
    const double bound = rel_tol * std::abs(expected) + abs_tol;
    return diff <= bound;
}

void near(double actual, double expected, const std::string& label, double rel_tol, double abs_tol) {
    if (!isNear(actual, expected, rel_tol, abs_tol)) {
        const double diff = std::abs(actual - expected);
        const double bound = rel_tol * std::abs(expected) + abs_tol;
        std::ostringstream oss;
        oss << label << ": actual=" << std::setprecision(15) << actual << " expected=" << expected
            << " diff=" << diff << " bound=" << bound;
        throw std::runtime_error(oss.str());
    }
}

// Quantity-specific tolerances for kernel oracle comparisons (validated against observed GPU diffs).
constexpr double KERNEL_SCALAR_REL_TOL = 1e-6;
constexpr double KERNEL_SCALAR_ABS_TOL = 1e-18;
constexpr double KERNEL_NORMAL_REL_TOL = 1e-6;
constexpr double KERNEL_NORMAL_ABS_TOL = 1e-6;
constexpr double KERNEL_CP_REL_TOL = 1e-6;
constexpr double KERNEL_CP_ABS_TOL = 1e-12;

// Quantity-specific tolerances for physics assertions.
constexpr double ZERO_AREA_PEN_REL_TOL = 5e-2;
constexpr double ZERO_AREA_PEN_ABS_TOL = 1e-5;
constexpr double FRICTION_REL_TOL = 5e-2;
constexpr double FRICTION_ABS_TOL = 1e-2;
constexpr double GOLDEN_REL_TOL = 1e-5;
constexpr double GOLDEN_ABS_TOL = 1e-9;

// Planted counterexamples proving the comparator rejects materially wrong small values and NaNs.
void runComparatorSelfTests() {
    // Zeroed small primitive weight (6e-7) must be rejected.
    require(!isNear(0.0, 6e-7, KERNEL_SCALAR_REL_TOL, KERNEL_SCALAR_ABS_TOL),
            "self-test failed: comparator accepted zeroed primitive weight 6e-7");
    // Zeroed small projected area (1e-7) must be rejected.
    require(!isNear(0.0, 1e-7, KERNEL_SCALAR_REL_TOL, KERNEL_SCALAR_ABS_TOL),
            "self-test failed: comparator accepted zeroed projected area 1e-7");
    // Incorrect negative penetration (-0.004 or 0.0 vs -0.005) must be rejected.
    require(!isNear(-0.004, -0.005, ZERO_AREA_PEN_REL_TOL, ZERO_AREA_PEN_ABS_TOL),
            "self-test failed: comparator accepted -0.004 for expected -0.005");
    require(!isNear(0.0, -0.005, ZERO_AREA_PEN_REL_TOL, ZERO_AREA_PEN_ABS_TOL),
            "self-test failed: comparator accepted 0.0 for expected -0.005");
    // Golden tolerance must reject 1e-4 relative error on small metrics (-0.005).
    require(!isNear(-0.005001, -0.005, GOLDEN_REL_TOL, GOLDEN_ABS_TOL),
            "self-test failed: golden comparator accepted 2e-4 relative error on -0.005");
    // Non-finite outputs must be rejected.
    require(!isNear(std::numeric_limits<double>::quiet_NaN(), 0.0, KERNEL_SCALAR_REL_TOL, KERNEL_SCALAR_ABS_TOL),
            "self-test failed: comparator accepted NaN");
    require(!isNear(std::numeric_limits<double>::infinity(), 1.0, KERNEL_SCALAR_REL_TOL, KERNEL_SCALAR_ABS_TOL),
            "self-test failed: comparator accepted Inf");
}

// Build a subdivided axis-aligned flat slab of thickness `thick` spanning [-half_x, half_x] x [-half_y, half_y]
// with top face at z = 0 divided into nx * ny quads (2 * nx * ny coplanar +Z top triangles).
void writeSubdividedPlateObj(const std::filesystem::path& path,
                             double half_x,
                             double half_y,
                             double thick,
                             int nx,
                             int ny) {
    std::ofstream out(path);
    for (int iy = 0; iy <= ny; ++iy) {
        const double y = -half_y + (2.0 * half_y * iy) / ny;
        for (int ix = 0; ix <= nx; ++ix) {
            const double x = -half_x + (2.0 * half_x * ix) / nx;
            out << "v " << x << " " << y << " 0.0\n";
        }
    }
    const int base = (nx + 1) * (ny + 1);
    out << "v " << -half_x << " " << -half_y << " " << -thick << "\n";
    out << "v " << half_x << " " << -half_y << " " << -thick << "\n";
    out << "v " << half_x << " " << half_y << " " << -thick << "\n";
    out << "v " << -half_x << " " << half_y << " " << -thick << "\n";

    const int stride = nx + 1;
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            const int v00 = iy * stride + ix + 1;
            const int v10 = v00 + 1;
            const int v01 = v00 + stride;
            const int v11 = v01 + 1;
            out << "f " << v00 << " " << v10 << " " << v11 << "\n";
            out << "f " << v00 << " " << v11 << " " << v01 << "\n";
        }
    }
    out << "f " << (base + 1) << " " << (base + 3) << " " << (base + 2) << "\n";
    out << "f " << (base + 1) << " " << (base + 4) << " " << (base + 3) << "\n";
}

void configureSyncSolver(DEMSolver& solver, float dt, float domain = 2.0f) {
    solver.SetVerbosity("ERROR");
    solver.InstructBoxDomainDimension(domain, domain, domain);
    solver.SetTimeStepSize(dt);
    solver.SetSynchronizedMode();
    solver.SetInitBinNumTarget(16);
    solver.SetErrorOutAvgContacts(10000);
}

// Add a cube mesh of edge length `side`, split into convex patches. The caller sets mass properties, pose and family.
std::shared_ptr<DEMMesh> addCube(DEMSolver& solver, const std::shared_ptr<DEMMaterial>& mat, float side) {
    auto cube = solver.AddWavefrontMeshObject((GET_DATA_PATH() / "mesh/cube.obj").string(), mat);
    cube->Scale(side);
    cube->SplitIntoConvexPatches(15.0f);
    return cube;
}

// Load the {grain, wall} materials of the isolated sliding scenes, whose checks expect the 0.25 pair friction set here.
std::pair<std::shared_ptr<DEMMaterial>, std::shared_ptr<DEMMaterial>> loadGrainAndWallMaterials(DEMSolver& solver) {
    auto mat_grain = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.35f}, {"mu", 0.45f}, {"Crr", 0.0f}});
    auto mat_wall = solver.LoadMaterial({{"E", 1e8f}, {"nu", 0.3f}, {"CoR", 0.35f}, {"mu", 0.25f}, {"Crr", 0.0f}});
    solver.SetMaterialPropertyPair("mu", mat_grain, mat_wall, 0.25f);
    solver.SetMaterialPropertyPair("CoR", mat_grain, mat_wall, 0.35f);
    solver.SetMaterialPropertyPair("Crr", mat_grain, mat_wall, 0.0f);
    return {mat_grain, mat_wall};
}

using MetricMap = std::map<std::string, double>;

// Case 1: Mesh-mesh face-face sliding + tilted corner-face drop + stacked dynamic cubes on a subdivided plate.
void runMeshMeshDynamics(const std::filesystem::path& tmp_dir, bool collect_in_place, MetricMap& metrics) {
    const std::string tag = collect_in_place ? "mm_inplace" : "mm_outofplace";
    const std::filesystem::path plate_path = tmp_dir / "subdiv_plate_4x4.obj";
    writeSubdividedPlateObj(plate_path, 0.4, 0.4, 0.02, 4, 4);

    constexpr float side = 0.08f;
    constexpr float density = 2500.f;
    constexpr float mass = density * side * side * side;
    constexpr float moi = mass * side * side / 6.f;
    constexpr float dt = 1e-5f;

    DEMSolver solver(1);
    configureSyncSolver(solver, dt, 2.0f);
    solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, -9.81f));
    solver.SetMeshUniversalContact(true);
    solver.SetCollectAccRightAfterForceCalc(collect_in_place);
    solver.SetFamilyFixed(10);

    auto mat_wall = solver.LoadMaterial({{"E", 5e7f}, {"nu", 0.3f}, {"CoR", 0.35f}, {"mu", 0.30f}, {"Crr", 0.0f}});
    auto mat_cube = solver.LoadMaterial({{"E", 5e7f}, {"nu", 0.3f}, {"CoR", 0.35f}, {"mu", 0.30f}, {"Crr", 0.0f}});

    auto plate = solver.AddWavefrontMeshObject(plate_path.string(), mat_wall);
    plate->SplitIntoConvexPatches(15.0f);
    plate->SetInitPos(make_float3(0.f, 0.f, 0.f));
    plate->SetFamily(10);
    plate->SetContactRadius(0.f);
    plate->SetMass(10.f);
    plate->SetMOI(make_float3(10.f, 10.f, 10.f));

    auto cube_a = addCube(solver, mat_cube, side);
    cube_a->SetMass(mass);
    cube_a->SetMOI(make_float3(moi, moi, moi));
    cube_a->SetInitPos(make_float3(-0.15f, 0.f, 0.5f * side - 2e-4f));
    cube_a->SetFamily(1);
    auto tr_a = solver.Track(cube_a);

    auto cube_b = addCube(solver, mat_cube, side);
    cube_b->SetMass(mass);
    cube_b->SetMOI(make_float3(moi, moi, moi));
    cube_b->SetInitPos(make_float3(0.15f, 0.f, 0.5f * side + 0.015f));
    const float ax = 0.22f, ay = 0.13f;
    const float4 q_tilt = make_float4(std::sin(ax) * std::cos(ay), std::cos(ax) * std::sin(ay),
                                      -std::sin(ax) * std::sin(ay), std::cos(ax) * std::cos(ay));
    cube_b->SetInitQuat(q_tilt);
    cube_b->SetFamily(2);
    auto tr_b = solver.Track(cube_b);

    auto cube_c = addCube(solver, mat_cube, side);
    cube_c->SetMass(mass);
    cube_c->SetMOI(make_float3(moi, moi, moi));
    cube_c->SetInitPos(make_float3(-0.15f, 0.f, 1.5f * side + 0.002f));
    cube_c->SetFamily(3);
    auto tr_c = solver.Track(cube_c);

    solver.Initialize();
    solver.SetTriTriPenetration(0.01f);

    const bodyID_t owner_a = tr_a->GetOwnerID();
    solver.SetTrianglePVTrackingOwners({owner_a});

    tr_a->SetVel(make_float3(0.25f, 0.f, 0.f));
    tr_b->SetVel(make_float3(-0.05f, 0.03f, -0.15f));
    solver.DoDynamicsThenSync(0.015f);

    const float3 pos_a = tr_a->Pos();
    const float3 vel_a = tr_a->Vel();
    const float3 pos_b = tr_b->Pos();
    const float3 vel_b = tr_b->Vel();
    const float3 omg_b = tr_b->AngVelGlobal();
    const float3 pos_c = tr_c->Pos();
    const float3 vel_c = tr_c->Vel();

    require(std::isfinite(pos_a.x) && std::isfinite(pos_b.z) && std::isfinite(pos_c.z), tag + ": non-finite positions");
    require(vel_a.x > 0.0f && vel_a.x < 0.25f, tag + ": sliding cube A should decelerate under friction");
    require(pos_a.z > 0.03f && pos_a.z < 0.05f, tag + ": cube A should remain supported on plate");
    require(pos_c.z > pos_a.z + 0.05f, tag + ": stacked cube C should stay above cube A");

    std::vector<float> avgP, avgV, avgPV;
    require(solver.GetTrackedOwnerTrianglePV(owner_a, avgP, avgV, avgPV, false), tag + ": PV query failed");
    double sumP = 0.0, sumPV = 0.0;
    for (size_t i = 0; i < avgP.size(); ++i) {
        require(std::isfinite(avgP[i]) && avgP[i] >= 0.f, tag + ": invalid avgP");
        require(std::isfinite(avgPV[i]) && avgPV[i] >= 0.f, tag + ": invalid avgPV");
        sumP += avgP[i];
        sumPV += avgPV[i];
    }
    require(sumP > 0.0 && sumPV > 0.0, tag + ": tracked PV must be positive for sliding cube A");

    metrics[tag + ".a.px"] = pos_a.x;
    metrics[tag + ".a.pz"] = pos_a.z;
    metrics[tag + ".a.vx"] = vel_a.x;
    metrics[tag + ".b.px"] = pos_b.x;
    metrics[tag + ".b.pz"] = pos_b.z;
    metrics[tag + ".b.vz"] = vel_b.z;
    metrics[tag + ".b.wx"] = omg_b.x;
    metrics[tag + ".c.px"] = pos_c.x;
    metrics[tag + ".c.pz"] = pos_c.z;
    metrics[tag + ".c.vz"] = vel_c.z;
    metrics[tag + ".a.sumP"] = sumP;
    metrics[tag + ".a.sumPV"] = sumPV;
}

// Case 2: Separated mesh-mesh extra-margin zero-area fallback path (negative penetration preserved).
void runMeshMeshZeroAreaFallback(MetricMap& metrics) {
    DEMSolver solver(1);
    configureSyncSolver(solver, 1e-6f, 2.0f);
    solver.SetGravitationalAcceleration(make_float3(0.f));
    solver.SetMeshUniversalContact(true);
    solver.SetFamilyFixed(1);
    solver.SetFamilyExtraMargin(1, 0.02f);
    solver.SetContactOutputContent({"OWNER", "FORCE", "CNT_TYPE"});
    solver.DefineContactForceModel(R"(
        force = make_float3(overlapArea, overlapDepth, 0.f);
    )");

    auto mat = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.5f}, {"mu", 0.3f}, {"Crr", 0.f}});
    auto c0 = addCube(solver, mat, 0.2f);
    c0->SetInitPos(make_float3(0.f, 0.f, 0.f));
    c0->SetFamily(1);

    auto c1 = addCube(solver, mat, 0.2f);
    c1->SetInitPos(make_float3(0.f, 0.f, 0.205f));
    c1->SetFamily(1);

    solver.Initialize();
    solver.DoDynamicsThenSync(2e-6f);

    const auto info = solver.GetContactDetailedInfo();
    require(info->Size() >= 1, "zero-area fallback: expected at least 1 margin-retained mesh-mesh patch contact");
    double best_neg_pen = -1e30;
    size_t mm_count = 0;
    for (size_t i = 0; i < info->Size(); ++i) {
        if (info->GetContactType()[i] == "MM") {
            ++mm_count;
        }
        const float3 f = info->GetForce()[i];
        require(std::abs(f.x) < 1e-12f, "zero-area fallback: separated contact area must be 0");
        if (f.y < 0.f && f.y > best_neg_pen) {
            best_neg_pen = f.y;
        }
    }
    require(mm_count >= 1, "zero-area fallback: expected MM contacts");
    near(best_neg_pen, -0.005, "zero-area fallback negative penetration", ZERO_AREA_PEN_REL_TOL,
         ZERO_AREA_PEN_ABS_TOL);
    metrics["zero_area.best_neg_pen"] = best_neg_pen;
}

// Case 3a: Isolated SPHERE_TRIANGLE_CONTACT (no analytical planes in the solver).
// When `plate_offset_y == 0.0`, the mesh plate supports the clump and SM contacts carry the full load.
// When `plate_offset_y != 0.0` (planted negative control), the clump must free-fall with zero SM contacts.
void runClumpMeshSliding(const std::filesystem::path& tmp_dir,
                         float plate_offset_y,
                         MetricMap* metrics) {
    const std::filesystem::path plate_path = tmp_dir / "subdiv_plate_6x6.obj";
    writeSubdividedPlateObj(plate_path, 0.15, 0.15, 0.01, 6, 6);

    DEMSolver solver(1);
    configureSyncSolver(solver, 2e-5f, 2.0f);
    solver.SetGravitationalAcceleration(make_float3(9.81f, 0.f, -9.81f));  // 45-degree slope
    solver.SetFamilyFixed(10);
    solver.SetContactOutputContent({"OWNER", "FORCE", "CNT_TYPE"});

    const auto [mat_grain, mat_wall] = loadGrainAndWallMaterials(solver);

    auto plate = solver.AddWavefrontMeshObject(plate_path.string(), mat_wall);
    plate->SplitIntoConvexPatches(15.0f);
    plate->SetInitPos(make_float3(0.f, plate_offset_y, 0.f));
    plate->SetFamily(10);
    plate->SetContactRadius(0.f);
    plate->SetMass(1.f);
    plate->SetMOI(make_float3(1.f, 1.f, 1.f));

    constexpr float clump_mass = 3e-4f;
    const std::vector<float> radii(5, 0.002f);
    const std::vector<float3> offsets = {
        make_float3(0.f, 0.f, 0.f),    make_float3(0.008f, 0.f, 0.f),  make_float3(-0.008f, 0.f, 0.f),
        make_float3(0.f, 0.008f, 0.f), make_float3(0.f, -0.008f, 0.f),
    };
    auto clump = solver.LoadClumpType(clump_mass, make_float3(1e-8f, 1e-8f, 2e-8f), radii, offsets, mat_grain);
    auto batch = solver.AddClumps(clump, make_float3(-0.08f, 0.f, 0.00202f));
    batch->SetFamily(1);
    auto tr_clump = solver.Track(batch);

    solver.Initialize();
    solver.DoDynamicsThenSync(0.01f);
    const float vc0 = tr_clump->Vel().x;

    // Sample contact types and normal load across 10 sub-windows over 0.02 s to average out Hertzian bounce.
    constexpr int n_samples = 10;
    size_t sm_samples = 0, sa_count = 0;
    double sm_normal_load_sum = 0.0;
    for (int s = 0; s < n_samples; ++s) {
        solver.DoDynamicsThenSync(0.02f / n_samples);
        const auto info = solver.GetContactDetailedInfo();
        size_t sm_here = 0;
        for (size_t i = 0; i < info->Size(); ++i) {
            const std::string& ct = info->GetContactType()[i];
            if (ct == "SM") {
                ++sm_here;
                sm_normal_load_sum += std::abs(info->GetForce()[i].z);
            } else if (ct == "SA") {
                ++sa_count;
            }
        }
        if (sm_here > 0) {
            ++sm_samples;
        }
    }
    const float vc1 = tr_clump->Vel().x;
    const float3 pos = tr_clump->Pos();
    const double sm_normal_load_avg = sm_normal_load_sum / n_samples;

    require(sa_count == 0, "clump-mesh scene must have zero SA contacts");

    if (plate_offset_y == 0.f) {
        require(sm_samples >= 5, "clump-mesh: expected active SM contacts carrying clump");
        const double expected_weight = static_cast<double>(clump_mass) * 9.81;
        near(sm_normal_load_avg, expected_weight, "clump-mesh time-avg SM normal load", 0.25, 1e-6);
        require(pos.z > 0.001f && pos.z < 0.003f, "clump-mesh: clump must remain supported on mesh plate");
        const double mu_clump = 1.0 - (vc1 - vc0) / (0.02 * 9.81);
        near(mu_clump, 0.25, "clump-mesh sliding friction on subdivided plate", FRICTION_REL_TOL, FRICTION_ABS_TOL);
        if (metrics != nullptr) {
            (*metrics)["sm.clump.vx1"] = vc1;
            (*metrics)["sm.clump.px"] = pos.x;
            (*metrics)["sm.clump.mu"] = mu_clump;
        }
    } else {
        // Planted negative control: removing mesh plate support must cause free fall and zero SM contacts.
        require(sm_samples == 0, "clump-mesh negative control: expected zero SM contacts when plate is moved away");
        require(pos.z < -0.001f, "clump-mesh negative control: clump must fall below z=0 without mesh support");
    }
}

// Case 3b: Isolated TRIANGLE_ANALYTICAL_CONTACT (no other mesh walls in the solver).
void runMeshAnalyticalSliding(MetricMap& metrics) {
    DEMSolver solver(1);
    configureSyncSolver(solver, 2e-5f, 2.0f);
    solver.SetGravitationalAcceleration(make_float3(9.81f, 0.f, -9.81f));
    solver.SetMeshUniversalContact(true);
    solver.SetFamilyFixed(10);
    solver.SetContactOutputContent({"OWNER", "FORCE", "CNT_TYPE"});

    const auto [mat_grain, mat_wall] = loadGrainAndWallMaterials(solver);

    auto plane = solver.AddBCPlane(make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat_wall);
    plane->SetFamily(10);

    constexpr float cube_mass = 0.16f;
    auto anal_cube = addCube(solver, mat_grain, 0.04f);
    anal_cube->SetMass(cube_mass);
    anal_cube->SetMOI(make_float3(4.2e-5f, 4.2e-5f, 4.2e-5f));
    anal_cube->SetInitPos(make_float3(-0.08f, 0.f, 0.02f));
    anal_cube->SetFamily(2);
    auto tr_cube = solver.Track(anal_cube);

    solver.Initialize();
    solver.DoDynamicsThenSync(0.01f);
    const float vm0 = tr_cube->Vel().x;

    // Sample across 20 sub-windows over 0.02 s to average out vertical Hertzian oscillation on the analytical plane.
    constexpr int n_samples = 20;
    size_t ma_samples = 0, mm_count = 0;
    double ma_normal_load_sum = 0.0;
    for (int s = 0; s < n_samples; ++s) {
        solver.DoDynamicsThenSync(0.02f / n_samples);
        const auto info = solver.GetContactDetailedInfo();
        size_t ma_here = 0;
        for (size_t i = 0; i < info->Size(); ++i) {
            const std::string& ct = info->GetContactType()[i];
            if (ct == "MA") {
                ++ma_here;
                ma_normal_load_sum += std::abs(info->GetForce()[i].z);
            } else if (ct == "MM") {
                ++mm_count;
            }
        }
        if (ma_here > 0) {
            ++ma_samples;
        }
    }
    const float vm1 = tr_cube->Vel().x;
    const double ma_normal_load_avg = ma_normal_load_sum / n_samples;

    require(mm_count == 0, "mesh-analytical scene must have zero MM contacts");
    require(ma_samples >= 10, "mesh-analytical: expected active MA contacts carrying cube");
    near(ma_normal_load_avg, static_cast<double>(cube_mass) * 9.81, "mesh-analytical time-avg MA normal load", 0.25,
         1e-4);

    const double mu_mesh_anal = 1.0 - (vm1 - vm0) / (0.02 * 9.81);
    near(mu_mesh_anal, 0.25, "mesh-analytical sliding friction on BC plane", FRICTION_REL_TOL, FRICTION_ABS_TOL);

    metrics["ma.cube.vx1"] = vm1;
    metrics["ma.cube.px"] = tr_cube->Pos().x;
    metrics["ma.cube.mu"] = mu_mesh_anal;
}

// Case 4: Verify no-mesh (sphere-only) unpack path and nonempty -> empty -> repopulated mesh contact transitions.
void runContactLifecycleAndNoMesh(const std::filesystem::path& tmp_dir) {
    // 4a. Sphere-only scene (nTriGM == 0) with active contact: must execute cleanly without mesh CSR GPU work.
    {
        DEMSolver solver(1);
        configureSyncSolver(solver, 1e-5f, 1.0f);
        solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, -9.81f));
        auto mat = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.5f}, {"mu", 0.3f}, {"Crr", 0.0f}});
        auto plane = solver.AddBCPlane(make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat);
        plane->SetFamily(10);
        solver.SetFamilyFixed(10);
        constexpr float r = 0.01f;
        auto sph = solver.LoadSphereType(1e-3f, r, mat);
        // Start with 0.1 mm initial overlap on the analytical plane so active SA contacts are unpacked every step.
        auto batch = solver.AddClumps(sph, {make_float3(0.f, 0.f, r - 1e-4f), make_float3(0.05f, 0.f, r - 1e-4f)});
        batch->SetFamily(1);
        auto tr = solver.Track(batch);
        solver.Initialize();
        solver.DoDynamicsThenSync(2e-4f);
        require(solver.GetNumContacts() >= 2, "no-mesh sphere-only scene: expected active SA contacts");
        const float3 pos = tr->Pos();
        const float3 vel = tr->Vel();
        require(std::isfinite(pos.z) && std::isfinite(vel.z) && pos.z > r - 2e-4f && vel.z > 0.f,
                "no-mesh sphere-only scene: expected upward elastic contact response");
    }

    // 4b. Mesh contact transitions: nonempty -> empty (airborne) -> repopulated (re-impact).
    // Test both kT patch-grouping routes (island flooding and simple patch combination).
    for (bool simple_patch_comb : {false, true}) {
        const std::string tag = simple_patch_comb ? "lifecycle_simple" : "lifecycle_island";
        const std::filesystem::path plate_path = tmp_dir / (tag + "_plate.obj");
        writeSubdividedPlateObj(plate_path, 0.3, 0.3, 0.02, 2, 2);

        DEMSolver solver(1);
        configureSyncSolver(solver, 2e-5f, 2.0f);
        solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, -9.81f));
        solver.SetMeshUniversalContact(true);
        solver.SetSimplePatchCombination(simple_patch_comb);
        solver.SetContactOutputContent({"OWNER", "FORCE", "CNT_TYPE"});
        solver.SetFamilyFixed(10);

        auto mat = solver.LoadMaterial({{"E", 5e7f}, {"nu", 0.3f}, {"CoR", 0.4f}, {"mu", 0.3f}, {"Crr", 0.0f}});
        auto plate = solver.AddWavefrontMeshObject(plate_path.string(), mat);
        plate->SplitIntoConvexPatches(15.0f);
        plate->SetFamily(10);
        plate->SetContactRadius(0.f);
        plate->SetMass(10.f);
        plate->SetMOI(make_float3(10.f, 10.f, 10.f));

        constexpr float side = 0.06f;
        const float mass = 2500.f * side * side * side;
        const float moi = mass * side * side / 6.f;
        auto cube = addCube(solver, mat, side);
        cube->SetMass(mass);
        cube->SetMOI(make_float3(moi, moi, moi));
        cube->SetInitPos(make_float3(0.f, 0.f, 0.5f * side - 2e-4f));
        cube->SetFamily(1);
        auto tr = solver.Track(cube);

        solver.Initialize();
        solver.SetTriTriPenetration(0.01f);

        // Phase 1: nonempty mesh contact
        solver.DoDynamicsThenSync(2e-4f);
        require(solver.GetNumContacts() >= 1, tag + " phase 1: expected active mesh contact");

        // Phase 2: lift into free flight -> empty contact set across multiple unpacks
        tr->SetPos(make_float3(0.f, 0.f, 0.5f * side + 0.015f));
        tr->SetVel(make_float3(0.f, 0.f, 0.1f));
        solver.DoDynamicsThenSync(0.005f);
        require(solver.GetNumContacts() == 0, tag + " phase 2: expected zero contacts while airborne");

        // Phase 3: fall back and re-impact -> assert MM contact reappears and motion deviates clearly from free fall.
        constexpr float z0 = 0.5f * side + 0.002f;
        constexpr float vz0 = -0.35f;
        constexpr float t_phase3 = 0.030f;
        tr->SetPos(make_float3(0.f, 0.f, z0));
        tr->SetVel(make_float3(0.f, 0.f, vz0));

        bool mm_reappeared = false;
        constexpr int n_chunks = 30;
        for (int c = 0; c < n_chunks; ++c) {
            solver.DoDynamicsThenSync(t_phase3 / n_chunks);
            const auto info = solver.GetContactDetailedInfo();
            for (size_t i = 0; i < info->Size(); ++i) {
                if (info->GetContactType()[i] == "MM" && std::abs(info->GetForce()[i].z) > 1e-6f) {
                    mm_reappeared = true;
                }
            }
        }
        const float3 pos = tr->Pos();
        const float3 vel = tr->Vel();
        // Analytical free-fall after 0.030 s is z = 0.017086 m, vz = -0.6443 m/s; re-impact must hold the cube
        // far above free fall (> 0.025 m) and arrest/reverse downward velocity.
        const double freefall_z = z0 + vz0 * t_phase3 - 0.5 * 9.81 * t_phase3 * t_phase3;
        const double freefall_vz = vz0 - 9.81 * t_phase3;
        require(mm_reappeared, tag + " phase 3: expected active MM contact to reappear on re-impact");
        require(std::isfinite(pos.z) && pos.z > freefall_z + 0.008 && pos.z < 0.05f,
                tag + " phase 3: cube height did not deviate above free fall (" + std::to_string(pos.z) + " vs " +
                    std::to_string(freefall_z) + ")");
        require(std::isfinite(vel.z) && vel.z > freefall_vz + 0.35,
                tag + " phase 3: cube velocity did not deviate from free fall (" + std::to_string(vel.z) + " vs " +
                    std::to_string(freefall_vz) + ")");
    }
}

// =============================================================================
// Direct kernel-level CPU double-precision oracle
// =============================================================================

struct KernelPrimInput {
    contactPairs_t patch;
    float3 normal;
    float3 cp;
    double pen;
    double area;
};

struct KernelPatchOutput {
    std::vector<double> area;
    std::vector<float3> normal;
    std::vector<double> pen;
    std::vector<double3> cp;
    std::vector<double> cpScale;  // max |cp_i| among contributing primitives (0 when CP must be exact 0)
    std::vector<double> primW;
    std::vector<double> patchW;
};

float3 hostDoubleToFloat3Storage(double value) {
    static_assert(sizeof(double) == 2 * sizeof(float), "double must be 2x float");
    float f[2];
    std::memcpy(f, &value, sizeof(double));
    return make_float3(f[0], f[1], 0.0f);
}

float3 normalizeHost(float3 v) {
    const float l = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    return (l > 0.f) ? make_float3(v.x / l, v.y / l, v.z / l) : make_float3(0.f, 0.f, 1.f);
}

bool hostBetterMaxNeg(double candPen,
                      contactPairs_t candIdx,
                      bool hasBest,
                      double bestPen,
                      contactPairs_t bestIdx) {
    if (!hasBest) return true;
    if (candPen < 0.0 && bestPen < 0.0) {
        return (candPen > bestPen) || (candPen == bestPen && candIdx < bestIdx);
    }
    if (candPen < 0.0) return true;
    if (bestPen < 0.0) return false;
    return (candPen < bestPen) || (candPen == bestPen && candIdx < bestIdx);
}

KernelPatchOutput computeCpuReference(const std::vector<KernelPrimInput>& prims,
                                      contactPairs_t startPrim,
                                      contactPairs_t startPatch,
                                      contactPairs_t countPatch,
                                      contactPairs_t* outMaxFan = nullptr) {
    const contactPairs_t countPrim = static_cast<contactPairs_t>(prims.size()) - startPrim;
    // All outputs start at zero. Cases that must yield exact zeros leave them untouched.
    KernelPatchOutput ref;
    ref.area.assign(countPatch, 0.0);
    ref.normal.assign(countPatch, make_float3(0.f, 0.f, 0.f));
    ref.pen.assign(countPatch, 0.0);
    ref.cp.assign(countPatch, make_double3(0.0, 0.0, 0.0));
    ref.cpScale.assign(countPatch, 0.0);
    ref.primW.assign(countPrim, 0.0);
    ref.patchW.assign(countPatch, 0.0);

    std::vector<std::vector<contactPairs_t>> groups(countPatch);
    for (contactPairs_t i = 0; i < countPrim; ++i) {
        const contactPairs_t gid = startPrim + i;
        groups[prims[gid].patch - startPatch].push_back(gid);
    }
    contactPairs_t maxFan = 0;
    constexpr double PATCH_VOTE_CANCEL_REL_TOL = 1e-12;
    constexpr double PATCH_VOTE_DBL_EPS = 2.220446049250313e-16;

    for (contactPairs_t lp = 0; lp < countPatch; ++lp) {
        const contactPairs_t nGroup = static_cast<contactPairs_t>(groups[lp].size());
        maxFan = std::max(maxFan, nGroup);
        double3 votedSum = make_double3(0.0, 0.0, 0.0);
        double votedWeightMag = 0.0;
        bool hasBest = false;
        double bestPen = 0.0;
        contactPairs_t bestIdx = 0;
        for (contactPairs_t gid : groups[lp]) {
            const auto& p = prims[gid];
            const double3 wn = make_double3(static_cast<double>(p.normal.x) * p.area,
                                            static_cast<double>(p.normal.y) * p.area,
                                            static_cast<double>(p.normal.z) * p.area);
            votedSum.x += wn.x;
            votedSum.y += wn.y;
            votedSum.z += wn.z;
            votedWeightMag += std::sqrt(wn.x * wn.x + wn.y * wn.y + wn.z * wn.z);
            if (hostBetterMaxNeg(p.pen, gid, hasBest, bestPen, bestIdx)) {
                hasBest = true;
                bestPen = p.pen;
                bestIdx = gid;
            }
        }
        const double len =
            std::sqrt(votedSum.x * votedSum.x + votedSum.y * votedSum.y + votedSum.z * votedSum.z);
        const double cancelTol =
            (PATCH_VOTE_CANCEL_REL_TOL + 4.0 * PATCH_VOTE_DBL_EPS * static_cast<double>(nGroup)) * votedWeightMag;
        const bool hasVotedNormal = (len > cancelTol);
        float3 vn = make_float3(0.f, 0.f, 0.f);
        if (hasVotedNormal) {
            const double invLen = 1.0 / len;
            vn = make_float3(static_cast<float>(votedSum.x * invLen), static_cast<float>(votedSum.y * invLen),
                             static_cast<float>(votedSum.z * invLen));
        }

        double totalArea = 0.0, maxProjPen = 0.0, totalW = 0.0, maxCpMag = 0.0;
        double3 wCP = make_double3(0.0, 0.0, 0.0);
        if (hasVotedNormal) {
            for (contactPairs_t gid : groups[lp]) {
                const auto& p = prims[gid];
                const double pen = (p.pen <= 0.0) ? 0.0 : p.pen;
                const float dp = p.normal.x * vn.x + p.normal.y * vn.y + p.normal.z * vn.z;
                double pa = p.area * static_cast<double>(dp);
                double pp = pen * static_cast<double>(dp);
                if (pa <= 0.0) pa = 0.0;
                if (pp <= 0.0) pp = 0.0;
                const double w = pa * pp;
                ref.primW[gid - startPrim] = w;
                totalArea += pa;
                if (pp > maxProjPen) maxProjPen = pp;
                totalW += w;
                if (w > 0.0) {
                    maxCpMag = std::max(
                        maxCpMag, std::max({std::abs(static_cast<double>(p.cp.x)),
                                            std::abs(static_cast<double>(p.cp.y)),
                                            std::abs(static_cast<double>(p.cp.z))}));
                }
                wCP.x += static_cast<double>(p.cp.x) * w;
                wCP.y += static_cast<double>(p.cp.y) * w;
                wCP.z += static_cast<double>(p.cp.z) * w;
            }
        }
        ref.patchW[lp] = totalW;
        if (totalArea > 0.0) {
            ref.area[lp] = totalArea;
            ref.normal[lp] = vn;
            ref.pen[lp] = maxProjPen;
            if (totalW > 0.0) {
                ref.cp[lp] = make_double3(wCP.x * (1.0 / totalW), wCP.y * (1.0 / totalW), wCP.z * (1.0 / totalW));
                ref.cpScale[lp] = maxCpMag;
            }
        } else {
            ref.normal[lp] = prims[bestIdx].normal;
            ref.pen[lp] = (bestPen < 0.0) ? bestPen : -static_cast<double>(DEME_HUGE_FLOAT);
            ref.cp[lp] = make_double3(prims[bestIdx].cp.x, prims[bestIdx].cp.y, prims[bestIdx].cp.z);
            ref.cpScale[lp] = std::max({std::abs(ref.cp[lp].x), std::abs(ref.cp[lp].y), std::abs(ref.cp[lp].z)});
        }
    }
    if (outMaxFan != nullptr) {
        *outMaxFan = maxFan;
    }
    return ref;
}

void assertKernelOutputMatches(const KernelPatchOutput& got,
                               const KernelPatchOutput& ref,
                               const std::string& tag,
                               contactPairs_t comparePatchCount = std::numeric_limits<contactPairs_t>::max(),
                               contactPairs_t comparePrimCount = std::numeric_limits<contactPairs_t>::max()) {
    const size_t nPatch = std::min<size_t>(ref.area.size(), comparePatchCount);
    const size_t nPrim = std::min<size_t>(ref.primW.size(), comparePrimCount);
    for (size_t lp = 0; lp < nPatch; ++lp) {
        near(got.area[lp], ref.area[lp], tag + " area", KERNEL_SCALAR_REL_TOL, KERNEL_SCALAR_ABS_TOL);
        near(got.pen[lp], ref.pen[lp], tag + " pen", KERNEL_SCALAR_REL_TOL, KERNEL_SCALAR_ABS_TOL);
        near(got.patchW[lp], ref.patchW[lp], tag + " patchWeight", KERNEL_SCALAR_REL_TOL, KERNEL_SCALAR_ABS_TOL);
        near(got.normal[lp].x, ref.normal[lp].x, tag + " normal.x", KERNEL_NORMAL_REL_TOL, KERNEL_NORMAL_ABS_TOL);
        near(got.normal[lp].y, ref.normal[lp].y, tag + " normal.y", KERNEL_NORMAL_REL_TOL, KERNEL_NORMAL_ABS_TOL);
        near(got.normal[lp].z, ref.normal[lp].z, tag + " normal.z", KERNEL_NORMAL_REL_TOL, KERNEL_NORMAL_ABS_TOL);
        const double cpScale = (lp < ref.cpScale.size())
                                   ? ref.cpScale[lp]
                                   : std::max({std::abs(ref.cp[lp].x), std::abs(ref.cp[lp].y), std::abs(ref.cp[lp].z)});
        const double cpAbsTol = KERNEL_CP_REL_TOL * cpScale + KERNEL_CP_ABS_TOL;
        near(got.cp[lp].x, ref.cp[lp].x, tag + " cp.x", 0.0, cpAbsTol);
        near(got.cp[lp].y, ref.cp[lp].y, tag + " cp.y", 0.0, cpAbsTol);
        near(got.cp[lp].z, ref.cp[lp].z, tag + " cp.z", 0.0, cpAbsTol);
    }
    for (size_t j = 0; j < nPrim; ++j) {
        near(got.primW[j], ref.primW[j], tag + " primWeight", KERNEL_SCALAR_REL_TOL, KERNEL_SCALAR_ABS_TOL);
    }
}

// Launches the fused kernel directly on a handmade primitive list, stored the way dT lays out its primitive scratch.
struct KernelTestFixture {
    cudaStream_t stream = nullptr;
    DualStruct<DEMDataDT> granData;
    contactPairs_t startPrim = 0, startPatch = 0, countPrim = 0, countPatch = 0;
    bool hasLargePatch = false;
    DualArray<contactPairs_t> geomToPatchMap, offsets, typeStartOffsetsPrim, unpackMeta;
    DualArray<contact_t> primTypes;
    DualArray<float3> fA, fB, gA, gB, outN;
    DualArray<double> outA, outP, primW, patchW;
    DualArray<double3> outCP;

    // Offsets and metadata start from a nonzero fill, so a skipped write or reset cannot pass for a correct zero.
    KernelTestFixture(const std::vector<KernelPrimInput>& prims,
                      contactPairs_t sPrim,
                      contactPairs_t sPatch,
                      contactPairs_t cPatch)
        : startPrim(sPrim),
          startPatch(sPatch),
          countPrim(static_cast<contactPairs_t>(prims.size()) - sPrim),
          countPatch(cPatch),
          geomToPatchMap(prims.size()),
          offsets(sPatch + cPatch + 1, NULL_MAPPING_PARTNER),
          typeStartOffsetsPrim(sPrim > 0 ? 2 : 1),
          unpackMeta(PATCH_UNPACK_META_MAX_SIZE, NULL_MAPPING_PARTNER),
          primTypes(prims.size(), SPHERE_SPHERE_CONTACT),
          fA(prims.size()),
          fB(prims.size()),
          gA(prims.size()),
          gB(prims.size()),
          outN(cPatch),
          outA(cPatch),
          outP(cPatch),
          primW(countPrim),
          patchW(cPatch),
          outCP(cPatch) {
        const contactPairs_t nPrimTotal = static_cast<contactPairs_t>(prims.size());
        const contactPairs_t nPatchTotal = sPatch + cPatch;
        const size_t numTypes = (sPrim > 0) ? 2 : 1;
        DEME_GPU_CALL(cudaStreamCreate(&stream));

        if (sPrim > 0) {
            typeStartOffsetsPrim[0] = 0;
            typeStartOffsetsPrim[1] = sPrim;
        } else {
            typeStartOffsetsPrim[0] = 0;
        }
        for (contactPairs_t i = sPrim; i < nPrimTotal; ++i) {
            primTypes[i] = TRIANGLE_TRIANGLE_CONTACT;
        }
        for (contactPairs_t i = 0; i < nPrimTotal; ++i) {
            geomToPatchMap[i] = prims[i].patch;
            fA[i] = prims[i].normal;
            fB[i] = prims[i].cp;
            gA[i] = hostDoubleToFloat3Storage(prims[i].pen);
            gB[i] = hostDoubleToFloat3Storage(prims[i].area);
        }
        geomToPatchMap.toDevice();
        primTypes.toDevice();
        typeStartOffsetsPrim.toDevice();
        fA.toDevice();
        fB.toDevice();
        gA.toDevice();
        gB.toDevice();

        granData->geomToPatchMap = geomToPatchMap.device();
        granData->contactForcesA = fA.device();
        granData->contactForcesB = fB.device();
        granData->contactPointGeometryA = gA.device();
        granData->contactPointGeometryB = gB.device();
        granData.toDevice();

        buildPatchPrimOffsetsAndMetadata(geomToPatchMap.device(), primTypes.device(), typeStartOffsetsPrim.device(),
                                         numTypes, nPrimTotal, nPatchTotal, offsets.device(), unpackMeta.device(),
                                         stream);
        unpackMeta.toHostAsync(stream, 0, NUM_MESH_CONTACT_TYPES + numTypes);
        DEME_GPU_CALL(cudaStreamSynchronize(stream));

        require(unpackMeta[meshContactSlot(SPHERE_TRIANGLE_CONTACT)] == 0 &&
                    unpackMeta[meshContactSlot(TRIANGLE_ANALYTICAL_CONTACT)] == 0,
                "buildPatchPrimOffsetsAndMetadata wrote unexpected mesh slots");
        if (sPrim > 0) {
            require(unpackMeta[NUM_MESH_CONTACT_TYPES + 0] == 0 &&
                        unpackMeta[NUM_MESH_CONTACT_TYPES + 1] == sPatch,
                    "buildPatchPrimOffsetsAndMetadata gathered wrong patch type offsets");
        } else {
            require(unpackMeta[NUM_MESH_CONTACT_TYPES + 0] == 0,
                    "buildPatchPrimOffsetsAndMetadata gathered wrong single-type patch offset");
        }
        hasLargePatch = (unpackMeta[meshContactSlot(TRIANGLE_TRIANGLE_CONTACT)] != 0);
    }

    ~KernelTestFixture() { cudaStreamDestroy(stream); }

    // Poison every output buffer with NaNs so a skipped write can never inherit a prior launch's output.
    void poisonOutputsWithNaN() {
        const double dNaN = std::numeric_limits<double>::quiet_NaN();
        const float fNaN = std::numeric_limits<float>::quiet_NaN();
        const std::vector<double> nanD(countPatch, dNaN);
        outA.setVal(nanD, 0);
        outN.setVal(std::vector<float3>(countPatch, make_float3(fNaN, fNaN, fNaN)), 0);
        outP.setVal(nanD, 0);
        outCP.setVal(std::vector<double3>(countPatch, make_double3(dNaN, dNaN, dNaN)), 0);
        primW.setVal(std::vector<double>(countPrim, dNaN), 0);
        patchW.setVal(nanD, 0);
    }

    KernelPatchOutput download() {
        DEME_GPU_CALL(cudaStreamSynchronize(stream));
        KernelPatchOutput got;
        got.area = outA.getVal(0, countPatch);
        got.normal = outN.getVal(0, countPatch);
        got.pen = outP.getVal(0, countPatch);
        got.cp = outCP.getVal(0, countPatch);
        got.primW = primW.getVal(0, countPrim);
        got.patchW = patchW.getVal(0, countPatch);
        return got;
    }

    // Production default dispatch (uses metadata hasLargePatch flag and PATCH_BLOCK_KERNEL_THRESHOLD serial fallback).
    KernelPatchOutput runDefault() {
        poisonOutputsWithNaN();
        aggregatePatchContactsFused(&granData, offsets.device(), startPrim, startPatch, countPatch, hasLargePatch,
                                    outA.device(), outN.device(), outP.device(), outCP.device(), primW.device(),
                                    patchW.device(), stream);
        return download();
    }

    // Forced 1-thread-per-patch kernel across all patches.
    KernelPatchOutput runForcedThread() {
        poisonOutputsWithNaN();
        aggregatePatchContactsFused(&granData, offsets.device(), startPrim, startPatch, countPatch, false,
                                    outA.device(), outN.device(), outP.device(), outCP.device(), primW.device(),
                                    patchW.device(), stream);
        return download();
    }

    // Forced 1-block-per-patch shared-memory tree reduction on every patch (serialFallbackThreshold = 0).
    KernelPatchOutput runForcedBlockTree() {
        poisonOutputsWithNaN();
        aggregatePatchContactsFused(&granData, offsets.device(), startPrim, startPatch, countPatch, true,
                                    outA.device(), outN.device(), outP.device(), outCP.device(), primW.device(),
                                    patchW.device(), stream, 0);
        return download();
    }
};

void verifyFusedKernelAgainstCpu(const std::string& label,
                                 const std::vector<KernelPrimInput>& prims,
                                 contactPairs_t startPrim,
                                 contactPairs_t startPatch,
                                 contactPairs_t countPatch) {
    contactPairs_t expectedMaxFan = 0;
    const KernelPatchOutput ref = computeCpuReference(prims, startPrim, startPatch, countPatch, &expectedMaxFan);

    KernelTestFixture fix(prims, startPrim, startPatch, countPatch);
    require(fix.hasLargePatch == (expectedMaxFan > PATCH_BLOCK_KERNEL_THRESHOLD),
            label + ": buildPatchPrimOffsetsAndMetadata hasLargePatch mismatch");

    // Verify forced 1-thread-per-patch, forced 1-block-per-patch tree, and production default dispatch.
    const KernelPatchOutput gotThread = fix.runForcedThread();
    assertKernelOutputMatches(gotThread, ref, label + "[thread]");

    const KernelPatchOutput gotBlock = fix.runForcedBlockTree();
    assertKernelOutputMatches(gotBlock, ref, label + "[block_tree]");

    const KernelPatchOutput gotDefault = fix.runDefault();
    assertKernelOutputMatches(gotDefault, ref, label + "[default]");
}

// Planted missing-write self-test: verify NaN poisoning catches an unwritten output buffer.
void runNaNPoisonSelfTest() {
    std::vector<KernelPrimInput> prims = {
        {0, make_float3(0.f, 0.f, 1.f), make_float3(0.1f, 0.2f, 0.3f), 1e-3, 2e-4},
    };
    const KernelPatchOutput ref = computeCpuReference(prims, 0, 0, 1);
    KernelTestFixture fix(prims, 0, 0, 1);
    fix.poisonOutputsWithNaN();
    const KernelPatchOutput unwritten = fix.download();
    bool caught = false;
    try {
        assertKernelOutputMatches(unwritten, ref, "nan_poison_selftest");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    require(caught, "NaN poison self-test failed: unwritten output buffers were not rejected");
}

// Exact bit-for-bit equality check for unchanged short patches when an unrelated neighbor crosses the 64/65 threshold.
void assertKernelOutputBitIdentical(const KernelPatchOutput& a,
                                    const KernelPatchOutput& b,
                                    const std::string& tag,
                                    contactPairs_t nPatch,
                                    contactPairs_t nPrim) {
    for (contactPairs_t p = 0; p < nPatch; ++p) {
        require(a.area[p] == b.area[p] && a.pen[p] == b.pen[p] && a.patchW[p] == b.patchW[p] &&
                    a.normal[p].x == b.normal[p].x && a.normal[p].y == b.normal[p].y &&
                    a.normal[p].z == b.normal[p].z && a.cp[p].x == b.cp[p].x && a.cp[p].y == b.cp[p].y &&
                    a.cp[p].z == b.cp[p].z,
                tag + ": patch " + std::to_string(p) + " output changed when unrelated neighbor crossed threshold");
    }
    for (contactPairs_t i = 0; i < nPrim; ++i) {
        require(a.primW[i] == b.primW[i], tag + ": primitive weight " + std::to_string(i) + " changed");
    }
}

// Regression for per-patch reduction-order invariance & cancellation handling:
//   - Patch 0: exact cancellation (+Z,+Z,-Z,-Z, areas [1e-4, 2e-4, 1e-4, 2e-4])
//   - Patch 1: four +Z followed by four -Z (area 1e-4 each)
//   - Patch 2: near-cancellation with genuine small nonzero resultant (+1e-9)
//   - Patch 3: smaller genuine nonzero resultant (+1e-12)
//   - Patch 4: review cutoff-straddling counterexample (+Z,+Z,-Z,-Z, areas [0.00010000000000060212, 2e-4, 1e-4, 2e-4])
//   - Patch 5: review orthogonal-residual CP counterexample ([1e-4,2e-4,1e-4,2e-4] + 5th +X primitive of area 1e-14)
//   - Patch 6: unrelated neighbor switching between 64 (thread kernel) and 65 (block kernel with serial fallback)
void runCancellationAndFanoutInvarianceTests() {
    auto buildBatchWithNeighbor = [](int neighborFan) {
        std::vector<KernelPrimInput> prims;
        contactPairs_t p = 0;
        const float3 up = make_float3(0.f, 0.f, 1.f);
        const float3 down = make_float3(0.f, 0.f, -1.f);
        const float3 origin = make_float3(0.f, 0.f, 0.f);
        const float3 shifted = make_float3(0.1f, 0.f, 0.f);

        // Patch 0: Exact cancellation (+Z, +Z, -Z, -Z with areas 1e-4, 2e-4, 1e-4, 2e-4, pen = 0.001).
        prims.push_back({p, up, origin, 0.001, 1e-4});
        prims.push_back({p, up, shifted, 0.001, 2e-4});
        prims.push_back({p, down, make_float3(0.2f, 0.f, 0.f), 0.001, 1e-4});
        prims.push_back({p, down, make_float3(0.3f, 0.f, 0.f), 0.001, 2e-4});
        ++p;

        // Patch 1: Four +Z followed by four -Z, each with area 1e-4, pen = 0.001.
        for (int k = 0; k < 4; ++k) {
            prims.push_back({p, up, make_float3(0.01f * k, 0.f, 0.f), 0.001, 1e-4});
        }
        for (int k = 0; k < 4; ++k) {
            prims.push_back({p, down, make_float3(0.01f * (k + 4), 0.f, 0.f), 0.001, 1e-4});
        }
        ++p;

        // Patch 2: Near-cancellation with genuine small nonzero resultant (+1e-9 out of 6e-4 -> rel ~1.67e-6).
        prims.push_back({p, up, origin, 0.001, 1e-4 + 1e-9});
        prims.push_back({p, up, shifted, 0.001, 2e-4});
        prims.push_back({p, down, make_float3(0.2f, 0.f, 0.f), 0.001, 1e-4});
        prims.push_back({p, down, make_float3(0.3f, 0.f, 0.f), 0.001, 2e-4});
        ++p;

        // Patch 3: Smaller genuine nonzero resultant (+1e-12 out of 2e-4 -> rel = 5e-9 > 1e-12).
        prims.push_back({p, up, make_float3(0.5f, 0.f, 0.f), 0.002, 1e-4 + 1e-12});
        prims.push_back({p, down, make_float3(-0.5f, 0.f, 0.f), 0.002, 1e-4});
        ++p;

        // Patch 4: Cutoff-straddling counterexample where serial vs tree double3 residuals straddle cancelTol.
        prims.push_back({p, up, shifted, 0.001, 0.00010000000000060212});
        prims.push_back({p, up, shifted, 0.001, 2e-4});
        prims.push_back({p, down, origin, 0.001, 1e-4});
        prims.push_back({p, down, origin, 0.001, 2e-4});
        ++p;

        // Patch 5: Orthogonal-residual CP counterexample ([1e-4,2e-4,1e-4,2e-4] + 5th +X primitive of area 1e-14).
        prims.push_back({p, up, shifted, 0.001, 1e-4});
        prims.push_back({p, up, shifted, 0.001, 2e-4});
        prims.push_back({p, down, origin, 0.001, 1e-4});
        prims.push_back({p, down, origin, 0.001, 2e-4});
        prims.push_back({p, make_float3(1.f, 0.f, 0.f), origin, 0.001, 1e-14});
        ++p;

        // Patch 6: Unrelated neighboring patch switching batch dispatch between thread (64) and block (65).
        for (int k = 0; k < neighborFan; ++k) {
            prims.push_back({p, make_float3(0.f, 1.f, 0.f), make_float3(0.f, 0.001f * k, 0.f), 5e-4, 1e-5});
        }
        return prims;
    };

    const contactPairs_t nPatch = 7;
    const contactPairs_t sharedPatches = 6;
    const contactPairs_t sharedPrims = 4 + 8 + 4 + 2 + 4 + 5;

    std::vector<KernelPatchOutput> outputs;
    for (contactPairs_t neighborFan : {PATCH_BLOCK_KERNEL_THRESHOLD, PATCH_BLOCK_KERNEL_THRESHOLD + 1}) {
        const auto prims = buildBatchWithNeighbor(neighborFan);
        const std::string tag = "cancellation_neighbor" + std::to_string(neighborFan);
        const KernelPatchOutput ref = computeCpuReference(prims, 0, 0, nPatch);

        KernelTestFixture fix(prims, 0, 0, nPatch);
        require(fix.hasLargePatch == (neighborFan > PATCH_BLOCK_KERNEL_THRESHOLD),
                tag + ": fanout invariance setup mismatch");
        const KernelPatchOutput out = fix.runDefault();

        // Patches 0..3 & large neighbor patch 6 must match the CPU reference (patches 4 & 5 are intentionally
        // positioned on the serial/tree cancellation boundary and are verified for exact bit-for-bit invariance below).
        assertKernelOutputMatches(out, ref, tag + " patches 0..3", 4, 18);
        near(out.area[6], ref.area[6], tag + " neighbor area", KERNEL_SCALAR_REL_TOL, KERNEL_SCALAR_ABS_TOL);
        near(out.pen[6], ref.pen[6], tag + " neighbor pen", KERNEL_SCALAR_REL_TOL, KERNEL_SCALAR_ABS_TOL);
        near(out.patchW[6], ref.patchW[6], tag + " neighbor weight", KERNEL_SCALAR_REL_TOL, KERNEL_SCALAR_ABS_TOL);

        // Patch 0 & Patch 1 must BOTH cancel cleanly to zero-area fallback.
        for (int pIdx : {0, 1}) {
            require(out.area[pIdx] == 0.0, tag + ": exact cancellation patch must have area == 0");
            require(out.pen[pIdx] == -static_cast<double>(DEME_HUGE_FLOAT),
                    tag + ": exact cancellation patch with positive pens must fall back to -DEME_HUGE_FLOAT");
            require(out.normal[pIdx].z == 1.0f,
                    tag + ": exact cancellation patch must deterministically select primitive 0 normal (+Z)");
        }

        // Patch 2 & Patch 3 must BOTH keep genuine +Z active contact.
        near(out.area[2], 3e-4 + 1e-9, tag + ": near-cancel patch 2 area", KERNEL_SCALAR_REL_TOL,
             KERNEL_SCALAR_ABS_TOL);
        require(out.normal[2].z == 1.0f, tag + ": near-cancel patch 2 must vote +Z");
        near(out.area[3], 1e-4 + 1e-12, tag + ": near-cancel patch 3 area", KERNEL_SCALAR_REL_TOL,
             KERNEL_SCALAR_ABS_TOL);
        require(out.normal[3].z == 1.0f, tag + ": near-cancel patch 3 must vote +Z");

        outputs.push_back(out);
    }

    // All 6 unchanged short patches (including both review counterexamples: cutoff-straddling patch 4 and
    // orthogonal-residual CP patch 5) must be bit-for-bit identical between neighbor=64 and neighbor=65.
    assertKernelOutputBitIdentical(outputs[1], outputs[0], "neighbor_64_vs_65_bit_invariance", sharedPatches,
                                   sharedPrims);
}

// Verify buildPatchPrimOffsetsAndMetadata on mixed 4-contact-type batches with nonzero offsets and 64/65 boundaries
// (including boundary patches located at the start, middle, and very end of the primitive array).
void runUnpackMetadataBoundaryTests() {
    struct MetaCase {
        std::string name;
        std::vector<std::pair<contact_t, std::vector<contactPairs_t>>> typeSegments;
        contactPairs_t expectedFlags[NUM_MESH_CONTACT_TYPES];
    };

    const std::vector<MetaCase> cases = {
        {
            "mixed_64_65_64_end",
            {
                {SPHERE_SPHERE_CONTACT, {1, 1, 1}},
                {SPHERE_TRIANGLE_CONTACT, {3, PATCH_BLOCK_KERNEL_THRESHOLD}},
                {TRIANGLE_TRIANGLE_CONTACT, {2, PATCH_BLOCK_KERNEL_THRESHOLD + 1, 4}},
                {TRIANGLE_ANALYTICAL_CONTACT, {1, PATCH_BLOCK_KERNEL_THRESHOLD}},  // exact 64 at end of array
            },
            {0, 1, 0},
        },
        {
            "mixed_65_64_65_end",
            {
                {SPHERE_SPHERE_CONTACT, {1, 1}},
                {SPHERE_TRIANGLE_CONTACT, {PATCH_BLOCK_KERNEL_THRESHOLD + 1, 2}},
                {TRIANGLE_TRIANGLE_CONTACT, {PATCH_BLOCK_KERNEL_THRESHOLD, 1}},
                {TRIANGLE_ANALYTICAL_CONTACT, {2, PATCH_BLOCK_KERNEL_THRESHOLD + 1}},  // exact 65 at end of array
            },
            {1, 0, 1},
        },
        {
            "mixed_all_short",
            {
                {SPHERE_TRIANGLE_CONTACT, {1, 16}},
                {TRIANGLE_TRIANGLE_CONTACT, {PATCH_BLOCK_KERNEL_THRESHOLD}},
                {TRIANGLE_ANALYTICAL_CONTACT, {32, 32}},
            },
            {0, 0, 0},
        },
    };

    cudaStream_t stream = nullptr;
    DEME_GPU_CALL(cudaStreamCreate(&stream));

    for (const auto& c : cases) {
        std::vector<contactPairs_t> h_map;
        std::vector<contact_t> h_types;
        std::vector<contactPairs_t> h_primStarts;
        std::vector<contactPairs_t> expectedPatchStarts;
        std::vector<contactPairs_t> expectedOffsets;
        contactPairs_t nextPatch = 0;

        for (const auto& [ct, patchLens] : c.typeSegments) {
            h_primStarts.push_back(static_cast<contactPairs_t>(h_map.size()));
            expectedPatchStarts.push_back(nextPatch);
            for (contactPairs_t len : patchLens) {
                expectedOffsets.push_back(static_cast<contactPairs_t>(h_map.size()));
                for (contactPairs_t k = 0; k < len; ++k) {
                    h_map.push_back(nextPatch);
                    h_types.push_back(ct);
                }
                ++nextPatch;
            }
        }
        const contactPairs_t nPrim = static_cast<contactPairs_t>(h_map.size());
        const contactPairs_t nPatch = nextPatch;
        expectedOffsets.push_back(nPrim);

        DualArray<contactPairs_t> d_map(nPrim), d_primStarts(h_primStarts.size()),
            d_offsets(nPatch + 1, NULL_MAPPING_PARTNER), d_meta(PATCH_UNPACK_META_MAX_SIZE, NULL_MAPPING_PARTNER);
        DualArray<contact_t> d_types(nPrim);
        for (contactPairs_t i = 0; i < nPrim; ++i) {
            d_map[i] = h_map[i];
            d_types[i] = h_types[i];
        }
        for (size_t t = 0; t < h_primStarts.size(); ++t) {
            d_primStarts[t] = h_primStarts[t];
        }
        d_map.toDevice();
        d_types.toDevice();
        d_primStarts.toDevice();

        buildPatchPrimOffsetsAndMetadata(d_map.device(), d_types.device(), d_primStarts.device(), h_primStarts.size(),
                                         nPrim, nPatch, d_offsets.device(), d_meta.device(), stream);
        d_meta.toHostAsync(stream, 0, NUM_MESH_CONTACT_TYPES + h_primStarts.size());
        d_offsets.toHostAsync(stream);
        DEME_GPU_CALL(cudaStreamSynchronize(stream));

        for (int s = 0; s < NUM_MESH_CONTACT_TYPES; ++s) {
            require(d_meta[s] == c.expectedFlags[s],
                    c.name + ": hasLargePatch slot " + std::to_string(s) + " mismatch");
        }
        for (size_t t = 0; t < expectedPatchStarts.size(); ++t) {
            require(d_meta[NUM_MESH_CONTACT_TYPES + t] == expectedPatchStarts[t],
                    c.name + ": gathered typeStartOffsetsPatch[" + std::to_string(t) + "] mismatch");
        }
        for (contactPairs_t p = 0; p <= nPatch; ++p) {
            require(d_offsets[p] == expectedOffsets[p],
                    c.name + ": patchPrimOffsets[" + std::to_string(p) + "] mismatch");
        }
    }

    DEME_GPU_CALL(cudaStreamDestroy(stream));
}

void runKernelUnitTests() {
    runComparatorSelfTests();
    runNaNPoisonSelfTest();
    runUnpackMetadataBoundaryTests();
    runCancellationAndFanoutInvarianceTests();

    // 1. Handcrafted edge cases + fanout boundaries (63, 64, 65, 257, 2048) with non-zero offsets.
    {
        std::vector<KernelPrimInput> prims;
        for (contactPairs_t p = 0; p < 5; ++p) {
            prims.push_back({p, make_float3(1.f, 0.f, 0.f), make_float3(0.f, 0.f, 0.f), 0.1, 0.1});
        }
        const contactPairs_t startPrim = static_cast<contactPairs_t>(prims.size());
        const contactPairs_t startPatch = 5;
        contactPairs_t p = startPatch;

        prims.push_back({p++, normalizeHost(make_float3(0.2f, -0.3f, 0.9f)), make_float3(0.1f, 0.2f, 0.3f), 1.5e-3, 4e-4});

        prims.push_back({p, normalizeHost(make_float3(0.f, 0.f, 1.f)), make_float3(0.f, 0.f, 0.f), 2.0e-3, 5e-4});
        prims.push_back({p, normalizeHost(make_float3(0.3f, 0.1f, 0.95f)), make_float3(0.1f, -0.2f, 0.05f), 3.0e-3, 3e-4});
        prims.push_back({p, normalizeHost(make_float3(0.f, 0.f, -1.f)), make_float3(9.f, 9.f, 9.f), 8.0e-3, 1e-4});
        p++;

        // Positive area, totalWeight == 0 -> finalCP must be (0,0,0)
        prims.push_back({p, make_float3(0.f, 0.f, 1.f), make_float3(1.2f, -3.4f, 5.6f), 0.0, 2e-4});
        prims.push_back({p, make_float3(0.f, 0.f, 1.f), make_float3(-2.1f, 0.5f, 0.9f), -1e-4, 3e-4});
        p++;

        // Zero-area separated negative penetrations (largest negative wins)
        prims.push_back({p, normalizeHost(make_float3(1.f, 0.f, 0.f)), make_float3(1.f, 0.f, 0.f), -0.012, 0.0});
        prims.push_back({p, normalizeHost(make_float3(0.f, 1.f, 0.f)), make_float3(0.f, 2.f, 0.f), -0.003, 0.0});
        prims.push_back({p, normalizeHost(make_float3(0.f, 0.f, 1.f)), make_float3(0.f, 0.f, 3.f), -0.008, 0.0});
        p++;

        // Zero-area SAT-rejected (all pen >= 0 -> smallest non-negative normal/CP, pen = -DEME_HUGE_FLOAT)
        prims.push_back({p, normalizeHost(make_float3(1.f, 1.f, 0.f)), make_float3(1.f, 2.f, 3.f), 0.009, 0.0});
        prims.push_back({p, normalizeHost(make_float3(0.f, 0.f, 1.f)), make_float3(4.f, 5.f, 6.f), 0.002, 0.0});
        prims.push_back({p, normalizeHost(make_float3(0.f, 1.f, 1.f)), make_float3(7.f, 8.f, 9.f), 0.005, 0.0});
        p++;

        // Zero-area mixed negative and positive -> negative wins
        prims.push_back({p, normalizeHost(make_float3(1.f, 0.f, 0.f)), make_float3(1.f, 0.f, 0.f), 0.001, 0.0});
        prims.push_back({p, normalizeHost(make_float3(0.f, 0.f, 1.f)), make_float3(0.f, 0.f, 2.f), -0.004, 0.0});
        p++;

        // Exact canceling normals -> zero-area fallback
        prims.push_back({p, make_float3(0.f, 0.f, 1.f), make_float3(1.f, 0.f, 0.f), -0.002, 5e-4});
        prims.push_back({p, make_float3(0.f, 0.f, -1.f), make_float3(2.f, 0.f, 0.f), -0.007, 5e-4});
        p++;

        // Exact tie in zero-area fallback -> smallest primitive index deterministically wins in both kernels
        prims.push_back({p, make_float3(1.f, 0.f, 0.f), make_float3(1.f, 2.f, 3.f), -0.005, 0.0});
        prims.push_back({p, make_float3(0.f, 1.f, 0.f), make_float3(4.f, 5.f, 6.f), -0.005, 0.0});
        p++;

        std::mt19937 rng(42);
        std::uniform_real_distribution<double> u_ang(-0.4, 0.4);
        std::uniform_real_distribution<double> u_pen(1e-5, 5e-3);
        std::uniform_real_distribution<double> u_area(1e-6, 2e-4);
        std::uniform_real_distribution<float> u_pos(-1.f, 1.f);
        for (int fan : {63, 64, 65, 257, 2048}) {
            for (int k = 0; k < fan; ++k) {
                float3 n = normalizeHost(
                    make_float3(static_cast<float>(u_ang(rng)), static_cast<float>(u_ang(rng)), 1.0f));
                prims.push_back({p, n, make_float3(u_pos(rng), u_pos(rng), u_pos(rng)), u_pen(rng), u_area(rng)});
            }
            p++;
        }

        verifyFusedKernelAgainstCpu("edge_cases_and_fanouts", prims, startPrim, startPatch, p - startPatch);
    }

    // 2. Randomized 10,000-patch mixed-regime batch (~65,000 primitives).
    {
        std::mt19937 rng(12345);
        std::uniform_int_distribution<int> u_fan(1, 12);
        std::uniform_int_distribution<int> u_mode(0, 9);
        std::uniform_real_distribution<float> u_dir(-1.f, 1.f);
        std::uniform_real_distribution<double> u_pos(1e-6, 1e-2);
        std::uniform_real_distribution<double> u_neg(-2e-2, -1e-6);

        std::vector<KernelPrimInput> prims;
        const contactPairs_t nPatch = 10000;
        prims.reserve(nPatch * 7);
        for (contactPairs_t p = 0; p < nPatch; ++p) {
            const int mode = u_mode(rng);
            const int fan = u_fan(rng);
            const float3 baseN = normalizeHost(make_float3(u_dir(rng), u_dir(rng), u_dir(rng)));
            for (int k = 0; k < fan; ++k) {
                float3 n = normalizeHost(make_float3(baseN.x + 0.35f * u_dir(rng), baseN.y + 0.35f * u_dir(rng),
                                                     baseN.z + 0.35f * u_dir(rng)));
                float3 cp = make_float3(u_dir(rng), u_dir(rng), u_dir(rng));
                double pen = u_pos(rng);
                double area = u_pos(rng) * 1e-2;
                if (mode == 7) {
                    area = 0.0;
                    pen = u_neg(rng);
                } else if (mode == 8) {
                    area = 0.0;
                    pen = u_pos(rng);
                } else if (mode == 9) {
                    pen = (k % 2 == 0) ? 0.0 : u_neg(rng);
                }
                prims.push_back({p, n, cp, pen, area});
            }
        }
        verifyFusedKernelAgainstCpu("random_mixed_10k", prims, 0, 0, nPatch);
    }
}

void writeGolden(const std::filesystem::path& path, const MetricMap& metrics) {
    std::ofstream out(path);
    require(out.good(), "cannot open golden output file: " + path.string());
    out << std::setprecision(15);
    for (const auto& kv : metrics) {
        out << kv.first << " " << kv.second << "\n";
    }
}

void checkGolden(const std::filesystem::path& path, const MetricMap& metrics) {
    std::ifstream in(path);
    require(in.good(), "cannot open golden reference file: " + path.string());
    MetricMap expected;
    std::string key;
    double val = 0.0;
    while (in >> key >> val) {
        expected[key] = val;
    }
    require(expected.size() == metrics.size(), "golden metric count mismatch");
    double max_rel = 0.0;
    for (const auto& kv : expected) {
        const auto it = metrics.find(kv.first);
        require(it != metrics.end(), "missing metric: " + kv.first);
        near(it->second, kv.second, "golden " + kv.first, GOLDEN_REL_TOL, GOLDEN_ABS_TOL);
        const double rel = std::abs(it->second - kv.second) / std::max(std::abs(kv.second), 1e-18);
        max_rel = std::max(max_rel, rel);
    }
    std::cout << "PASS: golden comparison matched all " << metrics.size() << " metrics (max_rel_diff=" << max_rel << ")"
              << std::endl;
}

struct ScopedTempDir {
    std::filesystem::path path;
    ScopedTempDir() {
        const auto base = std::filesystem::temp_directory_path();
        std::random_device rd;
        std::mt19937_64 gen(rd() ^ static_cast<uint64_t>(
                                       std::chrono::steady_clock::now().time_since_epoch().count()));
        for (int attempt = 0; attempt < 128; ++attempt) {
            std::ostringstream name;
            name << "deme_test_patch_agg_" << std::hex << gen();
            const auto candidate = base / name.str();
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec)) {
                path = candidate;
                return;
            }
        }
        throw std::runtime_error("failed to create unique temporary directory");
    }
    ~ScopedTempDir() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string mode;
        std::filesystem::path golden_path;
        if (argc == 3) {
            mode = argv[1];
            golden_path = argv[2];
            if (mode != "--dump-golden" && mode != "--check-golden") {
                std::cerr << "Unknown option: " << mode
                          << "\nUsage: DEMTest_PatchAggregationConsistency [--dump-golden FILE | --check-golden FILE]\n";
                return 2;
            }
        } else if (argc != 1) {
            std::cerr << "Usage: DEMTest_PatchAggregationConsistency [--dump-golden FILE | --check-golden FILE]\n";
            return 2;
        }

        ScopedTempDir tmp_dir;

        runKernelUnitTests();

        MetricMap metrics;
        runMeshMeshDynamics(tmp_dir.path, false, metrics);
        runMeshMeshDynamics(tmp_dir.path, true, metrics);
        runMeshMeshZeroAreaFallback(metrics);
        runClumpMeshSliding(tmp_dir.path, 0.0f, &metrics);
        runClumpMeshSliding(tmp_dir.path, 0.5f, nullptr);  // planted negative control
        runMeshAnalyticalSliding(metrics);
        runContactLifecycleAndNoMesh(tmp_dir.path);

        if (mode == "--dump-golden") {
            writeGolden(golden_path, metrics);
            std::cout << "Wrote " << metrics.size() << " golden metrics to " << golden_path << std::endl;
        } else if (mode == "--check-golden") {
            checkGolden(golden_path, metrics);
        }

        std::cout << "PASS: DEMTest_PatchAggregationConsistency" << std::endl;
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "FAIL: " << err.what() << std::endl;
        return 1;
    }
}
