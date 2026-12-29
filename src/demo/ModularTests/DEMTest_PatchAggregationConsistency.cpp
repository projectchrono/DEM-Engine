//  Copyright (c) 2026, SBEL GPU Development Team
//  Copyright (c) 2026, University of Wisconsin - Madison
//
//	SPDX-License-Identifier: BSD-3-Clause

// =============================================================================
// Deterministic end-to-end consistency test for patch-based contact aggregation
// across all three mesh contact types:
//   - TRIANGLE_TRIANGLE_CONTACT (mesh--mesh: face-face sliding, tilted drop,
//     separated extra-margin zero-area fallback, multi-patch split boxes + PV)
//   - SPHERE_TRIANGLE_CONTACT   (clump--mesh: 5-sphere clump on subdivided wall)
//   - TRIANGLE_ANALYTICAL_CONTACT (mesh--analytical: subdivided mesh on plane)
//
// Uses SetSynchronizedMode() so dT/kT contact updates are deterministic across
// runs. Optional CLI flags allow recording and comparing golden observables
// across solver refactors:
//   DEMTest_PatchAggregationConsistency [--dump-golden FILE | --check-golden FILE]
// =============================================================================

#include "DEM/API.h"
#include "DEM/Defines.h"
#include "DEM/Structs.h"
#include "algorithms/DEMStaticDeviceSubroutines.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace deme;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void near(double actual, double expected, const std::string& label, double rel_tol = 1e-4, double abs_tol = 1e-6) {
    const double diff = std::abs(actual - expected);
    const double bound = rel_tol * std::max(std::abs(expected), 1.0) + abs_tol;
    if (!std::isfinite(actual) || diff > bound) {
        std::ostringstream oss;
        oss << label << ": actual=" << std::setprecision(12) << actual << " expected=" << expected
            << " diff=" << diff << " bound=" << bound;
        throw std::runtime_error(oss.str());
    }
}

// Build a subdivided axis-aligned flat slab of thickness `thick` spanning [-half_x, half_x] x [-half_y, half_y]
// with top face at z = 0 divided into nx * ny quads (2 * nx * ny top triangles, all coplanar).
void writeSubdividedPlateObj(const std::filesystem::path& path,
                             double half_x,
                             double half_y,
                             double thick,
                             int nx,
                             int ny) {
    std::ofstream out(path);
    // Top grid vertices: (nx + 1) * (ny + 1)
    for (int iy = 0; iy <= ny; ++iy) {
        const double y = -half_y + (2.0 * half_y * iy) / ny;
        for (int ix = 0; ix <= nx; ++ix) {
            const double x = -half_x + (2.0 * half_x * ix) / nx;
            out << "v " << x << " " << y << " 0.0\n";
        }
    }
    // Bottom 4 corners (just to give the plate depth below z = 0)
    const int base = (nx + 1) * (ny + 1);
    out << "v " << -half_x << " " << -half_y << " " << -thick << "\n";
    out << "v " << half_x << " " << -half_y << " " << -thick << "\n";
    out << "v " << half_x << " " << half_y << " " << -thick << "\n";
    out << "v " << -half_x << " " << half_y << " " << -thick << "\n";

    // Top face triangles (+Z outward normal)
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
    // Bottom face (-Z outward normal)
    out << "f " << (base + 1) << " " << (base + 3) << " " << (base + 2) << "\n";
    out << "f " << (base + 1) << " " << (base + 4) << " " << (base + 3) << "\n";
}

// Helper to configure deterministic synchronized single-GPU stepping.
void configureSyncSolver(DEMSolver& solver, float dt, float domain = 2.0f) {
    solver.SetVerbosity("ERROR");
    solver.InstructBoxDomainDimension(domain, domain, domain);
    solver.SetTimeStepSize(dt);
    solver.SetSynchronizedMode();
    solver.SetInitBinNumTarget(16);
    solver.SetErrorOutAvgContacts(10000);
}

using MetricMap = std::map<std::string, double>;

// Case 1: Mesh-mesh face-face sliding + tilted corner-face drop on a subdivided plate (with PV tracking).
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

    // Cube A: flat face-face sliding on the 32-triangle subdivided top face of the plate.
    auto cube_a = solver.AddWavefrontMeshObject((GET_DATA_PATH() / "mesh/cube.obj").string(), mat_cube);
    cube_a->Scale(side);
    cube_a->SplitIntoConvexPatches(15.0f);
    cube_a->SetMass(mass);
    cube_a->SetMOI(make_float3(moi, moi, moi));
    cube_a->SetInitPos(make_float3(-0.15f, 0.f, 0.5f * side - 2e-4f));
    cube_a->SetFamily(1);
    auto tr_a = solver.Track(cube_a);

    // Cube B: tilted 25 deg about X and 15 deg about Y, dropped onto the plate (exercises tilted normal voting).
    auto cube_b = solver.AddWavefrontMeshObject((GET_DATA_PATH() / "mesh/cube.obj").string(), mat_cube);
    cube_b->Scale(side);
    cube_b->SplitIntoConvexPatches(15.0f);
    cube_b->SetMass(mass);
    cube_b->SetMOI(make_float3(moi, moi, moi));
    cube_b->SetInitPos(make_float3(0.15f, 0.f, 0.5f * side + 0.015f));
    const float ax = 0.22f, ay = 0.13f;
    const float4 q_tilt = make_float4(std::sin(ax) * std::cos(ay), std::cos(ax) * std::sin(ay),
                                      -std::sin(ax) * std::sin(ay), std::cos(ax) * std::cos(ay));
    cube_b->SetInitQuat(q_tilt);
    cube_b->SetFamily(2);
    auto tr_b = solver.Track(cube_b);

    // Cube C: stacked on top of Cube A (mesh-mesh dynamic-dynamic multi-patch contact).
    auto cube_c = solver.AddWavefrontMeshObject((GET_DATA_PATH() / "mesh/cube.obj").string(), mat_cube);
    cube_c->Scale(side);
    cube_c->SplitIntoConvexPatches(15.0f);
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
    solver.SetContactOutputContent({"OWNER", "FORCE"});
    // Report (overlapArea, overlapDepth, 0) even for negative overlapDepth within extra margin.
    solver.DefineContactForceModel(R"(
        force = make_float3(overlapArea, overlapDepth, 0.f);
    )");

    auto mat = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.5f}, {"mu", 0.3f}, {"Crr", 0.f}});
    auto c0 = solver.AddWavefrontMeshObject((GET_DATA_PATH() / "mesh/cube.obj").string(), mat);
    c0->Scale(0.2f);
    c0->SplitIntoConvexPatches(15.0f);
    c0->SetInitPos(make_float3(0.f, 0.f, 0.f));
    c0->SetFamily(1);

    // Separated by +0.005 m (< 0.02 m extra margin), so every primitive has area == 0 and pen == -0.005.
    auto c1 = solver.AddWavefrontMeshObject((GET_DATA_PATH() / "mesh/cube.obj").string(), mat);
    c1->Scale(0.2f);
    c1->SplitIntoConvexPatches(15.0f);
    c1->SetInitPos(make_float3(0.f, 0.f, 0.205f));
    c1->SetFamily(1);

    solver.Initialize();
    solver.DoDynamicsThenSync(2e-6f);

    const auto info = solver.GetContactDetailedInfo();
    require(info->Size() >= 1, "zero-area fallback: expected at least 1 margin-retained mesh-mesh patch contact");
    double best_neg_pen = -1e30;
    for (size_t i = 0; i < info->Size(); ++i) {
        const float3 f = info->GetForce()[i];
        require(std::abs(f.x) < 1e-12f, "zero-area fallback: separated contact area must be 0");
        if (f.y < 0.f && f.y > best_neg_pen) {
            best_neg_pen = f.y;
        }
    }
    near(best_neg_pen, -0.005, "zero-area fallback negative penetration", 5e-2, 5e-4);
    metrics["zero_area.best_neg_pen"] = best_neg_pen;
}

// Case 3: Clump-mesh (SPHERE_TRIANGLE) + mesh-analytical (TRIANGLE_ANALYTICAL) on subdivided flat patches.
void runClumpMeshAndMeshAnalytical(const std::filesystem::path& tmp_dir, MetricMap& metrics) {
    const std::filesystem::path plate_path = tmp_dir / "subdiv_plate_6x6.obj";
    writeSubdividedPlateObj(plate_path, 0.15, 0.15, 0.01, 6, 6);

    DEMSolver solver(1);
    configureSyncSolver(solver, 2e-5f, 2.0f);
    solver.SetGravitationalAcceleration(make_float3(9.81f, 0.f, -9.81f));  // 45-degree slope
    solver.SetMeshUniversalContact(true);
    solver.SetFamilyFixed(10);

    auto mat_grain = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.35f}, {"mu", 0.45f}, {"Crr", 0.0f}});
    auto mat_wall = solver.LoadMaterial({{"E", 1e8f}, {"nu", 0.3f}, {"CoR", 0.35f}, {"mu", 0.25f}, {"Crr", 0.0f}});
    solver.SetMaterialPropertyPair("mu", mat_grain, mat_wall, 0.25f);
    solver.SetMaterialPropertyPair("CoR", mat_grain, mat_wall, 0.35f);
    solver.SetMaterialPropertyPair("Crr", mat_grain, mat_wall, 0.0f);

    // Subdivided 72-triangle top-face plate fixed at z = 0.
    auto plate = solver.AddWavefrontMeshObject(plate_path.string(), mat_wall);
    plate->SplitIntoConvexPatches(15.0f);
    plate->SetInitPos(make_float3(0.f, -0.3f, 0.f));
    plate->SetFamily(10);
    plate->SetContactRadius(0.f);
    plate->SetMass(1.f);
    plate->SetMOI(make_float3(1.f, 1.f, 1.f));

    // Flat non-rolling 5-sphere clump sliding across the subdivided plate (SPHERE_TRIANGLE_CONTACT).
    const std::vector<float> radii(5, 0.002f);
    const std::vector<float3> offsets = {
        make_float3(0.f, 0.f, 0.f),    make_float3(0.008f, 0.f, 0.f),  make_float3(-0.008f, 0.f, 0.f),
        make_float3(0.f, 0.008f, 0.f), make_float3(0.f, -0.008f, 0.f),
    };
    auto clump = solver.LoadClumpType(3e-4f, make_float3(1e-8f, 1e-8f, 2e-8f), radii, offsets, mat_grain);
    auto batch = solver.AddClumps(clump, make_float3(-0.08f, -0.3f, 0.00202f));
    batch->SetFamily(1);
    auto tr_clump = solver.Track(batch);

    // Subdivided mesh cube sliding on an analytical plane (TRIANGLE_ANALYTICAL_CONTACT).
    auto plane = solver.AddBCPlane(make_float3(0.f, 0.3f, 0.f), make_float3(0.f, 0.f, 1.f), mat_wall);
    plane->SetFamily(10);
    auto anal_cube = solver.AddWavefrontMeshObject((GET_DATA_PATH() / "mesh/cube.obj").string(), mat_grain);
    anal_cube->Scale(0.04f);
    anal_cube->SplitIntoConvexPatches(15.0f);
    anal_cube->SetMass(0.16f);
    anal_cube->SetMOI(make_float3(4.2e-5f, 4.2e-5f, 4.2e-5f));
    anal_cube->SetInitPos(make_float3(-0.08f, 0.3f, 0.02f));
    anal_cube->SetFamily(2);
    auto tr_cube = solver.Track(anal_cube);

    solver.Initialize();
    solver.DoDynamicsThenSync(0.01f);
    const float vc0 = tr_clump->Vel().x;
    const float vm0 = tr_cube->Vel().x;
    solver.DoDynamicsThenSync(0.02f);
    const float vc1 = tr_clump->Vel().x;
    const float vm1 = tr_cube->Vel().x;

    const double mu_clump = 1.0 - (vc1 - vc0) / (0.02 * 9.81);
    const double mu_mesh_anal = 1.0 - (vm1 - vm0) / (0.02 * 9.81);
    near(mu_clump, 0.25, "clump-mesh sliding friction on subdivided plate", 5e-2, 0.01);
    near(mu_mesh_anal, 0.25, "mesh-analytical sliding friction on BC plane", 5e-2, 0.01);

    metrics["sm.clump.vx1"] = vc1;
    metrics["sm.clump.px"] = tr_clump->Pos().x;
    metrics["sm.clump.mu"] = mu_clump;
    metrics["ma.cube.vx1"] = vm1;
    metrics["ma.cube.px"] = tr_cube->Pos().x;
    metrics["ma.cube.mu"] = mu_mesh_anal;
}

// Direct kernel-level oracle testing buildPatchPrimOffsets, computeMaxPrimsPerPatchByType,
// and both aggregatePatchContactsFused paths (1-thread-per-patch & 1-block-per-patch) against
// a CPU double-precision reference implementation across all edge cases and fanouts 1..2048.
struct KernelPrimInput {
    contactPairs_t patch;
    float3 normal;
    float3 cp;
    double pen;
    double area;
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

void verifyFusedKernelAgainstCpu(const std::string& label,
                                 const std::vector<KernelPrimInput>& prims,
                                 contactPairs_t startPrim,
                                 contactPairs_t startPatch,
                                 contactPairs_t countPatch) {
    const contactPairs_t nPrimTotal = static_cast<contactPairs_t>(prims.size());
    const contactPairs_t nPatchTotal = startPatch + countPatch;
    const contactPairs_t countPrim = nPrimTotal - startPrim;

    // CPU reference
    std::vector<double> refArea(countPatch, 0.0), refPen(countPatch, 0.0), refPatchW(countPatch, 0.0);
    std::vector<float3> refNormal(countPatch, make_float3(0.f, 0.f, 0.f));
    std::vector<double3> refCP(countPatch, make_double3(0.0, 0.0, 0.0));
    std::vector<double> refPrimW(countPrim, 0.0);

    std::vector<std::vector<contactPairs_t>> groups(countPatch);
    for (contactPairs_t i = 0; i < countPrim; ++i) {
        const contactPairs_t gid = startPrim + i;
        groups[prims[gid].patch - startPatch].push_back(gid);
    }
    contactPairs_t expectedMaxFan = 0;
    for (contactPairs_t lp = 0; lp < countPatch; ++lp) {
        expectedMaxFan = std::max(expectedMaxFan, static_cast<contactPairs_t>(groups[lp].size()));
        float3 votedSum = make_float3(0.f, 0.f, 0.f);
        bool hasBest = false;
        double bestPen = 0.0;
        contactPairs_t bestIdx = 0;
        for (contactPairs_t gid : groups[lp]) {
            const auto& p = prims[gid];
            votedSum.x += static_cast<float>(p.normal.x * p.area);
            votedSum.y += static_cast<float>(p.normal.y * p.area);
            votedSum.z += static_cast<float>(p.normal.z * p.area);
            if (hostBetterMaxNeg(p.pen, gid, hasBest, bestPen, bestIdx)) {
                hasBest = true;
                bestPen = p.pen;
                bestIdx = gid;
            }
        }
        const float len2 = votedSum.x * votedSum.x + votedSum.y * votedSum.y + votedSum.z * votedSum.z;
        const float3 vn = (len2 > 0.f) ? make_float3(votedSum.x / std::sqrt(len2), votedSum.y / std::sqrt(len2),
                                                     votedSum.z / std::sqrt(len2))
                                       : make_float3(0.f, 0.f, 0.f);
        double totalArea = 0.0, maxProjPen = 0.0, totalW = 0.0;
        double3 wCP = make_double3(0.0, 0.0, 0.0);
        for (contactPairs_t gid : groups[lp]) {
            const auto& p = prims[gid];
            const double pen = (p.pen <= 0.0) ? 0.0 : p.pen;
            const float dp = p.normal.x * vn.x + p.normal.y * vn.y + p.normal.z * vn.z;
            double pa = p.area * static_cast<double>(dp);
            double pp = pen * static_cast<double>(dp);
            if (pa <= 0.0) pa = 0.0;
            if (pp <= 0.0) pp = 0.0;
            const double w = pa * pp;
            refPrimW[gid - startPrim] = w;
            totalArea += pa;
            if (pp > maxProjPen) maxProjPen = pp;
            totalW += w;
            wCP.x += static_cast<double>(p.cp.x) * w;
            wCP.y += static_cast<double>(p.cp.y) * w;
            wCP.z += static_cast<double>(p.cp.z) * w;
        }
        refPatchW[lp] = totalW;
        if (totalArea > 0.0) {
            refArea[lp] = totalArea;
            refNormal[lp] = vn;
            refPen[lp] = maxProjPen;
            refCP[lp] = (totalW > 0.0) ? make_double3(wCP.x * (1.0 / totalW), wCP.y * (1.0 / totalW),
                                                      wCP.z * (1.0 / totalW))
                                       : make_double3(0.0, 0.0, 0.0);
        } else {
            refArea[lp] = 0.0;
            refNormal[lp] = prims[bestIdx].normal;
            refPen[lp] = (bestPen < 0.0) ? bestPen : -static_cast<double>(DEME_HUGE_FLOAT);
            refCP[lp] = make_double3(prims[bestIdx].cp.x, prims[bestIdx].cp.y, prims[bestIdx].cp.z);
        }
    }

    // GPU fixture
    cudaStream_t stream = nullptr;
    DEME_GPU_CALL(cudaStreamCreate(&stream));

    std::vector<contactPairs_t> h_map(nPrimTotal);
    std::vector<contact_t> h_patchTypes(nPatchTotal, SPHERE_SPHERE_CONTACT);
    for (contactPairs_t p = startPatch; p < nPatchTotal; ++p) {
        h_patchTypes[p] = TRIANGLE_TRIANGLE_CONTACT;
    }
    std::vector<float3> h_fA(nPrimTotal), h_fB(nPrimTotal), h_gA(nPrimTotal), h_gB(nPrimTotal);
    for (contactPairs_t i = 0; i < nPrimTotal; ++i) {
        h_map[i] = prims[i].patch;
        h_fA[i] = prims[i].normal;
        h_fB[i] = prims[i].cp;
        h_gA[i] = hostDoubleToFloat3Storage(prims[i].pen);
        h_gB[i] = hostDoubleToFloat3Storage(prims[i].area);
    }

    contactPairs_t *d_map = nullptr, *d_offsets = nullptr, *d_max3 = nullptr;
    contact_t* d_patchTypes = nullptr;
    float3 *d_fA = nullptr, *d_fB = nullptr, *d_gA = nullptr, *d_gB = nullptr, *d_outN = nullptr;
    double *d_outA = nullptr, *d_outP = nullptr, *d_primW = nullptr, *d_patchW = nullptr;
    double3* d_outCP = nullptr;

    DEME_GPU_CALL(cudaMalloc(&d_map, nPrimTotal * sizeof(contactPairs_t)));
    DEME_GPU_CALL(cudaMalloc(&d_patchTypes, nPatchTotal * sizeof(contact_t)));
    DEME_GPU_CALL(cudaMalloc(&d_offsets, (nPatchTotal + 1) * sizeof(contactPairs_t)));
    DEME_GPU_CALL(cudaMalloc(&d_max3, 3 * sizeof(contactPairs_t)));
    DEME_GPU_CALL(cudaMalloc(&d_fA, nPrimTotal * sizeof(float3)));
    DEME_GPU_CALL(cudaMalloc(&d_fB, nPrimTotal * sizeof(float3)));
    DEME_GPU_CALL(cudaMalloc(&d_gA, nPrimTotal * sizeof(float3)));
    DEME_GPU_CALL(cudaMalloc(&d_gB, nPrimTotal * sizeof(float3)));
    DEME_GPU_CALL(cudaMalloc(&d_outA, countPatch * sizeof(double)));
    DEME_GPU_CALL(cudaMalloc(&d_outN, countPatch * sizeof(float3)));
    DEME_GPU_CALL(cudaMalloc(&d_outP, countPatch * sizeof(double)));
    DEME_GPU_CALL(cudaMalloc(&d_outCP, countPatch * sizeof(double3)));
    DEME_GPU_CALL(cudaMalloc(&d_primW, countPrim * sizeof(double)));
    DEME_GPU_CALL(cudaMalloc(&d_patchW, countPatch * sizeof(double)));

    DEME_GPU_CALL(cudaMemcpy(d_map, h_map.data(), nPrimTotal * sizeof(contactPairs_t), cudaMemcpyHostToDevice));
    DEME_GPU_CALL(
        cudaMemcpy(d_patchTypes, h_patchTypes.data(), nPatchTotal * sizeof(contact_t), cudaMemcpyHostToDevice));
    DEME_GPU_CALL(cudaMemcpy(d_fA, h_fA.data(), nPrimTotal * sizeof(float3), cudaMemcpyHostToDevice));
    DEME_GPU_CALL(cudaMemcpy(d_fB, h_fB.data(), nPrimTotal * sizeof(float3), cudaMemcpyHostToDevice));
    DEME_GPU_CALL(cudaMemcpy(d_gA, h_gA.data(), nPrimTotal * sizeof(float3), cudaMemcpyHostToDevice));
    DEME_GPU_CALL(cudaMemcpy(d_gB, h_gB.data(), nPrimTotal * sizeof(float3), cudaMemcpyHostToDevice));

    DualStruct<DEMDataDT> granData;
    granData->geomToPatchMap = d_map;
    granData->contactForcesA = d_fA;
    granData->contactForcesB = d_fB;
    granData->contactPointGeometryA = d_gA;
    granData->contactPointGeometryB = d_gB;
    granData.toDevice();

    buildPatchPrimOffsets(d_map, d_offsets, nPrimTotal, nPatchTotal, stream);
    computeMaxPrimsPerPatchByType(d_offsets, d_patchTypes, nPatchTotal, d_max3, stream);
    DEME_GPU_CALL(cudaStreamSynchronize(stream));

    contactPairs_t h_max3[3] = {0, 0, 0};
    DEME_GPU_CALL(cudaMemcpy(h_max3, d_max3, 3 * sizeof(contactPairs_t), cudaMemcpyDeviceToHost));
    require(h_max3[0] == 0 && h_max3[1] == expectedMaxFan && h_max3[2] == 0,
            label + ": computeMaxPrimsPerPatchByType mismatch");

    // Verify both 1-thread-per-patch (threshold=MAX) and 1-block-per-patch (threshold=0) kernels.
    const std::pair<std::string, contactPairs_t> variants[2] = {
        {"thread", std::numeric_limits<contactPairs_t>::max()},
        {"block", 0},
    };
    for (const auto& [vname, thresh] : variants) {
        aggregatePatchContactsFused(&granData, d_offsets, startPrim, startPatch, countPatch, expectedMaxFan, d_outA,
                                    d_outN, d_outP, d_outCP, d_primW, d_patchW, stream, thresh);
        DEME_GPU_CALL(cudaStreamSynchronize(stream));

        std::vector<double> gotA(countPatch), gotP(countPatch), gotPW(countPatch), gotPrimW(countPrim);
        std::vector<float3> gotN(countPatch);
        std::vector<double3> gotCP(countPatch);
        DEME_GPU_CALL(cudaMemcpy(gotA.data(), d_outA, countPatch * sizeof(double), cudaMemcpyDeviceToHost));
        DEME_GPU_CALL(cudaMemcpy(gotN.data(), d_outN, countPatch * sizeof(float3), cudaMemcpyDeviceToHost));
        DEME_GPU_CALL(cudaMemcpy(gotP.data(), d_outP, countPatch * sizeof(double), cudaMemcpyDeviceToHost));
        DEME_GPU_CALL(cudaMemcpy(gotCP.data(), d_outCP, countPatch * sizeof(double3), cudaMemcpyDeviceToHost));
        DEME_GPU_CALL(cudaMemcpy(gotPrimW.data(), d_primW, countPrim * sizeof(double), cudaMemcpyDeviceToHost));
        DEME_GPU_CALL(cudaMemcpy(gotPW.data(), d_patchW, countPatch * sizeof(double), cudaMemcpyDeviceToHost));

        const std::string tag = label + "[" + vname + "]";
        for (contactPairs_t lp = 0; lp < countPatch; ++lp) {
            near(gotA[lp], refArea[lp], tag + " area", 1e-6, 1e-12);
            near(gotP[lp], refPen[lp], tag + " pen", 1e-6, 1e-12);
            near(gotPW[lp], refPatchW[lp], tag + " patchWeight", 1e-6, 1e-12);
            near(gotN[lp].x, refNormal[lp].x, tag + " normal.x", 1e-5, 1e-6);
            near(gotN[lp].y, refNormal[lp].y, tag + " normal.y", 1e-5, 1e-6);
            near(gotN[lp].z, refNormal[lp].z, tag + " normal.z", 1e-5, 1e-6);
            near(gotCP[lp].x, refCP[lp].x, tag + " cp.x", 1e-5, 1e-9);
            near(gotCP[lp].y, refCP[lp].y, tag + " cp.y", 1e-5, 1e-9);
            near(gotCP[lp].z, refCP[lp].z, tag + " cp.z", 1e-5, 1e-9);
        }
        for (contactPairs_t j = 0; j < countPrim; ++j) {
            near(gotPrimW[j], refPrimW[j], tag + " primWeight", 1e-6, 1e-12);
        }
    }

    cudaFree(d_map);
    cudaFree(d_patchTypes);
    cudaFree(d_offsets);
    cudaFree(d_max3);
    cudaFree(d_fA);
    cudaFree(d_fB);
    cudaFree(d_gA);
    cudaFree(d_gB);
    cudaFree(d_outA);
    cudaFree(d_outN);
    cudaFree(d_outP);
    cudaFree(d_outCP);
    cudaFree(d_primW);
    cudaFree(d_patchW);
    cudaStreamDestroy(stream);
}

void runKernelUnitTests() {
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

        // Exact canceling normals -> votedSum == 0 -> zero-area fallback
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
        // Tight tolerance for deterministic synchronized-mode trajectories across equivalent reduction orders.
        near(it->second, kv.second, "golden " + kv.first, 1e-5, 1e-7);
        const double rel = std::abs(it->second - kv.second) / std::max(std::abs(kv.second), 1e-12);
        max_rel = std::max(max_rel, rel);
    }
    std::cout << "PASS: golden comparison matched all " << metrics.size() << " metrics (max_rel_diff=" << max_rel << ")"
              << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string mode;
        std::filesystem::path golden_path;
        if (argc == 3) {
            mode = argv[1];
            golden_path = argv[2];
        } else if (argc != 1) {
            std::cerr << "Usage: DEMTest_PatchAggregationConsistency [--dump-golden FILE | --check-golden FILE]\n";
            return 2;
        }

        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / "deme_test_patch_aggregation_consistency";
        std::filesystem::create_directories(tmp_dir);

        runKernelUnitTests();

        MetricMap metrics;
        runMeshMeshDynamics(tmp_dir, false, metrics);
        runMeshMeshDynamics(tmp_dir, true, metrics);
        runMeshMeshZeroAreaFallback(metrics);
        runClumpMeshAndMeshAnalytical(tmp_dir, metrics);

        if (mode == "--dump-golden") {
            writeGolden(golden_path, metrics);
            std::cout << "Wrote " << metrics.size() << " golden metrics to " << golden_path << std::endl;
        } else if (mode == "--check-golden") {
            checkGolden(golden_path, metrics);
        }

        std::filesystem::remove_all(tmp_dir);
        std::cout << "PASS: DEMTest_PatchAggregationConsistency" << std::endl;
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "FAIL: " << err.what() << std::endl;
        return 1;
    }
}
