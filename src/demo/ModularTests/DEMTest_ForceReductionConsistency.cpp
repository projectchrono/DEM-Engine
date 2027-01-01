//  Copyright (c) 2026, SBEL GPU Development Team
//  Copyright (c) 2026, University of Wisconsin - Madison
//
//	SPDX-License-Identifier: BSD-3-Clause

// =============================================================================
// Deterministic consistency and regression test for:
//   1. Uniform high-fan-in force/torque atomicAdd reduction across both
//      out-of-place (forceToAcc, SetCollectAccRightAfterForceCalc(false)) and
//      in-place (ForceInKernelReductionStrat, SetCollectAccRightAfterForceCalc(true)):
//        - High fan-in (529 active + 35 inactive extra-margin spheres = 564
//          spheres, asserting actual potential-pair tail occupancy and exact
//          nonzero-contributor counts) onto a single UNTRACKED fixed analytical
//          plane and a single UNTRACKED fixed subdivided mesh plate, checking
//          direct GetOwnerAcc / GetOwnerAngAcc reaction wrenches and Newton's
//          3rd law.
//        - Sparse multi-owner fan-in across 3 distinct-mass fixed walls + 73
//          colliding spheres, checking individual per-wall (Fx,Fy,Fz) and
//          (Tx,Ty,Tz) against an independent CPU wrench sum over contact info.
//        - Noncontiguous warp peer masks (even lanes hitting wall 0 and odd
//          lanes hitting wall 1 -> masks 0x55555555 and 0xAAAAAAAA).
//        - Torque-only contributions (force == 0, A/B_only_torque != 0) across
//          multi-warp fan-in in both out-of-place and in-place modes.
//   2. Default frictional and frictionless Hertzian force models across
//      CoR = 0.0 (DEME_TINY_FLOAT branch), 0.5, and 1.0 (logf(1) == 0).
//      The last two are verified after full post-impact separation (pos.z > r).
//
// Optional CLI flags record and check golden observables against a baseline:
//   DEMTest_ForceReductionConsistency [--dump-golden FILE | --check-golden FILE]
// =============================================================================

#include "DEM/API.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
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
        oss << label << ": actual=" << std::setprecision(15) << actual << " expected=" << expected << " diff=" << diff
            << " bound=" << bound;
        throw std::runtime_error(oss.str());
    }
}

void runComparatorSelfTests() {
    require(!isNear(0.0, 1e-4, 1e-4, 1e-10), "comparator self-test: accepted zero for 1e-4");
    require(!isNear(0.45, 0.50, 5e-2, 1e-4), "comparator self-test: accepted 10% error");
    require(!isNear(std::numeric_limits<double>::quiet_NaN(), 0.0, 1e-4, 1e-6), "comparator self-test: accepted NaN");
}

// Top face only. A bottom face in the same bin would add a second, force-free candidate pair for every sphere, because
// the directional candidate check accepts any sphere behind a triangle. At most 16 lanes of a warp would then carry a
// force, and the block-level reduction would never run.
void writeFlatPlateObj(const std::filesystem::path& path, double hx, double hy, int nx, int ny) {
    std::ofstream out(path);
    for (int iy = 0; iy <= ny; ++iy) {
        const double y = -hy + (2.0 * hy * iy) / ny;
        for (int ix = 0; ix <= nx; ++ix) {
            const double x = -hx + (2.0 * hx * ix) / nx;
            out << "v " << x << " " << y << " 0.0\n";
        }
    }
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
}

bool hasNonZero3(const float3& v) {
    return v.x != 0.f || v.y != 0.f || v.z != 0.f;
}

using MetricMap = std::map<std::string, double>;

struct OwnerWrench {
    double3 force = make_double3(0.0, 0.0, 0.0);
    double3 torque = make_double3(0.0, 0.0, 0.0);
};

// Reconstruct exact per-owner contact wrench (global force + owner-local torque about owner CoM) from recorded
// contacts, reading A and B forces/torques independently and rotating total torque into each owner's local frame.
std::map<bodyID_t, OwnerWrench> computeCpuOwnerWrenches(const std::shared_ptr<ContactInfoContainer>& info,
                                                        const std::vector<float3>& owner_pos,
                                                        const std::vector<float4>& owner_oriq) {
    std::map<bodyID_t, OwnerWrench> wrenches;
    const auto& ownersA = info->GetAOwner();
    const auto& ownersB = info->GetBOwner();
    const auto& forcesA = info->GetForceA();
    const auto& forcesB = info->GetForceB();
    const auto& points = info->GetPoint();
    const auto& torquesA = info->GetTorqueA();
    const auto& torquesB = info->GetTorqueB();
    const auto addContact = [&](bodyID_t owner, const double3& p, const double3& f, const double3& t) {
        OwnerWrench& w = wrenches[owner];
        w.force += f;
        w.torque += cross(p - to_double3(owner_pos[owner]), f) + t;
    };
    for (size_t i = 0; i < info->Size(); ++i) {
        const double3 p = to_double3(points[i]);
        addContact(ownersA[i], p, to_double3(forcesA[i]), to_double3(torquesA[i]));
        addContact(ownersB[i], p, to_double3(forcesB[i]), to_double3(torquesB[i]));
    }
    // Rotate each owner's summed global torque into its local frame to match I_local * GetOwnerAngAcc.
    for (auto& [owner, w] : wrenches) {
        const float4 q = owner_oriq[owner];
        const float4 q_inv = make_float4(-q.x, -q.y, -q.z, q.w);
        applyOriQToVector3(w.torque, q_inv);
    }
    return wrenches;
}

// Wrench that the solver applied to an owner, recovered from its accelerations (general diagonal MOI).
OwnerWrench wrenchFromAcc(const float3& acc, const float3& ang_acc, double mass, const float3& moi) {
    OwnerWrench w;
    w.force = mass * to_double3(acc);
    w.torque = make_double3(static_cast<double>(moi.x) * ang_acc.x, static_cast<double>(moi.y) * ang_acc.y,
                            static_cast<double>(moi.z) * ang_acc.z);
    return w;
}

OwnerWrench wrenchFromAcc(const float3& acc, const float3& ang_acc, double mass, double moi) {
    return wrenchFromAcc(acc, ang_acc, mass, make_float3(static_cast<float>(moi)));
}

// Compare all six wrench components. Only the absolute torque tolerance depends on the case (lever arms differ).
void nearWrench(const OwnerWrench& actual,
                const OwnerWrench& expected,
                const std::string& label,
                double torque_abs_tol) {
    near(actual.force.x, expected.force.x, label + " Fx", 2e-4, 1e-4);
    near(actual.force.y, expected.force.y, label + " Fy", 2e-4, 1e-4);
    near(actual.force.z, expected.force.z, label + " Fz", 2e-4, 1e-4);
    near(actual.torque.x, expected.torque.x, label + " Tx", 2e-4, torque_abs_tol);
    near(actual.torque.y, expected.torque.y, label + " Ty", 2e-4, torque_abs_tol);
    near(actual.torque.z, expected.torque.z, label + " Tz", 2e-4, torque_abs_tol);
}

void runOracleSelfTests() {
    // Planted oracle self-test 1: independent B-only force/torque must NOT be fabricated by negating A.
    const unsigned int content = CNT_OUTPUT_CONTENT::OWNER | CNT_OUTPUT_CONTENT::FORCE | CNT_OUTPUT_CONTENT::TORQUE |
                                 CNT_OUTPUT_CONTENT::CNT_POINT;
    const std::vector<std::pair<std::string, std::string>> no_keys;
    auto info = std::make_shared<ContactInfoContainer>(content, no_keys);
    info->ResizeAll(1);
    info->GetAOwner()[0] = 0;
    info->GetBOwner()[0] = 1;
    info->GetPoint()[0] = make_float3(0.f);
    info->GetForceA()[0] = make_float3(0.f);
    info->GetTorqueA()[0] = make_float3(0.f);
    info->GetForceB()[0] = make_float3(0.f, 3.f, 0.f);
    info->GetTorqueB()[0] = make_float3(0.f, 0.f, 4.f);
    const std::vector<float3> positions = {make_float3(0.f), make_float3(0.f)};
    const std::vector<float4> id_quats = {make_float4(0.f, 0.f, 0.f, 1.f), make_float4(0.f, 0.f, 0.f, 1.f)};
    const auto w_b = computeCpuOwnerWrenches(info, positions, id_quats).at(1);
    near(w_b.force.y, 3.0, "oracle self-test B-only Fy", 1e-12, 1e-12);
    near(w_b.torque.z, 4.0, "oracle self-test B-only Tz", 1e-12, 1e-12);
    require(!isNear(0.0, w_b.force.y, 2e-4, 1e-4), "oracle self-test must reject dropped B reaction");

    // Planted oracle self-test 2: +90 deg Z-rotated owner under global +Y torque -> local +X torque.
    info->GetForceB()[0] = make_float3(0.f);
    info->GetTorqueB()[0] = make_float3(0.f);
    info->GetTorqueA()[0] = make_float3(0.f, 2.f, 0.f);
    const float s = std::sqrt(0.5f);
    const std::vector<float4> rot_quats = {make_float4(0.f, 0.f, s, s), make_float4(0.f, 0.f, 0.f, 1.f)};
    const auto w_rot = computeCpuOwnerWrenches(info, positions, rot_quats).at(0);
    const OwnerWrench expected_local = wrenchFromAcc(make_float3(0.f), make_float3(1.f, 0.f, 0.f), 1.0, 2.0);
    nearWrench(expected_local, w_rot, "oracle self-test +90deg Z local torque", 1e-5);
}

// Add an analytical wall that the tests never Track(), so its owner has to be found through its family.
void addPlaneWall(DEMSolver& solver,
                  const float3& pos,
                  const float3& normal,
                  const std::shared_ptr<DEMMaterial>& mat,
                  unsigned int family,
                  float mass,
                  const float3& moi) {
    auto wall = solver.AddBCPlane(pos, normal, mat);
    wall->SetFamily(family);
    wall->SetMass(mass);
    wall->SetMOI(moi);
}

// Each wall is alone in its family, so the first match is the wall.
bodyID_t findOwnerOfFamily(const std::vector<unsigned int>& families, unsigned int family, const std::string& tag) {
    const auto it = std::find(families.begin(), families.end(), family);
    require(it != families.end(), tag + ": failed to locate the owner in family " + std::to_string(family));
    return static_cast<bodyID_t>(it - families.begin());
}

// Case 1: High-fan-in asymmetric load (529 active + 35 inactive extra-margin spheres = 564 spheres ->
// 2 full 256-thread blocks + 52-lane tail block with a 20-lane partial tail warp) hitting a SINGLE UNTRACKED
// fixed body (either analytical plane or subdivided mesh plate).
void runHighFanInFixedWall(const std::filesystem::path& tmp_dir,
                           bool use_mesh_wall,
                           bool collect_in_place,
                           MetricMap& metrics) {
    const std::string tag =
        std::string(use_mesh_wall ? "fanin_mesh_" : "fanin_anal_") + (collect_in_place ? "inplace" : "outofplace");

    DEMSolver solver(1);
    solver.SetVerbosity("ERROR");
    solver.InstructBoxDomainDimension(2.0f, 2.0f, 2.0f);
    solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, -9.81f));
    solver.SetTimeStepSize(1e-5f);
    solver.SetSynchronizedMode();
    solver.SetCollectAccRightAfterForceCalc(collect_in_place);
    solver.SetContactOutputContent({"OWNER", "FORCE", "POINT", "TORQUE"});
    solver.SetFamilyFixed(10);
    solver.SetFamilyExtraMargin(1, 0.002f);
    solver.SetInitBinNumTarget(16);
    solver.SetErrorOutAvgContacts(10000);

    auto mat_sph = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.4f}, {"mu", 0.35f}, {"Crr", 0.0f}});
    auto mat_wall = solver.LoadMaterial({{"E", 1e8f}, {"nu", 0.3f}, {"CoR", 0.4f}, {"mu", 0.35f}, {"Crr", 0.0f}});

    constexpr float wall_mass = 10.f;
    constexpr float wall_moi = 2.f;

    // Deliberately do NOT call solver.Track() on the fixed wall to verify untracked owner acceleration queries.
    if (use_mesh_wall) {
        const std::filesystem::path plate_path = tmp_dir / "fanin_plate_4x4.obj";
        writeFlatPlateObj(plate_path, 0.6, 0.6, 4, 4);
        auto plate = solver.AddWavefrontMeshObject(plate_path.string(), mat_wall);
        plate->SplitIntoConvexPatches(15.0f);
        plate->SetInitPos(make_float3(0.f, 0.f, 0.f));
        plate->SetFamily(10);
        plate->SetContactRadius(0.f);
        plate->SetMass(wall_mass);
        plate->SetMOI(make_float3(wall_moi));
    } else {
        addPlaneWall(solver, make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat_wall, 10, wall_mass,
                     make_float3(wall_moi));
    }

    // Exact 529 active spheres (23 x 23) placed asymmetrically in X in [+0.05, +0.49] + exact 35 hovering
    // inactive extra-margin spheres = 564 total spheres (2*256 + 52 -> 2 full blocks + 20-lane partial tail warp).
    constexpr float r = 0.004f;
    constexpr float sph_mass = 2e-3f;
    constexpr int target_active = 23 * 23;  // 529
    constexpr int target_hover = 35;
    auto sph_tpl = solver.LoadSphereType(sph_mass, r, mat_sph);
    std::vector<float3> pts;
    std::vector<float3> vels;
    pts.reserve(target_active + target_hover);
    vels.reserve(target_active + target_hover);
    for (int iy = 0; iy < 23; ++iy) {
        for (int ix = 0; ix < 23; ++ix) {
            const float x = 0.05f + 0.02f * ix;
            const float y = -0.22f + 0.02f * iy;
            const float z = r - 1.5e-4f - 1e-5f * static_cast<float>((ix + iy) % 4);
            pts.push_back(make_float3(x, y, z));
            vels.push_back(make_float3(0.15f, -0.05f, -0.10f));
            const int idx = iy * 23 + ix;
            const int hover = idx / 15;
            if (idx % 15 == 0 && hover < target_hover) {
                // Place hovers on a 0.02 m grid well outside 2*(r + extra_margin) = 0.012 m and inside [-0.6, 0.6]
                // so zero hover-hover or hover-active SS pairs occur (exact 564 wall potential pairs).
                const float hx = -0.05f - 0.02f * static_cast<float>(hover % 7);
                const float hy = -0.20f + 0.02f * static_cast<float>(hover / 7);
                pts.push_back(make_float3(hx, hy, r + 0.0012f));
                vels.push_back(make_float3(0.f, 0.f, 0.f));
            }
        }
    }
    require(pts.size() == target_active + target_hover, tag + ": exact sphere/hover setup count mismatch");
    const size_t n_spheres = pts.size();
    auto batch = solver.AddClumps(sph_tpl, pts);
    batch->SetVel(vels);
    batch->SetFamily(1);

    solver.Initialize();
    // Run 5 synchronized steps (50 us) so all 529 active spheres remain in active compression and tangential sliding.
    solver.DoDynamicsThenSync(5e-5f);

    // Assert actual candidate count (including partial tail warp & non-multiple-of-256 block) and nonzero contributors.
    const size_t potential_pairs = solver.GetNumContacts();
    require(potential_pairs == n_spheres, tag + ": expected exact 564 potential pairs (529 active + 35 margin), got " +
                                              std::to_string(potential_pairs));

    const auto info = solver.GetContactDetailedInfo();
    const auto& forces = info->GetForce();
    const auto nonzero_contributors = std::count_if(forces.begin(), forces.end(), hasNonZero3);
    require(nonzero_contributors == target_active,
            tag + ": expected exact 529 nonzero force contributors, got " + std::to_string(nonzero_contributors));

    const auto fams = solver.GetOwnerFamily(0, static_cast<bodyID_t>(n_spheres + 1));
    const bodyID_t wall_owner = findOwnerOfFamily(fams, 10, tag);
    require(std::count(fams.begin(), fams.end(), 1u) == target_active + target_hover,
            tag + ": sphere owner count mismatch");

    const auto all_acc = solver.GetOwnerAcc(0, static_cast<bodyID_t>(fams.size()));
    const auto all_ang = solver.GetOwnerAngAcc(0, static_cast<bodyID_t>(fams.size()));
    const auto all_pos = solver.GetOwnerPosition(0, static_cast<bodyID_t>(fams.size()));
    const auto all_oriq = solver.GetOwnerOriQ(0, static_cast<bodyID_t>(fams.size()));
    const auto all_vel = solver.GetOwnerVelocity(0, static_cast<bodyID_t>(fams.size()));

    const OwnerWrench wall = wrenchFromAcc(all_acc[wall_owner], all_ang[wall_owner], wall_mass, wall_moi);
    require(wall.force.z < -10.0,
            tag + ": expected strong downward reaction force, got " + std::to_string(wall.force.z));
    require(wall.force.x > 1.0,
            tag + ": expected nonzero tangential reaction force, got " + std::to_string(wall.force.x));
    require(wall.torque.y > 1.0,
            tag + ": expected nonzero reaction torque about +Y, got " + std::to_string(wall.torque.y));

    // Compare wall acceleration & angular acceleration directly against CPU wrench oracle over recorded contacts.
    nearWrench(wall, computeCpuOwnerWrenches(info, all_pos, all_oriq).at(wall_owner), tag + " wall vs CPU oracle", 1e-3);

    // Newton's 3rd law check across all spheres and the untracked fixed wall.
    double3 sum_sph_force = make_double3(0.0, 0.0, 0.0);
    double sum_z = 0.0, sum_vx = 0.0;
    for (bodyID_t oid = 0; oid < fams.size(); ++oid) {
        if (oid == wall_owner) {
            continue;
        }
        sum_sph_force += static_cast<double>(sph_mass) * to_double3(all_acc[oid]);
        sum_z += all_pos[oid].z;
        sum_vx += all_vel[oid].x;
    }
    near(wall.force.x, -sum_sph_force.x, tag + " Newton3 Fx", 2e-4, 1e-4);
    near(wall.force.y, -sum_sph_force.y, tag + " Newton3 Fy", 2e-4, 1e-4);
    near(wall.force.z, -sum_sph_force.z, tag + " Newton3 Fz", 2e-4, 1e-4);

    metrics[tag + ".wall_fx"] = wall.force.x;
    metrics[tag + ".wall_fz"] = wall.force.z;
    metrics[tag + ".wall_ty"] = wall.torque.y;
    metrics[tag + ".mean_z"] = sum_z / static_cast<double>(n_spheres);
    metrics[tag + ".mean_vx"] = sum_vx / static_cast<double>(n_spheres);
}

// Case 2: Multi-owner sparse fan-in (3 distinct-mass fixed analytical walls + 73 colliding spheres).
// Checks EACH wall's individual (Fx,Fy,Fz) and (Tx,Ty,Tz) against an independent per-owner CPU wrench oracle,
// so swapping or dropping any wall's reaction immediately fails.
void runSparseMultiOwnerFanIn(bool collect_in_place, MetricMap& metrics) {
    const std::string tag = std::string("sparse_") + (collect_in_place ? "inplace" : "outofplace");

    DEMSolver solver(1);
    solver.SetVerbosity("ERROR");
    solver.InstructBoxDomainDimension(1.0f, 1.0f, 1.0f);
    solver.SetGravitationalAcceleration(make_float3(3.f, -2.f, -9.81f));
    solver.SetTimeStepSize(1e-5f);
    solver.SetSynchronizedMode();
    solver.SetCollectAccRightAfterForceCalc(collect_in_place);
    solver.SetContactOutputContent({"OWNER", "FORCE", "POINT", "TORQUE"});
    solver.SetFamilyFixed(10);
    solver.SetFamilyFixed(11);
    solver.SetFamilyFixed(12);
    solver.SetInitBinNumTarget(16);

    auto mat = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.45f}, {"mu", 0.30f}, {"Crr", 0.0f}});

    // 3 distinct fixed walls with distinct families, masses, and MOIs.
    constexpr float m_floor = 3.f, m_x = 5.f, m_y = 7.f;
    constexpr float i_floor = 1.2f, i_x = 1.5f, i_y = 2.0f;

    addPlaneWall(solver, make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat, 10, m_floor,
                 make_float3(i_floor));
    addPlaneWall(solver, make_float3(0.05f, 0.f, 0.f), make_float3(-1.f, 0.f, 0.f), mat, 11, m_x, make_float3(i_x));
    addPlaneWall(solver, make_float3(0.f, -0.05f, 0.f), make_float3(0.f, 1.f, 0.f), mat, 12, m_y, make_float3(i_y));

    constexpr float r = 0.005f;
    constexpr float m = 1.5e-3f;
    auto sph_tpl = solver.LoadSphereType(m, r, mat);
    std::vector<float3> pts;
    for (int iz = 0; iz < 3 && pts.size() < 73; ++iz) {
        for (int iy = 0; iy < 5 && pts.size() < 73; ++iy) {
            for (int ix = 0; ix < 5 && pts.size() < 73; ++ix) {
                pts.push_back(
                    make_float3(0.05f - r - ix * 1.96f * r, -0.05f + r + iy * 1.96f * r, r - 1e-4f + iz * 1.96f * r));
            }
        }
    }
    auto batch = solver.AddClumps(sph_tpl, pts);
    batch->SetFamily(1);

    solver.Initialize();
    solver.DoDynamicsThenSync(2e-3f);

    const bodyID_t n_owners = static_cast<bodyID_t>(pts.size() + 3);
    const auto fams = solver.GetOwnerFamily(0, n_owners);
    const auto accs = solver.GetOwnerAcc(0, n_owners);
    const auto angs = solver.GetOwnerAngAcc(0, n_owners);
    const auto poss = solver.GetOwnerPosition(0, n_owners);
    const auto oriqs = solver.GetOwnerOriQ(0, n_owners);
    const auto info = solver.GetContactDetailedInfo();
    const auto cpu_wrenches = computeCpuOwnerWrenches(info, poss, oriqs);

    auto verifyWall = [&](unsigned int family, float mass, float moi, const std::string& wname) {
        const bodyID_t oid = findOwnerOfFamily(fams, family, tag);
        require(cpu_wrenches.count(oid) > 0, tag + ": missing contacts on " + wname);
        const OwnerWrench w = wrenchFromAcc(accs[oid], angs[oid], mass, moi);
        nearWrench(w, cpu_wrenches.at(oid), tag + " " + wname, 1e-4);
        metrics[tag + "." + wname + ".fx"] = w.force.x;
        metrics[tag + "." + wname + ".fy"] = w.force.y;
        metrics[tag + "." + wname + ".fz"] = w.force.z;
        metrics[tag + "." + wname + ".tx"] = w.torque.x;
        metrics[tag + "." + wname + ".ty"] = w.torque.y;
        metrics[tag + "." + wname + ".tz"] = w.torque.z;
    };

    verifyWall(10, m_floor, i_floor, "floor");
    verifyWall(11, m_x, i_x, "side_x");
    verifyWall(12, m_y, i_y, "side_y");

    require(metrics[tag + ".floor.fz"] < -0.5, tag + ": floor must carry downward normal reaction");
    require(metrics[tag + ".side_x.fx"] > 0.05, tag + ": side_x must carry +X normal reaction");
    require(metrics[tag + ".side_y.fy"] < -0.05, tag + ": side_y must carry -Y normal reaction");
}

// Case 3a: Noncontiguous warp peer masks (even lanes hitting wall 0, odd lanes hitting wall 1 -> interleaved
// 0x55555555 / 0xAAAAAAAA masks) across 2 full warps (64 spheres: even -> wall0, odd -> wall1).
void runNoncontiguousMaskTest(bool collect_in_place, MetricMap& metrics) {
    const std::string tag = std::string("noncontig_") + (collect_in_place ? "inplace" : "outofplace");

    DEMSolver solver(1);
    solver.SetVerbosity("ERROR");
    solver.InstructBoxDomainDimension(2.0f, 2.0f, 2.0f);
    solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, -9.81f));
    solver.SetTimeStepSize(1e-5f);
    solver.SetSynchronizedMode();
    solver.SetCollectAccRightAfterForceCalc(collect_in_place);
    solver.SetContactOutputContent({"OWNER", "FORCE", "POINT", "TORQUE"});
    solver.SetFamilyFixed(10);
    solver.SetFamilyFixed(11);
    // Disable cross-wall contacts so even spheres (family 1) contact ONLY wall 0 (family 10),
    // and odd spheres (family 2) contact ONLY wall 1 (family 11).
    solver.DisableContactBetweenFamilies(1, 11);
    solver.DisableContactBetweenFamilies(2, 10);
    solver.DisableContactBetweenFamilies(1, 2);
    solver.SetInitBinNumTarget(16);

    auto mat = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.4f}, {"mu", 0.3f}, {"Crr", 0.0f}});
    constexpr float m0 = 4.f, i0 = 1.5f;
    constexpr float m1 = 6.f, i1 = 2.5f;
    addPlaneWall(solver, make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat, 10, m0, make_float3(i0));
    addPlaneWall(solver, make_float3(0.f, 0.f, 0.04f), make_float3(0.f, 0.f, 1.f), mat, 11, m1, make_float3(i1));

    constexpr float r = 0.004f;
    auto sph = solver.LoadSphereType(2e-3f, r, mat);
    // Add spheres alternating even/odd so consecutive sphere IDs (and sorted idPatchA entries!) alternate
    // between ownerB = w0 (even lanes) and ownerB = w1 (odd lanes).
    for (int k = 0; k < 64; ++k) {
        const bool is_even = (k % 2 == 0);
        const float x = -0.60f + 0.02f * k;
        const float z_base = is_even ? 0.f : 0.04f;
        const float overlap = is_even ? 1.8e-4f : 2.6e-4f;
        auto b = solver.AddClumps(sph, make_float3(x, is_even ? 0.10f : -0.15f, z_base + r - overlap));
        b->SetVel(make_float3(is_even ? 0.2f : -0.15f, 0.f, -0.05f));
        b->SetFamily(is_even ? 1 : 2);
    }

    solver.Initialize();
    solver.DoDynamicsThenSync(4e-5f);

    require(solver.GetNumContacts() == 64, tag + ": expected exact 64 alternating SA contacts");
    const bodyID_t n_owners = 66;
    const auto fams = solver.GetOwnerFamily(0, n_owners);
    const auto accs = solver.GetOwnerAcc(0, n_owners);
    const auto angs = solver.GetOwnerAngAcc(0, n_owners);
    const auto poss = solver.GetOwnerPosition(0, n_owners);
    const auto oriqs = solver.GetOwnerOriQ(0, n_owners);
    const auto info = solver.GetContactDetailedInfo();
    const auto wrenches = computeCpuOwnerWrenches(info, poss, oriqs);

    const bodyID_t o0 = findOwnerOfFamily(fams, 10, tag);
    const bodyID_t o1 = findOwnerOfFamily(fams, 11, tag);

    // Assert actual per-32-lane B-owner nonzero masks so alternating noncontiguous warp reduction is proven, not assumed.
    const auto& ob = info->GetBOwner();
    const auto& fb = info->GetForceB();
    require(info->Size() == 64, tag + ": expected 64 recorded contacts");
    for (size_t base = 0; base < info->Size(); base += 32) {
        uint32_t mask0 = 0u, mask1 = 0u;
        for (size_t lane = 0; lane < 32; ++lane) {
            require(hasNonZero3(fb[base + lane]), tag + ": expected nonzero B force on every alternating contact");
            if (ob[base + lane] == o0) {
                mask0 |= (1u << lane);
            } else if (ob[base + lane] == o1) {
                mask1 |= (1u << lane);
            }
        }
        require((mask0 == 0x55555555u && mask1 == 0xAAAAAAAAu) || (mask0 == 0xAAAAAAAAu && mask1 == 0x55555555u),
                tag + ": expected alternating noncontiguous B-owner warp masks 0x55555555 / 0xAAAAAAAA");
    }

    const OwnerWrench w0 = wrenchFromAcc(accs[o0], angs[o0], m0, i0);
    const OwnerWrench w1 = wrenchFromAcc(accs[o1], angs[o1], m1, i1);
    nearWrench(w0, wrenches.at(o0), tag + " w0", 1e-4);
    nearWrench(w1, wrenches.at(o1), tag + " w1", 1e-4);

    // Walls must have opposite tangential friction signs and distinct normal forces.
    require(w0.force.x > 0.5 && w1.force.x < -0.5, tag + ": alternating walls should have opposite Fx");
    metrics[tag + ".w0_fz"] = w0.force.z;
    metrics[tag + ".w1_fz"] = w1.force.z;
}

// Case 3b: Torque-only contribution test (force == 0, A_only_torque = +T, B_only_torque = -T).
// Exercises both n_sph = 49 (32 + 17 -> TWO staged warps > 16 merging in Stage 2!) and n_sph = 16 (non-hot boundary).
void runTorqueOnlyTest(bool collect_in_place) {
    for (int n_sph : {16, 49}) {
        const std::string tag =
            std::string("torque_only_") + std::to_string(n_sph) + "_" + (collect_in_place ? "inplace" : "outofplace");

        DEMSolver solver(1);
        solver.SetVerbosity("ERROR");
        solver.InstructBoxDomainDimension(2.0f, 2.0f, 2.0f);
        solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, 0.f));
        solver.SetTimeStepSize(1e-5f);
        solver.SetSynchronizedMode();
        solver.SetCollectAccRightAfterForceCalc(collect_in_place);
        solver.SetFamilyFixed(10);
        solver.SetInitBinNumTarget(16);
        solver.DefineContactForceModel(R"(
            if (overlapDepth > 0) {
                force = make_float3(0.f, 0.f, 0.f);
                A_only_torque = make_float3(0.04f, -0.02f, 0.03f);
                B_only_torque = make_float3(-0.04f, 0.02f, -0.03f);
            }
        )");

        auto mat = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.5f}});
        const float3 wall_moi = make_float3(2.f, 3.f, 4.f);
        addPlaneWall(solver, make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat, 10, 10.f, wall_moi);

        constexpr float r = 0.004f;
        constexpr float m_sph = 1e-3f;
        const float i_sph = 0.4f * m_sph * r * r;
        auto sph = solver.LoadSphereType(m_sph, r, mat);
        std::vector<float3> pts;
        pts.reserve(n_sph);
        for (int k = 0; k < n_sph; ++k) {
            pts.push_back(make_float3(-0.5f + 0.02f * k, 0.f, r - 2e-4f));
        }
        auto batch = solver.AddClumps(sph, pts);
        batch->SetFamily(1);

        solver.Initialize();
        solver.DoDynamicsThenSync(1e-5f);

        require(solver.GetNumContacts() == static_cast<size_t>(n_sph),
                tag + ": expected exact " + std::to_string(n_sph) + " active torque-only contacts");
        const auto fams = solver.GetOwnerFamily(0, static_cast<bodyID_t>(n_sph + 1));
        const auto accs = solver.GetOwnerAcc(0, static_cast<bodyID_t>(n_sph + 1));
        const auto angs = solver.GetOwnerAngAcc(0, static_cast<bodyID_t>(n_sph + 1));
        for (bodyID_t oid = 0; oid < static_cast<bodyID_t>(n_sph + 1); ++oid) {
            near(accs[oid].x, 0.0, tag + " ax", 0.0, 1e-12);
            near(accs[oid].y, 0.0, tag + " ay", 0.0, 1e-12);
            near(accs[oid].z, 0.0, tag + " az", 0.0, 1e-12);
            if (fams[oid] == 10) {
                near(angs[oid].x, -n_sph * 0.04 / wall_moi.x, tag + " wall alpha_x", 1e-5, 1e-7);
                near(angs[oid].y, +n_sph * 0.02 / wall_moi.y, tag + " wall alpha_y", 1e-5, 1e-7);
                near(angs[oid].z, -n_sph * 0.03 / wall_moi.z, tag + " wall alpha_z", 1e-5, 1e-7);
            } else {
                near(angs[oid].x, +0.04 / i_sph, tag + " sph alpha_x", 1e-5, 1e-4);
                near(angs[oid].y, -0.02 / i_sph, tag + " sph alpha_y", 1e-5, 1e-4);
                near(angs[oid].z, +0.03 / i_sph, tag + " sph alpha_z", 1e-5, 1e-4);
            }
        }
    }
}

// Case 3c: Dominant A-side & B-side owner fan-in with fixed-pose clumps (11 flat 70-sphere clumps on a fixed plane,
// every 7th sphere in the extra-margin zero-force zone). Fixes both families so poses match force time exactly,
// and asserts >= 2 qualifying (>16-lane) warps for the SAME owner inside the SAME 256-thread block on BOTH sides.
void runDominantASideClumpTest(bool collect_in_place, MetricMap& metrics) {
    const std::string tag = std::string("dominant_a_") + (collect_in_place ? "inplace" : "outofplace");

    DEMSolver solver(1);
    solver.SetVerbosity("ERROR");
    solver.InstructBoxDomainDimension(2.0f, 2.0f, 2.0f);
    solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, -9.81f));
    solver.SetTimeStepSize(1e-5f);
    solver.SetSynchronizedMode();
    solver.SetCollectAccRightAfterForceCalc(collect_in_place);
    solver.SetContactOutputContent({"OWNER", "FORCE", "POINT", "TORQUE"});
    solver.SetFamilyFixed(1);
    solver.SetFamilyFixed(10);
    solver.SetFamilyExtraMargin(1, 0.002f);
    solver.SetInitBinNumTarget(16);
    solver.SetErrorOutAvgContacts(10000);

    auto mat = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.4f}, {"mu", 0.35f}, {"Crr", 0.0f}});
    constexpr float wall_mass = 10.f, wall_moi = 2.f, clump_mass = 0.2f, clump_moi = 1e-3f, r = 0.004f;
    addPlaneWall(solver, make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat, 10, wall_mass,
                 make_float3(wall_moi));

    constexpr int per_clump = 70, n_clumps = 11;
    std::vector<float3> rel;
    rel.reserve(per_clump);
    for (int i = 0; i < per_clump; ++i) {
        rel.push_back(make_float3(0.02f * (i % 10) - 0.05f, 0.02f * (i / 10) - 0.04f,
                                  i % 7 == 0 ? 1.35e-3f : -1e-5f * static_cast<float>(i % 4)));
    }
    auto tpl = solver.LoadClumpType(clump_mass, make_float3(clump_moi), std::vector<float>(per_clump, r), rel, mat);
    std::vector<float3> pos, vel;
    pos.reserve(n_clumps);
    vel.reserve(n_clumps);
    for (int c = 0; c < n_clumps; ++c) {
        pos.push_back(make_float3(-0.6f + 0.25f * (c % 5), -0.4f + 0.25f * (c / 5), r - 1.5e-4f));
        vel.push_back(make_float3(0.15f - 0.02f * c, -0.05f + 0.01f * c, -0.10f));
    }
    auto batch = solver.AddClumps(tpl, pos);
    batch->SetVel(vel);
    batch->SetFamily(1);

    solver.Initialize();
    solver.DoDynamicsThenSync(2e-5f);

    const auto info = solver.GetContactDetailedInfo();
    require(info->Size() == static_cast<size_t>(per_clump * n_clumps),
            tag + ": expected exact 770 sphere-plane pairs, got " + std::to_string(info->Size()));

    // Require >= 2 qualifying (>16-lane) warps for the SAME owner inside the SAME 256-thread block on BOTH sides.
    int blocks_with_merge_a = 0, blocks_with_merge_b = 0;
    const auto& oa = info->GetAOwner();
    const auto& ob = info->GetBOwner();
    const auto& fa = info->GetForceA();
    const auto& fb = info->GetForceB();
    for (size_t blk = 0; blk < info->Size(); blk += 256) {
        const size_t blk_end = std::min(blk + 256, info->Size());
        std::map<bodyID_t, int> hot_warps_a, hot_warps_b;
        for (size_t w = blk; w < blk_end; w += 32) {
            const size_t w_end = std::min(w + 32, blk_end);
            std::map<bodyID_t, int> la, lb;
            for (size_t i = w; i < w_end; ++i) {
                if (hasNonZero3(fa[i])) ++la[oa[i]];
                if (hasNonZero3(fb[i])) ++lb[ob[i]];
            }
            for (const auto& [o, cnt] : la) {
                if (cnt > 16) ++hot_warps_a[o];
            }
            for (const auto& [o, cnt] : lb) {
                if (cnt > 16) ++hot_warps_b[o];
            }
        }
        for (const auto& [o, wcnt] : hot_warps_a) {
            if (wcnt >= 2) {
                ++blocks_with_merge_a;
                break;
            }
        }
        for (const auto& [o, wcnt] : hot_warps_b) {
            if (wcnt >= 2) {
                ++blocks_with_merge_b;
                break;
            }
        }
    }
    require(blocks_with_merge_a >= 1 && blocks_with_merge_b >= 1,
            tag + ": expected >=2 qualifying warps for the same owner in the same 256-thread block on BOTH A and B");

    const bodyID_t n_owners = static_cast<bodyID_t>(n_clumps + 1);
    const auto fams = solver.GetOwnerFamily(0, n_owners);
    const auto accs = solver.GetOwnerAcc(0, n_owners);
    const auto angs = solver.GetOwnerAngAcc(0, n_owners);
    const auto poss = solver.GetOwnerPosition(0, n_owners);
    const auto oriqs = solver.GetOwnerOriQ(0, n_owners);
    const auto cpu_wrenches = computeCpuOwnerWrenches(info, poss, oriqs);
    require(cpu_wrenches.size() == n_owners, tag + ": expected contacts on wall and all clumps");

    const bodyID_t wall_owner = findOwnerOfFamily(fams, 10, tag);
    double sum_clump_fz = 0.0, sum_clump_ty = 0.0;
    for (bodyID_t oid = 0; oid < n_owners; ++oid) {
        const bool is_wall = (oid == wall_owner);
        const float mass = is_wall ? wall_mass : clump_mass;
        const float moi = is_wall ? wall_moi : clump_moi;
        const OwnerWrench w = wrenchFromAcc(accs[oid], angs[oid], mass, moi);
        nearWrench(w, cpu_wrenches.at(oid), tag + " owner " + std::to_string(oid), is_wall ? 1e-3 : 1e-4);
        if (!is_wall) {
            sum_clump_fz += w.force.z;
            sum_clump_ty += w.torque.y;
        }
    }
    metrics[tag + ".wall_fz"] = static_cast<double>(accs[wall_owner].z) * wall_mass;
    metrics[tag + ".sum_clump_fz"] = sum_clump_fz;
    metrics[tag + ".sum_clump_ty"] = sum_clump_ty;
}

// Case 3d: Rotated (+90 deg about +Z) asymmetric fixed-pose bodies with anisotropic MOI and independent
// A_only/B_only forces & torques -> verifies local-frame torque transformation and independent B-side reactions.
void runRotatedAsymmetricFixedPoseTest(bool collect_in_place, MetricMap& metrics) {
    const std::string tag = std::string("rot_asym_") + (collect_in_place ? "inplace" : "outofplace");

    DEMSolver solver(1);
    solver.SetVerbosity("ERROR");
    solver.InstructBoxDomainDimension(2.0f, 2.0f, 2.0f);
    solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, 0.f));
    solver.SetTimeStepSize(1e-5f);
    solver.SetSynchronizedMode();
    solver.SetCollectAccRightAfterForceCalc(collect_in_place);
    solver.SetContactOutputContent({"OWNER", "FORCE", "POINT", "TORQUE"});
    solver.SetFamilyFixed(1);
    solver.SetFamilyFixed(10);
    solver.SetInitBinNumTarget(16);
    solver.DefineContactForceModel(R"(
        if (overlapDepth > 0) {
            force = make_float3(1.f, -2.f, 4.f);
            A_only_force = make_float3(0.5f, 0.f, 0.f);
            B_only_force = make_float3(0.f, 3.f, -1.f);
            A_only_torque = make_float3(0.1f, 0.4f, -0.2f);
            B_only_torque = make_float3(-0.3f, 0.5f, 0.7f);
        }
    )");

    auto mat = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.5f}});
    constexpr float wall_mass = 8.f;
    const float3 wall_moi = make_float3(1.5f, 2.5f, 3.5f);
    const float s = std::sqrt(0.5f);
    const float4 q_rot_z90 = make_float4(0.f, 0.f, s, s);

    auto wall = solver.AddBCPlane(make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat);
    wall->SetFamily(10);
    wall->SetMass(wall_mass);
    wall->SetMOI(wall_moi);
    wall->SetInitQuat(q_rot_z90);

    constexpr float sph_mass = 0.5f;
    const float3 sph_moi = make_float3(0.2f, 0.3f, 0.4f);
    constexpr float r = 0.005f;
    auto tpl = solver.LoadClumpType(sph_mass, sph_moi, {r}, {make_float3(0.f)}, mat);
    auto batch = solver.AddClumps(tpl, {make_float3(0.2f, -0.1f, r - 2e-4f), make_float3(-0.15f, 0.25f, r - 2e-4f)});
    batch->SetOriQ({q_rot_z90, make_float4(s, 0.f, 0.f, s)});
    batch->SetFamily(1);

    solver.Initialize();
    solver.DoDynamicsThenSync(1e-5f);

    const bodyID_t n_owners = 3;
    const auto fams = solver.GetOwnerFamily(0, n_owners);
    const auto accs = solver.GetOwnerAcc(0, n_owners);
    const auto angs = solver.GetOwnerAngAcc(0, n_owners);
    const auto poss = solver.GetOwnerPosition(0, n_owners);
    const auto oriqs = solver.GetOwnerOriQ(0, n_owners);
    const auto info = solver.GetContactDetailedInfo();
    require(info->Size() == 2, tag + ": expected 2 active rotated contacts");
    const auto cpu_wrenches = computeCpuOwnerWrenches(info, poss, oriqs);

    const bodyID_t wall_owner = findOwnerOfFamily(fams, 10, tag);
    for (bodyID_t oid = 0; oid < n_owners; ++oid) {
        const bool is_wall = (oid == wall_owner);
        const OwnerWrench w = wrenchFromAcc(accs[oid], angs[oid], is_wall ? wall_mass : sph_mass,
                                            is_wall ? wall_moi : sph_moi);
        nearWrench(w, cpu_wrenches.at(oid), tag + " owner " + std::to_string(oid), 1e-4);
    }
    const OwnerWrench wall_w = wrenchFromAcc(accs[wall_owner], angs[wall_owner], wall_mass, wall_moi);
    metrics[tag + ".wall_fy"] = wall_w.force.y;
    metrics[tag + ".wall_tx_local"] = wall_w.torque.x;
    metrics[tag + ".wall_ty_local"] = wall_w.torque.y;
}

// Case 4: Default Frictional & Frictionless Hertzian models across CoR = 0.0, 0.5, 1.0 (verifies logf / sqrtf).
// CoR = 0.5 and 1.0 separate (pos.z > r) after about 2.5 ms. At CoR = 0.0 (beta = -0.9936) the sphere creeps back to
// the surface without separating, so the 8 ms run only checks that it has almost stopped.
void runHertzianCoRSuite(bool frictionless, MetricMap& metrics) {
    const std::string mtag = frictionless ? "hertz_frictionless" : "hertz_frictional";
    for (float cor : {0.0f, 0.5f, 1.0f}) {
        DEMSolver solver(1);
        solver.SetVerbosity("ERROR");
        if (frictionless) {
            solver.UseFrictionlessHertzianModel();
        } else {
            solver.UseFrictionalHertzianModel();
        }
        solver.InstructBoxDomainDimension(1.0f, 1.0f, 1.0f);
        solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, 0.f));
        solver.SetTimeStepSize(2e-6f);
        solver.SetSynchronizedMode();
        solver.SetInitBinNumTarget(8);

        std::shared_ptr<DEMMaterial> mat;
        if (frictionless) {
            mat = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", cor}});
        } else {
            mat = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", cor}, {"mu", 0.3f}, {"Crr", 0.0f}});
        }
        auto plane = solver.AddBCPlane(make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat);
        plane->SetFamily(10);
        solver.SetFamilyFixed(10);

        constexpr float r = 0.01f;
        constexpr float m = 0.01f;
        constexpr float v0 = -0.5f;
        auto sph = solver.LoadSphereType(m, r, mat);
        auto b = solver.AddClumps(sph, make_float3(0.f, 0.f, r + 5e-5f));
        b->SetVel(make_float3(frictionless ? 0.f : 0.2f, 0.f, v0));
        b->SetFamily(1);
        auto tr = solver.Track(b);

        solver.Initialize();
        solver.DoDynamicsThenSync(8e-3f);

        const float3 pos = tr->Pos();
        const float3 vel = tr->Vel();
        require(std::isfinite(vel.x) && std::isfinite(vel.z), mtag + ": non-finite rebound velocity");
        require(cor == 0.0f || pos.z > r,
                mtag + " CoR=" + std::to_string(cor) + ": sphere did not separate before rebound check");
        const double measured_cor = static_cast<double>(vel.z) / std::abs(static_cast<double>(v0));
        // At CoR=0, the damping law gives a velocity ratio of 0.0045 after 8 ms, still in contact.
        if (cor == 0.0f) {
            require(measured_cor >= 0.0 && measured_cor < 0.01,
                    mtag + " CoR=0 rebound out of range: " + std::to_string(measured_cor));
        } else {
            near(measured_cor, static_cast<double>(cor), mtag + " CoR=" + std::to_string(cor), 8e-2, 0.03);
        }

        std::ostringstream key;
        key << mtag << ".cor" << static_cast<int>(std::round(cor * 10.f));
        metrics[key.str() + ".vz"] = vel.z;
        metrics[key.str() + ".vx"] = vel.x;
        metrics[key.str() + ".pz"] = pos.z;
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
        near(it->second, kv.second, "golden " + kv.first, 5e-5, 1e-7);
        if (std::abs(kv.second) > 1e-9) {
            max_rel = std::max(max_rel, std::abs(it->second - kv.second) / std::abs(kv.second));
        }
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
            name << "deme_test_force_red_" << std::hex << gen();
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
                          << "\nUsage: DEMTest_ForceReductionConsistency [--dump-golden FILE | --check-golden FILE]\n";
                return 2;
            }
        } else if (argc != 1) {
            std::cerr << "Usage: DEMTest_ForceReductionConsistency [--dump-golden FILE | --check-golden FILE]\n";
            return 2;
        }

        runComparatorSelfTests();
        runOracleSelfTests();

        ScopedTempDir tmp_dir;

        MetricMap metrics;

        for (bool collect_in_place : {false, true}) {
            runHighFanInFixedWall(tmp_dir.path, false, collect_in_place, metrics);
            runHighFanInFixedWall(tmp_dir.path, true, collect_in_place, metrics);
            runSparseMultiOwnerFanIn(collect_in_place, metrics);
            runNoncontiguousMaskTest(collect_in_place, metrics);
            runTorqueOnlyTest(collect_in_place);
            runDominantASideClumpTest(collect_in_place, metrics);
            runRotatedAsymmetricFixedPoseTest(collect_in_place, metrics);
        }
        // Both collection modes must agree on every recorded metric.
        for (const auto& [key, value] : metrics) {
            const size_t pos = key.find("_outofplace");
            if (pos != std::string::npos) {
                const std::string in_place_key = std::string(key).replace(pos, 11, "_inplace");
                near(metrics.at(in_place_key), value, key + " vs in-place", 5e-5, 1e-5);
            }
        }

        runHertzianCoRSuite(false, metrics);
        runHertzianCoRSuite(true, metrics);

        if (mode == "--dump-golden") {
            writeGolden(golden_path, metrics);
            std::cout << "Wrote " << metrics.size() << " golden metrics to " << golden_path << std::endl;
        } else if (mode == "--check-golden") {
            checkGolden(golden_path, metrics);
        }

        std::cout << "PASS: DEMTest_ForceReductionConsistency" << std::endl;
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "FAIL: " << err.what() << std::endl;
        return 1;
    }
}
