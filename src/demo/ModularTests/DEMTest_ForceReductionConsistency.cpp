//  Copyright (c) 2026, SBEL GPU Development Team
//  Copyright (c) 2026, University of Wisconsin - Madison
//
//	SPDX-License-Identifier: BSD-3-Clause

// =============================================================================
// Deterministic consistency and regression test for:
//   1. Uniform high-fan-in force/torque atomicAdd reduction across both
//      out-of-place (forceToAcc, SetCollectAccRightAfterForceCalc(false)) and
//      in-place (ForceInKernelReductionStrat, SetCollectAccRightAfterForceCalc(true))
//      paths:
//        - High fan-in (>512 simultaneous contacts onto a single UNTRACKED
//          fixed analytical body and onto a fixed subdivided mesh body,
//          verifying exact reaction force, reaction torque, and Newton's 3rd law
//          via direct GetOwnerAcc / GetOwnerAngAcc queries without trackers).
//        - Sparse/interleaved multi-owner peer subsets + partial tail warps
//          (non-multiple of 32 and 256) + inactive extra-margin zero-force
//          candidates.
//   2. Default frictional and frictionless Hertzian force models across
//      CoR = 0.0 (DEME_TINY_FLOAT branch), 0.5, and 1.0 (logf(1) == 0).
//
// Optional CLI flags record and check golden observables against a baseline:
//   DEMTest_ForceReductionConsistency [--dump-golden FILE | --check-golden FILE]
// =============================================================================

#include "DEM/API.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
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
        oss << label << ": actual=" << std::setprecision(15) << actual << " expected=" << expected
            << " diff=" << diff << " bound=" << bound;
        throw std::runtime_error(oss.str());
    }
}

void runComparatorSelfTests() {
    require(!isNear(0.0, 1e-4, 1e-4, 1e-10), "comparator self-test: accepted zero for 1e-4");
    require(!isNear(0.45, 0.50, 5e-2, 1e-4), "comparator self-test: accepted 10% error");
    require(!isNear(std::numeric_limits<double>::quiet_NaN(), 0.0, 1e-4, 1e-6), "comparator self-test: accepted NaN");
}

void writeFlatPlateObj(const std::filesystem::path& path, double hx, double hy, double thick, int nx, int ny) {
    std::ofstream out(path);
    for (int iy = 0; iy <= ny; ++iy) {
        const double y = -hy + (2.0 * hy * iy) / ny;
        for (int ix = 0; ix <= nx; ++ix) {
            const double x = -hx + (2.0 * hx * ix) / nx;
            out << "v " << x << " " << y << " 0.0\n";
        }
    }
    const int base = (nx + 1) * (ny + 1);
    out << "v " << -hx << " " << -hy << " " << -thick << "\n";
    out << "v " << hx << " " << -hy << " " << -thick << "\n";
    out << "v " << hx << " " << hy << " " << -thick << "\n";
    out << "v " << -hx << " " << hy << " " << -thick << "\n";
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

using MetricMap = std::map<std::string, double>;

struct FanInSnapshot {
    float3 wall_acc;
    float3 wall_ang_acc;
    double sum_sphere_fz;
    double sum_sphere_fx;
    double sum_sphere_torque_y;
    double mean_sphere_z;
    double mean_sphere_vx;
};

// Case 1: High-fan-in asymmetric load (529 spheres -> 2+ full 256-thread blocks + partial tail warp of 17 lanes)
// hitting a SINGLE UNTRACKED fixed body (either analytical plane or subdivided mesh plate).
// Verifies:
//   - Untracked fixed body receives exact nonzero reaction force & reaction torque (GetOwnerAcc / GetOwnerAngAcc)
//   - Newton's 3rd law: wall reaction force balances sum of sphere contact forces to < 1e-4 relative
//   - Out-of-place (forceToAcc) and in-place (ForceInKernelReductionStrat) agree tightly
FanInSnapshot runHighFanInFixedWall(const std::filesystem::path& tmp_dir,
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
    solver.SetFamilyFixed(10);
    // Add extra margin on spheres so inactive zero-force margin candidates coexist with active contacts in the same warps.
    solver.SetFamilyExtraMargin(1, 0.002f);
    solver.SetInitBinNumTarget(16);
    solver.SetErrorOutAvgContacts(10000);

    auto mat_sph = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.4f}, {"mu", 0.35f}, {"Crr", 0.0f}});
    auto mat_wall = solver.LoadMaterial({{"E", 1e8f}, {"nu", 0.3f}, {"CoR", 0.4f}, {"mu", 0.35f}, {"Crr", 0.0f}});

    constexpr float wall_mass = 10.f;
    constexpr float wall_moi = 2.f;

    // Deliberately do NOT call solver.Track() on the fixed wall to verify untracked owner acceleration queries!
    if (use_mesh_wall) {
        const std::filesystem::path plate_path = tmp_dir / "fanin_plate_4x4.obj";
        writeFlatPlateObj(plate_path, 0.6, 0.6, 0.02, 4, 4);
        auto plate = solver.AddWavefrontMeshObject(plate_path.string(), mat_wall);
        plate->SplitIntoConvexPatches(15.0f);
        plate->SetInitPos(make_float3(0.f, 0.f, 0.f));
        plate->SetFamily(10);
        plate->SetContactRadius(0.f);
        plate->SetMass(wall_mass);
        plate->SetMOI(make_float3(wall_moi, wall_moi, wall_moi));
    } else {
        auto wall = solver.AddExternalObject();
        wall->AddPlane(make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat_wall);
        wall->SetInitPos(make_float3(0.f, 0.f, 0.f));
        wall->SetFamily(10);
        wall->SetMass(wall_mass);
        wall->SetMOI(make_float3(wall_moi, wall_moi, wall_moi));
    }

    // 529 spheres (23 x 23 = 2*256 + 17 -> exercises full blocks AND a 17-lane partial tail warp)
    // placed asymmetrically in X in [+0.05, +0.49] so the wall feels a strong nonzero reaction torque about Y!
    // Plus 35 hovering spheres inside the extra-margin zone (z = r + 0.001, zero force) interleaved in the array!
    constexpr float r = 0.004f;
    constexpr float sph_mass = 2e-3f;
    auto sph_tpl = solver.LoadSphereType(sph_mass, r, mat_sph);
    std::vector<float3> pts;
    std::vector<float3> vels;
    pts.reserve(564);
    vels.reserve(564);
    int idx = 0;
    for (int iy = 0; iy < 23; ++iy) {
        for (int ix = 0; ix < 23; ++ix) {
            const float x = 0.05f + 0.02f * ix;
            const float y = -0.22f + 0.02f * iy;
            // Alternate slightly different initial overlaps and tangential velocities for rich force/torque sums.
            const float z = r - 1.5e-4f - 1e-5f * static_cast<float>((ix + iy) % 4);
            pts.push_back(make_float3(x, y, z));
            vels.push_back(make_float3(0.15f, -0.05f, -0.10f));
            if (idx % 15 == 0 && pts.size() < 564) {
                // Hovering inactive margin candidate (within 0.002 m extra margin, overlapDepth < 0 -> zero force!)
                pts.push_back(make_float3(-0.35f + 0.01f * (idx % 20), y, r + 0.0012f));
                vels.push_back(make_float3(0.f, 0.f, 0.f));
            }
            ++idx;
        }
    }
    const size_t n_spheres = pts.size();
    auto batch = solver.AddClumps(sph_tpl, pts);
    batch->SetVel(vels);
    batch->SetFamily(1);

    solver.Initialize();
    // Run 5 synchronized steps (50 us) so all 529 spheres are firmly in active compression and tangential sliding.
    solver.DoDynamicsThenSync(5e-5f);

    // Owner 0 is the fixed untracked wall (loaded first before clumps; verify via family == 10).
    const auto fams = solver.GetOwnerFamily(0, static_cast<bodyID_t>(n_spheres + 1));
    bodyID_t wall_owner = NULL_BODYID;
    std::vector<bodyID_t> sph_owners;
    sph_owners.reserve(n_spheres);
    for (bodyID_t oid = 0; oid < static_cast<bodyID_t>(fams.size()); ++oid) {
        if (fams[oid] == 10) {
            wall_owner = oid;
        } else if (fams[oid] == 1) {
            sph_owners.push_back(oid);
        }
    }
    require(wall_owner != NULL_BODYID, tag + ": failed to locate untracked fixed wall owner");
    require(sph_owners.size() == n_spheres, tag + ": sphere owner count mismatch");

    const auto all_acc = solver.GetOwnerAcc(0, static_cast<bodyID_t>(fams.size()));
    const auto all_ang = solver.GetOwnerAngAcc(0, static_cast<bodyID_t>(fams.size()));
    const auto all_pos = solver.GetOwnerPosition(0, static_cast<bodyID_t>(fams.size()));
    const auto all_vel = solver.GetOwnerVelocity(0, static_cast<bodyID_t>(fams.size()));

    const float3 wall_acc = all_acc[wall_owner];
    const float3 wall_ang = all_ang[wall_owner];
    require(std::isfinite(wall_acc.x) && std::isfinite(wall_acc.y) && std::isfinite(wall_acc.z),
            tag + ": non-finite wall acc");
    require(std::isfinite(wall_ang.x) && std::isfinite(wall_ang.y) && std::isfinite(wall_ang.z),
            tag + ": non-finite wall ang acc");

    // Wall receives downward (-Z) normal reaction force and positive (+X) friction reaction force from spheres moving +X.
    const double wall_fx = static_cast<double>(wall_acc.x) * wall_mass;
    const double wall_fz = static_cast<double>(wall_acc.z) * wall_mass;
    const double wall_ty = static_cast<double>(wall_ang.y) * wall_moi;
    require(wall_fz < -10.0, tag + ": expected strong downward reaction force, got wall_fz=" + std::to_string(wall_fz));
    require(wall_fx > 1.0, tag + ": expected nonzero tangential reaction force, got wall_fx=" + std::to_string(wall_fx));
    require(wall_ty > 1.0, tag + ": expected nonzero reaction torque about +Y, got wall_ty=" + std::to_string(wall_ty));

    // Newton's 3rd law check: sum of sphere contact forces must equal -wall reaction force!
    double sum_sph_fx = 0.0, sum_sph_fy = 0.0, sum_sph_fz = 0.0;
    double sum_sph_ty = 0.0, sum_z = 0.0, sum_vx = 0.0;
    for (bodyID_t oid : sph_owners) {
        const float3 a = all_acc[oid];
        const float3 p = all_pos[oid];
        const float3 v = all_vel[oid];
        require(std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z), tag + ": non-finite sphere acc");
        sum_sph_fx += static_cast<double>(a.x) * sph_mass;
        sum_sph_fy += static_cast<double>(a.y) * sph_mass;
        sum_sph_fz += static_cast<double>(a.z) * sph_mass;
        // Reaction torque on wall from sphere contact at (p.x, p.y, 0) with force (-F_sph):
        // tau_y = (r x F_wall)_y = z*Fx - x*Fz_wall = +x * Fz_sph
        sum_sph_ty += static_cast<double>(p.x) * static_cast<double>(a.z) * sph_mass;
        sum_z += p.z;
        sum_vx += v.x;
    }

    near(wall_fx, -sum_sph_fx, tag + " Newton3 Fx", 2e-4, 1e-4);
    near(static_cast<double>(wall_acc.y) * wall_mass, -sum_sph_fy, tag + " Newton3 Fy", 2e-4, 1e-4);
    near(wall_fz, -sum_sph_fz, tag + " Newton3 Fz", 2e-4, 1e-4);
    near(wall_ty, sum_sph_ty, tag + " Newton3 torque_y", 2e-3, 1e-3);

    FanInSnapshot snap;
    snap.wall_acc = wall_acc;
    snap.wall_ang_acc = wall_ang;
    snap.sum_sphere_fz = sum_sph_fz;
    snap.sum_sphere_fx = sum_sph_fx;
    snap.sum_sphere_torque_y = sum_sph_ty;
    snap.mean_sphere_z = sum_z / static_cast<double>(n_spheres);
    snap.mean_sphere_vx = sum_vx / static_cast<double>(n_spheres);

    metrics[tag + ".wall_fx"] = wall_fx;
    metrics[tag + ".wall_fz"] = wall_fz;
    metrics[tag + ".wall_ty"] = wall_ty;
    metrics[tag + ".mean_z"] = snap.mean_sphere_z;
    metrics[tag + ".mean_vx"] = snap.mean_sphere_vx;
    return snap;
}

// Case 2: Multi-owner sparse peer-group fan-in (3 distinct fixed analytical walls + 73 spheres colliding with walls
// AND each other, exercising mixed SS + SA contacts and sparse matching owners within warps).
void runSparseMultiOwnerFanIn(bool collect_in_place, MetricMap& metrics) {
    const std::string tag = std::string("sparse_") + (collect_in_place ? "inplace" : "outofplace");

    DEMSolver solver(1);
    solver.SetVerbosity("ERROR");
    solver.InstructBoxDomainDimension(1.0f, 1.0f, 1.0f);
    solver.SetGravitationalAcceleration(make_float3(3.f, -2.f, -9.81f));
    solver.SetTimeStepSize(1e-5f);
    solver.SetSynchronizedMode();
    solver.SetCollectAccRightAfterForceCalc(collect_in_place);
    solver.SetFamilyFixed(10);
    solver.SetInitBinNumTarget(16);

    auto mat = solver.LoadMaterial({{"E", 1e7f}, {"nu", 0.3f}, {"CoR", 0.45f}, {"mu", 0.30f}, {"Crr", 0.0f}});

    // 3 separate fixed plane owners (floor z=0, wall x=0.05, wall y=-0.05) -> 3 distinct ownerBs interleaved in warps!
    auto floor_w = solver.AddBCPlane(make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat);
    floor_w->SetFamily(10);
    floor_w->SetMass(5.f);
    floor_w->SetMOI(make_float3(1.f, 1.f, 1.f));

    auto side_x = solver.AddBCPlane(make_float3(0.05f, 0.f, 0.f), make_float3(-1.f, 0.f, 0.f), mat);
    side_x->SetFamily(10);
    side_x->SetMass(5.f);
    side_x->SetMOI(make_float3(1.f, 1.f, 1.f));

    auto side_y = solver.AddBCPlane(make_float3(0.f, -0.05f, 0.f), make_float3(0.f, 1.f, 0.f), mat);
    side_y->SetFamily(10);
    side_y->SetMass(5.f);
    side_y->SetMOI(make_float3(1.f, 1.f, 1.f));

    constexpr float r = 0.005f;
    constexpr float m = 1.5e-3f;
    auto sph_tpl = solver.LoadSphereType(m, r, mat);
    std::vector<float3> pts;
    // Pack 73 spheres into the corner (x near 0.05, y near -0.05, z near 0) so SS + 3 distinct SA owners all interact!
    for (int iz = 0; iz < 3 && pts.size() < 73; ++iz) {
        for (int iy = 0; iy < 5 && pts.size() < 73; ++iy) {
            for (int ix = 0; ix < 5 && pts.size() < 73; ++ix) {
                pts.push_back(make_float3(0.05f - r - ix * 1.96f * r, -0.05f + r + iy * 1.96f * r,
                                          r - 1e-4f + iz * 1.96f * r));
            }
        }
    }
    auto batch = solver.AddClumps(sph_tpl, pts);
    batch->SetFamily(1);

    solver.Initialize();
    solver.DoDynamicsThenSync(2e-3f);

    const auto fams = solver.GetOwnerFamily(0, static_cast<bodyID_t>(pts.size() + 3));
    const auto accs = solver.GetOwnerAcc(0, static_cast<bodyID_t>(fams.size()));
    double sum_fx = 0.0, sum_fy = 0.0, sum_fz = 0.0;
    double wall_abs_f = 0.0;
    for (bodyID_t oid = 0; oid < static_cast<bodyID_t>(fams.size()); ++oid) {
        const double mass = (fams[oid] == 10) ? 5.0 : static_cast<double>(m);
        sum_fx += static_cast<double>(accs[oid].x) * mass;
        sum_fy += static_cast<double>(accs[oid].y) * mass;
        sum_fz += static_cast<double>(accs[oid].z) * mass;
        if (fams[oid] == 10) {
            wall_abs_f += std::sqrt(static_cast<double>(accs[oid].x) * accs[oid].x +
                                    static_cast<double>(accs[oid].y) * accs[oid].y +
                                    static_cast<double>(accs[oid].z) * accs[oid].z) *
                          mass;
        }
    }
    require(wall_abs_f > 0.5, tag + ": expected nonzero wall reaction forces across corner planes");
    // Total internal + wall contact forces across the closed system must sum to 0 (Newton's 3rd law)!
    near(sum_fx, 0.0, tag + " closed-system sum Fx", 0.0, 2e-4 * wall_abs_f + 1e-5);
    near(sum_fy, 0.0, tag + " closed-system sum Fy", 0.0, 2e-4 * wall_abs_f + 1e-5);
    near(sum_fz, 0.0, tag + " closed-system sum Fz", 0.0, 2e-4 * wall_abs_f + 1e-5);

    metrics[tag + ".wall_abs_f"] = wall_abs_f;
}

// Case 3: Default Frictional & Frictionless Hertzian force models across CoR = 0.0, 0.5, 1.0 (verifies logf / sqrtf).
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
        solver.DoDynamicsThenSync(4e-3f);

        const float3 vel = tr->Vel();
        require(std::isfinite(vel.x) && std::isfinite(vel.z), mtag + ": non-finite rebound velocity");
        const double measured_cor = static_cast<double>(vel.z) / std::abs(static_cast<double>(v0));
        // Hertzian viscoelastic rebound tracks nominal CoR (at CoR=0, DEME_TINY_FLOAT=1e-12 gives beta=-0.9936 -> ~0.042 rebound).
        if (cor == 0.0f) {
            require(measured_cor >= 0.0 && measured_cor < 0.06,
                    mtag + " CoR=0 rebound out of range: " + std::to_string(measured_cor));
        } else {
            near(measured_cor, static_cast<double>(cor), mtag + " CoR=" + std::to_string(cor), 8e-2, 0.03);
        }

        std::ostringstream key;
        key << mtag << ".cor" << static_cast<int>(std::round(cor * 10.f));
        metrics[key.str() + ".vz"] = vel.z;
        metrics[key.str() + ".vx"] = vel.x;
        metrics[key.str() + ".pz"] = tr->Pos().z;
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
        // Tight float-precision tolerance across logf/sqrtf and warp-reduced atomicAdd ordering.
        near(it->second, kv.second, "golden " + kv.first, 5e-5, 1e-7);
        if (std::abs(kv.second) > 1e-9) {
            max_rel = std::max(max_rel, std::abs(it->second - kv.second) / std::abs(kv.second));
        }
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
            std::cerr << "Usage: DEMTest_ForceReductionConsistency [--dump-golden FILE | --check-golden FILE]\n";
            return 2;
        }

        runComparatorSelfTests();

        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / "deme_test_force_reduction_consistency";
        std::filesystem::create_directories(tmp_dir);

        MetricMap metrics;

        const auto anal_out = runHighFanInFixedWall(tmp_dir, false, false, metrics);
        const auto anal_in = runHighFanInFixedWall(tmp_dir, false, true, metrics);
        near(anal_in.wall_acc.z, anal_out.wall_acc.z, "anal inplace vs outofplace wall az", 5e-5, 1e-6);
        near(anal_in.wall_ang_acc.y, anal_out.wall_ang_acc.y, "anal inplace vs outofplace wall alpha_y", 5e-5, 1e-6);

        const auto mesh_out = runHighFanInFixedWall(tmp_dir, true, false, metrics);
        const auto mesh_in = runHighFanInFixedWall(tmp_dir, true, true, metrics);
        near(mesh_in.wall_acc.z, mesh_out.wall_acc.z, "mesh inplace vs outofplace wall az", 5e-5, 1e-6);
        near(mesh_in.wall_ang_acc.y, mesh_out.wall_ang_acc.y, "mesh inplace vs outofplace wall alpha_y", 5e-5, 1e-6);

        runSparseMultiOwnerFanIn(false, metrics);
        runSparseMultiOwnerFanIn(true, metrics);
        near(metrics["sparse_inplace.wall_abs_f"], metrics["sparse_outofplace.wall_abs_f"],
             "sparse inplace vs outofplace wall_abs_f", 5e-5, 1e-6);

        runHertzianCoRSuite(false, metrics);
        runHertzianCoRSuite(true, metrics);

        if (mode == "--dump-golden") {
            writeGolden(golden_path, metrics);
            std::cout << "Wrote " << metrics.size() << " golden metrics to " << golden_path << std::endl;
        } else if (mode == "--check-golden") {
            checkGolden(golden_path, metrics);
        }

        std::filesystem::remove_all(tmp_dir);
        std::cout << "PASS: DEMTest_ForceReductionConsistency" << std::endl;
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "FAIL: " << err.what() << std::endl;
        return 1;
    }
}
