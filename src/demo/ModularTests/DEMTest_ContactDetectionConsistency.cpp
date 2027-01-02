//  Copyright (c) 2021, SBEL GPU Development Team
//  Copyright (c) 2021, University of Wisconsin - Madison
//
//	SPDX-License-Identifier: BSD-3-Clause

// Deterministic consistency test for kT contact-detection sorting, deduplication, compaction,
// patch grouping, and history mapping across:
//   1. All 5 supported primitive contact types (SS, SM, SA, MM, MA) under both
//      SetSimplePatchCombination(true) and SetSimplePatchCombination(false), verifying
//      contact-age wildcard continuity across kT updates.
//   2. Persistent-contact priority and survival across separation / re-contact under both
//      simple and flooded patch modes.
//   3. Combined-owner internal-contact suppression (compaction of suppressed contacts).
//   4. Sphere-only (no-mesh) and nonempty -> empty -> repopulated contact lifecycle.
//
// Supports --dump-golden FILE and --check-golden FILE for verifying bit/numerical equivalence
// against an unmodified baseline build.

#include "DEM/API.h"
#include "DEM/Models.h"
#include "algorithms/DEMStaticDeviceSubroutines.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace deme;

namespace {

using MetricMap = std::map<std::string, double>;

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
    const double scale = std::max(std::abs(actual), std::abs(expected));
    return diff <= std::max(abs_tol, rel_tol * scale);
}

void near(double actual, double expected, const std::string& label, double rel_tol = 1e-5, double abs_tol = 1e-7) {
    if (!isNear(actual, expected, rel_tol, abs_tol)) {
        std::ostringstream oss;
        oss << std::setprecision(12) << label << ": actual=" << actual << " expected=" << expected
            << " diff=" << std::abs(actual - expected);
        throw std::runtime_error(oss.str());
    }
}

void runComparatorSelfTests() {
    require(!isNear(1.0, 1.001, 1e-5, 1e-7), "comparator must reject 1e-3 relative drift");
    require(!isNear(0.0, 1e-5, 1e-5, 1e-7), "comparator must reject zeroed 1e-5 value");
    require(!isNear(std::nan(""), 0.0, 1e-5, 1e-7), "comparator must reject NaN");
    require(!isNear(std::numeric_limits<double>::infinity(), 1.0, 1e-5, 1e-7), "comparator must reject Inf");
    require(isNear(1.0, 1.0 + 1e-6, 1e-5, 1e-7), "comparator must accept within tolerance");
}

struct ScopedTempDir {
    std::filesystem::path path;
    ScopedTempDir() {
        const auto base = std::filesystem::temp_directory_path();
        std::random_device rd;
        std::mt19937_64 gen(
            rd() ^ static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
        for (int attempt = 0; attempt < 128; ++attempt) {
            std::ostringstream name;
            name << "deme_test_cd_cons_" << std::hex << gen();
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

void writeCubeObj(const std::filesystem::path& path, double h) {
    std::ofstream out(path);
    require(out.good(), "cannot write cube obj: " + path.string());
    out << "v " << -h << " " << -h << " " << -h << "\n";
    out << "v " <<  h << " " << -h << " " << -h << "\n";
    out << "v " <<  h << " " <<  h << " " << -h << "\n";
    out << "v " << -h << " " <<  h << " " << -h << "\n";
    out << "v " << -h << " " << -h << " " <<  h << "\n";
    out << "v " <<  h << " " << -h << " " <<  h << "\n";
    out << "v " <<  h << " " <<  h << " " <<  h << "\n";
    out << "v " << -h << " " <<  h << " " <<  h << "\n";
    out << "f 1 3 2\nf 1 4 3\n";
    out << "f 5 6 7\nf 5 7 8\n";
    out << "f 1 2 6\nf 1 6 5\n";
    out << "f 2 3 7\nf 2 7 6\n";
    out << "f 3 4 8\nf 3 8 7\n";
    out << "f 4 1 5\nf 4 5 8\n";
}

void attachAgeModel(DEMSolver& solver) {
    auto model = solver.DefineContactForceModel(
        HERTZIAN_FORCE_MODEL() + "\ncd_contact_age = overlapDepth > 0 ? cd_contact_age + ts : 0.f;\n");
    model->SetMustHaveMatProp({"E", "nu", "CoR", "mu", "Crr", "Cspin"});
    model->SetMustPairwiseMatProp({"CoR", "mu", "Crr", "Cspin"});
    model->SetPerContactWildcards({"cd_contact_age", "delta_tan_x", "delta_tan_y", "delta_tan_z"});
}

// Scene 1: All 5 supported primitive contact types (SS, SM, SA, MM, MA) active simultaneously,
// verifying contact counts, contact-age wildcard continuity across kT updates, forces, and kinematics
// under both SetSimplePatchCombination(true) and SetSimplePatchCombination(false).
void runAllFiveContactTypesScene(const std::filesystem::path& tmp_dir, bool simple_patch, MetricMap& metrics) {
    const std::string tag = simple_patch ? "all5_simple" : "all5_flood";
    const std::filesystem::path cube_path = tmp_dir / (tag + "_cube.obj");
    constexpr float h = 0.02f;
    writeCubeObj(cube_path, h);

    DEMSolver solver(1);
    solver.SetVerbosity("ERROR");
    attachAgeModel(solver);
    solver.InstructBoxDomainDimension(0.6f, 0.6f, 0.6f);
    solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, -9.81f));
    solver.SetMeshUniversalContact(true);
    solver.SetSimplePatchCombination(simple_patch);
    solver.SetStablePatchIslandIDs(true);
    solver.SetContactOutputContent({"OWNER", "GEO_ID", "FORCE", "CNT_WILDCARD"});
    solver.SetSynchronizedMode();
    solver.SetTimeStepSize(1e-5f);
    solver.SetFamilyFixed(10);

    auto mat = solver.LoadMaterial(
        {{"E", 5e6f}, {"nu", 0.3f}, {"CoR", 0.25f}, {"mu", 0.4f}, {"Crr", 0.0f}, {"Cspin", 0.0f}});

    // Analytical floor at z = 0 -> generates MA (bottom cubes on floor) and SA (floor spheres on floor).
    auto floor = solver.AddBCPlane(make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat);
    floor->SetFamily(10);
    floor->SetMass(100.f);
    floor->SetMOI(make_float3(100.f, 100.f, 100.f));

    // Meshed cubes: 2 stacked on the floor + 1 colliding sideways -> generates MA and MM (with multi-tri patches).
    auto cube_tpl = solver.LoadMeshType(cube_path.string(), mat);
    cube_tpl->SplitIntoConvexPatches(15.0f);
    cube_tpl->SetContactRadius(0.001f);
    cube_tpl->SetMass(0.08f);
    cube_tpl->SetMOI(make_float3(2e-5f, 2e-5f, 2e-5f));

    auto c0 = solver.AddMeshFromTemplate(cube_tpl, make_float3(0.f, 0.f, h - 2e-4f));
    c0->SetFamily(1);
    auto c1 = solver.AddMeshFromTemplate(cube_tpl, make_float3(0.003f, -0.002f, 3.f * h - 4e-4f));
    c1->SetFamily(1);
    auto c2 = solver.AddMeshFromTemplate(cube_tpl, make_float3(2.f * h - 3e-4f, 0.f, h - 2e-4f));
    c2->SetFamily(1);

    // Spheres:
    //   - Pair colliding with each other AND resting on the analytical floor -> SS + SA
    //   - Pair colliding with each other AND resting on top of cube c1 / c2 -> SS + SM
    constexpr float r = 0.008f;
    auto sph_tpl = solver.LoadSphereType(0.005f, r, mat);
    std::vector<float3> sph_pts = {
        make_float3(-0.08f, 0.f, r - 1.5e-4f),
        make_float3(-0.08f + 2.f * r - 2e-4f, 0.f, r - 1.5e-4f),
        make_float3(0.003f, -0.002f, 4.f * h + r - 5e-4f),
        make_float3(2.f * h - 3e-4f, 0.f, 2.f * h + r - 3e-4f),
        make_float3(2.f * h - 3e-4f + 2.f * r - 2e-4f, 0.f, 2.f * h + r - 3e-4f),
    };
    auto sph_batch = solver.AddClumps(sph_tpl, sph_pts);
    sph_batch->SetFamily(2);

    auto tr_c1 = solver.Track(c1);
    auto tr_sph = solver.Track(sph_batch);

    solver.Initialize();
    constexpr int kSteps = 80;
    solver.DoDynamicsThenSync(kSteps * 1e-5f);

    const auto info = solver.GetContactDetailedInfo(-1.f);
    const auto& types = info->GetContactType();
    const auto& forces = info->GetForce();
    const auto& ages = info->Get<float>("cd_contact_age");

    std::map<std::string, int> counts;
    std::map<std::string, double> age_sums;
    std::map<std::string, double> fz_sums;
    for (size_t i = 0; i < info->Size(); ++i) {
        counts[types[i]]++;
        age_sums[types[i]] += static_cast<double>(ages[i]);
        fz_sums[types[i]] += static_cast<double>(forces[i].z);
    }

    const std::vector<std::string> expected_types = {
        OUTPUT_FILE_SPH_SPH_CONTACT_NAME,
        OUTPUT_FILE_SPH_MESH_CONTACT_NAME,
        OUTPUT_FILE_SPH_ANAL_CONTACT_NAME,
        OUTPUT_FILE_TRIANGLE_TRIANGLE_CONTACT_NAME,
        OUTPUT_FILE_MESH_ANAL_CONTACT_NAME,
    };
    for (const auto& cname : expected_types) {
        require(counts[cname] > 0, tag + ": missing active contact type " + cname);
        require(age_sums[cname] > 2e-4, tag + ": contact history did not accumulate for type " + cname);
        metrics[tag + "." + cname + ".count"] = static_cast<double>(counts[cname]);
        metrics[tag + "." + cname + ".age_sum"] = age_sums[cname];
        metrics[tag + "." + cname + ".fz_sum"] = fz_sums[cname];
    }

    const float3 p_c1 = tr_c1->Pos();
    const float3 p_s0 = tr_sph->Pos(0);
    const float3 p_s2 = tr_sph->Pos(2);
    metrics[tag + ".c1.z"] = p_c1.z;
    metrics[tag + ".s0.z"] = p_s0.z;
    metrics[tag + ".s2.z"] = p_s2.z;
}

// Scene 2: Persistent-contact priority and survival across separation & re-detection.
void runPersistentContactScene(const std::filesystem::path& tmp_dir, bool simple_patch, MetricMap& metrics) {
    const std::string tag = simple_patch ? "persist_simple" : "persist_flood";
    const std::filesystem::path cube_path = tmp_dir / (tag + "_cube.obj");
    constexpr float h = 0.015f;
    writeCubeObj(cube_path, h);

    DEMSolver solver(1);
    solver.SetVerbosity("ERROR");
    attachAgeModel(solver);
    solver.InstructBoxDomainDimension(0.5f, 0.5f, 0.5f);
    solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, 0.f));
    solver.SetPersistentContact(true);
    solver.SetMeshUniversalContact(true);
    solver.SetSimplePatchCombination(simple_patch);
    solver.SetContactOutputContent({"OWNER", "GEO_ID", "FORCE", "CNT_WILDCARD"});
    solver.SetSynchronizedMode();
    solver.SetTimeStepSize(1e-5f);
    solver.SetFamilyFixed(10);

    auto mat = solver.LoadMaterial(
        {{"E", 2e6f}, {"nu", 0.3f}, {"CoR", 0.3f}, {"mu", 0.3f}, {"Crr", 0.0f}, {"Cspin", 0.0f}});

    // Analytical floor (fixed family 10).
    auto floor = solver.AddBCPlane(make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat);
    floor->SetFamily(10);

    // Family 1: persistent sphere pair (s0, s1) and fixed-velocity separating sphere s2.
    constexpr float r = 0.01f;
    auto sph_tpl = solver.LoadSphereType(0.01f, r, mat);
    auto b1 = solver.AddClumps(sph_tpl, {make_float3(0.f, 0.f, 0.05f), make_float3(2.f * r - 2e-4f, 0.f, 0.05f)});
    b1->SetFamily(1);

    // Family 2: non-persistent control pair (s_ctrl0, s_ctrl1) with identical initial overlap.
    auto b2 = solver.AddClumps(sph_tpl, {make_float3(0.f, 0.1f, 0.05f), make_float3(2.f * r - 2e-4f, 0.1f, 0.05f)});
    b2->SetFamily(2);

    // Family 1 cube touching floor (persistent MA contact via MarkFamilyPersistentContactEither(1)).
    auto cube_tpl = solver.LoadMeshType(cube_path.string(), mat);
    cube_tpl->SplitIntoConvexPatches(15.0f);
    cube_tpl->SetContactRadius(0.0005f);
    cube_tpl->SetMass(0.05f);
    cube_tpl->SetMOI(make_float3(1e-5f, 1e-5f, 1e-5f));
    auto cube = solver.AddMeshFromTemplate(cube_tpl, make_float3(-0.08f, 0.f, h - 1e-4f));
    cube->SetFamily(1);

    auto tr1 = solver.Track(b1);
    auto tr2 = solver.Track(b2);

    solver.Initialize();

    // Phase 1: Establish contacts and mark family 1 contacts persistent.
    solver.DoDynamicsThenSync(20 * 1e-5f);
    solver.MarkFamilyPersistentContactEither(1);

    // Phase 2: Keep touching for 15 steps -> re-detected contacts overlap with persistent carryover
    // and must deduplicate without losing persistency or doubling counts!
    solver.DoDynamicsThenSync(15 * 1e-5f);
    const size_t cnt_during_overlap = solver.GetNumContacts();
    require(cnt_during_overlap >= 3, tag + ": expected persistent + control contacts during overlap");

    // Phase 3: Pull BOTH pairs far apart (beyond contact margin) and advance 20 steps.
    // Family 1 persistent contacts MUST survive; family 2 non-persistent contact MUST disappear!
    tr1->SetPos(make_float3(-0.06f, 0.f, 0.05f), 0);
    tr1->SetPos(make_float3(0.06f, 0.f, 0.05f), 1);
    tr1->SetVel(make_float3(0.f), 0);
    tr1->SetVel(make_float3(0.f), 1);
    tr2->SetPos(make_float3(-0.06f, 0.1f, 0.05f), 0);
    tr2->SetPos(make_float3(0.06f, 0.1f, 0.05f), 1);
    tr2->SetVel(make_float3(0.f), 0);
    tr2->SetVel(make_float3(0.f), 1);

    solver.DoDynamicsThenSync(20 * 1e-5f);

    const auto info_sep = solver.GetContactDetailedInfo(-1.f);
    const auto& ownersA = info_sep->GetAOwner();
    const auto& ownersB = info_sep->GetBOwner();
    const bodyID_t p0 = tr1->GetOwnerID(0);
    const bodyID_t p1 = tr1->GetOwnerID(1);
    const bodyID_t c0 = tr2->GetOwnerID(0);
    const bodyID_t c1 = tr2->GetOwnerID(1);

    bool found_persist_ss = false;
    bool found_ctrl_ss = false;
    int persist_ss_copies = 0;
    for (size_t i = 0; i < info_sep->Size(); ++i) {
        const bodyID_t a = ownersA[i], b = ownersB[i];
        if ((a == p0 && b == p1) || (a == p1 && b == p0)) {
            found_persist_ss = true;
            persist_ss_copies++;
        }
        if ((a == c0 && b == c1) || (a == c1 && b == c0)) {
            found_ctrl_ss = true;
        }
    }
    require(found_persist_ss, tag + ": persistent SS contact did not survive separation");
    require(persist_ss_copies == 1, tag + ": duplicate persistent SS contact entries survived deduplication");
    require(!found_ctrl_ss, tag + ": non-persistent control SS contact should have been dropped");

    metrics[tag + ".cnt_overlap"] = static_cast<double>(cnt_during_overlap);
    metrics[tag + ".cnt_separated"] = static_cast<double>(info_sep->Size());
}

// Scene 3: Combined-owner internal-contact suppression + external contacts (exercises compaction path).
void runCombinedOwnerCompactionScene(MetricMap& metrics) {
    DEMSolver solver(1);
    solver.SetVerbosity("ERROR");
    solver.InstructBoxDomainDimension(2.0f, 2.0f, 2.0f);
    solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, -9.81f));
    solver.SetSynchronizedMode();
    solver.SetTimeStepSize(1e-5f);
    solver.SetFamilyFixed(10);

    auto mat = solver.LoadMaterial({{"E", 5e6f}, {"nu", 0.3f}, {"CoR", 0.3f}, {"mu", 0.4f}, {"Crr", 0.0f}});
    auto floor = solver.AddBCPlane(make_float3(0.f, 0.f, 0.f), make_float3(0.f, 0.f, 1.f), mat);
    floor->SetFamily(10);

    constexpr float r = 0.05f;
    auto sph = solver.LoadSphereType(0.5f, r, mat);
    // Two overlapping members inside one combined owner (spacing 0.07 < 2*r = 0.10) -> internal SS contact suppressed.
    auto comb_tpl = solver.LoadCombinedClumpType({sph, sph}, {make_float3(0.f, 0.f, 0.f), make_float3(0.07f, 0.f, 0.f)},
                                                 {}, 0);
    auto comb = solver.AddCombinedFromTemplate(comb_tpl, make_float3(0.f, 0.f, r - 5e-4f), make_float4(0, 0, 0, 1));
    auto tr_comb = solver.Track(comb);

    // One external sphere colliding with the combined body and resting on the floor.
    auto free_sph = solver.AddClumps(sph, make_float3(-0.095f, 0.f, r - 5e-4f));
    auto tr_free = solver.Track(free_sph);

    solver.Initialize();
    solver.DoDynamicsThenSync(50 * 1e-5f);

    const bodyID_t m0 = tr_comb->GetOwnerID(0);
    const bodyID_t m1 = tr_comb->GetOwnerID(1);
    const auto contacts = solver.GetClumpContacts();
    for (const auto& p : contacts) {
        require(!((p.first == m0 && p.second == m1) || (p.first == m1 && p.second == m0)),
                "combined_owner: intra-combined-owner contact was not suppressed");
    }
    require(solver.GetNumContacts() >= 3, "combined_owner: external contacts were unexpectedly dropped");

    metrics["combined.num_contacts"] = static_cast<double>(solver.GetNumContacts());
    metrics["combined.free_x"] = tr_free->Pos().x;
    metrics["combined.free_z"] = tr_free->Pos().z;
}

// Scene 4: Sphere-only (no-mesh) nonempty -> empty -> repopulated lifecycle (no stale history carryover).
void runNoMeshLifecycleScene(MetricMap& metrics) {
    DEMSolver solver(1);
    solver.SetVerbosity("ERROR");
    attachAgeModel(solver);
    solver.InstructBoxDomainDimension(1.0f, 1.0f, 1.0f);
    solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, 0.f));
    solver.SetContactOutputContent({"OWNER", "FORCE", "CNT_WILDCARD"});
    solver.SetSynchronizedMode();
    solver.SetTimeStepSize(1e-5f);

    auto mat = solver.LoadMaterial(
        {{"E", 5e6f}, {"nu", 0.3f}, {"CoR", 0.5f}, {"mu", 0.3f}, {"Crr", 0.0f}, {"Cspin", 0.0f}});
    constexpr float r = 0.02f;
    auto sph = solver.LoadSphereType(0.05f, r, mat);
    auto b = solver.AddClumps(sph, {make_float3(-r + 2e-4f, 0.f, 0.f), make_float3(r - 2e-4f, 0.f, 0.f)});
    auto tr = solver.Track(b);

    solver.Initialize();
    // Phase 1: nonempty contact.
    solver.DoDynamicsThenSync(20 * 1e-5f);
    const size_t cnt1 = solver.GetNumContacts();
    require(cnt1 == 1, "lifecycle: expected 1 contact in phase 1");

    // Phase 2: pull far apart -> 0 contacts.
    tr->SetPos(make_float3(-0.2f, 0.f, 0.f), 0);
    tr->SetPos(make_float3(0.2f, 0.f, 0.f), 1);
    tr->SetVel(make_float3(0.f), 0);
    tr->SetVel(make_float3(0.f), 1);
    solver.DoDynamicsThenSync(10 * 1e-5f);
    require(solver.GetNumContacts() == 0, "lifecycle: expected 0 contacts in phase 2");

    // Phase 3: bring back into contact -> history age must restart fresh (<= 10 * dt), not inherit phase 1 age.
    tr->SetPos(make_float3(-r + 2e-4f, 0.f, 0.f), 0);
    tr->SetPos(make_float3(r - 2e-4f, 0.f, 0.f), 1);
    tr->SetVel(make_float3(0.f), 0);
    tr->SetVel(make_float3(0.f), 1);
    solver.DoDynamicsThenSync(10 * 1e-5f);
    const auto info = solver.GetContactDetailedInfo(-1.f);
    require(info->Size() == 1, "lifecycle: expected 1 re-established contact in phase 3");
    const float age3 = info->Get<float>("cd_contact_age")[0];
    require(age3 > 0.f && age3 <= 1.2e-4f,
            "lifecycle: phase 3 contact age out of expected fresh range: " + std::to_string(age3));

    metrics["lifecycle.phase1_cnt"] = static_cast<double>(cnt1);
    metrics["lifecycle.phase3_age"] = static_cast<double>(age3);
}

struct ContactRec {
    bodyID_t a;
    bodyID_t b;
    contact_t type;
    notStupidBool_t persist;
    size_t orig_idx;
};

std::vector<ContactRec> cpuDedupOracle(const std::vector<bodyID_t>& inA,
                                       const std::vector<bodyID_t>& inB,
                                       const std::vector<contact_t>& inType,
                                       const std::vector<notStupidBool_t>& inPersist,
                                       bool process_persistency) {
    const size_t n = inA.size();
    std::vector<ContactRec> recs;
    recs.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        recs.push_back({inA[i], inB[i], inType[i], inPersist[i], i});
    }
    std::stable_sort(recs.begin(), recs.end(), [process_persistency](const ContactRec& x, const ContactRec& y) {
        if (x.a != y.a) return x.a < y.a;
        if (x.b != y.b) return x.b < y.b;
        if (x.type != y.type) return x.type < y.type;
        if (process_persistency) {
            const int px = (x.persist == CONTACT_NOT_PERSISTENT) ? 1 : 0;
            const int py = (y.persist == CONTACT_NOT_PERSISTENT) ? 1 : 0;
            if (px != py) return px < py;
        }
        return false;
    });
    std::vector<ContactRec> unique_out;
    for (size_t i = 0; i < recs.size(); ++i) {
        if (i == 0 || recs[i].a != recs[i - 1].a || recs[i].b != recs[i - 1].b || recs[i].type != recs[i - 1].type) {
            unique_out.push_back(recs[i]);
        }
    }
    return unique_out;
}

void assertDedupMatchesOracle(const std::string& label,
                              const std::vector<bodyID_t>& inA,
                              const std::vector<bodyID_t>& inB,
                              const std::vector<contact_t>& inType,
                              const std::vector<notStupidBool_t>& inPersist,
                              bool process_persistency,
                              size_t safe_entity_count,
                              bool force_fallback,
                              bool aliased_io,
                              bool expected_packed) {
    const auto expected = cpuDedupOracle(inA, inB, inType, inPersist, process_persistency);
    std::vector<bodyID_t> outA, outB;
    std::vector<contact_t> outType;
    std::vector<notStupidBool_t> outPersist;
    bool used_packed = false;
    testDeduplicatePrimitiveContacts(inA, inB, inType, inPersist, process_persistency, safe_entity_count,
                                     force_fallback, aliased_io, outA, outB, outType, outPersist, used_packed);
    if (!inA.empty()) {
        require(used_packed == expected_packed,
                label + ": unexpected path selection (used_packed=" + std::to_string(used_packed) + ")");
    }
    require(outA.size() == expected.size() && outB.size() == expected.size() && outType.size() == expected.size(),
            label + ": output count mismatch (got " + std::to_string(outA.size()) + ", expected " +
                std::to_string(expected.size()) + ")");
    for (size_t i = 0; i < expected.size(); ++i) {
        require(outA[i] == expected[i].a && outB[i] == expected[i].b && outType[i] == expected[i].type,
                label + ": mismatch at index " + std::to_string(i));
        if (process_persistency) {
            require(outPersist[i] == expected[i].persist,
                    label + ": persistency mismatch at index " + std::to_string(i));
        }
    }
}

void runDeduplicationUnitTests() {
    // 1. Empty input
    assertDedupMatchesOracle("dedup_empty", {}, {}, {}, {}, true, 1024, false, false, false);

    // 2. All 5 supported primitive contact types + duplicate/persistency combinations in scrambled order
    const std::vector<bodyID_t> inA = {
        5, 5, 5, 2, 2, 10, 10, 10, 0, 0, 7, 7, 7, 3, 3, 5, 1, 1,
    };
    const std::vector<bodyID_t> inB = {
        9, 9, 9, 4, 4, 3, 3, 3, 1, 1, 8, 8, 8, 6, 6, 9, 2, 2,
    };
    const std::vector<contact_t> inType = {
        SPHERE_SPHERE_CONTACT,       SPHERE_SPHERE_CONTACT,       SPHERE_SPHERE_CONTACT,
        SPHERE_TRIANGLE_CONTACT,     SPHERE_TRIANGLE_CONTACT,     SPHERE_ANALYTICAL_CONTACT,
        SPHERE_ANALYTICAL_CONTACT,   SPHERE_ANALYTICAL_CONTACT,   TRIANGLE_TRIANGLE_CONTACT,
        TRIANGLE_TRIANGLE_CONTACT,   TRIANGLE_ANALYTICAL_CONTACT, TRIANGLE_ANALYTICAL_CONTACT,
        TRIANGLE_ANALYTICAL_CONTACT, TRIANGLE_TRIANGLE_CONTACT,   SPHERE_TRIANGLE_CONTACT,
        SPHERE_TRIANGLE_CONTACT,     SPHERE_SPHERE_CONTACT,       SPHERE_SPHERE_CONTACT,
    };
    const std::vector<notStupidBool_t> inPersist = {
        CONTACT_NOT_PERSISTENT, CONTACT_NOT_PERSISTENT, CONTACT_IS_PERSISTENT,   // 3rd copy persistent -> must win
        CONTACT_IS_PERSISTENT,  CONTACT_NOT_PERSISTENT,                          // 1st copy persistent -> must win
        CONTACT_NOT_PERSISTENT, CONTACT_IS_PERSISTENT,  CONTACT_IS_PERSISTENT,   // 2nd & 3rd persistent -> wins
        CONTACT_NOT_PERSISTENT, CONTACT_NOT_PERSISTENT,                          // both non-persistent
        CONTACT_NOT_PERSISTENT, CONTACT_NOT_PERSISTENT, CONTACT_IS_PERSISTENT,   // MA persistent wins
        CONTACT_IS_PERSISTENT,  CONTACT_NOT_PERSISTENT,                          // distinct types on same (3,6)
        CONTACT_NOT_PERSISTENT, CONTACT_IS_PERSISTENT,  CONTACT_IS_PERSISTENT,
    };

    for (bool proc_p : {false, true}) {
        for (bool aliased : {false, true}) {
            // Packed fast path vs retained fallback path on identical input
            assertDedupMatchesOracle("dedup_5types_packed", inA, inB, inType, inPersist, proc_p, 16, false, aliased,
                                     true);
            assertDedupMatchesOracle("dedup_5types_fallback_forced", inA, inB, inType, inPersist, proc_p, 16, true,
                                     aliased, false);
        }
    }

    // 3. Exact 26-bit upper boundary: safe_entity_count == 2^26 (max valid ID = 2^26 - 1 = 0x03FFFFFF) uses packed path.
    constexpr size_t kLimit26 = (static_cast<size_t>(1) << 26);
    constexpr bodyID_t kMax26 = static_cast<bodyID_t>(kLimit26 - 1);
    {
        const std::vector<bodyID_t> bA = {kMax26, 0, kMax26, 12345, kMax26};
        const std::vector<bodyID_t> bB = {0, kMax26, kMax26, kMax26, 0};
        const std::vector<contact_t> bT = {TRIANGLE_TRIANGLE_CONTACT, SPHERE_TRIANGLE_CONTACT,
                                           TRIANGLE_TRIANGLE_CONTACT, SPHERE_ANALYTICAL_CONTACT,
                                           TRIANGLE_TRIANGLE_CONTACT};
        const std::vector<notStupidBool_t> bP = {CONTACT_NOT_PERSISTENT, CONTACT_NOT_PERSISTENT, CONTACT_IS_PERSISTENT,
                                                 CONTACT_NOT_PERSISTENT, CONTACT_IS_PERSISTENT};
        assertDedupMatchesOracle("dedup_exact_26bit_boundary", bA, bB, bT, bP, true, kLimit26, false, false, true);
        assertDedupMatchesOracle("dedup_exact_26bit_boundary_fallback", bA, bB, bT, bP, true, kLimit26, true, false,
                                 false);
    }

    // 4. IDs exceeding 26 bits (safe_entity_count > 2^26) MUST automatically fall back to full 32-bit sorting path!
    // Include pairs whose low 26 bits collide (0 vs 2^26, 1 vs 2^26+1, 0xFFFFFFFE) so a broken packed path would merge
    // distinct contacts and fail immediately.
    {
        constexpr bodyID_t kOver26 = static_cast<bodyID_t>(kLimit26);          // 0x04000000 (low 26 bits == 0)
        constexpr bodyID_t kHigh32 = static_cast<bodyID_t>(0xFFFFFFFEu);       // near uint32_t max
        const std::vector<bodyID_t> hA = {0, kOver26, kOver26, kHigh32, 1, kOver26 + 1, kHigh32};
        const std::vector<bodyID_t> hB = {0, 0,       0,       kOver26, 0, 0,           kOver26};
        const std::vector<contact_t> hT = {SPHERE_SPHERE_CONTACT,     SPHERE_SPHERE_CONTACT,
                                           SPHERE_SPHERE_CONTACT,     TRIANGLE_TRIANGLE_CONTACT,
                                           SPHERE_TRIANGLE_CONTACT,   SPHERE_TRIANGLE_CONTACT,
                                           TRIANGLE_TRIANGLE_CONTACT};
        const std::vector<notStupidBool_t> hP = {CONTACT_NOT_PERSISTENT, CONTACT_NOT_PERSISTENT, CONTACT_IS_PERSISTENT,
                                                 CONTACT_NOT_PERSISTENT, CONTACT_NOT_PERSISTENT, CONTACT_NOT_PERSISTENT,
                                                 CONTACT_IS_PERSISTENT};
        // Auto-fallback when safe_entity_count == 2^26 + 1 (or 2^32)
        assertDedupMatchesOracle("dedup_over26_auto_fallback_nonaliased", hA, hB, hT, hP, true,
                                 static_cast<size_t>(kHigh32) + 1, false, false, false);
        assertDedupMatchesOracle("dedup_over26_auto_fallback_aliased", hA, hB, hT, hP, true,
                                 static_cast<size_t>(kHigh32) + 1, false, true, false);
        // Also test safe_entity_count == 2^26 + 1 right at the cutoff
        assertDedupMatchesOracle("dedup_26plus1_cutoff", {0, kOver26, kOver26}, {0, 0, 0},
                                 {SPHERE_SPHERE_CONTACT, SPHERE_SPHERE_CONTACT, SPHERE_SPHERE_CONTACT},
                                 {CONTACT_NOT_PERSISTENT, CONTACT_NOT_PERSISTENT, CONTACT_IS_PERSISTENT}, true,
                                 kLimit26 + 1, false, false, false);
    }

    // 5. Larger randomized stress batch (10,000 contacts with heavy duplicates across all 5 types)
    {
        std::mt19937 rng(20270101u);
        std::uniform_int_distribution<bodyID_t> dist_id(0, 120);
        std::uniform_int_distribution<int> dist_type(0, NUM_SUPPORTED_CONTACT_TYPES - 1);
        std::uniform_int_distribution<int> dist_p(0, 3);
        constexpr size_t N = 10000;
        std::vector<bodyID_t> rA(N), rB(N);
        std::vector<contact_t> rT(N);
        std::vector<notStupidBool_t> rP(N);
        for (size_t i = 0; i < N; ++i) {
            rA[i] = dist_id(rng);
            rB[i] = dist_id(rng);
            rT[i] = ALL_CONTACT_TYPES[dist_type(rng)];
            rP[i] = (dist_p(rng) == 0) ? CONTACT_IS_PERSISTENT : CONTACT_NOT_PERSISTENT;
        }
        assertDedupMatchesOracle("dedup_stress_10k_packed", rA, rB, rT, rP, true, 128, false, false, true);
        assertDedupMatchesOracle("dedup_stress_10k_packed_aliased", rA, rB, rT, rP, false, 128, false, true, true);
        assertDedupMatchesOracle("dedup_stress_10k_fallback", rA, rB, rT, rP, true, 128, true, false, false);
    }
}

void runNullCompactionUnitTests() {
    auto checkCompact = [](const std::string& label, const std::vector<bodyID_t>& inA, const std::vector<bodyID_t>& inB,
                           const std::vector<contact_t>& inType, const std::vector<notStupidBool_t>& inPersist) {
        std::vector<bodyID_t> expA, expB;
        std::vector<contact_t> expType;
        std::vector<notStupidBool_t> expPersist;
        for (size_t i = 0; i < inA.size(); ++i) {
            if (inType[i] != NOT_A_CONTACT) {
                expA.push_back(inA[i]);
                expB.push_back(inB[i]);
                expType.push_back(inType[i]);
                expPersist.push_back(inPersist[i]);
            }
        }
        std::vector<bodyID_t> outA, outB;
        std::vector<contact_t> outType;
        std::vector<notStupidBool_t> outPersist;
        testCompactNullPrimitiveContacts(inA, inB, inType, inPersist, outA, outB, outType, outPersist);
        require(outA == expA && outB == expB && outType == expType && outPersist == expPersist,
                label + ": null-contact compaction mismatch");
    };

    checkCompact("null_compact_empty", {}, {}, {}, {});
    checkCompact("null_compact_all_kept", {1, 2, 3}, {4, 5, 6},
                 {SPHERE_SPHERE_CONTACT, SPHERE_TRIANGLE_CONTACT, TRIANGLE_ANALYTICAL_CONTACT},
                 {CONTACT_IS_PERSISTENT, CONTACT_NOT_PERSISTENT, CONTACT_IS_PERSISTENT});
    checkCompact("null_compact_all_null", {1, 2, 3}, {4, 5, 6}, {NOT_A_CONTACT, NOT_A_CONTACT, NOT_A_CONTACT},
                 {CONTACT_NOT_PERSISTENT, CONTACT_IS_PERSISTENT, CONTACT_NOT_PERSISTENT});
    checkCompact("null_compact_mixed_5types", {10, 11, 12, 13, 14, 15, 16, 17}, {20, 21, 22, 23, 24, 25, 26, 27},
                 {NOT_A_CONTACT, SPHERE_SPHERE_CONTACT, NOT_A_CONTACT, SPHERE_TRIANGLE_CONTACT,
                  SPHERE_ANALYTICAL_CONTACT, NOT_A_CONTACT, TRIANGLE_TRIANGLE_CONTACT, TRIANGLE_ANALYTICAL_CONTACT},
                 {0, 1, 1, 0, 1, 0, 1, 0});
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
    require(expected.size() == metrics.size(),
            "golden metric count mismatch: expected " + std::to_string(expected.size()) + ", got " +
                std::to_string(metrics.size()));
    double max_rel = 0.0;
    for (const auto& kv : expected) {
        const auto it = metrics.find(kv.first);
        require(it != metrics.end(), "missing metric: " + kv.first);
        near(it->second, kv.second, "golden " + kv.first, 1e-5, 1e-7);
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
            if (mode != "--dump-golden" && mode != "--check-golden") {
                std::cerr << "Unknown option: " << mode
                          << "\nUsage: DEMTest_ContactDetectionConsistency [--dump-golden FILE | --check-golden FILE]\n";
                return 2;
            }
        } else if (argc != 1) {
            std::cerr << "Usage: DEMTest_ContactDetectionConsistency [--dump-golden FILE | --check-golden FILE]\n";
            return 2;
        }

        runComparatorSelfTests();
        runDeduplicationUnitTests();
        runNullCompactionUnitTests();

        ScopedTempDir tmp_dir;
        MetricMap metrics;

        runAllFiveContactTypesScene(tmp_dir.path, true, metrics);
        runAllFiveContactTypesScene(tmp_dir.path, false, metrics);
        runPersistentContactScene(tmp_dir.path, true, metrics);
        runPersistentContactScene(tmp_dir.path, false, metrics);
        runCombinedOwnerCompactionScene(metrics);
        runNoMeshLifecycleScene(metrics);

        if (mode == "--dump-golden") {
            writeGolden(golden_path, metrics);
            std::cout << "Wrote " << metrics.size() << " golden metrics to " << golden_path << std::endl;
        } else if (mode == "--check-golden") {
            checkGolden(golden_path, metrics);
        }

        std::cout << "PASS: DEMTest_ContactDetectionConsistency" << std::endl;
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "FAIL: " << err.what() << std::endl;
        return 1;
    }
}
