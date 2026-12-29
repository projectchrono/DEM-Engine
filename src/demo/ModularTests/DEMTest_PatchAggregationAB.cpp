//  Copyright (c) 2026, SBEL GPU Development Team
//  Copyright (c) 2026, University of Wisconsin - Madison
//
//	SPDX-License-Identifier: BSD-3-Clause

// =============================================================================
// Temporary Commit-2 A/B proof harness for issue #92 (Option A fused patch
// contact aggregation). Superseded in the follow-up cleanup commit once the
// legacy CUB patch-aggregation path is removed; preserved in PR history as the
// auditable GPU-vs-GPU oracle and large-scale benchmark reference.
//
// Modes:
//   (no args)        : Run exhaustive GPU-vs-GPU Legacy CUB vs Option A (Thread
//                      + Block) vs CPU double-precision oracle tests.
//   --microbench     : Run isolated GPU microbenchmarks (cudaEvent ms/call and
//                      scratch bytes) for Legacy CUB vs Option A from 100 to
//                      500,000 patches + high-fan-out slabs.
//   --e2e <scene>    : Run one end-to-end full-solver benchmark scene (uses
//                      DEME_LEGACY_PATCH_AGG=1 when set; run twice for A/B):
//                        small_hopper | drum_2k | drum_10k |
//                        hopper_cyl_full | clump_50k | slab_2k_fanout
// =============================================================================

#include "DEM/API.h"
#include "DEM/Defines.h"
#include "DEM/Structs.h"
#include "DEM/utils/Samplers.hpp"
#include "algorithms/DEMStaticDeviceSubroutines.h"
#include "core/utils/GpuManager.h"
#include "core/utils/ThreadManager.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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

float3 hostDoubleToFloat3Storage(double value) {
    static_assert(sizeof(double) == 2 * sizeof(float), "double must be 2x float");
    float f[2];
    std::memcpy(f, &value, sizeof(double));
    return make_float3(f[0], f[1], 0.0f);
}

struct PrimInput {
    contactPairs_t patch;
    float3 normal;
    float3 cp;
    double pen;
    double area;
};

struct PatchOutputs {
    std::vector<double> area;
    std::vector<float3> normal;
    std::vector<double> pen;
    std::vector<double3> cp;
    std::vector<double> primWeights;
    std::vector<double> patchWeights;
};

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

PatchOutputs runCpuOracle(const std::vector<PrimInput>& prims,
                          contactPairs_t startOffsetPrimitive,
                          contactPairs_t startOffsetPatch,
                          contactPairs_t countPatch) {
    const contactPairs_t countPrimitive = static_cast<contactPairs_t>(prims.size()) - startOffsetPrimitive;
    PatchOutputs out;
    out.area.assign(countPatch, 0.0);
    out.normal.assign(countPatch, make_float3(0.f, 0.f, 0.f));
    out.pen.assign(countPatch, 0.0);
    out.cp.assign(countPatch, make_double3(0.0, 0.0, 0.0));
    out.primWeights.assign(countPrimitive, 0.0);
    out.patchWeights.assign(countPatch, 0.0);

    std::vector<std::vector<contactPairs_t>> groups(countPatch);
    for (contactPairs_t idx = 0; idx < countPrimitive; ++idx) {
        const contactPairs_t gid = startOffsetPrimitive + idx;
        const contactPairs_t lp = prims[gid].patch - startOffsetPatch;
        groups[lp].push_back(gid);
    }

    for (contactPairs_t lp = 0; lp < countPatch; ++lp) {
        float3 votedSum = make_float3(0.f, 0.f, 0.f);
        bool hasBest = false;
        double bestPen = 0.0;
        contactPairs_t bestIdx = 0;
        for (contactPairs_t gid : groups[lp]) {
            const auto& p = prims[gid];
            const float3 wn = make_float3(static_cast<float>(p.normal.x * p.area),
                                          static_cast<float>(p.normal.y * p.area),
                                          static_cast<float>(p.normal.z * p.area));
            votedSum.x += wn.x;
            votedSum.y += wn.y;
            votedSum.z += wn.z;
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

        double totalArea = 0.0;
        double maxProjPen = 0.0;
        double totalWeight = 0.0;
        double3 weightedCP = make_double3(0.0, 0.0, 0.0);

        for (contactPairs_t gid : groups[lp]) {
            const auto& p = prims[gid];
            const double pen = (p.pen <= 0.0) ? 0.0 : p.pen;
            const float dp = p.normal.x * vn.x + p.normal.y * vn.y + p.normal.z * vn.z;
            double pa = p.area * static_cast<double>(dp);
            double pp = pen * static_cast<double>(dp);
            if (pa <= 0.0) pa = 0.0;
            if (pp <= 0.0) pp = 0.0;
            const double w = pa * pp;
            out.primWeights[gid - startOffsetPrimitive] = w;
            totalArea += pa;
            if (pp > maxProjPen) maxProjPen = pp;
            totalWeight += w;
            weightedCP.x += static_cast<double>(p.cp.x) * w;
            weightedCP.y += static_cast<double>(p.cp.y) * w;
            weightedCP.z += static_cast<double>(p.cp.z) * w;
        }
        out.patchWeights[lp] = totalWeight;
        if (totalArea > 0.0) {
            out.area[lp] = totalArea;
            out.normal[lp] = vn;
            out.pen[lp] = maxProjPen;
            if (totalWeight > 0.0) {
                out.cp[lp] = make_double3(weightedCP.x * (1.0 / totalWeight), weightedCP.y * (1.0 / totalWeight),
                                          weightedCP.z * (1.0 / totalWeight));
            } else {
                out.cp[lp] = make_double3(0.0, 0.0, 0.0);
            }
        } else {
            out.area[lp] = 0.0;
            out.normal[lp] = prims[bestIdx].normal;
            out.pen[lp] = (bestPen < 0.0) ? bestPen : -static_cast<double>(DEME_HUGE_FLOAT);
            out.cp[lp] = make_double3(prims[bestIdx].cp.x, prims[bestIdx].cp.y, prims[bestIdx].cp.z);
        }
    }
    return out;
}

struct GpuPatchFixture {
    cudaStream_t stream = nullptr;
    DualStruct<DEMDataDT> granData;
    contactPairs_t* d_geomToPatchMap = nullptr;
    float3* d_contactForcesA = nullptr;
    float3* d_contactForcesB = nullptr;
    float3* d_contactPointGeometryA = nullptr;
    float3* d_contactPointGeometryB = nullptr;
    contactPairs_t* d_patchPrimOffsets = nullptr;
    double* d_finalAreas = nullptr;
    float3* d_finalNormals = nullptr;
    double* d_finalPens = nullptr;
    double3* d_finalCPs = nullptr;
    double* d_primWeights = nullptr;
    double* d_patchWeights = nullptr;
    contactPairs_t nPrimTotal = 0;
    contactPairs_t nPatchTotal = 0;
    contactPairs_t startOffsetPrimitive = 0;
    contactPairs_t startOffsetPatch = 0;
    contactPairs_t countPrimitive = 0;
    contactPairs_t countPatch = 0;

    GpuPatchFixture(const std::vector<PrimInput>& prims,
                    contactPairs_t startPrim,
                    contactPairs_t startPatch,
                    contactPairs_t cntPatch)
        : nPrimTotal(static_cast<contactPairs_t>(prims.size())),
          nPatchTotal(startPatch + cntPatch),
          startOffsetPrimitive(startPrim),
          startOffsetPatch(startPatch),
          countPrimitive(static_cast<contactPairs_t>(prims.size()) - startPrim),
          countPatch(cntPatch) {
        DEME_GPU_CALL(cudaStreamCreate(&stream));

        std::vector<contactPairs_t> h_map(nPrimTotal);
        std::vector<float3> h_fA(nPrimTotal), h_fB(nPrimTotal), h_gA(nPrimTotal), h_gB(nPrimTotal);
        for (contactPairs_t i = 0; i < nPrimTotal; ++i) {
            h_map[i] = prims[i].patch;
            h_fA[i] = prims[i].normal;
            h_fB[i] = prims[i].cp;
            h_gA[i] = hostDoubleToFloat3Storage(prims[i].pen);
            h_gB[i] = hostDoubleToFloat3Storage(prims[i].area);
        }

        DEME_GPU_CALL(cudaMalloc(&d_geomToPatchMap, nPrimTotal * sizeof(contactPairs_t)));
        DEME_GPU_CALL(cudaMalloc(&d_contactForcesA, nPrimTotal * sizeof(float3)));
        DEME_GPU_CALL(cudaMalloc(&d_contactForcesB, nPrimTotal * sizeof(float3)));
        DEME_GPU_CALL(cudaMalloc(&d_contactPointGeometryA, nPrimTotal * sizeof(float3)));
        DEME_GPU_CALL(cudaMalloc(&d_contactPointGeometryB, nPrimTotal * sizeof(float3)));
        DEME_GPU_CALL(cudaMalloc(&d_patchPrimOffsets, (nPatchTotal + 1) * sizeof(contactPairs_t)));
        DEME_GPU_CALL(cudaMalloc(&d_finalAreas, countPatch * sizeof(double)));
        DEME_GPU_CALL(cudaMalloc(&d_finalNormals, countPatch * sizeof(float3)));
        DEME_GPU_CALL(cudaMalloc(&d_finalPens, countPatch * sizeof(double)));
        DEME_GPU_CALL(cudaMalloc(&d_finalCPs, countPatch * sizeof(double3)));
        DEME_GPU_CALL(cudaMalloc(&d_primWeights, countPrimitive * sizeof(double)));
        DEME_GPU_CALL(cudaMalloc(&d_patchWeights, countPatch * sizeof(double)));

        DEME_GPU_CALL(
            cudaMemcpy(d_geomToPatchMap, h_map.data(), nPrimTotal * sizeof(contactPairs_t), cudaMemcpyHostToDevice));
        DEME_GPU_CALL(cudaMemcpy(d_contactForcesA, h_fA.data(), nPrimTotal * sizeof(float3), cudaMemcpyHostToDevice));
        DEME_GPU_CALL(cudaMemcpy(d_contactForcesB, h_fB.data(), nPrimTotal * sizeof(float3), cudaMemcpyHostToDevice));
        DEME_GPU_CALL(
            cudaMemcpy(d_contactPointGeometryA, h_gA.data(), nPrimTotal * sizeof(float3), cudaMemcpyHostToDevice));
        DEME_GPU_CALL(
            cudaMemcpy(d_contactPointGeometryB, h_gB.data(), nPrimTotal * sizeof(float3), cudaMemcpyHostToDevice));

        granData->geomToPatchMap = d_geomToPatchMap;
        granData->contactForcesA = d_contactForcesA;
        granData->contactForcesB = d_contactForcesB;
        granData->contactPointGeometryA = d_contactPointGeometryA;
        granData->contactPointGeometryB = d_contactPointGeometryB;
        granData.toDevice();

        buildPatchPrimOffsets(d_geomToPatchMap, d_patchPrimOffsets, nPrimTotal, nPatchTotal, stream);
        DEME_GPU_CALL(cudaStreamSynchronize(stream));
    }

    ~GpuPatchFixture() {
        cudaFree(d_geomToPatchMap);
        cudaFree(d_contactForcesA);
        cudaFree(d_contactForcesB);
        cudaFree(d_contactPointGeometryA);
        cudaFree(d_contactPointGeometryB);
        cudaFree(d_patchPrimOffsets);
        cudaFree(d_finalAreas);
        cudaFree(d_finalNormals);
        cudaFree(d_finalPens);
        cudaFree(d_finalCPs);
        cudaFree(d_primWeights);
        cudaFree(d_patchWeights);
        cudaStreamDestroy(stream);
    }

    void runLegacyCub(DEMSolverScratchData& scratch) {
        contactPairs_t* keys = d_geomToPatchMap + startOffsetPrimitive;
        contactPairs_t* uniqueKeys =
            (contactPairs_t*)scratch.allocateTempVector("uniqueKeys", countPrimitive * sizeof(contactPairs_t));
        scratch.allocateDualStruct("numUniqueKeys");
        size_t* numUniqueKeys = scratch.getDualStructDevice("numUniqueKeys");

        float3* weightedNormals =
            (float3*)scratch.allocateTempVector("weightedNormals", countPrimitive * sizeof(float3));
        prepareWeightedNormalsForVoting(&granData, weightedNormals, startOffsetPrimitive, countPrimitive, stream);

        float3* votedWeightedNormals =
            (float3*)scratch.allocateTempVector("votedWeightedNormals", countPatch * sizeof(float3));
        cubSumReduceByKey<contactPairs_t, float3>(keys, uniqueKeys, weightedNormals, votedWeightedNormals,
                                                  numUniqueKeys, countPrimitive, stream, scratch);
        scratch.finishUsingTempVector("weightedNormals");

        float3* votedNormals = (float3*)scratch.allocateTempVector("votedNormals", countPatch * sizeof(float3));
        normalizeAndScatterVotedNormals(votedWeightedNormals, votedNormals, countPatch, stream);
        scratch.finishUsingTempVector("votedWeightedNormals");

        double* primitiveProjectedAreas =
            (double*)scratch.allocateTempVector("primitiveProjectedAreas", countPrimitive * sizeof(double));
        double* primitiveProjectedPens =
            (double*)scratch.allocateTempVector("primitiveProjectedPens", countPrimitive * sizeof(double));
        double3* primitiveWeightedCPs =
            (double3*)scratch.allocateTempVector("primitiveWeightedCPs", countPrimitive * sizeof(double3));
        computePerPrimitiveWeightedQuantities(&granData, votedNormals, keys, primitiveProjectedAreas,
                                              primitiveProjectedPens, d_primWeights, primitiveWeightedCPs,
                                              startOffsetPrimitive, startOffsetPatch, countPrimitive, stream);

        double* totalProjAreas = (double*)scratch.allocateTempVector("totalProjAreas", countPatch * sizeof(double));
        cubSumReduceByKey<contactPairs_t, double>(keys, uniqueKeys, primitiveProjectedAreas, totalProjAreas,
                                                  numUniqueKeys, countPrimitive, stream, scratch);
        scratch.finishUsingTempVector("primitiveProjectedAreas");

        double* maxProjPens = (double*)scratch.allocateTempVector("maxProjPens", countPatch * sizeof(double));
        cubMaxReduceByKey<contactPairs_t, double>(keys, uniqueKeys, primitiveProjectedPens, maxProjPens, numUniqueKeys,
                                                  countPrimitive, stream, scratch);
        scratch.finishUsingTempVector("primitiveProjectedPens");

        cubSumReduceByKey<contactPairs_t, double>(keys, uniqueKeys, d_primWeights, d_patchWeights, numUniqueKeys,
                                                  countPrimitive, stream, scratch);

        double3* totalWeightedCPs =
            (double3*)scratch.allocateTempVector("totalWeightedCPs", countPatch * sizeof(double3));
        cubSumReduceByKey<contactPairs_t, double3>(keys, uniqueKeys, primitiveWeightedCPs, totalWeightedCPs,
                                                   numUniqueKeys, countPrimitive, stream, scratch);
        scratch.finishUsingTempVector("primitiveWeightedCPs");

        double* primitivePenetrations =
            (double*)scratch.allocateTempVector("primitivePenetrations", countPrimitive * sizeof(double));
        extractPrimitivePenetrations(&granData, primitivePenetrations, startOffsetPrimitive, countPrimitive, stream);

        double* maxPenetrations = (double*)scratch.allocateTempVector("maxPenetrations", countPatch * sizeof(double));
        cubMaxNegativeReduceByKey<contactPairs_t, double>(keys, uniqueKeys, primitivePenetrations, maxPenetrations,
                                                          numUniqueKeys, countPrimitive, stream, scratch);
        scratch.finishUsingTempVector("primitivePenetrations");

        float3* zeroAreaNormals = (float3*)scratch.allocateTempVector("zeroAreaNormals", countPatch * sizeof(float3));
        double* zeroAreaPenetrations =
            (double*)scratch.allocateTempVector("zeroAreaPenetrations", countPatch * sizeof(double));
        double3* zeroAreaContactPoints =
            (double3*)scratch.allocateTempVector("zeroAreaContactPoints", countPatch * sizeof(double3));
        findMaxPenetrationPrimitiveForZeroAreaPatches(&granData, maxPenetrations, zeroAreaNormals,
                                                      zeroAreaPenetrations, zeroAreaContactPoints, keys,
                                                      startOffsetPrimitive, startOffsetPatch, countPrimitive, stream);
        scratch.finishUsingTempVector("maxPenetrations");
        scratch.finishUsingTempVector("uniqueKeys");
        scratch.finishUsingDualStruct("numUniqueKeys");

        finalizePatchResults(totalProjAreas, maxProjPens, d_patchWeights, votedNormals, totalWeightedCPs,
                             zeroAreaNormals, zeroAreaPenetrations, zeroAreaContactPoints, d_finalAreas, d_finalNormals,
                             d_finalPens, d_finalCPs, countPatch, stream);

        scratch.finishUsingTempVector("zeroAreaNormals");
        scratch.finishUsingTempVector("zeroAreaPenetrations");
        scratch.finishUsingTempVector("zeroAreaContactPoints");
        scratch.finishUsingTempVector("totalProjAreas");
        scratch.finishUsingTempVector("maxProjPens");
        scratch.finishUsingTempVector("totalWeightedCPs");
        scratch.finishUsingTempVector("votedNormals");
    }

    void runFused(contactPairs_t maxPrimsPerPatch, bool emitPV, contactPairs_t threshold) {
        aggregatePatchContactsFused(&granData, d_patchPrimOffsets, startOffsetPrimitive, startOffsetPatch, countPatch,
                                    maxPrimsPerPatch, d_finalAreas, d_finalNormals, d_finalPens, d_finalCPs,
                                    emitPV ? d_primWeights : nullptr, emitPV ? d_patchWeights : nullptr, stream,
                                    threshold);
    }

    PatchOutputs download() {
        DEME_GPU_CALL(cudaStreamSynchronize(stream));
        PatchOutputs out;
        out.area.resize(countPatch);
        out.normal.resize(countPatch);
        out.pen.resize(countPatch);
        out.cp.resize(countPatch);
        out.primWeights.resize(countPrimitive);
        out.patchWeights.resize(countPatch);
        DEME_GPU_CALL(cudaMemcpy(out.area.data(), d_finalAreas, countPatch * sizeof(double), cudaMemcpyDeviceToHost));
        DEME_GPU_CALL(
            cudaMemcpy(out.normal.data(), d_finalNormals, countPatch * sizeof(float3), cudaMemcpyDeviceToHost));
        DEME_GPU_CALL(cudaMemcpy(out.pen.data(), d_finalPens, countPatch * sizeof(double), cudaMemcpyDeviceToHost));
        DEME_GPU_CALL(cudaMemcpy(out.cp.data(), d_finalCPs, countPatch * sizeof(double3), cudaMemcpyDeviceToHost));
        DEME_GPU_CALL(cudaMemcpy(out.primWeights.data(), d_primWeights, countPrimitive * sizeof(double),
                                 cudaMemcpyDeviceToHost));
        DEME_GPU_CALL(
            cudaMemcpy(out.patchWeights.data(), d_patchWeights, countPatch * sizeof(double), cudaMemcpyDeviceToHost));
        return out;
    }
};

void compareOutputs(const PatchOutputs& actual,
                    const PatchOutputs& ref,
                    const std::string& label,
                    bool allowTieCpDiff = false) {
    require(actual.area.size() == ref.area.size(), label + ": patch size mismatch");
    double max_area_rel = 0.0, max_pen_rel = 0.0, max_n_err = 0.0, max_cp_rel = 0.0, max_w_rel = 0.0;

    auto checkVal = [&](double a, double b, const std::string& field, size_t idx, double rtol, double atol) {
        const double diff = std::abs(a - b);
        const double bound = rtol * std::max(std::abs(b), 1.0) + atol;
        if (!std::isfinite(a) || diff > bound) {
            std::ostringstream oss;
            oss << label << " [" << idx << "] " << field << ": actual=" << std::setprecision(15) << a
                << " ref=" << b << " diff=" << diff << " bound=" << bound;
            throw std::runtime_error(oss.str());
        }
    };

    for (size_t i = 0; i < ref.area.size(); ++i) {
        checkVal(actual.area[i], ref.area[i], "area", i, 1e-6, 1e-12);
        checkVal(actual.pen[i], ref.pen[i], "pen", i, 1e-6, 1e-12);
        checkVal(actual.patchWeights[i], ref.patchWeights[i], "patchWeight", i, 1e-6, 1e-12);

        const double n_err = std::max({std::abs(actual.normal[i].x - ref.normal[i].x),
                                       std::abs(actual.normal[i].y - ref.normal[i].y),
                                       std::abs(actual.normal[i].z - ref.normal[i].z)});
        // On exact penetration ties in zero-area fallback, legacy CUB has a deliberate benign write race across
        // tied primitives, whereas Option A deterministically picks the smallest primitive index.
        if (!(allowTieCpDiff && ref.area[i] == 0.0)) {
            checkVal(actual.normal[i].x, ref.normal[i].x, "normal.x", i, 1e-5, 1e-6);
            checkVal(actual.normal[i].y, ref.normal[i].y, "normal.y", i, 1e-5, 1e-6);
            checkVal(actual.normal[i].z, ref.normal[i].z, "normal.z", i, 1e-5, 1e-6);
            checkVal(actual.cp[i].x, ref.cp[i].x, "cp.x", i, 1e-5, 1e-9);
            checkVal(actual.cp[i].y, ref.cp[i].y, "cp.y", i, 1e-5, 1e-9);
            checkVal(actual.cp[i].z, ref.cp[i].z, "cp.z", i, 1e-5, 1e-9);
            max_n_err = std::max(max_n_err, n_err);
            const double cp_d = std::max({std::abs(actual.cp[i].x - ref.cp[i].x),
                                          std::abs(actual.cp[i].y - ref.cp[i].y),
                                          std::abs(actual.cp[i].z - ref.cp[i].z)});
            const double cp_s =
                std::max({std::abs(ref.cp[i].x), std::abs(ref.cp[i].y), std::abs(ref.cp[i].z), 1.0});
            max_cp_rel = std::max(max_cp_rel, cp_d / cp_s);
        }

        max_area_rel = std::max(max_area_rel, std::abs(actual.area[i] - ref.area[i]) / std::max(std::abs(ref.area[i]), 1e-30));
        max_pen_rel = std::max(max_pen_rel, std::abs(actual.pen[i] - ref.pen[i]) / std::max(std::abs(ref.pen[i]), 1e-30));
        max_w_rel = std::max(max_w_rel, std::abs(actual.patchWeights[i] - ref.patchWeights[i]) /
                                            std::max(std::abs(ref.patchWeights[i]), 1e-30));
    }
    for (size_t j = 0; j < ref.primWeights.size(); ++j) {
        checkVal(actual.primWeights[j], ref.primWeights[j], "primWeight", j, 1e-6, 1e-12);
    }

    std::cout << "  PASS " << std::left << std::setw(42) << label << " (patches=" << ref.area.size()
              << ", max_area_rel=" << std::scientific << std::setprecision(2) << max_area_rel
              << ", max_pen_rel=" << max_pen_rel << ", max_n=" << max_n_err << ", max_cp_rel=" << max_cp_rel
              << ")" << std::defaultfloat << std::endl;
}

float3 normalizeHost(float3 v) {
    const float l = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    return (l > 0.f) ? make_float3(v.x / l, v.y / l, v.z / l) : make_float3(0.f, 0.f, 1.f);
}

void runOracleBatch(const std::string& name,
                    const std::vector<PrimInput>& prims,
                    contactPairs_t startPrim,
                    contactPairs_t startPatch,
                    contactPairs_t cntPatch,
                    bool hasZeroAreaTies = false) {
    const PatchOutputs cpuRef = runCpuOracle(prims, startPrim, startPatch, cntPatch);

    GpuPatchFixture fix(prims, startPrim, startPatch, cntPatch);
    DEMSolverScratchData scratch;

    fix.runLegacyCub(scratch);
    const PatchOutputs legacyOut = fix.download();

    // Force 1-thread-per-patch kernel (threshold = UINT32_MAX)
    fix.runFused(1, true, std::numeric_limits<contactPairs_t>::max());
    const PatchOutputs threadOut = fix.download();

    // Force 1-block-per-patch kernel (threshold = 0)
    fix.runFused(10000, true, 0);
    const PatchOutputs blockOut = fix.download();

    compareOutputs(threadOut, cpuRef, name + " [Fused-Thread vs CPU]", false);
    compareOutputs(blockOut, cpuRef, name + " [Fused-Block  vs CPU]", false);
    compareOutputs(threadOut, legacyOut, name + " [Fused-Thread vs CUB]", hasZeroAreaTies);
    compareOutputs(blockOut, legacyOut, name + " [Fused-Block  vs CUB]", hasZeroAreaTies);
}

void runAllOracleTests() {
    std::cout << "=== GPU-vs-GPU Legacy CUB vs Option A (Thread + Block) vs CPU Oracle ===" << std::endl;

    // 1. Handcrafted edge-case suite with non-zero startOffsetPrimitive=7, startOffsetPatch=5.
    {
        std::vector<PrimInput> prims;
        // Prefix dummy contacts belonging to earlier contact types (patches 0..4, 7 primitives)
        prims.push_back({0, make_float3(1, 0, 0), make_float3(0, 0, 0), 0.1, 0.1});
        prims.push_back({1, make_float3(1, 0, 0), make_float3(0, 0, 0), 0.1, 0.1});
        prims.push_back({2, make_float3(1, 0, 0), make_float3(0, 0, 0), 0.1, 0.1});
        prims.push_back({2, make_float3(1, 0, 0), make_float3(0, 0, 0), 0.1, 0.1});
        prims.push_back({3, make_float3(1, 0, 0), make_float3(0, 0, 0), 0.1, 0.1});
        prims.push_back({4, make_float3(1, 0, 0), make_float3(0, 0, 0), 0.1, 0.1});
        prims.push_back({4, make_float3(1, 0, 0), make_float3(0, 0, 0), 0.1, 0.1});
        const contactPairs_t startPrim = static_cast<contactPairs_t>(prims.size());
        const contactPairs_t startPatch = 5;
        contactPairs_t p = startPatch;

        // Patch +0: Single positive primitive
        prims.push_back({p++, normalizeHost(make_float3(0.2f, -0.3f, 0.9f)), make_float3(0.1f, 0.2f, 0.3f), 1.5e-3, 4e-4});

        // Patch +1: Multi-primitive tilted normals including one with dot(n, vn) < 0 (clamped to 0)
        prims.push_back({p, normalizeHost(make_float3(0.f, 0.f, 1.f)), make_float3(0.0f, 0.0f, 0.0f), 2.0e-3, 5e-4});
        prims.push_back({p, normalizeHost(make_float3(0.3f, 0.1f, 0.95f)), make_float3(0.1f, -0.2f, 0.05f), 3.0e-3, 3e-4});
        prims.push_back({p, normalizeHost(make_float3(0.f, 0.f, -1.f)), make_float3(9.f, 9.f, 9.f), 8.0e-3, 1e-4});
        p++;

        // Patch +2: Positive projected area, ALL pens <= 0 -> totalWeight == 0 => finalCP must be (0, 0, 0)!
        prims.push_back({p, make_float3(0.f, 0.f, 1.f), make_float3(1.2f, -3.4f, 5.6f), 0.0, 2e-4});
        prims.push_back({p, make_float3(0.f, 0.f, 1.f), make_float3(-2.1f, 0.5f, 0.9f), -1e-4, 3e-4});
        p++;

        // Patch +3: Zero-area separated contact (all area == 0, distinct negative pens -> largest neg wins!)
        prims.push_back({p, normalizeHost(make_float3(1.f, 0.f, 0.f)), make_float3(1.f, 0.f, 0.f), -0.012, 0.0});
        prims.push_back({p, normalizeHost(make_float3(0.f, 1.f, 0.f)), make_float3(0.f, 2.f, 0.f), -0.003, 0.0});
        prims.push_back({p, normalizeHost(make_float3(0.f, 0.f, 1.f)), make_float3(0.f, 0.f, 3.f), -0.008, 0.0});
        p++;

        // Patch +4: Zero-area SAT-rejected contact (all area == 0, all pen >= 0 -> smallest non-neg normal/CP, pen = -HUGE)
        prims.push_back({p, normalizeHost(make_float3(1.f, 1.f, 0.f)), make_float3(1.f, 2.f, 3.f), 0.009, 0.0});
        prims.push_back({p, normalizeHost(make_float3(0.f, 0.f, 1.f)), make_float3(4.f, 5.f, 6.f), 0.002, 0.0});
        prims.push_back({p, normalizeHost(make_float3(0.f, 1.f, 1.f)), make_float3(7.f, 8.f, 9.f), 0.005, 0.0});
        p++;

        // Patch +5: Zero-area mixed negative and positive pens -> negative beats positive!
        prims.push_back({p, normalizeHost(make_float3(1.f, 0.f, 0.f)), make_float3(1.f, 0.f, 0.f), +0.001, 0.0});
        prims.push_back({p, normalizeHost(make_float3(0.f, 0.f, 1.f)), make_float3(0.f, 0.f, 2.f), -0.004, 0.0});
        prims.push_back({p, normalizeHost(make_float3(0.f, 1.f, 0.f)), make_float3(0.f, 3.f, 0.f), +0.0001, 0.0});
        p++;

        // Patch +6: Exact opposing equal-area normals -> votedSum == 0 => zero-area fallback!
        prims.push_back({p, make_float3(0.f, 0.f, 1.f), make_float3(1.f, 0.f, 0.f), -0.002, 5e-4});
        prims.push_back({p, make_float3(0.f, 0.f, -1.f), make_float3(2.f, 0.f, 0.f), -0.007, 5e-4});
        p++;

        // Patch +7: Subtle semantic check — votedSum != 0 via negative-area? No, positive areas canceling
        // to tiny residual orthogonal to normals? Use two perpendicular normals (1,0,0) with tiny area and
        // (-1,0,0) with slightly larger area... wait: if normal_0 = (0,0,1) area=0, normal_1 = (0,0,-1) area=-1e-4
        // (cannot happen physically, but let's verify votedSum != 0 with totalProjectedArea == 0.0!):
        // Construct normal_0 = (0, 0, -1), area = 0, pen = -0.005; normal_1 = (0, 0, 1), area = 1e-40 (underflows
        // float3? No: negative area -1e-4 makes votedSum != 0 while projArea = (-1e-4) * (-1) > 0).
        // Better: normal_0 = (0, 0, 1) with area = +1e-20, normal_1 = (0, 0, -1) with area = 0 -> projArea > 0.
        // True zero-projArea with nonzero votedSum occurs when normal is (0, 0, 0) on all positive-area prims? No,
        // if normal = (1e-20, 0, 0) and area = 1e20 -> wn = (1, 0, 0) -> vn = (1, 0, 0) -> dp = 1e-20 > 0.
        // What if normal_0 = (1, 0, 0), area = 1e-3, and normal_1 = (0, 1, 0), area = 1e-3 -> both dp > 0.
        // What if normal_0 = (0, 0, 0), area = 1.0 -> votedSum = 0 -> zero-area fallback! Include it:
        prims.push_back({p, make_float3(0.f, 0.f, 0.f), make_float3(3.f, 4.f, 5.f), -0.006, 1e-3});
        p++;

        // Patch +8..+11: Fan-out boundaries around 64 & 128 (63, 64, 65, 257 primitives in one patch!)
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> u_ang(-0.4, 0.4);
        std::uniform_real_distribution<double> u_pen(1e-5, 5e-3);
        std::uniform_real_distribution<double> u_area(1e-6, 2e-4);
        std::uniform_real_distribution<float> u_pos(-1.f, 1.f);
        for (int fan : {63, 64, 65, 257, 2048}) {
            for (int k = 0; k < fan; ++k) {
                float3 n = normalizeHost(make_float3(static_cast<float>(u_ang(rng)),
                                                     static_cast<float>(u_ang(rng)), 1.0f));
                prims.push_back({p, n, make_float3(u_pos(rng), u_pos(rng), u_pos(rng)), u_pen(rng), u_area(rng)});
            }
            p++;
        }

        runOracleBatch("EdgeCases+Fanouts(1..2048)", prims, startPrim, startPatch, p - startPatch, false);
    }

    // 2. Large randomized mixed-regime batch: 10,000 patches (~65,000 primitives) mixing all regimes.
    {
        std::mt19937 rng(12345);
        std::uniform_int_distribution<int> u_fan(1, 12);
        std::uniform_int_distribution<int> u_mode(0, 9);
        std::uniform_real_distribution<float> u_dir(-1.f, 1.f);
        std::uniform_real_distribution<double> u_pos_val(1e-6, 1e-2);
        std::uniform_real_distribution<double> u_neg_val(-2e-2, -1e-6);

        std::vector<PrimInput> prims;
        const contactPairs_t nPatch = 10000;
        prims.reserve(nPatch * 7);
        for (contactPairs_t p = 0; p < nPatch; ++p) {
            const int mode = u_mode(rng);
            const int fan = u_fan(rng);
            const float3 baseN = normalizeHost(make_float3(u_dir(rng), u_dir(rng), u_dir(rng)));
            for (int k = 0; k < fan; ++k) {
                float3 n = normalizeHost(
                    make_float3(baseN.x + 0.35f * u_dir(rng), baseN.y + 0.35f * u_dir(rng), baseN.z + 0.35f * u_dir(rng)));
                float3 cp = make_float3(u_dir(rng), u_dir(rng), u_dir(rng));
                double pen = u_pos_val(rng);
                double area = u_pos_val(rng) * 1e-2;
                if (mode == 7) {
                    // Zero-area separated
                    area = 0.0;
                    pen = u_neg_val(rng);
                } else if (mode == 8) {
                    // Zero-area SAT-rejected (all non-negative pens)
                    area = 0.0;
                    pen = u_pos_val(rng);
                } else if (mode == 9) {
                    // Positive area, zero/negative pen (totalWeight == 0)
                    pen = (k % 2 == 0) ? 0.0 : u_neg_val(rng);
                }
                prims.push_back({p, n, cp, pen, area});
            }
        }
        runOracleBatch("RandomMixed(10k patches, ~65k prims)", prims, 0, 0, nPatch, false);
    }
}

void runMicrobenchmarks() {
    std::cout << "\n=== Isolated Patch-Aggregation GPU Microbenchmark (Legacy CUB vs Option A) ===" << std::endl;
    std::cout << std::left << std::setw(26) << "Case" << std::right << std::setw(10) << "Patches" << std::setw(10)
              << "Prims" << std::setw(12) << "CUB (ms)" << std::setw(12) << "OptA (ms)" << std::setw(10) << "Speedup"
              << std::setw(14) << "CUB scratch" << std::setw(14) << "OptA scratch" << std::endl;

    struct BenchCase {
        std::string name;
        contactPairs_t nPatch;
        contactPairs_t primsPerPatch;
        int iters;
    };
    const std::vector<BenchCase> cases = {
        {"small_100x4", 100, 4, 400},
        {"small_300x4", 300, 4, 400},
        {"med_1kx4", 1000, 4, 300},
        {"med_10kx4", 10000, 4, 200},
        {"large_100kx4", 100000, 4, 100},
        {"xlarge_500kx4", 500000, 4, 40},
        {"fanout_50x1000", 50, 1000, 200},
        {"fanout_20x2000", 20, 2000, 200},
    };

    for (const auto& c : cases) {
        std::vector<PrimInput> prims;
        prims.reserve(static_cast<size_t>(c.nPatch) * c.primsPerPatch);
        for (contactPairs_t p = 0; p < c.nPatch; ++p) {
            for (contactPairs_t k = 0; k < c.primsPerPatch; ++k) {
                const float a = 0.01f * static_cast<float>(k % 17);
                prims.push_back(
                    {p, normalizeHost(make_float3(a, -a, 1.0f)), make_float3(0.01f * k, 0.0f, 0.0f), 1e-3 + 1e-6 * k, 1e-4});
            }
        }
        GpuPatchFixture fix(prims, 0, 0, c.nPatch);
        size_t cubHostBytes = 0, cubDevBytes = 0;
        DEMSolverScratchData scratchCub(&cubHostBytes, &cubDevBytes);

        // Warmup
        for (int i = 0; i < 5; ++i) {
            fix.runLegacyCub(scratchCub);
            fix.runFused(c.primsPerPatch, false, 64);
        }
        DEME_GPU_CALL(cudaStreamSynchronize(fix.stream));

        cudaEvent_t e0, e1;
        DEME_GPU_CALL(cudaEventCreate(&e0));
        DEME_GPU_CALL(cudaEventCreate(&e1));

        DEME_GPU_CALL(cudaEventRecord(e0, fix.stream));
        for (int i = 0; i < c.iters; ++i) {
            fix.runLegacyCub(scratchCub);
        }
        DEME_GPU_CALL(cudaEventRecord(e1, fix.stream));
        DEME_GPU_CALL(cudaEventSynchronize(e1));
        float cubMs = 0.f;
        DEME_GPU_CALL(cudaEventElapsedTime(&cubMs, e0, e1));
        cubMs /= c.iters;

        DEME_GPU_CALL(cudaEventRecord(e0, fix.stream));
        for (int i = 0; i < c.iters; ++i) {
            fix.runFused(c.primsPerPatch, false, 64);
        }
        DEME_GPU_CALL(cudaEventRecord(e1, fix.stream));
        DEME_GPU_CALL(cudaEventSynchronize(e1));
        float optAMs = 0.f;
        DEME_GPU_CALL(cudaEventElapsedTime(&optAMs, e0, e1));
        optAMs /= c.iters;

        DEME_GPU_CALL(cudaEventDestroy(e0));
        DEME_GPU_CALL(cudaEventDestroy(e1));

        // Peak scratch bytes:
        // Legacy CUB scratch allocated in scratchCub (temp vectors + CUB temp storage) + 3 output arrays:
        const size_t nPrim = static_cast<size_t>(c.nPatch) * c.primsPerPatch;
        const size_t outBytes = static_cast<size_t>(c.nPatch) * (sizeof(double) + sizeof(float3) + sizeof(double3));
        const size_t cubScratchBytes = cubDevBytes + outBytes;
        const size_t optAScratchBytes = outBytes + (static_cast<size_t>(c.nPatch) + 1) * sizeof(contactPairs_t);

        auto fmtBytes = [](size_t b) {
            std::ostringstream oss;
            if (b >= 1024 * 1024) {
                oss << std::fixed << std::setprecision(2) << (b / (1024.0 * 1024.0)) << " MB";
            } else {
                oss << std::fixed << std::setprecision(1) << (b / 1024.0) << " KB";
            }
            return oss.str();
        };

        std::cout << std::left << std::setw(26) << c.name << std::right << std::setw(10) << c.nPatch << std::setw(10)
                  << nPrim << std::fixed << std::setprecision(4) << std::setw(12) << cubMs << std::setw(12) << optAMs
                  << std::setprecision(2) << std::setw(9) << (cubMs / optAMs) << "x" << std::setw(14)
                  << fmtBytes(cubScratchBytes) << std::setw(14) << fmtBytes(optAScratchBytes) << std::endl;
    }
}

void writeBoxMeshObj(const std::filesystem::path& path, double hx, double hy, double hz, int nx = 4, int ny = 4) {
    // Open-top rectangular bin with subdivided floor at z = -hz and 4 side walls.
    std::ofstream out(path);
    // Floor grid (nx+1)*(ny+1)
    for (int iy = 0; iy <= ny; ++iy) {
        const double y = -hy + (2.0 * hy * iy) / ny;
        for (int ix = 0; ix <= nx; ++ix) {
            const double x = -hx + (2.0 * hx * ix) / nx;
            out << "v " << x << " " << y << " " << -hz << "\n";
        }
    }
    const int base = (nx + 1) * (ny + 1);
    // 4 top corners
    out << "v " << -hx << " " << -hy << " " << hz << "\n";
    out << "v " << hx << " " << -hy << " " << hz << "\n";
    out << "v " << hx << " " << hy << " " << hz << "\n";
    out << "v " << -hx << " " << hy << " " << hz << "\n";
    // 4 bottom corners for walls
    out << "v " << -hx << " " << -hy << " " << -hz << "\n";
    out << "v " << hx << " " << -hy << " " << -hz << "\n";
    out << "v " << hx << " " << hy << " " << -hz << "\n";
    out << "v " << -hx << " " << hy << " " << -hz << "\n";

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
    const int t0 = base + 1, t1 = base + 2, t2 = base + 3, t3 = base + 4;
    const int b0 = base + 5, b1 = base + 6, b2 = base + 7, b3 = base + 8;
    // Inward-facing side walls
    out << "f " << b0 << " " << t0 << " " << t1 << "\n" << "f " << b0 << " " << t1 << " " << b1 << "\n";
    out << "f " << b1 << " " << t1 << " " << t2 << "\n" << "f " << b1 << " " << t2 << " " << b2 << "\n";
    out << "f " << b2 << " " << t2 << " " << t3 << "\n" << "f " << b2 << " " << t3 << " " << b3 << "\n";
    out << "f " << b3 << " " << t3 << " " << t0 << "\n" << "f " << b3 << " " << t0 << " " << b0 << "\n";
}

void writeCylinderMeshObj(const std::filesystem::path& path, double radius, double length, int n_sides) {
    std::ofstream out(path);
    const double half_l = 0.5 * length;
    // Bottom center (1), top center (2)
    out << "v 0 0 " << -half_l << "\n";
    out << "v 0 0 " << half_l << "\n";
    // Bottom ring (3 .. 3+n-1), top ring (3+n .. 3+2n-1)
    for (int i = 0; i < n_sides; ++i) {
        const double ang = (2.0 * M_PI * i) / n_sides;
        out << "v " << radius * std::cos(ang) << " " << radius * std::sin(ang) << " " << -half_l << "\n";
    }
    for (int i = 0; i < n_sides; ++i) {
        const double ang = (2.0 * M_PI * i) / n_sides;
        out << "v " << radius * std::cos(ang) << " " << radius * std::sin(ang) << " " << half_l << "\n";
    }
    for (int i = 0; i < n_sides; ++i) {
        const int next = (i + 1) % n_sides;
        const int b0 = 3 + i, b1 = 3 + next;
        const int t0 = 3 + n_sides + i, t1 = 3 + n_sides + next;
        out << "f 1 " << b1 << " " << b0 << "\n";
        out << "f 2 " << t0 << " " << t1 << "\n";
        out << "f " << b0 << " " << b1 << " " << t1 << "\n";
        out << "f " << b0 << " " << t1 << " " << t0 << "\n";
    }
}

void runE2EScene(const std::string& scene, bool sync_mode) {
    const char* legEnv = std::getenv("DEME_LEGACY_PATCH_AGG");
    const std::string impl = (legEnv && legEnv[0] == '1' && legEnv[1] == '\0') ? "LEGACY_CUB" : "OPTION_A";
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "deme_ab_bench";
    std::filesystem::create_directories(tmp_dir);

    std::cout << "\n=== E2E Benchmark: scene=" << scene << " impl=" << impl
              << " mode=" << (sync_mode ? "SYNC" : "ASYNC") << " ===" << std::endl;

    if (scene == "small_hopper" || scene == "clump_50k") {
        const bool large = (scene == "clump_50k");
        const std::filesystem::path box_path = tmp_dir / "meshed_bin.obj";
        const double hx = large ? 0.18 : 0.05;
        const double hy = large ? 0.18 : 0.05;
        const double hz = large ? 0.18 : 0.06;
        writeBoxMeshObj(box_path, hx, hy, hz, 8, 8);

        DEMSolver solver(1);
        solver.SetVerbosity("ERROR");
        solver.InstructBoxDomainDimension(1.0f, 1.0f, 1.0f);
        solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, -9.81f));
        solver.SetNoForceRecord();
        solver.SetGPUTimersEnabled(true);
        solver.SetFamilyFixed(10);

        auto mat_g = solver.LoadMaterial({{"E", 5e6f}, {"nu", 0.3f}, {"CoR", 0.35f}, {"mu", 0.4f}, {"Crr", 0.02f}});
        auto mat_w = solver.LoadMaterial({{"E", 5e7f}, {"nu", 0.3f}, {"CoR", 0.35f}, {"mu", 0.25f}, {"Crr", 0.02f}});

        auto bin = solver.AddWavefrontMeshObject(box_path.string(), mat_w);
        bin->SplitIntoConvexPatches(15.0f);
        bin->SetFamily(10);
        bin->SetContactRadius(0.f);
        bin->SetMass(10.f);
        bin->SetMOI(make_float3(10.f, 10.f, 10.f));

        const float r = large ? 0.0020f : 0.0028f;
        const std::vector<float> radii = {r, r, r};
        const std::vector<float3> offsets = {make_float3(-r, 0.f, 0.f), make_float3(0.f, 0.f, 0.f),
                                             make_float3(r, 0.f, 0.f)};
        auto clump = solver.LoadClumpType(1e-4f, make_float3(1e-9f, 2e-9f, 2e-9f), radii, offsets, mat_g);

        std::vector<float3> pts;
        const float dx = 4.2f * r, dy = 2.4f * r, dz = 2.4f * r;
        const size_t target = large ? 50000 : 320;
        for (float z = static_cast<float>(-hz) + 2.f * r; z < static_cast<float>(hz) - 2.f * r && pts.size() < target;
             z += dz) {
            for (float y = static_cast<float>(-hy) + 2.f * r;
                 y < static_cast<float>(hy) - 2.f * r && pts.size() < target; y += dy) {
                for (float x = static_cast<float>(-hx) + 2.5f * r;
                     x < static_cast<float>(hx) - 2.5f * r && pts.size() < target; x += dx) {
                    pts.push_back(make_float3(x, y, z));
                }
            }
        }
        auto batch = solver.AddClumps(clump, pts);
        batch->SetFamily(1);

        const float dt = 1e-5f;
        solver.SetTimeStepSize(dt);
        if (sync_mode) {
            solver.SetSynchronizedMode();
        } else {
            solver.SetCDUpdateFreq(10);
            solver.DisableAdaptiveUpdateFreq();
        }
        solver.Initialize();

        // Warmup & settle so clumps contact the meshed floor/walls
        solver.DoDynamicsThenSync(large ? 0.005f : 0.015f);
        solver.ClearTimingStats();

        const int steps = large ? 1000 : 5000;
        auto t0 = std::chrono::steady_clock::now();
        solver.DoDynamicsThenSync(steps * dt);
        auto t1 = std::chrono::steady_clock::now();
        const double wall_s = std::chrono::duration<double>(t1 - t0).count();

        std::cout << "RESULT scene=" << scene << " impl=" << impl << " clumps=" << pts.size() << " steps=" << steps
                  << " wall_s=" << std::fixed << std::setprecision(4) << wall_s
                  << " ms_per_step=" << (1000.0 * wall_s / steps)
                  << " num_patch_contacts=" << solver.GetNumContacts() << std::endl;
        solver.ShowTimingStats();
        solver.ShowMemStats();
    } else if (scene == "drum_2k" || scene == "drum_10k") {
        const bool large = (scene == "drum_10k");
        const size_t target_cubes = large ? 10000 : 2000;
        const float cube_size = large ? 0.0045f : 0.006f;
        const float density = 2600.f;
        const float mass = density * cube_size * cube_size * cube_size;
        const float moi = mass * cube_size * cube_size / 6.f;

        DEMSolver solver(1);
        solver.SetVerbosity("ERROR");
        solver.SetMeshUniversalContact(true);
        solver.SetMeshParticlesLowPoly(true);
        solver.SetSimplePatchCombination(true);
        solver.SetNoForceRecord();
        solver.SetGPUTimersEnabled(true);
        solver.InstructBoxDomainDimension(0.6f, 0.6f, 0.6f);
        solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, -9.81f));

        auto mat_cube = solver.LoadMaterial({{"E", 1e6f}, {"nu", 0.3f}, {"CoR", 0.5f}, {"mu", 0.5f}, {"Crr", 0.0f}});
        auto mat_drum = solver.LoadMaterial({{"E", 2e6f}, {"nu", 0.3f}, {"CoR", 0.5f}, {"mu", 0.5f}, {"Crr", 0.0f}});

        auto cube_tpl = solver.LoadMeshType((GET_DATA_PATH() / "mesh/cube.obj").string(), mat_cube, true, false);
        cube_tpl->Scale(cube_size);
        cube_tpl->SetConvex(true);
        cube_tpl->SetNeverWinner(true);

        const float cyl_r = large ? 0.14f : 0.085f;
        const float cyl_h = large ? 0.24f : 0.18f;
        auto drum = solver.AddExternalObject();
        drum->AddCylinder(make_float3(0), make_float3(0, 0, 1), cyl_r, mat_drum, ENTITY_NORMAL_INWARD);
        drum->SetFamily(100);
        solver.SetFamilyPrescribedAngVel(100, "0", "0", "6.28318");

        auto lids = solver.AddExternalObject();
        lids->AddPlane(make_float3(0, 0, -0.5f * cyl_h), make_float3(0, 0, 1), mat_drum);
        lids->AddPlane(make_float3(0, 0, 0.5f * cyl_h), make_float3(0, 0, -1), mat_drum);
        lids->SetFamily(101);
        solver.SetFamilyFixed(101);

        std::vector<float3> pts;
        const float spacing = 1.18f * cube_size;
        const float r_lim = cyl_r - cube_size;
        for (float z = -0.5f * cyl_h + cube_size; z < 0.5f * cyl_h - cube_size && pts.size() < target_cubes;
             z += spacing) {
            for (float y = -r_lim; y <= r_lim && pts.size() < target_cubes; y += spacing) {
                for (float x = -r_lim; x <= r_lim && pts.size() < target_cubes; x += spacing) {
                    if (x * x + y * y < r_lim * r_lim) {
                        pts.push_back(make_float3(x, y, z));
                    }
                }
            }
        }
        for (const auto& p : pts) {
            auto c = solver.AddMeshFromTemplate(cube_tpl, p);
            c->SetFamily(1);
            c->SetMass(mass);
            c->SetMOI(make_float3(moi, moi, moi));
            c->SetInitQuat(make_float4(0.f, 0.f, 0.f, 1.f));
        }

        const float dt = 5e-6f;
        solver.SetTimeStepSize(dt);
        solver.SetExpandSafetyType("auto");
        solver.SetExpandSafetyAdder(6.28318f * cyl_r);
        if (sync_mode) {
            solver.SetSynchronizedMode();
        } else {
            solver.SetCDUpdateFreq(8);
            solver.DisableAdaptiveUpdateFreq();
        }
        solver.Initialize();

        // Settle cubes into dense mesh-mesh contact
        solver.DoDynamicsThenSync(0.05f);
        solver.ClearTimingStats();

        const int steps = large ? 1500 : 3000;
        auto t0 = std::chrono::steady_clock::now();
        solver.DoDynamicsThenSync(steps * dt);
        auto t1 = std::chrono::steady_clock::now();
        const double wall_s = std::chrono::duration<double>(t1 - t0).count();

        std::cout << "RESULT scene=" << scene << " impl=" << impl << " cubes=" << pts.size()
                  << " triangles=" << (pts.size() * 12) << " steps=" << steps << " wall_s=" << std::fixed
                  << std::setprecision(4) << wall_s << " ms_per_step=" << (1000.0 * wall_s / steps)
                  << " num_patch_contacts=" << solver.GetNumContacts() << std::endl;
        solver.ShowTimingStats();
        solver.ShowMemStats();
    } else if (scene == "hopper_cyl_full") {
        // Full-scale DEMdemo_HopperSphereMeshedCylinder workload: 5,250 128-tri cylinders + 3,500 spheres = 672k tris!
        const std::filesystem::path cyl_path = tmp_dir / "cyl_32sides.obj";
        const std::filesystem::path box_path = tmp_dir / "cyl_bin.obj";
        const double r_cyl = 0.002, l_cyl = 0.008;
        writeCylinderMeshObj(cyl_path, r_cyl, l_cyl, 32);
        writeBoxMeshObj(box_path, 0.08, 0.08, 0.14, 4, 4);

        DEMSolver solver(1);
        solver.SetVerbosity("ERROR");
        solver.SetNoForceRecord();
        solver.SetMeshUniversalContact(true);
        solver.SetMeshParticlesLowPoly(true);
        solver.SetSimplePatchCombination(true);
        solver.SetGPUTimersEnabled(true);
        solver.InstructBoxDomainDimension(0.6f, 0.6f, 0.6f);
        solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, -9.81f));
        solver.SetFamilyFixed(10);

        auto mat = solver.LoadMaterial({{"E", 1e6f}, {"nu", 0.3f}, {"CoR", 0.3f}, {"mu", 0.3f}, {"Crr", 0.0f}});

        auto bin = solver.AddWavefrontMeshObject(box_path.string(), mat);
        bin->SplitIntoConvexPatches(15.0f);
        bin->SetFamily(10);
        bin->SetContactRadius(0.f);
        bin->SetMass(10.f);
        bin->SetMOI(make_float3(10.f, 10.f, 10.f));

        auto cyl_tpl = solver.LoadMeshType(cyl_path.string(), mat, true, false);
        cyl_tpl->SetConvex(true);
        cyl_tpl->SetNeverWinner(true);

        const float cyl_mass = static_cast<float>(1128.0 * M_PI * r_cyl * r_cyl * l_cyl);
        const float i_xx = cyl_mass * static_cast<float>(3.0 * r_cyl * r_cyl + l_cyl * l_cyl) / 12.f;
        const float i_zz = 0.5f * cyl_mass * static_cast<float>(r_cyl * r_cyl);

        const float r_sph = 0.003f;
        const float sph_mass = static_cast<float>(1592.0 * (4.0 / 3.0) * M_PI * r_sph * r_sph * r_sph);
        const float sph_moi = 0.4f * sph_mass * r_sph * r_sph;
        auto sph_tpl = solver.LoadSphereType(sph_mass, r_sph, mat);

        std::vector<float3> cyl_pts, sph_pts;
        const float dx = 0.0092f, dy = 0.0092f, dz = 0.0095f;
        for (float z = -0.13f; z < 0.13f && (cyl_pts.size() < 5250 || sph_pts.size() < 3500); z += dz) {
            for (float y = -0.072f; y <= 0.072f; y += dy) {
                for (float x = -0.072f; x <= 0.072f; x += dx) {
                    if ((cyl_pts.size() + sph_pts.size()) % 5 < 3 && cyl_pts.size() < 5250) {
                        cyl_pts.push_back(make_float3(x, y, z));
                    } else if (sph_pts.size() < 3500) {
                        sph_pts.push_back(make_float3(x, y, z));
                    }
                }
            }
        }
        for (const auto& p : cyl_pts) {
            auto c = solver.AddMeshFromTemplate(cyl_tpl, p);
            c->SetFamily(1);
            c->SetMass(cyl_mass);
            c->SetMOI(make_float3(i_xx, i_xx, i_zz));
            c->SetInitQuat(make_float4(0.f, 0.f, 0.f, 1.f));
        }
        auto sph_batch = solver.AddClumps(sph_tpl, sph_pts);
        sph_batch->SetFamily(2);

        const float dt = 5e-6f;
        solver.SetTimeStepSize(dt);
        if (sync_mode) {
            solver.SetSynchronizedMode();
        } else {
            solver.SetCDUpdateFreq(3);
            solver.DisableAdaptiveUpdateFreq();
        }
        solver.Initialize();

        solver.DoDynamicsThenSync(0.015f);
        solver.ClearTimingStats();

        const int steps = 1000;
        auto t0 = std::chrono::steady_clock::now();
        solver.DoDynamicsThenSync(steps * dt);
        auto t1 = std::chrono::steady_clock::now();
        const double wall_s = std::chrono::duration<double>(t1 - t0).count();

        std::cout << "RESULT scene=" << scene << " impl=" << impl << " cyls=" << cyl_pts.size()
                  << " spheres=" << sph_pts.size() << " triangles=" << (cyl_pts.size() * 128) << " steps=" << steps
                  << " wall_s=" << std::fixed << std::setprecision(4) << wall_s
                  << " ms_per_step=" << (1000.0 * wall_s / steps)
                  << " num_patch_contacts=" << solver.GetNumContacts() << std::endl;
        solver.ShowTimingStats();
        solver.ShowMemStats();
    } else if (scene == "slab_2k_fanout") {
        // High fan-out stress test: 32x32 subdivided flat plate (2,048 coplanar top triangles in 1 convex patch!)
        // contacted by 16 sliding mesh cubes -> forces maxPrimsPerPatch > 64 (1-block-per-patch kernel end-to-end!).
        const std::filesystem::path slab_path = tmp_dir / "slab_32x32.obj";
        {
            std::ofstream out(slab_path);
            const int nx = 32, ny = 32;
            const double hx = 0.25, hy = 0.25, thick = 0.02;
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

        DEMSolver solver(1);
        solver.SetVerbosity("ERROR");
        solver.SetMeshUniversalContact(true);
        solver.SetSynchronizedMode();
        solver.SetNoForceRecord();
        solver.SetGPUTimersEnabled(true);
        solver.InstructBoxDomainDimension(2.0f, 2.0f, 2.0f);
        solver.SetGravitationalAcceleration(make_float3(0.f, 0.f, -9.81f));
        solver.SetFamilyFixed(10);
        solver.SetErrorOutAvgContacts(10000);

        auto mat = solver.LoadMaterial({{"E", 5e7f}, {"nu", 0.3f}, {"CoR", 0.35f}, {"mu", 0.30f}, {"Crr", 0.0f}});
        auto slab = solver.AddWavefrontMeshObject(slab_path.string(), mat);
        slab->SplitIntoConvexPatches(15.0f);
        slab->SetFamily(10);
        slab->SetContactRadius(0.f);
        slab->SetMass(100.f);
        slab->SetMOI(make_float3(100.f, 100.f, 100.f));

        // Large 0.36m x 0.36m flat block covering > 500 top triangles in a single patch pair!
        const float side = 0.36f;
        const float mass = 2500.f * side * side * 0.04f;
        auto block = solver.AddWavefrontMeshObject((GET_DATA_PATH() / "mesh/cube.obj").string(), mat);
        block->Scale(make_float3(side, side, 0.04f));
        block->SplitIntoConvexPatches(15.0f);
        block->SetMass(mass);
        block->SetMOI(make_float3(mass * 0.01f, mass * 0.01f, mass * 0.02f));
        block->SetInitPos(make_float3(0.f, 0.f, 0.02f - 1e-4f));
        block->SetFamily(1);
        auto tr = solver.Track(block);

        const float dt = 1e-5f;
        solver.SetTimeStepSize(dt);
        solver.Initialize();
        solver.SetTriTriPenetration(0.01f);
        tr->SetVel(make_float3(0.2f, 0.f, 0.f));

        solver.DoDynamicsThenSync(0.002f);
        solver.ClearTimingStats();

        const int steps = 2000;
        auto t0 = std::chrono::steady_clock::now();
        solver.DoDynamicsThenSync(steps * dt);
        auto t1 = std::chrono::steady_clock::now();
        const double wall_s = std::chrono::duration<double>(t1 - t0).count();

        const float3 pos = tr->Pos();
        const float3 vel = tr->Vel();
        std::cout << "RESULT scene=" << scene << " impl=" << impl << " steps=" << steps << " wall_s=" << std::fixed
                  << std::setprecision(4) << wall_s << " ms_per_step=" << (1000.0 * wall_s / steps)
                  << " pos=(" << std::setprecision(9) << pos.x << "," << pos.z << ") vx=" << vel.x
                  << " num_patch_contacts=" << solver.GetNumContacts() << std::endl;
        solver.ShowTimingStats();
        solver.ShowMemStats();
    } else {
        throw std::runtime_error("Unknown scene: " + scene);
    }

    std::filesystem::remove_all(tmp_dir);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            runAllOracleTests();
            std::cout << "PASS: DEMTest_PatchAggregationAB" << std::endl;
            return 0;
        }
        const std::string arg1 = argv[1];
        if (arg1 == "--microbench") {
            runMicrobenchmarks();
            return 0;
        }
        if (arg1 == "--e2e" && (argc == 3 || (argc == 4 && std::string(argv[3]) == "--sync"))) {
            runE2EScene(argv[2], argc == 4);
            return 0;
        }
        std::cerr << "Usage: DEMTest_PatchAggregationAB [--microbench | --e2e <scene> [--sync]]\n";
        return 2;
    } catch (const std::exception& err) {
        std::cerr << "FAIL: " << err.what() << std::endl;
        return 1;
    }
}
