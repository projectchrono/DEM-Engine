//  Copyright (c) 2021, SBEL GPU Development Team
//  Copyright (c) 2021, University of Wisconsin - Madison
//
//	SPDX-License-Identifier: BSD-3-Clause

#include <algorithms/DEMStaticDeviceSubroutines.h>
#include <algorithms/DEMStaticDeviceUtilities.cuh>

#include <kernel/DEMHelperKernels.cuh>

namespace deme {

__global__ void getContactForcesConcerningOwners_impl(float3* d_points,
                                                      float3* d_forces,
                                                      float3* d_torques,
                                                      unsigned long long* d_numUsefulCnt,
                                                      bodyID_t* d_ownerIDs,
                                                      size_t IDListSize,
                                                      DEMSimParams* simParams,
                                                      DEMDataDT* granData,
                                                      size_t numCnt,
                                                      bool need_torque,
                                                      bool torque_in_local) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numCnt) {
        const bool patch_space = (granData->contactTypePatch && granData->idPatchA && granData->idPatchB);
        if (!patch_space) {
            // Patch and primitive contact arrays do not share the same index space. This kernel is intentionally
            // patch-contact-only; primitive contact queries need a separate launch.
            return;
        }
        contact_t typeContact = granData->contactTypePatch[i];
        if (typeContact == NOT_A_CONTACT) {
            return;
        }
        bodyID_t geoA = granData->idPatchA[i];
        bodyID_t geoB = granData->idPatchB[i];
        bodyID_t ownerA = DEME_GET_PATCH_OWNER_ID(geoA, decodeTypeA(typeContact));
        bodyID_t ownerB = DEME_GET_PATCH_OWNER_ID(geoB, decodeTypeB(typeContact));
        bool AorB;  // true for A, false for B
        if (cuda_binary_search<bodyID_t, ssize_t>(d_ownerIDs, ownerA, 0, IDListSize - 1)) {
            AorB = true;
        } else if (cuda_binary_search<bodyID_t, ssize_t>(d_ownerIDs, ownerB, 0, IDListSize - 1)) {
            AorB = false;
        } else {
            return;
        }

        float3 force = AorB ? granData->contactForcesA[i] : granData->contactForcesB[i];
        float3 direct_torque = make_float3(0);
        if (need_torque) {
            direct_torque = AorB ? granData->contactTorquesA[i] : granData->contactTorquesB[i];
        }
        if (length(force) < DEME_TINY_FLOAT && length(direct_torque) < DEME_TINY_FLOAT) {
            return;
        }

        // It's a contact we need to output...
        unsigned long long writeIndex = atomicAdd(d_numUsefulCnt, 1);
        float3 cntPnt;
        double3 CoM;
        float4 oriQ;
        bodyID_t ownerID;
        if (AorB) {
            cntPnt = granData->contactPointGeometryA[i];
            ownerID = ownerA;
        } else {
            cntPnt = granData->contactPointGeometryB[i];
            ownerID = ownerB;
        }
        oriQ.w = granData->oriQw[ownerID];
        oriQ.x = granData->oriQx[ownerID];
        oriQ.y = granData->oriQy[ownerID];
        oriQ.z = granData->oriQz[ownerID];
        voxelID_t voxel = granData->voxelID[ownerID];
        subVoxelPos_t subVoxX = granData->locX[ownerID];
        subVoxelPos_t subVoxY = granData->locY[ownerID];
        subVoxelPos_t subVoxZ = granData->locZ[ownerID];
        voxelIDToPosition<double, voxelID_t, subVoxelPos_t>(CoM.x, CoM.y, CoM.z, voxel, subVoxX, subVoxY, subVoxZ,
                                                            simParams->nvXp2, simParams->nvYp2, simParams->voxelSize,
                                                            simParams->l);
        CoM.x += simParams->LBFX;
        CoM.y += simParams->LBFY;
        CoM.z += simParams->LBFZ;
        if (need_torque) {
            // Report the direct extra torque; callers reconstruct the force moment from point and force.
            float3 torque = direct_torque;
            if (torque_in_local) {
                applyOriQToVector3(torque, make_float4(-oriQ.x, -oriQ.y, -oriQ.z, oriQ.w));
            }
            d_torques[writeIndex] = torque;
        }
        applyFrameTransformLocalToGlobal<float3, double3, float4>(cntPnt, CoM, oriQ);
        d_points[writeIndex] = cntPnt;
        d_forces[writeIndex] = force;
    }
}

void getContactForcesConcerningOwners(float3* d_points,
                                      float3* d_forces,
                                      float3* d_torques,
                                      size_t* d_numUsefulCnt,
                                      bodyID_t* d_ownerIDs,
                                      size_t IDListSize,
                                      DEMSimParams* simParams,
                                      DEMDataDT* granData,
                                      size_t numCnt,
                                      bool need_torque,
                                      bool torque_in_local,
                                      cudaStream_t& this_stream) {
    size_t blocks_needed = (numCnt + DEME_MAX_THREADS_PER_BLOCK - 1) / DEME_MAX_THREADS_PER_BLOCK;
    getContactForcesConcerningOwners_impl<<<blocks_needed, DEME_MAX_THREADS_PER_BLOCK, 0, this_stream>>>(
        d_points, d_forces, d_torques, reinterpret_cast<unsigned long long*>(d_numUsefulCnt), d_ownerIDs, IDListSize,
        simParams, granData, numCnt, need_torque, torque_in_local);
    DEME_GPU_DEBUG_SYNC(this_stream);
}

////////////////////////////////////////////////////////////////////////////////
// Patch-based fused CSR contact aggregation for mesh contact correction
////////////////////////////////////////////////////////////////////////////////

__global__ void buildPatchPrimOffsetsAndMetadata_impl(const contactPairs_t* geomToPatchMap,
                                                      const contact_t* contactTypePrimitive,
                                                      const contactPairs_t* typeStartOffsetsPrimitive,
                                                      size_t numExistingTypes,
                                                      contactPairs_t nPrim,
                                                      contactPairs_t nPatch,
                                                      contactPairs_t blockKernelThreshold,
                                                      contactPairs_t* patchPrimOffsets,
                                                      contactPairs_t* unpackMetaOut) {
    const contactPairs_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nPrim) {
        const contactPairs_t p = geomToPatchMap[i];
        if (i == 0 || geomToPatchMap[i - 1] != p) {
            patchPrimOffsets[p] = i;
            // Patch p owns strictly more than blockKernelThreshold primitives iff index (i + blockKernelThreshold)
            // is in bounds and still maps to p (geomToPatchMap is non-decreasing and dense).
            if (nPrim - i > blockKernelThreshold && geomToPatchMap[i + blockKernelThreshold] == p) {
                const int slot = meshContactSlot(contactTypePrimitive[i]);
                if (slot >= 0) {
                    atomicExch(&unpackMetaOut[slot], 1u);
                }
            }
        }
        if (i + 1 == nPrim) {
            patchPrimOffsets[nPatch] = nPrim;
        }
    }
    // Both kT grouping routes number patches densely in contact-type order, so the first primitive of each active
    // type maps directly to that type's starting patch offset.
    if (i < numExistingTypes) {
        unpackMetaOut[NUM_MESH_CONTACT_TYPES + i] = geomToPatchMap[typeStartOffsetsPrimitive[i]];
    }
}

void buildPatchPrimOffsetsAndMetadata(const contactPairs_t* geomToPatchMap,
                                      const contact_t* contactTypePrimitive,
                                      const contactPairs_t* typeStartOffsetsPrimitive,
                                      size_t numExistingTypes,
                                      contactPairs_t nPrim,
                                      contactPairs_t nPatch,
                                      contactPairs_t* patchPrimOffsets,
                                      contactPairs_t* unpackMetaOut,
                                      cudaStream_t& this_stream,
                                      contactPairs_t blockKernelThreshold) {
    DEME_GPU_CALL_ASYNC(
        cudaMemsetAsync(unpackMetaOut, 0, NUM_MESH_CONTACT_TYPES * sizeof(contactPairs_t), this_stream), this_stream);
    if (nPrim == 0 || nPatch == 0) {
        return;
    }
    const size_t blocks_needed = (nPrim + DEME_MAX_THREADS_PER_BLOCK - 1) / DEME_MAX_THREADS_PER_BLOCK;
    buildPatchPrimOffsetsAndMetadata_impl<<<blocks_needed, DEME_MAX_THREADS_PER_BLOCK, 0, this_stream>>>(
        geomToPatchMap, contactTypePrimitive, typeStartOffsetsPrimitive, numExistingTypes, nPrim, nPatch,
        blockKernelThreshold, patchPrimOffsets, unpackMetaOut);
    DEME_GPU_DEBUG_SYNC(this_stream);
}

// Fallback index of a vote that has not seen any primitive yet.
constexpr contactPairs_t NO_PRIMITIVE = NULL_MAPPING_PARTNER;

// Pass 1 (voting) result for some or all primitives of a patch. Like PatchTotals, it has no member initializers because
// __shared__ variables do not allow them.
struct PatchVote {
    double3 weightedNormal;  // Sum of area-weighted primitive normals
    double weightMag;        // Sum of the magnitudes of those weighted normals
    double bestPen;          // Penetration of the zero-area fallback primitive
    contactPairs_t bestIdx;  // Index of the zero-area fallback primitive, or NO_PRIMITIVE
};

// Pass 2 (projection onto the voted normal) result for some or all primitives of a patch.
struct PatchTotals {
    double area;         // Sum of projected areas
    double maxPen;       // Largest projected penetration
    double weight;       // Sum of primitive weights (projected area * projected penetration)
    double3 weightedCP;  // Sum of primitive contact points scaled by their weights
};

// Strict total order for zero-area fallback primitive selection:
//   1. Prefer negative penetrations over non-negative penetrations.
//   2. Among negative penetrations, prefer the largest (closest to 0).
//   3. Among non-negative penetrations, prefer the smallest.
//   4. Break exact ties deterministically by smaller primitive contact index.
// Every candidate is better than NO_PRIMITIVE.
__device__ __forceinline__ bool isBetterMaxNegative(double candPen,
                                                    contactPairs_t candIdx,
                                                    double bestPen,
                                                    contactPairs_t bestIdx) {
    if (bestIdx == NO_PRIMITIVE) {
        return true;
    }
    if (candPen < 0.0 && bestPen < 0.0) {
        return (candPen > bestPen) || (candPen == bestPen && candIdx < bestIdx);
    }
    if (candPen < 0.0) {
        return true;
    }
    if (bestPen < 0.0) {
        return false;
    }
    return (candPen < bestPen) || (candPen == bestPen && candIdx < bestIdx);
}

// Pass 1 over primitives first, first + stride, ... below end: accumulate area-weighted normals in double3 together
// with total weight magnitude so near-cancellation detection is scale-relative and invariant to reduction order, and
// pick the zero-area fallback primitive.
__device__ __forceinline__ PatchVote votePrimitives(const DEMDataDT* granData,
                                                    contactPairs_t first,
                                                    contactPairs_t end,
                                                    contactPairs_t stride) {
    PatchVote vote = {make_double3(0.0, 0.0, 0.0), 0.0, 0.0, NO_PRIMITIVE};
    for (contactPairs_t id = first; id < end; id += stride) {
        const float3 normal = granData->contactForcesA[id];
        const double area = float3StorageToDouble(granData->contactPointGeometryB[id]);
        const double pen = float3StorageToDouble(granData->contactPointGeometryA[id]);

        const double3 wn = to_double3(normal) * area;
        vote.weightedNormal += wn;
        vote.weightMag += length(wn);

        if (isBetterMaxNegative(pen, id, vote.bestPen, vote.bestIdx)) {
            vote.bestPen = pen;
            vote.bestIdx = id;
        }
    }
    return vote;
}

// Normalize the vote of a whole patch. Returns false, with a zero normal, if the primitive normals cancel out.
__device__ __forceinline__ bool getVotedNormal(const PatchVote& vote, contactPairs_t nPrims, float3& votedNormal) {
    constexpr double PATCH_VOTE_CANCEL_REL_TOL = 1e-12;
    constexpr double PATCH_VOTE_DBL_EPS = 2.220446049250313e-16;
    const double len = length(vote.weightedNormal);
    const double cancelTol =
        (PATCH_VOTE_CANCEL_REL_TOL + 4.0 * PATCH_VOTE_DBL_EPS * static_cast<double>(nPrims)) * vote.weightMag;
    const bool hasVotedNormal = (len > cancelTol);
    votedNormal = make_float3(0.0f, 0.0f, 0.0f);
    if (hasVotedNormal) {
        votedNormal = to_float3(vote.weightedNormal * (1.0 / len));
    }
    return hasVotedNormal;
}

// Pass 2 over the same primitives as pass 1: project primitive quantities onto the voted normal and accumulate patch
// totals. Without a voted normal all totals are zero. Primitive weights are written only if primitiveWeightsOut is set.
__device__ __forceinline__ PatchTotals projectPrimitives(const DEMDataDT* granData,
                                                         contactPairs_t first,
                                                         contactPairs_t end,
                                                         contactPairs_t stride,
                                                         bool hasVotedNormal,
                                                         float3 votedNormal,
                                                         contactPairs_t startOffsetPrimitive,
                                                         double* primitiveWeightsOut) {
    // Local copies keep the weight writes below from forcing a reload of these pointers for every primitive.
    const float3* primNormals = granData->contactForcesA;
    const float3* primContactPoints = granData->contactForcesB;
    const float3* primPenetrations = granData->contactPointGeometryA;
    const float3* primAreas = granData->contactPointGeometryB;

    PatchTotals totals = {0.0, 0.0, 0.0, make_double3(0.0, 0.0, 0.0)};
    if (hasVotedNormal) {
        for (contactPairs_t id = first; id < end; id += stride) {
            const double area = float3StorageToDouble(primAreas[id]);
            double pen = float3StorageToDouble(primPenetrations[id]);
            if (pen <= 0.0) {
                pen = 0.0;
            }
            const float3 normal = primNormals[id];
            const double3 cp = to_double3(primContactPoints[id]);
            const float dp = dot(normal, votedNormal);

            double projArea = area * static_cast<double>(dp);
            double projPen = pen * static_cast<double>(dp);
            if (projArea <= 0.0) {
                projArea = 0.0;
            }
            if (projPen <= 0.0) {
                projPen = 0.0;
            }
            const double w = projArea * projPen;

            if (primitiveWeightsOut != nullptr) {
                primitiveWeightsOut[id - startOffsetPrimitive] = w;
            }

            totals.area += projArea;
            if (projPen > totals.maxPen) {
                totals.maxPen = projPen;
            }
            totals.weight += w;
            totals.weightedCP += cp * w;
        }
    } else if (primitiveWeightsOut != nullptr) {
        for (contactPairs_t id = first; id < end; id += stride) {
            primitiveWeightsOut[id - startOffsetPrimitive] = 0.0;
        }
    }
    return totals;
}

// Write a patch's final quantities: its totals if it has projected area, otherwise its zero-area fallback primitive.
__device__ __forceinline__ void writePatchResult(const DEMDataDT* granData,
                                                 contactPairs_t localPatchIdx,
                                                 const PatchVote& vote,
                                                 const PatchTotals& totals,
                                                 float3 votedNormal,
                                                 double* finalAreas,
                                                 float3* finalNormals,
                                                 double* finalPenetrations,
                                                 double3* finalContactPoints,
                                                 double* patchWeightsOut) {
    if (patchWeightsOut != nullptr) {
        patchWeightsOut[localPatchIdx] = totals.weight;
    }

    if (totals.area > 0.0) {
        finalAreas[localPatchIdx] = totals.area;
        finalNormals[localPatchIdx] = votedNormal;
        finalPenetrations[localPatchIdx] = totals.maxPen;
        if (totals.weight > 0.0) {
            finalContactPoints[localPatchIdx] = totals.weightedCP * (1.0 / totals.weight);
        } else {
            finalContactPoints[localPatchIdx] = make_double3(0.0, 0.0, 0.0);
        }
    } else {
        finalAreas[localPatchIdx] = 0.0;
        finalNormals[localPatchIdx] = granData->contactForcesA[vote.bestIdx];
        finalPenetrations[localPatchIdx] = (vote.bestPen < 0.0) ? vote.bestPen : -DEME_HUGE_FLOAT;
        finalContactPoints[localPatchIdx] = to_double3(granData->contactForcesB[vote.bestIdx]);
    }
}

// Serial aggregation for a single patch [beg, end). Reused by both the 1-thread-per-patch kernel and
// short patches inside the 1-block-per-patch kernel so reduction order depends only on each patch's own size.
__device__ __forceinline__ void aggregatePatchSerial(const DEMDataDT* granData,
                                                     contactPairs_t localPatchIdx,
                                                     contactPairs_t beg,
                                                     contactPairs_t end,
                                                     contactPairs_t startOffsetPrimitive,
                                                     double* finalAreas,
                                                     float3* finalNormals,
                                                     double* finalPenetrations,
                                                     double3* finalContactPoints,
                                                     double* primitiveWeightsOut,
                                                     double* patchWeightsOut) {
    const PatchVote vote = votePrimitives(granData, beg, end, 1);
    float3 votedNormal;
    const bool hasVotedNormal = getVotedNormal(vote, end - beg, votedNormal);
    const PatchTotals totals = projectPrimitives(granData, beg, end, 1, hasVotedNormal, votedNormal,
                                                 startOffsetPrimitive, primitiveWeightsOut);
    writePatchResult(granData, localPatchIdx, vote, totals, votedNormal, finalAreas, finalNormals, finalPenetrations,
                     finalContactPoints, patchWeightsOut);
}

// One thread per patch, for batches whose patches are all at or below the serial threshold.
__global__ void aggregatePatchContactsThread_impl(DEMDataDT* granData,
                                                  const contactPairs_t* patchPrimOffsets,
                                                  contactPairs_t startOffsetPrimitive,
                                                  contactPairs_t startOffsetPatch,
                                                  contactPairs_t countPatch,
                                                  double* finalAreas,
                                                  float3* finalNormals,
                                                  double* finalPenetrations,
                                                  double3* finalContactPoints,
                                                  double* primitiveWeightsOut,
                                                  double* patchWeightsOut) {
    const contactPairs_t localPatchIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (localPatchIdx >= countPatch) {
        return;
    }

    const contactPairs_t patchIdx = startOffsetPatch + localPatchIdx;
    const contactPairs_t beg = patchPrimOffsets[patchIdx];
    const contactPairs_t end = patchPrimOffsets[patchIdx + 1];

    aggregatePatchSerial(granData, localPatchIdx, beg, end, startOffsetPrimitive, finalAreas, finalNormals,
                         finalPenetrations, finalContactPoints, primitiveWeightsOut, patchWeightsOut);
}

// Combine two partial results of the same patch.
__device__ __forceinline__ void mergeInto(PatchVote& into, const PatchVote& from) {
    into.weightedNormal += from.weightedNormal;
    into.weightMag += from.weightMag;
    if (from.bestIdx != NO_PRIMITIVE && isBetterMaxNegative(from.bestPen, from.bestIdx, into.bestPen, into.bestIdx)) {
        into.bestPen = from.bestPen;
        into.bestIdx = from.bestIdx;
    }
}
__device__ __forceinline__ void mergeInto(PatchTotals& into, const PatchTotals& from) {
    into.area += from.area;
    if (from.maxPen > into.maxPen) {
        into.maxPen = from.maxPen;
    }
    into.weight += from.weight;
    into.weightedCP += from.weightedCP;
}

// Tree-reduce the per-thread partial results in shared memory into element 0. All threads of the block must call this.
template <unsigned int BLOCK_THREADS, typename T>
__device__ __forceinline__ void reduceAcrossBlock(T* s_partial, unsigned int tid) {
    __syncthreads();
    for (unsigned int stride = BLOCK_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            mergeInto(s_partial[tid], s_partial[tid + stride]);
        }
        __syncthreads();
    }
}

// One block per patch, for batches containing at least one large patch (> serialFallbackThreshold).
// Short patches (end - beg <= serialFallbackThreshold) execute the exact serial path on thread 0 and return before
// either shared-memory tree reduction, preserving per-patch reduction-order invariance across batches.
template <unsigned int BLOCK_THREADS>
__global__ void aggregatePatchContactsBlock_impl(DEMDataDT* granData,
                                                 const contactPairs_t* patchPrimOffsets,
                                                 contactPairs_t startOffsetPrimitive,
                                                 contactPairs_t startOffsetPatch,
                                                 contactPairs_t serialFallbackThreshold,
                                                 double* finalAreas,
                                                 float3* finalNormals,
                                                 double* finalPenetrations,
                                                 double3* finalContactPoints,
                                                 double* primitiveWeightsOut,
                                                 double* patchWeightsOut) {
    const contactPairs_t localPatchIdx = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const contactPairs_t patchIdx = startOffsetPatch + localPatchIdx;
    const contactPairs_t beg = patchPrimOffsets[patchIdx];
    const contactPairs_t end = patchPrimOffsets[patchIdx + 1];

    if (end - beg <= serialFallbackThreshold) {
        if (tid == 0) {
            aggregatePatchSerial(granData, localPatchIdx, beg, end, startOffsetPrimitive, finalAreas, finalNormals,
                                 finalPenetrations, finalContactPoints, primitiveWeightsOut, patchWeightsOut);
        }
        return;
    }

    __shared__ PatchVote s_vote[BLOCK_THREADS];
    __shared__ PatchTotals s_totals[BLOCK_THREADS];

    s_vote[tid] = votePrimitives(granData, beg + tid, end, BLOCK_THREADS);
    reduceAcrossBlock<BLOCK_THREADS>(s_vote, tid);

    float3 votedNormal;
    const bool hasVotedNormal = getVotedNormal(s_vote[0], end - beg, votedNormal);
    s_totals[tid] = projectPrimitives(granData, beg + tid, end, BLOCK_THREADS, hasVotedNormal, votedNormal,
                                      startOffsetPrimitive, primitiveWeightsOut);
    reduceAcrossBlock<BLOCK_THREADS>(s_totals, tid);

    if (tid == 0) {
        writePatchResult(granData, localPatchIdx, s_vote[0], s_totals[0], votedNormal, finalAreas, finalNormals,
                         finalPenetrations, finalContactPoints, patchWeightsOut);
    }
}

void aggregatePatchContactsFused(DEMDataDT* granData,
                                 const contactPairs_t* patchPrimOffsets,
                                 contactPairs_t startOffsetPrimitive,
                                 contactPairs_t startOffsetPatch,
                                 contactPairs_t countPatch,
                                 bool hasLargePatch,
                                 double* finalAreas,
                                 float3* finalNormals,
                                 double* finalPenetrations,
                                 double3* finalContactPoints,
                                 double* primitiveWeightsOut,
                                 double* patchWeightsOut,
                                 cudaStream_t& this_stream,
                                 contactPairs_t serialFallbackThreshold) {
    if (countPatch == 0) {
        return;
    }
    if (!hasLargePatch) {
        constexpr unsigned int THREADS = 256;
        const size_t blocks_needed = (countPatch + THREADS - 1) / THREADS;
        aggregatePatchContactsThread_impl<<<blocks_needed, THREADS, 0, this_stream>>>(
            granData, patchPrimOffsets, startOffsetPrimitive, startOffsetPatch, countPatch, finalAreas, finalNormals,
            finalPenetrations, finalContactPoints, primitiveWeightsOut, patchWeightsOut);
    } else {
        constexpr unsigned int BLOCK_THREADS = 128;
        aggregatePatchContactsBlock_impl<BLOCK_THREADS><<<countPatch, BLOCK_THREADS, 0, this_stream>>>(
            granData, patchPrimOffsets, startOffsetPrimitive, startOffsetPatch, serialFallbackThreshold, finalAreas,
            finalNormals, finalPenetrations, finalContactPoints, primitiveWeightsOut, patchWeightsOut);
    }
    DEME_GPU_DEBUG_SYNC(this_stream);
}

////////////////////////////////////////////////////////////////////////////////
// Per-triangle P / V / P*V accumulation from patch contacts
////////////////////////////////////////////////////////////////////////////////

__global__ void computePatchPVScalars_impl(const DEMSimParams* simParams,
                                           DEMDataDT* granData,
                                           const float3* finalNormals,
                                           const double3* finalContactPoints,
                                           contactPairs_t startOffsetPatch,
                                           contactPairs_t countPatch,
                                           float2* patchNormalForce,
                                           float* patchSlipSpeed) {
    contactPairs_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= countPatch || !patchNormalForce || !patchSlipSpeed || !finalContactPoints) {
        return;
    }

    patchNormalForce[idx] = make_float2(0.f, 0.f);
    patchSlipSpeed[idx] = 0.f;

    const contactPairs_t patchContactID = startOffsetPatch + idx;
    const contact_t patchType = granData->contactTypePatch[patchContactID];
    if (patchType == NOT_A_CONTACT) {
        return;
    }

    float3 normal = finalNormals[idx];
    const float n2 = dot(normal, normal);
    if (!(n2 > DEME_TINY_FLOAT)) {
        return;
    }
    normal *= rsqrtf(n2);

    const float3 patchForceA = granData->contactForcesA[patchContactID];
    const float3 patchForceB = granData->contactForcesB[patchContactID];
    // Independent forces may impose different normal loads on the two mesh owners.
    const float2 normalForce = make_float2(fabsf(dot(patchForceA, normal)), fabsf(dot(patchForceB, normal)));
    if (!(normalForce.x > DEME_TINY_FLOAT || normalForce.y > DEME_TINY_FLOAT)) {
        return;
    }

    const bodyID_t geoA = granData->idPatchA[patchContactID];
    const bodyID_t geoB = granData->idPatchB[patchContactID];
    const bodyID_t ownerA = DEME_GET_PATCH_OWNER_ID(geoA, decodeTypeA(patchType));
    const bodyID_t ownerB = DEME_GET_PATCH_OWNER_ID(geoB, decodeTypeB(patchType));

    float3 velCPA = make_float3(0.f, 0.f, 0.f);
    float3 velCPB = make_float3(0.f, 0.f, 0.f);
    const double3 cp_d = finalContactPoints[idx];
    if (!isfinite(cp_d.x) || !isfinite(cp_d.y) || !isfinite(cp_d.z)) {
        return;
    }
    const float3 cp_global = make_float3((float)cp_d.x, (float)cp_d.y, (float)cp_d.z);

    if (ownerA != NULL_BODYID && ownerA < simParams->nOwnerBodies) {
        float3 linVelA = make_float3(granData->vX[ownerA], granData->vY[ownerA], granData->vZ[ownerA]);
        float3 angVelA_local =
            make_float3(granData->omgBarX[ownerA], granData->omgBarY[ownerA], granData->omgBarZ[ownerA]);
        const float4 oriA = make_float4(granData->oriQx[ownerA], granData->oriQy[ownerA], granData->oriQz[ownerA],
                                        granData->oriQw[ownerA]);
        if (isfinite(linVelA.x) && isfinite(linVelA.y) && isfinite(linVelA.z) && isfinite(angVelA_local.x) &&
            isfinite(angVelA_local.y) && isfinite(angVelA_local.z)) {
            float3 angVelA_global = angVelA_local;
            applyOriQToVector3(angVelA_global, oriA);

            double3 comA;
            voxelIDToPosition<double, voxelID_t, subVoxelPos_t>(
                comA.x, comA.y, comA.z, granData->voxelID[ownerA], granData->locX[ownerA], granData->locY[ownerA],
                granData->locZ[ownerA], simParams->nvXp2, simParams->nvYp2, simParams->voxelSize, simParams->l);
            comA.x += simParams->LBFX;
            comA.y += simParams->LBFY;
            comA.z += simParams->LBFZ;

            float3 rA_global =
                make_float3(cp_global.x - (float)comA.x, cp_global.y - (float)comA.y, cp_global.z - (float)comA.z);
            velCPA = linVelA + cross(angVelA_global, rA_global);
        }
    }

    if (ownerB != NULL_BODYID && ownerB < simParams->nOwnerBodies) {
        float3 linVelB = make_float3(granData->vX[ownerB], granData->vY[ownerB], granData->vZ[ownerB]);
        float3 angVelB_local =
            make_float3(granData->omgBarX[ownerB], granData->omgBarY[ownerB], granData->omgBarZ[ownerB]);
        const float4 oriB = make_float4(granData->oriQx[ownerB], granData->oriQy[ownerB], granData->oriQz[ownerB],
                                        granData->oriQw[ownerB]);
        if (isfinite(linVelB.x) && isfinite(linVelB.y) && isfinite(linVelB.z) && isfinite(angVelB_local.x) &&
            isfinite(angVelB_local.y) && isfinite(angVelB_local.z)) {
            float3 angVelB_global = angVelB_local;
            applyOriQToVector3(angVelB_global, oriB);

            double3 comB;
            voxelIDToPosition<double, voxelID_t, subVoxelPos_t>(
                comB.x, comB.y, comB.z, granData->voxelID[ownerB], granData->locX[ownerB], granData->locY[ownerB],
                granData->locZ[ownerB], simParams->nvXp2, simParams->nvYp2, simParams->voxelSize, simParams->l);
            comB.x += simParams->LBFX;
            comB.y += simParams->LBFY;
            comB.z += simParams->LBFZ;

            float3 rB_global =
                make_float3(cp_global.x - (float)comB.x, cp_global.y - (float)comB.y, cp_global.z - (float)comB.z);
            velCPB = linVelB + cross(angVelB_global, rB_global);
        }
    }

    const float3 relVel = velCPA - velCPB;
    const float vRelN = dot(relVel, normal);
    const float3 vRelT = relVel - vRelN * normal;
    const float slipSpeed = length(vRelT);
    if (!isfinite(slipSpeed) || !(slipSpeed >= 0.f)) {
        return;
    }
    patchNormalForce[idx] = normalForce;
    patchSlipSpeed[idx] = slipSpeed;
}

void computePatchPVScalars(DEMSimParams* simParams,
                           DEMDataDT* granData,
                           const float3* finalNormals,
                           const double3* finalContactPoints,
                           contactPairs_t startOffsetPatch,
                           contactPairs_t countPatch,
                           float2* patchNormalForce,
                           float* patchSlipSpeed,
                           cudaStream_t& this_stream) {
    size_t blocks_needed = (countPatch + DEME_MAX_THREADS_PER_BLOCK - 1) / DEME_MAX_THREADS_PER_BLOCK;
    if (blocks_needed > 0) {
        computePatchPVScalars_impl<<<blocks_needed, DEME_MAX_THREADS_PER_BLOCK, 0, this_stream>>>(
            simParams, granData, finalNormals, finalContactPoints, startOffsetPatch, countPatch, patchNormalForce,
            patchSlipSpeed);
        DEME_GPU_DEBUG_SYNC(this_stream);
    }
}

__global__ void accumulateTrianglePVFromPatchContacts_impl(const DEMSimParams* simParams,
                                                           DEMDataDT* granData,
                                                           const contactPairs_t* keys,
                                                           const double* primitiveWeights,
                                                           const double* patchWeights,
                                                           const float2* patchNormalForce,
                                                           const float* patchSlipSpeed,
                                                           contactPairs_t startOffsetPrimitive,
                                                           contactPairs_t startOffsetPatch,
                                                           contactPairs_t countPrimitive,
                                                           const int* triGlobalToLocal,
                                                           float* triAccumP,
                                                           float* triAccumPV) {
    contactPairs_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= countPrimitive || !triGlobalToLocal || !triAccumP || !triAccumPV) {
        return;
    }

    const contactPairs_t primContactID = startOffsetPrimitive + idx;
    const contactPairs_t patchContactID = keys[idx];
    if (patchContactID < startOffsetPatch) {
        return;
    }
    const contactPairs_t localPatchIdx = patchContactID - startOffsetPatch;

    const double patchWeight = patchWeights[localPatchIdx];
    const double primitiveWeight = primitiveWeights[idx];
    if (patchWeight <= 0.0 || primitiveWeight <= 0.0) {
        return;
    }

    float share = static_cast<float>(primitiveWeight / patchWeight);
    if (!(share > 0.f)) {
        return;
    }
    share = fminf(share, 1.f);

    const float2 normalForce = patchNormalForce[localPatchIdx];
    const float slipSpeed = patchSlipSpeed[localPatchIdx];

    const contact_t primType = granData->contactTypePrimitive[primContactID];
    if (primType == NOT_A_CONTACT) {
        return;
    }

    const geoType_t typeA = decodeTypeA(primType);
    const geoType_t typeB = decodeTypeB(primType);

    if (typeA == GEO_T_TRIANGLE) {
        const float pContribution = normalForce.x * share;
        const float pvContribution = pContribution * slipSpeed;
        const bodyID_t triA = granData->idPrimitiveA[primContactID];
        if (triA < simParams->nTriGM) {
            const int localIdx = triGlobalToLocal[triA];
            if (localIdx >= 0) {
                atomicAdd(triAccumP + localIdx, pContribution);
                atomicAdd(triAccumPV + localIdx, pvContribution);
            }
        }
    }
    if (typeB == GEO_T_TRIANGLE) {
        const float pContribution = normalForce.y * share;
        const float pvContribution = pContribution * slipSpeed;
        const bodyID_t triB = granData->idPrimitiveB[primContactID];
        if (triB < simParams->nTriGM) {
            const int localIdx = triGlobalToLocal[triB];
            if (localIdx >= 0) {
                atomicAdd(triAccumP + localIdx, pContribution);
                atomicAdd(triAccumPV + localIdx, pvContribution);
            }
        }
    }
}

void accumulateTrianglePVFromPatchContacts(DEMSimParams* simParams,
                                           DEMDataDT* granData,
                                           const contactPairs_t* keys,
                                           const double* primitiveWeights,
                                           const double* patchWeights,
                                           const float2* patchNormalForce,
                                           const float* patchSlipSpeed,
                                           contactPairs_t startOffsetPrimitive,
                                           contactPairs_t startOffsetPatch,
                                           contactPairs_t countPrimitive,
                                           const int* triGlobalToLocal,
                                           float* triAccumP,
                                           float* triAccumPV,
                                           cudaStream_t& this_stream) {
    size_t blocks_needed = (countPrimitive + DEME_MAX_THREADS_PER_BLOCK - 1) / DEME_MAX_THREADS_PER_BLOCK;
    if (blocks_needed > 0) {
        accumulateTrianglePVFromPatchContacts_impl<<<blocks_needed, DEME_MAX_THREADS_PER_BLOCK, 0, this_stream>>>(
            simParams, granData, keys, primitiveWeights, patchWeights, patchNormalForce, patchSlipSpeed,
            startOffsetPrimitive, startOffsetPatch, countPrimitive, triGlobalToLocal, triAccumP, triAccumPV);
        DEME_GPU_DEBUG_SYNC(this_stream);
    }
}

////////////////////////////////////////////////////////////////////////////////
// Prep force kernels
////////////////////////////////////////////////////////////////////////////////

inline __device__ void cleanUpContactForces(size_t thisContact, DEMSimParams* simParams, DEMDataDT* granData) {
    const float3 zeros = make_float3(0, 0, 0);
    granData->contactForcesA[thisContact] = zeros;
    granData->contactForcesB[thisContact] = zeros;
    granData->contactTorquesA[thisContact] = zeros;
    granData->contactTorquesB[thisContact] = zeros;
}

inline __device__ void cleanUpAcc(size_t thisClump, DEMSimParams* simParams, DEMDataDT* granData) {
    // If should not clear acc arrays, then just mark it to be clear in the next ts
    if (granData->accSpecified[thisClump]) {
        granData->accSpecified[thisClump] = 0;
    } else {
        granData->aX[thisClump] = 0;
        granData->aY[thisClump] = 0;
        granData->aZ[thisClump] = 0;
    }
    if (granData->angAccSpecified[thisClump]) {
        granData->angAccSpecified[thisClump] = 0;
    } else {
        granData->alphaX[thisClump] = 0;
        granData->alphaY[thisClump] = 0;
        granData->alphaZ[thisClump] = 0;
    }
}

__global__ void prepareAccArrays_impl(DEMSimParams* simParams, DEMDataDT* granData) {
    size_t myID = blockIdx.x * blockDim.x + threadIdx.x;
    if (myID < simParams->nOwnerBodies) {
        cleanUpAcc(myID, simParams, granData);
    }
}

__global__ void prepareForceArrays_impl(DEMSimParams* simParams, DEMDataDT* granData, size_t nContactPairs) {
    size_t myID = blockIdx.x * blockDim.x + threadIdx.x;
    if (myID < nContactPairs) {
        cleanUpContactForces(myID, simParams, granData);
    }
}

void prepareForceArrays(DEMSimParams* simParams,
                        DEMDataDT* granData,
                        size_t nPrimitiveContactPairs,
                        cudaStream_t& this_stream) {
    size_t blocks_needed_for_force_prep =
        (nPrimitiveContactPairs + DEME_MAX_THREADS_PER_BLOCK - 1) / DEME_MAX_THREADS_PER_BLOCK;
    if (blocks_needed_for_force_prep > 0) {
        prepareForceArrays_impl<<<blocks_needed_for_force_prep, DEME_MAX_THREADS_PER_BLOCK, 0, this_stream>>>(
            simParams, granData, nPrimitiveContactPairs);
        DEME_GPU_DEBUG_SYNC(this_stream);
    }
}

void prepareAccArrays(DEMSimParams* simParams, DEMDataDT* granData, bodyID_t nOwnerBodies, cudaStream_t& this_stream) {
    size_t blocks_needed_for_acc_prep = (nOwnerBodies + DEME_MAX_THREADS_PER_BLOCK - 1) / DEME_MAX_THREADS_PER_BLOCK;
    if (blocks_needed_for_acc_prep > 0) {
        prepareAccArrays_impl<<<blocks_needed_for_acc_prep, DEME_MAX_THREADS_PER_BLOCK, 0, this_stream>>>(simParams,
                                                                                                          granData);
        DEME_GPU_DEBUG_SYNC(this_stream);
    }
}

__global__ void rearrangeContactWildcards_impl(DEMDataDT* granData,
                                               float* newWildcards,
                                               notStupidBool_t* sentry,
                                               unsigned int nWildcards,
                                               size_t nContactPairs) {
    size_t myID = blockIdx.x * blockDim.x + threadIdx.x;
    if (myID < nContactPairs) {
        contactPairs_t map_from = granData->contactMapping[myID];
        if (map_from == NULL_MAPPING_PARTNER) {
            // If it is a NULL ID then kT says this contact is new. Initialize all wildcard arrays.
            for (size_t i = 0; i < nWildcards; i++) {
                newWildcards[nContactPairs * i + myID] = 0;
            }
        } else {
            // Not a new contact, need to map it from somewhere in the old history array
            for (size_t i = 0; i < nWildcards; i++) {
                newWildcards[nContactPairs * i + myID] = granData->contactWildcards[i][map_from];
            }
            // This sentry trys to make sure that all `alive' contacts got mapped to some place
            sentry[map_from] = 0;
        }
    }
}

void rearrangeContactWildcards(DEMDataDT* granData,
                               float* wildcard,
                               notStupidBool_t* sentry,
                               unsigned int nWildcards,
                               size_t nContactPairs,
                               cudaStream_t& this_stream) {
    size_t blocks_needed = (nContactPairs + DEME_MAX_THREADS_PER_BLOCK - 1) / DEME_MAX_THREADS_PER_BLOCK;
    if (blocks_needed > 0) {
        rearrangeContactWildcards_impl<<<blocks_needed, DEME_MAX_THREADS_PER_BLOCK, 0, this_stream>>>(
            granData, wildcard, sentry, nWildcards, nContactPairs);
        DEME_GPU_DEBUG_SYNC(this_stream);
    }
}

__global__ void markAliveContacts_impl(float* wildcard, notStupidBool_t* sentry, size_t nContactPairs) {
    size_t myID = blockIdx.x * blockDim.x + threadIdx.x;
    if (myID < nContactPairs) {
        float myEntry = abs(wildcard[myID]);
        // If this is alive then mark it
        if (myEntry > DEME_TINY_FLOAT) {
            sentry[myID] = 1;
        } else {
            sentry[myID] = 0;
        }
    }
}

void markAliveContacts(float* wildcard, notStupidBool_t* sentry, size_t nContactPairs, cudaStream_t& this_stream) {
    size_t blocks_needed = (nContactPairs + DEME_MAX_THREADS_PER_BLOCK - 1) / DEME_MAX_THREADS_PER_BLOCK;
    if (blocks_needed > 0) {
        markAliveContacts_impl<<<blocks_needed, DEME_MAX_THREADS_PER_BLOCK, 0, this_stream>>>(wildcard, sentry,
                                                                                              nContactPairs);
        DEME_GPU_DEBUG_SYNC(this_stream);
    }
}

}  // namespace deme
