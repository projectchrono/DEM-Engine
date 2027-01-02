//  Copyright (c) 2021, SBEL GPU Development Team
//  Copyright (c) 2021, University of Wisconsin - Madison
//
//	SPDX-License-Identifier: BSD-3-Clause

#ifndef DEME_STATIC_DEVICE_SUBROUTINES_H
#define DEME_STATIC_DEVICE_SUBROUTINES_H

#include <DEM/Defines.h>
#include <DEM/Structs.h>
#include <core/utils/JitHelper.h>
#include <core/utils/GpuManager.h>
#include <core/utils/CudaAllocator.hpp>

namespace deme {

// ========================================================================
// Typically, these are CUB-based relatively heavy-duty subroutines.
// Other files of this project may link against this .h file, without knowing
// it's in fact about CUDA, as they are C++ only.
// Functions here are statically compiled against available CUDA versions,
// unlike other just-in-time compiled kernels you see in other files of
// this project.
// ========================================================================

////////////////////////////////////////////////////////////////////////////////
// Cub utilities that may be needed by some user actions
////////////////////////////////////////////////////////////////////////////////

template <typename T1, typename T2>
void cubSumReduce(T1* d_in, T2* d_out, size_t n, cudaStream_t& this_stream, DEMSolverScratchData& scratchPad);
template <typename T1, typename T2>
void cubSumReduceByKey(T1* d_keys_in,
                       T1* d_unique_out,
                       T2* d_vals_in,
                       T2* d_aggregates_out,
                       size_t* d_num_out,
                       size_t n,
                       cudaStream_t& this_stream,
                       DEMSolverScratchData& scratchPad);

template <typename T1>
void cubMaxReduce(T1* d_in, T1* d_out, size_t n, cudaStream_t& this_stream, DEMSolverScratchData& scratchPad);
template <typename T1, typename T2>
void cubMaxReduceByKey(T1* d_keys_in,
                       T1* d_unique_out,
                       T2* d_vals_in,
                       T2* d_aggregates_out,
                       size_t* d_num_out,
                       size_t n,
                       cudaStream_t& this_stream,
                       DEMSolverScratchData& scratchPad);

template <typename T1>
void cubMinReduce(T1* d_in, T1* d_out, size_t n, cudaStream_t& this_stream, DEMSolverScratchData& scratchPad);
template <typename T1, typename T2>
void cubMinReduceByKey(T1* d_keys_in,
                       T1* d_unique_out,
                       T2* d_vals_in,
                       T2* d_aggregates_out,
                       size_t* d_num_out,
                       size_t n,
                       cudaStream_t& this_stream,
                       DEMSolverScratchData& scratchPad);

template <typename T1, typename T2>
void cubSortByKey(T1* d_keys_in,
                  T1* d_keys_out,
                  T2* d_vals_in,
                  T2* d_vals_out,
                  size_t n,
                  cudaStream_t& this_stream,
                  DEMSolverScratchData& scratchPad);

template <typename T1, typename T2>
void cubRunLengthEncode(T1* d_in,
                        T1* d_unique_out,
                        T2* d_counts_out,
                        size_t* d_num_out,
                        size_t n,
                        cudaStream_t& this_stream,
                        DEMSolverScratchData& scratchPad);

template <typename T1, typename T2>
void cubPrefixScan(T1* d_in, T2* d_out, size_t n, cudaStream_t& this_stream, DEMSolverScratchData& scratchPad);
template <typename T1, typename T2>
inline void cubDEMInclusiveScan(T1* d_in,
                                T2* d_out,
                                size_t n,
                                cudaStream_t& this_stream,
                                DEMSolverScratchData& scratchPad);

////////////////////////////////////////////////////////////////////////////////
// For kT and dT's private usage
////////////////////////////////////////////////////////////////////////////////

void contactDetection(std::shared_ptr<JitHelper::CachedProgram>& bin_sphere_kernels,
                      std::shared_ptr<JitHelper::CachedProgram>& bin_triangle_kernels,
                      std::shared_ptr<JitHelper::CachedProgram>& sphere_contact_kernels,
                      std::shared_ptr<JitHelper::CachedProgram>& sphTri_contact_kernels,
                      DualStruct<DEMDataKT>& granData,
                      DualStruct<DEMSimParams>& simParams,
                      SolverFlags& solverFlags,
                      verbosity_t& verbosity,
                      // The following arrays may need to change sizes, so we can't pass pointers
                      DualArray<bodyID_t>& idPrimitiveA,
                      DualArray<bodyID_t>& idPrimitiveB,
                      DualArray<contact_t>& contactTypePrimitive,
                      DualArray<bodyID_t>& previous_idPrimitiveA,
                      DualArray<bodyID_t>& previous_idPrimitiveB,
                      DualArray<contact_t>& previous_contactTypePrimitive,
                      DualArray<bodyID_t>& previous_primitivePatchIsland,
                      DualArray<notStupidBool_t>& contactPersistency,
                      DualArray<contactPairs_t>& contactMapping,
                      // NEW: Separate patch ID arrays and mapping
                      DualArray<bodyID_t>& idPatchA,
                      DualArray<bodyID_t>& idPatchB,
                      DualArray<bodyID_t>& previous_idPatchA,
                      DualArray<bodyID_t>& previous_idPatchB,
                      DualArray<contact_t>& contactTypePatch,
                      DualArray<contact_t>& previous_contactTypePatch,
                      DualArray<bodyID_t>& contactPatchIsland,
                      DualArray<bodyID_t>& previous_contactPatchIsland,
                      ContactTypeMap<std::pair<contactPairs_t, contactPairs_t>>& typeStartCountPatchMap,
                      DualArray<contactPairs_t>& geomToPatchMap,
                      cudaStream_t& this_stream,
                      DEMSolverScratchData& scratchPad,
                      SolverTimers& timers,
                      kTStateParams& stateParams);

void collectContactForcesThruCub(std::shared_ptr<JitHelper::CachedProgram>& collect_force_kernels,
                                 DualStruct<DEMDataDT>& granData,
                                 const size_t nContactPairs,
                                 const size_t nClumps,
                                 bool contactPairArr_isFresh,
                                 cudaStream_t& this_stream,
                                 DEMSolverScratchData& scratchPad,
                                 SolverTimers& timers);

void overwritePrevContactArrays(DualStruct<DEMDataKT>& kT_data,
                                DualStruct<DEMDataDT>& dT_data,
                                DualArray<bodyID_t>& previous_idPatchA,
                                DualArray<bodyID_t>& previous_idPatchB,
                                DualArray<contact_t>& previous_contactTypePatch,
                                DualArray<bodyID_t>& previous_contactPatchIsland,
                                ContactTypeMap<std::pair<contactPairs_t, contactPairs_t>>& typeStartCountPatchMap,
                                DualStruct<DEMSimParams>& simParams,
                                DEMSolverScratchData& scratchPad,
                                cudaStream_t& this_stream,
                                size_t nContacts);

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
                                      cudaStream_t& this_stream);

////////////////////////////////////////////////////////////////////////////////
// Patch-based voting wrappers for mesh contact correction
////////////////////////////////////////////////////////////////////////////////

// Number of contact types with a mesh on at least one side. Only these are aggregated patch by patch.
constexpr unsigned int NUM_MESH_CONTACT_TYPES = 3;

// Index of a mesh contact type in arrays with one element per mesh contact type, or -1 for any other contact type.
inline __host__ __device__ constexpr int meshContactSlot(contact_t type) {
    switch (type) {
        case SPHERE_TRIANGLE_CONTACT:
            return 0;
        case TRIANGLE_TRIANGLE_CONTACT:
            return 1;
        case TRIANGLE_ANALYTICAL_CONTACT:
            return 2;
        default:
            return -1;
    }
}

// Largest primitives-per-patch fan-out that aggregatePatchContactsFused handles serially (1 thread per patch,
// or lane 0 inside a mixed-batch block launch).
constexpr contactPairs_t PATCH_BLOCK_KERNEL_THRESHOLD = 64;

// Number of elements packed into the single stream-ordered unpack metadata buffer:
//   [0 .. NUM_MESH_CONTACT_TYPES - 1]                         : per-mesh-type hasLargePatch flag (0 or 1)
//   [NUM_MESH_CONTACT_TYPES .. NUM_MESH_CONTACT_TYPES + n - 1]: gathered patch type start offsets
constexpr size_t PATCH_UNPACK_META_MAX_SIZE = NUM_MESH_CONTACT_TYPES + NUM_SUPPORTED_CONTACT_TYPES + 1;

// Build CSR primitive-index offsets patchPrimOffsets[0 .. nPatch] from non-decreasing geomToPatchMap[0 .. nPrim),
// set per-mesh-type (> blockKernelThreshold) flags in unpackMetaOut[0 .. NUM_MESH_CONTACT_TYPES - 1], and gather
// patch-space type start offsets unpackMetaOut[NUM_MESH_CONTACT_TYPES + t] = geomToPatchMap[typeStartOffsetsPrimitive[t]]
// for t in [0, numExistingTypes).
// Every patch in [0, nPatch) must own at least one primitive, and both kT grouping routes number patches densely in
// non-decreasing contact-type order.
void buildPatchPrimOffsetsAndMetadata(const contactPairs_t* geomToPatchMap,
                                      const contact_t* contactTypePrimitive,
                                      const contactPairs_t* typeStartOffsetsPrimitive,
                                      size_t numExistingTypes,
                                      contactPairs_t nPrim,
                                      contactPairs_t nPatch,
                                      contactPairs_t* patchPrimOffsets,
                                      contactPairs_t* unpackMetaOut,
                                      cudaStream_t& this_stream,
                                      contactPairs_t blockKernelThreshold = PATCH_BLOCK_KERNEL_THRESHOLD);

// Fused per-patch contact aggregation replacing the multi-pass prepare + CUB ReduceByKey + finalize pipeline.
// Launches 1-thread-per-patch when hasLargePatch is false, and 1-block-per-patch when hasLargePatch is true.
// Inside the block kernel, any individual patch with (end - beg) <= serialFallbackThreshold reuses the exact
// serial helper on thread 0 and returns before either shared-memory tree reduction, so reduction order depends
// solely on each patch's own size (invariant to neighboring patches' fan-out). Pass serialFallbackThreshold = 0
// in tests to force the shared-memory tree reduction on short patches.
// When primitiveWeightsOut and patchWeightsOut are non-null (triangle PV tracking), also emits the
// per-primitive weights (indexed from startOffsetPrimitive) and per-patch total weights.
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
                                 contactPairs_t serialFallbackThreshold = PATCH_BLOCK_KERNEL_THRESHOLD);

// Compute per-patch normal-force magnitude and tangential slip speed used by per-triangle diagnostics.
void computePatchPVScalars(DEMSimParams* simParams,
                           DEMDataDT* granData,
                           const float3* finalNormals,
                           const double3* finalContactPoints,
                           contactPairs_t startOffsetPatch,
                           contactPairs_t countPatch,
                           float2* patchNormalForce,
                           float* patchSlipSpeed,
                           cudaStream_t& this_stream);

// Redistribute patch-level normal force to participating triangles using primitive contact weight share, and
// accumulate per-triangle P and P*V contributions over the current output window.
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
                                           cudaStream_t& this_stream);

////////////////////////////////////////////////////////////////////////////////
// Prep force kernels declaration
////////////////////////////////////////////////////////////////////////////////

void prepareForceArrays(DEMSimParams* simParams,
                        DEMDataDT* granData,
                        size_t nPrimitiveContactPairs,
                        cudaStream_t& this_stream);
void prepareAccArrays(DEMSimParams* simParams, DEMDataDT* granData, bodyID_t nOwnerBodies, cudaStream_t& this_stream);
void rearrangeContactWildcards(DEMDataDT* granData,
                               float* wildcard,
                               notStupidBool_t* sentry,
                               unsigned int nWildcards,
                               size_t nContactPairs,
                               cudaStream_t& this_stream);
void markAliveContacts(float* wildcard, notStupidBool_t* sentry, size_t nContactPairs, cudaStream_t& this_stream);

////////////////////////////////////////////////////////////////////////////////
// Misc kernels declarations
////////////////////////////////////////////////////////////////////////////////

void fillMarginValues(DEMSimParams* simParams,
                      DEMDataKT* granData,
                      size_t nSphere,
                      size_t nTri,
                      size_t nAnal,
                      cudaStream_t& this_stream);

}  // namespace deme

#endif
