// DEM force computation related custom kernels
#include <DEM/Defines.h>
#include <DEMCollisionKernels_SphSph.cuh>
#include <DEMCollisionKernels_SphTri_TriTri.cuh>
_kernelIncludes_;

inline __device__ float ownerShellHalfThickness(const deme::DEMSimParams* simParams,
                                                const deme::DEMDataDT* granData,
                                                deme::bodyID_t ownerID) {
    if (!granData->ownerMeshShellHalfThickness || ownerID == deme::NULL_BODYID || ownerID >= simParams->nOwnerBodies) {
        return 0.f;
    }
    return fmaxf(granData->ownerMeshShellHalfThickness[ownerID], 0.f);
}

// If clump templates are jitified, they will be below
_clumpTemplateDefs_;
// Definitions of analytical entites are below
_analyticalEntityDefs_;
// Material properties are below
_materialDefs_;
// If mass properties are jitified, then they are below
_massDefs_;
_moiDefs_;
// If the user has some utility functions, they will be included here
_forceModelPrerequisites_;

// Template device function for contact force calculation - will be called by 5 specialized kernels
template <deme::contact_t CONTACT_TYPE>
__device__ __forceinline__ void calculatePrimitiveContactForces_impl(deme::DEMSimParams* simParams,
                                                                     deme::DEMDataDT* granData,
                                                                     deme::contactPairs_t myPrimitiveContactID) {
    // Contact type is known at compile time
    deme::contact_t ContactType = CONTACT_TYPE;
    // The following quantities are always calculated, regardless of force model
    // Note it is strangely important to give init values to contactPnt here, otherwise on some systems it seems nvcc
    // optimizes it out before potentially using it to assign VRAM values, giving NaN results.
    double3 contactPnt = make_double3(0.0, 0.0, 0.0);  // contact point in global coords
    float3 B2A = make_float3(0.f, 0.f, 1.f);           // contact normal felt by A, pointing from B to A, unit vector
    // Penetration depth
    // Positive number for overlapping cases, negative for non-overlapping cases
    double overlapDepth = -DEME_HUGE_FLOAT;
    // Area of the contact surface, or in the mesh--mesh case, area of the clipping polygon projection
    double overlapArea = 0.;
    // Per-triangle shallowest vertex penetration into the other triangle's plane. Each is non-zero only when that
    // triangle is completely submerged, in which case kT needs this depth to keep it traceable by the broad phase.
    double minDepthA = 0.0;
    double minDepthB = 0.0;
    // `Body pos' in the primitive contact kernel means the position of the primitive itself, e.g., sphere center or
    // triangle nodes
    double3 AOwnerPos, bodyAPos, BOwnerPos, bodyBPos;
    // Radius always means radius of curvature; for triangle and analytical entity, it's set to a huge number
    float AOwnerMass, ARadius, BOwnerMass, BRadius;
    float4 AOriQ, BOriQ;
    deme::materialsOffset_t bodyAMatType, bodyBMatType;
    // The user-specified extra margin size (how much we should be lenient in determining `in-contact')
    float extraMarginSize = 0.;
    // Triangle A's three points are defined outside, as may be reused in B's acquisition and penetration calc.
    double3 triANode1, triANode2, triANode3;
    // Then allocate the optional quantities that will be needed in the force model (note: this one can't be in a
    // curly bracket, obviously...)
    _forceModelIngredientDefinition_;
    deme::bodyID_t ownerA = deme::NULL_BODYID;
    deme::bodyID_t ownerB = deme::NULL_BODYID;
    const deme::bodyID_t idA_raw = granData->idPrimitiveA[myPrimitiveContactID];
    const deme::bodyID_t idB_raw = granData->idPrimitiveB[myPrimitiveContactID];
    // Take care of 2 bodies in order, bodyA first, grab location and velocity to local cache
    // Decompose ContactType to get the types of A and B (known at compile time)
    constexpr deme::geoType_t AType = (CONTACT_TYPE >> 4);
    constexpr deme::geoType_t BType = (CONTACT_TYPE & 0xF);
    // One important thing: When writing results, the contact index is oganized by patch-based contact IDs.
    // For sph-sph and sph-anal contacts, this primitive sweep already generates the final results, so putting the
    // resulting into the correct place needs to be done here.
    deme::contactPairs_t myPatchContactID = granData->geomToPatchMap[myPrimitiveContactID];

    // ----------------------------------------------------------------
    // Based on A's type, equip info
    // ----------------------------------------------------------------
    if constexpr (AType == deme::GEO_T_SPHERE) {
        deme::bodyID_t sphereID = idA_raw;
        deme::bodyID_t myOwner = granData->ownerClumpBody[sphereID];
        ownerA = myOwner;
        // Clump sphere's patch ID is just the sphereID itself
        deme::bodyID_t myPatchID = sphereID;

        float3 myRelPos;
        float myRadius;
        // Get my component offset info from either jitified arrays or global memory
        // Outputs myRelPos, myRadius
        // Use an input named exactly `sphereID' which is the id of this sphere component
        {
            _componentAcqStrat_;
        }

        // Get my mass info from either jitified arrays or global memory
        // Outputs myMass
        // Use an input named exactly `myOwner' which is the id of this owner
        {
            float myMass;
            _massAcqStrat_;
            AOwnerMass = myMass;
        }

        // Optional force model ingredients are loaded here...
        _forceModelIngredientAcqForA_;
        // Geo wildcard acquisition is intentionally disabled. Do not resurrect this hot-path hook unless geo
        // wildcards are reintroduced end-to-end.
        // _forceModelGeoWildcardAcqForASph_;

        equipOwnerPosRot(simParams, granData, myOwner, myRelPos, AOwnerPos, bodyAPos, AOriQ);

        ARadius = myRadius;
        // In priciple, material is patch-associated; but in clump, for now, we don't distinguish sphere and patch
        bodyAMatType = granData->sphereMaterialOffset[myPatchID];
        extraMarginSize = granData->familyExtraMarginSize[AOwnerFamily];
    } else if constexpr (AType == deme::GEO_T_TRIANGLE) {
        deme::bodyID_t triID = idA_raw;
        deme::bodyID_t myOwner = granData->ownerTriMesh[triID];
        ownerA = myOwner;
        //// TODO: Is this OK?
        ARadius = DEME_HUGE_FLOAT;
        // If this is a triangle then it has a patch ID
        deme::bodyID_t myPatchID = granData->triPatchID[triID];
        bodyAMatType = granData->patchMaterialOffset[myPatchID];
        extraMarginSize = granData->familyExtraMarginSize[AOwnerFamily];

        triANode1 = to_double3(granData->relPosNode1[triID]);
        triANode2 = to_double3(granData->relPosNode2[triID]);
        triANode3 = to_double3(granData->relPosNode3[triID]);

        // Get my mass info from either jitified arrays or global memory
        // Outputs myMass
        // Use an input named exactly `myOwner' which is the id of this owner
        {
            float myMass;
            _massAcqStrat_;
            AOwnerMass = myMass;
        }
        _forceModelIngredientAcqForA_;
        // Geo wildcard acquisition is intentionally disabled. Any future replacement must define its indexing
        // semantics explicitly before this hot-path hook is restored.
        // _forceModelGeoWildcardAcqForAMeshPatch_;

        // bodyAPos is for a place holder for the outcome triANode1 position
        equipOwnerPosRot(simParams, granData, myOwner, triANode1, AOwnerPos, bodyAPos, AOriQ);
        triANode1 = bodyAPos;
        // Do this to node 2 and 3 as well
        applyOriQToVector3(triANode2, AOriQ);
        triANode2 += AOwnerPos;
        applyOriQToVector3(triANode3, AOriQ);
        triANode3 += AOwnerPos;
        // Assign the correct bodyAPos
        bodyAPos = triangleCentroid<double3>(triANode1, triANode2, triANode3);
    } else {
        // Currently, we only support sphere and mesh for body A
        ContactType = deme::NOT_A_CONTACT;
    }

    // ----------------------------------------------------------------
    // Then B, location and velocity, depending on type
    // ----------------------------------------------------------------
    if constexpr (BType == deme::GEO_T_SPHERE) {
        deme::bodyID_t sphereID = idB_raw;
        deme::bodyID_t myOwner = granData->ownerClumpBody[sphereID];
        ownerB = myOwner;
        // Clump sphere's patch ID is just the sphereID itself
        deme::bodyID_t myPatchID = sphereID;

        float3 myRelPos;
        float myRadius;
        // Get my component offset info from either jitified arrays or global memory
        // Outputs myRelPos, myRadius
        // Use an input named exactly `sphereID' which is the id of this sphere component
        {
            _componentAcqStrat_;
        }

        // Get my mass info from either jitified arrays or global memory
        // Outputs myMass
        // Use an input named exactly `myOwner' which is the id of this owner
        {
            float myMass;
            _massAcqStrat_;
            BOwnerMass = myMass;
        }
        _forceModelIngredientAcqForB_;
        // Geo wildcard acquisition is intentionally disabled. Do not resurrect this hot-path hook unless geo
        // wildcards are reintroduced end-to-end.
        // _forceModelGeoWildcardAcqForBSph_;

        equipOwnerPosRot(simParams, granData, myOwner, myRelPos, BOwnerPos, bodyBPos, BOriQ);

        BRadius = myRadius;
        // In priciple, material is patch-associated; but in clump, for now, we don't distinguish sphere and patch
        bodyBMatType = granData->sphereMaterialOffset[myPatchID];

        // As the grace margin, the distance (negative overlap) just needs to be within the grace margin. So we pick
        // the larger of the 2 familyExtraMarginSize.
        extraMarginSize = (extraMarginSize > granData->familyExtraMarginSize[BOwnerFamily])
                              ? extraMarginSize
                              : granData->familyExtraMarginSize[BOwnerFamily];

        // If B is a sphere, then A can only be a sphere
        checkSpheresOverlap<double, float>(bodyAPos.x, bodyAPos.y, bodyAPos.z, ARadius, bodyBPos.x, bodyBPos.y,
                                           bodyBPos.z, BRadius, contactPnt.x, contactPnt.y, contactPnt.z, B2A.x, B2A.y,
                                           B2A.z, overlapDepth, overlapArea);
        // If overlapDepth is negative then it might still be considered in contact, if the extra margins of A and B
        // combined is larger than abs(overlapDepth)
        if (overlapDepth <= -extraMarginSize) {
            ContactType = deme::NOT_A_CONTACT;
        }

    } else if constexpr (BType == deme::GEO_T_TRIANGLE) {
        deme::bodyID_t triID = idB_raw;
        deme::bodyID_t myOwner = granData->ownerTriMesh[triID];
        ownerB = myOwner;
        //// TODO: Is this OK?
        BRadius = DEME_HUGE_FLOAT;
        // If this is a triangle then it has a patch ID
        deme::bodyID_t myPatchID = granData->triPatchID[triID];
        bodyBMatType = granData->patchMaterialOffset[myPatchID];

        // As the grace margin, the distance (negative overlap) just needs to be within the grace margin. So we pick
        // the larger of the 2 familyExtraMarginSize.
        extraMarginSize = (extraMarginSize > granData->familyExtraMarginSize[BOwnerFamily])
                              ? extraMarginSize
                              : granData->familyExtraMarginSize[BOwnerFamily];
        const float shell_half_B = ownerShellHalfThickness(simParams, granData, ownerB);
        const double shellDepthAdd = static_cast<double>(
            (AType == deme::GEO_T_TRIANGLE) ? (shell_half_B + ownerShellHalfThickness(simParams, granData, ownerA))
                                            : 0.f);

        double3 triBNode1 = to_double3(granData->relPosNode1[triID]);
        double3 triBNode2 = to_double3(granData->relPosNode2[triID]);
        double3 triBNode3 = to_double3(granData->relPosNode3[triID]);

        // Get my mass info from either jitified arrays or global memory
        // Outputs myMass
        // Use an input named exactly `myOwner' which is the id of this owner
        {
            float myMass;
            _massAcqStrat_;
            BOwnerMass = myMass;
        }
        _forceModelIngredientAcqForB_;
        // Geo wildcard acquisition is intentionally disabled. Any future replacement must define its indexing
        // semantics explicitly before this hot-path hook is restored.
        // _forceModelGeoWildcardAcqForBMeshPatch_;

        // bodyBPos is for a place holder for the outcome triBNode1 position
        equipOwnerPosRot(simParams, granData, myOwner, triBNode1, BOwnerPos, bodyBPos, BOriQ);
        triBNode1 = bodyBPos;
        // Do this to node 2 and 3 as well
        applyOriQToVector3(triBNode2, BOriQ);
        triBNode2 += BOwnerPos;
        applyOriQToVector3(triBNode3, BOriQ);
        triBNode3 += BOwnerPos;
        // Assign the correct bodyBPos
        bodyBPos = triangleCentroid<double3>(triBNode1, triBNode2, triBNode3);

        // If B is a triangle, then A can be a sphere or a triangle.
        if constexpr (AType == deme::GEO_T_SPHERE) {
            double3 contact_normal;
            const double shellInflatedRadius = static_cast<double>(ARadius) + static_cast<double>(shell_half_B);
            // Note checkTriSphereOverlap gives positive number for overlapping cases.
            // Using checkTriSphereOverlap rather than the directional version is effectively saying if the overlap is
            // more than 2R, we don't want it; this is useful in preventing contact being detection from the other side
            // of a thin mesh.
            bool in_contact =
                checkTriSphereOverlap<double3, double>(triBNode1, triBNode2, triBNode3, bodyAPos, shellInflatedRadius,
                                                       contact_normal, overlapDepth, overlapArea, contactPnt);
            B2A = to_float3(contact_normal);

            // If the solver says in contact, we do not question it
            if (!in_contact) {
                // Extra margin takes effect
                if (overlapDepth <= -extraMarginSize) {
                    ContactType = deme::NOT_A_CONTACT;
                }
            }

        } else if constexpr (AType == deme::GEO_T_TRIANGLE) {
            // Triangle--triangle contact, a bit more complex...
            double3 contact_normal;
            bool in_contact = checkTriangleTriangleOverlap<double3, double>(
                triANode1, triANode2, triANode3, triBNode1, triBNode2, triBNode3, contact_normal, overlapDepth,
                overlapArea, contactPnt, minDepthA, minDepthB);
            bool shell_contact_candidate = false;
            B2A = to_float3(contact_normal);
            if (in_contact) {
                overlapDepth += shellDepthAdd;
            } else if (shellDepthAdd > DEME_TINY_FLOAT) {
                // Shell fallback for non-intersecting triangles:
                // use closest feature distance and a shell-thickness skin model to obtain a stable normal/depth.
                double3 closestA, closestB;
                const double sep_dist = closestPtTriTriDistance<double3, double>(
                    triANode1, triANode2, triANode3, triBNode1, triBNode2, triBNode3, closestA, closestB);
                if (isfinite(sep_dist)) {
                    const double3 sep_vec = closestA - closestB;
                    const double sep2 = dot(sep_vec, sep_vec);
                    if (sep2 > 1e-24) {
                        B2A = to_float3(sep_vec / sqrt(sep2));
                    }
                    overlapDepth = shellDepthAdd - sep_dist;
                    contactPnt = (closestA + closestB) * 0.5;
                    if (overlapDepth > 0.0) {
                        shell_contact_candidate = true;
                        // Non-zero area regularization for shell-edge/vertex contacts (important for Hertzian
                        // variants).
                        const double effR = fmax(shellDepthAdd * 0.5, 1e-12);
                        const double dcap = fmin(overlapDepth, 2.0 * effR);
                        const double a = static_cast<double>(deme::PI) * (2.0 * effR * dcap - dcap * dcap);
                        overlapArea = fmax(a, 0.0);
                    } else {
                        overlapArea = 0.0;
                    }
                }
            }

            // Remove suspicious back-face false pairings: reject the contact if the penetration depth is too
            // large relative to the distance between the contact point and a triangle's patch center.
            // We use triPatchID[triangleID] to look up the mesh-defined patch center from relPosPatch, because
            // idPatchA/B in the contact array represents island-merged synthetic group IDs in the complex flooding
            // path and does not directly index relPosPatch; only the triangle-derived patch ID is reliable here.
            // For non-watertight meshes the patch center is not representative, so the corresponding half of the
            // guard is skipped. The check for the watertight side is still applied.
            if ((in_contact || shell_contact_candidate) && simParams->triTriContactRejectionRatio >= 0.f &&
                granData->relPosPatch && granData->triPatchID) {
                const double ratio = (double)simParams->triTriContactRejectionRatio;
                bool reject = false;
                // Check mesh A side only if mesh A's owner is watertight
                const deme::bodyID_t patchA = granData->triPatchID[idA_raw];
                const deme::bodyID_t patchOwnerA = granData->ownerPatchMesh[patchA];
                if (!granData->ownerMeshWatertight || granData->ownerMeshWatertight[patchOwnerA]) {
                    float3 relPatchCenterA = granData->relPosPatch[patchA];
                    applyOriQToVector3(relPatchCenterA, AOriQ);
                    const double3 patchCenterA = AOwnerPos + to_double3(relPatchCenterA);
                    const double distA = length(contactPnt - patchCenterA);
                    if (overlapDepth > ratio * distA) {
                        reject = true;
                    }
                }
                // Check mesh B side only if mesh B's owner is watertight
                if (!reject) {
                    const deme::bodyID_t patchB = granData->triPatchID[idB_raw];
                    const deme::bodyID_t patchOwnerB = granData->ownerPatchMesh[patchB];
                    if (!granData->ownerMeshWatertight || granData->ownerMeshWatertight[patchOwnerB]) {
                        float3 relPatchCenterB = granData->relPosPatch[patchB];
                        applyOriQToVector3(relPatchCenterB, BOriQ);
                        const double3 patchCenterB = BOwnerPos + to_double3(relPatchCenterB);
                        const double distB = length(contactPnt - patchCenterB);
                        if (overlapDepth > ratio * distB) {
                            reject = true;
                        }
                    }
                }
                if (reject) {
                    in_contact = false;
                    shell_contact_candidate = false;
                    overlapDepth = -DEME_HUGE_FLOAT;
                    overlapArea = 0.0;
                }
            }

            // Fix ContactType if needed
            // If the solver says in contact, we do not question it
            if (!in_contact) {
                // Then, if we have extra margin, we check that if the distance is within the extra margin
                if (overlapDepth <= -extraMarginSize) {
                    ContactType = deme::NOT_A_CONTACT;
                }
            }
        }

    } else if constexpr (BType == deme::GEO_T_ANALYTICAL) {
        deme::objID_t analyticalID = granData->idPrimitiveB[myPrimitiveContactID];
        deme::bodyID_t myOwner = objOwner[analyticalID];
        ownerB = myOwner;
        // For analytical entity, its patch ID is just its own component ID (but myPatchID is hardly used in this
        // analytical case)
        deme::bodyID_t myPatchID = analyticalID;
        // If B is analytical entity, its owner, relative location, material info is jitified.
        bodyBMatType = objMaterial[analyticalID];
        BOwnerMass = objMass[analyticalID];
        //// TODO: Is this OK?
        BRadius = DEME_HUGE_FLOAT;
        float3 myRelPos;
        float3 bodyBRot;
        myRelPos.x = objRelPosX[analyticalID];
        myRelPos.y = objRelPosY[analyticalID];
        myRelPos.z = objRelPosZ[analyticalID];
        _forceModelIngredientAcqForB_;
        // Geo wildcard acquisition is intentionally disabled. Do not resurrect this hot-path hook unless geo
        // wildcards are reintroduced end-to-end.
        // _forceModelGeoWildcardAcqForBAnal_;

        equipOwnerPosRot(simParams, granData, myOwner, myRelPos, BOwnerPos, bodyBPos, BOriQ);

        // As the grace margin, the distance (negative overlap) just needs to be within the grace margin. So we pick
        // the larger of the 2 familyExtraMarginSize.
        extraMarginSize = (extraMarginSize > granData->familyExtraMarginSize[BOwnerFamily])
                              ? extraMarginSize
                              : granData->familyExtraMarginSize[BOwnerFamily];

        // B's orientation (such as plane normal) is rotated with its owner too
        bodyBRot.x = objRotX[analyticalID];
        bodyBRot.y = objRotY[analyticalID];
        bodyBRot.z = objRotZ[analyticalID];
        applyOriQToVector3(bodyBRot, BOriQ);

        // If B is an analytical entity, then A can be a sphere or a triangle.
        if constexpr (AType == deme::GEO_T_SPHERE) {
            // Note for this test on dT side we don't enlarge entities
            checkSphereEntityOverlap<double3, float, double>(bodyAPos, ARadius, objType[analyticalID], bodyBPos,
                                                             bodyBRot, objSize1[analyticalID], objSize2[analyticalID],
                                                             objSize3[analyticalID], objNormal[analyticalID], 0.0,
                                                             contactPnt, B2A, overlapDepth, overlapArea);
            // Fix ContactType if needed
            if (overlapDepth <= -extraMarginSize) {
                ContactType = deme::NOT_A_CONTACT;
            }
        } else if constexpr (AType == deme::GEO_T_TRIANGLE) {
            calcTriEntityOverlap<double3, double>(triANode1, triANode2, triANode3, objType[analyticalID], bodyBPos,
                                                  bodyBRot, objSize1[analyticalID], objSize2[analyticalID],
                                                  objSize3[analyticalID], objNormal[analyticalID], contactPnt, B2A,
                                                  overlapDepth, overlapArea);
            overlapDepth += static_cast<double>(ownerShellHalfThickness(simParams, granData, ownerA));
            // A separated mid-surface can still contact through shell thickness.
            // Fix ContactType if needed
            if (overlapDepth <= -extraMarginSize) {
                ContactType = deme::NOT_A_CONTACT;
            }
        }
    }

    if constexpr (CONTACT_TYPE == deme::SPHERE_SPHERE_CONTACT || CONTACT_TYPE == deme::SPHERE_ANALYTICAL_CONTACT) {
        const double curvatureA = AType == deme::GEO_T_SPHERE
                                      ? 1. / ARadius
                                      : (AType == deme::GEO_T_TRIANGLE ? granData->ownerContactCurvature[ownerA] : 0.);
        const double curvatureB = BType == deme::GEO_T_SPHERE
                                      ? 1. / BRadius
                                      : (BType == deme::GEO_T_TRIANGLE ? granData->ownerContactCurvature[ownerB] : 0.);
        const double intrinsicEffectiveRadius = curvatureA + curvatureB > 0. ? 1. / (curvatureA + curvatureB) : 0.;
        // Supply a finite length or a negative unresolved-bound marker to the force model.
        const float rollingResistanceLength = resolveRollingResistanceLength<float>(
            intrinsicEffectiveRadius, overlapArea, overlapDepth, simParams->rollingLengthMultiplier,
            simParams->rollingLengthMax, simParams->rollingLengthBoundsEnabled);

        _forceModelContactWildcardAcq_;

        // Essentials for storing and calculating contact info
        float3 force = make_float3(0, 0, 0);
        // Additive global-frame forces at the contact point and direct owner torques.
        float3 A_only_force = make_float3(0), B_only_force = make_float3(0);
        float3 A_only_torque = make_float3(0), B_only_torque = make_float3(0);
        // Local position of the contact point is always a piece of info we require... regardless of force model
        float3 locCPA = to_float3(contactPnt - AOwnerPos);
        float3 locCPB = to_float3(contactPnt - BOwnerPos);
        // Now map this contact point location to bodies' local ref
        applyOriQToVector3(locCPA, make_float4(-AOriQ.x, -AOriQ.y, -AOriQ.z, AOriQ.w));
        applyOriQToVector3(locCPB, make_float4(-BOriQ.x, -BOriQ.y, -BOriQ.z, BOriQ.w));

        // Force model execution (or skip for inactive periodic candidate)
        if (ContactType != deme::NOT_A_CONTACT) {
            // The following part, the force model, is user-specifiable
            // NOTE!! "force" and all wildcards must be properly set by this piece of code
            {
                _DEMForceModel_;
            }

            // If force model modifies owner wildcards, write them back here
            _forceModelOwnerWildcardWrite_;
        } else {
            // No contribution from this candidate in this step.
            // Note in DEME3, we do not clear force array anymore in each timestep, so always writing back force and
            // contact points, even for zero-force non-contacts, is needed (unless of course, the user instructed no
            // force record). This design has implications in our new two-step patch-based force calculation algorithm,
            // as we re-use some force-storing arrays for intermediate values.
            force = make_float3(0.f, 0.f, 0.f);
            A_only_force = B_only_force = A_only_torque = B_only_torque = make_float3(0);
            locCPA = make_float3(0.f, 0.f, 0.f);
            locCPB = make_float3(0.f, 0.f, 0.f);
            _forceModelContactWildcardDestroy_;
        }

        // Write contact location values back to global memory (after periodic wrap correction).
        _contactInfoWrite_;

        // Optionally, the forces can be reduced to acc right here (may be faster)
        _forceCollectInPlaceStrat_;

        // Updated contact wildcards need to be write back to global mem. It is here because contact wildcard may need
        // to be destroyed for non-contact, so it has to go last.
        _forceModelContactWildcardWrite_;
    } else {  // If this is the kernel for a mesh-related contact, another follow-up kernel is needed to compute force
        // Use contactForcesA, contactPointGeometryAB to store the contact info for the next
        // kernel to compute forces. contactForcesA is used to store the contact normal. contactPointGeometryA is used
        // to store the (double) contact penetration. contactPointGeometryB is used to store the (double) contact area
        // contactForcesB temporarily stores the global contact point (cast from double3 to float3).
        // The host completes aggregation for this type before launching another type: compacted patch writes
        // from later types would otherwise overwrite this still-live primitive geometry.

        // For tri-tri contacts, atomically update the per-triangle shallowest-penetration array so kT can size its
        // contact-detection margins. Each triangle receives its own shallowest (minimum) vertex penetration depth,
        // independent of which projection direction supplied the contact force geometry. A non-zero value means that
        // triangle is completely submerged in the other triangle's plane direction and needs at least this margin to
        // remain traceable. Other contact pairs may contribute larger values through atomicMax. Non-negative floats
        // maintain IEEE 754 bit-ordering under unsigned int reinterpretation, so atomicMax on their unsigned int bit
        // representation gives the correct result.
        // Skipped when meshParticlesLowPoly is enabled (the array is not used by kT in that mode).
        if constexpr (CONTACT_TYPE == deme::TRIANGLE_TRIANGLE_CONTACT) {
            if (!simParams->meshParticlesLowPoly && ContactType != deme::NOT_A_CONTACT) {
                if (minDepthA > 0.0) {
                    unsigned int valBits = __float_as_uint(static_cast<float>(minDepthA));
                    atomicMax((unsigned int*)&granData->maxTriTriPenetration[idA_raw], valBits);
                }
                if (minDepthB > 0.0) {
                    unsigned int valBits = __float_as_uint(static_cast<float>(minDepthB));
                    atomicMax((unsigned int*)&granData->maxTriTriPenetration[idB_raw], valBits);
                }
            }
        }

        // Store contact normal (B2A is already a float3)
        granData->contactForcesA[myPrimitiveContactID] = B2A;
        // Store contact penetration depth (double) in contactPointGeometryA (float3)
        granData->contactPointGeometryA[myPrimitiveContactID] = doubleToFloat3Storage(overlapDepth);
        // Store contact area (double) in contactPointGeometryB (float3)
        // If this is not a contact, we store 0.0 in the area, so it has no voting power in the next kernels. Note the
        // NOT_A_CONTACT control flow here and in the next few kernels is integrated in areas.
        granData->contactPointGeometryB[myPrimitiveContactID] =
            doubleToFloat3Storage((ContactType == deme::NOT_A_CONTACT || overlapArea <= 0.0) ? 0.0 : overlapArea);
        // Store contact point (cast from double3 to float3). Could make the following check, but hopefully it's not
        // necessary. if (!isfinite(contactPnt.x) || !isfinite(contactPnt.y) || !isfinite(contactPnt.z)) {
        //     DEME_ABORT_KERNEL(
        //         "Primitive contact No. %d of type %d has contact point with infinite component(s), something is "
        //         "wrong.\n",
        //         myPrimitiveContactID, ContactType);
        // }
        granData->contactForcesB[myPrimitiveContactID] = to_float3(contactPnt);
    }
}

// 5 specialized kernels for different contact types
DEME_KERNEL void calculatePrimitiveContactForces_SphSph(deme::DEMSimParams* simParams,
                                                        deme::DEMDataDT* granData,
                                                        deme::contactPairs_t startOffset,
                                                        deme::contactPairs_t nContactPairs) {
    deme::contactPairs_t myPrimitiveContactID = startOffset + blockIdx.x * blockDim.x + threadIdx.x;
    if (myPrimitiveContactID < startOffset + nContactPairs) {
        calculatePrimitiveContactForces_impl<deme::SPHERE_SPHERE_CONTACT>(simParams, granData, myPrimitiveContactID);
    }
}

DEME_KERNEL void calculatePrimitiveContactForces_SphTri(deme::DEMSimParams* simParams,
                                                        deme::DEMDataDT* granData,
                                                        deme::contactPairs_t startOffset,
                                                        deme::contactPairs_t nContactPairs) {
    deme::contactPairs_t myPrimitiveContactID = startOffset + blockIdx.x * blockDim.x + threadIdx.x;
    if (myPrimitiveContactID < startOffset + nContactPairs) {
        calculatePrimitiveContactForces_impl<deme::SPHERE_TRIANGLE_CONTACT>(simParams, granData, myPrimitiveContactID);
    }
}

DEME_KERNEL void calculatePrimitiveContactForces_SphAnal(deme::DEMSimParams* simParams,
                                                         deme::DEMDataDT* granData,
                                                         deme::contactPairs_t startOffset,
                                                         deme::contactPairs_t nContactPairs) {
    deme::contactPairs_t myPrimitiveContactID = startOffset + blockIdx.x * blockDim.x + threadIdx.x;
    if (myPrimitiveContactID < startOffset + nContactPairs) {
        calculatePrimitiveContactForces_impl<deme::SPHERE_ANALYTICAL_CONTACT>(simParams, granData,
                                                                              myPrimitiveContactID);
    }
}

DEME_KERNEL void calculatePrimitiveContactForces_TriTri(deme::DEMSimParams* simParams,
                                                        deme::DEMDataDT* granData,
                                                        deme::contactPairs_t startOffset,
                                                        deme::contactPairs_t nContactPairs) {
    deme::contactPairs_t myPrimitiveContactID = startOffset + blockIdx.x * blockDim.x + threadIdx.x;
    if (myPrimitiveContactID < startOffset + nContactPairs) {
        calculatePrimitiveContactForces_impl<deme::TRIANGLE_TRIANGLE_CONTACT>(simParams, granData,
                                                                              myPrimitiveContactID);
    }
}

DEME_KERNEL void calculatePrimitiveContactForces_TriAnal(deme::DEMSimParams* simParams,
                                                         deme::DEMDataDT* granData,
                                                         deme::contactPairs_t startOffset,
                                                         deme::contactPairs_t nContactPairs) {
    deme::contactPairs_t myPrimitiveContactID = startOffset + blockIdx.x * blockDim.x + threadIdx.x;
    if (myPrimitiveContactID < startOffset + nContactPairs) {
        calculatePrimitiveContactForces_impl<deme::TRIANGLE_ANALYTICAL_CONTACT>(simParams, granData,
                                                                                myPrimitiveContactID);
    }
}
