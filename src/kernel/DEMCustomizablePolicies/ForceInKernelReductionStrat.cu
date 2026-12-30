// Unlike the dedicated collection kernel, this policy consumes locCPA/locCPB directly from the force-calculation
// kernel. Those values are computed locally for active contacts and explicitly zeroed with the forces for inactive
// margin candidates, so this route cannot read an unwritten global contact-point slot. A separate zero-resultant guard
// is therefore unnecessary for the stochastic contact-ramp fix.
float3 forceA = force + A_only_force;
float3 forceB = -force + B_only_force;
float3 torqueA = A_only_torque;
float3 torqueB = B_only_torque;

// Take care of A
{
    const bool bad_cp = !isfinite3(locCPA);
    const bool bad_vec = !isfinite3(forceA) || !isfinite3(torqueA);
    if (bad_cp || bad_vec) {
        DEME_ABORT_KERNEL(
            "In-place force reduction found invalid force/torque/contact point for A: contact owner %llu, type "
            "%u, bad_vec=%d, bad_cp=%d.\n",
            static_cast<unsigned long long>(AOwner), static_cast<unsigned int>(ContactType), static_cast<int>(bad_vec),
            static_cast<int>(bad_cp));
    }

    float3 linAccA = make_float3(0.f, 0.f, 0.f);
    float3 angAccA = make_float3(0.f, 0.f, 0.f);
    const bool hasForceA = (forceA.x != 0.f || forceA.y != 0.f || forceA.z != 0.f);
    const bool hasTorqueA = (torqueA.x != 0.f || torqueA.y != 0.f || torqueA.z != 0.f);
    if (hasForceA) {
        linAccA = forceA / AOwnerMass;
    }
    if (hasForceA || hasTorqueA) {
        // Direct torque contributes angular acceleration independently of the contact force.
        // F is in global frame, but it needs to be in local to coordinate with moi and cntPnt.
        float3 myF = forceA;
        applyOriQToVector3(myF, make_float4(-AOriQ.x, -AOriQ.y, -AOriQ.z, AOriQ.w));
        applyOriQToVector3(torqueA, make_float4(-AOriQ.x, -AOriQ.y, -AOriQ.z, AOriQ.w));
        angAccA = (cross(locCPA, myF) + torqueA) / AOwnerMOI;
    }
    atomicAddOwnerAccWarpReduced(granData->aX, granData->aY, granData->aZ, granData->alphaX, granData->alphaY,
                                 granData->alphaZ, AOwner, linAccA, angAccA);
}

// Take care of B
{
    const bool bad_cp = !isfinite3(locCPB);
    const bool bad_vec = !isfinite3(forceB) || !isfinite3(torqueB);
    if (bad_cp || bad_vec) {
        DEME_ABORT_KERNEL(
            "In-place force reduction found invalid force/torque/contact point for B: contact owner %llu, type "
            "%u, bad_vec=%d, bad_cp=%d.\n",
            static_cast<unsigned long long>(BOwner), static_cast<unsigned int>(ContactType), static_cast<int>(bad_vec),
            static_cast<int>(bad_cp));
    }

    float3 linAccB = make_float3(0.f, 0.f, 0.f);
    float3 angAccB = make_float3(0.f, 0.f, 0.f);
    const bool hasForceB = (forceB.x != 0.f || forceB.y != 0.f || forceB.z != 0.f);
    const bool hasTorqueB = (torqueB.x != 0.f || torqueB.y != 0.f || torqueB.z != 0.f);
    if (hasForceB) {
        linAccB = forceB / BOwnerMass;
    }
    if (hasForceB || hasTorqueB) {
        // Direct torque contributes angular acceleration independently of the contact force.
        // F is in global frame, but it needs to be in local to coordinate with moi and cntPnt.
        float3 myF = forceB;
        applyOriQToVector3(myF, make_float4(-BOriQ.x, -BOriQ.y, -BOriQ.z, BOriQ.w));
        applyOriQToVector3(torqueB, make_float4(-BOriQ.x, -BOriQ.y, -BOriQ.z, BOriQ.w));
        angAccB = (cross(locCPB, myF) + torqueB) / BOwnerMOI;
    }
    atomicAddOwnerAccWarpReduced(granData->aX, granData->aY, granData->aZ, granData->alphaX, granData->alphaY,
                                 granData->alphaZ, BOwner, linAccB, angAccB);
}
