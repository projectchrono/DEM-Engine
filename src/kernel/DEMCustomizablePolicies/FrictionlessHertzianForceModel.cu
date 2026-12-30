// DEM force calculation strategies, modifiable

if (overlapDepth > 0) {
    // Material properties
    float E_cnt, CoR_cnt;
    {
        matProxy2ContactParam<float>(E_cnt, E[bodyAMatType], nu[bodyAMatType], E[bodyBMatType], nu[bodyBMatType]);
        // CoR is pair-wise, so obtain it this way
        CoR_cnt = CoR[bodyAMatType][bodyBMatType];
    }

    // We also need the relative velocity between A and B in global frame to use in the damping terms
    // To get that, we need contact points' rotational velocity in GLOBAL frame
    // This is local rotational velocity (the portion of linear vel contributed by rotation)
    float3 rotVelCPA = cross(ARotVel, locCPA);
    float3 rotVelCPB = cross(BRotVel, locCPB);
    // This is mapping from local rotational velocity to global
    applyOriQToVector3(rotVelCPA, AOriQ);
    applyOriQToVector3(rotVelCPB, BOriQ);

    // The (total) relative linear velocity of A relative to B
    const float3 velB2A = (ALinVel + rotVelCPA) - (BLinVel + rotVelCPB);
    const float projection = dot(velB2A, B2A);

    const float mass_eff = (AOwnerMass * BOwnerMass) / (AOwnerMass + BOwnerMass);

    // Contact radius (radial distance from contact center axis) called cnt_rad, computed from area
    constexpr float inv_pi = static_cast<float>(1.0 / deme::PI);
    constexpr float pi_sq = static_cast<float>(deme::PI_SQUARED);
    constexpr float tiny_f = static_cast<float>(DEME_TINY_FLOAT);
    const float cnt_rad = sqrtf(static_cast<float>(overlapArea) * inv_pi);
    const float Sn = 2.f * E_cnt * cnt_rad;

    const float loge = (CoR_cnt < tiny_f) ? logf(tiny_f) : logf(CoR_cnt);
    const float beta = loge / sqrtf(loge * loge + pi_sq);

    const float k_n = (2.f / 3.f) * Sn;
    const float gamma_n = (2.f * sqrtf(5.f / 6.f)) * beta * sqrtf(Sn * mass_eff);

    force += (k_n * static_cast<float>(overlapDepth) + gamma_n * projection) * B2A;
}
