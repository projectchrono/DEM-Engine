// DEM force calculation strategies, modifiable
// This law expects dimensionless, finite, nonnegative pairwise Crr and Cspin coefficients.
// Missing material values use the generic zero default; missing pair overrides use the arithmetic mean.
// These physical requirements belong to this model, not the generic material-equipping machinery.

// No need to do any contact force calculation if no contact. And it can happen,
// when we added extra contact margins
if (overlapDepth > 0) {
    // Material properties
    float E_cnt, G_cnt, CoR_cnt, mu_cnt, Crr_cnt, Cspin_cnt;
    {
        // E and nu are associated with each material, so obtain them this way
        float E_A = E[bodyAMatType];
        float nu_A = nu[bodyAMatType];
        float E_B = E[bodyBMatType];
        float nu_B = nu[bodyBMatType];
        matProxy2ContactParam<float>(E_cnt, G_cnt, E_A, nu_A, E_B, nu_B);
        // CoR, mu, Crr and Cspin are pair-wise, so obtain them this way
        CoR_cnt = CoR[bodyAMatType][bodyBMatType];
        mu_cnt = mu[bodyAMatType][bodyBMatType];
        Crr_cnt = Crr[bodyAMatType][bodyBMatType];
        Cspin_cnt = Cspin[bodyAMatType][bodyBMatType];
    }

    // We also need the relative velocity between A and B in global frame to use in the damping terms
    // To get that, we need contact points' rotational velocity in GLOBAL frame
    // This is local rotational velocity (the portion of linear vel contributed by rotation)
    float3 rotVelCPA = cross(ARotVel, locCPA);
    float3 rotVelCPB = cross(BRotVel, locCPB);
    applyOriQToVector3(rotVelCPA, AOriQ);
    applyOriQToVector3(rotVelCPB, BOriQ);

    // A few re-usables
    float mass_eff, beta, cnt_rad;
    float3 vrel_tan;
    float3 delta_tan = make_float3(delta_tan_x, delta_tan_y, delta_tan_z);

    // Normal force part
    {
        // The (total) relative linear velocity of A relative to B
        const float3 velB2A = (ALinVel + rotVelCPA) - (BLinVel + rotVelCPB);
        const float projection = dot(velB2A, B2A);
        vrel_tan = velB2A - projection * B2A;

        // Now we already have sufficient info to update contact history
        {
            delta_tan += ts * vrel_tan;
            const float disp_proj = dot(delta_tan, B2A);
            delta_tan -= disp_proj * B2A;
        }

        mass_eff = (AOwnerMass * BOwnerMass) / (AOwnerMass + BOwnerMass);

        // Contact radius (radial distance from contact center axis) called cnt_rad, computed from area
        constexpr float inv_pi = static_cast<float>(1.0 / deme::PI);
        constexpr float pi_sq = static_cast<float>(deme::PI_SQUARED);
        constexpr float tiny_f = static_cast<float>(DEME_TINY_FLOAT);
        cnt_rad = sqrtf(static_cast<float>(overlapArea) * inv_pi);
        const float Sn = 2.f * E_cnt * cnt_rad;

        const float loge = (CoR_cnt < tiny_f) ? logf(tiny_f) : logf(CoR_cnt);
        beta = loge / sqrtf(loge * loge + pi_sq);

        const float k_n = (2.f / 3.f) * Sn;
        const float gamma_n = (2.f * sqrtf(5.f / 6.f)) * beta * sqrtf(Sn * mass_eff);

        force += (k_n * static_cast<float>(overlapDepth) + gamma_n * projection) * B2A;
        // printf("normal force: %f, %f, %f\n", force.x, force.y, force.z);
    }

    // Relative rolling and spin generate equal-and-opposite direct contact couples.
    if (Crr_cnt > 0.f || Cspin_cnt > 0.f) {
        float3 omegaA = ARotVel, omegaB = BRotVel;
        applyOriQToVector3(omegaA, AOriQ);
        applyOriQToVector3(omegaB, BOriQ);
        // A negative ingredient means the producer could not resolve a requested rolling bound.
        if (Crr_cnt > 0.f && overlapDepth > 0.f && dot(force, B2A) > 0.f && rollingResistanceLength < 0.f) {
            DEME_ABORT_KERNEL(
                "Rolling resistance requires an intrinsic SetContactRadius or an absolute "
                "SetRollingResistanceLengthLimit; alternatively disable rolling-length bounds.\n");
        }
        const float3 resistance =
            contactResistanceTorque<float>(omegaA - omegaB, B2A, fmaxf(dot(force, B2A), 0.f), cnt_rad, overlapDepth,
                                           Crr_cnt, Cspin_cnt, rollingResistanceLength);
        A_only_torque += resistance;
        B_only_torque -= resistance;
    }

    // Tangential force part
    if (mu_cnt > 0.f) {
        const float kt = 8.f * G_cnt * cnt_rad;
        const float gt = -2.f * sqrtf(5.f / 3.f) * beta * sqrtf(mass_eff * kt);
        float3 tangent_force = -kt * delta_tan - gt * vrel_tan;
        const float ft = length(tangent_force);
        if (ft > DEME_TINY_FLOAT) {
            // Reverse-engineer to get tangential displacement
            const float ft_max = length(force) * mu_cnt;
            if (ft > ft_max) {
                tangent_force = (ft_max / ft) * tangent_force;
                delta_tan = (tangent_force + gt * vrel_tan) / (-kt);
            }
        } else {
            tangent_force = make_float3(0, 0, 0);
        }
        // Use force to collect tangent_force
        force += tangent_force;
        // printf("tangent force: %f, %f, %f\n", tangent_force.x, tangent_force.y, tangent_force.z);
    }

    // Finally, make sure we update those wildcards (in this case, contact history)
    delta_tan_x = delta_tan.x;
    delta_tan_y = delta_tan.y;
    delta_tan_z = delta_tan.z;
} else {
    // This is to be more rigorous. If in fact no physical contact, then contact wildcards (such as contact history)
    // should be cleared (they will also be automatically cleared if the contact is no longer detected).
    delta_tan_x = 0;
    delta_tan_y = 0;
    delta_tan_z = 0;
}
