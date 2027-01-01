// DEM device-side helper kernel collection

#ifndef DEME_HELPER_KERNELS_CUH
#define DEME_HELPER_KERNELS_CUH

#include "CUDAMathHelpers.cuh"
#include <cmath>
#if !defined(__CUDACC_RTC__)
    #include <stdexcept>
#endif
// If being statically compiled using CMake, then include DEM/Defines.h using relative path.
// Otherwise, use the angle bracket form for jitify to pick it up from the build dir.
#if __has_include("../DEM/Defines.h")
    #include "../DEM/Defines.h"
#else
    #include <DEM/Defines.h>
#endif

//   __device__ voxelID_t position2VoxelID

////////////////////////////////////////////////////////////////////////////////
// A few helper functions specific to DEM module
////////////////////////////////////////////////////////////////////////////////

// Resolve projected-contact RR length before invoking user force code. A negative value means that
// bounds were requested but neither intrinsic curvature nor an absolute limit supplies a finite scale.
// Validate in double precision and before narrowing: NaN must never evade the force model's sign check.
template <typename T>
inline __host__ __device__ T resolveRollingResistanceLength(T effective_radius,
                                                            T area,
                                                            T penetration,
                                                            T multiplier,
                                                            T absolute_max,
                                                            bool bounds_enabled = true) {
#if !defined(__CUDA_ARCH__)
    using std::isfinite;
#endif
    double result = 0.;
    const bool valid_inputs = isfinite(effective_radius) && isfinite(area) && isfinite(penetration) &&
                              isfinite(multiplier) && isfinite(absolute_max);
    if (valid_inputs && penetration > T(0)) {
        result = fmax(double(area), 0.) / (double(deme::PI) * double(penetration));
        if (bounds_enabled) {
            if (effective_radius <= T(0) && absolute_max <= T(0))
                return T(-1);
            if (effective_radius > T(0))
                result = fmin(result, double(multiplier) * double(effective_radius));
            if (absolute_max > T(0))
                result = fmin(result, double(absolute_max));
        }
    }
    const T length = T(result);
    if (!valid_inputs || !isfinite(result) || !isfinite(length)) {
#if defined(__CUDA_ARCH__)
        DEME_ABORT_KERNEL("Non-finite rollingResistanceLength: check contact geometry and rolling-length limits.\n");
#else
        throw std::runtime_error("Non-finite rollingResistanceLength");
#endif
    }
    return length;
}

// Dissipative contact couple on A. Inputs are global, n is a unit normal, and radius is the
// equivalent-area contact radius. Independent rolling/spinning laws approximate a finite patch;
// they do not model static moments or coupled sliding/twisting traction limits.
// Scalar and vector types are independent template parameters; float/float3 and double/double3
// retain their own arithmetic precision, including the regularization and moment scales.
template <typename T, typename V>
inline __host__ __device__ V contactResistanceTorque(const V& relative_omega,
                                                     const V& n,
                                                     T normal_load,
                                                     T radius,
                                                     T overlap,
                                                     T rolling,
                                                     T spinning,
                                                     T resolved_rolling_length) {
    if (overlap <= T(0) || normal_load <= T(0)) {
        return V{};
    }
    const V spin = dot(relative_omega, n) * n;
    const V roll = relative_omega - spin;
    // Linear regularization below 1e-3 rad/s avoids a discontinuous sign change at rest.
    // It is not a timestep-dependent stopping cap: explicit integration still needs a suitable timestep.
    constexpr T omega_regularization = T(1e-3);
    // The caller validates the length only when RR is active. Spin-only models need no rolling scale.
    const T rolling_moment = rolling > T(0) ? rolling * normal_load * resolved_rolling_length : T(0);
    const T spinning_moment = T(3.0 * deme::PI / 16.0) * fmax(spinning, T(0)) * normal_load * radius;
    return -(rolling_moment / fmax(length(roll), omega_regularization)) * roll -
           (spinning_moment / fmax(length(spin), omega_regularization)) * spin;
}

// Sign function
template <typename T1>
__host__ __device__ int sgn(const T1& val) {
    return (T1(0) < val) - (val < T1(0));
}

template <typename T1>
__host__ __device__ T1 dot3(const T1& x1, const T1& x2, const T1& x3, const T1& y1, const T1& y2, const T1& y3) {
    return x1 * y1 + x2 * y2 + x3 * y3;
}

template <typename T1>
__host__ __device__ bool isfinite3(const T1& v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

// Whether any component is non-zero (a NaN component counts as non-zero)
template <typename T1>
__host__ __device__ bool isNonZero3(const T1& v) {
    return v.x != 0.f || v.y != 0.f || v.z != 0.f;
}

// Integer division that rounds towards -infty
template <typename T1, typename T2>
__host__ __device__ T1 div_floor(const T1& a, const T2& b) {
    T1 res = a / b;
    T1 rem = a % b;
    // Correct division result downwards if up-rounding happened,
    // (for non-zero remainder of sign different than the divisor).
    T1 corr = (rem != 0 && ((rem < 0) != (b < 0)));
    return res - corr;
}

// Modulus that rounds towards -infty
template <typename T1, typename T2>
__host__ __device__ T1 mod_floor(const T1& a, const T2& b) {
    if (b < 0)  // you can check for b == 0 separately and do what you want
        return -mod_floor(-a, -b);
    T1 ret = a % b;
    if (ret < 0)
        ret += b;
    return ret;
}

// In an upper-triangular (including the diagonal part) matrix, given i and j, this function returns the index of the
// corresponding flatten-ed non-zero entries (col-major like in matlab). This function does not assume i <= j. It is
// used in locating masks that maps the contact between families.
template <typename T1>
__host__ __device__ T1 locateMaskPair(const T1& i, const T1& j) {
    if (i > j)
        return locateMaskPair(j, i);
    return (1 + j) * j / 2 + i;
}

// Magic function that converts an index of a flatten-ed upper-triangular matrix (EXCLUDING the diagonal) to its
// corresponding i and j. It is ROW-major. It is used to map contact pair numbers in a bin.
template <typename T1>
__host__ __device__ void recoverCntPair(T1& i, T1& j, const T1& ind, const T1& n) {
    i = n - 2 - (T1)(sqrt((float)(4 * n * (n - 1) - 7 - 8 * ind)) / 2.0 - 0.5);
    j = ind + i + 1 + (n - i) * ((n - i) - 1) / 2 - n * (n - 1) / 2;
}

// Make sure a T1 type triplet falls in a range, then output as T2 type
template <typename T1, typename T2>
__host__ __device__ T2 clampBetween3Comp(const T1& data, const T2& low, const T2& high) {
    T2 res;
    res.x = DEME_MIN(DEME_MAX(data.x, low.x), high.x);
    res.y = DEME_MIN(DEME_MAX(data.y, low.y), high.y);
    res.z = DEME_MIN(DEME_MAX(data.z, low.z), high.z);
    return res;
}

// Make sure a T1 type triplet falls in a range, then output as T2 type
template <typename T1, typename T2>
__host__ __device__ T2 clampBetween(const T1& data, const T2& low, const T2& high) {
    T2 res;
    res = DEME_MIN(DEME_MAX(data, low), high);
    return res;
}

// Chops a long ID (typically voxelID) into XYZ components
template <typename T1, typename T2>
__host__ __device__ void IDChopper(T1& X,
                                   T1& Y,
                                   T1& Z,
                                   const T2& ID,
                                   const unsigned char& nvXp2,
                                   const unsigned char& nvYp2) {
    X = ID & (((T1)1 << nvXp2) - 1);  // & operation here equals modulo
    Y = (ID >> nvXp2) & (((T1)1 << nvYp2) - 1);
    Z = (ID) >> (nvXp2 + nvYp2);
}

// Packs XYZ components back to a long ID (typically voxelID)
template <typename T1, typename T2>
__host__ __device__ void IDPacker(T1& ID,
                                  const T2& X,
                                  const T2& Y,
                                  const T2& Z,
                                  const unsigned char& nvXp2,
                                  const unsigned char& nvYp2) {
    ID = X;
    ID += Y << nvXp2;
    ID += Z << (nvXp2 + nvYp2);
}

// From a voxelID to (usually double-precision) xyz coordinate
template <typename T1, typename T2, typename T3>
__host__ __device__ void voxelIDToPosition(T1& X,
                                           T1& Y,
                                           T1& Z,
                                           const T2& ID,
                                           const T3& subPosX,
                                           const T3& subPosY,
                                           const T3& subPosZ,
                                           const unsigned char& nvXp2,
                                           const unsigned char& nvYp2,
                                           const T1& voxelSize,
                                           const T1& l) {
    T2 voxelIDX, voxelIDY, voxelIDZ;
    IDChopper<T2, T2>(voxelIDX, voxelIDY, voxelIDZ, ID, nvXp2, nvYp2);
    X = (T1)voxelIDX * voxelSize + (T1)subPosX * l;
    Y = (T1)voxelIDY * voxelSize + (T1)subPosY * l;
    Z = (T1)voxelIDZ * voxelSize + (T1)subPosZ * l;
}

// From xyz coordinate (usually double-precision) to voxelID
template <typename T1, typename T2, typename T3>
__host__ __device__ void positionToVoxelID(T1& ID,
                                           T2& subPosX,
                                           T2& subPosY,
                                           T2& subPosZ,
                                           const T3& X,
                                           const T3& Y,
                                           const T3& Z,
                                           const unsigned char& nvXp2,
                                           const unsigned char& nvYp2,
                                           const T3& voxelSize,
                                           const T3& l) {
    deme::voxelID_t voxelNumX = X / voxelSize;
    deme::voxelID_t voxelNumY = Y / voxelSize;
    deme::voxelID_t voxelNumZ = Z / voxelSize;
    subPosX = (X - (T3)voxelNumX * voxelSize) / l;
    subPosY = (Y - (T3)voxelNumY * voxelSize) / l;
    subPosZ = (Z - (T3)voxelNumZ * voxelSize) / l;

    ID = voxelNumX;
    ID += voxelNumY << nvXp2;
    ID += voxelNumZ << (nvXp2 + nvYp2);
}

template <typename T1, typename T2>
__host__ __device__ void
applyOriQToVector3(T1& X, T1& Y, T1& Z, const T2& Qw, const T2& Qx, const T2& Qy, const T2& Qz) {
    T1 oldX = X;
    T1 oldY = Y;
    T1 oldZ = Z;
    X = ((T2)2.0 * (Qw * Qw + Qx * Qx) - (T2)1.0) * oldX + ((T2)2.0 * (Qx * Qy - Qw * Qz)) * oldY +
        ((T2)2.0 * (Qx * Qz + Qw * Qy)) * oldZ;
    Y = ((T2)2.0 * (Qx * Qy + Qw * Qz)) * oldX + ((T2)2.0 * (Qw * Qw + Qy * Qy) - (T2)1.0) * oldY +
        ((T2)2.0 * (Qy * Qz - Qw * Qx)) * oldZ;
    Z = ((T2)2.0 * (Qx * Qz - Qw * Qy)) * oldX + ((T2)2.0 * (Qy * Qz + Qw * Qx)) * oldY +
        ((T2)2.0 * (Qw * Qw + Qz * Qz) - (T2)1.0) * oldZ;
}

template <typename T1, typename T2>
inline __host__ __device__ void applyOriQToVector3(T1& v, const T2& Q) {
    auto oldX = v.x;
    auto oldY = v.y;
    auto oldZ = v.z;
    const auto Qw = Q.w;
    const auto Qx = Q.x;
    const auto Qy = Q.y;
    const auto Qz = Q.z;
    v.x = (2 * (Qw * Qw + Qx * Qx) - 1) * oldX + (2 * (Qx * Qy - Qw * Qz)) * oldY + (2 * (Qx * Qz + Qw * Qy)) * oldZ;
    v.y = (2 * (Qx * Qy + Qw * Qz)) * oldX + (2 * (Qw * Qw + Qy * Qy) - 1) * oldY + (2 * (Qy * Qz - Qw * Qx)) * oldZ;
    v.z = (2 * (Qx * Qz - Qw * Qy)) * oldX + (2 * (Qy * Qz + Qw * Qx)) * oldY + (2 * (Qw * Qw + Qz * Qz) - 1) * oldZ;
}

template <typename T1, typename T2, typename T3>
__host__ __device__ void applyFrameTransformLocalToGlobal(T1& pos, const T2& vec, const T3& rot_Q) {
    applyOriQToVector3(pos, rot_Q);
    pos.x += vec.x;
    pos.y += vec.y;
    pos.z += vec.z;
}

template <typename T1>
__host__ __device__ T1 distSquared(const T1& x1, const T1& y1, const T1& z1, const T1& x2, const T1& y2, const T1& z2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2);
}

// Get the maginitude of a 3-component vector
template <typename T1>
__host__ __device__ T1 magVector3(T1& x, T1& y, T1& z) {
    return sqrt(x * x + y * y + z * z);
}

// Normalize a 3-component vector
template <typename T1>
__host__ __device__ void normalizeVector3(T1& x, T1& y, T1& z) {
    T1 magnitude = sqrt(x * x + y * y + z * z);
    // TODO: Think about whether this is safe
    // if (magnitude < DEME_TINY_FLOAT) {
    //     printf("Caution!\n");
    // }
    x /= magnitude;
    y /= magnitude;
    z /= magnitude;
}

// Calculate the centroid of a triangle
template <typename T1>
__host__ __device__ T1 triangleCentroid(const T1& p1, const T1& p2, const T1& p3) {
    return (p1 + p2 + p3) / 3.;
}

// Calculate the incenter of a triangle
template <typename T1>
__host__ __device__ T1 triangleIncenter(const T1& p1, const T1& p2, const T1& p3) {
    float a = length(p2 - p3);
    float b = length(p1 - p3);
    float c = length(p1 - p2);
    T1 res;
    res.x = (a * p1.x + b * p2.x + c * p3.x) / (a + b + c);
    res.y = (a * p1.y + b * p2.y + c * p3.y) / (a + b + c);
    res.z = (a * p1.z + b * p2.z + c * p3.z) / (a + b + c);
    return res;
}

// Hamilton product of 2 quaternions
template <typename T1, typename T2, typename T3>
__host__ __device__ void HamiltonProduct(T1& A,
                                         T1& B,
                                         T1& C,
                                         T1& D,
                                         const T2 a1,
                                         const T2 b1,
                                         const T2 c1,
                                         const T2 d1,
                                         const T3 a2,
                                         const T3 b2,
                                         const T3 c2,
                                         const T3 d2) {
    A = a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2;
    B = a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2;
    C = a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2;
    D = a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2;
}

// Compute the binID for a point in space
template <typename T1>
inline __host__ __device__ T1 getPointBinID(const double& X,
                                            const double& Y,
                                            const double& Z,
                                            const double& inv_binSize,
                                            const T1& nbX,
                                            const T1& nbY) {
    T1 binIDX = X * inv_binSize;
    T1 binIDY = Y * inv_binSize;
    T1 binIDZ = Z * inv_binSize;
    return binIDX + binIDY * nbX + binIDZ * nbX * nbY;
}

// Compute the binID using its indices in X, Y and Z directions
template <typename T1>
__host__ __device__ T1
binIDFrom3Indices(const T1& X, const T1& Y, const T1& Z, const T1& nbX, const T1& nbY, const T1& nbZ) {
    if ((X < nbX) && (Y < nbY) && (Z < nbZ)) {
        return X + Y * nbX + Z * nbX * nbY;
    } else {
        return deme::NULL_BINID;
    }
}

inline __host__ __device__ bool near_edge(float b) {
    const float k = floorf(b);
    const float d = fminf(b - k, (k + 1.0f) - b);
    const float tau = 8.0f * fmaxf(fabsf(b) * 1.1920929e-7f, 1.1920929e-7f);
    return d <= tau;
}

// Computes the inclusive [imin, imax] bin range (clamped to [0, nb - 1]) along one axis with a fast
// FP32 path and an FP64 fallback near bin boundaries.
inline __host__ __device__ deme::AxisBounds axis_bounds(double p, double r, int nb, double invBinSize) {
    const float invBinF = (float)invBinSize;
    const float pF = (float)p;
    const float rF = (float)r;
    const float bPlusF = fmaf(rF, invBinF, pF * invBinF);
    const float bMinusF = (pF - rF) * invBinF;
    if (!(near_edge(bPlusF) || near_edge(bMinusF))) {
        int imax = (int)fminf(bPlusF, (float)(nb - 1));
        int imin = (int)fmaxf(bMinusF, 0.0f);
        if (imax < imin) {
            return {0, -1};
        }
        return {imin, imax};
    }

    const double bPlusD = fma(r, invBinSize, p * invBinSize);
    const double bMinusD = (p - r) * invBinSize;
    const int imax = (int)fmin(bPlusD, (double)(nb - 1));
    const int imin = (int)fmax(bMinusD, 0.0);
    if (imax < imin) {
        return {0, -1};
    }
    return {imin, imax};
}

inline __host__ __device__ deme::contact_t checkSphereContactOverlapAndBin(const double& XA,
                                                                           const double& YA,
                                                                           const double& ZA,
                                                                           const double& radA,
                                                                           const double& XB,
                                                                           const double& YB,
                                                                           const double& ZB,
                                                                           const double& radB,
                                                                           const double& invBinSize,
                                                                           const deme::binID_t& nbX,
                                                                           const deme::binID_t& nbY,
                                                                           double& overlapDepth,
                                                                           deme::binID_t& binID) {
    const float xA = (float)XA;
    const float yA = (float)YA;
    const float zA = (float)ZA;
    const float xB = (float)XB;
    const float yB = (float)YB;
    const float zB = (float)ZB;
    const float dx = xA - xB;
    const float dy = yA - yB;
    const float dz = zA - zB;
    const float dist2f = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
    const float rsumf = (float)radA + (float)radB;
    const float r2f = rsumf * rsumf;
    if (dist2f > r2f) {
        overlapDepth = 0.0;
        binID = (deme::binID_t)0;
        return deme::NOT_A_CONTACT;
    }

    float nx;
    float ny;
    float nz;
    float distf = 0.0f;
    if (dist2f > 0.0f) {
        distf = sqrtf(dist2f);
        const float invd = 1.0f / distf;
        nx = dx * invd;
        ny = dy * invd;
        nz = dz * invd;
    } else {
        nx = 1.0f;
        ny = 0.0f;
        nz = 0.0f;
    }

    const float overlapF = rsumf - distf;
    const float stepF = (float)radB - 0.5f * overlapF;
    const float CPXf = fmaf(stepF, nx, xB);
    const float CPYf = fmaf(stepF, ny, yB);
    const float CPZf = fmaf(stepF, nz, zB);

    const float invF = (float)invBinSize;
    const float bxF = CPXf * invF;
    const float byF = CPYf * invF;
    const float bzF = CPZf * invF;
    if (!(near_edge(bxF) || near_edge(byF) || near_edge(bzF))) {
        const deme::binID_t ix = (deme::binID_t)bxF;
        const deme::binID_t iy = (deme::binID_t)byF;
        const deme::binID_t iz = (deme::binID_t)bzF;
        binID = ix + iy * nbX + iz * nbX * nbY;
        overlapDepth = (double)overlapF;
        return deme::SPHERE_SPHERE_CONTACT;
    }

    const double centerDist2 = distSquared<double>(XA, YA, ZA, XB, YB, ZB);
    overlapDepth = radA + radB - sqrt(centerDist2);
    const double CPXd = XB + (radB - overlapDepth * 0.5) * nx;
    const double CPYd = YB + (radB - overlapDepth * 0.5) * ny;
    const double CPZd = ZB + (radB - overlapDepth * 0.5) * nz;
    const deme::binID_t ix = (deme::binID_t)(CPXd * invBinSize);
    const deme::binID_t iy = (deme::binID_t)(CPYd * invBinSize);
    const deme::binID_t iz = (deme::binID_t)(CPZd * invBinSize);
    binID = ix + iy * nbX + iz * nbX * nbY;
    return deme::SPHERE_SPHERE_CONTACT;
}

// This utility function returns the normal to the triangular face defined by
// the vertices A, B, and C. The face is assumed to be non-degenerate.
// Note that order of vertices is important!
template <typename T1>
__host__ __device__ T1 face_normal(const T1& A, const T1& B, const T1& C) {
    return normalize(cross(B - A, C - A));
}

// Binary search on GPU, which is probably quite divergent... use if absolutely needs to
// T2 must be a singed type
template <typename T1, typename T2>
__host__ __device__ bool cuda_binary_search(T1* A, const T1& val, T2 imin, T2 imax, T2& res) {
    while (imax >= imin) {
        T2 imid = imin + (imax - imin) / 2;
        if (val == A[imid]) {
            res = imid;
            return true;
        } else if (val > A[imid]) {
            imin = imid + 1;
        } else {
            imax = imid - 1;
        }
    }

    return false;
}
template <typename T1, typename T2>
__host__ __device__ bool cuda_binary_search(T1* A, const T1& val, T2 imin, T2 imax) {
    while (imax >= imin) {
        T2 imid = imin + (imax - imin) / 2;
        if (val == A[imid]) {
            return true;
        } else if (val > A[imid]) {
            imin = imid + 1;
        } else {
            imax = imid - 1;
        }
    }

    return false;
}

/**
 * Template arguments:
 *   - T1: the floating point accuracy level for the point coordinates
 *
 * Basic idea: calculate a vector that goes from B to A, and pack it as a float3
 *
 */
template <typename T1>
__host__ __device__ float3
vectorAB(const T1& AX, const T1& AY, const T1& AZ, const T1& BX, const T1& BY, const T1& BZ) {
    return make_float3(AX - BX, AY - BY, AZ - BZ);
}

/**
 * Template arguments:
 *   - T1: the floating point accuracy level for the point coordinate and the frame O coordinate
 *
 * Basic idea: calculate a point's (typically contact point) local coordinate in a specific frame, then return as a
 * float3
 *
 */
template <typename T1>
__host__ __device__ float3 findLocalCoord(const T1& X,
                                          const T1& Y,
                                          const T1& Z,
                                          const T1& Ox,
                                          const T1& Oy,
                                          const T1& Oz,
                                          const deme::oriQ_t& oriQw,
                                          const deme::oriQ_t& oriQx,
                                          const deme::oriQ_t& oriQy,
                                          const deme::oriQ_t& oriQz) {
    float locX, locY, locZ;
    locX = X - Ox;
    locY = Y - Oy;
    locZ = Z - Oz;
    // To find the contact point in the local (body) frame, just apply inverse quaternion to OP vector in global frame
    applyOriQToVector3<float, deme::oriQ_t>(locX, locY, locZ, oriQw, -oriQx, -oriQy, -oriQz);
    return make_float3(locX, locY, locZ);
}

/// Calculate the contact params based on the 2 contact material types given
template <typename T1>
__host__ __device__ void matProxy2ContactParam(T1& E_eff,
                                               T1& G_eff,
                                               const T1& Y1,
                                               const T1& nu1,
                                               const T1& Y2,
                                               const T1& nu2) {
    T1 invE = ((T1)1 - nu1 * nu1) / Y1 + ((T1)1 - nu2 * nu2) / Y2;
    E_eff = (T1)1 / invE;
    T1 invG = (T1)2 * ((T1)2 - nu1) * ((T1)1 + nu1) / Y1 + (T1)2 * ((T1)2 - nu2) * ((T1)1 + nu2) / Y2;
    G_eff = (T1)1 / invG;
}

/// Calculate the contact params based on the 2 contact material types given (no-tangent version)
template <typename T1>
__host__ __device__ void matProxy2ContactParam(T1& E_eff, const T1& Y1, const T1& nu1, const T1& Y2, const T1& nu2) {
    T1 invE = ((T1)1 - nu1 * nu1) / Y1 + ((T1)1 - nu2 * nu2) / Y2;
    E_eff = (T1)1 / invE;
}

// Singed distance from a point to a plane defined by a point and a normal vector
template <typename T1, typename T2>
__host__ __device__ T1 planeSignedDistance(const T2& point, const T2& planePoint, const float3& planeNormal) {
    // The distance is positive if the point is above the plane, and negative if below
    // The distance is 0 if the point is on the plane
    return (T1)(dot(point - planePoint, planeNormal));
}

// Radial distance vector from cylinder axis to a point
template <typename T1>
__host__ __device__ T1 cylRadialDistanceVec(const T1& point, const T1& cylPoint, const float3& cylDir) {
    // Projection of the point onto the cylinder axis
    float proj_dist = dot(point - cylPoint, cylDir);
    // Radial vector from cylinder center to point
    T1 radial_vec = point - (cylPoint + to_real3<float3, T1>(proj_dist * cylDir));
    return radial_vec;
}

/// Takes in a triangle ID and figures out an SD AABB for broadphase use
inline __device__ void boundingBoxIntersectBin(deme::binID_t* L,
                                               deme::binID_t* U,
                                               const float3& vA,
                                               const float3& vB,
                                               const float3& vC,
                                               deme::DEMSimParams* simParams) {
    float3 min_pt;
    min_pt.x = DEME_MIN(vA.x, DEME_MIN(vB.x, vC.x));
    min_pt.y = DEME_MIN(vA.y, DEME_MIN(vB.y, vC.y));
    min_pt.z = DEME_MIN(vA.z, DEME_MIN(vB.z, vC.z));

    // Enlarge bounding box, so that no triangle lies right between 2 layers of bins
    min_pt -= (float)DEME_BIN_ENLARGE_RATIO_FOR_FACETS * (float)simParams->dyn.binSize;
    // A point on a mesh can be out of the simulation world. In this case, becasue we only need to detect contacts
    // inside the simulation world, so we just clamp out the bins that are outside the simulation world.
    int3 min_bin =
        clampBetween3Comp<float3, int3>(min_pt * (float)simParams->dyn.inv_binSize, make_int3(0, 0, 0),
                                        make_int3(simParams->nbX - 1, simParams->nbY - 1, simParams->nbZ - 1));

    float3 max_pt;
    max_pt.x = DEME_MAX(vA.x, DEME_MAX(vB.x, vC.x));
    max_pt.y = DEME_MAX(vA.y, DEME_MAX(vB.y, vC.y));
    max_pt.z = DEME_MAX(vA.z, DEME_MAX(vB.z, vC.z));

    max_pt += (float)DEME_BIN_ENLARGE_RATIO_FOR_FACETS * (float)simParams->dyn.binSize;
    int3 max_bin =
        clampBetween3Comp<float3, int3>(max_pt * (float)simParams->dyn.inv_binSize, make_int3(0, 0, 0),
                                        make_int3(simParams->nbX - 1, simParams->nbY - 1, simParams->nbZ - 1));

    L[0] = min_bin.x;
    L[1] = min_bin.y;
    L[2] = min_bin.z;

    U[0] = max_bin.x;
    U[1] = max_bin.y;
    U[2] = max_bin.z;
}

// Helper function to convert double to float3 for storage
// Note: This conversion depends on platform endianness. On little-endian systems (standard for x86/x64 and NVIDIA
// GPUs), the least significant bytes of the double are stored in f[0] and most significant in f[1]. This is consistent
// across the same architecture, ensuring proper round-trip conversion when reading back the data in follow-up kernels.
// This assumes sizeof(double) == 2 * sizeof(float), which is verified by static_assert.
inline __device__ float3 doubleToFloat3Storage(double value) {
    static_assert(
        sizeof(double) == 2 * sizeof(float),
        "Double must be exactly twice the size of float on this system for this conversion to work correctly.");
    union {
        double d;
        float f[2];
    } converter;
    converter.d = value;
    return make_float3(converter.f[0], converter.f[1], 0.0f);
}

// Helper function to extract double from float3 storage
// This is the reverse operation of doubleToFloat3Storage
inline __device__ double float3StorageToDouble(const float3& storage) {
    static_assert(
        sizeof(double) == 2 * sizeof(float),
        "Double must be exactly twice the size of float on this system for this conversion to work correctly.");
    union {
        double d;
        float f[2];
    } converter;
    converter.f[0] = storage.x;
    converter.f[1] = storage.y;
    return converter.d;
}

#if defined(__CUDACC__) || defined(__CUDACC_RTC__) || defined(__HIPCC__)
// Direct non-zero-guarded atomic accumulation of linear and angular acceleration onto an owner.
inline __device__ void atomicAddOwnerAccDirect(deme::DEMDataDT* granData,
                                               deme::bodyID_t owner,
                                               const float3& linAcc,
                                               const float3& angAcc) {
    // Read all pointers before the first atomic. The compiler cannot move a load across an atomic, so reading each one
    // where it is used would make every atomic wait for its own load.
    float* const aX = granData->aX;
    float* const aY = granData->aY;
    float* const aZ = granData->aZ;
    float* const alphaX = granData->alphaX;
    float* const alphaY = granData->alphaY;
    float* const alphaZ = granData->alphaZ;
    if (isNonZero3(linAcc)) {
        atomicAdd(aX + owner, linAcc.x);
        atomicAdd(aY + owner, linAcc.y);
        atomicAdd(aZ + owner, linAcc.z);
    }
    if (isNonZero3(angAcc)) {
        atomicAdd(alphaX + owner, angAcc.x);
        atomicAdd(alphaY + owner, angAcc.y);
        atomicAdd(alphaZ + owner, angAcc.z);
    }
}

    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
// Reduce (linAcc, angAcc) across all active lanes in the current CUDA warp sharing the same `owner`.
// Uses __activemask() + __match_any_sync() so arbitrary lane divergence, partial tail blocks, and
// early returns remain deadlock-free under Volta+ independent thread scheduling.
// Returns the group size on the single elected leader lane for each owner peer group, which then holds
// the group's sums; returns 0 on non-leader lanes (which have already contributed their values).
inline __device__ unsigned int reduceOwnerAccInWarp(deme::bodyID_t owner, float3& linAcc, float3& angAcc) {
    const unsigned int active = __activemask();
    const unsigned int peers = __match_any_sync(active, owner);
    const unsigned int laneId = threadIdx.x % DEME_CUDA_WARP_SIZE;

    if (peers == (1u << laneId)) {
        return 1u;
    }

        // 5-step bottom-up binary-tree reduction over the arbitrary peer subset `peers`.
        // Within each 2*w-aligned chunk, the lowest active lane in the upper w-half sends its partial sum
        // to the active lanes in the lower w-half. Disjoint peer groups never read across each other.
        #pragma unroll
    for (unsigned int w = 1u; w < DEME_CUDA_WARP_SIZE; w <<= 1u) {
        const unsigned int chunkBase = laneId & ~(2u * w - 1u);
        const unsigned int halfMask = (1u << w) - 1u;
        const unsigned int hiMask = peers & (halfMask << (chunkBase + w));
        const unsigned int hiLeader = (hiMask != 0u) ? static_cast<unsigned int>(__ffs(hiMask) - 1) : laneId;

        const float3 hiLin = make_float3(__shfl_sync(peers, linAcc.x, hiLeader), __shfl_sync(peers, linAcc.y, hiLeader),
                                         __shfl_sync(peers, linAcc.z, hiLeader));
        const float3 hiAng = make_float3(__shfl_sync(peers, angAcc.x, hiLeader), __shfl_sync(peers, angAcc.y, hiLeader),
                                         __shfl_sync(peers, angAcc.z, hiLeader));

        // Only the first peer in this chunk is read at later stages. Lower lanes can all update
        // their private sums, saving the search for the first peer in the lower half.
        if (hiMask != 0u && (laneId & w) == 0u) {
            linAcc += hiLin;
            angAcc += hiAng;
        }
    }

    const unsigned int leader = static_cast<unsigned int>(__ffs(peers) - 1);
    return (laneId == leader) ? static_cast<unsigned int>(__popc(peers)) : 0u;
}
    #endif

// Uniform warp-reduced atomic acceleration accumulation (applies identically to all owners:
// dynamic or fixed, tracked or untracked). Skips zero contributions and coalesces high fan-in
// contacts within each warp before issuing global atomicAdd.
inline __device__ void atomicAddOwnerAccWarpReduced(deme::DEMDataDT* granData,
                                                    deme::bodyID_t owner,
                                                    float3 linAcc,
                                                    float3 angAcc) {
    if (!isNonZero3(linAcc) && !isNonZero3(angAcc)) {
        return;
    }

    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (reduceOwnerAccInWarp(owner, linAcc, angAcc) == 0u) {
        return;
    }
    #endif
    atomicAddOwnerAccDirect(granData, owner, linAcc, angAcc);
}

// Same accumulation with a second, block-level stage: an owner that fills most of a warp is staged in shared
// memory and merged across the block, so up to 256+ contacts collapse onto a single atomicAdd.
// Every thread of a (1-D) block must call this; threads without a contribution pass zeros.
inline __device__ void atomicAddOwnerAccBlockReduced(deme::DEMDataDT* granData,
                                                     deme::bodyID_t owner,
                                                     float3 linAcc,
                                                     float3 angAcc) {
    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    // Shared staging table for warp-dominant hot owners (more than half of the warp's lanes match;
    // by the pigeonhole principle at most one owner per warp can exceed half the warp).
    constexpr unsigned int MAX_WARPS = DEME_MAX_THREADS_PER_BLOCK / DEME_CUDA_WARP_SIZE;
    __shared__ deme::bodyID_t s_hotOwner[MAX_WARPS];
    __shared__ float3 s_hotLin[MAX_WARPS];
    __shared__ float3 s_hotAng[MAX_WARPS];
    const unsigned int warpId = threadIdx.x / DEME_CUDA_WARP_SIZE;

    // Until the block barrier below, a warp only touches its own slot, so a warp barrier orders reset and staging.
    if (threadIdx.x % DEME_CUDA_WARP_SIZE == 0u) {
        s_hotOwner[warpId] = deme::NULL_BODYID;
    }
    __syncwarp();

    bool stagedHot = false;
    if (isNonZero3(linAcc) || isNonZero3(angAcc)) {
        const unsigned int peerCount = reduceOwnerAccInWarp(owner, linAcc, angAcc);
        if (peerCount > DEME_CUDA_WARP_SIZE / 2) {
            s_hotOwner[warpId] = owner;
            s_hotLin[warpId] = linAcc;
            s_hotAng[warpId] = angAcc;
            stagedHot = true;
        } else if (peerCount > 0u) {
            atomicAddOwnerAccDirect(granData, owner, linAcc, angAcc);
        }
    }

    if (__syncthreads_or(stagedHot)) {
        if (threadIdx.x == 0u) {
            const unsigned int numWarps = (blockDim.x + DEME_CUDA_WARP_SIZE - 1) / DEME_CUDA_WARP_SIZE;
            for (unsigned int i = 0u; i < numWarps; ++i) {
                const deme::bodyID_t hotOwner = s_hotOwner[i];
                if (hotOwner == deme::NULL_BODYID) {
                    continue;
                }
                float3 sumLin = s_hotLin[i];
                float3 sumAng = s_hotAng[i];
                #pragma unroll 1
                for (unsigned int j = i + 1u; j < numWarps; ++j) {
                    if (s_hotOwner[j] == hotOwner) {
                        sumLin += s_hotLin[j];
                        sumAng += s_hotAng[j];
                        s_hotOwner[j] = deme::NULL_BODYID;
                    }
                }
                atomicAddOwnerAccDirect(granData, hotOwner, sumLin, sumAng);
            }
        }
        // The next call resets the table, so wait until thread 0 has finished reading it.
        __syncthreads();
    }
    #else
    atomicAddOwnerAccDirect(granData, owner, linAcc, angAcc);
    #endif
}
#endif  // defined(__CUDACC__) || defined(__CUDACC_RTC__) || defined(__HIPCC__)

#endif
