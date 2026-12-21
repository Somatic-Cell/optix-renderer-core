#pragma once
// EON importance sampling proposal. C++17 / CUDA, no table, no external library.
// Coefficients fitted to Somatic-Cell/atsd-experiments 0ba59a88, run e389de.
// ATC-5 T0 Safe only. NOT a fit to the EON reflectance itself.
// All directions are unit vectors pointing away from the surface.
// Public local frame: normal +z, x/y any orthonormal tangent pair.
// Sampling requires two independent uniform numbers in [0,1).
#if !defined(__CUDACC_RTC__)
#include <math.h>
#endif
#if defined(__CUDACC_RTC__)
#define EON_ATC5_FN __device__ __forceinline__
#elif defined(__CUDACC__)
#define EON_ATC5_FN __host__ __device__ __forceinline__
#else
#define EON_ATC5_FN inline
#endif

namespace eon_atc5 {
struct Vec3 { float x, y, z; };
struct Coeff {
    float A, B, b, cx, cz;
    // Sixth physical coefficient, fixed by construction. No runtime storage.
    static constexpr float t = 0.0f;
};
struct Sample { Vec3 wi; float pdf; };
struct Proposal {
    Coeff c;
    float ex, ey;    // direction of the projection of wo in local tangent coordinates
    float Z, scale;  // conditioned cosine mass, 1 / (pi * Z * A * B)
};

namespace detail {
EON_ATC5_FN float inv_length(float l2) {
#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)
    return rsqrtf(l2);
#else
    return 1.0f / sqrtf(l2);
#endif
}
} // namespace detail

// r is EON roughness in [0,1], not r*r. mu = dot(Ns,wo) in (0,1].
// Only the coefficient query saturates at cos(89.999 degrees).
// 43 fitted scalar constants. C1 belongs to EON. The shift c is before M.
EON_ATC5_FN Coeff coefficients(float r, float mu) {
    const float m = fminf(1.0f, fmaxf(1.745329252e-5f, mu));
    const float w = 1.0f - m;
    const float C1 = 0.28779340921f;
    const float a = r*(1.0f+C1)/(1.0f+C1*r);
    const float h = fmaxf(0.0f, 0.48689433f+r*(-0.19017844f+0.03666344f*r)-m);
    const float P = 0.1615481011f+r*(-0.2117016523f+0.06789624837f*r)
                  + m*(-0.1084835637f+0.06059911513f*r-0.01720383886f*m);
    const float U = -0.05024230f+w*(0.01208072f+w*(0.32479324f-0.04856144f*w))
                  + a*(0.00319892f-0.06273359f*w)
                  + h*(-0.27154718f+h*(-0.45232601f-1.11090795f*h)
                  + a*(0.10274223f-1.12161788f*h));
    const float V = 0.19548519f+h*(0.27080575f+0.69099561f*h)
                  + a*(-0.03719657f+0.79634601f*h);
    const float Q = 1.0f+m*(-1.68051843f+m*2.14375206f);
    const float Pb = -0.46977329f+m*(1.09673720f+m*(-0.81447074f+0.19324472f*m))
                   + a*(0.05075266f+m*(-0.07544975f-0.03858266f*m)-0.00305708f*h);
    const float Px = 0.76441555f+m*(-1.59151557f+m*(1.57289973f-0.37148538f*m))
                   + a*(-0.06355710f+m*(0.13481987f-0.02194343f*m)-0.01087251f*h);
    const float S = 1.0f+a*U;
    const float d = 0.5f*r*(w*(1.0f+m))*P;
    const float k = a*sqrtf(w*(1.0f+m))/Q;
    return {S+d, S-d, k*Pb, k*Px, -a*h*fmaxf(0.0f,V)};
}

// Prepare once at a scattering vertex. Call only for wo.z > 0.
// If using an existing view-aligned frame, pass wo = (sin(theta_o), 0, cos(theta_o)).
EON_ATC5_FN Proposal prepare(float r, Vec3 wo) {
    const Coeff c = coefficients(r,wo.z);
    const float l2 = wo.x*wo.x + wo.y*wo.y;
    float ex = 1.0f, ey = 0.0f;
    if (l2 >= 1.17549435e-38f && wo.z < 1.0f) {
        const float il = detail::inv_length(l2);
        ex = wo.x*il;
        ey = wo.y*il;
    }
    const float Z = (1.0f-c.cz)*(1.0f+c.cz);
    return {c, ex, ey, Z, 0.31830988618379067154f/(Z*c.A*c.B)};
}

// Conditional disk sampler. Returns local wi and its solid-angle density.
// r0 in [0,1) must exclude 1, including after integer-to-float conversion.
// The upper clamp only handles a rounded endpoint from an RNG giving (0,1].
EON_ATC5_FN Sample sample(const Proposal& p, float r0, float r1) {
    const Coeff& c = p.c;
    const float u = fminf(r0, 0.999999940395355224609375f);
    const float phi = 6.28318530717958647693f*r1;
    float sn, cs;
#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)
    sincosf(phi, &sn, &cs);
#else
    sn = sinf(phi);
    cs = cosf(phi);
#endif
    const float R = sqrtf(p.Z*u);
    const float x = R*cs, y = R*sn;
    const float a = p.Z*(1.0f-u);
    const float z = sqrtf(c.cz*c.cz+a);
    const float fz = a/(z-c.cz); // z+cz, without horizon cancellation
    const float fx = c.A*(x+c.cx)+c.b*fz;
    const float fy = c.B*y;
    const float l2 = fx*fx + fy*fy + fz*fz;
    const float il = detail::inv_length(l2);
    const float q = p.scale*z*l2*(l2*il)/(1.0f + c.cx*x + c.cz*z);
    return {{(p.ex*fx-p.ey*fy)*il, (p.ey*fx+p.ex*fy)*il, fz*il}, q};
}

// Density in sr^-1 for any LOCAL unit wi, including an NEE light direction.
// The open upper hemisphere is the renderer domain. Assign zero on its rim.
EON_ATC5_FN float pdf(const Proposal& p, Vec3 wi) {
    if (wi.z <= 0.0f) return 0.0f;
    const Coeff& c = p.c;
    const float X = p.ex*wi.x + p.ey*wi.y;
    const float Y = p.ex*wi.y - p.ey*wi.x;
    const float x = (X-c.b*wi.z)/c.A, y = Y/c.B, z = wi.z;
    const float l2 = x*x+y*y+z*z;
    const float d = c.cx*x + c.cz*z;
    const float delta = p.Z - c.cx*c.cx;
    const float D = sqrtf(d*d + delta*l2);
    const float lambda = (d < 0.0f) ? delta/(D-d) : (D+d)/l2;
    return p.scale*(lambda*z-c.cz)*lambda*lambda/D;
}
} // namespace eon_atc5
#undef EON_ATC5_FN
