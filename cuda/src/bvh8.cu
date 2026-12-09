#include "fcd_internal.cuh"

namespace fcd {

// Hardware IEEE-754 directed FP32->FP16 rounding: strictly conservative bounds
// (`float(roundDownHalf(x)) <= x` and `float(roundUpHalf(x)) >= x` for all finite cloth coords).
__device__ __forceinline__ __half roundDownHalf(float v) {
    return __float2half_rd(v);
}

__device__ __forceinline__ __half roundUpHalf(float v) {
    return __float2half_ru(v);
}

__device__ __forceinline__ __half2 roundDownHalf2(float a, float b) {
    return __halves2half2(__float2half_rd(a), __float2half_rd(b));
}

__device__ __forceinline__ __half2 roundUpHalf2(float a, float b) {
    return __halves2half2(__float2half_ru(a), __float2half_ru(b));
}

__device__ __forceinline__ float bvhTriDistSq(float3 a, float3 b, float3 c, float3 p) {
    float collapsedD2;
    if (collapsedTriDistSq(a, b, c, p, collapsedD2)) return collapsedD2;

    const float3 ab = f3_sub(b, a);
    const float3 ac = f3_sub(c, a);
    const float3 ap = f3_sub(p, a);
    const float d1 = f3_dot(ab, ap), d2 = f3_dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return f3_dot(ap, ap);

    const float3 bp = f3_sub(p, b);
    const float d3 = f3_dot(ab, bp), d4 = f3_dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return f3_dot(bp, bp);

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float3 diff = f3_fma(ab, -(d1 / (d1 - d3)), ap);
        return f3_dot(diff, diff);
    }

    const float3 cp = f3_sub(p, c);
    const float d5 = f3_dot(ab, cp), d6 = f3_dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return f3_dot(cp, cp);

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float3 diff = f3_fma(ac, -(d2 / (d2 - d6)), ap);
        return f3_dot(diff, diff);
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const float3 diff = f3_fma(f3_sub(c, b), -w, bp);
        return f3_dot(diff, diff);
    }

    const float denom = 1.0f / (va + vb + vc);
    const float3 diff = f3_fma(ac, -(vc * denom), f3_fma(ab, -(vb * denom), ap));
    return f3_dot(diff, diff);
}

__device__ __forceinline__ float bvhTriDistSqBounded(float3 a, float3 b, float3 c, float3 p, float r2) {
    float collapsedD2;
    if (collapsedTriDistSq(a, b, c, p, collapsedD2)) return collapsedD2;

    const float3 ap = f3_sub(p, a);
    const float3 ab = f3_sub(b, a);
    const float3 ac = f3_sub(c, a);
    const float3 n = f3_cross(ab, ac);
    const float dPlane = f3_dot(ap, n);
    const float nn = f3_dot(n, n);
    if (dPlane * dPlane > r2 * nn) return 1.0e20f;

    const float d1 = f3_dot(ab, ap), d2 = f3_dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return f3_dot(ap, ap);

    const float3 bp = f3_sub(p, b);
    const float d3 = f3_dot(ab, bp), d4 = f3_dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return f3_dot(bp, bp);

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float3 diff = f3_fma(ab, -(d1 / (d1 - d3)), ap);
        return f3_dot(diff, diff);
    }

    const float3 cp = f3_sub(p, c);
    const float d5 = f3_dot(ab, cp), d6 = f3_dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return f3_dot(cp, cp);

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float3 diff = f3_fma(ac, -(d2 / (d2 - d6)), ap);
        return f3_dot(diff, diff);
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const float3 diff = f3_fma(f3_sub(c, b), -w, bp);
        return f3_dot(diff, diff);
    }
    return (nn > 0.0f) ? (dPlane * dPlane / nn) : bvhTriDistSq(a, b, c, p);
}

__device__ __forceinline__ float bvhEdgeDistSqFast(
    float3 p1, float3 d1, float a, float invA, float3 p2, float3 q2
) {
    const float3 r = f3_sub(p1, p2);
    const float3 d2 = f3_sub(q2, p2);
    const float e = f3_dot(d2, d2);
    const float b = f3_dot(d1, d2);
    const float c = f3_dot(d1, r);
    const float f = f3_dot(d2, r);
    const float denom = fmaf(a, e, -(b * b));
    float s = (denom > 1.0e-12f * a * e) ? clamp01(fmaf(b, f, -(c * e)) / denom) : 0.0f;
    const float tNum = fmaf(b, s, f);
    float t;
    if (tNum <= 0.0f) {
        t = 0.0f;
        s = clamp01(-c * invA);
    } else if (tNum >= e) {
        t = 1.0f;
        s = clamp01((b - c) * invA);
    } else {
        t = tNum / e;
    }
    const float3 diff = f3_sub(f3_fma(d1, s, r), f3_mul(d2, t));
    return f3_dot(diff, diff);
}

__device__ __forceinline__ void bvh8PackNode(
    Bvh8Node& dst,
    const float3* sLo,
    const float3* sHi,
    uint32_t base,
    float3& outLo,
    float3& outHi
) {
    const float3 lo0 = sLo[base + 0u], hi0 = sHi[base + 0u];
    const float3 lo1 = sLo[base + 1u], hi1 = sHi[base + 1u];
    const float3 lo2 = sLo[base + 2u], hi2 = sHi[base + 2u];
    const float3 lo3 = sLo[base + 3u], hi3 = sHi[base + 3u];
    const float3 lo4 = sLo[base + 4u], hi4 = sHi[base + 4u];
    const float3 lo5 = sLo[base + 5u], hi5 = sHi[base + 5u];
    const float3 lo6 = sLo[base + 6u], hi6 = sHi[base + 6u];
    const float3 lo7 = sLo[base + 7u], hi7 = sHi[base + 7u];

    dst.minX[0] = roundDownHalf2(lo0.x, lo1.x);
    dst.minX[1] = roundDownHalf2(lo2.x, lo3.x);
    dst.minX[2] = roundDownHalf2(lo4.x, lo5.x);
    dst.minX[3] = roundDownHalf2(lo6.x, lo7.x);

    dst.minY[0] = roundDownHalf2(lo0.y, lo1.y);
    dst.minY[1] = roundDownHalf2(lo2.y, lo3.y);
    dst.minY[2] = roundDownHalf2(lo4.y, lo5.y);
    dst.minY[3] = roundDownHalf2(lo6.y, lo7.y);

    dst.minZ[0] = roundDownHalf2(lo0.z, lo1.z);
    dst.minZ[1] = roundDownHalf2(lo2.z, lo3.z);
    dst.minZ[2] = roundDownHalf2(lo4.z, lo5.z);
    dst.minZ[3] = roundDownHalf2(lo6.z, lo7.z);

    dst.maxX[0] = roundUpHalf2(hi0.x, hi1.x);
    dst.maxX[1] = roundUpHalf2(hi2.x, hi3.x);
    dst.maxX[2] = roundUpHalf2(hi4.x, hi5.x);
    dst.maxX[3] = roundUpHalf2(hi6.x, hi7.x);

    dst.maxY[0] = roundUpHalf2(hi0.y, hi1.y);
    dst.maxY[1] = roundUpHalf2(hi2.y, hi3.y);
    dst.maxY[2] = roundUpHalf2(hi4.y, hi5.y);
    dst.maxY[3] = roundUpHalf2(hi6.y, hi7.y);

    dst.maxZ[0] = roundUpHalf2(hi0.z, hi1.z);
    dst.maxZ[1] = roundUpHalf2(hi2.z, hi3.z);
    dst.maxZ[2] = roundUpHalf2(hi4.z, hi5.z);
    dst.maxZ[3] = roundUpHalf2(hi6.z, hi7.z);

    const float3 aLo = f3_min(f3_min(lo0, lo1), f3_min(lo2, lo3));
    const float3 bLo = f3_min(f3_min(lo4, lo5), f3_min(lo6, lo7));
    const float3 aHi = f3_max(f3_max(hi0, hi1), f3_max(hi2, hi3));
    const float3 bHi = f3_max(f3_max(hi4, hi5), f3_max(hi6, hi7));
    outLo = f3_min(aLo, bLo);
    outHi = f3_max(aHi, bHi);
}

// ---------- Kernel 1: 512 threads/block builds L0 (64) + L1 (8) + L2 (1) + packs pos4 ----------
template <bool SWEPT>
__global__ void bvh8_refit_both_bottom_kernel(
    Bvh8CudaParams faceU,
    Bvh8CudaParams edgeU,
    const float* __restrict__ pos,
    const float4* __restrict__ prevPos4,
    const uint4* __restrict__ faceVertsOrdered,
    const uint4* __restrict__ edgeVertsOrdered,
    Bvh8Node* __restrict__ faceNodes,
    Bvh8Node* __restrict__ edgeNodes,
    BvhBounds* __restrict__ faceScratchOut,
    BvhBounds* __restrict__ edgeScratchOut,
    float4* __restrict__ pos4Out,
    float4* __restrict__ predPos4Out,
    uint32_t* __restrict__ fastFlag,
    uint32_t* __restrict__ pairCounts
) {
    const bool isSecondPass = (faceU.predictScale < 0.0f);
    if (isSecondPass && fastFlag && (*fastFlag == 0u)) return;
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    if (!isSecondPass && tgId == 0u && lid == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
    }

    const uint32_t fTg = (faceU.primCount + 511u) >> 9u;
    const uint32_t eTg = (edgeU.primCount + 511u) >> 9u;

    if (tgId >= fTg + eTg) {
        const uint32_t v = (tgId - fTg - eTg) * 512u + lid;
        if (v < faceU.vertexCount) {
            const uint32_t o = v * 3u;
            const float3 p = make_float3(__ldg(pos + o), __ldg(pos + o + 1u), __ldg(pos + o + 2u));
            if (!isSecondPass) {
                pos4Out[v] = make_float4(p.x, p.y, p.z, 0.0f);
            }
            if constexpr (SWEPT) {
                const float pScale = fabsf(faceU.predictScale);
                if (pScale > 0.0f) {
                    const float4 prev = __ldg(prevPos4 + v);
                    const float3 dv = f3_sub(p, make_float3(prev.x, prev.y, prev.z));
                    const float3 pEval = f3_fma(dv, pScale, p);
                    predPos4Out[v] = make_float4(pEval.x, pEval.y, pEval.z, 0.0f);
                    if (!isSecondPass && fastFlag) {
                        const float3 dpFull = f3_mul(dv, 2.0f * pScale);
                        if (f3_dot(dpFull, dpFull) > 0.25f * faceU.queryRadiusSq) {
                            atomicExch(fastFlag, 1u);
                        }
                    }
                } else {
                    predPos4Out[v] = make_float4(p.x, p.y, p.z, 0.0f);
                }
            }
        }
        return;
    }

    __shared__ float3 sLo[512];
    __shared__ float3 sHi[512];
    __shared__ float3 l0Lo[64];
    __shared__ float3 l0Hi[64];
    __shared__ float3 l1Lo[8];
    __shared__ float3 l1Hi[8];

    const bool isFace = (tgId < fTg);
    const uint32_t localTg = isFace ? tgId : (tgId - fTg);
    const Bvh8CudaParams& u = isFace ? faceU : edgeU;
    Bvh8Node* nodes = isFace ? faceNodes : edgeNodes;
    BvhBounds* scratchOut = isFace ? faceScratchOut : edgeScratchOut;

    const uint32_t idx = localTg * 512u + lid;
    float3 lo = make_float3(100.0f, 100.0f, 100.0f);
    float3 hi = make_float3(-100.0f, -100.0f, -100.0f);
    if (idx < u.primCount) {
        if (isFace) {
            const uint4 fv = __ldg(faceVertsOrdered + idx);
            float3 a = readV3(pos, fv.x);
            float3 b = readV3(pos, fv.y);
            float3 c = readV3(pos, fv.z);
            if constexpr (SWEPT) {
                const float pScale = fabsf(u.predictScale);
                if (pScale > 0.0f) {
                    const float4 pa = __ldg(prevPos4 + fv.x);
                    const float4 pb = __ldg(prevPos4 + fv.y);
                    const float4 pc = __ldg(prevPos4 + fv.z);
                    a = f3_fma(f3_sub(a, make_float3(pa.x, pa.y, pa.z)), pScale, a);
                    b = f3_fma(f3_sub(b, make_float3(pb.x, pb.y, pb.z)), pScale, b);
                    c = f3_fma(f3_sub(c, make_float3(pc.x, pc.y, pc.z)), pScale, c);
                }
            }
            lo = f3_min(a, f3_min(b, c));
            hi = f3_max(a, f3_max(b, c));
        } else {
            const uint4 ev = __ldg(edgeVertsOrdered + idx);
            float3 a = readV3(pos, ev.x);
            float3 b = readV3(pos, ev.y);
            if constexpr (SWEPT) {
                const float pScale = fabsf(u.predictScale);
                if (pScale > 0.0f) {
                    const float4 pa = __ldg(prevPos4 + ev.x);
                    const float4 pb = __ldg(prevPos4 + ev.y);
                    a = f3_fma(f3_sub(a, make_float3(pa.x, pa.y, pa.z)), pScale, a);
                    b = f3_fma(f3_sub(b, make_float3(pb.x, pb.y, pb.z)), pScale, b);
                }
            }
            lo = f3_min(a, b);
            hi = f3_max(a, b);
        }
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    __syncthreads();

    if (lid < 64u) {
        const uint32_t n0 = localTg * 64u + lid;
        float3 uLo = make_float3(100.0f, 100.0f, 100.0f);
        float3 uHi = make_float3(-100.0f, -100.0f, -100.0f);
        if (n0 < u.levelCount[0]) {
            bvh8PackNode(nodes[u.levelOffset[0] + n0], sLo, sHi, lid * 8u, uLo, uHi);
        }
        l0Lo[lid] = uLo;
        l0Hi[lid] = uHi;
    }
    __syncthreads();

    if (u.numLevels > 1u && lid < 8u) {
        const uint32_t n1 = localTg * 8u + lid;
        float3 uLo = make_float3(100.0f, 100.0f, 100.0f);
        float3 uHi = make_float3(-100.0f, -100.0f, -100.0f);
        if (n1 < u.levelCount[1]) {
            bvh8PackNode(nodes[u.levelOffset[1] + n1], l0Lo, l0Hi, lid * 8u, uLo, uHi);
        }
        l1Lo[lid] = uLo;
        l1Hi[lid] = uHi;
    }
    __syncthreads();

    if (u.numLevels > 2u && lid == 0u) {
        if (localTg < u.levelCount[2]) {
            float3 rLo, rHi;
            bvh8PackNode(nodes[u.levelOffset[2] + localTg], l1Lo, l1Hi, 0u, rLo, rHi);
            scratchOut[localTg].loX = rLo.x; scratchOut[localTg].loY = rLo.y; scratchOut[localTg].loZ = rLo.z;
            scratchOut[localTg].hiX = rHi.x; scratchOut[localTg].hiY = rHi.y; scratchOut[localTg].hiZ = rHi.z;
        }
    }
}

// ---------- Kernel 2: 512 threads/block builds 512 -> 64 -> 8 -> 1 upper subtrees (PR #5 fix) ----------
__global__ void bvh8_refit_both_upper_kernel(
    Bvh8CudaParams faceU,
    Bvh8CudaParams edgeU,
    Bvh8UpperParams up,
    const BvhBounds* __restrict__ faceScratchIn,
    const BvhBounds* __restrict__ edgeScratchIn,
    Bvh8Node* __restrict__ faceNodes,
    Bvh8Node* __restrict__ edgeNodes,
    BvhBounds* __restrict__ faceScratchOut,
    BvhBounds* __restrict__ edgeScratchOut,
    const uint32_t* __restrict__ fastFlag
) {
    if (fastFlag && (*fastFlag == 0u)) return;
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;

    const bool isFace = (tgId < up.faceTgCount);
    const uint32_t localTg = isFace ? tgId : (tgId - up.faceTgCount);
    const uint32_t inCount = isFace ? up.faceInCount : up.edgeInCount;
    const Bvh8CudaParams& u = isFace ? faceU : edgeU;
    const BvhBounds* scratchIn = isFace ? faceScratchIn : edgeScratchIn;
    Bvh8Node* nodes = isFace ? faceNodes : edgeNodes;
    BvhBounds* scratchOut = isFace ? faceScratchOut : edgeScratchOut;

    __shared__ float3 sLo[512];
    __shared__ float3 sHi[512];
    __shared__ float3 l0Lo[64];
    __shared__ float3 l0Hi[64];
    __shared__ float3 l1Lo[8];
    __shared__ float3 l1Hi[8];

    const uint32_t idx = localTg * 512u + lid;
    float3 lo = make_float3(100.0f, 100.0f, 100.0f);
    float3 hi = make_float3(-100.0f, -100.0f, -100.0f);
    if (idx < inCount) {
        const BvhBounds b = scratchIn[idx];
        lo = make_float3(b.loX, b.loY, b.loZ);
        hi = make_float3(b.hiX, b.hiY, b.hiZ);
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    __syncthreads();

    const uint32_t lvl0 = up.startLevel;
    if (lvl0 < u.numLevels && lid < 64u) {
        const uint32_t n0 = localTg * 64u + lid;
        float3 uLo = make_float3(100.0f, 100.0f, 100.0f);
        float3 uHi = make_float3(-100.0f, -100.0f, -100.0f);
        if (n0 < u.levelCount[lvl0]) {
            bvh8PackNode(nodes[u.levelOffset[lvl0] + n0], sLo, sHi, lid * 8u, uLo, uHi);
        }
        l0Lo[lid] = uLo;
        l0Hi[lid] = uHi;
    }
    __syncthreads();

    const uint32_t lvl1 = lvl0 + 1u;
    if (lvl1 < u.numLevels && lid < 8u) {
        const uint32_t n1 = localTg * 8u + lid;
        float3 uLo = make_float3(100.0f, 100.0f, 100.0f);
        float3 uHi = make_float3(-100.0f, -100.0f, -100.0f);
        if (n1 < u.levelCount[lvl1]) {
            bvh8PackNode(nodes[u.levelOffset[lvl1] + n1], l0Lo, l0Hi, lid * 8u, uLo, uHi);
        }
        l1Lo[lid] = uLo;
        l1Hi[lid] = uHi;
    }
    __syncthreads();

    const uint32_t lvl2 = lvl0 + 2u;
    if (lvl2 < u.numLevels && lid == 0u) {
        if (localTg < u.levelCount[lvl2]) {
            float3 rLo, rHi;
            bvh8PackNode(nodes[u.levelOffset[lvl2] + localTg], l1Lo, l1Hi, 0u, rLo, rHi);
            scratchOut[localTg].loX = rLo.x; scratchOut[localTg].loY = rLo.y; scratchOut[localTg].loZ = rLo.z;
            scratchOut[localTg].hiX = rHi.x; scratchOut[localTg].hiY = rHi.y; scratchOut[localTg].hiZ = rHi.z;
        }
    }
}

__device__ __forceinline__ bool anyEq4(uint4 v, uint32_t target) {
    return (v.x == target) || (v.y == target) || (v.z == target) || (v.w == target);
}

template <int TOP_K>
__device__ __forceinline__ uint32_t bvh8WorstIdx(const float* d, float& worst) {
    if constexpr (TOP_K == 4) {
        const bool right0 = d[1] > d[0];
        const bool right1 = d[3] > d[2];
        const uint32_t w0 = right0 ? 1u : 0u;
        const uint32_t w1 = right1 ? 3u : 2u;
        const float v0 = right0 ? d[1] : d[0];
        const float v1 = right1 ? d[3] : d[2];
        const bool right = v1 > v0;
        worst = right ? v1 : v0;
        return right ? w1 : w0;
    } else {
        uint32_t w = 0u;
        worst = d[0];
        #pragma unroll
        for (int i = 1; i < TOP_K; ++i) {
            if (d[i] > worst) { w = static_cast<uint32_t>(i); worst = d[i]; }
        }
        return w;
    }
}

__device__ __forceinline__ uint32_t bvh8TestChildren(
    const Bvh8Node& nd,
    __half2 loX, __half2 loY, __half2 loZ,
    __half2 hiX, __half2 hiY, __half2 hiZ,
    __half r2H
) {
    const __half2 zero2 = __float2half2_rn(0.0f);
    uint32_t mask = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 gx = __hmax2(__hmax2(__hsub2(nd.minX[i], hiX), __hsub2(loX, nd.maxX[i])), zero2);
        const __half2 gy = __hmax2(__hmax2(__hsub2(nd.minY[i], hiY), __hsub2(loY, nd.maxY[i])), zero2);
        const __half2 gz = __hmax2(__hmax2(__hsub2(nd.minZ[i], hiZ), __hsub2(loZ, nd.maxZ[i])), zero2);
        const __half2 d2 = __hfma2(gx, gx, __hfma2(gy, gy, __hmul2(gz, gz)));
        const __half d0 = __low2half(d2);
        const __half d1 = __high2half(d2);
        if (__hle(d0, r2H)) mask |= (1u << (i * 2));
        if (__hle(d1, r2H)) mask |= (1u << (i * 2 + 1));
    }
    return mask;
}

// The implicit eight-way tree encodes the ancestor path in the node index.
// Keep eight pending-sibling bits per level, and retain the original LIFO order.
__device__ __forceinline__ void bvh8PopTrail(
    unsigned long long& trail, uint32_t& level, uint32_t& index
) {
    const uint32_t nextLevel = static_cast<uint32_t>(__ffsll(trail) - 1) >> 3u;
    const uint32_t siblings = static_cast<uint32_t>(trail >> (nextLevel * 8u)) & 0xFFu;
    const uint32_t child = 31u - static_cast<uint32_t>(__clz(siblings));
    trail &= ~(1ull << (nextLevel * 8u + child));
    index = ((index >> (3u * (nextLevel - level))) & ~7u) | child;
    level = nextLevel;
}

// ---------- Kernel 3: Fused 8-wide FP16 BVH8 VT + EE Traversal ----------
// Dynamic levelOffset indexing takes the address of these read-only parameters.
// Keep them in grid parameter storage instead of making a per-thread local copy.
// __grid_constant__ requires CUDA 11.7+ and compute capability 7.0+.
#if defined(__CUDACC_VER_MAJOR__) && \
    ((__CUDACC_VER_MAJOR__ > 11) || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7)) && \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define FCD_BVH_GRID_CONSTANT __grid_constant__
#else
#define FCD_BVH_GRID_CONSTANT
#endif

template <int TOP_K>
__global__ void bvh8_query_both_kernel(
    FCD_BVH_GRID_CONSTANT const Bvh8CudaParams faceU,
    FCD_BVH_GRID_CONSTANT const Bvh8CudaParams edgeU,
    uint32_t vtTgCount,
    const float4* __restrict__ pos4,
    const uint32_t* __restrict__ vertOrder,
    const uint4* __restrict__ faceVertsOrdered,
    const uint4* __restrict__ edgeVertsOrdered,
    const Bvh8Node* __restrict__ faceNodes,
    const Bvh8Node* __restrict__ edgeNodes,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const uint4* __restrict__ vertAdj8,
    const uint32_t* __restrict__ fastFlag,
    uint32_t* __restrict__ prevVt,
    uint32_t* __restrict__ prevEe
) {
    if (fastFlag && (*fastFlag == 0u)) return;
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const uint32_t tgSize = blockDim.x;

    unsigned long long trail = 0ull;
    uint32_t topId[TOP_K];
    uint32_t topSlot[TOP_K];
    float topD2[TOP_K];
    uint32_t topCnt = 0u;
    uint32_t worstIdx = 0u;

    if (tgId < vtTgCount) {
        const uint32_t tid = tgId * tgSize + lid;
        const bool active = (tid < faceU.vertexCount);
        const uint32_t v = active ? __ldg(vertOrder + tid) : 0u;
        const float4 p4 = active ? __ldg(pos4 + v) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float3 p = make_float3(p4.x, p4.y, p4.z);
        float r2 = faceU.queryRadiusSq;

        const __half2 loX = __half2half2(roundDownHalf(p.x));
        const __half2 loY = __half2half2(roundDownHalf(p.y));
        const __half2 loZ = __half2half2(roundDownHalf(p.z));
        const __half2 hiX = __half2half2(roundUpHalf(p.x));
        const __half2 hiY = __half2half2(roundUpHalf(p.y));
        const __half2 hiZ = __half2half2(roundUpHalf(p.z));
        __half r2H = roundUpHalf(r2 * 1.005f + 1.0e-6f);

        if (active && prevVt) {
            uint32_t cnt = 0u;
            float worst = 0.0f;
            const uint32_t* pv = prevVt + static_cast<size_t>(tid) * TOP_K;
            for (int i = 0; i < TOP_K; ++i) {
                const uint32_t sl = pv[i];
                if (sl == INVALID_ID) break;
                const uint4 fv = __ldg(faceVertsOrdered + sl);
                const uint32_t a = fv.x, b = fv.y, cc = fv.z;
                if (v == a || v == b || v == cc) continue;
                const uint4 adj0 = __ldg(vertAdj8 + v * 2u);
                const uint4 adj1 = __ldg(vertAdj8 + v * 2u + 1u);
                const bool isAdj = anyEq4(adj0, a) || anyEq4(adj1, a)
                                || anyEq4(adj0, b) || anyEq4(adj1, b)
                                || anyEq4(adj0, cc) || anyEq4(adj1, cc);
                const float4 pa4 = __ldg(pos4 + a);
                const float4 pb4 = __ldg(pos4 + b);
                const float4 pc4 = __ldg(pos4 + cc);
                const float d2 = bvhTriDistSqBounded(
                    make_float3(pa4.x, pa4.y, pa4.z), make_float3(pb4.x, pb4.y, pb4.z),
                    make_float3(pc4.x, pc4.y, pc4.z), p, r2);
                if (isAdj && d2 >= LOCAL_CREASE_R2) continue;
                if (d2 < r2) { ++cnt; worst = fmaxf(worst, d2); }
            }
            // All K previous partners still qualify: the K-th nearest is at most `worst`, so a tighter
            // radius loses nothing (floored at FLT_MIN so a zero distance survives flush-to-zero).
            // Otherwise keep the full radius (exact fallback).
            if (cnt == static_cast<uint32_t>(TOP_K)) {
                r2 = fmaxf(nextafterf(worst, 3.0e38f), 1.17549435e-38f);
                r2H = roundUpHalf(r2 * 1.005f + 1.0e-6f);
            }
        }
        uint32_t curLvl = faceU.numLevels - 1u;
        uint32_t curIdx = 0u;
        bool hasNode = active;

        while (hasNode) {
            const Bvh8Node nd = faceNodes[faceU.levelOffset[curLvl] + curIdx];
            uint32_t mask = bvh8TestChildren(nd, loX, loY, loZ, hiX, hiY, hiZ, r2H);

            if (curLvl == 0u) {
                const uint32_t pBase = curIdx << 3u;
                if (mask != 0u) {
                    bool adjLoaded = false;
                    uint4 adj0 = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
                    uint4 adj1 = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
                    while (mask != 0u) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                        mask &= (mask - 1u);
                        const uint4 fv = __ldg(faceVertsOrdered + pBase + c);
                        const uint32_t a = fv.x, b = fv.y, cc = fv.z;
                        if (v == a || v == b || v == cc) continue;
                        if (!adjLoaded) {
                            adj0 = __ldg(vertAdj8 + v * 2u);
                            adj1 = __ldg(vertAdj8 + v * 2u + 1u);
                            adjLoaded = true;
                        }
                        const bool isAdj = anyEq4(adj0, a) || anyEq4(adj1, a)
                                        || anyEq4(adj0, b) || anyEq4(adj1, b)
                                        || anyEq4(adj0, cc) || anyEq4(adj1, cc);
                        const float4 pa4 = __ldg(pos4 + a);
                        const float4 pb4 = __ldg(pos4 + b);
                        const float4 pc4 = __ldg(pos4 + cc);
                        const float d2 = bvhTriDistSqBounded(
                            make_float3(pa4.x, pa4.y, pa4.z),
                            make_float3(pb4.x, pb4.y, pb4.z),
                            make_float3(pc4.x, pc4.y, pc4.z),
                            p, r2
                        );
                        // Keep 1-ring pairs inside the crease radius (PR #6, matching ST-kNN & oracle).
                        if (isAdj && d2 >= LOCAL_CREASE_R2) continue;
                        if (d2 < r2) {
                            if (topCnt < static_cast<uint32_t>(TOP_K)) {
                                topId[topCnt] = fv.w;
                                topSlot[topCnt] = pBase + c;
                                topD2[topCnt] = d2;
                                ++topCnt;
                                if (topCnt == static_cast<uint32_t>(TOP_K)) {
                                    worstIdx = bvh8WorstIdx<TOP_K>(topD2, r2);
                                    r2H = roundUpHalf(r2 * 1.005f + 1.0e-6f);
                                }
                            } else {
                                topId[worstIdx] = fv.w;
                                topSlot[worstIdx] = pBase + c;
                                topD2[worstIdx] = d2;
                                worstIdx = bvh8WorstIdx<TOP_K>(topD2, r2);
                                r2H = roundUpHalf(r2 * 1.005f + 1.0e-6f);
                            }
                        }
                    }
                }
                if (trail != 0ull) {
                    bvh8PopTrail(trail, curLvl, curIdx);
                } else {
                    hasNode = false;
                }
            } else {
                if (mask != 0u) {
                    const uint32_t nextLvl = curLvl - 1u;
                    const uint32_t cBase = curIdx << 3u;
                    const uint32_t firstC = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                    mask &= (mask - 1u);
                    if (mask != 0u) {
                        trail |= static_cast<unsigned long long>(mask) << (nextLvl * 8u);
                    }
                    curLvl = nextLvl;
                    curIdx = cBase + firstC;
                } else if (trail != 0ull) {
                    bvh8PopTrail(trail, curLvl, curIdx);
                } else {
                    hasNode = false;
                }
            }
        }

        uint32_t baseSlot = 0u;
        if (active && prevVt) {
            uint32_t* pv = prevVt + static_cast<size_t>(tid) * TOP_K;
            for (int i = 0; i < TOP_K; ++i) pv[i] = (static_cast<uint32_t>(i) < topCnt) ? topSlot[i] : INVALID_ID;
        }
        warpReserveSlots(topCnt, pairCounts + 0, baseSlot);
        for (uint32_t i = 0u; i < topCnt; ++i) {
            const uint32_t s = baseSlot + i;
            if (s < faceU.maxPairs) {
                vtPairV[s] = v;
                vtPairF[s] = topId[i];
            }
        }
    } else {
        const uint32_t qIdx = (tgId - vtTgCount) * tgSize + lid;
        const bool active = (qIdx < edgeU.primCount);
        const uint4 ev = active ? __ldg(edgeVertsOrdered + qIdx) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t u0 = ev.x, u1 = ev.y, origE = ev.z;
        const float4 p04 = active ? __ldg(pos4 + u0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 p14 = active ? __ldg(pos4 + u1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float3 p0 = make_float3(p04.x, p04.y, p04.z);
        const float3 p1 = make_float3(p14.x, p14.y, p14.z);
        const uint32_t firstCandidate = ev.w;
        const float3 d1 = f3_sub(p1, p0);
        const float aLen2 = f3_dot(d1, d1);
        const float invA = 1.0f / fmaxf(aLen2, 1.0e-12f);

        const float3 loE = f3_min(p0, p1);
        const float3 hiE = f3_max(p0, p1);
        const __half2 loX = __half2half2(roundDownHalf(loE.x));
        const __half2 loY = __half2half2(roundDownHalf(loE.y));
        const __half2 loZ = __half2half2(roundDownHalf(loE.z));
        const __half2 hiX = __half2half2(roundUpHalf(hiE.x));
        const __half2 hiY = __half2half2(roundUpHalf(hiE.y));
        const __half2 hiZ = __half2half2(roundUpHalf(hiE.z));
        float r2 = edgeU.queryRadiusSq;
        __half r2H = roundUpHalf(r2 * 1.005f + 1.0e-6f);

        if (active && prevEe) {
            uint32_t cnt = 0u;
            float worst = 0.0f;
            const uint32_t* pv = prevEe + static_cast<size_t>(qIdx) * TOP_K;
            for (int i = 0; i < TOP_K; ++i) {
                const uint32_t sl = pv[i];
                if (sl == INVALID_ID) break;
                const uint4 ov = __ldg(edgeVertsOrdered + sl);
                if (ov.z <= origE) continue;
                const uint32_t v0 = ov.x, v1 = ov.y;
                if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
                const uint4 u0a0 = __ldg(vertAdj8 + u0 * 2u),  u0a1 = __ldg(vertAdj8 + u0 * 2u + 1u);
                const uint4 u1a0 = __ldg(vertAdj8 + u1 * 2u),  u1a1 = __ldg(vertAdj8 + u1 * 2u + 1u);
                const bool isAdjE = anyEq4(u0a0, v0) || anyEq4(u0a1, v0) || anyEq4(u1a0, v0) || anyEq4(u1a1, v0)
                                 || anyEq4(u0a0, v1) || anyEq4(u0a1, v1) || anyEq4(u1a0, v1) || anyEq4(u1a1, v1);
                const float4 q04 = __ldg(pos4 + v0);
                const float4 q14 = __ldg(pos4 + v1);
                const float d2 = bvhEdgeDistSqFast(p0, d1, aLen2, invA,
                    make_float3(q04.x, q04.y, q04.z), make_float3(q14.x, q14.y, q14.z));
                if (isAdjE && d2 >= LOCAL_CREASE_R2) continue;
                if (d2 < r2) { ++cnt; worst = fmaxf(worst, d2); }
            }
            if (cnt == static_cast<uint32_t>(TOP_K)) {
                r2 = fmaxf(nextafterf(worst, 3.0e38f), 1.17549435e-38f);
                r2H = roundUpHalf(r2 * 1.005f + 1.0e-6f);
            }
        }
        uint32_t curLvl = edgeU.numLevels - 1u;
        uint32_t curIdx = 0u;
        bool hasNode = active;

        while (hasNode) {
            const Bvh8Node nd = edgeNodes[edgeU.levelOffset[curLvl] + curIdx];
            uint32_t mask = bvh8TestChildren(nd, loX, loY, loZ, hiX, hiY, hiZ, r2H);

            if (curLvl == 0u) {
                const uint32_t pBase = curIdx << 3u;
                if (firstCandidate > pBase) {
                    const uint32_t skip = min(8u, firstCandidate - pBase);
                    mask &= (0xFFu << skip);
                }
                if (mask != 0u) {
                    bool adjLoaded = false;
                    uint4 u0a0 = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
                    uint4 u0a1 = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
                    uint4 u1a0 = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
                    uint4 u1a1 = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
                    while (mask != 0u) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                        mask &= (mask - 1u);
                        const uint4 ov = __ldg(edgeVertsOrdered + pBase + c);
                        // Rank contacts for the lower mesh edge ID, independent of BVH order.
                        if (ov.z <= origE) continue;
                        const uint32_t v0 = ov.x, v1 = ov.y;
                        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
                        if (!adjLoaded) {
                            u0a0 = __ldg(vertAdj8 + u0 * 2u);     u0a1 = __ldg(vertAdj8 + u0 * 2u + 1u);
                            u1a0 = __ldg(vertAdj8 + u1 * 2u);     u1a1 = __ldg(vertAdj8 + u1 * 2u + 1u);
                            adjLoaded = true;
                        }
                        const bool isAdjE = anyEq4(u0a0, v0) || anyEq4(u0a1, v0) || anyEq4(u1a0, v0) || anyEq4(u1a1, v0)
                                         || anyEq4(u0a0, v1) || anyEq4(u0a1, v1) || anyEq4(u1a0, v1) || anyEq4(u1a1, v1);
                        const float4 q04 = __ldg(pos4 + v0);
                        const float4 q14 = __ldg(pos4 + v1);
                        const float d2 = bvhEdgeDistSqFast(
                            p0, d1, aLen2, invA,
                            make_float3(q04.x, q04.y, q04.z),
                            make_float3(q14.x, q14.y, q14.z)
                        );
                        if (isAdjE && d2 >= LOCAL_CREASE_R2) continue;
                        if (d2 < r2) {
                            if (topCnt < static_cast<uint32_t>(TOP_K)) {
                                topId[topCnt] = ov.z;
                                topSlot[topCnt] = pBase + c;
                                topD2[topCnt] = d2;
                                ++topCnt;
                                if (topCnt == static_cast<uint32_t>(TOP_K)) {
                                    worstIdx = bvh8WorstIdx<TOP_K>(topD2, r2);
                                    r2H = roundUpHalf(r2 * 1.005f + 1.0e-6f);
                                }
                            } else {
                                topId[worstIdx] = ov.z;
                                topSlot[worstIdx] = pBase + c;
                                topD2[worstIdx] = d2;
                                worstIdx = bvh8WorstIdx<TOP_K>(topD2, r2);
                                r2H = roundUpHalf(r2 * 1.005f + 1.0e-6f);
                            }
                        }
                    }
                }
                if (trail != 0ull) {
                    bvh8PopTrail(trail, curLvl, curIdx);
                } else {
                    hasNode = false;
                }
            } else {
                const uint32_t cBase = curIdx << 3u;
                const uint32_t minChild = firstCandidate >> (3u * curLvl);
                if (minChild > cBase) {
                    const uint32_t skip = min(8u, minChild - cBase);
                    mask &= (0xFFu << skip);
                }
                if (mask != 0u) {
                    const uint32_t nextLvl = curLvl - 1u;
                    const uint32_t firstC = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                    mask &= (mask - 1u);
                    if (mask != 0u) {
                        trail |= static_cast<unsigned long long>(mask) << (nextLvl * 8u);
                    }
                    curLvl = nextLvl;
                    curIdx = cBase + firstC;
                } else if (trail != 0ull) {
                    bvh8PopTrail(trail, curLvl, curIdx);
                } else {
                    hasNode = false;
                }
            }
        }

        uint32_t baseSlot = 0u;
        if (active && prevEe) {
            uint32_t* pv = prevEe + static_cast<size_t>(qIdx) * TOP_K;
            for (int i = 0; i < TOP_K; ++i) pv[i] = (static_cast<uint32_t>(i) < topCnt) ? topSlot[i] : INVALID_ID;
        }
        warpReserveSlots(topCnt, pairCounts + 1, baseSlot);
        for (uint32_t i = 0u; i < topCnt; ++i) {
            const uint32_t s = baseSlot + i;
            if (s < edgeU.maxPairs) {
                eePair0[s] = origE;
                eePair1[s] = topId[i];
            }
        }
    }
}

#undef FCD_BVH_GRID_CONSTANT

__global__ void bvh8_clear_fast_flag_kernel(uint32_t* __restrict__ fastFlag) {
    if (fastFlag) *fastFlag = 0u;
}

cudaError_t launchBvh8(
    const Bvh8CudaParams& faceU,
    const Bvh8CudaParams& edgeU,
    int bvhTopK,
    const float* d_pos,
    const float4* d_prevPos4,
    float4* d_pos4,
    float4* d_predPos4,
    uint32_t* d_fastFlag,
    const uint32_t* d_vertOrder,
    const uint4* d_faceVertsOrdered,
    const uint4* d_edgeVertsOrdered,
    const uint4* d_vertAdj8,
    Bvh8Node* d_faceNodes,
    Bvh8Node* d_edgeNodes,
    BvhBounds* d_faceScratchA,
    BvhBounds* d_faceScratchB,
    BvhBounds* d_edgeScratchA,
    BvhBounds* d_edgeScratchB,
    uint32_t* d_pairCounts,
    uint32_t* d_vtPairV,
    uint32_t* d_vtPairF,
    uint32_t* d_eePair0,
    uint32_t* d_eePair1,
    uint32_t* d_prevVt,
    uint32_t* d_prevEe,
    cudaStream_t stream
) {
    const uint32_t fTg = (faceU.primCount + 511u) / 512u;
    const uint32_t eTg = (edgeU.primCount + 511u) / 512u;
    const uint32_t vTg = (faceU.vertexCount + 511u) / 512u;
    const bool swept = (faceU.predictScale > 0.0f);
    if (swept) {
        bvh8_refit_both_bottom_kernel<true><<<fTg + eTg + vTg, 512, 0, stream>>>(
            faceU, edgeU, d_pos, d_prevPos4, d_faceVertsOrdered, d_edgeVertsOrdered,
            d_faceNodes, d_edgeNodes, d_faceScratchA, d_edgeScratchA,
            d_pos4, d_predPos4, d_fastFlag, d_pairCounts
        );
    } else {
        bvh8_refit_both_bottom_kernel<false><<<fTg + eTg + vTg, 512, 0, stream>>>(
            faceU, edgeU, d_pos, d_prevPos4, d_faceVertsOrdered, d_edgeVertsOrdered,
            d_faceNodes, d_edgeNodes, d_faceScratchA, d_edgeScratchA,
            d_pos4, d_predPos4, nullptr, d_pairCounts
        );
    }

    uint32_t startLvl = 3u;
    bool useAAsInput = true;
    while (startLvl < faceU.numLevels || startLvl < edgeU.numLevels) {
        const uint32_t fIn = (startLvl < faceU.numLevels) ? faceU.levelCount[startLvl - 1u] : 0u;
        const uint32_t eIn = (startLvl < edgeU.numLevels) ? edgeU.levelCount[startLvl - 1u] : 0u;
        const uint32_t fUpTg = (fIn > 0u) ? ((fIn + 511u) / 512u) : 0u;
        const uint32_t eUpTg = (eIn > 0u) ? ((eIn + 511u) / 512u) : 0u;
        Bvh8UpperParams up{ startLvl, fIn, eIn, fUpTg };
        bvh8_refit_both_upper_kernel<<<fUpTg + eUpTg, 512, 0, stream>>>(
            faceU, edgeU, up,
            useAAsInput ? d_faceScratchA : d_faceScratchB,
            useAAsInput ? d_edgeScratchA : d_edgeScratchB,
            d_faceNodes, d_edgeNodes,
            useAAsInput ? d_faceScratchB : d_faceScratchA,
            useAAsInput ? d_edgeScratchB : d_edgeScratchA,
            nullptr
        );
        startLvl += 3u;
        useAAsInput = !useAAsInput;
    }

    constexpr uint32_t qTgSize = 128u;
    const uint32_t vtTgCount = (faceU.vertexCount + qTgSize - 1u) / qTgSize;
    const uint32_t eeTgCount = (edgeU.primCount + qTgSize - 1u) / qTgSize;
    const uint32_t totalBlocks = vtTgCount + eeTgCount;

    const float4* queryPos4 = swept ? d_predPos4 : d_pos4;
    #define LAUNCH_BVH8_Q(K, QP, FF, PVT, PEE) \
        bvh8_query_both_kernel<K><<<totalBlocks, qTgSize, 0, stream>>>( \
            faceU, edgeU, vtTgCount, QP, d_vertOrder, \
            d_faceVertsOrdered, d_edgeVertsOrdered, d_faceNodes, d_edgeNodes, \
            d_pairCounts, d_vtPairV, d_vtPairF, d_eePair0, d_eePair1, d_vertAdj8, FF, PVT, PEE)

    switch (bvhTopK) {
        case 4:  LAUNCH_BVH8_Q(4, queryPos4, nullptr, d_prevVt, d_prevEe);  break;
        case 8:  LAUNCH_BVH8_Q(8, queryPos4, nullptr, d_prevVt, d_prevEe);  break;
        case 12: LAUNCH_BVH8_Q(12, queryPos4, nullptr, d_prevVt, d_prevEe); break;
        case 16: LAUNCH_BVH8_Q(16, queryPos4, nullptr, d_prevVt, d_prevEe); break;
        default:
            if (bvhTopK <= 4)       { LAUNCH_BVH8_Q(4, queryPos4, nullptr, d_prevVt, d_prevEe); }
            else if (bvhTopK <= 8)  { LAUNCH_BVH8_Q(8, queryPos4, nullptr, d_prevVt, d_prevEe); }
            else if (bvhTopK <= 12) { LAUNCH_BVH8_Q(12, queryPos4, nullptr, d_prevVt, d_prevEe); }
            else                    { LAUNCH_BVH8_Q(16, queryPos4, nullptr, d_prevVt, d_prevEe); }
            break;
    }

    if (swept) {
        Bvh8CudaParams faceU2 = faceU;
        Bvh8CudaParams edgeU2 = edgeU;
        faceU2.predictScale = -2.0f * faceU.predictScale;
        edgeU2.predictScale = -2.0f * edgeU.predictScale;

        bvh8_refit_both_bottom_kernel<true><<<fTg + eTg + vTg, 512, 0, stream>>>(
            faceU2, edgeU2, d_pos, d_prevPos4, d_faceVertsOrdered, d_edgeVertsOrdered,
            d_faceNodes, d_edgeNodes, d_faceScratchA, d_edgeScratchA,
            d_pos4, d_predPos4, d_fastFlag, d_pairCounts
        );

        startLvl = 3u;
        useAAsInput = true;
        while (startLvl < faceU2.numLevels || startLvl < edgeU2.numLevels) {
            const uint32_t fIn = (startLvl < faceU2.numLevels) ? faceU2.levelCount[startLvl - 1u] : 0u;
            const uint32_t eIn = (startLvl < edgeU2.numLevels) ? edgeU2.levelCount[startLvl - 1u] : 0u;
            const uint32_t fUpTg = (fIn > 0u) ? ((fIn + 511u) / 512u) : 0u;
            const uint32_t eUpTg = (eIn > 0u) ? ((eIn + 511u) / 512u) : 0u;
            Bvh8UpperParams up{ startLvl, fIn, eIn, fUpTg };
            bvh8_refit_both_upper_kernel<<<fUpTg + eUpTg, 512, 0, stream>>>(
                faceU2, edgeU2, up,
                useAAsInput ? d_faceScratchA : d_faceScratchB,
                useAAsInput ? d_edgeScratchA : d_edgeScratchB,
                d_faceNodes, d_edgeNodes,
                useAAsInput ? d_faceScratchB : d_faceScratchA,
                useAAsInput ? d_edgeScratchB : d_edgeScratchA,
                d_fastFlag
            );
            startLvl += 3u;
            useAAsInput = !useAAsInput;
        }

        switch (bvhTopK) {
            case 4:  LAUNCH_BVH8_Q(4, d_predPos4, d_fastFlag, nullptr, nullptr);  break;
            case 8:  LAUNCH_BVH8_Q(8, d_predPos4, d_fastFlag, nullptr, nullptr);  break;
            case 12: LAUNCH_BVH8_Q(12, d_predPos4, d_fastFlag, nullptr, nullptr); break;
            case 16: LAUNCH_BVH8_Q(16, d_predPos4, d_fastFlag, nullptr, nullptr); break;
            default:
                if (bvhTopK <= 4)       { LAUNCH_BVH8_Q(4, d_predPos4, d_fastFlag, nullptr, nullptr); }
                else if (bvhTopK <= 8)  { LAUNCH_BVH8_Q(8, d_predPos4, d_fastFlag, nullptr, nullptr); }
                else if (bvhTopK <= 12) { LAUNCH_BVH8_Q(12, d_predPos4, d_fastFlag, nullptr, nullptr); }
                else                    { LAUNCH_BVH8_Q(16, d_predPos4, d_fastFlag, nullptr, nullptr); }
                break;
        }

        bvh8_clear_fast_flag_kernel<<<1, 1, 0, stream>>>(d_fastFlag);
    }
    #undef LAUNCH_BVH8_Q

    return cudaGetLastError();
}

} // namespace fcd
