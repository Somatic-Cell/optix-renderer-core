#include "../shared/eon_atc5.h"

// 入力を実行時に渡し，係数と標本をホスト側の参照値と照合する．
extern "C" __global__ void atc5_probe(
    float r, eon_atc5::Vec3 wo, float u0, float u1, float* out)
{
    const auto p = eon_atc5::prepare(r, wo);
    const auto s = eon_atc5::sample(p, u0, u1);
    out[0] = p.c.A;
    out[1] = p.c.B;
    out[2] = p.c.b;
    out[3] = p.c.cx;
    out[4] = p.c.cz;
    out[5] = p.Z;
    out[6] = s.wi.x;
    out[7] = s.wi.y;
    out[8] = s.wi.z;
    out[9] = s.pdf;
    out[10] = eon_atc5::pdf(p, s.wi);
}
