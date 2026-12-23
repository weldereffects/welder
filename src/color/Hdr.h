// The HDR video encodings of Rec. ITU-R BT.2100: PQ (SMPTE ST 2084, what HDR10 uses) and HLG
// (hybrid log-gamma), both with Rec.2020 primaries. For H.265 movies a TV or player shows as HDR.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::color {

enum class Hdr { None, PQ, HLG };

constexpr double kHlgPeakNits = 1000;  // HLG is relative; BT.2100 defines its look on a 1000 cd/m2 display

// cd/m2 -> PQ signal 0..1 (the ST 2084 inverse EOTF)
inline double pqEncode(double nits) {
    constexpr double m1 = 2610.0 / 16384, m2 = 2523.0 / 4096 * 128, c1 = 3424.0 / 4096, c2 = 2413.0 / 4096 * 32, c3 = 2392.0 / 4096 * 32;
    const double y = std::pow(std::clamp(nits / 10000, 0.0, 1.0), m1);
    return std::pow((c1 + c2 * y) / (1 + c3 * y), m2);
}

// The same from a table, for whole frames: two powers a sample made a 4K frame take one core over a
// second (#235). 1024 steps an octave, straight lines between them: within 1e-6 of pqEncode, a
// fifteenth of a 16-bit step.
class PqTable {
public:
    PqTable() : v_((size_t)kOctaves * kSteps + 1) {
        for (size_t i = 0; i < v_.size(); ++i) v_[i] = pqEncode(10000.0 * std::bit_cast<float>(kFirst + ((uint32_t)i << kShift)));
    }
    double operator()(double nits) const {
        const uint32_t b = std::bit_cast<uint32_t>((float)(nits / 10000));
        if (b < kFirst || b >= kOne) return pqEncode(nits);  // (next to black, 10000 nits)
        const uint32_t i = (b - kFirst) >> kShift;
        const double t = (double)(b & ((1u << kShift) - 1)) / (1u << kShift);
        return v_[i] + (v_[i + 1] - v_[i]) * t;
    }

private:
    static constexpr int kOctaves = 32, kSteps = 1024, kShift = 13;
    static constexpr uint32_t kOne = 0x3f800000u, kFirst = kOne - ((uint32_t)kOctaves << 23);
    std::vector<double> v_;
};
inline const PqTable& pqTable() {
    static const PqTable t;
    return t;
}

// scene light 0..1 -> HLG signal 0..1 (the BT.2100 OETF)
inline double hlgEncode(double e) {
    constexpr double a = 0.17883277, b = 1 - 4 * a;
    const double c = 0.5 - a * std::log(4 * a);
    e = std::clamp(e, 0.0, 1.0);
    return e <= 1.0 / 12 ? std::sqrt(3 * e) : a * std::log(12 * e - b) + c;
}

// Scene-linear Rec.709 (values past 0..1 kept, so wide-gamut colours survive) to an HDR signal,
// in place. `white` is how bright 1.0 is shown, in cd/m2 (BT.2408's reference white is 203); brighter
// than `peak` clips there (HLG: at 1000).
inline void encodeHdr(Hdr h, double white, double peak, float* rgb, long n, int stride) {
    if (h == Hdr::HLG) peak = kHlgPeakNits;
    peak = std::clamp(peak, 1.0, 10000.0);
    const PqTable& pq = pqTable();
    for (long i = 0; i < n; ++i) {
        float* p = rgb + i * stride;
        const double r = p[0], g = p[1], b = p[2];
        // BT.2087: linear Rec.709 -> linear Rec.2020
        const double in[3] = {0.627403896 * r + 0.329283038 * g + 0.043313066 * b,
                              0.069097289 * r + 0.919540395 * g + 0.011362316 * b,
                              0.016391439 * r + 0.088013308 * g + 0.895595253 * b};
        double nits[3];
        for (int k = 0; k < 3; ++k) nits[k] = in[k] > 0 ? std::min(in[k] * white, peak) : 0.0;  // (NaN: 0)
        if (h == Hdr::HLG) {
            // back through the display's OOTF (system gamma 1.2 at 1000 cd/m2) to scene light
            const double y = (0.2627 * nits[0] + 0.6780 * nits[1] + 0.0593 * nits[2]) / peak;
            const double k = y > 0 ? std::pow(y, 1 / 1.2 - 1) / peak : 0;
            for (int c = 0; c < 3; ++c) p[c] = (float)hlgEncode(nits[c] * k);
        } else {
            for (int c = 0; c < 3; ++c) p[c] = (float)pq(nits[c]);
        }
    }
}

}  // namespace strata::color
