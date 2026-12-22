#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>


namespace har {
constexpr int kSampleRateHz = 100;
constexpr int kWindowSamples = 200;
constexpr int kChannels = 32;
constexpr std::uint32_t kMaxInterpolationGapUs = 200000;
constexpr int kMinimumWindowRecords = 100;
constexpr float kMaximumWindowMissingFraction = 0.2f;
constexpr int kComplexPairIndex[32] = {135, 138, 143, 146, 150, 153, 156, 160, 163, 166, 171, 174, 178, 182, 185, 189, 67, 71, 74, 78, 82, 85, 90, 93, 96, 100, 103, 106, 110, 113, 118, 121};
constexpr float kTrainingMean[32] = {0.998363495f, 0.984900355f, 1.0542711f, 1.16763389f, 1.19431794f, 1.09546673f, 1.05618107f, 0.98903954f, 0.992758989f, 0.881509602f, 0.900083303f, 0.897738397f, 0.913512588f, 0.965103626f, 1.06283307f, 1.14854181f, 1.11641932f, 1.09028304f, 1.03386259f, 1.03510141f, 1.07622945f, 0.97783798f, 0.948799551f, 1.00673032f, 0.955709517f, 0.876415193f, 0.871741116f, 0.819963157f, 0.733727515f, 0.674563527f, 0.55047816f, 0.516784906f};
constexpr float kTrainingScale[32] = {0.272178441f, 0.245672002f, 0.256477386f, 0.300584495f, 0.350304961f, 0.343734533f, 0.354550153f, 0.339512259f, 0.337356508f, 0.279798239f, 0.217490345f, 0.182471976f, 0.164811537f, 0.17872566f, 0.208995432f, 0.250023782f, 0.288700223f, 0.29209885f, 0.274393916f, 0.2606197f, 0.259237081f, 0.225007072f, 0.204043746f, 0.209203154f, 0.191174597f, 0.172745943f, 0.169297695f, 0.16360797f, 0.148223504f, 0.139077306f, 0.117093623f, 0.11417675f};

inline bool NormalizeCsiFrame(const std::int8_t* raw, std::size_t bytes, float* normalized) {
    if (!raw || !normalized || bytes != 384) return false;
    float sum_squared = 0.0f;
    for (int c = 0; c < kChannels; ++c) {
        const int p = kComplexPairIndex[c] * 2;
        const float im = raw[p], re = raw[p + 1];
        normalized[c] = std::hypot(im, re);
        sum_squared += normalized[c] * normalized[c];
    }
    const float rms = std::sqrt(sum_squared / static_cast<float>(kChannels));
    if (!std::isfinite(rms) || rms < 0.000001f) return false;
    for (int c = 0; c < kChannels; ++c) normalized[c] /= rms;
    return true;
}



inline bool ResampleAndStandardize(const std::uint32_t* timestamps, const float* frames,
                                   std::size_t count, std::uint32_t start_us, float* output) {
    if (!timestamps || !frames || !output || count < 2) return false;
    for (std::size_t i = 1; i < count; ++i)
        if (timestamps[i] <= timestamps[i - 1]) return false;
    if (start_us < timestamps[0] || static_cast<std::uint64_t>(start_us) + 2000000ULL > timestamps[count - 1]) return false;
    std::size_t j = 0;
    for (int t = 0; t < kWindowSamples; ++t) {
        const std::uint64_t q = static_cast<std::uint64_t>(start_us) + t * 10000ULL;
        while (j + 1 < count && timestamps[j + 1] < q) ++j;
        if (j + 1 >= count || q < timestamps[j] || timestamps[j + 1] - timestamps[j] > kMaxInterpolationGapUs) return false;
        const double f = static_cast<double>(q - timestamps[j]) / (timestamps[j + 1] - timestamps[j]);
        for (int c = 0; c < kChannels; ++c) {
            const double a = frames[j * kChannels + c], b = frames[(j + 1) * kChannels + c];
            const float value = static_cast<float>(a + f * (b - a));
            const float z = (value - kTrainingMean[c]) / kTrainingScale[c];
            if (!std::isfinite(z)) return false;
            output[t * kChannels + c] = z;
        }
    }
    return true;
}
}
