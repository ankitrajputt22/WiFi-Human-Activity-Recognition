#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "har_preprocessing.h"
namespace har {
constexpr std::size_t kLiveCapacity = 256;
constexpr std::uint32_t kLiveDurationUs = 2000000;
constexpr std::uint32_t kLiveStepUs = 500000;
struct WindowQuality {
    const char* reason = "not_ready";
    std::uint32_t start_us = 0;
    std::uint32_t end_us = 0;
    std::uint32_t records = 0;
    std::uint32_t maximum_gap_us = 0;
    float missing_fraction = 0.0f;
};
struct LiveFrame {
    std::uint32_t timestamp;
    std::uint32_t sequence;
    float amplitude[kChannels];
};
class LiveWindow {
public:
    void Reset() { head_ = 0; count_ = 0; next_start_ = 0; active_ = false; }
    bool Push(std::uint32_t timestamp, std::uint32_t sequence, const std::int8_t* raw, std::size_t bytes, bool* restarted = nullptr) {
        if (restarted) *restarted = false;
        float normalized[kChannels];
        if (!NormalizeCsiFrame(raw, bytes, normalized)) return false;
        if (active_ && (timestamp <= last_timestamp_ || sequence <= last_sequence_)) {
            Reset();
            if (restarted) *restarted = true;
        }
        if (!active_) { origin_ = timestamp; active_ = true; }
        last_timestamp_ = timestamp; last_sequence_ = sequence;
        std::size_t index;
        if (count_ < kLiveCapacity) { index = (head_ + count_) % kLiveCapacity; ++count_; }
        else { index = head_; head_ = (head_ + 1) % kLiveCapacity; }
        frames_[index].timestamp = timestamp - origin_;
        frames_[index].sequence = sequence;
        std::copy(normalized, normalized + kChannels, frames_[index].amplitude);
        return true;
    }
    bool Ready() const {
        return count_ > 1 && static_cast<std::uint64_t>(At(count_ - 1).timestamp) >= static_cast<std::uint64_t>(next_start_) + kLiveDurationUs;
    }
    std::size_t Count() const { return count_; }
    bool Build(float* output, WindowQuality& q) {
        q = WindowQuality{};
        q.start_us = next_start_; q.end_us = next_start_ + kLiveDurationUs;
        if (!Ready() || !output) return false;
        next_start_ += kLiveStepUs;
        if (At(0).timestamp > q.start_us) { q.reason = "buffer_evicted"; return false; }
        std::size_t lo = 0, hi = 0;
        while (lo + 1 < count_ && At(lo + 1).timestamp <= q.start_us) ++lo;
        while (hi < count_ && At(hi).timestamp < q.end_us) ++hi;
        if (hi >= count_) { q.reason = "unbracketed"; return false; }
        std::uint64_t missing = 0;
        for (std::size_t i = lo; i <= hi; ++i) {
            const auto& f = At(i);
            if (f.timestamp >= q.start_us && f.timestamp < q.end_us) ++q.records;
            if (i > lo) {
                q.maximum_gap_us = std::max(q.maximum_gap_us, f.timestamp - At(i - 1).timestamp);
                missing += static_cast<std::uint64_t>(f.sequence) - At(i - 1).sequence - 1;
            }
        }
        const std::uint64_t span = static_cast<std::uint64_t>(At(hi).sequence) - At(lo).sequence + 1;
        q.missing_fraction = static_cast<float>(static_cast<double>(missing) / span);
        if (q.maximum_gap_us > kMaxInterpolationGapUs) { q.reason = "long_gap"; return false; }
        if (q.records < kMinimumWindowRecords) { q.reason = "too_few_records"; return false; }
        if (static_cast<double>(missing) / span > 0.2) { q.reason = "sender_loss"; return false; }
        std::size_t j = lo;
        for (int t = 0; t < kWindowSamples; ++t) {
            const std::uint32_t query = q.start_us + t * 10000;
            while (j + 1 <= hi && At(j + 1).timestamp < query) ++j;
            if (j + 1 > hi || At(j + 1).timestamp <= At(j).timestamp) { q.reason = "bad_timestamps"; return false; }
            const double fraction = static_cast<double>(query - At(j).timestamp) / (At(j + 1).timestamp - At(j).timestamp);
            for (int c = 0; c < kChannels; ++c) {
                const double a = At(j).amplitude[c], b = At(j + 1).amplitude[c];
                const float value = static_cast<float>(a + fraction * (b - a));
                output[t * kChannels + c] = (value - kTrainingMean[c]) / kTrainingScale[c];
                if (!std::isfinite(output[t * kChannels + c])) { q.reason = "non_finite"; return false; }
            }
        }
        q.reason = "accepted"; return true;
    }
private:
    const LiveFrame& At(std::size_t i) const { return frames_[(head_ + i) % kLiveCapacity]; }
    LiveFrame frames_[kLiveCapacity] = {};
    std::size_t head_ = 0, count_ = 0;
    std::uint32_t origin_ = 0, last_timestamp_ = 0, last_sequence_ = 0, next_start_ = 0;
    bool active_ = false;
};
}
