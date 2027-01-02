#include "Audio.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>

#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MINIAUDIO_IMPLEMENTATION
#include <miniaudio/miniaudio.h>

namespace audio {

namespace {

constexpr int kOutRate = 48000;

std::shared_ptr<Clip> withPeaks(std::shared_ptr<Clip> c) {
    const size_t fr = c->frames(), ch = (size_t)std::max(1, c->channels);
    c->peaks.assign((fr + Clip::kPeakBlock - 1) / Clip::kPeakBlock, 0.0f);
    for (size_t i = 0; i < fr; ++i) {
        float m = 0;
        for (size_t k = 0; k < ch; ++k) m = std::max(m, std::fabs(c->samples[i * ch + k]));
        float& p = c->peaks[i / Clip::kPeakBlock];
        p = std::max(p, m);
    }
    return c;
}

}  // namespace

bool isAudioFile(const std::filesystem::path& p) {
    std::string e = p.extension().string();
    for (char& ch : e) ch = (char)std::tolower((unsigned char)ch);
    return e == ".wav" || e == ".wave" || e == ".flac" || e == ".mp3";
}

std::shared_ptr<const Clip> fromSamples(int rate, int channels, std::vector<float> interleaved) {
    auto c = std::make_shared<Clip>();
    c->rate = rate;
    c->channels = std::max(1, channels);
    c->samples = std::move(interleaved);
    return withPeaks(std::move(c));
}

std::shared_ptr<const Clip> load(const std::filesystem::path& p, std::string* err) {
    static std::mutex mu;
    static std::map<std::string, std::pair<std::filesystem::file_time_type, std::shared_ptr<const Clip>>> cache;
    std::error_code ec;
    const auto mt = std::filesystem::last_write_time(p, ec);
    if (ec) {
        if (err) *err = "can't find " + p.string();
        return nullptr;
    }
    const std::string key = p.string();
    {
        std::lock_guard lk(mu);
        auto it = cache.find(key);
        if (it != cache.end() && it->second.first == mt) return it->second.second;
    }
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 0, 0);  // the file's own channels and rate
    ma_decoder dec;
#ifdef _WIN32
    ma_result r = ma_decoder_init_file_w(p.wstring().c_str(), &cfg, &dec);
#else
    ma_result r = ma_decoder_init_file(key.c_str(), &cfg, &dec);
#endif
    if (r != MA_SUCCESS) {
        if (err) *err = "can't decode " + p.filename().string() + " (WAV, FLAC and MP3 are read)";
        return nullptr;
    }
    auto c = std::make_shared<Clip>();
    c->rate = (int)dec.outputSampleRate;
    c->channels = (int)dec.outputChannels;
    std::vector<float> buf(4096 * (size_t)std::max(1, c->channels));
    for (;;) {
        ma_uint64 got = 0;
        r = ma_decoder_read_pcm_frames(&dec, buf.data(), 4096, &got);
        c->samples.insert(c->samples.end(), buf.begin(), buf.begin() + (ptrdiff_t)(got * (ma_uint64)c->channels));
        if (r != MA_SUCCESS || got < 4096) break;
    }
    ma_decoder_uninit(&dec);
    if (c->rate <= 0 || c->channels <= 0 || c->samples.empty()) {
        if (err) *err = p.filename().string() + " has no samples";
        return nullptr;
    }
    std::shared_ptr<const Clip> out = withPeaks(std::move(c));
    std::lock_guard lk(mu);
    cache[key] = {mt, out};
    return out;
}

float peak(const Clip& c, double t0, double t1) {
    if (c.rate <= 0 || c.peaks.empty()) return 0;
    if (t1 < t0) std::swap(t0, t1);
    const double bs = (double)Clip::kPeakBlock / c.rate;  // a peak block's length (s)
    long a = (long)std::floor(t0 / bs), b = (long)std::floor(t1 / bs);
    a = std::max(a, 0L);
    b = std::min(b, (long)c.peaks.size() - 1);
    float m = 0;
    for (long i = a; i <= b; ++i) m = std::max(m, c.peaks[(size_t)i]);
    return m;
}

double Loudness::level(double t0, double t1) const {
    if (sum.size() < 2 || t1 <= t0) return 0;
    auto upTo = [&](double t) {  // the sum up to a time, between two steps too
        const double x = std::clamp(t / hop, 0.0, (double)(sum.size() - 1));
        const size_t i = std::min((size_t)x, sum.size() - 2);
        return sum[i] + (sum[i + 1] - sum[i]) * (x - (double)i);
    };
    return std::sqrt(std::max(0.0, (upTo(t1) - upTo(t0)) * hop / (t1 - t0)));
}

namespace {
// A 2nd order Butterworth low or high pass.
struct Biquad {
    double b0, b1, b2, a1, a2, x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    Biquad(bool high, double hz, double rate) {
        const double w = 2 * 3.14159265358979323846 * std::min(hz, rate * 0.49) / rate, c = std::cos(w), al = std::sin(w) / std::sqrt(2.0), a0 = 1 + al;
        b1 = (high ? -(1 + c) : 1 - c) / a0;
        b0 = b2 = std::fabs(b1) / 2;
        a1 = -2 * c / a0, a2 = (1 - al) / a0;
    }
    double operator()(double x) {
        const double y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1, x1 = x, y2 = y1, y1 = y;
        return y;
    }
};
}  // namespace

std::shared_ptr<const Loudness> loudness(const std::shared_ptr<const Clip>& clip, Band band) {
    struct Kept {
        std::weak_ptr<const Clip> clip;
        std::shared_ptr<const Loudness> l;
    };
    static std::mutex mu;
    static std::map<std::pair<const Clip*, int>, Kept> cache;
    if (!clip || clip->rate <= 0 || clip->channels <= 0) return nullptr;
    std::lock_guard lk(mu);  // (held while it is worked out: whoever else asks wants the same)
    for (auto it = cache.begin(); it != cache.end();) it = it->second.clip.expired() ? cache.erase(it) : std::next(it);
    Kept& k = cache[{clip.get(), (int)band}];
    if (k.l) return k.l;
    const Clip& c = *clip;
    auto l = std::make_shared<Loudness>();
    const size_t fr = c.frames(), ch = (size_t)c.channels, step = std::max<size_t>(1, (size_t)std::lround(c.rate * 0.005));
    l->hop = (double)step / c.rate;
    std::vector<double> sq((fr + step - 1) / step, 0.0);
    for (size_t k2 = 0; k2 < ch; ++k2) {
        std::vector<Biquad> f;  // (each twice: 24 dB an octave)
        if (band == Band::Bass || band == Band::Mids)
            for (int i = 0; i < 2; ++i) f.emplace_back(false, band == Band::Bass ? 250.0 : 4000.0, c.rate);
        if (band == Band::Highs || band == Band::Mids)
            for (int i = 0; i < 2; ++i) f.emplace_back(true, band == Band::Highs ? 4000.0 : 250.0, c.rate);
        for (size_t i = 0; i < fr; ++i) {
            double v = c.samples[i * ch + k2];
            for (auto& q : f) v = q(v);
            sq[i / step] += v * v;
        }
    }
    l->sum.assign(sq.size() + 1, 0.0);
    for (size_t i = 0; i < sq.size(); ++i) l->sum[i + 1] = l->sum[i] + sq[i] / (double)(step * ch);
    for (size_t i = 0; i < sq.size(); ++i) l->loudest = std::max(l->loudest, l->level((double)i * l->hop, (double)i * l->hop + 1.0 / 24));
    k.clip = clip, k.l = l;
    return l;
}

void Player::mix(const std::vector<Source>& src, double time, int rate, float* out, int n) {
    std::fill(out, out + 2 * (size_t)n, 0.0f);
    for (const Source& s : src) {
        if (!s.clip || s.clip->rate <= 0 || s.gain == 0) continue;
        const Clip& c = *s.clip;
        const long fr = (long)c.frames();
        const int ch = c.channels;
        const double step = (double)c.rate / rate;
        double pos = (time - s.start) * c.rate;  // in the clip's sample frames
        for (int i = 0; i < n; ++i, pos += step) {
            if (pos < 0) continue;
            const long i0 = (long)pos;
            if (i0 >= fr) break;
            const long i1 = std::min(i0 + 1, fr - 1);
            const float t = (float)(pos - (double)i0);
            auto at = [&](long f, int k) { return c.samples[(size_t)f * ch + (size_t)std::min(k, ch - 1)]; };
            for (int k = 0; k < 2; ++k) out[2 * i + k] += s.gain * (at(i0, k) + (at(i1, k) - at(i0, k)) * t);
        }
    }
}

struct Player::Impl {
    ma_device device{};
    bool open = false;
    static void callback(ma_device* d, void* out, const void*, ma_uint32 n) {
        auto* p = (Player*)d->pUserData;
        float* o = (float*)out;
        if (!p->playing_.load()) {
            std::fill(o, o + 2 * (size_t)n, 0.0f);
            return;
        }
        const double t = p->pos_.load();
        std::unique_lock lk(p->mu_, std::try_to_lock);  // never wait in the audio thread: silence instead
        if (lk.owns_lock()) mix(p->sources_, t, kOutRate, o, (int)n);
        else std::fill(o, o + 2 * (size_t)n, 0.0f);
        // (a seek between the load and here wins: only advance from the time this block played)
        double expect = t;
        p->pos_.compare_exchange_strong(expect, t + (double)n / kOutRate);
    }
};

Player::Player() : impl_(std::make_unique<Impl>()) {}

Player::~Player() {
    if (impl_->open) ma_device_uninit(&impl_->device);
}

void Player::setSources(std::vector<Source> s) {
    std::lock_guard lk(mu_);
    sources_ = std::move(s);
}

bool Player::play(double time) {
    pos_.store(time);
    if (!impl_->open) {
        ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
        cfg.playback.format = ma_format_f32;
        cfg.playback.channels = 2;
        cfg.sampleRate = kOutRate;
        cfg.dataCallback = Impl::callback;
        cfg.pUserData = this;
        cfg.performanceProfile = ma_performance_profile_low_latency;
        if (ma_device_init(nullptr, &cfg, &impl_->device) != MA_SUCCESS) {
            error_ = "no audio output device";
            return false;
        }
        impl_->open = true;
    }
    playing_.store(true);
    if (ma_device_get_state(&impl_->device) != ma_device_state_started && ma_device_start(&impl_->device) != MA_SUCCESS) {
        error_ = "the audio output device didn't start";
        playing_.store(false);
        return false;
    }
    error_.clear();
    return true;
}

void Player::stop() {
    playing_.store(false);  // the device keeps running (silent): starting again is instant
}

}  // namespace audio
