#pragma once
// Audio for the timeline: sound files decoded to float samples (WAV, FLAC, MP3, through the vendored
// miniaudio), their peaks for drawing waveforms, and a small player that mixes the comp's audio
// tracks and plays them from a given time, so the viewer's playback can keep it in sync.
#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace audio {

struct Clip {
    int rate = 0, channels = 0;
    std::vector<float> samples;  // interleaved
    // the loudest sample (all channels) in each block of kPeakBlock sample frames: waveforms draw from these
    static constexpr int kPeakBlock = 256;
    std::vector<float> peaks;
    size_t frames() const { return channels > 0 ? samples.size() / (size_t)channels : 0; }
    double seconds() const { return rate > 0 ? (double)frames() / rate : 0.0; }
};

// Decode a sound file (cached by path and modification time). Null, with *err set, when it can't be read.
std::shared_ptr<const Clip> load(const std::filesystem::path& p, std::string* err = nullptr);
// The loudest sample between two times in the clip (seconds from its start), 0..1 (more when it clips).
float peak(const Clip& c, double t0, double t1);
// A clip made from samples (tests, and sounds made in code).
std::shared_ptr<const Clip> fromSamples(int rate, int channels, std::vector<float> interleaved);
// The file types load() reads, by extension (".wav"...)
bool isAudioFile(const std::filesystem::path& p);

class Player {
public:
    struct Source {
        std::shared_ptr<const Clip> clip;
        double start = 0;  // the time (s) the clip's first sample plays at
        float gain = 1;
    };
    Player();
    ~Player();
    Player(const Player&) = delete;
    Player& operator=(const Player&) = delete;

    void setSources(std::vector<Source> s);
    // Play from `time` seconds (the same clock as Source::start). False when no audio device opens.
    bool play(double time);
    void stop();
    bool playing() const { return playing_.load(); }
    double time() const { return pos_.load(); }  // where playback is now
    const std::string& error() const { return error_; }

    // The mix for `n` stereo frames from `time`, at `rate` (what the device callback plays; tests call it).
    static void mix(const std::vector<Source>& src, double time, int rate, float* out, int n);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::mutex mu_;
    std::vector<Source> sources_;
    std::atomic<double> pos_{0};
    std::atomic<bool> playing_{false};
    std::string error_;
    friend struct Impl;
};

}  // namespace audio
