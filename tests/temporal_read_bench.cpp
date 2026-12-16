// A temporal node over a big EXR sequence, rendered once in the viewer at a proxy scale: the
// shape of a slow comp from the Performance panel (Read -> TemporalTracer, trail 24 -> Merge, 0.5).
//   tests/temporal_read_bench [frames-folder] [scale] [trail] [cacheMB]   (BENCH_AHEAD=k: then k more
//   engines render the frames before, as playback read-ahead does; STRATA_DEBUG_READS=1 lists decodes)
// Without a folder, writes 26 4608x3164 RGBA half EXRs to the temp folder first.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <thread>
#include <vector>
#include "core/Comp.h"
#include "core/Engine.h"
#include "io/ImageIO.h"
using namespace strata;

static double ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
    registerBuiltinNodes();
    std::string dir = argc > 1 ? argv[1] : "";
    const double sc = argc > 2 ? std::atof(argv[2]) : 0.5;
    const int trail = argc > 3 ? std::atoi(argv[3]) : 24;
    const long cacheMB = argc > 4 ? std::atol(argv[4]) : 3072;
    const int last = 30, first = last - 25;
    if (dir.empty() || dir == "-") {
        dir = (std::filesystem::temp_directory_path() / "welder_tracer_seq").string();
        std::filesystem::create_directories(dir);
        Format fm;
        fm.width = 4608, fm.height = 3164;
        for (int f = first; f <= last; ++f) {
            char name[64];
            std::snprintf(name, sizeof name, "/plate.%04d.exr", f);
            if (std::filesystem::exists(dir + name)) continue;
            Image im(fm.box(), {"R", "G", "B", "A"});
            for (int y = 0; y < fm.height; ++y)
                for (int x = 0; x < fm.width; ++x) {
                    float* p = im.px(x, y);
                    const int xs = x + f * 9;
                    p[0] = (float)((xs * 13 + y * 7) % 251) / 251.f;
                    p[1] = (float)((xs * 3 + y * 17) % 241) / 241.f;
                    p[2] = (float)((xs ^ y) & 255) / 255.f;
                    p[3] = 1;
                }
            writeImage(dir + name, im, fm);
        }
    }
    auto c = std::make_unique<Comp>();
    c->firstFrame = first, c->lastFrame = last;
    Node* rd = c->addNode("Read", "Read1", json{{"file", dir + "/plate.####.exr"}, {"first", first}, {"last", last}});
    Node* tt = c->addNode("TemporalTracer", "TemporalTracer1", json{{"trail_length", trail}});
    c->setInput(tt, 0, rd);
    Node* mg = c->addNode("Merge", "Merge1", json{});
    c->setInput(mg, 0, rd);
    c->setInput(mg, 1, tt);
    EngineOptions o;
    o.cacheBytes = size_t(cacheMB) << 20;
    o.profile = true;
    Engine e(o);
    e.setScale(sc);
    Engine::graphChanged();
    auto t0 = std::chrono::steady_clock::now();
    e.renderRegion(mg, last, mg->format(e, last).box());
    const double t = ms(t0);
    auto st = e.cache().stats();
    if (const char* k = std::getenv("BENCH_AHEAD")) {  // also K read-ahead-like engines on the frames before
        std::vector<std::thread> ts;
        std::vector<std::unique_ptr<Engine>> es;
        for (int i = 1; i <= std::atoi(k); ++i) {
            EngineOptions ao;
            ao.cacheBytes = size_t(512) << 20;
            ao.threads = 2;
            es.push_back(std::make_unique<Engine>(ao));
            Engine* ep = es.back().get();
            ep->setScale(sc);
            ts.emplace_back([ep, mg, f = last - i] { ep->renderRegion(mg, f, mg->format(*ep, f).box()); });
        }
        for (auto& t : ts) t.join();
        std::printf("with %s read-ahead engines: %.0f ms\n", k, ms(t0));
    }
    std::printf("scale %g, trail %d, %d threads: %.0f ms (cache %.0f of %.0f MB, %llu evicted)\n", sc, trail, e.threads(), t,
                st.bytes / 1048576.0, st.budget / 1048576.0, (unsigned long long)st.evictions);
    for (auto& n : e.profile()) std::printf("  %-18s %9.0f ms  %5d tiles\n", n.node.c_str(), n.ms, n.tiles);
}
