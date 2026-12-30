// A multi-layer render through a few nodes, one layer viewed: what the viewer pays for the layers
// nobody looks at (#245). tests/many_layers_bench [colour layers] [width height]
// "every layer" is how it was before Engine::focus.
// many_layers_bench <layers> <width> <height> <file.exr>: only writes the test render.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include "core/Comp.h"
#include "core/Engine.h"
#include "io/ImageIO.h"
using namespace strata;

int main(int argc, char** argv) {
    registerBuiltinNodes();
    const int layers = argc > 1 ? std::atoi(argv[1]) : 16;
    Format fm;
    fm.width = argc > 3 ? std::atoi(argv[2]) : 1920, fm.height = argc > 3 ? std::atoi(argv[3]) : 1080;
    const std::string file = argc > 4 ? std::string(argv[4]) : (std::filesystem::temp_directory_path() / ("welder_layers_" + std::to_string(layers) + "_" + std::to_string(fm.width) + ".exr")).string();
    if (!std::filesystem::exists(file)) {
        ChannelSet cs = rgbaChannels();
        for (int l = 0; l < layers; ++l)
            for (const char* c : {".R", ".G", ".B", ".A"}) cs.push_back("pass" + std::to_string(100 + l) + c);
        Image im(fm.box(), cs);
        for (int y = 0; y < fm.height; ++y)
            for (int x = 0; x < fm.width; ++x)
                for (int k = 0; k < im.nch(); ++k) im.px(x, y)[k] = (float)((x * (3 + k) + y * 7) % 251) / 251.0f * (0.3f + 0.05f * (float)(k % 13));  // (each its own brightness)
        writeImage(file, im, fm);
    }
    if (argc > 4) return 0;
    auto c = std::make_unique<Comp>();
    Node* rd = c->addNode("Read", "Read1", json{{"file", file}});
    auto after = [&](const char* type, const char* name, const json& p, Node* in) {
        Node* n = c->addNode(type, name, p);
        c->setInput(n, 0, in);
        return n;
    };
    Node* grade = after("Grade", "Grade1", {{"gain", 1.2}}, rd);
    Node* blur = after("Blur", "Blur1", {{"size", 12}, {"channels", "rgb"}}, grade);
    Node* tf = after("Transform", "Transform1", {{"rotate", 3}}, blur);
    Node* defocus = after("Defocus", "Defocus1", {{"defocus", 8}, {"channels", "rgb"}}, tf);
    // passes put together: each picked by a Shuffle, graded, added up (what a CG comp does)
    Node* sum = rd;
    for (int l = 0; l < std::min(layers, 8); ++l) {
        const std::string p = "pass" + std::to_string(100 + l), k = std::to_string(l);
        Node* s = after("Shuffle", ("S" + k).c_str(), {{"mapping", {{"R", p + ".R"}, {"G", p + ".G"}, {"B", p + ".B"}}}}, rd);
        Node* g = after("Grade", ("G" + k).c_str(), {{"gain", 0.9}}, s);
        Node* m = after("Merge", ("M" + k).c_str(), {{"operation", "plus"}}, sum);
        c->setInput(m, 1, g);
        sum = m;
    }
    std::printf("%d channels, %dx%d\n%-34s %12s %12s   %s\n", 4 + 4 * layers, fm.width, fm.height, "viewed", "every layer", "one layer", "tiles kept (MB)");
    for (auto& [label, n] : std::vector<std::pair<const char*, Node*>>{{"Read", rd}, {"... Grade", grade}, {"... Blur", blur}, {"... Transform", tf}, {"... Defocus", defocus}, {"8 passes, graded and added", sum}}) {
        double t[2], mb[2];
        for (int one = 0; one < 2; ++one) {
            rd->clearCaches();
            EngineOptions o;
            o.cacheBytes = size_t(4) << 30;
            Engine e(o);
            const auto t0 = std::chrono::steady_clock::now();
            if (one) e.focus({n}, "rgba", 1);
            e.renderRegion(n, 1, fm.box(), one ? e.shownChannels(n, 1) : ChannelSet{});
            t[one] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            mb[one] = (double)e.cacheStats().bytes / (1 << 20);
        }
        std::printf("%-34s %9.0f ms %9.0f ms   %.0f -> %.0f\n", label, t[0], t[1], mb[0], mb[1]);
    }
    return 0;
}
