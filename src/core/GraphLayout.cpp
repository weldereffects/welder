#include "GraphLayout.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <numeric>

namespace strata::layout {

namespace {

constexpr float kGapX = 44;       // between columns
constexpr float kTreeGapX = 100;  // between separate trees
constexpr float kGapY = 36;       // between nodes on a pipe
constexpr float kGapDot = 28;     // between a node and the centre of a Dot
constexpr float kGapBox = 36;     // more, where a pipe goes in or out of a backdrop (its title sits there)
constexpr float kGapRun = 22;     // between two level pipes
constexpr float kDotR = 6;
constexpr int kShortSpur = 2;     // a dead-end branch of up to this many nodes may have the trunk wait for it
constexpr double kFar = 1e9;

// A node's main run: the nodes one straight pipe goes through, top to bottom, and where its end plugs
// in. With no nodes, a pipe of its own from `src` round to a side input.
struct Block {
    struct Tap {
        int item, edge;
    };
    std::vector<int> chain;
    int src = -1;  // what feeds the top, when that's in another block
    std::vector<Tap> taps;
    std::vector<int> kids;
    int parent = -1;
    bool right = true;
    bool spur = false;  // feeds nothing: hangs off its source
    // placement
    double start = 0, end = 0;  // the stretch of the parent's chain it runs along (see place())
    bool free = false;          // nothing outside feeds it
    int level = 0;
    float line = 0, l = 0, r = 0;  // the end of its pipe (relative to the parent's while measuring) and its reach
};

struct Con {  // y[to] >= y[from] + d
    int to;
    float d;
};

class Arranger {
public:
    explicit Arranger(const std::vector<Item>& it) : items(it) {}

    Result run() {
        const int n = (int)items.size();
        blockOf.assign(n, -1);
        indexIn.assign(n, 0);
        mainEdge.assign(n, -1);
        row.assign(n, -1);
        for (int i = 0; i < n; ++i)  // the main pipe: the first one into the top
            for (size_t e = 0; e < items[i].in.size() && mainEdge[i] < 0; ++e)
                if (!items[i].in[e].soft && items[i].in[e].side == Edge::Top) mainEdge[i] = (int)e;
        makeBlocks();
        makeConstraints();
        for (size_t b = 0; b < blocks.size(); ++b)
            if (blocks[b].parent < 0) place((int)b);
        placeAcross();
        // Solve, then keep level pipes off the nodes and off each other, until nothing is left to move.
        for (int pass = 0; pass < 80; ++pass) {
            solve();
            if (!separate()) break;
        }
        return result();
    }

private:
    const std::vector<Item>& items;
    std::vector<Block> blocks;
    std::vector<int> tops;     // separate trees, left to right
    std::vector<int> blockOf, indexIn, mainEdge;
    std::vector<int> row;      // per item: its row of Dots' variable, or -1
    std::map<std::pair<int, int>, int> run_;  // (item, edge): the level pipe above it into its top, a variable
    std::vector<std::vector<Con>> out;        // the constraints, per variable; items are the first variables
    std::vector<float> y, x;
    std::vector<char> seen;

    const Edge& edgeOf(const Block::Tap& t) const { return items[t.item].in[t.edge]; }

    // ---- which node is on which pipe
    void addChain(int b, int end) {
        std::vector<int> up;
        for (int i = end; i >= 0;) {
            up.push_back(i);
            blockOf[i] = b;
            if (mainEdge[i] < 0) break;
            const int s = items[i].in[mainEdge[i]].src;
            if (blockOf[s] >= 0) {
                blocks[b].src = s;
                break;
            }
            i = s;
        }
        std::reverse(up.begin(), up.end());
        for (size_t k = 0; k < up.size(); ++k) indexIn[up[k]] = (int)k;
        blocks[b].chain = std::move(up);
    }

    // The side inputs along a chain, top to bottom.
    void addBranches(int first) {
        struct At {
            int b;
            size_t i, e;
            std::vector<int> order;
        };
        std::vector<At> todo{{first, 0, 0, {}}};
        while (!todo.empty()) {
            At& a = todo.back();
            const int b = a.b;
            if (a.i >= blocks[b].chain.size()) {
                todo.pop_back();
                continue;
            }
            const int m = blocks[b].chain[a.i];
            if (a.e == 0) {  // into the top first, left to right, then the sides, top to bottom
                a.order.clear();
                for (size_t e = 0; e < items[m].in.size(); ++e)
                    if ((int)e != mainEdge[m] && !items[m].in[e].soft) a.order.push_back((int)e);
                std::stable_sort(a.order.begin(), a.order.end(), [&](int p, int q) {
                    const Edge &P = items[m].in[p], &Q = items[m].in[q];
                    const bool tp = P.side == Edge::Top, tq = Q.side == Edge::Top;
                    if (tp != tq) return tp;
                    return tp ? P.px < Q.px : P.py < Q.py;
                });
            }
            if (a.e >= a.order.size()) {
                ++a.i, a.e = 0;
                continue;
            }
            const int e = a.order[a.e++];
            const Edge& ed = items[m].in[e];
            const bool right = ed.side != Edge::Left;
            const int s = ed.src;
            if (blockOf[s] >= 0) {
                // the end of a branch next to this one: its pipe carries on down to here
                Block& o = blocks[blockOf[s]];
                if (o.parent == b && !o.spur && o.right == right && o.chain.back() == s) {
                    o.taps.push_back({m, e});
                    continue;
                }
            }
            const int k = (int)blocks.size();
            blocks.push_back({});
            blocks[k].parent = b;
            blocks[k].right = right;
            blocks[k].taps.push_back({m, e});
            blocks[b].kids.push_back(k);
            if (blockOf[s] >= 0) blocks[k].src = s;
            else {
                addChain(k, s);
                todo.push_back({k, 0, 0, {}});
            }
        }
    }

    void makeBlocks() {
        const int n = (int)items.size();
        // the ends: what nothing takes from. A viewer on a node something else uses hangs beside it.
        std::vector<int> users(n, 0), comp(n);
        std::iota(comp.begin(), comp.end(), 0);
        std::function<int(int)> top = [&](int i) {
            while (comp[i] != i) i = comp[i] = comp[comp[i]];
            return i;
        };
        for (int i = 0; i < n; ++i)
            for (auto& e : items[i].in)
                if (!e.soft) ++users[e.src], comp[top(i)] = top(e.src);
        std::vector<int> depth(n, -1), ends;
        for (int i = 0; i < n; ++i) {
            if (users[i] == 0) ends.push_back(i);
            // how long the longest way up is, without recursion
            std::vector<int> st{i};
            while (!st.empty()) {
                const int j = st.back();
                if (depth[j] >= 0) {
                    st.pop_back();
                    continue;
                }
                int d = 0;
                bool ready = true;
                for (auto& e : items[j].in) {
                    if (e.soft) continue;
                    if (depth[e.src] < 0) st.push_back(e.src), ready = false;
                    else d = std::max(d, depth[e.src] + 1);
                }
                if (ready) depth[j] = d, st.pop_back();
            }
        }
        std::map<int, float> left;
        for (int i : ends) {
            auto [it, fresh] = left.try_emplace(top(i), items[i].x);
            if (!fresh) it->second = std::min(it->second, items[i].x);
        }
        auto beside = [&](int i) { return items[i].viewer && mainEdge[i] >= 0 && users[items[i].in[mainEdge[i]].src] > 1; };
        std::stable_sort(ends.begin(), ends.end(), [&](int a, int b) {
            const int ca = top(a), cb = top(b);
            if (ca != cb) return left[ca] != left[cb] ? left[ca] < left[cb] : ca < cb;
            const bool va = beside(a), vb = beside(b);
            if (va != vb) return vb;
            return depth[a] != depth[b] ? depth[a] > depth[b] : items[a].x < items[b].x;
        });
        for (int i : ends) {
            const int b = (int)blocks.size();
            blocks.push_back({});
            addChain(b, i);
            if (const int s = blocks[b].src; s >= 0) {  // off a node already placed: hangs from it
                const int p = blockOf[s];
                blocks[b].spur = true;
                blocks[b].parent = p;
                blocks[b].right = blocks[p].parent < 0 || blocks[p].right;
                blocks[p].kids.push_back(b);
            } else
                tops.push_back(b);
            addBranches(b);
        }
    }

    // ---- what has to be below what
    void need(int from, float d, int to) { out[from].push_back({to, d}); }
    int variable() {
        out.emplace_back();
        return (int)out.size() - 1;
    }
    bool viewerSpur(const Block& b) const { return b.spur && items[b.chain[0]].viewer; }
    // Under item i, where its pipe leaves: its row of Dots if it has one.
    void under(int i, float gapNode, float gapDot, int to, float off = 0) {
        if (row[i] >= 0) need(row[i], gapDot + off, to);
        else need(i, items[i].below + gapNode + off, to);
    }
    // The variable and offset of a tap's level pipe.
    std::pair<int, float> level(const Block::Tap& t) const {
        const Edge& e = edgeOf(t);
        if (e.side != Edge::Top) return {t.item, e.py};
        return {run_.at({t.item, t.edge}), 0.0f};
    }

    void makeConstraints() {
        const int n = (int)items.size();
        out.assign(n, {});
        for (auto& b : blocks)
            if (b.src >= 0 && row[b.src] < 0 && !viewerSpur(b)) {
                row[b.src] = variable();
                need(b.src, items[b.src].below + kGapDot, row[b.src]);
            }
        // level pipes into a top, one above the other
        std::vector<std::vector<int>> runs(n);
        for (auto& b : blocks)
            for (auto& t : b.taps)
                if (edgeOf(t).side == Edge::Top) runs[t.item].push_back(t.edge);
        for (int i = 0; i < n; ++i) {
            auto& r = runs[i];
            std::sort(r.begin(), r.end(), [&](int p, int q) { return items[i].in[p].px < items[i].in[q].px; });
            int last = -1;
            for (int e : r) {
                const int v = variable();
                run_[{i, e}] = v;
                if (last >= 0) need(last, kGapRun, v);
                last = v;
            }
            if (last >= 0) need(last, kGapDot + items[i].above, i);
        }
        auto above = [&](int s, int d) {  // s feeds d's main input, straight down
            const float box = items[s].box != items[d].box ? kGapBox : 0;
            under(s, kGapY + box, kGapDot + box, d, items[d].above);
            if (!runs[d].empty()) under(s, kGapDot + box, kGapRun + box, run_.at({d, runs[d][0]}));
        };
        for (auto& b : blocks) {
            if (b.src >= 0 && !b.chain.empty()) {
                if (viewerSpur(b)) need(b.src, items[b.src].below + kGapY, b.chain[0]);
                else above(b.src, b.chain[0]);
            }
            for (size_t k = 1; k < b.chain.size(); ++k) above(b.chain[k - 1], b.chain[k]);
            for (size_t k = 0; k < b.taps.size(); ++k) {
                const auto [v, d] = level(b.taps[k]);
                const int from = b.chain.empty() ? b.src : b.chain.back();
                const int box = items[from].box != items[b.taps[k].item].box && items[from].box >= 0 ? 12 : 0;
                if (k == 0) under(from, kGapDot + (float)box, kGapDot, v, -d);
                else {
                    const auto [pv, pd] = level(b.taps[k - 1]);
                    if (pv != v) need(pv, pd + kGapRun - d, v);
                }
            }
        }
    }

    // Whether anything in `from` is already held above `to`.
    bool leads(const std::vector<int>& from, int to) {
        seen.assign(out.size(), 0);
        std::vector<int> st;
        for (int v : from)
            if (!seen[v]) seen[v] = 1, st.push_back(v);
        while (!st.empty()) {
            const int v = st.back();
            st.pop_back();
            if (v == to) return true;
            for (auto& c : out[v])
                if (!seen[c.to]) seen[c.to] = 1, st.push_back(c.to);
        }
        return false;
    }

    // ---- columns
    // The branches beside a chain, each in the nearest column where nothing crosses it. Those that run
    // along separate stretches of the trunk share a column, one below the other; one that runs past
    // another goes outside it.
    std::vector<int> place(int bi) {
        std::vector<int> mine = blocks[bi].chain;
        const std::vector<int> kids = blocks[bi].kids;
        std::map<int, std::vector<int>> inside;
        std::map<int, int> kidOf;
        for (int k : kids) {
            inside[k] = place(k);
            for (int i : inside[k]) kidOf[i] = k;
            mine.insert(mine.end(), inside[k].begin(), inside[k].end());
        }
        for (int k : kids) {
            Block& b = blocks[k];
            if (b.spur) {
                const bool small = b.chain.size() <= (size_t)kShortSpur && b.kids.empty();
                b.end = small ? indexIn[b.src] + 0.25 : kFar;
            } else {
                const auto& t = b.taps.back();
                const Edge& e = edgeOf(t);
                double rank = 0;
                if (e.side == Edge::Top) {
                    for (auto& o : items[t.item].in) rank += o.side == Edge::Top && o.px < e.px;
                    rank = -0.5 + 0.001 * rank;
                }
                b.end = indexIn[t.item] + rank;
            }
            b.start = b.end;
            b.free = !b.spur;
        }
        // where what feeds it from outside sits (from a sibling: as far up as that goes)
        for (bool grew = true; grew;) {
            grew = false;
            for (int k : kids) {
                Block& b = blocks[k];
                auto from = [&](int s) {
                    double at = -1;
                    if (blockOf[s] == bi) at = indexIn[s] + 0.25;
                    else if (auto it = kidOf.find(s); it != kidOf.end()) {
                        if (it->second == k) return;
                        at = blocks[it->second].start;
                    }
                    b.free = false;
                    if (at < b.start) b.start = at, grew = true;
                };
                if (b.src >= 0) from(b.src);
                for (int i : inside[k])
                    for (auto& e : items[i].in)
                        if (!e.soft) from(e.src);
            }
        }
        for (bool right : {false, true}) {
            std::vector<int> side;
            for (int k : kids)
                if (blocks[k].right == right) side.push_back(k);
            std::stable_sort(side.begin(), side.end(), [&](int p, int q) {
                const Block &P = blocks[p], &Q = blocks[q];
                return P.end != Q.end ? P.end < Q.end : P.end >= kFar ? P.start > Q.start : false;
            });
            for (size_t a = 0; a < side.size(); ++a) {
                Block& b = blocks[side[a]];
                std::vector<int> vars = inside[side[a]];
                int last = -1;  // the last branch wholly above this one's stretch
                std::vector<int> spurs;
                for (size_t c = 0; c < a; ++c) {
                    const Block& o = blocks[side[c]];
                    if (o.end < b.start) {
                        if (o.spur) spurs.push_back(side[c]);
                        else last = side[c];
                    } else
                        b.level = std::max(b.level, o.level + 1);
                }
                if (last >= 0) {  // everything on it below the other's level pipe
                    const auto [v, d] = level(blocks[last].taps.back());
                    if (leads(vars, v)) b.level = std::max(b.level, blocks[last].level + 1);
                    else
                        for (int i : vars) {
                            const bool title = items[i].box >= 0 && items[i].box != items[blocks[last].chain.empty() ? blocks[last].src : blocks[last].chain.back()].box;
                            need(v, d + kGapDot + items[i].above + (title ? kGapBox : 0), i);
                        }
                }
                for (int s : spurs) {
                    std::vector<int> under = vars;
                    if (b.src >= 0 && blockOf[b.src] == bi && row[b.src] >= 0) under.push_back(row[b.src]);
                    for (int i : inside[s]) {
                        if (leads(under, i)) {
                            b.level = std::max(b.level, blocks[s].level + 1);
                            continue;
                        }
                        for (int u : under) need(i, items[i].below + kGapDot + (u < (int)items.size() ? items[u].above : 0), u);
                    }
                }
            }
        }
        return mine;
    }

    float mainX(int i) const { return mainEdge[i] < 0 ? 0.0f : items[i].in[mainEdge[i]].px; }

    // Where a block's columns are, from the end of its own pipe.
    void measure(int bi) {
        for (int k : blocks[bi].kids) measure(k);
        Block& b = blocks[bi];
        float c = 0;
        b.l = b.r = kDotR;
        for (size_t k = b.chain.size(); k-- > 0;) {
            const Item& it = items[b.chain[k]];
            x[b.chain[k]] = c;
            b.l = std::max(b.l, it.l - c), b.r = std::max(b.r, it.r + c);
            c += mainX(b.chain[k]);
        }
        for (bool right : {false, true}) {
            std::map<int, std::pair<float, float>> col;  // per level: the widest reach towards the trunk, and away
            for (int k : b.kids)
                if (const Block& o = blocks[k]; o.right == right) {
                    auto& w = col[o.level];
                    w.first = std::max(w.first, right ? o.l : o.r);
                    w.second = std::max(w.second, right ? o.r : o.l);
                }
            float reach = right ? b.r : b.l;
            std::map<int, float> at;
            for (auto& [lv, w] : col) {
                at[lv] = reach + kGapX + w.first;
                reach = at[lv] + w.second;
            }
            for (int k : b.kids)
                if (blocks[k].right == right) blocks[k].line = right ? at[blocks[k].level] : -at[blocks[k].level];
            (right ? b.r : b.l) = reach;
        }
    }
    void shift(int bi, float dx) {
        Block& b = blocks[bi];
        b.line += dx;
        for (int i : b.chain) x[i] += b.line;
        for (int k : b.kids) shift(k, b.line);
    }
    void placeAcross() {
        x.assign(items.size(), 0);
        float at = 0;
        for (size_t k = 0; k < tops.size(); ++k) {
            measure(tops[k]);
            Block& b = blocks[tops[k]];
            const float to = k == 0 ? 0 : at + kTreeGapX + b.l;
            at = to + b.r;
            shift(tops[k], to);
        }
    }

    // ---- heights
    void collect(int bi, std::vector<int>& v) const {  // everything that moves with a block
        const Block& b = blocks[bi];
        for (int i : b.chain) {
            v.push_back(i);
            if (row[i] >= 0) v.push_back(row[i]);
            for (size_t e = 0; e < items[i].in.size(); ++e)
                if (auto it = run_.find({i, (int)e}); it != run_.end()) v.push_back(it->second);
        }
        for (int k : b.kids) collect(k, v);
    }
    void solve() {
        const int n = (int)out.size();
        std::vector<int> deg(n, 0), order;
        for (auto& o : out)
            for (auto& c : o) ++deg[c.to];
        for (int i = 0; i < n; ++i)
            if (!deg[i]) order.push_back(i);
        y.assign(n, 0);
        for (int i = 0; i < (int)items.size(); ++i) y[i] = items[i].above;
        for (size_t k = 0; k < order.size(); ++k)
            for (auto& c : out[order[k]]) {
                y[c.to] = std::max(y[c.to], y[order[k]] + c.d);
                if (--deg[c.to] == 0) order.push_back(c.to);
            }
        auto slack = [&](int v) {
            float s = std::numeric_limits<float>::max();
            for (auto& c : out[v]) s = std::min(s, y[c.to] - c.d - y[v]);
            return s;
        };
        // Everything is as high as it goes. A run that starts with its own source comes down to the first
        // place something joins it or leaves it, and a branch of its own down to where it plugs in.
        std::vector<char> loose(n, 0);
        for (auto& [k, v] : run_) loose[v] = 1;
        for (auto& b : blocks) {
            if (b.src >= 0) continue;
            for (int i : b.chain) {
                loose[i] = 1;
                if (row[i] >= 0) break;
                bool joined = false;
                for (size_t e = 0; e < items[i].in.size(); ++e) joined = joined || ((int)e != mainEdge[i] && !items[i].in[e].soft);
                if (joined) {
                    loose[i] = 0;
                    break;
                }
            }
        }
        for (size_t k = order.size(); k-- > 0;)
            if (loose[order[k]])
                if (const float s = slack(order[k]); s < 1e8f && s > 0) y[order[k]] += s;
        std::function<void(int)> hang = [&](int bi) {
            const Block& b = blocks[bi];
            if (b.free) {
                std::vector<int> all;
                collect(bi, all);
                seen.assign(n, 0);
                for (int v : all) seen[v] = 1;
                float s = std::numeric_limits<float>::max();
                for (int v : all)
                    for (auto& c : out[v])
                        if (!seen[c.to]) s = std::min(s, y[c.to] - c.d - y[v]);
                if (s > 0 && s < 1e8f)
                    for (int v : all) y[v] += s;
            }
            std::vector<int> kids = b.kids;
            std::stable_sort(kids.begin(), kids.end(), [&](int p, int q) { return blocks[p].end > blocks[q].end; });
            for (int k : kids) hang(k);
        };
        for (int t : tops) hang(t);
    }

    // ---- level pipes
    struct Run {
        float x0, x1;
        int var;
        float off;
        int net;   // whose output it carries
        int into;  // the item it enters from the side, or -1
        bool fan;  // a source's row of Dots
    };
    std::vector<Run> levelPipes() const {
        std::vector<Run> r;
        std::map<int, std::pair<float, float>> fan;
        for (auto& b : blocks) {
            if (b.src >= 0 && !viewerSpur(b)) {
                auto [it, fresh] = fan.try_emplace(b.src, x[b.src], x[b.src]);
                const float at = topLine(b);
                it->second.first = std::min(it->second.first, at);
                it->second.second = std::max(it->second.second, at);
            }
            for (auto& t : b.taps) {
                const auto [v, d] = level(t);
                const float px = x[t.item] + edgeOf(t).px;
                r.push_back({std::min(px, b.line), std::max(px, b.line), v, d, b.chain.empty() ? b.src : b.chain.back(),
                             edgeOf(t).side == Edge::Top ? -1 : t.item, false});
            }
        }
        for (auto& [s, w] : fan) r.push_back({w.first, w.second, row[s], 0, s, -1, true});
        return r;
    }
    float topLine(const Block& b) const { return b.chain.empty() ? b.line : x[b.chain[0]] + mainX(b.chain[0]); }

    // A branch whose pipe would run over a node of another in the same column gets a column of its own.
    bool splitColumn(int a, int c) {
        std::map<int, int> up;  // a's ancestors, and which kid of each leads to it
        for (int b = a, kid = -1; b >= 0; kid = b, b = blocks[b].parent) up[b] = kid;
        int kc = -1;
        while (c >= 0 && !up.count(c)) kc = c, c = blocks[c].parent;
        if (c < 0) return false;
        const int ka = up[c];
        if (ka < 0 || kc < 0 || blocks[ka].right != blocks[kc].right || blocks[ka].level != blocks[kc].level) return false;
        const int outer = blocks[ka].end != blocks[kc].end ? (blocks[ka].end > blocks[kc].end ? ka : kc) : blocks[ka].start < blocks[kc].start ? ka : kc;
        const int lv = blocks[outer].level;
        for (int k : blocks[c].kids)
            if (blocks[k].right == blocks[outer].right && (k == outer || blocks[k].level > lv)) ++blocks[k].level;
        return true;
    }
    bool splitColumns() {
        const int n = (int)items.size();
        auto over = [&](float px, float y0, float y1, int b, int from, int to) {
            for (int i = 0; i < n; ++i)
                if (i != from && i != to && px > x[i] - items[i].l - 4 && px < x[i] + items[i].r + 4 && y1 > y[i] - items[i].above - 4 &&
                    y0 < y[i] + items[i].below + 4 && splitColumn(b, blockOf[i]))
                    return true;
            return false;
        };
        for (size_t k = 0; k < blocks.size(); ++k) {
            const Block& b = blocks[k];
            if (viewerSpur(b)) continue;
            int from = b.src;
            for (int i : b.chain) {
                if (from >= 0 && over(x[i] + mainX(i), row[from] >= 0 ? y[row[from]] : y[from] + items[from].below, y[i], (int)k, from, i)) return true;
                from = i;
            }
            if (b.taps.empty()) continue;
            const auto [v, d] = level(b.taps.back());
            if (over(b.line, row[from] >= 0 ? y[row[from]] : y[from] + items[from].below, y[v] + d, (int)k, from, -1)) return true;
        }
        return false;
    }

    bool separate() {
        if (splitColumns()) {
            for (auto& b : blocks) b.line = 0;
            placeAcross();
            return true;
        }
        const auto runs = levelPipes();
        bool moved = false;
        const int n = (int)items.size();
        for (auto& r : runs) {
            const float ry = y[r.var] + r.off;
            for (int i = 0; i < n; ++i) {
                const Item& it = items[i];
                if (i == r.into || r.x1 < x[i] - it.l - 4 || r.x0 > x[i] + it.r + 4) continue;
                if (ry < y[i] - it.above - 9 || ry > y[i] + it.below + 9 || r.var == i) continue;
                // a fan goes over the nodes it passes, a pipe on its way in goes under them
                const bool canUnder = !leads({i}, r.var), canOver = !leads({r.var}, i);
                if (r.fan ? canUnder : !canOver && canUnder) need(r.var, r.off + kGapDot + it.above, i), moved = true;
                else if (canOver) need(i, it.below + kGapDot - r.off, r.var), moved = true;
            }
        }
        for (size_t a = 0; a < runs.size(); ++a)
            for (size_t b = a + 1; b < runs.size(); ++b) {
                const Run &A = runs[a], &B = runs[b];
                if (A.net == B.net || A.var == B.var || A.x1 + 8 < B.x0 || B.x1 + 8 < A.x0) continue;
                const float ya = y[A.var] + A.off, yb = y[B.var] + B.off;
                if (std::fabs(ya - yb) >= 15) continue;
                const Run &U = ya <= yb ? A : B, &D = ya <= yb ? B : A;
                if (!leads({D.var}, U.var)) need(U.var, U.off + kGapRun - D.off, D.var), moved = true;
                else if (!leads({U.var}, D.var)) need(D.var, D.off + kGapRun - U.off, U.var), moved = true;
            }
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) {
                const Item &a = items[i], &b = items[j];
                if (x[i] + a.r + 8 < x[j] - b.l || x[j] + b.r + 8 < x[i] - a.l) continue;
                if (y[i] + a.below + 8 < y[j] - b.above || y[j] + b.below + 8 < y[i] - a.above) continue;
                const bool first = y[i] <= y[j];
                const int u = first ? i : j, d = first ? j : i;
                if (!leads({d}, u)) need(u, items[u].below + kGapY + items[d].above, d), moved = true;
                else if (!leads({u}, d)) need(d, items[d].below + kGapY + items[u].above, u), moved = true;
            }
        return moved;
    }

    // ---- positions, Dots and what plugs into them
    Result result() const {
        Result res;
        const int n = (int)items.size();
        res.x = x;
        res.y.assign(y.begin(), y.begin() + n);
        res.anchor = tops.empty() ? -1 : blocks[tops[0]].chain.back();
        std::vector<std::vector<int>> fans(n);
        for (size_t b = 0; b < blocks.size(); ++b)
            if (blocks[b].src >= 0 && !viewerSpur(blocks[b])) fans[blocks[b].src].push_back((int)b);
        std::vector<int> under(n, -1);  // the Dot below an item, on its own pipe
        auto dot = [&](float px, float py, int src, int from) {
            res.dots.push_back({px, py, src, from});
            return (int)res.dots.size() - 1;
        };
        auto taps = [&](const Block& b, int src, int from) {
            for (auto& t : b.taps) {
                const auto [v, d] = level(t);
                const float ty = y[v] + d;
                from = dot(b.line, ty, src, from);
                int last = from;
                if (edgeOf(t).side == Edge::Top) last = dot(x[t.item] + edgeOf(t).px, ty, src, from);
                res.links.push_back({t.item, t.edge, last});
            }
        };
        for (int s = 0; s < n; ++s) {
            if (fans[s].empty()) continue;
            const float ry = y[row[s]];
            under[s] = dot(x[s], ry, s, -1);
            auto f = fans[s];
            std::sort(f.begin(), f.end(), [&](int p, int q) { return topLine(blocks[p]) < topLine(blocks[q]); });
            const auto mid = std::partition_point(f.begin(), f.end(), [&](int p) { return topLine(blocks[p]) < x[s]; });
            auto go = [&](int b, int& prev) {
                prev = dot(topLine(blocks[b]), ry, s, prev);
                if (blocks[b].chain.empty()) taps(blocks[b], s, prev);
                else res.links.push_back({blocks[b].chain[0], mainEdge[blocks[b].chain[0]], prev});
            };
            int prev = under[s];
            for (auto it = mid; it != f.end(); ++it) go(*it, prev);
            prev = under[s];
            for (auto it = std::make_reverse_iterator(mid); it != f.rend(); ++it) go(*it, prev);
        }
        for (auto& b : blocks) {
            for (size_t k = 1; k < b.chain.size(); ++k)
                if (under[b.chain[k - 1]] >= 0) res.links.push_back({b.chain[k], mainEdge[b.chain[k]], under[b.chain[k - 1]]});
            if (!b.chain.empty()) taps(b, b.chain.back(), under[b.chain.back()]);
        }
        return res;
    }
};

}  // namespace

Result arrange(const std::vector<Item>& items) {
    if (items.empty()) return {};
    return Arranger(items).run();
}

}  // namespace strata::layout
