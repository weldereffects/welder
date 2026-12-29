// The node graph's auto-align (Alt+Shift+A), as plain geometry: no UI, no Comp.
//
// The look it goes for: the main (B) pipe runs straight down, every side branch has a column of its
// own next to it and comes in level with the node it feeds, one source feeding several branches fans
// out from a level row of Dots, and pipes only run straight down or straight across, turning on Dots.
// Nothing overlaps and no pipe runs over a node.
#pragma once

#include <vector>

namespace strata::layout {

// Graph units, y down, as in the node graph.
struct Edge {
    enum Side { Top, Left, Right };
    int src = -1;       // the item it comes from
    Side side = Top;    // where it enters
    float px = 0;       // the port, from the item's centre line
    float py = 0;       // and from the item's top
    bool soft = false;  // drawn as it falls: no say in the layout, no Dots
};

struct Item {
    float l = 50, r = 50;       // how far it reaches left and right of its centre line (its output is on the line)
    float above = 0, below = 22;  // and above / below its top: a note may sit there; the output leaves the bottom
    std::vector<Edge> in;       // in input order
    int box = -1;               // the backdrop it's on: a little more room where a pipe crosses the edge of one
    bool viewer = false;        // shown beside what it looks at, never joined with Dots
    float x = 0;                // where it is now: only the order of separate trees is taken from it
};

struct Dot {
    float x = 0, y = 0;  // its centre
    int src = -1;        // the item whose output it carries
    int from = -1;       // the Dot before it (an index; always a smaller one), -1: the item itself
};

struct Link {  // items[item].in[edge] takes its input from this Dot
    int item = 0, edge = 0, dot = 0;
};

struct Result {
    std::vector<float> x, y;  // per item: centre line and top
    std::vector<Dot> dots;
    std::vector<Link> links;  // edges not listed take the item itself
    int anchor = -1;          // the bottom of the first tree's trunk
};

// The edges must not form a loop.
Result arrange(const std::vector<Item>& items);

}  // namespace strata::layout
