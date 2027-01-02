// Where a node's picture ends up further down the graph: the 2D transforms (Transform, corner pins,
// trackers, Reformat...) between it and a later node, as one matrix. The viewer draws a Roto's shapes
// and strokes through it, so they sit on the picture shown (#273).
#pragma once

#include "Roto.h"
#include "core/Node.h"

namespace strata {

// `from`'s picture -> `to`'s picture at `frame`, in full-resolution pixels (the engine has to be at
// scale 1). Identity when `to` doesn't take `from`, or nothing between them moves the picture. Where
// both inputs of a node lead to `from`, the way through its main input counts. Warps that aren't one
// matrix (GridWarp, LensDistortion, STMap...) count as not moving it.
roto::Xf pictureMap(Engine& e, Node* from, Node* to, double frame);

}  // namespace strata
