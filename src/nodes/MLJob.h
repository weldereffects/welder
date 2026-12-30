// One run of an ML node (nodes/MLNodes.h), shared by the editor (ui/AppML.cpp) and `welder run`
// (cli/main.cpp): what the job is, writing its inputs for the worker, and putting the finished
// result on the node.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "MLNodes.h"

namespace strata {
class Comp;
}

namespace strata::mlnodes {

struct JobPlan {
    JobSpec spec;
    std::vector<int> frames;
    json cameras = json::array();
    std::vector<float> points;  // rows of 6: position, colour (-1: none)
    std::string key;            // hash of everything the job depends on
};

// What running `slot` of `n` means now. Reads the comp (hold it still). Throws std::runtime_error with the reason
// when it can't run (not connected, models missing, no camera, ...).
JobPlan planJob(Comp& comp, MLNode& n, const std::string& slot, Engine& e);

// Calls its argument with the comp held still (the editor: read-locked, one frame at a time so edits get in).
using WithComp = std::function<void(const std::function<void(Comp*)>&)>;
// Before each input frame; throw to stop.
using WriteProgress = std::function<void(int done, int total, const std::string& what)>;

// Render the inputs and write the job's folder (in/, job.json), replacing one left there. It isn't queued.
void writeJob(const JobPlan& plan, const std::string& node, Engine& e, const WithComp& withComp, const WriteProgress& progress);

// params "ml": {slot: {field: key}}
void setJobSlot(Node* n, const std::string& slot, const char* field, const std::string& key);

}  // namespace strata::mlnodes
