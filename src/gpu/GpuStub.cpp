// Built without GPU support (no glslangValidator): everything runs on the CPU.
#include "Gpu.h"

namespace strata::gpu {
bool available() { return false; }
bool hasFloat64() { return false; }
std::string status() { return "not in this build (it was built without the GPU code)"; }
void setEnabled(bool) {}
bool enabled() { return false; }
bool built() { return false; }
bool run(const char*, const std::vector<In>&, const std::vector<Out>&, const void*, size_t, uint32_t, uint32_t, uint32_t) { return false; }
bool runSequence(const char*, const std::vector<Buffer>&, const std::vector<Dispatch>&) { return false; }
Stats stats() { return {}; }
std::string memoryStatus() { return ""; }
}  // namespace strata::gpu
namespace strata::gpu {
Resident::~Resident() {}
bool Resident::host() { return true; }
bool Resident::onHost() const { return true; }
void Resident::detach() {}
bool residentEnabled() { return false; }
void setResident(bool) {}
bool residentSetting() { return false; }
std::string transferSummary() { return {}; }
size_t setBudget(size_t) { return 0; }
void releaseMemory() {}
}  // namespace strata::gpu
