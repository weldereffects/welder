// SHA-256 (FIPS 180-4), for checking downloads against the digest GitHub gives (dev mode).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata {

class Sha256 {
public:
    Sha256();
    void update(const void* data, size_t n);
    std::string hex();  // finishes: 64 lowercase hex digits

    static std::string ofString(const std::string& s);
    // "" when the file can't be read
    static std::string ofFile(const std::string& path);

private:
    void block(const uint8_t* p);
    uint32_t h_[8];
    uint8_t buf_[64];
    size_t used_ = 0;
    uint64_t bits_ = 0;
};

}  // namespace strata
