#pragma once
#include <stdexcept>
#include <string>
namespace haste {
struct DeviceRequest {
    std::string registry;
    int index = 0;
};
// Backend-local zero-based index; never silently select another backend.
inline DeviceRequest parse_device(const std::string &value) {
    auto colon = value.find(':');
    auto backend = value.substr(0, colon);
    DeviceRequest out;
    if (backend == "cpu")
        out.registry = "CPU";
    else if (backend == "metal")
        out.registry = "MTL";
    else if (backend == "vulkan")
        out.registry = "Vulkan";
    else
        throw std::runtime_error("invalid device: " + value);
    if (colon != std::string::npos) {
        auto suffix = value.substr(colon + 1);
        if (backend == "cpu" || suffix.empty() || suffix.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error("invalid device index: " + value);
        out.index = std::stoi(suffix);
    }
    return out;
}
} // namespace haste
