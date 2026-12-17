#include "core/cuda_check.h"
#include "core/device_info.h"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

namespace {

void print_usage(const char* argv0) {
  std::cout << "Usage: " << (argv0 ? argv0 : "baryte_device_info") << " [options]\n"
            << "Options:\n"
            << "  -d, --device <id>  Query only the specified CUDA device index\n"
            << "  -h, --help         Show this help message\n";
}

bool parse_int(std::string_view text, int& out) {
  if (text.empty()) {
    return false;
  }
  std::string str(text);
  char* end = nullptr;
  const long val = std::strtol(str.c_str(), &end, 10);
  if (end == str.c_str() || *end != '\0') {
    return false;
  }
  out = static_cast<int>(val);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::optional<int> target_device;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    }
    if (arg == "-d" || arg == "--device") {
      if (i + 1 >= argc) {
        std::cerr << "Error: " << arg << " requires a device index argument.\n";
        print_usage(argv[0]);
        return 1;
      }
      int device_id = -1;
      if (!parse_int(argv[++i], device_id) || device_id < 0) {
        std::cerr << "Error: invalid device index '" << argv[i] << "'.\n";
        return 1;
      }
      target_device = device_id;
    } else {
      std::cerr << "Error: unknown argument '" << arg << "'.\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  try {
    const int count = baryte::get_device_count();
    if (count <= 0) {
      std::cerr << "Error: no CUDA-capable devices found.\n";
      return 1;
    }

    if (target_device.has_value()) {
      const baryte::DeviceInfo info = baryte::query_device_info(*target_device);
      std::cout << baryte::format_device_info(info);
    } else {
      const auto devices = baryte::query_all_devices();
      std::cout << "Detected " << devices.size() << " CUDA device(s):\n\n";
      for (std::size_t idx = 0; idx < devices.size(); ++idx) {
        std::cout << baryte::format_device_info(devices[idx]);
        if (idx + 1 < devices.size()) {
          std::cout << '\n';
        }
      }
    }
    return 0;
  } catch (const baryte::CudaError& err) {
    std::cerr << "CUDA failure: " << err.what() << '\n';
    return 1;
  } catch (const std::exception& err) {
    std::cerr << "Failure: " << err.what() << '\n';
    return 1;
  }
}
