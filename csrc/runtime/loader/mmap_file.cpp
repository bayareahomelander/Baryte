#include "runtime/loader/mmap_file.h"

#include <cerrno>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace baryte {
namespace {

#ifdef _WIN32
[[noreturn]] void throw_win32_error(const std::filesystem::path& path, const char* op) {
  const DWORD err = GetLastError();
  std::ostringstream oss;
  oss << op << " failed for '" << path.string() << "' (Win32 error " << err << ")";
  throw std::runtime_error(oss.str());
}
#else
[[noreturn]] void throw_posix_error(const std::filesystem::path& path, const char* op, int err_no) {
  std::ostringstream oss;
  oss << op << " failed for '" << path.string() << "': " << std::strerror(err_no);
  throw std::runtime_error(oss.str());
}
#endif

}  // namespace

MmapFile::MmapFile(MmapFile&& other) noexcept
    : path_(std::move(other.path_)),
      data_(std::exchange(other.data_, nullptr)),
      size_bytes_(std::exchange(other.size_bytes_, 0))
#ifdef _WIN32
      ,
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      mapping_handle_(std::exchange(other.mapping_handle_, nullptr))
#else
      ,
      fd_(std::exchange(other.fd_, -1))
#endif
{
}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
  if (this != &other) {
    reset();
    path_ = std::move(other.path_);
    data_ = std::exchange(other.data_, nullptr);
    size_bytes_ = std::exchange(other.size_bytes_, 0);
#ifdef _WIN32
    file_handle_ = std::exchange(other.file_handle_, nullptr);
    mapping_handle_ = std::exchange(other.mapping_handle_, nullptr);
#else
    fd_ = std::exchange(other.fd_, -1);
#endif
  }
  return *this;
}

MmapFile::~MmapFile() noexcept { reset(); }

void MmapFile::reset() noexcept {
#ifdef _WIN32
  if (data_ != nullptr) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (mapping_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(mapping_handle_));
    mapping_handle_ = nullptr;
  }
  if (file_handle_ != nullptr && file_handle_ != INVALID_HANDLE_VALUE) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_ != nullptr && size_bytes_ > 0) {
    munmap(const_cast<std::uint8_t*>(data_), size_bytes_);
  }
  data_ = nullptr;
  if (fd_ >= 0) {
    close(fd_);
    fd_ = -1;
  }
#endif
  size_bytes_ = 0;
  path_.clear();
}

MmapFile MmapFile::open_read_only(const std::filesystem::path& path) {
  MmapFile mmap;
  mmap.path_ = path;

#ifdef _WIN32
  const HANDLE h_file = CreateFileW(
      path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
      FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
  if (h_file == INVALID_HANDLE_VALUE) {
    throw_win32_error(path, "CreateFileW");
  }
  mmap.file_handle_ = h_file;

  LARGE_INTEGER file_size{};
  if (!GetFileSizeEx(h_file, &file_size)) {
    throw_win32_error(path, "GetFileSizeEx");
  }
  if (file_size.QuadPart < 0) {
    throw std::runtime_error("Negative file size reported for '" + path.string() + "'");
  }
  const auto total_u64 = static_cast<std::uint64_t>(file_size.QuadPart);
  if (total_u64 > static_cast<std::uint64_t>((std::numeric_limits<std::size_t>::max)())) {
    throw std::runtime_error("File exceeds addressable size_t for '" + path.string() + "'");
  }
  mmap.size_bytes_ = static_cast<std::size_t>(total_u64);
  if (mmap.size_bytes_ == 0) {
    return mmap;
  }

  const HANDLE h_map = CreateFileMappingW(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (h_map == nullptr) {
    throw_win32_error(path, "CreateFileMappingW");
  }
  mmap.mapping_handle_ = h_map;

  const void* view = MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, 0);
  if (view == nullptr) {
    throw_win32_error(path, "MapViewOfFile");
  }
  mmap.data_ = static_cast<const std::uint8_t*>(view);
  return mmap;
#else
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw_posix_error(path, "open", errno);
  }
  mmap.fd_ = fd;

  struct stat st{};
  if (fstat(fd, &st) != 0) {
    throw_posix_error(path, "fstat", errno);
  }
  if (st.st_size < 0) {
    throw std::runtime_error("Negative file size reported for '" + path.string() + "'");
  }
  const auto total_u64 = static_cast<std::uint64_t>(st.st_size);
  if (total_u64 > static_cast<std::uint64_t>((std::numeric_limits<std::size_t>::max)())) {
    throw std::runtime_error("File exceeds addressable size_t for '" + path.string() + "'");
  }
  mmap.size_bytes_ = static_cast<std::size_t>(total_u64);
  if (mmap.size_bytes_ == 0) {
    return mmap;
  }

  void* view = ::mmap(nullptr, mmap.size_bytes_, PROT_READ, MAP_PRIVATE, fd, 0);
  if (view == MAP_FAILED) {
    throw_posix_error(path, "mmap", errno);
  }
  mmap.data_ = static_cast<const std::uint8_t*>(view);
  close(fd);
  mmap.fd_ = -1;
  return mmap;
#endif
}

}  // namespace baryte
