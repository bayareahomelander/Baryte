#include "runtime/kv_cache/paged_kv_pool.h"

#include <algorithm>
#include <stdexcept>

#include "kernels/common/cuda_utils.cuh"

namespace baryte {
namespace {

constexpr int kBlock = PagedKVCacheManager::kBlockSize;
constexpr int kDim = kernels::PagedKVLayerF16::kHeadDim;
static_assert(kBlock == kernels::PagedKVLayerF16::kBlockSize);

__global__ void copy_prefix_kernel(uint4* pool, std::size_t plane, std::size_t block,
                                   std::size_t count, int source, int destination) {
  auto* base = pool + blockIdx.y * plane;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    base[destination * block + i] = base[source * block + i];
  }
}

}  // namespace

PagedKVPool::PagedKVPool(PagedKVCacheManager& manager, int layers, int kv_heads, int max_tokens)
    : manager_(manager), layers_(layers), kv_heads_(kv_heads), max_tokens_(max_tokens) {
  if (layers <= 0 || layers > 65535 / 2 || kv_heads <= 0 || max_tokens <= 0)
    throw std::invalid_argument("Invalid paged KV pool dimensions");
  const auto& cfg = manager.config();
  stride_ = std::min(cfg.num_blocks, 1 + (cfg.max_seq_len - 1) / kBlock);
  using kernels::checked_mul_size;
  plane_elements_ = checked_mul_size(static_cast<std::size_t>(cfg.num_blocks) * kBlock,
                                     static_cast<std::size_t>(kv_heads) * kDim,
                                     "Paged KV plane size overflow");
  storage_.allocate(checked_mul_size(plane_elements_, 2 * layers * sizeof(__half),
                                     "Paged KV pool size overflow"));
  tables_.allocate(static_cast<std::size_t>(cfg.max_sequences) * stride_ * sizeof(std::int32_t));
  slots_.allocate(static_cast<std::size_t>(max_tokens) * sizeof(std::int32_t));
  host_tables_.allocate(tables_.size_bytes());
  host_slots_.allocate(slots_.size_bytes());
  seen_.resize(cfg.max_sequences);
}

kernels::PagedKVLayerF16 PagedKVPool::layer(int index) {
  if (index < 0 || index >= layers_) throw std::out_of_range("Invalid paged KV layer");
  auto* keys = data() + 2 * index * plane_elements_;
  return {keys, keys + plane_elements_, manager_.config().num_blocks, kv_heads_};
}

void PagedKVPool::copy_prefix(PagedKVCacheManager::BlockCopy copy, cudaStream_t stream) {
  if (copy.source == copy.destination || copy.num_tokens <= 0 || copy.num_tokens >= kBlock ||
      manager_.ref_count(copy.source) < 1 || manager_.ref_count(copy.destination) != 1)
    throw std::invalid_argument("Invalid paged KV prefix copy");
  constexpr int pack = sizeof(uint4) / sizeof(__half);
  const auto token = static_cast<std::size_t>(kv_heads_) * (kDim / pack);
  const auto count = copy.num_tokens * token;
  const dim3 grid(static_cast<unsigned>(std::min<std::size_t>((count + 255) / 256, 128)),
                  2 * layers_);
  copy_prefix_kernel<<<grid, 256, 0, stream>>>(storage_.data_as<uint4>(), plane_elements_ / pack,
                                               kBlock * token, count, copy.source, copy.destination);
  BARYTE_CUDA_CHECK_LAST();
}

bool PagedKVPool::try_upload(std::span<const Row> batch, cudaStream_t stream) {
  if (batch.size() > seen_.size()) throw std::invalid_argument("Too many paged KV sequences");
  const auto status = cudaEventQuery(uploaded_.get());
  if (status == cudaErrorNotReady) return false;
  BARYTE_CUDA_CHECK(status);

  auto* tables = host_tables_.data_as<std::int32_t>();
  auto* slots = host_slots_.data_as<std::int32_t>();
  std::fill(seen_.begin(), seen_.end(), 0);
  int total = 0;
  for (const Row row : batch) {
    const int length = manager_.seq_len(row.sequence);
    if (seen_[row.sequence] || row.new_tokens < 0 || row.new_tokens > length ||
        row.new_tokens > max_tokens_ - total)
      throw std::invalid_argument("Invalid paged KV batch row or token capacity");
    seen_[row.sequence] = 1;
    const auto ids = manager_.block_table(row.sequence);
    std::copy(ids.begin(), ids.end(), tables);
    std::fill(tables + ids.size(), tables + stride_, -1);
    tables += stride_;
    for (int pos = length - row.new_tokens; pos < length; ++pos) {
      const auto id = ids[pos / kBlock];
      if (manager_.ref_count(id) != 1)
        throw std::logic_error("Cannot scatter into a shared KV block");
      slots[total++] = id * kBlock + pos % kBlock;
    }
  }

  if (!batch.empty()) {
    BARYTE_CUDA_CHECK(cudaMemcpyAsync(tables_.data(), host_tables_.data(),
                                      batch.size() * stride_ * sizeof(std::int32_t),
                                      cudaMemcpyHostToDevice, stream));
    if (total)
      BARYTE_CUDA_CHECK(cudaMemcpyAsync(slots_.data(), slots, total * sizeof(std::int32_t),
                                        cudaMemcpyHostToDevice, stream));
    BARYTE_CUDA_CHECK(cudaEventRecord(uploaded_.get(), stream));
  }
  return true;
}

}  // namespace baryte
