#include "runtime/kv_cache/paged_kv_pool.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

#include "kernels/common/cuda_utils.cuh"

namespace baryte {
namespace {

constexpr int kBlock = PagedKVCacheManager::kBlockSize;
constexpr int kDim = kernels::PagedKVLayerF16::kHeadDim;
static_assert(kBlock == kernels::PagedKVLayerF16::kBlockSize);

__global__ void copy_block_kernel(uint4* pool, std::size_t plane, std::size_t block,
                                  std::size_t count, int source, int destination) {
  auto* base = pool + blockIdx.y * plane;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    base[destination * block + i] = base[source * block + i];
  }
}

// Reads a batch over the bus. A kernel gets a few KB sooner than the copy engine, which has to be
// switched to and from between two forwards.
__global__ void upload_kernel(uint4* batch, const uint4* staging, int count) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    batch[i] = staging[i];
}

__global__ void resolve_token_ids_kernel(std::int64_t* ids, const std::int32_t* offsets,
                                         const std::int32_t* sequences, const std::int32_t* newest,
                                         int rows) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || sequences[row] < 0) return;
  auto& id = ids[offsets[row]];
  if (id == PagedKVPool::kNewest) id = newest[sequences[row]];
}

kernels::KVFormat kernel_format(KVDType dtype) {
  switch (dtype) {
    case KVDType::INT8: return kernels::KVFormat::kInt8;
    case KVDType::INT4: return kernels::KVFormat::kInt4;
    case KVDType::INT4_KIVI: return kernels::KVFormat::kKivi;
    default: throw std::invalid_argument("Unknown paged KV format");
  }
}

}  // namespace

PagedKVPool::PagedKVPool(PagedKVCacheManager& manager, int layers, int kv_heads, int max_tokens,
                         PagedKVFormat format)
    : manager_(manager), layers_(layers), kv_heads_(kv_heads), max_tokens_(max_tokens),
      format_(format) {
  if (layers <= 0 || layers > 65535 / 2 || kv_heads <= 0 || max_tokens <= 0 ||
      format.window < 0 || format.window % kBlock || format.max_chunk <= 0 ||
      (!quantized() && format.window))
    throw std::invalid_argument("Invalid paged KV pool dimensions or format");
  const auto& cfg = manager.config();
  stride_ = std::min(cfg.num_blocks, 1 + (cfg.max_seq_len - 1) / kBlock);
  using kernels::checked_mul_size;
  const auto head = static_cast<std::size_t>(kv_heads);
  const auto page = checked_mul_size(head, kBlock * kDim * sizeof(__half), "Paged KV page overflow");
  int planes = 2 * layers;
  block_bytes_ = page;
  if (quantized()) {
    const auto kernel = kernel_format(format.dtype);
    planes = layers;
    block_bytes_ = head * kernels::kv_record_bytes(kernel);
    if (format.window || kernel == kernels::KVFormat::kKivi) {
      // The page holding the oldest visible token, the window behind it, and
      // whatever else the largest chunk can straddle.
      const auto pages = format.window / kBlock + 1LL + (format.max_chunk + kBlock - 2LL) / kBlock;
      if (pages > INT_MAX) throw std::invalid_argument("Paged KV ring overflow");
      ring_pages_ = static_cast<int>(pages);
      ring_stride_ = checked_mul_size(2 * page, ring_pages_, "Paged KV ring size overflow");
    }
  }
  storage_.allocate(checked_mul_size(checked_mul_size(block_bytes_, cfg.num_blocks,
                                                      "Paged KV plane size overflow"),
                                     planes, "Paged KV pool size overflow"));
  rings_.allocate(checked_mul_size(checked_mul_size(ring_stride_, cfg.max_sequences,
                                                    "Paged KV ring size overflow"),
                                   layers, "Paged KV ring size overflow"));
  if (quantized()) {
    // All-ones bytes decode to NaN in both, so a slot read before its first
    // write poisons the output instead of passing as data.
    BARYTE_CUDA_CHECK(cudaMemset(storage_.data(), 0xff, storage_.size_bytes()));
    if (!rings_.empty())
      BARYTE_CUDA_CHECK(cudaMemset(rings_.data(), 0xff, rings_.size_bytes()));
    // Device memsets return early, and the caller's stream does not wait for the null stream.
    BARYTE_CUDA_CHECK(cudaStreamSynchronize(nullptr));
  }

  const auto tokens = static_cast<std::size_t>(max_tokens);
  const auto rows = static_cast<std::size_t>(cfg.max_sequences);
  constexpr auto word = sizeof(std::int32_t);
  at_.positions = tokens * sizeof(std::int64_t);
  at_.slots = 2 * at_.positions;
  at_.lengths = at_.slots + tokens * word;
  at_.offsets = at_.lengths + rows * word;
  at_.rings = at_.offsets + (rows + 1) * word;
  at_.tables = at_.rings + rows * word;
  batch_.allocate(kernels::align_up(
      at_.tables + checked_mul_size(rows, stride_ * word, "Paged KV table overflow"), sizeof(uint4)));
  for (auto& s : staging_) s.data.allocate(batch_.size_bytes());
  newest_.allocate(rows * word);
  seen_.resize(rows);
  unwritten_.assign(rows, -1);
}

kernels::PagedKVLayerF16 PagedKVPool::layer(int index) {
  if (index < 0 || index >= layers_) throw std::out_of_range("Invalid paged KV layer");
  if (quantized()) throw std::logic_error("Paged KV pool does not hold FP16 pages");
  const int blocks = manager_.config().num_blocks;
  const auto plane = block_bytes_ / sizeof(__half) * blocks;
  auto* keys = data() + 2 * index * plane;
  return {keys, keys + plane, blocks, kv_heads_};
}

kernels::QuantizedKV PagedKVPool::quantized_layer(int index) {
  if (index < 0 || index >= layers_) throw std::out_of_range("Invalid paged KV layer");
  if (!quantized()) throw std::logic_error("Paged KV pool does not hold quantized pages");
  const auto& cfg = manager_.config();
  auto* recent = rings_.empty() ? nullptr
                                : rings_.data_as<__half>() +
                                      ring_stride_ / sizeof(__half) * cfg.max_sequences * index;
  return {storage_.data_as<std::uint8_t>() + block_bytes_ * cfg.num_blocks * index, recent,
          cfg.num_blocks, kv_heads_, kernel_format(format_.dtype), format_.window, ring_pages_,
          ring_pages_ ? cfg.max_sequences : 0};
}

void PagedKVPool::copy_block(DeviceBuffer& buffer, std::size_t plane, int planes,
                             std::size_t block, std::size_t bytes, int source, int destination,
                             cudaStream_t stream) {
  constexpr auto pack = sizeof(uint4);
  const auto count = bytes / pack;
  const dim3 grid(static_cast<unsigned>(std::min<std::size_t>((count + 255) / 256, 128)), planes);
  copy_block_kernel<<<grid, 256, 0, stream>>>(buffer.data_as<uint4>(), plane / pack, block / pack,
                                              count, source, destination);
  BARYTE_CUDA_CHECK_LAST();
}

void PagedKVPool::copy_prefix(PagedKVCacheManager::BlockCopy copy, cudaStream_t stream) {
  if (copy.source == copy.destination || copy.num_tokens <= 0 || copy.num_tokens >= kBlock ||
      manager_.ref_count(copy.source) < 1 || manager_.ref_count(copy.destination) != 1)
    throw std::invalid_argument("Invalid paged KV prefix copy");
  const auto bytes = quantized() ? block_bytes_ : block_bytes_ / kBlock * copy.num_tokens;
  copy_block(storage_, block_bytes_ * manager_.config().num_blocks,
             quantized() ? layers_ : 2 * layers_, block_bytes_, bytes, copy.source,
             copy.destination, stream);
}

bool PagedKVPool::append(int sequence, std::int64_t num_tokens, cudaStream_t stream) {
  const int before = manager_.seq_len(sequence);
  const auto result = manager_.append(sequence, num_tokens);
  if (result.copy) copy_prefix(*result.copy, stream);
  if (result.success && num_tokens > 0) {
    // A slot preempted before its step ran restarts below its old mark.
    int& from = unwritten_[sequence];
    from = from < 0 ? before : std::min(from, before);
  }
  return result.success;
}

void PagedKVPool::fork(int parent, int child, cudaStream_t stream) {
  const int length = manager_.seq_len(parent);
  if (unwritten_[parent] >= 0 && unwritten_[parent] < length)
    throw std::logic_error("Cannot fork a paged KV sequence before its last step has run");
  manager_.fork(parent, child);
  unwritten_[child] = -1;
  if (ring_pages_)
    copy_block(rings_, ring_stride_ * manager_.config().max_sequences, layers_, ring_stride_,
               ring_stride_, parent, child, stream);
}

bool PagedKVPool::try_upload(std::span<const Row> batch, cudaStream_t stream,
                             std::span<const std::int64_t> token_ids, int pad_to) {
  if (batch.size() > seen_.size() || pad_to > max_rows())
    throw std::invalid_argument("Too many paged KV sequences");
  Staging& next = staging_[1 - current_];
  const auto status = cudaEventQuery(next.uploaded.get());
  if (status == cudaErrorNotReady) return false;
  BARYTE_CUDA_CHECK(status);

  std::fill(seen_.begin(), seen_.end(), 0);
  int total = 0, shortest = INT_MAX, longest = 0, max_len = 0;
  for (const Row row : batch) {
    const int length = manager_.seq_len(row.sequence);
    if (seen_[row.sequence] || row.new_tokens < 0 || row.new_tokens > length ||
        row.new_tokens > max_tokens_ - total)
      throw std::invalid_argument("Invalid paged KV batch row or token capacity");
    if (ring_pages_ && row.new_tokens > format_.max_chunk)
      throw std::invalid_argument("Paged KV row exceeds the chunk its recent ring was sized for");
    if (unwritten_[row.sequence] >= 0 && unwritten_[row.sequence] < length - row.new_tokens)
      throw std::logic_error("Paged KV row skips earlier tokens that never ran");
    seen_[row.sequence] = 1;
    total += row.new_tokens;
    shortest = std::min(shortest, row.new_tokens);
    longest = std::max(longest, row.new_tokens);
    max_len = std::max(max_len, length);
    const auto ids = manager_.block_table(row.sequence);
    for (int page = (length - row.new_tokens) / kBlock; row.new_tokens && page * kBlock < length;
         ++page) {
      if (manager_.ref_count(ids[page]) != 1)
        throw std::logic_error("Cannot scatter into a shared KV block");
    }
  }
  if (!token_ids.empty() && token_ids.size() != static_cast<std::size_t>(total))
    throw std::invalid_argument("Paged KV batch needs one token ID per new token");
  const int live = static_cast<int>(batch.size()), rows = std::max(live, pad_to);
  if (rows - live > max_tokens_ - total)
    throw std::invalid_argument("Paged KV filler rows exceed the token capacity");

  auto* base = next.data.data_as<unsigned char>();
  const auto words = [&](std::size_t offset) {
    return reinterpret_cast<std::int32_t*>(base + offset);
  };
  auto* ids_out = reinterpret_cast<std::int64_t*>(base);
  auto* positions = reinterpret_cast<std::int64_t*>(base + at_.positions);
  auto* slots = words(at_.slots);
  auto* lengths = words(at_.lengths);
  auto* offsets = words(at_.offsets);
  auto* rings = words(at_.rings);
  bool newest = rows > live;  // graphs are captured from fillers, and what they replay may need it
  int token = 0;
  for (std::size_t i = 0; i < batch.size(); ++i) {
    const Row row = batch[i];
    const int length = manager_.seq_len(row.sequence);
    const auto ids = manager_.block_table(row.sequence);
    auto* table = words(at_.tables) + i * stride_;
    std::fill(std::copy(ids.begin(), ids.end(), table), table + stride_, -1);
    lengths[i] = length;
    offsets[i] = token;
    rings[i] = row.sequence;
    for (int pos = length - row.new_tokens; pos < length; ++pos, ++token) {
      slots[token] = ids[pos / kBlock] * kBlock + pos % kBlock;
      positions[token] = pos;
      if (token_ids.empty()) continue;
      const auto id = ids_out[token] = token_ids[token];
      if (id < 0 && (id != kNewest || row.new_tokens != 1))
        throw std::invalid_argument("Invalid paged KV token ID");
      newest |= id < 0;
    }
  }
  for (int i = live; i < rows; ++i, ++token) {
    std::fill_n(words(at_.tables) + std::size_t(i) * stride_, stride_, -1);
    lengths[i] = 0;
    offsets[i] = token;
    rings[i] = slots[token] = -1;
    positions[token] = 0;
    ids_out[token] = -1;  // embeds as zeros
  }
  offsets[rows] = token;
  if (rows > live) shortest = std::min(shortest, 1), longest = std::max(longest, 1);

  if (rows) {
    const auto bytes = at_.tables + std::size_t(rows) * stride_ * sizeof(std::int32_t);
    const int count = static_cast<int>((bytes + sizeof(uint4) - 1) / sizeof(uint4));
    upload_kernel<<<std::min((count + 255) / 256, 128), 256, 0, stream>>>(
        batch_.data_as<uint4>(), next.data.data_as<uint4>(), count);
    BARYTE_CUDA_CHECK_LAST();
    BARYTE_CUDA_CHECK(cudaEventRecord(next.uploaded.get(), stream));
  }
  current_ = 1 - current_;
  live_ = live;
  rows_ = rows;
  tokens_ = token;
  min_new_ = rows ? shortest : 0;
  max_new_ = longest;
  max_len_ = max_len;
  has_ids_ = !token_ids.empty() || !total;
  has_newest_ = newest;
  return true;
}

void PagedKVPool::resolve_token_ids(cudaStream_t stream) {
  if (!has_newest_) return;
  resolve_token_ids_kernel<<<(rows_ + 255) / 256, 256, 0, stream>>>(
      token_ids(), cu_seqlens_q(), ring_rows(), newest_tokens(), rows_);
  BARYTE_CUDA_CHECK_LAST();
}

void PagedKVPool::commit() {
  // The staging buffer keeps the last upload until the one after the next.
  const auto* base = staging_[current_].data.data_as<unsigned char>();
  const auto* lengths = reinterpret_cast<const std::int32_t*>(base + at_.lengths);
  const auto* sequences = reinterpret_cast<const std::int32_t*>(base + at_.rings);
  for (int i = 0; i < live_; ++i) {
    const int sequence = sequences[i];
    if (manager_.active(sequence))
      unwritten_[sequence] = manager_.seq_len(sequence) > lengths[i] ? lengths[i] : -1;
  }
}

}  // namespace baryte
