#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace baryte::kernels {

// How to pick one token from a row of logits. Several rules may name the same row.
struct TokenRule {
  std::int32_t row = 0;
  std::int32_t slot = -1;    // entry of `newest` that also receives the token, -1 for none
  float temperature = 0.0f;  // 0 takes the largest logit
  std::int32_t top_k = 0;    // 0 keeps all tokens
  float top_p = 1.0f;        // 1 keeps all tokens
  double draw = 0.0;         // uniform in [0, 1), decides which token a positive temperature gives
};

struct SelectedToken {
  std::int32_t token;       // -1 if the row holds a NaN, a +Inf or nothing finite
  std::int32_t top_ids[2];  // of the two largest logits, -1 if there is only one token
  float top_logits[2];
};

// Follows the host Sampler. Equal logits rank by ascending ID. top_k keeps the first k tokens and top_p
// then the shortest prefix that holds this share of their probability. The draw picks where the running
// probability passes it, in rank order after top_k or top_p and in ID order otherwise. Probabilities are
// summed as integers, so results do not depend on the order of the additions.
//
// `logits` is [rows, vocab]. `rules` and `out` hold `count` entries and may be pinned host memory.
void launch_select_tokens_f16(const __half* logits, int vocab, const TokenRule* rules, int count,
                              std::int32_t* newest, SelectedToken* out, cudaStream_t stream);

}  // namespace baryte::kernels
