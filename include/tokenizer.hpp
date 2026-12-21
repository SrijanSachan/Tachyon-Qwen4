#pragma once

#include <gguf.h>

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwen4 {

class GgufTokenizer {
public:
    GgufTokenizer() = default;

    // Loads vocab, BPE merges, and special token IDs directly from shard 0's GGUF metadata.
    void load(const gguf_context* ctx);

    [[nodiscard]] std::vector<int32_t> encode(std::string_view text) const;
    [[nodiscard]] std::string          decode_token(int32_t token_id) const;
    [[nodiscard]] std::string          decode(const std::vector<int32_t>& ids) const;

    [[nodiscard]] int32_t eos_token_id() const noexcept { return eos_id_; }
    [[nodiscard]] int32_t bos_token_id() const noexcept { return bos_id_; }
    [[nodiscard]] size_t  vocab_size() const noexcept { return id_to_token_.size(); }

    // Formats a user prompt using Qwen ChatML (<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n).
    [[nodiscard]] std::vector<int32_t> encode_chat_prompt(std::string_view user_prompt) const;

private:
    void init_byte_tables();
    void encode_chunk_bpe(std::string_view chunk, std::vector<int32_t>& out) const;

    std::vector<std::string>                 id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;

    std::array<std::string, 256>             byte_to_utf8_{};
    std::unordered_map<uint32_t, uint8_t>    cp_to_byte_;

    int32_t bos_id_ = 151643;
    int32_t eos_id_ = 248044;
};

} // namespace qwen4