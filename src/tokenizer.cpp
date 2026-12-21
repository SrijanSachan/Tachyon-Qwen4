#include "tokenizer.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qwen4 {

namespace {

std::string encode_utf8_cp(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

uint32_t decode_utf8_cp(std::string_view s, size_t& pos) {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        const uint32_t cp = ((b0 & 0x1F) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3F);
        pos += 2;
        return cp;
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        const uint32_t cp = ((b0 & 0x0F) << 12)
                          | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 6)
                          | (static_cast<uint8_t>(s[pos + 2]) & 0x3F);
        pos += 3;
        return cp;
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        const uint32_t cp = ((b0 & 0x07) << 18)
                          | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 12)
                          | ((static_cast<uint8_t>(s[pos + 2]) & 0x3F) << 6)
                          | (static_cast<uint8_t>(s[pos + 3]) & 0x3F);
        pos += 4;
        return cp;
    }
    ++pos;
    return b0;
}

int32_t get_int_meta(const gguf_context* ctx, const char* key, int32_t fallback) {
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0) return fallback;
    const gguf_type t = gguf_get_kv_type(ctx, kid);
    if (t == GGUF_TYPE_UINT32) return static_cast<int32_t>(gguf_get_val_u32(ctx, kid));
    if (t == GGUF_TYPE_INT32)  return gguf_get_val_i32(ctx, kid);
    return fallback;
}

} // namespace

void GgufTokenizer::init_byte_tables() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
        byte_to_utf8_[b]  = encode_utf8_cp(cp);
        cp_to_byte_[cp]   = static_cast<uint8_t>(b);
    }
}

void GgufTokenizer::load(const gguf_context* ctx) {
    if (!ctx) {
        throw std::runtime_error("GgufTokenizer::load called with null gguf_context.");
    }
    init_byte_tables();

    const int64_t tok_key = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    if (tok_key < 0) {
        throw std::runtime_error("GGUF missing tokenizer.ggml.tokens.");
    }

    const size_t n_vocab = gguf_get_arr_n(ctx, tok_key);
    id_to_token_.clear();
    token_to_id_.clear();
    special_tokens_.clear();
    id_to_token_.reserve(n_vocab);
    token_to_id_.reserve(n_vocab);

    for (size_t i = 0; i < n_vocab; ++i) {
        std::string piece = gguf_get_arr_str(ctx, tok_key, i);
        const int32_t id  = static_cast<int32_t>(i);
        if (piece.size() >= 4 && piece.front() == '<' && piece.back() == '>') {
            special_tokens_.emplace_back(piece, id);
        }
        token_to_id_[piece] = id;
        id_to_token_.push_back(std::move(piece));
    }

    // Match longest special tokens first
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    merge_ranks_.clear();
    const int64_t merge_key = gguf_find_key(ctx, "tokenizer.ggml.merges");
    if (merge_key >= 0) {
        const size_t n_merges = gguf_get_arr_n(ctx, merge_key);
        merge_ranks_.reserve(n_merges);
        for (size_t i = 0; i < n_merges; ++i) {
            merge_ranks_.emplace(gguf_get_arr_str(ctx, merge_key, i), static_cast<int32_t>(i));
        }
    }

    bos_id_ = get_int_meta(ctx, "tokenizer.ggml.bos_token_id", bos_id_);
    eos_id_ = get_int_meta(ctx, "tokenizer.ggml.eos_token_id",
                           get_int_meta(ctx, "qwen4exp.ple.eos_token_id", eos_id_));
}

void GgufTokenizer::encode_chunk_bpe(std::string_view chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;

    std::vector<std::string> symbols;
    symbols.reserve(chunk.size());
    for (unsigned char c : chunk) {
        symbols.push_back(byte_to_utf8_[c]);
    }

    while (symbols.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t  best_idx  = std::numeric_limits<size_t>::max();

        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            std::string pair = symbols[i] + " " + symbols[i + 1];
            auto it = merge_ranks_.find(pair);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx  = i;
            }
        }

        if (best_idx == std::numeric_limits<size_t>::max()) {
            break;
        }

        symbols[best_idx] += symbols[best_idx + 1];
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    for (const auto& sym : symbols) {
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<int32_t> GgufTokenizer::encode(std::string_view text) const {
    auto is_ascii_alpha = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80; };
    auto is_ascii_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };

    auto pretokenize_and_encode = [&](std::string_view seg, std::vector<int32_t>& out) {
        size_t i = 0;
        while (i < seg.size()) {
            const unsigned char c = static_cast<unsigned char>(seg[i]);
            if (c == '\r' || c == '\n') {
                size_t j = i + 1;
                while (j < seg.size() && (seg[j] == '\r' || seg[j] == '\n')) ++j;
                encode_chunk_bpe(seg.substr(i, j - i), out);
                i = j;
            } else if (c == ' ') {
                if (i + 1 < seg.size() && is_ascii_alpha(static_cast<unsigned char>(seg[i + 1]))) {
                    size_t j = i + 2;
                    while (j < seg.size() && is_ascii_alpha(static_cast<unsigned char>(seg[j]))) ++j;
                    encode_chunk_bpe(seg.substr(i, j - i), out);
                    i = j;
                } else if (i + 1 < seg.size() && !is_ascii_digit(static_cast<unsigned char>(seg[i + 1])) &&
                           seg[i + 1] != ' ' && seg[i + 1] != '\n' && seg[i + 1] != '\r') {
                    size_t j = i + 2;
                    while (j < seg.size() && !is_ascii_alpha(static_cast<unsigned char>(seg[j])) &&
                           !is_ascii_digit(static_cast<unsigned char>(seg[j])) &&
                           seg[j] != ' ' && seg[j] != '\n' && seg[j] != '\r') ++j;
                    encode_chunk_bpe(seg.substr(i, j - i), out);
                    i = j;
                } else {
                    encode_chunk_bpe(seg.substr(i, 1), out);
                    ++i;
                }
            } else if (is_ascii_alpha(c)) {
                size_t j = i + 1;
                while (j < seg.size() && is_ascii_alpha(static_cast<unsigned char>(seg[j]))) ++j;
                encode_chunk_bpe(seg.substr(i, j - i), out);
                i = j;
            } else if (is_ascii_digit(c)) {
                // Qwen3.5/Qwen4 tokenizes digits individually
                encode_chunk_bpe(seg.substr(i, 1), out);
                ++i;
            } else {
                size_t j = i + 1;
                while (j < seg.size() && !is_ascii_alpha(static_cast<unsigned char>(seg[j])) &&
                       !is_ascii_digit(static_cast<unsigned char>(seg[j])) &&
                       seg[j] != ' ' && seg[j] != '\n' && seg[j] != '\r') ++j;
                encode_chunk_bpe(seg.substr(i, j - i), out);
                i = j;
            }
        }
    };

    std::vector<int32_t> ids;
    size_t pos = 0;
    size_t chunk_start = 0;

    while (pos < text.size()) {
        int32_t matched_id  = -1;
        size_t  matched_len = 0;

        if (text[pos] == '<') {
            for (const auto& [st, sid] : special_tokens_) {
                if (pos + st.size() <= text.size() && text.substr(pos, st.size()) == st) {
                    matched_id  = sid;
                    matched_len = st.size();
                    break;
                }
            }
        }

        if (matched_id >= 0) {
            if (pos > chunk_start) {
                pretokenize_and_encode(text.substr(chunk_start, pos - chunk_start), ids);
            }
            ids.push_back(matched_id);
            pos += matched_len;
            chunk_start = pos;
        } else {
            ++pos;
        }
    }

    if (chunk_start < text.size()) {
        pretokenize_and_encode(text.substr(chunk_start), ids);
    }
    return ids;
}

std::string GgufTokenizer::decode_token(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= id_to_token_.size()) {
        return {};
    }
    const std::string& piece = id_to_token_[static_cast<size_t>(token_id)];
    if (piece.size() >= 4 && piece.front() == '<' && piece.back() == '>') {
        return piece;
    }

    std::string out;
    out.reserve(piece.size());
    size_t pos = 0;
    while (pos < piece.size()) {
        const uint32_t cp = decode_utf8_cp(piece, pos);
        auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += encode_utf8_cp(cp);
        }
    }
    return out;
}

std::string GgufTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        out += decode_token(id);
    }
    return out;
}

std::vector<int32_t> GgufTokenizer::encode_chat_prompt(std::string_view user_prompt) const {
    std::string formatted = "<|im_start|>user\n";
    formatted.append(user_prompt);
    formatted.append("<|im_end|>\n<|im_start|>assistant\n");
    return encode(formatted);
}

} // namespace qwen4