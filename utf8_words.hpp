#pragma once

#include <cstdint>
#include <cwctype>
#include <string_view>

struct Word {
    uint64_t exact;
    uint64_t folded;
};

inline bool cyrillic_letter(uint32_t c) {
    return (c >= 0x0430 && c <= 0x044f) || c == 0x0451;
}

inline uint32_t read_codepoint(std::string_view text, size_t& next) {
    uint32_t first = static_cast<unsigned char>(text[next++]);
    if (first < 0x80) return first;
    unsigned extra = first >= 0xf0 ? 3 : first >= 0xe0 ? 2 : 1;
    if (first < 0xc2 || first > 0xf4 || next + extra > text.size()) return ' ';
    uint32_t code = first & (0x7f >> (extra + 1));
    for (unsigned i = 0; i < extra; ++i) {
        uint32_t byte = static_cast<unsigned char>(text[next]);
        if ((byte & 0xc0) != 0x80) return ' ';
        code = (code << 6) | (byte & 0x3f);
        ++next;
    }
    return code;
}

template <class Callback>
void for_words(std::string_view text, Callback accept) {
    constexpr uint64_t basis = 14695981039346656037ull;
    constexpr uint64_t prime = 1099511628211ull;
    uint64_t exact = basis, folded = basis;
    int length = 0;
    bool russian_only = true;
    const auto emit = [&] {
        if (length != 0) accept(Word{exact, russian_only ? folded : exact});
        exact = folded = basis;
        length = 0;
        russian_only = true;
    };
    for (size_t cursor = 0; cursor < text.size();) {
        uint32_t code = read_codepoint(text, cursor);
        if (code >= 'A' && code <= 'Z') code += 'a' - 'A';
        if (code >= 0x0410 && code <= 0x042f) code += 0x20;
        if (code == 0x0401) code = 0x0451;
        const bool russian = cyrillic_letter(code);
        const bool ascii_word = (code >= 'a' && code <= 'z') || (code >= '0' && code <= '9');
        if (!russian && !ascii_word) {
            if (code < 128 || !std::iswalnum(code)) {
                if (length != 0) emit();
                continue;
            }
            code = std::towlower(code);
        }
        exact = (exact ^ code) * prime;
        russian_only = russian_only && russian;
        if (++length <= 6) folded = (folded ^ (code == 0x0451 ? 0x0435 : code)) * prime;
    }
    if (length != 0) emit();
}

