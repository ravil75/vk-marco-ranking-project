#include "utf8_words.hpp"

#include <algorithm>
#include <clocale>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using Term = uint64_t;

struct Pair {
    size_t row;
    size_t query;
};

struct Terms {
    std::unordered_set<Term> raw, folded;
};

std::string_view safe_slice(std::string_view text, size_t start, size_t length) {
    const auto continuation = [](char byte) { return (static_cast<unsigned char>(byte) & 0xc0) == 0x80; };
    size_t end = std::min(start + length, text.size());
    while (start < end && continuation(text[start])) ++start;
    while (end < text.size() && end > start && continuation(text[end])) --end;
    return text.substr(start, end - start);
}

void write_field(std::ostream& out, std::string_view text) {
    for (char c : text) out.put(c == '\t' || c == '\r' || c == '\n' || c == '\0' ? ' ' : c);
}

std::vector<std::string_view> best_passages(std::string_view body, const std::vector<Pair>& pairs,
                                            const std::vector<Terms>& queries) {
    constexpr size_t width = 780, step = 400;
    const size_t limit = std::min<size_t>(body.size(), 60000);
    std::vector<std::string_view> best(pairs.size(), safe_slice(body, 0, width));
    std::vector<float> best_scores(pairs.size(), -1.f);
    std::unordered_map<Term, std::vector<size_t>> wanted_exact, wanted_folded;
    for (size_t pair = 0; pair < pairs.size(); ++pair) {
        const auto& query = queries[pairs[pair].query];
        for (auto term : query.raw) wanted_exact[term].push_back(pair);
        for (auto term : query.folded) wanted_folded[term].push_back(pair);
    }
    std::vector<float> scores(pairs.size());
    std::unordered_set<Term> matched_exact, matched_folded;
    for (size_t start = 0; start < limit; start += step) {
        const auto snippet = safe_slice(body, start, width);
        std::fill(scores.begin(), scores.end(), 0.f);
        matched_exact.clear();
        matched_folded.clear();
        size_t position = 0;
        for_words(snippet, [&](Word word) {
            ++position;
            const auto exact = wanted_exact.find(word.exact);
            if (exact != wanted_exact.end() && matched_exact.insert(word.exact).second) {
                for (auto pair : exact->second) scores[pair] += 1.f;
            }
            const auto folded = wanted_folded.find(word.folded);
            if (folded != wanted_folded.end() && matched_folded.insert(word.folded).second) {
                for (auto pair : folded->second) scores[pair] += .55f;
            }
        });
        if (position < 5) continue;
        for (size_t pair = 0; pair < pairs.size(); ++pair) {
            if (scores[pair] > best_scores[pair]) {
                best_scores[pair] = scores[pair];
                best[pair] = snippet;
            }
        }
        if (start + width >= limit) break;
    }
    return best;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: semantic_texts corpus.tsv requests.txt catalog.tsv\n";
        return 2;
    }
    if (!std::setlocale(LC_CTYPE, "C.UTF-8")) std::setlocale(LC_CTYPE, "en_US.UTF-8");
    try {
        std::ifstream corpus(argv[1], std::ios::binary), manifest(argv[2], std::ios::binary);
        std::ofstream output(argv[3], std::ios::binary);
        size_t n_queries, n_pairs;
        if (!corpus || !output || !(manifest >> n_queries >> n_pairs)) throw std::runtime_error("Invalid input or output");
        manifest.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        std::vector<Terms> queries(n_queries);
        std::unordered_map<std::string, std::vector<Pair>> wanted;
        std::string line;
        for (auto& query : queries) {
            if (!std::getline(manifest, line)) throw std::runtime_error("Missing query");
            for_words(line, [&](Word word) {
                query.raw.insert(word.exact);
                query.folded.insert(word.folded);
            });
        }
        for (size_t row = 0; row < n_pairs; ++row) {
            size_t query;
            if (!(manifest >> query >> line) || query >= n_queries) throw std::runtime_error("Invalid manifest row");
            wanted[line].push_back({row, query});
        }
        size_t docs = 0;
        while (!wanted.empty() && std::getline(corpus, line)) {
            const std::string_view doc(line);
            const auto first = doc.find('\t');
            const auto second = first == doc.npos ? doc.npos : doc.find('\t', first + 1);
            const auto third = second == doc.npos ? doc.npos : doc.find('\t', second + 1);
            if (third == doc.npos) throw std::runtime_error("Invalid corpus row");
            if (++docs % 200000 == 0) std::cerr << "Text catalog: scanned " << docs << " documents\n";
            auto match = wanted.find(std::string(doc.substr(0, first)));
            if (match == wanted.end()) continue;
            const auto title = safe_slice(doc.substr(second + 1, third - second - 1), 0, 360);
            const auto body = doc.substr(third + 1);
            const auto head = safe_slice(body, 0, 780);
            const auto passages = best_passages(body, match->second, queries);
            for (size_t position = 0; position < match->second.size(); ++position) {
                output << match->second[position].row << '\t';
                write_field(output, title);
                output << '\t';
                write_field(output, head);
                output << '\t';
                write_field(output, passages[position]);
                output << '\n';
            }
            wanted.erase(match);
        }
        if (!wanted.empty() || !output) throw std::runtime_error("Text catalog is incomplete");
        std::cerr << "Text catalog covers " << n_pairs << " pairs\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
