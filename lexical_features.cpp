#include <algorithm>
#include <array>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cwctype>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

constexpr int Title = 0, Body = 1, Url = 2, Fields = 3;
constexpr int NoTerm = -1;
constexpr int PositionLimit = 96;
using Counts = std::array<uint32_t, Fields>;
using Lengths = std::array<uint32_t, Fields>;

#include "utf8_words.hpp"

struct Term {
    Counts tf{};
    std::array<std::vector<uint32_t>, 2> positions;
    uint32_t df = 0;
    double idf = 0;

    void clear_document() {
        tf.fill(0);
        for (auto& field : positions) field.clear();
    }
};

struct Vocabulary {
    std::unordered_map<uint64_t, int> ids;
    std::vector<Term> terms;

    int add(uint64_t hash) {
        auto [it, inserted] = ids.try_emplace(hash, static_cast<int>(terms.size()));
        if (inserted) terms.emplace_back();
        return it->second;
    }

    int lookup(uint64_t hash) const {
        auto it = ids.find(hash);
        return it == ids.end() ? NoTerm : it->second;
    }
};

struct Query {
    std::vector<int> exact;
    std::vector<int> folded;
    std::vector<int> exact_sequence;
    std::vector<int> folded_sequence;
};

struct Pair {
    size_t query;
    size_t offset;
    Lengths lengths{};
    std::array<float, 13> positional{};
};

std::vector<int> unique_terms(std::vector<int> sequence) {
    std::sort(sequence.begin(), sequence.end());
    sequence.erase(std::unique(sequence.begin(), sequence.end()), sequence.end());
    return sequence;
}

class CorpusFeatures {
public:
    void read_requests(std::istream& source) {
        size_t query_count, pair_count;
        if (!(source >> query_count >> pair_count)) throw std::runtime_error("Invalid query manifest");
        source.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        queries.resize(query_count);
        for (auto& query : queries) {
            std::string text;
            if (!std::getline(source, text)) throw std::runtime_error("Missing query text");
            for_words(text, [&](Word word) {
                query.exact_sequence.push_back(exact.add(word.exact));
                query.folded_sequence.push_back(folded.add(word.folded));
            });
            query.exact = unique_terms(query.exact_sequence);
            query.folded = unique_terms(query.folded_sequence);
        }
        pairs.reserve(pair_count);
        size_t total_terms = 0;
        for (size_t index = 0; index < pair_count; ++index) {
            size_t query;
            std::string doc;
            if (!(source >> query >> doc) || query >= queries.size()) {
                throw std::runtime_error("Invalid pair manifest");
            }
            documents[doc].push_back(index);
            pairs.push_back(Pair{query, total_terms});
            total_terms += queries[query].exact.size() + queries[query].folded.size();
        }
        pair_terms.resize(total_terms);
    }

    void scan(const std::string& path) {
        std::ifstream corpus(path, std::ios::binary);
        if (!corpus) throw std::runtime_error("Cannot open corpus");
        std::string line;
        std::vector<int> exact_touched, folded_touched;
        while (std::getline(corpus, line)) {
            const std::string_view doc(line);
            const size_t tab1 = doc.find('\t');
            const size_t tab2 = tab1 == doc.npos ? doc.npos : doc.find('\t', tab1 + 1);
            const size_t tab3 = tab2 == doc.npos ? doc.npos : doc.find('\t', tab2 + 1);
            if (tab3 == doc.npos) throw std::runtime_error("Invalid corpus row " + std::to_string(corpus_count + 1));
            const auto candidate = documents.find(std::string(doc.substr(0, tab1)));
            const bool needed = candidate != documents.end();
            const std::array<std::string_view, Fields> fields{
                doc.substr(tab2 + 1, tab3 - tab2 - 1), doc.substr(tab3 + 1), doc.substr(tab1 + 1, tab2 - tab1 - 1)
            };
            Lengths lengths{};
            for (int field = 0; field < Fields; ++field) {
                for_words(fields[field], [&](Word word) {
                    const uint32_t position = lengths[field]++;
                    add_hit(exact, exact_touched, word.exact, field, position, needed);
                    add_hit(folded, folded_touched, word.folded, field, position, needed);
                });
                length_totals[field] += lengths[field];
            }
            if (needed) {
                for (auto row : candidate->second) remember(pairs[row], lengths);
                documents.erase(candidate);
            }
            finish_document(exact, exact_touched);
            finish_document(folded, folded_touched);
            ++corpus_count;
            if (corpus_count % 100000 == 0) std::cerr << "Scanned " << corpus_count << " documents\n";
        }
        if (!corpus.eof()) throw std::runtime_error("Failed during corpus read");
        if (!documents.empty()) throw std::runtime_error("Missing candidate documents: " + std::to_string(documents.size()));
        if (corpus_count == 0) throw std::runtime_error("Empty corpus");
        std::cerr << "Scanned all " << corpus_count << " documents\n";
        for (auto* vocab : {&exact, &folded}) {
            for (auto& term : vocab->terms) {
                term.idf = std::log1p((corpus_count - term.df + 0.5) / (term.df + 0.5));
            }
        }
    }

    void write(std::ostream& output) const {
        for (const auto& pair : pairs) {
            std::vector<float> row{
                static_cast<float>(std::log1p(pair.lengths[Title])),
                static_cast<float>(std::log1p(pair.lengths[Body])),
                static_cast<float>(std::log1p(pair.lengths[Url])),
                static_cast<float>(queries[pair.query].exact_sequence.size())
            };
            const auto& query = queries[pair.query];
            append_scores(row, pair, exact, query.exact, pair.offset);
            append_scores(row, pair, folded, query.folded, pair.offset + query.exact.size());
            row.insert(row.end(), pair.positional.begin(), pair.positional.end());
            output.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(row.front()));
        }
        if (!output) throw std::runtime_error("Cannot write features");
    }

private:
    Vocabulary exact, folded;
    std::vector<Query> queries;
    std::vector<Pair> pairs;
    std::vector<Counts> pair_terms;
    std::unordered_map<std::string, std::vector<size_t>> documents;
    std::array<uint64_t, Fields> length_totals{};
    uint64_t corpus_count = 0;

    static void add_hit(Vocabulary& vocab, std::vector<int>& touched, uint64_t hash, int field,
                        uint32_t position, bool needed) {
        const int id = vocab.lookup(hash);
        if (id == NoTerm) return;
        auto& term = vocab.terms[id];
        if (term.tf[Title] == 0 && term.tf[Body] == 0 && term.tf[Url] == 0) touched.push_back(id);
        ++term.tf[field];
        if (needed && field != Url && term.positions[field].size() < PositionLimit) {
            term.positions[field].push_back(position);
        }
    }

    static void finish_document(Vocabulary& vocabulary, std::vector<int>& touched) {
        for (int id : touched) {
            auto& term = vocabulary.terms[id];
            if (term.tf[Title] > 0 || term.tf[Body] > 0) ++term.df;
            term.clear_document();
        }
        touched.clear();
    }

    static unsigned ordered_gap(const std::vector<uint32_t>& left, const std::vector<uint32_t>& right) {
        unsigned best = 256;
        size_t cursor = 0;
        for (unsigned position : left) {
            while (cursor < right.size() && right[cursor] <= position) ++cursor;
            if (cursor == right.size()) break;
            best = std::min(best, right[cursor] - position);
            if (best == 1) break;
        }
        return best;
    }

    static bool has_phrase(const Vocabulary& vocab, const std::vector<int>& terms, int field) {
        if (terms.size() < 2) return false;
        for (unsigned start : vocab.terms[terms.front()].positions[field]) {
            size_t i = 1;
            for (; i < terms.size(); ++i) {
                const auto& occurrences = vocab.terms[terms[i]].positions[field];
                if (!std::binary_search(occurrences.begin(), occurrences.end(), start + i)) break;
            }
            if (i == terms.size()) return true;
        }
        return false;
    }

    void remember(Pair& pair, const Lengths& lengths) {
        const auto& query = queries[pair.query];
        size_t offset = pair.offset;
        for (int id : query.exact) pair_terms[offset++] = exact.terms[id].tf;
        for (int id : query.folded) pair_terms[offset++] = folded.terms[id].tf;
        pair.lengths = lengths;
        for (int field : {Title, Body}) {
            unsigned early = 0, adjacent = 0, nearby = 0, first = 8192;
            for (int id : query.folded) {
                const auto& positions = folded.terms[id].positions[field];
                if (!positions.empty()) {
                    first = std::min(first, positions.front());
                    early += positions.front() < (field == Title ? 12 : 100);
                }
            }
            for (size_t i = 1; i < query.folded_sequence.size(); ++i) {
                const auto& left = folded.terms[query.folded_sequence[i - 1]].positions[field];
                const auto& right = folded.terms[query.folded_sequence[i]].positions[field];
                unsigned gap = ordered_gap(left, right);
                adjacent += gap == 1;
                nearby += gap <= 5;
            }
            const auto n_terms = std::max<size_t>(1, query.folded.size());
            const auto n_edges = std::max<size_t>(2, query.folded_sequence.size()) - 1;
            pair.positional[field * 6] = std::log1p(first);
            pair.positional[field * 6 + 1] = static_cast<float>(early) / n_terms;
            pair.positional[field * 6 + 2] = static_cast<float>(adjacent) / n_edges;
            pair.positional[field * 6 + 3] = static_cast<float>(nearby) / n_edges;
            pair.positional[field * 6 + 4] = has_phrase(exact, query.exact_sequence, field) ? 1.f : 0.f;
            pair.positional[field * 6 + 5] = has_phrase(folded, query.folded_sequence, field) ? 1.f : 0.f;
        }
        pair.positional[12] = query.exact_sequence.size() == lengths[Title] &&
                              has_phrase(exact, query.exact_sequence, Title) ? 1.f : 0.f;
    }

    void append_scores(std::vector<float>& row, const Pair& pair, const Vocabulary& vocabulary,
                       const std::vector<int>& terms, size_t offset) const {
        std::array<double, 3> bm25f{}, bm25{}, coverage{}, weighted_coverage{}, log_tf{};
        double any_coverage = 0, all_idf = 0, text_idf = 0, both_idf = 0;
        const auto avg_title = std::max(1.0, static_cast<double>(length_totals[Title]) / corpus_count);
        const auto avg_body = std::max(1.0, static_cast<double>(length_totals[Body]) / corpus_count);
        const auto avg_url = std::max(1.0, static_cast<double>(length_totals[Url]) / corpus_count);
        const auto title_ratio = std::max(1.0e-12, pair.lengths[Title] / avg_title);
        const auto body_ratio = pair.lengths[Body] / avg_body;
        const auto url_ratio = pair.lengths[Url] / avg_url;
        const auto saturated = [](double tf) { return 2.2 * tf / (1.2 + tf); };
        for (auto id : terms) {
            const auto& counts = pair_terms[offset++];
            const double idf = vocabulary.terms[id].idf;
            all_idf += idf;
            const double title = counts[Title] / (0.25 + 0.75 * title_ratio);
            const double body = counts[Body] / (0.4 + 0.6 * body_ratio);
            const double url = counts[Url] / (0.45 + 0.55 * url_ratio);
            bm25f[0] += idf * saturated(10 * counts[Title] / title_ratio + body);
            bm25f[1] += idf * saturated(3 * title + body);
            bm25f[2] += idf * saturated(1.5 * title + body + url);
            bm25[Title] += idf * saturated(title);
            bm25[Body] += idf * saturated(body);
            bm25[Url] += idf * saturated(url);
            for (int field = 0; field < Fields; ++field) {
                if (counts[field] == 0) continue;
                coverage[field] += 1;
                weighted_coverage[field] += idf;
                log_tf[field] += std::log1p(counts[field]);
            }
            if (counts[Title] || counts[Body] || counts[Url]) ++any_coverage;
            if (counts[Title] || counts[Body]) text_idf += idf;
            if (counts[Title] && counts[Body]) both_idf += idf;
        }
        const double denom = std::max<size_t>(1, terms.size());
        const double idf_denom = std::max(1.0e-12, all_idf);
        for (const auto& values : {bm25f, bm25}) {
            for (auto value : values) row.push_back(value);
        }
        for (auto value : coverage) row.push_back(value / denom);
        for (auto value : weighted_coverage) row.push_back(value / idf_denom);
        for (auto value : log_tf) row.push_back(value / denom);
        row.push_back(any_coverage / denom);
        row.push_back(text_idf / idf_denom);
        row.push_back(both_idf / idf_denom);
    }
};

int main(int argc, char** argv) {
    static_assert(sizeof(float) == 4, "Expected 32-bit floats");
    if (argc != 4) {
        std::cerr << "Usage: lexical_features corpus.tsv requests.txt features.bin\n";
        return 2;
    }
    if (!std::setlocale(LC_CTYPE, "C.UTF-8")) std::setlocale(LC_CTYPE, "en_US.UTF-8");
    try {
        std::ifstream manifest(argv[2], std::ios::binary);
        if (!manifest) throw std::runtime_error("Cannot open request manifest");
        CorpusFeatures features;
        features.read_requests(manifest);
        features.scan(argv[1]);
        std::ofstream output(argv[3], std::ios::binary);
        features.write(output);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
