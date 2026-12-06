#include "utf8_words.hpp"

#include <algorithm>
#include <array>
#include <clocale>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using Term = uint64_t;
using Position = uint32_t;
using Positions = std::unordered_map<Term, std::vector<Position>>;

struct TextProfile {
    std::vector<Term> trigrams;
    std::vector<Term> digits;
    size_t characters = 0;
};

template <class T>
void deduplicate(std::vector<T>& values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

TextProfile profile(std::string_view text) {
    TextProfile out;
    uint64_t previous = 0, before = 0, number = 0;
    bool in_digits = false;
    bool after_separator = true;
    const auto push = [&](uint32_t c) {
        if (previous != 0 && before != 0) {
            out.trigrams.push_back((before << 42u) | (previous << 21u) | c);
        }
        before = previous;
        previous = c;
    };
    push(' ');
    for (size_t cursor = 0; cursor < text.size();) {
        uint32_t c = read_codepoint(text, cursor);
        bool digit = c >= '0' && c <= '9';
        if (digit) number = (number * 131u) + c;
        else if (in_digits) {
            out.digits.push_back(number);
            number = 0;
        }
        in_digits = digit;
        if (c == 0x401 || c == 0x451) c = 0x435;
        if (std::iswalnum(c)) {
            push(std::towlower(c));
            ++out.characters;
            after_separator = false;
        } else if (!after_separator) {
            push(' ');
            after_separator = true;
        }
    }
    if (!after_separator) push(' ');
    if (in_digits) out.digits.push_back(number);
    deduplicate(out.trigrams);
    deduplicate(out.digits);
    return out;
}

std::pair<float, float> similarity(const std::vector<Term>& query, const std::vector<Term>& document) {
    size_t i = 0, j = 0, common = 0;
    while (i < query.size() && j < document.size()) {
        if (query[i] < document[j]) ++i;
        else if (document[j] < query[i]) ++j;
        else { ++common; ++i; ++j; }
    }
    if (common == 0) return {0.f, 0.f};
    return {
        static_cast<float>(common) / query.size(),
        static_cast<float>(common / std::sqrt(static_cast<double>(query.size()) * document.size()))
    };
}

std::string registered_host(std::string_view url) {
    const auto scheme = url.find("://");
    if (scheme != url.npos) url.remove_prefix(scheme + 3);
    url = url.substr(0, url.find_first_of("/?#:"));
    if (url.empty() || url.size() > 253) return "__unknown__";
    const auto last_dot = url.rfind('.');
    if (last_dot == url.npos || last_dot == 0) return "__unknown__";
    auto previous = url.rfind('.', last_dot - 1);
    auto tail = previous == url.npos ? url : url.substr(previous + 1);
    if (tail == "co.uk" || tail == "com.ru" || tail == "net.ru" || tail == "org.ru" || tail == "pp.ru") {
        if (previous != url.npos && previous > 0) previous = url.rfind('.', previous - 1);
    }
    std::string host(previous == url.npos ? url : url.substr(previous + 1));
    for (char& c : host) {
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (c <= ' ') return "__unknown__";
    }
    return host;
}

struct Query {
    TextProfile text;
    std::vector<Term> exact;
    std::vector<Term> folded;
};


using Event = std::pair<Position, size_t>;

std::vector<Event> query_events(const std::vector<Term>& terms, const Positions& positions) {
    std::vector<Event> events;
    for (size_t term = 0; term < terms.size(); ++term) {
        const auto it = positions.find(terms[term]);
        if (it == positions.end()) continue;
        for (auto position : it->second) events.emplace_back(position, term);
    }
    std::sort(events.begin(), events.end());
    return events;
}

std::array<float, 3> best_passage(const std::vector<Event>& events, size_t terms, Position width) {
    if (terms == 0 || events.empty()) return {0, 0, 0};
    std::vector<int> counts(terms);
    size_t left = 0, covered = 0, best_coverage = 0;
    Position first = 0;
    float saturated = 0, best_saturation = 0;
    const auto weight = [](int count) { return count == 0 ? 0.f : 2.f * count / (count + 1); };
    for (const auto& event : events) {
        while (event.first - events[left].first >= width) {
            auto& count = counts[events[left++].second];
            saturated += weight(count - 1) - weight(count);
            if (--count == 0) --covered;
        }
        auto& count = counts[event.second];
        saturated += weight(count + 1) - weight(count);
        if (++count == 1) ++covered;
        if (covered > best_coverage) {
            best_coverage = covered;
            first = events[left].first;
        }
        best_saturation = std::max(best_saturation, saturated);
    }
    return {
        static_cast<float>(best_coverage) / terms, best_saturation / terms,
        static_cast<float>(1.0 / std::log2(first + 2.0))
    };
}

float shortest_span(const std::vector<Event>& events, size_t terms) {
    if (terms < 2 || events.empty()) return 0.f;
    size_t covered = 0, left = 0;
    Position best = std::numeric_limits<Position>::max();
    std::vector<size_t> counts(terms);
    for (const auto& event : events) {
        if (++counts[event.second] == 1) ++covered;
        while (covered == terms) {
            best = std::min(best, event.first - events[left].first + 1);
            if (--counts[events[left++].second] == 0) --covered;
        }
    }
    return static_cast<float>(1.0 / std::log2(best + 1.0));
}

float head_coverage(const std::vector<Term>& terms, const Positions& positions, Position stop) {
    if (terms.empty()) return 0.f;
    size_t hits = 0;
    for (const auto term : terms) {
        const auto it = positions.find(term);
        if (it != positions.end() && it->second.front() < stop) ++hits;
    }
    return static_cast<float>(hits) / terms.size();
}

constexpr size_t FeatureCount = 25;
using Features = std::array<float, FeatureCount>;

Features pair_features(const Query& query, const TextProfile& title, const TextProfile& url,
                       const TextProfile& body_head, const Positions& exact, const Positions& folded) {
    const auto [title_overlap, title_cos] = similarity(query.text.trigrams, title.trigrams);
    const auto [url_overlap, url_cos] = similarity(query.text.trigrams, url.trigrams);
    const auto [head_overlap, head_cos] = similarity(query.text.trigrams, body_head.trigrams);
    const auto exact_events = query_events(query.exact, exact);
    const auto folded_events = query_events(query.folded, folded);
    const auto exact_short = best_passage(exact_events, query.exact.size(), 24);
    const auto exact_long = best_passage(exact_events, query.exact.size(), 96);
    const auto folded_short = best_passage(folded_events, query.folded.size(), 24);
    const auto folded_long = best_passage(folded_events, query.folded.size(), 96);
    return {
        title_overlap, title_cos, url_overlap, url_cos, head_overlap, head_cos,
        similarity(query.text.digits, title.digits).first,
        similarity(query.text.digits, url.digits).first,
        similarity(query.text.digits, body_head.digits).first,
        exact_short[0], exact_short[1], exact_short[2], exact_long[0], exact_long[1],
        folded_short[0], folded_short[1], folded_short[2], folded_long[0], folded_long[1],
        shortest_span(exact_events, query.exact.size()), shortest_span(folded_events, query.folded.size()),
        head_coverage(query.exact, exact, 250), head_coverage(query.folded, folded, 250),
        static_cast<float>(std::log1p(title.characters)), static_cast<float>(std::log1p(url.characters))
    };
}

struct Row {
    size_t query;
    size_t host = 0;
    Features values{};
};

void extract(std::istream& requests, std::istream& corpus, std::ostream& output, std::ostream& hosts) {
    size_t n_queries, n_pairs;
    if (!(requests >> n_queries >> n_pairs)) throw std::runtime_error("Invalid requests");
    requests.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    std::string line;
    std::vector<Query> queries(n_queries);
    for (auto& query : queries) {
        if (!std::getline(requests, line)) throw std::runtime_error("Missing query");
        query.text = profile(line);
        for_words(line, [&](Word word) {
            query.exact.push_back(word.exact);
            query.folded.push_back(word.folded);
        });
        deduplicate(query.exact);
        deduplicate(query.folded);
    }
    std::vector<Row> rows;
    rows.reserve(n_pairs);
    std::unordered_map<std::string, std::vector<size_t>> needed;
    for (size_t index = 0; index < n_pairs; ++index) {
        size_t query;
        if (!(requests >> query >> line) || query >= queries.size()) throw std::runtime_error("Invalid pair");
        needed[line].push_back(index);
        rows.push_back(Row{query});
    }
    std::unordered_map<std::string, size_t> host_ids;
    std::vector<std::string> host_names;
    std::vector<uint32_t> host_counts;
    size_t documents = 0;
    while (std::getline(corpus, line)) {
        const std::string_view doc(line);
        const size_t tab1 = doc.find('\t');
        const size_t tab2 = tab1 == doc.npos ? doc.npos : doc.find('\t', tab1 + 1);
        const size_t tab3 = tab2 == doc.npos ? doc.npos : doc.find('\t', tab2 + 1);
        if (tab3 == doc.npos) throw std::runtime_error("Invalid corpus row");
        const auto url = doc.substr(tab1 + 1, tab2 - tab1 - 1);
        const auto [host, inserted] = host_ids.try_emplace(registered_host(url), host_names.size());
        if (inserted) {
            host_names.push_back(host->first);
            host_counts.push_back(0);
        }
        ++host_counts[host->second];
        if (++documents % 200000 == 0) std::cerr << "Passages: scanned " << documents << " documents\n";

        const auto wanted = needed.find(std::string(doc.substr(0, tab1)));
        if (wanted == needed.end()) continue;
        Positions exact, folded;
        for (size_t row : wanted->second) {
            const auto& query = queries[rows[row].query];
            for (Term term : query.exact) exact.try_emplace(term);
            for (Term term : query.folded) folded.try_emplace(term);
        }
        const auto body = doc.substr(tab3 + 1);
        Position position = 0;
        const auto add = [](Positions& index, Term term, Position position) {
            const auto it = index.find(term);
            if (it != index.end() && it->second.size() < 384) it->second.push_back(position);
        };
        for_words(body, [&](Word word) {
            add(exact, word.exact, position);
            add(folded, word.folded, position);
            ++position;
        });
        // Only retain keys for terms that occurred.
        for (auto* index : {&exact, &folded}) {
            for (auto it = index->begin(); it != index->end();) {
                if (it->second.empty()) it = index->erase(it);
                else ++it;
            }
        }
        const auto title = profile(doc.substr(tab2 + 1, tab3 - tab2 - 1));
        const auto address = profile(url);
        const auto beginning = profile(body.substr(0, 1800));
        for (size_t id : wanted->second) {
            auto& row = rows[id];
            row.host = host->second;
            row.values = pair_features(queries[row.query], title, address, beginning, exact, folded);
        }
        needed.erase(wanted);
    }
    if (!corpus.eof() || !needed.empty()) {
        throw std::runtime_error("Corpus scan incomplete; missing " + std::to_string(needed.size()) + " documents");
    }
    for (const auto& row : rows) {
        output.write(reinterpret_cast<const char*>(row.values.data()), row.values.size() * sizeof(float));
        const float frequency = std::log1p(host_counts[row.host]);
        output.write(reinterpret_cast<const char*>(&frequency), sizeof(frequency));
        hosts << host_names[row.host] << '\n';
    }
    if (!output || !hosts) throw std::runtime_error("Failed to write additional features");
    std::cerr << "Passages: scanned all " << documents << " documents\n";
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: passage_features corpus.tsv requests.txt features.bin hosts.txt\n";
        return 2;
    }
    if (!std::setlocale(LC_CTYPE, "C.UTF-8")) std::setlocale(LC_CTYPE, "en_US.UTF-8");
    try {
        std::ifstream corpus(argv[1], std::ios::binary), requests(argv[2], std::ios::binary);
        std::ofstream output(argv[3], std::ios::binary), hosts(argv[4], std::ios::binary);
        if (!corpus || !requests || !output || !hosts) throw std::runtime_error("Could not open input or output");
        extract(requests, corpus, output, hosts);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
