#pragma once

// Deterministic RNG helpers kept bit-compatible with lgtbot's utility/random.h.
// The upstream game seeds std::mt19937 with a string, seeds child RNGs from
// eight values of the parent, and uses libstdc++'s shuffle fast path. Keeping
// this implementation exact lets the rule engine reproduce upstream test
// baselines such as seed "test".

#include <array>
#include <cstdint>
#include <iterator>
#include <random>
#include <string_view>
#include <utility>

namespace cloudcomb {

inline std::mt19937 make_rng(std::string_view seed) {
    if (seed.empty()) {
        return std::mt19937(std::random_device{}());
    }
    std::seed_seq seq(seed.begin(), seed.end());
    return std::mt19937(seq);
}

inline uint32_t rand_below(std::mt19937& g, uint32_t range) {
    uint64_t product = static_cast<uint64_t>(g()) * static_cast<uint64_t>(range);
    uint32_t low = static_cast<uint32_t>(product);
    if (low < range) {
        const uint32_t threshold = static_cast<uint32_t>(-range) % range;
        while (low < threshold) {
            product = static_cast<uint64_t>(g()) * static_cast<uint64_t>(range);
            low = static_cast<uint32_t>(product);
        }
    }
    return static_cast<uint32_t>(product >> 32);
}

inline std::pair<uint32_t, uint32_t> gen_two_uniform_ints(std::mt19937& g, uint32_t b0, uint32_t b1) {
    const uint32_t x = rand_below(g, b0 * b1);
    return {x / b1, x % b1};
}

template <typename RandomIt>
void seeded_shuffle(RandomIt first, RandomIt last, std::mt19937& g) {
    using diff_t = typename std::iterator_traits<RandomIt>::difference_type;
    const diff_t n = last - first;
    if (n <= 1) {
        return;
    }

    if (static_cast<uint64_t>(n) * static_cast<uint64_t>(n) <=
        static_cast<uint64_t>(UINT32_MAX) + 1) {
        RandomIt i = first + 1;
        if (n % 2 == 0) {
            std::iter_swap(i++, first + rand_below(g, 2));
        }
        while (i != last) {
            const diff_t swap_range = i - first + 1;
            const auto [p0, p1] = gen_two_uniform_ints(
                g, static_cast<uint32_t>(swap_range), static_cast<uint32_t>(swap_range + 1));
            std::iter_swap(i++, first + p0);
            std::iter_swap(i++, first + p1);
        }
    } else {
        for (diff_t i = n - 1; i > 0; --i) {
            std::iter_swap(first + i, first + rand_below(g, static_cast<uint32_t>(i + 1)));
        }
    }
}

inline uint32_t rand_int(std::mt19937& g, uint32_t min, uint32_t max) {
    return min + rand_below(g, max - min + 1);
}

inline std::mt19937 make_sub_rng(std::mt19937& seed_generator) {
    std::array<uint32_t, 8> seed_data{};
    for (auto& value : seed_data) {
        value = seed_generator();
    }
    std::seed_seq seq(seed_data.begin(), seed_data.end());
    return std::mt19937(seq);
}

} // namespace cloudcomb
