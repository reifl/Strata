#pragma once
// engine/src/glimmer/glimmer_slot_cache.hpp
// Cleanroom Host-RAM LRU Conversation Slot Cache (--slot-cache-mib, #11341 / #11286) for Muse-Glimmer 1.5.
//
// Parks evicted/switched conversation KV states (13 global NoPE layers + 39 SWA ring tail layers)
// in pageable host RAM within a strict byte budget, allowing sub-10ms bit-exact KV restoration
// when alternating between multiple conversations without re-prefilling.
//
// Pure C++20 header (zero CUDA dependency) so host unit tests and CUDA/HIP/Metal/SYCL engines share
// the exact same matching, SWA-coverage safety, prefix-upgrade dedup, and LRU eviction invariants.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace strata::glimmer {

// Bytes that are not zeroed when they are allocated: a parked conversation can be several GiB, and is filled at once.
template <class T>
struct NoInitAllocator : std::allocator<T> {
    template <class U> struct rebind { using other = NoInitAllocator<U>; };
    NoInitAllocator() = default;
    template <class U> NoInitAllocator(const NoInitAllocator<U>&) noexcept {}
    template <class U> void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }
    template <class U, class... A> void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
};
using ParkedBytes = std::vector<uint8_t, NoInitAllocator<uint8_t>>;

// The sliding-window rows [oldest_pos, anchor_pos) of all SWA layers as they were at the end of a prompt (#11615). A follow-up
// that drops the last answer's reasoning goes back to that place, which the ring itself may no longer hold.
struct ParkedSwaWindow {
    int32_t anchor_pos = 0;
    int32_t oldest_pos = 0;
    size_t row_bytes = 0;
    std::shared_ptr<const ParkedBytes> k_data, v_data;   // [n_swa_layers][rows * row_bytes]; shared by slot and parked copy

    void clear() { *this = {}; }
    size_t bytes() const noexcept { return (k_data ? k_data->size() : 0) + (v_data ? v_data->size() : 0); }
    bool covers(int matched, int target_sw_win) const noexcept {
        if (!k_data || !v_data || anchor_pos <= oldest_pos || matched <= 0 || matched > anchor_pos) return false;
        return std::max<int64_t>(0, static_cast<int64_t>(matched) + 1 - target_sw_win) >= static_cast<int64_t>(oldest_pos);
    }
};

struct ParkedSlotKey {
    int32_t global_kv_mode = 0;
    int32_t swa_kv_mode = 0;
    int32_t sw_win = 0;
    bool kv_headmajor = false;
    bool tp_active = false;
    int32_t n_global_layers = 0;
    int32_t n_swa_layers = 0;
    int32_t max_ctx = 0;
    int32_t n_kv_local = 0;

    bool operator==(const ParkedSlotKey& o) const noexcept {
        return global_kv_mode == o.global_kv_mode &&
               swa_kv_mode == o.swa_kv_mode &&
               sw_win == o.sw_win &&
               kv_headmajor == o.kv_headmajor &&
               tp_active == o.tp_active &&
               n_global_layers == o.n_global_layers &&
               n_swa_layers == o.n_swa_layers &&
               max_ctx == o.max_ctx &&
               n_kv_local == o.n_kv_local;
    }
};

// One parked conversation snapshot in host RAM.
// Global KV layout: [n_global_layers][kv_len * global_row_bytes] (token-major rows 0..kv_len-1),
//                   or when kv_headmajor: [n_global_layers][n_kv_local][kv_len * head_dim * 2].
// SWA KV layout:    [n_swa_layers][swa_rows * swa_row_bytes], linearized chronologically for
//                   positions [swa_oldest .. swa_oldest + swa_rows - 1], where swa_oldest + swa_rows == kv_len.
struct ParkedSlotEntry {
    uint64_t lru_tick = 0;
    ParkedSlotKey key{};
    std::vector<int32_t> tokens;
    int32_t kv_len = 0;
    int32_t swa_oldest = 0;
    int32_t swa_rows = 0;
    size_t global_row_bytes = 0;
    size_t swa_row_bytes = 0;
    // Rank 0 (or single GPU) payload
    ParkedBytes global_k;
    ParkedBytes global_v;
    ParkedBytes swa_k;
    ParkedBytes swa_v;
    // Optional rank 1 payload when tp_active == true (dual-GPU TP=2)
    ParkedBytes tp1_global_k;
    ParkedBytes tp1_global_v;
    ParkedBytes tp1_swa_k;
    ParkedBytes tp1_swa_v;
    ParkedSwaWindow windows[2];

    size_t payload_bytes() const noexcept {
        return global_k.size() + global_v.size() + swa_k.size() + swa_v.size() +
               tp1_global_k.size() + tp1_global_v.size() + tp1_swa_k.size() + tp1_swa_v.size() +
               windows[0].bytes() + windows[1].bytes();
    }

    // Exact prefix match length against `prompt_ids`, clamped to leave >= 1 uncached tail token
    // and strictly guaranteeing intact SWA window coverage [max(0, matched + 1 - target_sw_win), matched).
    // `clamp_fn` may shorten the match (pictures are reused whole or not at all).
    int match_prefix(const std::vector<int32_t>& prompt_ids, const ParkedSlotKey& want_key,
                     int target_sw_win, const std::function<int(int)>& clamp_fn = nullptr) const {
        if (!(key == want_key)) return 0;
        if (kv_len <= 0 || prompt_ids.size() <= 1 || tokens.empty()) return 0;
        const int lim = std::min<int>(
            kv_len,
            std::min<int>(static_cast<int>(tokens.size()), static_cast<int>(prompt_ids.size()) - 1));
        int matched = 0;
        while (matched < lim && tokens[static_cast<size_t>(matched)] == prompt_ids[static_cast<size_t>(matched)]) {
            ++matched;
        }
        if (clamp_fn) matched = std::clamp(clamp_fn(matched), 0, lim);
        if (matched <= 0) return 0;
        if (!ring_covers(matched, target_sw_win) && !windows[0].covers(matched, target_sw_win) &&
            !windows[1].covers(matched, target_sw_win)) {
            return 0;
        }
        return matched;
    }

    bool ring_covers(int matched, int target_sw_win) const noexcept {
        if (target_sw_win <= 0 || key.n_swa_layers <= 0) return true;
        const int64_t need_earliest = std::max<int64_t>(0, static_cast<int64_t>(matched) + 1 - target_sw_win);
        return static_cast<int64_t>(swa_oldest) <= need_earliest &&
               static_cast<int64_t>(swa_oldest) + static_cast<int64_t>(swa_rows) >= matched;
    }
};

struct HostSlotCacheStats {
    uint64_t parks = 0;
    uint64_t upgrades = 0;
    uint64_t skipped_too_large = 0;
    uint64_t evictions = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t restored_tokens = 0;
};

class HostSlotCache {
public:
    HostSlotCache() = default;
    explicit HostSlotCache(size_t budget_bytes) : budget_bytes_(budget_bytes) {}

    void set_budget_bytes(size_t budget_bytes) {
        clear();
        budget_bytes_ = budget_bytes;
    }

    void set_budget_mib(int mib) {
        set_budget_bytes(mib > 0 ? (static_cast<size_t>(mib) * 1024ULL * 1024ULL) : 0ULL);
    }

    bool enabled() const noexcept { return budget_bytes_ > 0; }
    size_t budget_bytes() const noexcept { return budget_bytes_; }
    size_t used_bytes() const noexcept { return used_bytes_; }
    size_t entry_count() const noexcept { return entries_.size(); }
    const HostSlotCacheStats& stats() const noexcept { return stats_; }

    void clear() {
        entries_.clear();
        used_bytes_ = 0;
    }

    // Park a conversation snapshot into host RAM within budget_bytes_.
    // Deduplicates strict-prefix ancestors of the same conversation (replacing Turn 1 with Turn 2)
    // and LRU-evicts oldest entries until the new entry fits.
    bool park(ParkedSlotEntry&& entry) {
        if (!enabled() || entry.kv_len <= 0 || entry.tokens.empty()) return false;
        const size_t need = entry.payload_bytes();
        if (need == 0 || need > budget_bytes_) {
            ++stats_.skipped_too_large;
            return false;
        }

        // Replace any existing entry that is a prefix of this newer snapshot (or identical to it).
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (is_same_or_prefix(**it, entry)) {
                used_bytes_ = (used_bytes_ >= (*it)->payload_bytes()) ? (used_bytes_ - (*it)->payload_bytes()) : 0;
                it = entries_.erase(it);
                ++stats_.upgrades;
            } else {
                ++it;
            }
        }

        // LRU evict from the back until `used_bytes_ + need <= budget_bytes_`.
        while (!entries_.empty() && used_bytes_ + need > budget_bytes_) {
            const size_t b = entries_.back()->payload_bytes();
            used_bytes_ = (used_bytes_ >= b) ? (used_bytes_ - b) : 0;
            entries_.pop_back();
            ++stats_.evictions;
        }
        if (used_bytes_ + need > budget_bytes_) {
            ++stats_.skipped_too_large;
            return false;
        }

        entry.lru_tick = ++tick_;
        used_bytes_ += need;
        entries_.push_front(std::make_shared<ParkedSlotEntry>(std::move(entry)));
        ++stats_.parks;
        return true;
    }

    // Find the parked entry with the longest valid prefix match (> 0).
    // Promotes the matched entry to MRU front and returns a pointer (valid until next mutation).
    const ParkedSlotEntry* find_best_match(const std::vector<int32_t>& prompt_ids,
                                           const ParkedSlotKey& want_key,
                                           int target_sw_win,
                                           int* out_matched = nullptr) {
        return find_best_shared(prompt_ids, want_key, target_sw_win, out_matched).get();
    }

    // The same; the entry stays usable for the caller even when another conversation pushes it out meanwhile.
    std::shared_ptr<const ParkedSlotEntry> find_best_shared(const std::vector<int32_t>& prompt_ids,
                                                            const ParkedSlotKey& want_key,
                                                            int target_sw_win,
                                                            int* out_matched = nullptr,
                                                            const std::function<int(int)>& clamp_fn = nullptr) {
        if (out_matched) *out_matched = 0;
        if (!enabled() || entries_.empty()) return nullptr;
        auto best_it = entries_.end();
        int best_m = 0;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            const int m = (*it)->match_prefix(prompt_ids, want_key, target_sw_win, clamp_fn);
            if (m > best_m) {
                best_m = m;
                best_it = it;
            }
        }
        if (best_it == entries_.end()) {
            ++stats_.misses;
            return nullptr;
        }
        (*best_it)->lru_tick = ++tick_;
        if (best_it != entries_.begin()) {
            entries_.splice(entries_.begin(), entries_, best_it);
        }
        if (out_matched) *out_matched = best_m;
        ++stats_.hits;
        stats_.restored_tokens += static_cast<uint64_t>(best_m);
        return entries_.front();
    }

private:
    static bool is_same_or_prefix(const ParkedSlotEntry& older, const ParkedSlotEntry& newer) noexcept {
        if (!(older.key == newer.key)) return false;
        if (older.kv_len > newer.kv_len) return false;
        if (older.tokens.size() > newer.tokens.size()) return false;
        if (older.kv_len <= 0) return false;
        const int cmp_len = std::min<int>(older.kv_len, static_cast<int>(older.tokens.size()));
        for (int i = 0; i < cmp_len; ++i) {
            if (older.tokens[static_cast<size_t>(i)] != newer.tokens[static_cast<size_t>(i)]) return false;
        }
        return true;
    }

    size_t budget_bytes_ = 0;
    size_t used_bytes_ = 0;
    uint64_t tick_ = 0;
    std::list<std::shared_ptr<ParkedSlotEntry>> entries_;
    HostSlotCacheStats stats_{};
};

}  // namespace strata::glimmer
