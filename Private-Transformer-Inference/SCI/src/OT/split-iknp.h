/*
Authors: Mayank Rathee, Deevashwer Rathee
Copyright:
Copyright (c) 2020 Microsoft Research
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#ifndef SPLIT_OT_IKNP_H__
#define SPLIT_OT_IKNP_H__

// In split functions, OT is split
// into offline and online phase.

#include "OT/np.h"
#include "OT/ot-utils.h"
#include "OT/ot.h"
#include "split-utils.h"
#include <chrono>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <vector>

namespace sci {
template <typename IO> class SplitIKNP : public OT<SplitIKNP<IO>> {
public:
  OTNP<IO> *base_ot;
  PRG128 prg;
  int party;
  const int lambda = 128;
  int block_size = 1024 * 16;

  // This specifies how much OTs to preprocess in one go.
  // 0 means no preprocessing and all everything will be
  // run in the online phase.
  int precomp_batch_size = 0;
  // counter denotes the number of pre-generated OTs used
  int counter = precomp_batch_size;
  int l;

  block128 *k0 = nullptr, *k1 = nullptr, *qT = nullptr, *tT = nullptr,
           *tmp = nullptr, block_s;
  PRG128 *G0, *G1;
  bool *s = nullptr, *extended_r = nullptr, setup = false;
  IO *io = nullptr;
  CRH crh;

  // h holds the precomputed hashes which can be used directly in the online
  // phase by xoring with the respective OT messages.
  uint8_t **h;
  uint64_t **h64;

  // r_off is the choice input set used for the offline random OT.
  // This is corrected in the online phase when actual choice_input comes.
  uint8_t *r_off;
  int N = 2;

  // Shape-specific cache for LinearOT batched COT. Unlike ordinary COT, the
  // batched path needs multiple 128-bit hash blocks per OT when
  // msgs_per_ot * msg_len > 128, so h64[0/1] is not sufficient.
  int batched_cot_precomp_enabled = 0;
  uint64_t batched_cot_max_cache_bytes = 0;
  uint64_t batched_cot_max_total_cache_bytes = 0;
  bool batched_cot_cache_ready = false;
  int batched_cot_num_ot = 0;
  int batched_cot_msgs_per_ot = 0;
  int batched_cot_dim = 0;
  uint64_t batched_cot_total_hashes = 0;
  uint64_t batched_cot_cache_bytes = 0;
  std::vector<int> batched_cot_msg_len;
  std::vector<int> batched_cot_num_hashes;
  std::vector<int> batched_cot_offsets;
  block128 *batched_cot_pad0 = nullptr;
  block128 *batched_cot_pad1 = nullptr;
  block128 *batched_cot_recv_pad = nullptr;
  uint8_t *batched_cot_r_off = nullptr;
  struct BatchedCotCacheEntry {
    int num_ot = 0;
    int msgs_per_ot = 0;
    int dim = 0;
    uint64_t total_hashes = 0;
    uint64_t cache_bytes = 0;
    std::vector<int> msg_len;
    std::vector<int> num_hashes;
    std::vector<int> offsets;
    block128 *pad0 = nullptr;
    block128 *pad1 = nullptr;
    block128 *recv_pad = nullptr;
    uint8_t *r_off = nullptr;
  };
  static std::deque<BatchedCotCacheEntry *> &
  global_batched_cot_pregen_queue_for_role(int role) {
    static std::deque<BatchedCotCacheEntry *> queues[3];
    return queues[role];
  }

  static uint64_t &global_batched_cot_pregen_bytes_for_role(int role) {
    static uint64_t bytes[3] = {0, 0, 0};
    return bytes[role];
  }

  std::deque<BatchedCotCacheEntry *> &global_batched_cot_pregen_queue() {
    return global_batched_cot_pregen_queue_for_role(party);
  }

  uint64_t &global_batched_cot_pregen_bytes() {
    return global_batched_cot_pregen_bytes_for_role(party);
  }

  std::deque<BatchedCotCacheEntry *> batched_cot_pregen_queue;
  uint64_t batched_cot_pregen_queue_bytes = 0;
  SplitIKNP(int party, IO *io) {
    assert(party == ALICE || party == BOB);
    this->party = party;
    this->io = io;
    base_ot = new OTNP<IO>(io);
    s = new bool[lambda];
    k0 = new block128[lambda];
    k1 = new block128[lambda];
    switch (party) {
    case ALICE: {
      h = new uint8_t *[N];
      h64 = new uint64_t *[N];
      for (int i = 0; i < N; i++) {
        h[i] = new uint8_t[precomp_batch_size];
        h64[i] = new uint64_t[precomp_batch_size];
      }
      break;
    }
    case BOB: {
      h = new uint8_t *[1];
      h64 = new uint64_t *[1];
      r_off = new uint8_t[precomp_batch_size];
      for (int i = 0; i < 1; i++) {
        h[i] = new uint8_t[precomp_batch_size];
        h64[i] = new uint64_t[precomp_batch_size];
      }
      break;
    }
    }
    G0 = new PRG128[lambda];
    G1 = new PRG128[lambda];
    tmp = new block128[block_size / 128];
    extended_r = new bool[block_size];
  }

  ~SplitIKNP() {
    delete base_ot;
    delete[] s;
    delete[] k0;
    delete[] k1;
    switch (party) {
    case ALICE: {
      for (int i = 0; i < N; i++) {
        delete[] h[i];
        delete[] h64[i];
      }
      delete[] h;
      delete[] h64;
      break;
    }
    case BOB: {
      delete[] h[0];
      delete[] h;
      delete[] h64[0];
      delete[] h64;
      delete[] r_off;
      break;
    }
    }
    delete[] G0;
    delete[] G1;
    delete[] tmp;
    delete[] extended_r;
    clear_batched_cot_cache();
  }

  void set_precomp_batch_size(int batch_size) {
    this->precomp_batch_size = batch_size;
    this->counter = batch_size;
    switch (party) {
    case ALICE: {
      for (int i = 0; i < N; i++) {
        delete[] h[i];
        delete[] h64[i];
      }
      delete[] h;
      delete[] h64;
      break;
    }
    case BOB: {
      delete[] h[0];
      delete[] h;
      delete[] h64[0];
      delete[] h64;
      delete[] r_off;
      break;
    }
    }
    switch (party) {
    case ALICE:
      h = new uint8_t *[N];
      h64 = new uint64_t *[N];
      for (int i = 0; i < N; i++) {
        h[i] = new uint8_t[precomp_batch_size];
        h64[i] = new uint64_t[precomp_batch_size];
      }
      break;
    case BOB:
      h = new uint8_t *[1];
      h64 = new uint64_t *[1];
      r_off = new uint8_t[precomp_batch_size];
      for (int i = 0; i < 1; i++) {
        h[i] = new uint8_t[precomp_batch_size];
        h64[i] = new uint64_t[precomp_batch_size];
      }
      break;
    }
  }

  void set_batched_cot_precomp(int enabled, uint64_t max_cache_bytes,
                               uint64_t max_total_cache_bytes = 0) {
    batched_cot_precomp_enabled = enabled;
    batched_cot_max_cache_bytes = max_cache_bytes;
    batched_cot_max_total_cache_bytes = max_total_cache_bytes;
  }

  void clear_batched_cot_active_cache() {
    delete[] batched_cot_pad0;
    delete[] batched_cot_pad1;
    delete[] batched_cot_recv_pad;
    delete[] batched_cot_r_off;
    batched_cot_pad0 = nullptr;
    batched_cot_pad1 = nullptr;
    batched_cot_recv_pad = nullptr;
    batched_cot_r_off = nullptr;
    batched_cot_cache_ready = false;
    batched_cot_num_ot = 0;
    batched_cot_msgs_per_ot = 0;
    batched_cot_dim = 0;
    batched_cot_total_hashes = 0;
    batched_cot_cache_bytes = 0;
    batched_cot_msg_len.clear();
    batched_cot_num_hashes.clear();
    batched_cot_offsets.clear();
  }

  void destroy_batched_cot_entry(BatchedCotCacheEntry *entry) {
    if (entry == nullptr)
      return;
    delete[] entry->pad0;
    delete[] entry->pad1;
    delete[] entry->recv_pad;
    delete[] entry->r_off;
    delete entry;
  }

  void clear_batched_cot_pregen_queue() {
    while (!batched_cot_pregen_queue.empty()) {
      BatchedCotCacheEntry *entry = batched_cot_pregen_queue.front();
      batched_cot_pregen_queue.pop_front();
      destroy_batched_cot_entry(entry);
    }
    batched_cot_pregen_queue_bytes = 0;
  }

  void clear_batched_cot_cache() {
    clear_batched_cot_active_cache();
    clear_batched_cot_pregen_queue();
  }

  bool batched_cot_active_matches(const std::vector<int> &msg_len, int num_ot,
                                  int msgs_per_ot) const {
    return batched_cot_cache_ready && batched_cot_num_ot == num_ot &&
           batched_cot_msgs_per_ot == msgs_per_ot &&
           batched_cot_msg_len == msg_len;
  }

  bool batched_cot_entry_matches(const BatchedCotCacheEntry *entry,
                                 const std::vector<int> &msg_len, int num_ot,
                                 int msgs_per_ot) const {
    return entry != nullptr && entry->num_ot == num_ot &&
           entry->msgs_per_ot == msgs_per_ot && entry->msg_len == msg_len;
  }

  BatchedCotCacheEntry *move_active_batched_cot_to_entry() {
    BatchedCotCacheEntry *entry = new BatchedCotCacheEntry();
    entry->num_ot = batched_cot_num_ot;
    entry->msgs_per_ot = batched_cot_msgs_per_ot;
    entry->dim = batched_cot_dim;
    entry->total_hashes = batched_cot_total_hashes;
    entry->cache_bytes = batched_cot_cache_bytes;
    entry->msg_len = batched_cot_msg_len;
    entry->num_hashes = batched_cot_num_hashes;
    entry->offsets = batched_cot_offsets;
    entry->pad0 = batched_cot_pad0;
    entry->pad1 = batched_cot_pad1;
    entry->recv_pad = batched_cot_recv_pad;
    entry->r_off = batched_cot_r_off;
    batched_cot_pad0 = nullptr;
    batched_cot_pad1 = nullptr;
    batched_cot_recv_pad = nullptr;
    batched_cot_r_off = nullptr;
    clear_batched_cot_active_cache();
    return entry;
  }

  void load_batched_cot_entry_as_active(BatchedCotCacheEntry *entry) {
    clear_batched_cot_active_cache();
    batched_cot_num_ot = entry->num_ot;
    batched_cot_msgs_per_ot = entry->msgs_per_ot;
    batched_cot_dim = entry->dim;
    batched_cot_total_hashes = entry->total_hashes;
    batched_cot_cache_bytes = entry->cache_bytes;
    batched_cot_msg_len = entry->msg_len;
    batched_cot_num_hashes = entry->num_hashes;
    batched_cot_offsets = entry->offsets;
    batched_cot_pad0 = entry->pad0;
    batched_cot_pad1 = entry->pad1;
    batched_cot_recv_pad = entry->recv_pad;
    batched_cot_r_off = entry->r_off;
    entry->pad0 = nullptr;
    entry->pad1 = nullptr;
    entry->recv_pad = nullptr;
    entry->r_off = nullptr;
    batched_cot_cache_ready = true;
    delete entry;
  }

  bool consume_batched_cot_pregen(const std::vector<int> &msg_len, int num_ot,
                                  int msgs_per_ot) {
    auto hit_start = std::chrono::high_resolution_clock::now();
    auto &queue = global_batched_cot_pregen_queue();
    uint64_t &queue_bytes = global_batched_cot_pregen_bytes();
    for (auto it = queue.begin(); it != queue.end(); ++it) {
      BatchedCotCacheEntry *entry = *it;
      if (!batched_cot_entry_matches(entry, msg_len, num_ot, msgs_per_ot))
        continue;
      const int hit_dim = entry->dim;
      const uint64_t hit_total_hashes = entry->total_hashes;
      const uint64_t hit_cache_bytes = entry->cache_bytes;
      queue.erase(it);
      if (queue_bytes >= entry->cache_bytes)
        queue_bytes -= entry->cache_bytes;
      else
        queue_bytes = 0;
      load_batched_cot_entry_as_active(entry);
      auto hit_end = std::chrono::high_resolution_clock::now();
      double hit_secs =
          std::chrono::duration<double>(hit_end - hit_start).count();
      std::cout << "[BLB OT BATCHED ONLINE PREGEN_HIT] party=" << party
                << " role=" << (party == ALICE ? "sender" : "receiver")
                << " num_ot=" << num_ot
                << " msgs_per_ot=" << msgs_per_ot
                << " msg_len_count=" << msg_len.size()
                << " msg_len_first=" << msg_len.front()
                << " msg_len_last=" << msg_len.back()
                << " dim=" << hit_dim
                << " total_hashes=" << hit_total_hashes
                << " cache_bytes=" << hit_cache_bytes
                << " queue_scope=global"
                << " queue_remaining=" << queue.size()
                << " queue_bytes_remaining=" << queue_bytes
                << " seconds=" << hit_secs
                << " comm_bytes=0"
                << " rounds=0"
                << std::endl;
      return true;
    }
    return false;
  }

  void log_batched_cot_cached_online(const char *source, int num_ot,
                                     int msgs_per_ot, size_t msg_len_count,
                                     int msg_len_first, int msg_len_last,
                                     int dim, uint64_t total_hashes,
                                     uint64_t cache_bytes, double seconds,
                                     uint64_t comm_bytes, uint64_t rounds) {
    std::cout << "[BLB OT BATCHED ONLINE CACHED] party=" << party
              << " role=" << (party == ALICE ? "sender" : "receiver")
              << " source=" << source
              << " num_ot=" << num_ot
              << " msgs_per_ot=" << msgs_per_ot
              << " msg_len_count=" << msg_len_count
              << " msg_len_first=" << msg_len_first
              << " msg_len_last=" << msg_len_last
              << " dim=" << dim
              << " total_hashes=" << total_hashes
              << " cache_bytes=" << cache_bytes
              << " seconds=" << seconds
              << " comm_bytes=" << comm_bytes
              << " rounds=" << rounds << std::endl;
  }

  void snapshot_batched_cot_shape(int &num_ot, int &msgs_per_ot,
                                  size_t &msg_len_count, int &msg_len_first,
                                  int &msg_len_last, int &dim,
                                  uint64_t &total_hashes,
                                  uint64_t &cache_bytes) {
    num_ot = batched_cot_num_ot;
    msgs_per_ot = batched_cot_msgs_per_ot;
    msg_len_count = batched_cot_msg_len.size();
    msg_len_first = batched_cot_msg_len.empty() ? 0 : batched_cot_msg_len.front();
    msg_len_last = batched_cot_msg_len.empty() ? 0 : batched_cot_msg_len.back();
    dim = batched_cot_dim;
    total_hashes = batched_cot_total_hashes;
    cache_bytes = batched_cot_cache_bytes;
  }

  int count_batched_cot_pregen_matches(const std::vector<int> &msg_len,
                                       int num_ot, int msgs_per_ot) const {
    const auto &queue = global_batched_cot_pregen_queue_for_role(party);
    int count = 0;
    for (const BatchedCotCacheEntry *entry : queue) {
      if (batched_cot_entry_matches(entry, msg_len, num_ot, msgs_per_ot))
        count++;
    }
    return count;
  }

  uint64_t estimate_batched_cot_cache_bytes(const std::vector<int> &msg_len,
                                            int num_ot, int msgs_per_ot,
                                            uint64_t *total_hashes_out = nullptr,
                                            int *dim_out = nullptr) const {
    if (num_ot <= 0 || msgs_per_ot <= 0 || msg_len.empty())
      return 0;
    int num_msg_len = (int)msg_len.size();
    if (num_ot % num_msg_len != 0)
      return 0;
    int dim = num_ot / num_msg_len;
    uint64_t total_hashes = 0;
    for (int lmsg_len : msg_len) {
      if (lmsg_len <= 0 || lmsg_len > 64)
        return 0;
      uint64_t bits = (uint64_t)lmsg_len * (uint64_t)msgs_per_ot;
      uint64_t num_hashes = (bits + 127ULL) / 128ULL;
      if (num_hashes == 0)
        return 0;
      if (dim > 0 &&
          total_hashes >
              (std::numeric_limits<uint64_t>::max() -
               (uint64_t)dim * num_hashes)) {
        return 0;
      }
      total_hashes += (uint64_t)dim * num_hashes;
    }
    if (total_hashes_out)
      *total_hashes_out = total_hashes;
    if (dim_out)
      *dim_out = dim;
    uint64_t block_bytes = total_hashes * (uint64_t)sizeof(block128);
    if (party == ALICE)
      return block_bytes * 2ULL;
    return block_bytes + (uint64_t)num_ot * sizeof(uint8_t);
  }

  bool prepare_batched_cot_cache(const std::vector<int> &msg_len, int num_ot,
                                 int msgs_per_ot,
                                 bool enqueue_for_later = false,
                                 const char *mode = "lazy") {
    if (!batched_cot_precomp_enabled)
      return false;
    uint64_t total_hashes = 0;
    int dim = 0;
    uint64_t cache_bytes = estimate_batched_cot_cache_bytes(
        msg_len, num_ot, msgs_per_ot, &total_hashes, &dim);
    if (cache_bytes == 0)
      return false;
    if (total_hashes > (uint64_t)std::numeric_limits<int>::max()) {
      std::cout << "[BLB OT BATCHED OFFLINE SKIP] party=" << party
                << " num_ot=" << num_ot
                << " msgs_per_ot=" << msgs_per_ot
                << " msg_len_count=" << msg_len.size()
                << " total_hashes=" << total_hashes
                << " reason=hash_count_over_int_limit" << std::endl;
      return false;
    }
    if (batched_cot_max_cache_bytes > 0 &&
        cache_bytes > batched_cot_max_cache_bytes) {
      std::cout << "[BLB OT BATCHED OFFLINE SKIP] party=" << party
                << " num_ot=" << num_ot
                << " msgs_per_ot=" << msgs_per_ot
                << " msg_len_count=" << msg_len.size()
                << " total_hashes=" << total_hashes
                << " cache_bytes=" << cache_bytes
                << " max_cache_bytes=" << batched_cot_max_cache_bytes
                << " reason=memory_guard" << std::endl;
      return false;
    }
    uint64_t global_queue_bytes = global_batched_cot_pregen_bytes();
    if (enqueue_for_later && batched_cot_max_total_cache_bytes > 0 &&
        global_queue_bytes + cache_bytes >
            batched_cot_max_total_cache_bytes) {
      std::cout << "[BLB OT BATCHED OFFLINE SKIP] party=" << party
                << " num_ot=" << num_ot
                << " msgs_per_ot=" << msgs_per_ot
                << " msg_len_count=" << msg_len.size()
                << " msg_len_first=" << msg_len.front()
                << " msg_len_last=" << msg_len.back()
                << " total_hashes=" << total_hashes
                << " cache_bytes=" << cache_bytes
                << " queue_scope=global"
                << " queue_bytes=" << global_queue_bytes
                << " max_total_cache_bytes="
                << batched_cot_max_total_cache_bytes
                << " reason=total_memory_guard" << std::endl;
      return false;
    }

    clear_batched_cot_active_cache();
    batched_cot_num_ot = num_ot;
    batched_cot_msgs_per_ot = msgs_per_ot;
    batched_cot_dim = dim;
    batched_cot_total_hashes = total_hashes;
    batched_cot_cache_bytes = cache_bytes;
    batched_cot_msg_len = msg_len;
    batched_cot_num_hashes.resize(msg_len.size());
    batched_cot_offsets.resize(msg_len.size());
    uint64_t offset = 0;
    for (size_t i = 0; i < msg_len.size(); i++) {
      uint64_t bits = (uint64_t)msg_len[i] * (uint64_t)msgs_per_ot;
      int num_hashes = (int)((bits + 127ULL) / 128ULL);
      batched_cot_num_hashes[i] = num_hashes;
      batched_cot_offsets[i] = (int)offset;
      offset += (uint64_t)dim * (uint64_t)num_hashes;
    }

    auto start = std::chrono::high_resolution_clock::now();
    uint64_t comm0 = io->counter;
    uint64_t rounds0 = io->num_rounds;

    if (party == ALICE) {
      batched_cot_pad0 = new block128[total_hashes];
      batched_cot_pad1 = new block128[total_hashes];
      send_pre(num_ot);
      for (size_t i = 0; i < msg_len.size(); i++) {
        int num_hashes = batched_cot_num_hashes[i];
        uint64_t group_offset = (uint64_t)batched_cot_offsets[i];
        for (int k = 0; k < dim; k++) {
          int ot_idx = (int)i * dim + k;
          uint64_t base = group_offset + (uint64_t)k * num_hashes;
          for (int h = 0; h < num_hashes; h++) {
            batched_cot_pad0[base + h] = xorBlocks(qT[ot_idx], toBlock(h));
            batched_cot_pad1[base + h] =
                xorBlocks(batched_cot_pad0[base + h], block_s);
          }
        }
      }
      crh.Hn(batched_cot_pad0, batched_cot_pad0, total_hashes);
      crh.Hn(batched_cot_pad1, batched_cot_pad1, total_hashes);
      delete[] qT;
      qT = nullptr;
    } else {
      batched_cot_recv_pad = new block128[total_hashes];
      batched_cot_r_off = new uint8_t[num_ot];
      prg.random_data(batched_cot_r_off, num_ot);
      for (int i = 0; i < num_ot; i++)
        batched_cot_r_off[i] &= 1;
      recv_pre((bool *)batched_cot_r_off, num_ot);
      for (size_t i = 0; i < msg_len.size(); i++) {
        int num_hashes = batched_cot_num_hashes[i];
        uint64_t group_offset = (uint64_t)batched_cot_offsets[i];
        for (int k = 0; k < dim; k++) {
          int ot_idx = (int)i * dim + k;
          uint64_t base = group_offset + (uint64_t)k * num_hashes;
          for (int h = 0; h < num_hashes; h++)
            batched_cot_recv_pad[base + h] =
                xorBlocks(tT[ot_idx], toBlock(h));
        }
      }
      crh.Hn(batched_cot_recv_pad, batched_cot_recv_pad, total_hashes);
      delete[] tT;
      tT = nullptr;
    }

    auto end = std::chrono::high_resolution_clock::now();
    double secs = std::chrono::duration<double>(end - start).count();
    uint64_t comm = io->counter - comm0;
    uint64_t rounds = io->num_rounds - rounds0;
    std::cout << "[BLB OT BATCHED OFFLINE] party=" << party
              << " role=" << (party == ALICE ? "sender" : "receiver")
              << " num_ot=" << num_ot
              << " msgs_per_ot=" << msgs_per_ot
              << " msg_len_count=" << msg_len.size()
              << " msg_len_first=" << msg_len.front()
              << " msg_len_last=" << msg_len.back()
              << " dim=" << dim
              << " total_hashes=" << total_hashes
              << " cache_bytes=" << cache_bytes
              << " seconds=" << secs
              << " comm_bytes=" << comm
              << " rounds=" << rounds
              << " mode=" << mode << std::endl;
    batched_cot_cache_ready = true;
    if (enqueue_for_later) {
      BatchedCotCacheEntry *entry = move_active_batched_cot_to_entry();
      auto &queue = global_batched_cot_pregen_queue();
      uint64_t &queue_bytes = global_batched_cot_pregen_bytes();
      queue_bytes += entry->cache_bytes;
      queue.push_back(entry);
      std::cout << "[BLB OT BATCHED PREGEN QUEUE] party=" << party
                << " role=" << (party == ALICE ? "sender" : "receiver")
                << " num_ot=" << num_ot
                << " msgs_per_ot=" << msgs_per_ot
                << " msg_len_count=" << msg_len.size()
                << " msg_len_first=" << msg_len.front()
                << " msg_len_last=" << msg_len.back()
                << " queue_scope=global"
                << " queue_size=" << queue.size()
                << " queue_bytes=" << queue_bytes
                << std::endl;
    }
    return true;
  }

  int preload_batched_cot_cache(const std::vector<int> &msg_len, int num_ot,
                                int msgs_per_ot, int repeats) {
    int loaded = 0;
    for (int i = 0; i < repeats; i++) {
      if (!prepare_batched_cot_cache(msg_len, num_ot, msgs_per_ot,
                                     /*enqueue_for_later=*/true, "pregen"))
        break;
      loaded++;
    }
    return loaded;
  }

  void send_batched_cot_online_cached(uint64_t *data0, uint64_t *corr) {
    int num_ot = batched_cot_num_ot;
    int msgs_per_ot = batched_cot_msgs_per_ot;
    int dim = batched_cot_dim;
    int a_size = (num_ot + 7) / 8;
    std::vector<uint8_t> a_packed(a_size);
    std::vector<uint8_t> a(num_ot);
    io->recv_data(a_packed.data(), sizeof(uint8_t) * a_size);
    unpack_a<uint8_t>(a.data(), a_packed.data(), num_ot, 1);

    int max_ysize_per_ot = 0;
    int max_num_hashes = 0;
    for (int lmsg_len : batched_cot_msg_len)
      max_ysize_per_ot = std::max(
          max_ysize_per_ot,
          (int)(((uint64_t)msgs_per_ot * (uint64_t)lmsg_len + 7ULL) / 8ULL));
    for (int num_hashes : batched_cot_num_hashes)
      max_num_hashes = std::max(max_num_hashes, num_hashes);
    std::vector<uint8_t> y((uint64_t)dim * max_ysize_per_ot + 16ULL);
    std::vector<block128> y_per_ot(max_num_hashes);

    for (size_t i = 0; i < batched_cot_msg_len.size(); i++) {
      int lmsg_len = batched_cot_msg_len[i];
      uint64_t lmodulo_mask =
          (lmsg_len == 64 ? (uint64_t)-1 : ((1ULL << lmsg_len) - 1));
      int num_hashes = batched_cot_num_hashes[i];
      int ysize_per_ot =
          (int)(((uint64_t)msgs_per_ot * (uint64_t)lmsg_len + 7ULL) / 8ULL);
      uint64_t group_offset = (uint64_t)batched_cot_offsets[i];
      for (int k = 0; k < dim; k++) {
        int ot_idx = (int)i * dim + k;
        uint64_t base = group_offset + (uint64_t)k * num_hashes;
        block128 *pad_actual_zero =
            a[ot_idx] ? batched_cot_pad1 + base : batched_cot_pad0 + base;
        block128 *pad_selected =
            a[ot_idx] ? batched_cot_pad0 + base : batched_cot_pad1 + base;
        std::memset(y_per_ot.data(), 0, sizeof(block128) * num_hashes);
        for (int h = 0; h < msgs_per_ot; h++) {
          int msg_idx = ot_idx * msgs_per_ot + h;
          uint64_t unpacked_pad0 = readFromPackedArr(
              (uint8_t *)pad_actual_zero, num_hashes, h * lmsg_len, lmsg_len);
          data0[msg_idx] = unpacked_pad0 & lmodulo_mask;
          uint64_t corr_data =
              (corr[msg_idx] + unpacked_pad0) & lmodulo_mask;
          writeToPackedArr((uint8_t *)y_per_ot.data(), ysize_per_ot,
                           h * lmsg_len, lmsg_len, corr_data);
        }
        for (int h = 0; h < num_hashes; h++)
          y_per_ot[h] = xorBlocks(y_per_ot[h], pad_selected[h]);
        std::memcpy(y.data() + (uint64_t)ysize_per_ot * k, y_per_ot.data(),
                    ysize_per_ot);
      }
      io->send_data(y.data(), sizeof(uint8_t) * ysize_per_ot * dim);
    }
    clear_batched_cot_active_cache();
  }

  void recv_batched_cot_online_cached(uint64_t *data, bool *b) {
    int num_ot = batched_cot_num_ot;
    int msgs_per_ot = batched_cot_msgs_per_ot;
    int dim = batched_cot_dim;
    int a_size = (num_ot + 7) / 8;
    std::vector<uint8_t> a_packed(a_size);
    std::vector<uint8_t> a_unpacked(num_ot);
    for (int i = 0; i < num_ot; i++)
      a_unpacked[i] = (batched_cot_r_off[i] ^ (uint8_t)b[i]) & 1;
    pack_a<uint8_t>(a_packed.data(), a_unpacked.data(), a_size, num_ot, 1);
    io->send_data(a_packed.data(), sizeof(uint8_t) * a_size);

    int max_ysize_per_ot = 0;
    int max_num_hashes = 0;
    for (size_t i = 0; i < batched_cot_msg_len.size(); i++) {
      int lmsg_len = batched_cot_msg_len[i];
      max_ysize_per_ot = std::max(
          max_ysize_per_ot,
          (int)(((uint64_t)msgs_per_ot * (uint64_t)lmsg_len + 7ULL) / 8ULL));
      max_num_hashes = std::max(max_num_hashes, batched_cot_num_hashes[i]);
    }
    std::vector<uint8_t> y((uint64_t)dim * max_ysize_per_ot + 16ULL);
    std::vector<block128> pad(max_num_hashes);

    for (size_t i = 0; i < batched_cot_msg_len.size(); i++) {
      int lmsg_len = batched_cot_msg_len[i];
      int num_hashes = batched_cot_num_hashes[i];
      int ysize_per_ot =
          (int)(((uint64_t)msgs_per_ot * (uint64_t)lmsg_len + 7ULL) / 8ULL);
      uint64_t group_offset = (uint64_t)batched_cot_offsets[i];
      io->recv_data(y.data(), sizeof(uint8_t) * ysize_per_ot * dim);
      for (int k = 0; k < dim; k++) {
        int ot_idx = (int)i * dim + k;
        uint64_t base = group_offset + (uint64_t)k * num_hashes;
        std::memcpy(pad.data(), batched_cot_recv_pad + base,
                    sizeof(block128) * num_hashes);
        block128 *y_ptr =
            (block128 *)(y.data() + (uint64_t)ysize_per_ot * k);
        if (b[ot_idx]) {
          for (int h = 0; h < num_hashes; h++)
            pad[h] = xorBlocks(pad[h], _mm_loadu_si128(y_ptr + h));
        }
        for (int h = 0; h < msgs_per_ot; h++) {
          int msg_idx = ot_idx * msgs_per_ot + h;
          data[msg_idx] =
              readFromPackedArr((uint8_t *)pad.data(), num_hashes,
                                h * lmsg_len, lmsg_len);
        }
      }
    }
    clear_batched_cot_active_cache();
  }

  void setup_send(block128 *in_k0 = nullptr, bool *in_s = nullptr) {
    setup = true;
    if (in_s != nullptr) {
      memcpy(k0, in_k0, lambda * sizeof(block128));
      memcpy(s, in_s, lambda);
      block_s = bool_to128(s);
    } else {
      prg.random_bool(s, lambda);
      base_ot->recv(k0, s, lambda);
      block_s = bool_to128(s);
    }
    for (int i = 0; i < lambda; ++i)
      G0[i].reseed(&k0[i]);
  }

  void setup_recv(block128 *in_k0 = nullptr, block128 *in_k1 = nullptr) {
    setup = true;
    if (in_k0 != nullptr) {
      memcpy(k0, in_k0, lambda * sizeof(block128));
      memcpy(k1, in_k1, lambda * sizeof(block128));
    } else {
      prg.random_block(k0, lambda);
      prg.random_block(k1, lambda);
      base_ot->send(k0, k1, lambda);
    }
    for (int i = 0; i < lambda; ++i) {
      G0[i].reseed(&k0[i]);
      G1[i].reseed(&k1[i]);
    }
  }

  int padded_length(int length) {
    return ((length + block_size - 1) / block_size) * block_size;
  }

  void send_pre(int length) {
    int old_block_size = this->block_size;
    this->block_size =
        std::min(old_block_size, int(ceil(length / 256.0)) * 256);
    length = padded_length(length);
    block128 q[block_size];
    qT = new block128[length];
    if (!setup)
      setup_send();

    for (int j = 0; j < length / block_size; ++j) {
      for (int i = 0; i < lambda; ++i) {
        G0[i].random_data(q + (i * block_size / 128), block_size / 8);
        io->recv_data(tmp, block_size / 8);
        if (s[i])
          xorBlocks_arr(q + (i * block_size / 128), q + (i * block_size / 128),
                        tmp, block_size / 128);
      }
      sse_trans((uint8_t *)(qT + j * block_size), (uint8_t *)q, 128,
                block_size);
    }
    this->block_size = old_block_size;
  }

  void recv_pre(bool *r, int length) {
    int old_block_size = this->block_size;
    this->block_size =
        std::min(old_block_size, int(ceil(length / 256.0)) * 256);
    int old_length = length;
    length = padded_length(length);
    block128 t[block_size];
    tT = new block128[length];

    if (not setup)
      setup_recv();

    bool *r2 = new bool[length];
    prg.random_bool(extended_r, block_size);
    memcpy(r2, r, old_length);
    memcpy(r2 + old_length, extended_r, length - old_length);

    block128 *block_r = new block128[length / 128];
    for (int i = 0; i < length / 128; ++i) {
      block_r[i] = bool_to128(r2 + i * 128);
    }

    for (int j = 0; j * block_size < length; ++j) {
      for (int i = 0; i < lambda; ++i) {
        G0[i].random_data(t + (i * block_size / 128), block_size / 8);
        G1[i].random_data(tmp, block_size / 8);
        xorBlocks_arr(tmp, t + (i * block_size / 128), tmp, block_size / 128);
        xorBlocks_arr(tmp, block_r + (j * block_size / 128), tmp,
                      block_size / 128);
        io->send_data(tmp, block_size / 8);
      }
      sse_trans((uint8_t *)(tT + j * block_size), (uint8_t *)t, 128,
                block_size);
    }

    delete[] block_r;
    delete[] r2;

    this->block_size = old_block_size;
  }

  /*********************************************************
   *         Online Offline GOT functions                  *
   ********************************************************/

  void preprocess() {
    switch (party) {
    case ALICE: {
      send_pre(counter);
      got_send_offline(counter);
      break;
    }
    case BOB: {
      prg.random_data(r_off, counter);
      uint8_t mask = N - 1; // N is a power of 2
      for (int i = 0; i < counter; i++) {
        r_off[i] &= mask;
      }
      recv_pre((bool *)r_off, counter);
      got_recv_offline(counter);
      break;
    }
    }
    counter = 0;
  }

  void got_send_offline(int length) {
    const int bsize = AES_BATCH_SIZE;
    block128 *pad = new block128[2 * bsize];
    for (int i = 0; i < length; i += bsize) {
      for (int j = i; j < i + bsize and j < length; ++j) {
        pad[2 * (j - i)] = qT[j];
        pad[2 * (j - i) + 1] = xorBlocks(qT[j], block_s);
      }
      crh.H<2 * bsize>(pad, pad);
      for (int j = i; j < i + bsize and j < length; ++j) {
        h64[0][j] = ((uint64_t)_mm_extract_epi64(pad[2 * (j - i)], 0));
        h[0][j] = ((uint8_t)_mm_extract_epi8(pad[2 * (j - i)], 0));
        h64[1][j] = ((uint64_t)_mm_extract_epi64(pad[2 * (j - i) + 1], 0));
        h[1][j] = ((uint8_t)_mm_extract_epi8(pad[2 * (j - i) + 1], 0));
      }
    }
    delete[] qT;
    delete[] pad;
  }

  void got_recv_offline(int length) {
    const int bsize = AES_BATCH_SIZE;
    block128 *pad = new block128[2 * bsize];
    for (int i = 0; i < length; i += bsize) {
      if (bsize <= length - i)
        crh.H<bsize>(pad, tT + i);
      else
        crh.Hn(pad, tT + i, length - i);
      for (int j = 0; j < bsize and j < length - i; ++j) {
        h64[0][i + j] = ((uint64_t)_mm_extract_epi64(pad[j], 0));
        h[0][i + j] = ((uint8_t)_mm_extract_epi8(pad[j], 0));
      }
    }
    delete[] tT;
    delete[] pad;
  }

  template <typename T> void got_send_online(T **data, int length) {
    const int bsize = AES_BATCH_SIZE / 2;
    int bits_in_sel_input = 1;
    uint32_t y_size =
        (uint32_t)ceil((2 * bsize * this->l) / ((float)sizeof(T) * 8));
    uint32_t a_size = (uint32_t)ceil((bsize * bits_in_sel_input) /
                                     ((float)sizeof(uint8_t) * 8));
    uint32_t corrected_bsize, corrected_y_size, corrected_a_size;
    ;
    T y[y_size];
    uint8_t a_packed[a_size];
    uint8_t a[length];
    T **maskeddata = new T *[bsize];
    for (int i = 0; i < bsize; i++) {
      maskeddata[i] = new T[2];
    }
    for (int ctr = 0; ctr < length; ctr += bsize) {
      corrected_bsize = std::min(bsize, length - ctr);
      corrected_y_size =
          (uint32_t)ceil((N * corrected_bsize * l) / ((float)sizeof(T) * 8));
      corrected_a_size = (uint32_t)ceil((corrected_bsize * bits_in_sel_input) /
                                        ((float)sizeof(uint8_t) * 8));
      // Receive correction of choice input
      io->recv_data(a_packed, sizeof(uint8_t) * corrected_a_size);
      unpack_a<uint8_t>(a, a_packed, corrected_bsize, bits_in_sel_input);

      for (uint32_t i = 0; i < corrected_bsize; i++) {
        for (int k = 0; k < 2; k++) {
          if (sizeof(T) == 8) {
            maskeddata[i][k] = (h64[k ^ a[i]][counter] ^ data[ctr + i][k]);
          } else if (sizeof(T) == 1) {
            maskeddata[i][k] = (h[k ^ a[i]][counter] ^ data[ctr + i][k]);
          } else {
            throw std::invalid_argument("Not implemented");
          }
        }
        counter++;
      }
      pack_messages<T>(y, maskeddata, corrected_y_size, corrected_bsize, l, 2);
      io->send_data(y, sizeof(T) * corrected_y_size);
    }
    for (int i = 0; i < bsize; i++) {
      delete[] maskeddata[i];
    }
    delete[] maskeddata;
  }

  template <typename T>
  void got_recv_online(T *data, const uint8_t *r, int length) {
    const int bsize = AES_BATCH_SIZE / 2;
    int bits_in_sel_input = 1;
    uint32_t res_size =
        (uint32_t)ceil((2 * bsize * this->l) / ((float)sizeof(T) * 8));
    uint32_t a_size = (uint32_t)ceil((bsize * bits_in_sel_input) /
                                     ((float)sizeof(uint8_t) * 8));
    uint32_t corrected_bsize, corrected_res_size, corrected_a_size;
    ;
    T res[res_size];
    uint8_t a_unpacked[length];
    uint8_t a[a_size];
    for (int ctr = 0; ctr < length; ctr += bsize) {
      corrected_bsize = std::min(bsize, length - ctr);
      corrected_res_size =
          (uint32_t)ceil((N * corrected_bsize * l) / ((float)sizeof(T) * 8));
      corrected_a_size = (uint32_t)ceil((corrected_bsize * bits_in_sel_input) /
                                        ((float)sizeof(uint8_t) * 8));

      int counter_memory = counter;
      // Send corrected choice inputs
      for (uint32_t i = 0; i < corrected_bsize; i++) {
        a_unpacked[i] = r_off[counter++] ^ r[ctr + i];
      }
      pack_a<uint8_t>(a, a_unpacked, corrected_a_size, corrected_bsize,
                      bits_in_sel_input);
      io->send_data(a, sizeof(uint8_t) * corrected_a_size);
      counter = counter_memory;
      // Receive OT messages
      io->recv_data(res, sizeof(T) * corrected_res_size);
      if (sizeof(T) == 8) {
        unpack_messages<uint64_t>((uint64_t *)data + ctr, r + ctr,
                                  (uint64_t *)res, h64[0], corrected_bsize, l,
                                  2, counter);
      } else if (sizeof(T) == 1) {
        unpack_messages<uint8_t>((uint8_t *)data + ctr, r + ctr, (uint8_t *)res,
                                 h[0], corrected_bsize, l, 2, counter);
      } else {
        throw std::invalid_argument("Not implemented");
      }
    }
  }

  /*********************************************************
   *                Normal GOT functions                  *
   ********************************************************/

  void got_send_post(const block128 *data0, const block128 *data1, int length) {
    const int bsize = AES_BATCH_SIZE / 2;
    block128 pad[2 * bsize];
    for (int i = 0; i < length; i += bsize) {
      for (int j = i; j < i + bsize and j < length; ++j) {
        pad[2 * (j - i)] = qT[j];
        pad[2 * (j - i) + 1] = xorBlocks(qT[j], block_s);
      }
      crh.H<2 * bsize>(pad, pad);
      for (int j = i; j < i + bsize and j < length; ++j) {
        pad[2 * (j - i)] = xorBlocks(pad[2 * (j - i)], data0[j]);
        pad[2 * (j - i) + 1] = xorBlocks(pad[2 * (j - i) + 1], data1[j]);
      }
      io->send_data(pad, 2 * sizeof(block128) * std::min(bsize, length - i));
    }
    delete[] qT;
  }

  void got_recv_post(block128 *data, const bool *r, int length) {
    const int bsize = AES_BATCH_SIZE;
    block128 res[2 * bsize];
    for (int i = 0; i < length; i += bsize) {
      io->recv_data(res, 2 * sizeof(block128) * std::min(bsize, length - i));
      if (bsize <= length - i)
        crh.H<bsize>(tT + i, tT + i);
      else
        crh.Hn(tT + i, tT + i, length - i);
      for (int j = 0; j < bsize and j < length - i; ++j) {
        data[i + j] = xorBlocks(res[2 * j + r[i + j]], tT[i + j]);
      }
    }
    delete[] tT;
  }

  template <typename T> void got_send_post(T **data, int length) {
    const int bsize = AES_BATCH_SIZE / 2;
    block128 pad[2 * bsize];
    uint32_t y_size =
        (uint32_t)ceil((2 * bsize * this->l) / ((float)sizeof(T) * 8));
    uint32_t corrected_y_size, corrected_bsize;
    T y[y_size];
    for (int i = 0; i < length; i += bsize) {
      for (int j = i; j < i + bsize and j < length; ++j) {
        pad[2 * (j - i)] = qT[j];
        pad[2 * (j - i) + 1] = xorBlocks(qT[j], block_s);
      }
      crh.H<2 * bsize>(pad, pad);
      corrected_y_size = (uint32_t)ceil(
          (2 * std::min(bsize, length - i) * this->l) / ((float)sizeof(T) * 8));
      corrected_bsize = std::min(bsize, length - i);
      if (sizeof(T) == 8) {
        pack_ot_messages<uint64_t>((uint64_t *)y, (uint64_t **)data + i, pad,
                                   corrected_y_size, corrected_bsize, this->l,
                                   2);
      } else if (sizeof(T) == 1) {
        pack_ot_messages<uint8_t>((uint8_t *)y, (uint8_t **)data + i, pad,
                                  corrected_y_size, corrected_bsize, this->l,
                                  2);
      } else {
        throw std::invalid_argument("Not implemented");
      }
      io->send_data(y, sizeof(T) * (corrected_y_size));
    }
    delete[] qT;
  }

  template <typename T>
  void got_recv_post(T *data, const uint8_t *r, int length) {
    const int bsize = AES_BATCH_SIZE;
    uint32_t recvd_size =
        (uint32_t)ceil((2 * bsize * this->l) / ((float)sizeof(T) * 8));
    uint32_t corrected_recvd_size, corrected_bsize;
    uint64_t recvd[recvd_size];

    for (int i = 0; i < length; i += bsize) {
      corrected_recvd_size = (uint32_t)ceil(
          (2 * std::min(bsize, length - i) * this->l) / ((float)sizeof(T) * 8));
      corrected_bsize = std::min(bsize, length - i);
      io->recv_data(recvd, sizeof(T) * (corrected_recvd_size));
      if (bsize <= length - i)
        crh.H<bsize>(tT + i, tT + i);
      else
        crh.Hn(tT + i, tT + i, length - i);
      if (sizeof(T) == 8) {
        unpack_ot_messages<uint64_t>((uint64_t *)data + i, r + i,
                                     (uint64_t *)recvd, tT + i, corrected_bsize,
                                     this->l, 2);
      } else if (sizeof(T) == 1) {
        unpack_ot_messages<uint8_t>((uint8_t *)data + i, r + i,
                                    (uint8_t *)recvd, tT + i, corrected_bsize,
                                    this->l, 2);
      } else {
        throw std::invalid_argument("Not implemented");
      }
    }
    delete[] tT;
  }

  // General OT sender with message length > 64
  // msgs_per_ot specifies the number of OTs with same choice bit (to be
  // batched)
  void send_batched_got(uint64_t *data, int num_ot, int l,
                        int msgs_per_ot = 1) {
    this->l = l;
    send_pre(num_ot);

    int dim = num_ot;
    uint64_t modulo_mask = (l == 64 ? -1 : ((1ULL << l) - 1));
    int max_num_hashes = ceil((l * msgs_per_ot) / 128.0);
    int max_pad_len = dim * max_num_hashes;
    block128 *pad = new block128[2 * max_pad_len];
    block128 *y0_per_ot = new block128[msgs_per_ot];
    block128 *y1_per_ot = new block128[msgs_per_ot];
    uint8_t *y0 =
        new uint8_t[dim * msgs_per_ot * (sizeof(uint64_t) / sizeof(uint8_t))];
    uint8_t *y1 =
        new uint8_t[dim * msgs_per_ot * (sizeof(uint64_t) / sizeof(uint8_t))];

    int num_hashes = ceil((l * msgs_per_ot) / 128.0);
    int bsize = std::min(int(ceil(AES_BATCH_SIZE / double(num_hashes))), dim) *
                num_hashes;
    for (int j = 0; j < dim; j += (bsize / num_hashes)) {
      for (int k = j; k < j + (bsize / num_hashes) and k < dim; k++) {
        int ot_idx = k;
        int pad1_offset = std::min(bsize / num_hashes, dim - j) * num_hashes;
        for (int h = 0; h < num_hashes; h++) {
          pad[(k - j) * num_hashes + h] = xorBlocks(qT[ot_idx], toBlock(h));
          pad[pad1_offset + (k - j) * num_hashes + h] =
              xorBlocks(pad[(k - j) * num_hashes + h], block_s);
        }
      }
      if (bsize <= (dim - j) * num_hashes)
        crh.Hn(pad, pad, 2 * bsize);
      else
        crh.Hn(pad, pad, 2 * (dim - j) * num_hashes);

      int lnum_ot = std::min(bsize / num_hashes, dim - j);
      int32_t ysize_per_ot = ceil(msgs_per_ot * l / (8.0));

      for (int k = j; k < j + (bsize / num_hashes) and k < dim; k++) {
        int ot_idx = k;
        int pad1_offset = std::min(bsize / num_hashes, dim - j) * num_hashes;
        block128 *pad0_ptr = pad + (k - j) * num_hashes;
        block128 *pad1_ptr = pad + pad1_offset + (k - j) * num_hashes;
        for (int h = 0; h < msgs_per_ot; h++) {
          int msg_idx = ot_idx * msgs_per_ot + h;
          writeToPackedArr((uint8_t *)y0_per_ot, ysize_per_ot, h * l, l,
                           data[msg_idx * 2]);
          writeToPackedArr((uint8_t *)y1_per_ot, ysize_per_ot, h * l, l,
                           data[msg_idx * 2 + 1]);
        }
        for (int h = 0; h < num_hashes; h++) {
          y0_per_ot[h] = xorBlocks(y0_per_ot[h], pad0_ptr[h]);
          y1_per_ot[h] = xorBlocks(y1_per_ot[h], pad1_ptr[h]);
        }
        memcpy(y0 + (ysize_per_ot * (k - j)), y0_per_ot, ysize_per_ot);
        memcpy(y1 + (ysize_per_ot * (k - j)), y1_per_ot, ysize_per_ot);
      }
      io->send_data(y0, sizeof(uint8_t) * ysize_per_ot * lnum_ot);
      io->send_data(y1, sizeof(uint8_t) * ysize_per_ot * lnum_ot);
    }
    delete[] pad;
    // delete[] unpacked_pad0;
    // delete[] unpacked_pad1;
    // delete[] corr_data;
    delete[] y0;
    delete[] y0_per_ot;
    delete[] y1;
    delete[] y1_per_ot;
    delete[] qT;

    /*
            const int bsize = AES_BATCH_SIZE/2;
            block128 pad[2*bsize];
            uint32_t y_size = (uint32_t)ceil((2*bsize*l)/(float(64)));
            uint32_t corrected_y_size, corrected_bsize;
            uint64_t y[y_size];
            for(int i = 0; i < num_ot*msgs_per_ot; i+=bsize) {
                    for(int j = i; j < i+bsize and j < num_ot*msgs_per_ot; ++j)
       { int ot_idx = j/msgs_per_ot; int hash_idx = j % msgs_per_ot;
                            pad[2*(j-i)] = xorBlocks(qT[ot_idx],
       toBlock(hash_idx)); pad[2*(j-i)+1] = xorBlocks(pad[2*(j-i)], block_s);
                    }
                    crh.H<2*bsize>(pad, pad);
                    corrected_y_size =
       ceil((2*std::min(bsize,num_ot*msgs_per_ot-i)*l)/(float(64)));
                    corrected_bsize = std::min(bsize, num_ot*msgs_per_ot-i);
        pack_ot_messages<uint64_t>(y, data+i, pad, corrected_y_size,
       corrected_bsize, l, 2); io->send_data(y,
       sizeof(uint64_t)*(corrected_y_size));
            }
            delete[] qT;
    */
  }

  // General OT receiver with message length > 64
  void recv_batched_got(uint64_t *data, const uint8_t *r, int num_ot, int l,
                        int msgs_per_ot = 1) {
    this->l = l;
    recv_pre((bool *)r, num_ot);

    int dim = num_ot;
    uint64_t modulo_mask = (l == 64 ? -1 : ((1ULL << l) - 1));

    int max_num_hashes = ceil((l * msgs_per_ot) / 128.0);
    int max_pad_len = dim * max_num_hashes;
    block128 *pad = new block128[max_pad_len];
    uint8_t *y0 =
        new uint8_t[dim * msgs_per_ot * (sizeof(uint64_t) / sizeof(uint8_t))];
    uint8_t *y1 =
        new uint8_t[dim * msgs_per_ot * (sizeof(uint64_t) / sizeof(uint8_t))];

    int num_hashes = ceil((l * msgs_per_ot) / 128.0);
    int bsize = std::min(int(ceil(AES_BATCH_SIZE / double(num_hashes))), dim) *
                num_hashes;
    for (int j = 0; j < dim; j += (bsize / num_hashes)) {
      int lnum_ot = std::min(bsize / num_hashes, dim - j);
      int32_t ysize_per_ot = ceil(msgs_per_ot * l / (8.0));

      io->recv_data(y0, sizeof(uint8_t) * ysize_per_ot * lnum_ot);
      io->recv_data(y1, sizeof(uint8_t) * ysize_per_ot * lnum_ot);
      for (int k = j; k < j + (bsize / num_hashes) and k < dim; k++) {
        int ot_idx = k;
        for (int h = 0; h < num_hashes; h++) {
          pad[(k - j) * num_hashes + h] = xorBlocks(tT[ot_idx], toBlock(h));
        }
      }
      if (bsize <= (dim - j) * num_hashes)
        crh.Hn(pad, pad, bsize);
      else
        crh.Hn(pad, pad, (dim - j) * num_hashes);
      for (int k = j; k < j + (bsize / num_hashes) and k < dim; k++) {
        int ot_idx = k;
        block128 *pad_ptr = pad + (k - j) * num_hashes;
        block128 *y0_ptr = (block128 *)(y0 + (ysize_per_ot * (k - j)));
        block128 *y1_ptr = (block128 *)(y1 + (ysize_per_ot * (k - j)));
        if (r[ot_idx]) {
          for (int h = 0; h < num_hashes; h++) {
            pad_ptr[h] = xorBlocks(pad_ptr[h], _mm_loadu_si128(y1_ptr + h));
          }
        } else {
          for (int h = 0; h < num_hashes; h++) {
            pad_ptr[h] = xorBlocks(pad_ptr[h], _mm_loadu_si128(y0_ptr + h));
          }
        }
        for (int h = 0; h < msgs_per_ot; h++) {
          int msg_idx = ot_idx * msgs_per_ot + h;
          int corr_idx = (k - j) * msgs_per_ot + h;
          data[msg_idx] =
              readFromPackedArr((uint8_t *)pad_ptr, num_hashes, h * l, l);
        }
      }
    }
    delete[] pad;
    delete[] y0;
    delete[] y1;
    delete[] tT;

    /*
            const int bsize = AES_BATCH_SIZE;
            uint32_t recvd_size = (uint32_t)ceil((2*bsize*l)/(float(64)));
            uint32_t corrected_recvd_size, corrected_bsize;
            uint64_t recvd[recvd_size];
    block128 pad[bsize];
    uint8_t* r_ext = new uint8_t[num_ot*msgs_per_ot];
    for (int i = 0; i < num_ot; i++) {
        memset(r_ext + i*msgs_per_ot, r[i], msgs_per_ot);
    }
            for(int i = 0; i < num_ot*msgs_per_ot; i+=bsize) {
                    corrected_recvd_size =
    ceil((2*std::min(bsize,num_ot*msgs_per_ot-i)*l)/(float(64)));
                    corrected_bsize = std::min(bsize, num_ot*msgs_per_ot-i);
                    io->recv_data(recvd,
    sizeof(uint64_t)*(corrected_recvd_size)); for(int j = i; j < i+bsize and j <
    num_ot*msgs_per_ot; ++j) { int ot_idx = j/msgs_per_ot; int hash_idx = j %
    msgs_per_ot; pad[j-i] = xorBlocks(tT[ot_idx], toBlock(hash_idx));
                    }
                    if (bsize <= num_ot*msgs_per_ot-i) crh.H<bsize>(pad, pad);
                    else crh.Hn(pad, pad, num_ot*msgs_per_ot-i);
        unpack_ot_messages<uint64_t>(data+i, r_ext+i, recvd, pad,
    corrected_bsize, l, 2);
            }
            delete[] tT;
    delete[] r_ext;
    */
  }

  /*********************************************************
   *                   COT functions                       *
   ********************************************************/

  void cot_send_post(uint64_t *data0, uint64_t *corr, int length) {
    uint64_t modulo_mask = (1ULL << this->l) - 1;
    if (this->l == 64)
      modulo_mask = -1;
    const int bsize = AES_BATCH_SIZE / 2;
    block128 pad[2 * bsize];
    uint32_t y_size = (uint32_t)ceil((bsize * this->l) / (float(64)));
    uint32_t corrected_y_size, corrected_bsize;
    uint64_t y[y_size];
    uint64_t corr_data[bsize];
    for (int i = 0; i < length; i += bsize) {
      for (int j = i; j < i + bsize and j < length; ++j) {
        pad[2 * (j - i)] = qT[j];
        pad[2 * (j - i) + 1] = xorBlocks(qT[j], block_s);
      }
      crh.H<2 * bsize>(pad, pad);
      for (int j = i; j < i + bsize and j < length; ++j) {
        data0[j] = _mm_extract_epi64(pad[2 * (j - i)], 0) & modulo_mask;
        corr_data[j - i] =
            (corr[j] + data0[j] + _mm_extract_epi64(pad[2 * (j - i) + 1], 0)) &
            modulo_mask;
      }
      corrected_y_size =
          (uint32_t)ceil((std::min(bsize, length - i) * this->l) /
                         ((float)sizeof(uint64_t) * 8));
      corrected_bsize = std::min(bsize, length - i);
      pack_cot_messages(y, corr_data, corrected_y_size, corrected_bsize,
                        this->l);
      io->send_data(y, sizeof(uint64_t) * (corrected_y_size));
    }
    delete[] qT;
  }

  void cot_recv_post(uint64_t *data, const bool *r, int length) {
    uint64_t modulo_mask = (1ULL << this->l) - 1;
    if (this->l == 64)
      modulo_mask = -1;
    const int bsize = AES_BATCH_SIZE;
    uint32_t recvd_size = (uint32_t)ceil((bsize * this->l) / (float(64)));
    uint32_t corrected_recvd_size, corrected_bsize;
    uint64_t corr_data[bsize];
    uint64_t recvd[recvd_size];

    for (int i = 0; i < length; i += bsize) {
      corrected_recvd_size =
          (uint32_t)ceil((std::min(bsize, length - i) * this->l) / (float(64)));
      corrected_bsize = std::min(bsize, length - i);
      io->recv_data(recvd, sizeof(uint64_t) * corrected_recvd_size);
      if (bsize <= length - i)
        crh.H<bsize>(tT + i, tT + i);
      else
        crh.Hn(tT + i, tT + i, length - i);
      unpack_cot_messages(corr_data, recvd, corrected_bsize, this->l);
      for (int j = i; j < i + bsize and j < length; ++j) {
        if (r[j])
          data[j] =
              (corr_data[j - i] - _mm_extract_epi64(tT[j], 0)) & modulo_mask;
        else
          data[j] = _mm_extract_epi64(tT[j], 0) & modulo_mask;
      }
    }
    delete[] tT;
  }

  void cot_send_online(uint64_t *data0, uint64_t *corr, int length) {
    uint64_t modulo_mask = (1ULL << this->l) - 1;
    if (this->l == 64)
      modulo_mask = -1;
    const int bsize = AES_BATCH_SIZE / 2;
    uint32_t y_size = (uint32_t)ceil((bsize * this->l) / (float(64)));
    uint32_t a_size = (uint32_t)ceil(bsize / 8.0);
    uint32_t corrected_y_size, corrected_a_size, corrected_bsize;
    uint64_t y[y_size];
    uint64_t corr_data[bsize];
    uint8_t a_packed[a_size];
    uint8_t a[bsize];
    for (int ctr = 0; ctr < length; ctr += bsize) {
      corrected_bsize = std::min(bsize, length - ctr);
      corrected_a_size = (uint32_t)ceil(corrected_bsize / 8.0);
      io->recv_data(a_packed, sizeof(uint8_t) * corrected_a_size);
      unpack_a<uint8_t>(a, a_packed, corrected_bsize, 1);
      for (uint32_t i = 0; i < corrected_bsize; i++) {
        uint8_t choice_fix = a[i] & 1;
        uint64_t pad0 = h64[choice_fix][counter] & modulo_mask;
        uint64_t pad1 = h64[choice_fix ^ 1][counter] & modulo_mask;
        data0[ctr + i] = pad0;
        corr_data[i] = (corr[ctr + i] + pad0 + pad1) & modulo_mask;
        counter++;
      }
      corrected_y_size =
          (uint32_t)ceil((corrected_bsize * this->l) /
                         ((float)sizeof(uint64_t) * 8));
      pack_cot_messages(y, corr_data, corrected_y_size, corrected_bsize,
                        this->l);
      io->send_data(y, sizeof(uint64_t) * corrected_y_size);
    }
  }

  void cot_recv_online(uint64_t *data, const bool *r, int length) {
    uint64_t modulo_mask = (1ULL << this->l) - 1;
    if (this->l == 64)
      modulo_mask = -1;
    const int bsize = AES_BATCH_SIZE;
    uint32_t recvd_size = (uint32_t)ceil((bsize * this->l) / (float(64)));
    uint32_t a_size = (uint32_t)ceil(bsize / 8.0);
    uint32_t corrected_recvd_size, corrected_a_size, corrected_bsize;
    uint64_t recvd[recvd_size];
    uint64_t corr_data[bsize];
    uint8_t a_packed[a_size];
    uint8_t a_unpacked[bsize];
    for (int ctr = 0; ctr < length; ctr += bsize) {
      corrected_bsize = std::min(bsize, length - ctr);
      corrected_a_size = (uint32_t)ceil(corrected_bsize / 8.0);
      int counter_memory = counter;
      for (uint32_t i = 0; i < corrected_bsize; i++) {
        a_unpacked[i] = (r_off[counter++] ^ (uint8_t)r[ctr + i]) & 1;
      }
      pack_a<uint8_t>(a_packed, a_unpacked, corrected_a_size,
                      corrected_bsize, 1);
      io->send_data(a_packed, sizeof(uint8_t) * corrected_a_size);
      counter = counter_memory;
      corrected_recvd_size =
          (uint32_t)ceil((corrected_bsize * this->l) / (float(64)));
      io->recv_data(recvd, sizeof(uint64_t) * corrected_recvd_size);
      unpack_cot_messages(corr_data, recvd, corrected_bsize, this->l);
      for (uint32_t i = 0; i < corrected_bsize; i++) {
        uint64_t pad = h64[0][counter] & modulo_mask;
        if (r[ctr + i])
          data[ctr + i] = (corr_data[i] - pad) & modulo_mask;
        else
          data[ctr + i] = pad;
        counter++;
      }
    }
  }

  // Batched COT sender with messages of different bitlengths
  // msgs_per_ot specifies the number of OTs with same choice bit (to be
  // batched)
  void send_batched_cot(uint64_t *data0, uint64_t *corr,
                        std::vector<int> msg_len, int num_ot,
                        int msgs_per_ot = 1) {
    if (consume_batched_cot_pregen(msg_len, num_ot, msgs_per_ot)) {
      int log_num_ot, log_msgs_per_ot, log_msg_len_first, log_msg_len_last;
      int log_dim;
      size_t log_msg_len_count;
      uint64_t log_total_hashes, log_cache_bytes;
      snapshot_batched_cot_shape(log_num_ot, log_msgs_per_ot,
                                 log_msg_len_count, log_msg_len_first,
                                 log_msg_len_last, log_dim, log_total_hashes,
                                 log_cache_bytes);
      auto online_start = std::chrono::high_resolution_clock::now();
      uint64_t comm0 = io->counter;
      uint64_t rounds0 = io->num_rounds;
      send_batched_cot_online_cached(data0, corr);
      auto online_end = std::chrono::high_resolution_clock::now();
      log_batched_cot_cached_online(
          "pregen", log_num_ot, log_msgs_per_ot, log_msg_len_count,
          log_msg_len_first, log_msg_len_last, log_dim, log_total_hashes,
          log_cache_bytes,
          std::chrono::duration<double>(online_end - online_start).count(),
          io->counter - comm0, io->num_rounds - rounds0);
      return;
    }
    if (prepare_batched_cot_cache(msg_len, num_ot, msgs_per_ot)) {
      int log_num_ot, log_msgs_per_ot, log_msg_len_first, log_msg_len_last;
      int log_dim;
      size_t log_msg_len_count;
      uint64_t log_total_hashes, log_cache_bytes;
      snapshot_batched_cot_shape(log_num_ot, log_msgs_per_ot,
                                 log_msg_len_count, log_msg_len_first,
                                 log_msg_len_last, log_dim, log_total_hashes,
                                 log_cache_bytes);
      auto online_start = std::chrono::high_resolution_clock::now();
      uint64_t comm0 = io->counter;
      uint64_t rounds0 = io->num_rounds;
      send_batched_cot_online_cached(data0, corr);
      auto online_end = std::chrono::high_resolution_clock::now();
      log_batched_cot_cached_online(
          "lazy", log_num_ot, log_msgs_per_ot, log_msg_len_count,
          log_msg_len_first, log_msg_len_last, log_dim, log_total_hashes,
          log_cache_bytes,
          std::chrono::duration<double>(online_end - online_start).count(),
          io->counter - comm0, io->num_rounds - rounds0);
      return;
    }

    send_pre(num_ot);

    int num_msg_len = msg_len.size();
    // The number of OTs of a particular message bitlength
    // Simplifying assumption: Each message bitlength has equal number of OTs
    int dim = num_ot / num_msg_len;
    uint64_t modulo_mask[num_msg_len];
    for (int bit_idx = 0; bit_idx < num_msg_len; bit_idx++) {
      modulo_mask[bit_idx] =
          (msg_len[bit_idx] == 64 ? -1 : ((1ULL << msg_len[bit_idx]) - 1));
    }
    int max_num_hashes = ceil((64 * msgs_per_ot) / 128.0);
    int max_pad_len = dim * max_num_hashes;
    block128 *pad = new block128[2 * max_pad_len];
    block128 *y_per_ot = new block128[msgs_per_ot];
    // uint64_t* unpacked_pad0 = new uint64_t[msgs_per_ot];
    // uint64_t* unpacked_pad1 = new uint64_t[msgs_per_ot];
    // uint64_t* corr_data = new uint64_t[dim*msgs_per_ot];
    uint8_t *y =
        new uint8_t[dim * msgs_per_ot * (sizeof(uint64_t) / sizeof(uint8_t))];
    for (int i = 0; i < num_ot / dim; i++) {
      int bit_idx = i;
      int lmsg_len = msg_len[bit_idx];
      uint64_t lmodulo_mask = modulo_mask[bit_idx];
      int num_hashes = ceil((lmsg_len * msgs_per_ot) / 128.0);
      int bsize =
          std::min(int(ceil(AES_BATCH_SIZE / double(num_hashes))), dim) *
          num_hashes;
      for (int j = 0; j < dim; j += (bsize / num_hashes)) {
        for (int k = j; k < j + (bsize / num_hashes) and k < dim; k++) {
          int ot_idx = i * dim + k;
          int pad1_offset = std::min(bsize / num_hashes, dim - j) * num_hashes;
          for (int h = 0; h < num_hashes; h++) {
            pad[(k - j) * num_hashes + h] = xorBlocks(qT[ot_idx], toBlock(h));
            pad[pad1_offset + (k - j) * num_hashes + h] =
                xorBlocks(pad[(k - j) * num_hashes + h], block_s);
          }
        }
        if (bsize <= (dim - j) * num_hashes)
          crh.Hn(pad, pad, 2 * bsize);
        else
          crh.Hn(pad, pad, 2 * (dim - j) * num_hashes);

        int lnum_ot = std::min(bsize / num_hashes, dim - j);
        int32_t ysize_per_ot = ceil(msgs_per_ot * lmsg_len / (8.0));

        for (int k = j; k < j + (bsize / num_hashes) and k < dim; k++) {
          int ot_idx = i * dim + k;
          int pad1_offset = std::min(bsize / num_hashes, dim - j) * num_hashes;
          block128 *pad0_ptr = pad + (k - j) * num_hashes;
          block128 *pad1_ptr = pad + pad1_offset + (k - j) * num_hashes;
          std::memset(y_per_ot, 0, sizeof(block128) * msgs_per_ot);
          for (int h = 0; h < msgs_per_ot; h++) {
            int msg_idx = ot_idx * msgs_per_ot + h;
            int32_t corr_idx = (k - j) * msgs_per_ot + h;
            uint64_t unpacked_pad0 = readFromPackedArr(
                (uint8_t *)pad0_ptr, num_hashes, h * lmsg_len, lmsg_len);
            // unpacked_pad1[h] = readFromPackedArr((uint8_t*)pad1_ptr,
            // num_hashes,
            //         h*msg_len[bit_idx], msg_len[bit_idx]);
            data0[msg_idx] = unpacked_pad0 & lmodulo_mask;
            uint64_t corr_data = (corr[msg_idx] + unpacked_pad0) & lmodulo_mask;
            writeToPackedArr((uint8_t *)y_per_ot, ysize_per_ot, h * lmsg_len,
                             lmsg_len, corr_data);
          }
          for (int h = 0; h < num_hashes; h++) {
            y_per_ot[h] = xorBlocks(y_per_ot[h], pad1_ptr[h]);
          }
          memcpy(y + (ysize_per_ot * (k - j)), y_per_ot, ysize_per_ot);
        }
        io->send_data(y, sizeof(uint8_t) * ysize_per_ot * lnum_ot);
      }
    }
    delete[] pad;
    // delete[] unpacked_pad0;
    // delete[] unpacked_pad1;
    // delete[] corr_data;
    delete[] y;
    delete[] y_per_ot;
    delete[] qT;
  }

  // Batched COT receiver with messages of different bitlengths
  // msgs_per_ot specifies the number of OTs with same choice bit (to be
  // batched)
  void recv_batched_cot(uint64_t *data, bool *b, std::vector<int> msg_len,
                        int num_ot, int msgs_per_ot = 1) {
    if (consume_batched_cot_pregen(msg_len, num_ot, msgs_per_ot)) {
      int log_num_ot, log_msgs_per_ot, log_msg_len_first, log_msg_len_last;
      int log_dim;
      size_t log_msg_len_count;
      uint64_t log_total_hashes, log_cache_bytes;
      snapshot_batched_cot_shape(log_num_ot, log_msgs_per_ot,
                                 log_msg_len_count, log_msg_len_first,
                                 log_msg_len_last, log_dim, log_total_hashes,
                                 log_cache_bytes);
      auto online_start = std::chrono::high_resolution_clock::now();
      uint64_t comm0 = io->counter;
      uint64_t rounds0 = io->num_rounds;
      recv_batched_cot_online_cached(data, b);
      auto online_end = std::chrono::high_resolution_clock::now();
      log_batched_cot_cached_online(
          "pregen", log_num_ot, log_msgs_per_ot, log_msg_len_count,
          log_msg_len_first, log_msg_len_last, log_dim, log_total_hashes,
          log_cache_bytes,
          std::chrono::duration<double>(online_end - online_start).count(),
          io->counter - comm0, io->num_rounds - rounds0);
      return;
    }
    if (prepare_batched_cot_cache(msg_len, num_ot, msgs_per_ot)) {
      int log_num_ot, log_msgs_per_ot, log_msg_len_first, log_msg_len_last;
      int log_dim;
      size_t log_msg_len_count;
      uint64_t log_total_hashes, log_cache_bytes;
      snapshot_batched_cot_shape(log_num_ot, log_msgs_per_ot,
                                 log_msg_len_count, log_msg_len_first,
                                 log_msg_len_last, log_dim, log_total_hashes,
                                 log_cache_bytes);
      auto online_start = std::chrono::high_resolution_clock::now();
      uint64_t comm0 = io->counter;
      uint64_t rounds0 = io->num_rounds;
      recv_batched_cot_online_cached(data, b);
      auto online_end = std::chrono::high_resolution_clock::now();
      log_batched_cot_cached_online(
          "lazy", log_num_ot, log_msgs_per_ot, log_msg_len_count,
          log_msg_len_first, log_msg_len_last, log_dim, log_total_hashes,
          log_cache_bytes,
          std::chrono::duration<double>(online_end - online_start).count(),
          io->counter - comm0, io->num_rounds - rounds0);
      return;
    }

    recv_pre(b, num_ot);

    int num_msg_len = msg_len.size();
    // The number of OTs of a particular message bitlength
    // Simplifying assumption: Each message bitlength has equal number of OTs
    int dim = num_ot / num_msg_len;
    uint64_t modulo_mask[num_msg_len];
    for (int bit_idx = 0; bit_idx < num_msg_len; bit_idx++) {
      modulo_mask[bit_idx] =
          (msg_len[bit_idx] == 64 ? -1 : ((1ULL << msg_len[bit_idx]) - 1));
    }
    int max_num_hashes = ceil((64 * msgs_per_ot) / 128.0);
    int max_pad_len = dim * max_num_hashes;
    block128 *pad = new block128[max_pad_len];
    // uint64_t* unpacked_pad = new uint64_t[msgs_per_ot];
    // uint64_t* corr_data = new uint64_t[dim*msgs_per_ot];
    uint8_t *y =
        new uint8_t[dim * msgs_per_ot * (sizeof(uint64_t) / sizeof(uint8_t))];
    for (int i = 0; i < num_ot / dim; i++) {
      int bit_idx = i;
      int lmsg_len = msg_len[bit_idx];
      int num_hashes = ceil((lmsg_len * msgs_per_ot) / 128.0);
      int bsize =
          std::min(int(ceil(AES_BATCH_SIZE / double(num_hashes))), dim) *
          num_hashes;
      for (int j = 0; j < dim; j += (bsize / num_hashes)) {
        int lnum_ot = std::min(bsize / num_hashes, dim - j);
        int32_t ysize_per_ot = ceil(msgs_per_ot * lmsg_len / (8.0));

        io->recv_data(y, sizeof(uint8_t) * ysize_per_ot * lnum_ot);
        for (int k = j; k < j + (bsize / num_hashes) and k < dim; k++) {
          int ot_idx = i * dim + k;
          for (int h = 0; h < num_hashes; h++) {
            pad[(k - j) * num_hashes + h] = xorBlocks(tT[ot_idx], toBlock(h));
          }
        }
        if (bsize <= (dim - j) * num_hashes)
          crh.Hn(pad, pad, bsize);
        else
          crh.Hn(pad, pad, (dim - j) * num_hashes);
        for (int k = j; k < j + (bsize / num_hashes) and k < dim; k++) {
          int ot_idx = i * dim + k;
          block128 *pad_ptr = pad + (k - j) * num_hashes;
          block128 *y_ptr = (block128 *)(y + (ysize_per_ot * (k - j)));
          if (b[ot_idx]) {
            for (int h = 0; h < num_hashes; h++) {
              pad_ptr[h] = xorBlocks(pad_ptr[h], _mm_loadu_si128(y_ptr + h));
            }
          }
          for (int h = 0; h < msgs_per_ot; h++) {
            int msg_idx = ot_idx * msgs_per_ot + h;
            int corr_idx = (k - j) * msgs_per_ot + h;
            uint64_t unpacked_pad = readFromPackedArr(
                (uint8_t *)pad_ptr, num_hashes, h * lmsg_len, lmsg_len);
            data[msg_idx] = unpacked_pad; // & modulo_mask[bit_idx];
          }
        }
      }
    }
    delete[] pad;
    // delete[] unpacked_pad;
    // delete[] corr_data;
    delete[] y;
    delete[] tT;
  }

  /*********************************************************
   *            Send/Recv wrapper functions                *
   ********************************************************/

  void send_impl(const block128 *data0, const block128 *data1, int length) {
    send_pre(length);
    got_send_post(data0, data1, length);
  }

  void recv_impl(block128 *data, const bool *b, int length) {
    recv_pre((bool *)b, length);
    got_recv_post(data, b, length);
  }

  void send_impl(uint64_t **data, int length, int l) {
    this->l = l;
    if (length <= precomp_batch_size) {
      if (length > (precomp_batch_size - counter)) {
        preprocess();
      }
      got_send_online<uint64_t>(data, length);
    } else {
      send_pre(length);
      got_send_post<uint64_t>(data, length);
    }
  }

  void recv_impl(uint64_t *data, uint8_t *b, int length, int l) {
    this->l = l;
    if (length <= precomp_batch_size) {
      if (length > (precomp_batch_size - counter)) {
        preprocess();
      }
      got_recv_online<uint64_t>(data, b, length);
    } else {
      recv_pre((bool *)b, length);
      got_recv_post<uint64_t>(data, b, length);
    }
  }

  void send_impl(uint8_t **data, int length, int l) {
    assert(l <= 8 && l >= 1);
    this->l = l;
    if (length <= precomp_batch_size) {
      if (length > (precomp_batch_size - counter)) {
        preprocess();
      }
      got_send_online<uint8_t>(data, length);
    } else {
      send_pre(length);
      got_send_post<uint8_t>(data, length);
    }
  }

  void recv_impl(uint8_t *data, uint8_t *b, int length, int l) {
    assert(l <= 8 && l >= 1);
    this->l = l;
    if (length <= precomp_batch_size) {
      if (length > (precomp_batch_size - counter)) {
        preprocess();
      }
      got_recv_online<uint8_t>(data, b, length);
    } else {
      recv_pre((bool *)b, length);
      got_recv_post<uint8_t>(data, b, length);
    }
  }

  void send_cot(uint64_t *data0, uint64_t *corr, int length, int l) {
    this->l = l;
    if (length <= precomp_batch_size) {
      if (length > (precomp_batch_size - counter)) {
        preprocess();
      }
      cot_send_online(data0, corr, length);
    } else {
      send_pre(length);
      cot_send_post(data0, corr, length);
    }
  }

  void recv_cot(uint64_t *data, bool *b, int length, int l) {
    this->l = l;
    if (length <= precomp_batch_size) {
      if (length > (precomp_batch_size - counter)) {
        preprocess();
      }
      cot_recv_online(data, b, length);
    } else {
      recv_pre(b, length);
      cot_recv_post(data, b, length);
    }
  }
};
} // namespace sci
#endif // SPLIT_OT_IKNP_H__
