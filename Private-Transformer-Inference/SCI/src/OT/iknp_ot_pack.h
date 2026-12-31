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

#ifndef OT_IKNP_PACK_H__
#define OT_IKNP_PACK_H__
#include "OT/emp-ot.h"
#include "utils/emp-tool.h"
#include "OT/split-kkot.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#define PRE_OT_DATA_REG_SEND_FILE_ALICE "./data/pre_ot_data_reg_send_alice"
#define PRE_OT_DATA_REG_SEND_FILE_BOB "./data/pre_ot_data_reg_send_bob"
#define PRE_OT_DATA_REG_RECV_FILE_ALICE "./data/pre_ot_data_reg_recv_alice"
#define PRE_OT_DATA_REG_RECV_FILE_BOB "./data/pre_ot_data_reg_recv_bob"

#define KKOT_TYPES 8

namespace sci {
namespace {
inline int blb_ot_env_int(const char *name, int fallback) {
  const char *env = std::getenv(name);
  if (env == nullptr || env[0] == '\0')
    return fallback;
  char *end = nullptr;
  long value = std::strtol(env, &end, 10);
  if (end == env)
    return fallback;
  return (int)value;
}

inline uint64_t blb_ot_env_u64(const char *name, uint64_t fallback) {
  const char *env = std::getenv(name);
  if (env == nullptr || env[0] == '\0')
    return fallback;
  char *end = nullptr;
  unsigned long long value = std::strtoull(env, &end, 10);
  if (end == env)
    return fallback;
  return (uint64_t)value;
}

inline int blb_ot_batch_for_name(const std::string &name, int fallback) {
  return blb_ot_env_int(name.c_str(), fallback);
}

inline std::string blb_ot_env_string(const char *name,
                                     const std::string &fallback = "") {
  const char *env = std::getenv(name);
  if (env == nullptr)
    return fallback;
  return std::string(env);
}

inline std::vector<std::string> blb_ot_split(const std::string &text,
                                             char sep) {
  std::vector<std::string> out;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, sep)) {
    if (!item.empty())
      out.push_back(item);
  }
  return out;
}

inline int &blb_batched_cot_pregen_pack_counter() {
  static int counter = 0;
  return counter;
}
} // namespace

class OTPack {
public:
  SplitKKOT<NetIO> *kkot[KKOT_TYPES];

  // iknp_straight and iknp_reversed: party
  // acts as sender in straight and receiver in reversed.
  // Needed for MUX calls.
  SplitIKNP<NetIO> *iknp_straight;
  SplitIKNP<NetIO> *iknp_reversed;

  IOPack *iopack;
  int party;
  bool do_setup = false;
  bool precomp_configured = false;

  OTPack(IOPack *iopack, int party, bool do_setup = true) {
    this->party = party;
    this->do_setup = do_setup;
    this->iopack = iopack;

    for (int i = 0; i < KKOT_TYPES; i++) {
      kkot[i] = new SplitKKOT<NetIO>(party, iopack->io, 1 << (i + 1));
    }

    iknp_straight = new SplitIKNP<NetIO>(party, iopack->io);
    iknp_reversed = new SplitIKNP<NetIO>(3 - party, iopack->io_rev);

    if (do_setup) {
      SetupBaseOTs();
    }
    configure_preprocessing_from_env(/*run_offline=*/do_setup);
  }

  ~OTPack() {
    for (int i = 0; i < KKOT_TYPES; i++)
      delete kkot[i];
    delete iknp_straight;
    delete iknp_reversed;
  }

  void SetupBaseOTs() {
    switch (party) {
    case 1:
      kkot[0]->setup_send();
      iknp_straight->setup_send();
      iknp_reversed->setup_recv();
      for (int i = 1; i < KKOT_TYPES; i++) {
        kkot[i]->setup_send();
      }
      break;
    case 2:
      kkot[0]->setup_recv();
      iknp_straight->setup_recv();
      iknp_reversed->setup_send();
      for (int i = 1; i < KKOT_TYPES; i++) {
        kkot[i]->setup_recv();
      }
      break;
    }
  }

  uint64_t estimate_iknp_bytes(int batch, int ot_party) const {
    if (batch <= 0)
      return 0;
    // ALICE stores two message pads; BOB stores one message pad plus choices.
    return (uint64_t)batch * (ot_party == ALICE ? 18ULL : 10ULL);
  }

  uint64_t estimate_kkot_bytes(int batch, int N, int ot_party) const {
    if (batch <= 0)
      return 0;
    return (uint64_t)batch * (ot_party == ALICE ? (uint64_t)N * 9ULL : 10ULL);
  }

  int guarded_batch(const char *label, int requested, uint64_t estimated,
                    uint64_t max_bytes) const {
    if (requested <= 0)
      return 0;
    if (max_bytes == std::numeric_limits<uint64_t>::max() ||
        estimated <= max_bytes)
      return requested;
    double ratio = (double)max_bytes / (double)estimated;
    int reduced = std::max(0, (int)(requested * ratio));
    std::cout << "[BLB OT PRECOMP CONFIG] label=" << label
              << " requested_batch=" << requested
              << " reduced_batch=" << reduced
              << " estimated_bytes=" << estimated
              << " max_bytes=" << max_bytes
              << " reason=memory_guard" << std::endl;
    return reduced;
  }

  void configure_preprocessing_from_env(bool run_offline = true) {
    if (precomp_configured)
      return;
    precomp_configured = true;

    int iknp_batch = blb_ot_env_int("BLB_OT_PRECOMP_IKNP_BATCH", 0);
    int iknp_rev_batch =
        blb_ot_env_int("BLB_OT_PRECOMP_IKNP_REV_BATCH", iknp_batch);
    int kkot_batch = blb_ot_env_int("BLB_OT_PRECOMP_KKOT_BATCH", 0);
    int kkot_max_n = blb_ot_env_int("BLB_OT_PRECOMP_KKOT_MAX_N", 16);
    int autorun = blb_ot_env_int("BLB_OT_PRECOMP_AUTORUN", 1);
    int batched_cot = blb_ot_env_int("BLB_OT_PRECOMP_BATCHED_COT", 0);
    uint64_t batched_cot_max_bytes = blb_ot_env_u64(
        "BLB_OT_PRECOMP_BATCHED_COT_MAX_BYTES", 256ULL * 1024ULL * 1024ULL);
    uint64_t batched_cot_max_total_bytes = blb_ot_env_u64(
        "BLB_OT_PRECOMP_BATCHED_COT_MAX_TOTAL_BYTES",
        512ULL * 1024ULL * 1024ULL);
    std::string batched_cot_plan =
        blb_ot_env_string("BLB_OT_PRECOMP_BATCHED_COT_PLAN", "");
    int batched_cot_plan_max_packs =
        blb_ot_env_int("BLB_OT_PRECOMP_BATCHED_COT_PLAN_MAX_PACKS", 1);
    uint64_t max_pack_bytes = blb_ot_env_u64(
        "BLB_OT_PRECOMP_MAX_BYTES_PER_OTPACK", 512ULL * 1024ULL * 1024ULL);
    uint64_t pack_limit =
        max_pack_bytes == 0 ? std::numeric_limits<uint64_t>::max()
                            : max_pack_bytes;

    iknp_batch = guarded_batch(
        "iknp_straight", iknp_batch,
        estimate_iknp_bytes(iknp_batch, iknp_straight->party), pack_limit);
    iknp_rev_batch = guarded_batch(
        "iknp_reversed", iknp_rev_batch,
        estimate_iknp_bytes(iknp_rev_batch, iknp_reversed->party),
        pack_limit);

    uint64_t precomp_bytes_used = 0;

    if (iknp_batch > 0) {
      iknp_straight->set_precomp_batch_size(iknp_batch);
      precomp_bytes_used += estimate_iknp_bytes(iknp_batch, iknp_straight->party);
    }
    if (iknp_rev_batch > 0) {
      iknp_reversed->set_precomp_batch_size(iknp_rev_batch);
      precomp_bytes_used +=
          estimate_iknp_bytes(iknp_rev_batch, iknp_reversed->party);
    }
    iknp_straight->set_batched_cot_precomp(
        batched_cot, batched_cot_max_bytes, batched_cot_max_total_bytes);
    iknp_reversed->set_batched_cot_precomp(
        batched_cot, batched_cot_max_bytes, batched_cot_max_total_bytes);

    for (int i = 0; i < KKOT_TYPES; i++) {
      int N = 1 << (i + 1);
      int batch = kkot_batch;
      std::string env_name =
          "BLB_OT_PRECOMP_KKOT_N" + std::to_string(N) + "_BATCH";
      batch = blb_ot_batch_for_name(env_name, batch);
      if (N > kkot_max_n)
        batch = 0;
      uint64_t remaining_budget =
          precomp_bytes_used >= pack_limit ? 0 : pack_limit - precomp_bytes_used;
      batch = guarded_batch(
          ("kkot_N" + std::to_string(N)).c_str(), batch,
          estimate_kkot_bytes(batch, N, kkot[i]->party),
          remaining_budget);
      if (batch > 0) {
        kkot[i]->set_precomp_batch_size(batch);
        precomp_bytes_used += estimate_kkot_bytes(batch, N, kkot[i]->party);
      }
    }

    std::cout << "[BLB OT PRECOMP CONFIG] party=" << party
              << " iknp_straight_batch=" << iknp_batch
              << " iknp_reversed_batch=" << iknp_rev_batch
              << " kkot_default_batch=" << kkot_batch
              << " kkot_max_n=" << kkot_max_n
              << " batched_cot=" << batched_cot
              << " batched_cot_max_bytes=" << batched_cot_max_bytes
              << " batched_cot_max_total_bytes="
              << batched_cot_max_total_bytes
              << " batched_cot_plan="
              << (batched_cot_plan.empty() ? "<empty>" : batched_cot_plan)
              << " batched_cot_plan_max_packs="
              << batched_cot_plan_max_packs
              << " autorun=" << (autorun && run_offline ? 1 : 0)
              << " max_bytes_per_otpack=" << max_pack_bytes
              << " estimated_bytes_per_otpack=" << precomp_bytes_used
              << std::endl;

    if (autorun && run_offline) {
      preprocess_all_configured();
      if (batched_cot && !batched_cot_plan.empty()) {
        int &pack_counter = blb_batched_cot_pregen_pack_counter();
        if (batched_cot_plan_max_packs <= 0 ||
            pack_counter < batched_cot_plan_max_packs) {
          pack_counter++;
          preprocess_batched_cot_plan(batched_cot_plan);
        } else {
          std::cout << "[BLB OT BATCHED PREGEN SKIP] party=" << party
                    << " reason=max_packs pack_index=" << pack_counter
                    << " max_packs=" << batched_cot_plan_max_packs
                    << std::endl;
        }
      }
    }
  }

  std::vector<int> parse_batched_cot_msg_lens(const std::string &spec) const {
    std::vector<int> lens;
    if (spec.find(',') != std::string::npos) {
      for (const auto &tok : blb_ot_split(spec, ',')) {
        int value = std::max(0, std::atoi(tok.c_str()));
        if (value > 0)
          lens.push_back(value);
      }
      return lens;
    }
    size_t dash = spec.find('-');
    if (dash != std::string::npos) {
      int start = std::atoi(spec.substr(0, dash).c_str());
      int end = std::atoi(spec.substr(dash + 1).c_str());
      if (start >= end) {
        for (int v = start; v >= end; v--)
          if (v > 0)
            lens.push_back(v);
      } else {
        for (int v = start; v <= end; v++)
          if (v > 0)
            lens.push_back(v);
      }
      return lens;
    }
    int bw = std::atoi(spec.c_str());
    for (int v = bw; v >= 1; v--)
      lens.push_back(v);
    return lens;
  }

  void preprocess_batched_cot_entry(const std::string &entry) {
    // Format:
    //   target:num_ot:msgs_per_ot:msg_len_spec:repeats
    // target is one of all, straight, reversed.
    // msg_len_spec can be "30" (meaning 30..1), "30-1", or CSV.
    std::vector<std::string> parts = blb_ot_split(entry, ':');
    if (parts.size() < 5) {
      std::cout << "[BLB OT BATCHED PREGEN SKIP] party=" << party
                << " entry=" << entry
                << " reason=bad_plan_entry" << std::endl;
      return;
    }
    std::string target = parts[0];
    int num_ot = std::atoi(parts[1].c_str());
    int msgs_per_ot = std::atoi(parts[2].c_str());
    std::vector<int> msg_len = parse_batched_cot_msg_lens(parts[3]);
    int repeats = std::atoi(parts[4].c_str());
    if (num_ot <= 0 || msgs_per_ot <= 0 || msg_len.empty() || repeats <= 0) {
      std::cout << "[BLB OT BATCHED PREGEN SKIP] party=" << party
                << " entry=" << entry
                << " reason=bad_plan_values" << std::endl;
      return;
    }
    if (num_ot % (int)msg_len.size() != 0) {
      std::cout << "[BLB OT BATCHED PREGEN SKIP] party=" << party
                << " entry=" << entry
                << " reason=num_ot_not_divisible_by_msg_len_count"
                << std::endl;
      return;
    }
    int loaded_straight = 0;
    int loaded_reversed = 0;
    int existing_straight = iknp_straight->count_batched_cot_pregen_matches(
        msg_len, num_ot, msgs_per_ot);
    int existing_reversed = iknp_reversed->count_batched_cot_pregen_matches(
        msg_len, num_ot, msgs_per_ot);
    int need_straight =
        (target == "all" || target == "straight")
            ? std::max(0, repeats - existing_straight)
            : 0;
    int need_reversed =
        (target == "all" || target == "reversed")
            ? std::max(0, repeats - existing_reversed)
            : 0;
    if (target == "all" || target == "straight") {
      loaded_straight = iknp_straight->preload_batched_cot_cache(
          msg_len, num_ot, msgs_per_ot, need_straight);
    }
    if (target == "all" || target == "reversed") {
      loaded_reversed = iknp_reversed->preload_batched_cot_cache(
          msg_len, num_ot, msgs_per_ot, need_reversed);
    }
    std::cout << "[BLB OT BATCHED PREGEN PLAN] party=" << party
              << " target=" << target
              << " num_ot=" << num_ot
              << " msgs_per_ot=" << msgs_per_ot
              << " msg_len_count=" << msg_len.size()
              << " repeats=" << repeats
              << " existing_straight=" << existing_straight
              << " existing_reversed=" << existing_reversed
              << " need_straight=" << need_straight
              << " need_reversed=" << need_reversed
              << " loaded_straight=" << loaded_straight
              << " loaded_reversed=" << loaded_reversed
              << std::endl;
  }

  void preprocess_batched_cot_plan(const std::string &plan) {
    auto total_start = std::chrono::high_resolution_clock::now();
    uint64_t comm0 = iopack->get_comm();
    uint64_t rounds0 = iopack->get_rounds();
    for (const auto &entry : blb_ot_split(plan, ';'))
      preprocess_batched_cot_entry(entry);
    auto total_end = std::chrono::high_resolution_clock::now();
    double seconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(total_end -
                                                             total_start)
            .count() /
        1e9;
    std::cout << "[BLB OT BATCHED PREGEN TOTAL] party=" << party
              << " seconds=" << seconds
              << " comm_bytes=" << (iopack->get_comm() - comm0)
              << " rounds=" << (iopack->get_rounds() - rounds0)
              << std::endl;
  }

  void preprocess_one_iknp(const char *label, SplitIKNP<NetIO> *ot) {
    if (ot->precomp_batch_size <= 0)
      return;
    auto start = std::chrono::high_resolution_clock::now();
    uint64_t comm0 = iopack->get_comm();
    uint64_t rounds0 = iopack->get_rounds();
    ot->counter = ot->precomp_batch_size;
    ot->preprocess();
    auto end = std::chrono::high_resolution_clock::now();
    double seconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count() /
        1e9;
    std::cout << "[BLB OT OFFLINE] party=" << party
              << " label=" << label
              << " batch=" << ot->precomp_batch_size
              << " seconds=" << seconds
              << " comm_bytes=" << (iopack->get_comm() - comm0)
              << " rounds=" << (iopack->get_rounds() - rounds0) << std::endl;
  }

  void preprocess_one_kkot(const char *label, SplitKKOT<NetIO> *ot) {
    if (ot->precomp_batch_size <= 0)
      return;
    auto start = std::chrono::high_resolution_clock::now();
    uint64_t comm0 = iopack->get_comm();
    uint64_t rounds0 = iopack->get_rounds();
    ot->counter = ot->precomp_batch_size;
    ot->preprocess();
    auto end = std::chrono::high_resolution_clock::now();
    double seconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count() /
        1e9;
    std::cout << "[BLB OT OFFLINE] party=" << party
              << " label=" << label
              << " batch=" << ot->precomp_batch_size
              << " seconds=" << seconds
              << " comm_bytes=" << (iopack->get_comm() - comm0)
              << " rounds=" << (iopack->get_rounds() - rounds0) << std::endl;
  }

  void preprocess_all_configured() {
    auto total_start = std::chrono::high_resolution_clock::now();
    uint64_t comm0 = iopack->get_comm();
    uint64_t rounds0 = iopack->get_rounds();
    preprocess_one_iknp("iknp_straight", iknp_straight);
    preprocess_one_iknp("iknp_reversed", iknp_reversed);
    for (int i = 0; i < KKOT_TYPES; i++) {
      std::string label = "kkot_N" + std::to_string(1 << (i + 1));
      preprocess_one_kkot(label.c_str(), kkot[i]);
    }
    auto total_end = std::chrono::high_resolution_clock::now();
    double seconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(total_end -
                                                             total_start)
            .count() /
        1e9;
    std::cout << "[BLB OT OFFLINE TOTAL] party=" << party
              << " seconds=" << seconds
              << " comm_bytes=" << (iopack->get_comm() - comm0)
              << " rounds=" << (iopack->get_rounds() - rounds0) << std::endl;
  }


  /*
   * DISCLAIMER:
   * OTPack copy method avoids computing setup keys for each OT instance by
   * reusing the keys generated (through base OTs) for another OT instance.
   * Ideally, the PRGs within OT instances, using the same keys, should use
   * mutually exclusive counters for security. However, the current
   * implementation does not support this.
   */

  void copy(OTPack *copy_from) {
    assert(this->do_setup == false && copy_from->do_setup == true);
    SplitKKOT<NetIO> *kkot_base = copy_from->kkot[0];
    SplitIKNP<NetIO> *iknp_s_base = copy_from->iknp_straight;
    SplitIKNP<NetIO> *iknp_r_base = copy_from->iknp_reversed;

    switch (this->party) {
    case 1:
      for (int i = 0; i < KKOT_TYPES; i++) {
        this->kkot[i]->setup_send(kkot_base->k0, kkot_base->s);
      }
      this->iknp_straight->setup_send(iknp_s_base->k0, iknp_s_base->s);
      this->iknp_reversed->setup_recv(iknp_r_base->k0, iknp_r_base->k1);
      break;
    case 2:
      for (int i = 0; i < KKOT_TYPES; i++) {
        this->kkot[i]->setup_recv(kkot_base->k0, kkot_base->k1);
      }
      this->iknp_straight->setup_recv(iknp_s_base->k0, iknp_s_base->k1);
      this->iknp_reversed->setup_send(iknp_r_base->k0, iknp_r_base->s);
      break;
    }
    this->do_setup = true;
    configure_preprocessing_from_env(/*run_offline=*/true);
    return;
  }
};
} // namespace sci
#endif OT_IKNP_PACK_H__
