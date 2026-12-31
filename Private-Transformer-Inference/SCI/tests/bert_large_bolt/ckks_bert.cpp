/*
Authors: Deevashwer Rathee
Copyright:
Copyright (c) 2021 Microsoft Research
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
// #include "FloatingPoint/fp-math.h"
// #include "FloatingPoint/fixed-point.h"
// #include "BuildingBlocks/aux-protocols.h"
// #include "NonLinear/argmax.h"
#include <fstream>
#include <iostream>
#include <thread>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <sstream>
#include <vector>
#include "ckks_bert.h"
#include "ckks_bert_basic.cpp"

using namespace sci;
using namespace std;
using namespace seal;

#define MAX_THREADS 1
// #define SCI_HE

static inline bool blb_opt_he12_enabled_local() {
    const char *env = std::getenv("BLB_OPT_HE12");
    if (env && env[0] && env[0] != '0') return true;
    env = std::getenv("BLB_OPT_HE_BLOCK12");
    return env && env[0] && env[0] != '0';
}

static inline bool blb_block1_chain40_enabled_local() {
    const char *env = std::getenv("BLB_OPT_HE_BLOCK1_CHAIN40");
    if (env && env[0] && env[0] != '0') return true;
    env = std::getenv("BLB_BLOCK1_CHAIN40");
    return env && env[0] && env[0] != '0';
}

static inline bool blb_block2_strict_graph_enabled_local() {
    const char *env = std::getenv("BLB_BLOCK2_STRICT_GRAPH");
    if (env && env[0]) return env[0] != '0';
    return blb_opt_he12_enabled_local();
}

static inline bool blb_block5_strict_graph_enabled_local() {
    const char *env = std::getenv("BLB_BLOCK5_STRICT_GRAPH");
    if (env && env[0]) return env[0] != '0';
    env = std::getenv("BLB_OPT_HE_BLOCK5");
    return env && env[0] && env[0] != '0';
}

template <typename T>
static inline long long blb_counter_delta_or_neg1(T after, T before) {
    return after >= before ? (long long)(after - before) : -1LL;
}

static inline int blb_scale_log2_round(const seal::Ciphertext &ct) {
    return (int)std::llround(std::log2(ct.scale()));
}

static inline std::string blb_trim_ascii(std::string s) {
    auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

static inline bool blb_parse_int_token(const std::string &s, int &out) {
    if (s.empty()) return false;
    char *end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str() || (end && *end != '\0')) return false;
    out = (int)v;
    return true;
}

static inline int blb_env_int_for_layer(const char *name, int layer_id,
                                        int fallback) {
    const char *env = std::getenv(name);
    if (!env || !env[0]) return fallback;
    std::stringstream ss(env);
    std::string token;
    int index = 0;
    while (std::getline(ss, token, ',')) {
        token = blb_trim_ascii(token);
        if (token.empty()) {
            index++;
            continue;
        }
        const std::size_t colon = token.find(':');
        if (colon == std::string::npos) {
            int value = fallback;
            if (index == layer_id && blb_parse_int_token(token, value))
                return value;
            index++;
            continue;
        }

        const std::string lhs = blb_trim_ascii(token.substr(0, colon));
        const std::string rhs = blb_trim_ascii(token.substr(colon + 1));
        int value = fallback;
        if (!blb_parse_int_token(rhs, value)) {
            index++;
            continue;
        }
        const std::size_t dash = lhs.find('-');
        if (dash == std::string::npos) {
            int only = -1;
            if (blb_parse_int_token(lhs, only) && layer_id == only)
                return value;
        } else {
            const std::string start_s = blb_trim_ascii(lhs.substr(0, dash));
            const std::string end_s = blb_trim_ascii(lhs.substr(dash + 1));
            int start = 0;
            int end = INT_MAX;
            if ((start_s.empty() || blb_parse_int_token(start_s, start)) &&
                (end_s.empty() || blb_parse_int_token(end_s, end)) &&
                layer_id >= start && layer_id <= end) {
                return value;
            }
        }
        index++;
    }
    return fallback;
}

static inline int blb_next_rescale_drop_bits(HE_CKKS *he,
                                             const seal::parms_id_type &pid) {
    auto ctx = he->context->get_context_data(pid);
    if (!ctx) return 0;
    const auto &mods = ctx->parms().coeff_modulus();
    if (mods.empty()) return 0;
    return mods.back().bit_count();
}

static inline std::string blb_pid_modulus_bits(HE_CKKS *he,
                                               const seal::parms_id_type &pid) {
    auto ctx = he->context->get_context_data(pid);
    if (!ctx) return "missing-context";
    const auto &mods = ctx->parms().coeff_modulus();
    std::ostringstream oss;
    oss << "chain_index=" << ctx->chain_index()
        << " total_bits=" << ctx->total_coeff_modulus_bit_count()
        << " coeff_bits=[";
    for (std::size_t i = 0; i < mods.size(); ++i) {
        if (i) oss << ",";
        oss << mods[i].bit_count();
    }
    oss << "] next_drop=" << (mods.empty() ? 0 : mods.back().bit_count());
    return oss.str();
}

static inline void blb_mod_switch_to_single_prime_for_ckks2mpc(
    HE_CKKS *he, seal::Ciphertext &ct, const std::string &tag,
    bool verbose = false) {
    int before_scale = blb_scale_log2_round(ct);
    std::string before_bits =
        verbose ? blb_pid_modulus_bits(he, ct.parms_id()) : std::string();
    int switches = 0;
    while (ct.coeff_modulus_size() > 1) {
        auto ctx = he->context->get_context_data(ct.parms_id());
        if (!ctx || !ctx->next_context_data()) break;
        he->evaluator->mod_switch_to_next_inplace(ct);
        ct.scale() = std::pow(2.0, before_scale);
        switches++;
    }
    if (verbose) {
        cout << "[BLB CKKS2MPC single-prime] " << tag
             << " switches=" << switches
             << " scale=2^" << before_scale
             << " before{" << before_bits << "}"
             << " after{" << blb_pid_modulus_bits(he, ct.parms_id())
             << "}" << endl;
    }
}

static inline void blb_rescale_to_single_prime_for_ckks2mpc(
    HE_CKKS *he, seal::Ciphertext &ct, int target_scale_log,
    const std::string &tag, bool verbose = false) {
    int steps = 0;
    const std::string before_bits =
        verbose ? blb_pid_modulus_bits(he, ct.parms_id()) : std::string();
    const int before_scale = blb_scale_log2_round(ct);
    while (ct.coeff_modulus_size() > 1) {
        auto ctx = he->context->get_context_data(ct.parms_id());
        if (!ctx || !ctx->next_context_data()) break;
        const int current_scale = blb_scale_log2_round(ct);
        const int drop_bits = blb_next_rescale_drop_bits(he, ct.parms_id());
        const int lift_log = target_scale_log + drop_bits - current_scale;
        if (lift_log < 0 || lift_log > 90) {
            cout << "[BLB CKKS2MPC single-prime rescale] " << tag
                 << " cannot lift current=2^" << current_scale
                 << " target=2^" << target_scale_log
                 << " drop_bits=" << drop_bits
                 << " lift=2^" << lift_log << endl;
            break;
        }
        vector<double> ones(he->num_slots, 1.0);
        Plaintext one_pt;
        #pragma omp critical(blb_ckks_encode_plain_safe)
        {
            he->encoder->encode(ones, ct.parms_id(),
                                std::ldexp(1.0, lift_log), one_pt);
        }
        he->evaluator->multiply_plain_inplace(ct, one_pt);
        he->evaluator->rescale_to_next_inplace(ct);
        ct.scale() = std::ldexp(1.0, target_scale_log);
        steps++;
        if (verbose) {
            cout << "[BLB CKKS2MPC single-prime rescale] " << tag
                 << " step=" << steps
                 << " current=2^" << current_scale
                 << " lift=2^" << lift_log
                 << " drop_bits=" << drop_bits
                 << " -> target=2^" << target_scale_log
                 << " level=" << ct.coeff_modulus_size() << endl;
        }
    }
    if (verbose) {
        cout << "[BLB CKKS2MPC single-prime rescale] " << tag
             << " steps=" << steps
             << " scale=2^" << blb_scale_log2_round(ct)
             << " before_scale=2^" << before_scale
             << " before{" << before_bits << "}"
             << " after{" << blb_pid_modulus_bits(he, ct.parms_id())
             << "}" << endl;
    }
}

static inline bool blb_env_enabled(const char *name, bool fallback) {
    const char *env = std::getenv(name);
    if (!(env && env[0])) return fallback;
    return env[0] != '0';
}

static inline void blb_encode_plain_safe(
    HE_CKKS *he, const std::vector<double> &values,
    const seal::parms_id_type &parms_id, double scale,
    seal::Plaintext &pt) {
    #pragma omp critical(blb_ckks_encode_plain_safe)
    {
        he->encoder->encode(values, parms_id, scale, pt);
    }
}

static int blb_predict_block4_attention_scale_log(int he_scale,
                                                  bool strict_graph,
                                                  bool fused_stage) {
    const bool accurate_inner_masks =
        blb_env_enabled("BLB_BLOCK4_INNER_MASK_RESCALE",
                        !strict_graph);
    const int softmax_in_log =
        blb_env_int("BLB_BLOCK4_SOFTMAX_IN_SCALE",
                    fused_stage ? 21
                                : (strict_graph ? 35
                                                : (accurate_inner_masks ? 43 : 26)));
    const int softmax_source_mask_log =
        blb_env_int("BLB_BLOCK4_SOFTMAX_SOURCE_MASK_SCALE",
                    fused_stage ? 13 : (strict_graph ? 14 : 0));
    const int after_mask_log =
        blb_env_int("BLB_BLOCK4_AFTER_MASK_SCALE",
                    fused_stage ? 34
                                 : (strict_graph ? softmax_in_log + softmax_source_mask_log
                                                 : 26));
    const int v_direct_log =
        blb_env_int("BLB_BLOCK4_V_DIRECT_SCALE",
                    fused_stage ? 19
                                : (strict_graph
                                       ? 35
                                       : (accurate_inner_masks ? softmax_in_log
                                                               : after_mask_log)));
    const int v_source_mask_log =
        blb_env_int("BLB_BLOCK4_V_SOURCE_MASK_SCALE",
                    fused_stage ? 13 : (strict_graph ? 15 : 0));
    const int v_after_mask_log =
        blb_env_int("BLB_BLOCK4_V_AFTER_MASK_SCALE",
                    fused_stage ? 32
                                 : (strict_graph ? v_direct_log + v_source_mask_log
                                                 : v_direct_log));
    const bool valid_lane_mask_default =
        ((PACKING_NUM == 12) ? 16 : PACKING_NUM) > PACKING_NUM;
    const bool clean_softmax_lanes =
        blb_env_enabled("BLB_BLOCK4_SOFTMAX_VALID_LANE_MASK",
                        valid_lane_mask_default);
    const bool clean_v_lanes =
        blb_env_enabled("BLB_BLOCK4_V_VALID_LANE_MASK",
                        valid_lane_mask_default);
    const bool valid_lane_mask_no_rescale =
        blb_env_enabled("BLB_BLOCK4_VALID_LANE_MASK_NORESCALE", true) ||
        accurate_inner_masks;
    const bool merge_valid_lanes_into_graph_source_masks =
        strict_graph && (clean_softmax_lanes || clean_v_lanes);
    const int valid_lane_mask_extra_log =
        blb_env_int("BLB_BLOCK4_VALID_LANE_MASK_EXTRA_SCALE",
                    valid_lane_mask_default ? 0 : 20);
    const int softmax_operand_log =
        after_mask_log
        + ((clean_softmax_lanes && !merge_valid_lanes_into_graph_source_masks &&
            valid_lane_mask_no_rescale)
           ? valid_lane_mask_extra_log : 0);
    const int v_operand_base_log = v_after_mask_log;
    const int v_operand_log =
        v_operand_base_log
        + ((clean_v_lanes && !merge_valid_lanes_into_graph_source_masks &&
            valid_lane_mask_no_rescale)
           ? valid_lane_mask_extra_log : 0);
    const int product_log = softmax_operand_log + v_operand_log;
    const int final_out_log =
        blb_env_int("BLB_BLOCK4_FINAL_OUT_SCALE",
                    fused_stage ? 80 : (strict_graph ? 31 : 35));
    const int product_rescale_drop_log =
        blb_env_int("BLB_BLOCK4_PRODUCT_RESCALE_DROP", 60);
    const bool product_rescale_before_reduction =
        blb_env_enabled("BLB_BLOCK4_PRODUCT_RESCALE_BEFORE_REDUCTION",
                        fused_stage ? false : strict_graph);
    const int placement_mask_log =
        product_rescale_before_reduction
            ? blb_env_int("BLB_BLOCK4_PLACEMENT_MASK_SCALE",
                          fused_stage ? 14 : (strict_graph ? 14 : 60))
            : blb_env_int("BLB_BLOCK4_FINAL_MASK_SCALE",
                          fused_stage ? 14
                                      : (product_rescale_drop_log + final_out_log
                                         - product_log));
    const bool final_placement_no_rescale =
        product_rescale_before_reduction &&
        blb_env_enabled("BLB_BLOCK4_FINAL_PLACEMENT_NO_RESCALE",
                        strict_graph);

    int sv_log = final_out_log;
    if (product_rescale_before_reduction && final_placement_no_rescale) {
        sv_log = final_out_log + placement_mask_log;
    }

    const bool direct_diag_reorder =
        blb_env_enabled("BLB_BLOCK4_DIRECT_DIAG_REORDER", false);
    int wo_input_log = sv_log;
    if (direct_diag_reorder) {
        wo_input_log += blb_env_int(
            "BLB_BLOCK4_DIRECT_REORDER_MASK_EXTRA_SCALE",
            strict_graph ? 0 : 8);
    } else if (blb_env_enabled("BLB_BLOCK4_DIAG_TO_COL_REORDER", true)) {
        const bool diag_reorder_rescale =
            blb_env_enabled("BLB_BLOCK4_DIAG_REORDER_RESCALE", false);
        const bool diag_reorder_rescale_after_accum =
            !diag_reorder_rescale &&
            blb_env_enabled("BLB_BLOCK4_DIAG_REORDER_RESCALE_AFTER_ACCUM",
                            !strict_graph);
        if (!(diag_reorder_rescale || diag_reorder_rescale_after_accum)) {
            wo_input_log += blb_env_int(
                "BLB_BLOCK4_DIAG_REORDER_MASK_EXTRA_SCALE",
                strict_graph ? 0 : 8);
        }
        if (!blb_env_enabled("BLB_BLOCK4_WO_COLHEAD_INPUT", true)) {
            wo_input_log += blb_env_int("BLB_BLOCK4_REORDER_MASK_EXTRA_SCALE",
                                        strict_graph ? 0 : 8);
        }
    } else {
        wo_input_log += blb_env_int("BLB_BLOCK4_REORDER_MASK_EXTRA_SCALE",
                                    strict_graph ? 0 : 8);
    }

    const int wo_weight_log =
        blb_env_int("BLB_BLOCK4_WO_WEIGHT_SCALE",
                    fused_stage ? 15 : (strict_graph ? 22 : he_scale));
    return wo_input_log + wo_weight_log;
}

static bool blb_upscale_then_rescale_to(HE_CKKS *he, seal::Ciphertext &ct,
                                        int target_scale_log,
                                        const std::string &tag,
                                        bool verbose = false) {
    const int before_scale_log = blb_scale_log2_round(ct);
    if (before_scale_log == target_scale_log) return false;

    auto ctx = he->context->get_context_data(ct.parms_id());
    if (!ctx) {
        if (verbose) {
            cout << "[BLB residual align] " << tag
                 << " cannot align: missing parms context"
                 << " current=2^" << before_scale_log
                 << " target=2^" << target_scale_log << endl;
        }
        return false;
    }

    const int direct_lift_log = target_scale_log - before_scale_log;
    const int min_direct_lift_log =
        blb_env_int("BLB_RESIDUAL_MIN_DIRECT_LIFT", 15);
    if (direct_lift_log >= min_direct_lift_log &&
        direct_lift_log <= 60) {
        vector<double> ones(he->num_slots, 1.0);
        Plaintext one_pt;
        #pragma omp critical(blb_ckks_align_rescale_safe)
        {
            he->encoder->encode(ones, ct.parms_id(),
                                std::pow(2.0, direct_lift_log), one_pt);
            he->evaluator->multiply_plain_inplace(ct, one_pt);
            ct.scale() = std::pow(2.0, target_scale_log);
        }
        if (verbose) {
            cout << "[BLB residual align] " << tag
                 << " all-one direct lift: current=2^"
                 << before_scale_log
                 << " lift=2^" << direct_lift_log
                 << " -> target=2^" << target_scale_log
                 << " level=" << ct.coeff_modulus_size()
                 << " (no rescale)" << endl;
        }
        return true;
    }

    if (!ctx->next_context_data()) {
        if (verbose) {
            cout << "[BLB residual align] " << tag
                 << " cannot rescale: no next parms level"
                 << " current=2^" << before_scale_log
                 << " target=2^" << target_scale_log << endl;
        }
        return false;
    }

    const int drop_bits = blb_next_rescale_drop_bits(he, ct.parms_id());
    const int lift_scale_log =
        target_scale_log + drop_bits - before_scale_log;
    if (lift_scale_log < 0 || lift_scale_log > 60) {
        if (verbose) {
            cout << "[BLB residual align] " << tag
                 << " cannot form safe all-one lift"
                 << " current=2^" << before_scale_log
                 << " target=2^" << target_scale_log
                 << " drop_bits=" << drop_bits
                 << " lift=2^" << lift_scale_log << endl;
        }
        return false;
    }

    const bool rescale_first_align =
        blb_env_enabled("BLB_RESIDUAL_ALIGN_RESCALE_FIRST", false) ||
        (tag.find("block1_center_x_to_mean") != std::string::npos &&
         blb_env_enabled("BLB_NEXT_BLOCK1_ALIGN_RESCALE_FIRST", false));
    if (rescale_first_align) {
        const int after_rescale_scale_log = before_scale_log - drop_bits;
        if (after_rescale_scale_log < 0) {
            if (verbose) {
                cout << "[BLB residual align] " << tag
                     << " cannot rescale-first align: post-rescale scale=2^"
                     << after_rescale_scale_log
                     << " current=2^" << before_scale_log
                     << " target=2^" << target_scale_log
                     << " drop_bits=" << drop_bits << endl;
            }
            return false;
        }
        vector<double> ones;
        Plaintext one_pt;
        if (lift_scale_log > 0) {
            ones.assign(he->num_slots, 1.0);
        }
        #pragma omp critical(blb_ckks_align_rescale_safe)
        {
            he->evaluator->rescale_to_next_inplace(ct);
            ct.scale() = std::pow(2.0, after_rescale_scale_log);
            if (lift_scale_log > 0) {
                he->encoder->encode(ones, ct.parms_id(),
                                    std::pow(2.0, lift_scale_log), one_pt);
                he->evaluator->multiply_plain_inplace(ct, one_pt);
            }
            ct.scale() = std::pow(2.0, target_scale_log);
        }
        if (verbose) {
            cout << "[BLB residual align] " << tag
                 << " rescale-first all-one lift: current=2^"
                 << before_scale_log
                 << " rescale_drop=" << drop_bits
                 << " post=2^" << after_rescale_scale_log
                 << " lift=2^" << lift_scale_log
                 << " -> target=2^" << target_scale_log
                 << " level=" << ct.coeff_modulus_size() << endl;
        }
        return true;
    }

    vector<double> ones;
    Plaintext one_pt;
    if (lift_scale_log > 0) {
        ones.assign(he->num_slots, 1.0);
    }
    #pragma omp critical(blb_ckks_align_rescale_safe)
    {
        if (lift_scale_log > 0) {
            he->encoder->encode(ones, ct.parms_id(),
                                std::pow(2.0, lift_scale_log), one_pt);
            he->evaluator->multiply_plain_inplace(ct, one_pt);
        }
        he->evaluator->rescale_to_next_inplace(ct);
        ct.scale() = std::pow(2.0, target_scale_log);
    }

    if (verbose) {
        cout << "[BLB residual align] " << tag
             << " all-one lift+rescale: current=2^" << before_scale_log
             << " lift=2^" << lift_scale_log
             << " drop_bits=" << drop_bits
             << " -> target=2^" << target_scale_log
             << " level=" << ct.coeff_modulus_size() << endl;
    }
    return true;
}

static void blb_align_residual_for_add(HE_CKKS *he, seal::Ciphertext &residual,
                                       const seal::Ciphertext &target,
                                       const std::string &tag,
                                       bool verbose = false) {
    const int target_scale_log = blb_scale_log2_round(target);
    const int residual_scale_log = blb_scale_log2_round(residual);
    if (residual_scale_log != target_scale_log) {
        bool aligned = blb_upscale_then_rescale_to(
            he, residual, target_scale_log, tag, verbose);
        if (!aligned) {
            cerr << "[BLB residual align] " << tag
                 << " failed real all-one lift+rescale; refusing metadata-only "
                 << "alignment residual=2^" << residual_scale_log
                 << " target=2^" << target_scale_log << endl;
            std::exit(1);
        }
    }
    if (residual.parms_id() != target.parms_id()) {
        he->evaluator->mod_switch_to_inplace(residual, target.parms_id());
    }
    residual.scale() = target.scale();
}

/*
    do not support multiple threads
    dim is hidden dimension, num_ops is sequence length
*/
// std::map<char*,FixArray> Bert_ckks::layer_norm_part1(uint64_t *x, int num_ops, int dim, int bitwidth, int s) {
//     cout << "bitwidth, s:" << bitwidth << "," << s << endl;
//     map<char*,FixArray> result;
//     FPMath *fpmath = nonlinear.fpmath[0];
//     // ArgMaxProtocol<uint64_t> *argmax_oracle;
//     int this_party = party;
//     vector<FixArray> input_array;
//     for(int i = 0; i < num_ops; i++){
//         input_array.push_back(fpmath->fix->input(this_party, dim, &x[i*dim], true, bitwidth, s));
//     }
//     FixArray w = fpmath->fix->input(this_party, num_ops*dim, 1, true, bitwidth, s);
//     FixArray b = fpmath->fix->input(this_party, num_ops*dim, 1, true, bitwidth, s);
//     // layer_norm part1 from bolt, change OT to HE
//     uint64_t bw_x = bitwidth+s;
//     uint64_t ell_mask = (bitwidth == 64 ? -1 : ((1ULL << bitwidth) - 1));
//     uint64_t bw_x_mask = (bw_x == 64 ? -1 : ((1ULL << bw_x) - 1));
//     bool signed_ = input_array[0].signed_;
//     vector<FixArray> ret(num_ops);
//     BoolArray all_0 = fpmath->bool_op->input(ALICE, num_ops*dim, uint8_t(0));
//     BoolArray all_1 = fpmath->bool_op->input(ALICE, num_ops*dim, 1);
//     // sum是(ell,s)，将其扩展至(ell+s,s)
//     FixArray sum = fpmath->fix->tree_sum(input_array);
//     cout << "comm:" << this->get_comm() << endl;
//     cout << "round:" << this->get_round() << endl;
//     sum = fpmath->fix->extend(sum,bitwidth+s);
//     cout << "extend comm:" << this->get_comm() << endl;
//     cout << "extend round:" << this->get_round() << endl;
//     uint64_t dn_scalar = uint64_t(((1.0 / dim) * pow(2, s))) & bw_x_mask;
//     //第一个mul是scaler乘法，维度是N, 乘数还是明文1/n，因此可以将sum位宽扩展为ell+s，这样无需任何协议，本地乘法即可。
//     //avg位宽，scale保持为(ell, s)
//     for(int i = 0; i < num_ops; i++){
//         sum.data[i] = (sum.data[i] * dn_scalar) & bw_x_mask;
//     }
//     sum.s = s+s;
//     // sum是(ell+s,2s)，将其tr至(ell,s)
//     FixArray avg = fpmath->fix->truncate_reduce(sum, s);
//     cout << "tr comm:" << this->get_comm() << endl;
//     cout << "tr round:" << this->get_round() << endl;
//     FixArray avg_flat(party, num_ops*dim, sum.signed_, bitwidth, s);
//     for(int i = 0; i < num_ops; i++){
//         for(int j = 0; j < dim; j++){
//             avg_flat.data[i*dim + j] = avg.data[i];
//         }
//     }
//     // 计算(x-x_avg)^2, x_flat_avg是(ell,s)
//     FixArray x_flat = concat(input_array);
//     FixArray x_flat_avg = fpmath->fix->sub(x_flat, avg_flat);
//     // x_flat_avg = fpmath->fix->extend(x_flat_avg, bitwidth+s);
//     cout << "extend2 comm:" << this->get_comm() << endl;
//     cout << "extend2 round:" << this->get_round() << endl;
//     //第二个mul是element-wise乘法，维度是N*n，输入(ell,s)，输出是(ell,s),采用CKKS HE。
//     FixArray x_flat_avg_square = element_wise_square(x_flat_avg.size,x_flat_avg);
//     // Bolt's implementation
//     // BoolArray msb_x_avg = fpmath->fix->MSB(x_flat_avg);
//     // FixArray x_flat_avg_square = fpmath->fix->mul(x_flat_avg, x_flat_avg, bitwidth + s, msb_x_avg.data, msb_x_avg.data);
//     // x_flat_avg_square = fpmath->fix->truncate_reduce(x_flat_avg_square, s);
//     cout << "element-wise mult. comm:" << this->get_comm() << endl;
//     cout << "element-wise mult. round:" << this->get_round() << endl;
//     //point6
//     vector<FixArray> square_group(num_ops);
//     for(int i = 0; i < num_ops; i++){
//         square_group[i] = FixArray(party, dim, signed_, bitwidth, s);
//         memcpy(square_group[i].data, &x_flat_avg_square.data[i*dim], dim*sizeof(uint64_t));
//     }
//     // square_sum是(ell,s)，将其扩展至(ell+s,s)
//     FixArray square_sum = fpmath->fix->tree_sum(square_group);
//     uint8_t* msb_0 = new uint8_t[square_sum.size];
//     memset(msb_0, 0, square_sum.size);
//     square_sum = fpmath->fix->extend(square_sum,bitwidth+s,msb_0);
//     cout << "ext2 comm:" << this->get_comm() << endl;
//     cout << "ext2 round:" << this->get_round() << endl;
//     // square_sum*(1/n)，本地乘法
//     for(int i = 0; i < square_sum.size; i++){
//         square_sum.data[i] = (square_sum.data[i] * dn_scalar) & bw_x_mask;
//     }
//     square_sum.s = 2*s;
//     // square_sum是(ell+s,2s)，将其tr至(ell,s)
//     // cout << "square_sum: (bitwidth,s):" << square_sum.ell << "," << square_sum.s << endl;
//     square_sum = fpmath->fix->truncate_reduce(square_sum, s, msb_0);
//     cout << "tr2 comm:" << this->get_comm() << endl;
//     cout << "tr2 round:" << this->get_round() << endl;
//     // cout << "after TR, square_sum: (bitwidth,s):" << square_sum.ell << "," << square_sum.s << endl;
//     //point7
//     // 计算平方根倒数
//     FixArray sigma = fpmath->sqrt(square_sum, true);
//     cout << "sqrt comm:" << this->get_comm() << endl;
//     cout << "sqrt round:" << this->get_round() << endl;
//     //point8
//     FixArray sigma_flat(party, num_ops*dim, sum.signed_, bitwidth, s);
//     for(int i = 0; i < num_ops; i++){
//         for(int j = 0; j < dim; j++){
//             sigma_flat.data[i*dim + j] = sigma.data[i];
//         }
//     }
//     // 广播乘法
//     cout << "x_flat_avg bitwidth,s:" << x_flat_avg.ell << "," << x_flat_avg.s << endl;
//     result["x_flat_avg"] = x_flat_avg;
//     result["sigma_flat"] = sigma_flat;
//     result["w"] = w;
//     result["b"] = b;
//     // FixArray x_avg_sigma = fix->mul(x_flat_avg, sigma_flat, ell+s, msb_x_avg.data, all_0.data);
//     // x_avg_sigma = fix->truncate_reduce(x_avg_sigma, s);
//     // //point9
//     // // Weight and Bias
//     // x_avg_sigma = fix->mul(x_avg_sigma, w, ell+s);
//     // x_avg_sigma = fix->truncate_reduce(x_avg_sigma, s);
//     // x_avg_sigma = fix->add(x_avg_sigma, b);
//     cout << "layer_norm_part1 done" << endl;
//     return result;
// }

/*
    step1. 计算layernorm结尾的两个element-wise乘法
    step2. 计算attention
    input 的 bitwidth 与 scale 需要是正确的MPC下的值
*/
vector<vector<HE_CKKS::scalar_t>> Bert_ckks::layer_norm_part2_attention(std::map<char*,FixArray> input, int layer_id){
    // mult. depth = 6, 注意我们的QK^T深度是3
    auto start = high_resolution_clock::now();
    auto blb_step2_total_start = start;
    auto blb_step2_phase_start = start;
    auto blb_step2_mark = [&](const std::string &phase) {
        auto now = high_resolution_clock::now();
        cout << "[BLB STEP2 TIMER] party=" << party
             << " layer=" << layer_id
             << " phase=" << phase
             << " seconds=" << ((now - blb_step2_phase_start).count() / 1e+9)
             << " total=" << ((now - blb_step2_total_start).count() / 1e+9)
             << endl;
        blb_step2_phase_start = now;
    };
    FixArray x_flat_avg = blb_map_get(input, k_x_flat_avg);
    FixArray sigma_flat = blb_map_get(input, k_sigma_flat);
    FixArray w = input["w"];
    FixArray b = input["b"];

    FPMath *fpmath = nonlinear.fpmath[0];
    const int ln2_block2_ell = blb_ln2_block2_ell();
    const int ln2_block2_s = blb_ln2_block2_scale();
    x_flat_avg = blb_align_fixarray(fpmath, x_flat_avg,
                                    ln2_block2_ell, ln2_block2_s,
                                    "LN2part2->Block2 x_flat_avg");
    sigma_flat = blb_align_fixarray(fpmath, sigma_flat,
                                    ln2_block2_ell, ln2_block2_s,
                                    "LN2part2->Block2 sigma_flat");
    w = blb_align_local_signed_share(w,
                                     ln2_block2_ell, ln2_block2_s,
                                     "LN2part2->Block2 gamma");
    b = blb_align_local_signed_share(b,
                                     ln2_block2_ell, ln2_block2_s,
                                     "LN2part2->Block2 beta");
    blb_step2_mark("align_inputs_to_block2");

    int bitwidth = x_flat_avg.ell;
    int s = x_flat_avg.s;
    uint64_t dim = x_flat_avg.size;
    cout << "should be 0! comm:" << this->get_comm() << ", round:" << this->get_round() << endl;
    HE_CKKS* he = linear.he1;
    // ---------------------------------------------------------------
    // BLB_DISABLE_HALF_PACK=1 turns OFF the (broken) complex-packing
    // bandwidth optimisation in this fused LN_part2 + linear_1 path.
    // Background: the original code calls ckks_encode (which encodes a
    // *real* polynomial only — the `half` arg is ignored) on each
    // party's MPC share, then has Bob encrypt only the first half of
    // those plaintexts and Alice "complex-unpack" them to recover two
    // polys per ct.  Because the encoded polys have imag=0, the trick
    // produces ``cts_x_flat[i]=enc(2*Bob_pt_i)`` for i<num_cts/2 and
    // ``cts_x_flat[i]=enc(0)`` for i>=num_cts/2 — i.e. the second half
    // of LN's input ciphertexts has no Bob contribution at all and
    // hence produces garbled values after the ``(x*w*sigma+b)`` chain.
    // The verification block below (BLB_VERIFY_LN_PART2) confirmed the
    // broken behaviour empirically.  With BLB_DISABLE_HALF_PACK=1 we
    // send/receive ALL num_cts ciphertexts and use them directly,
    // doubling I/O but giving correct math.  Once correctness is
    // established we can come back and implement *proper* paired
    // complex packing (BLB §6).
    // ---------------------------------------------------------------
    const bool no_half_pack = []{
        const char* env = std::getenv("BLB_DISABLE_HALF_PACK");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    if (no_half_pack) {
        cout << "[BLB_DISABLE_HALF_PACK=1] layer_norm_part2_attention: "
             << "no-complex-packing path (full bandwidth, correct math)" << endl;
    }
    // ----- BLB streaming preprocess (pp_1) -----
    // ALICE encodes the QKV cross-packed CKKS plaintexts for THIS layer
    // just before linear_1 consumes them. BOB does not hold the model
    // weights so it is a no-op here. The matching release is below,
    // after linear_1 returns.
    if (streaming_preprocess && party == sci::ALICE && weights_loaded) {
        cout << "[stream] preprocess pp_1[" << layer_id << "]" << endl;
        auto t_pp = high_resolution_clock::now();
        linear.preprocess_pp_1(bm, layer_id);
        cout << "[stream] pp_1[" << layer_id << "] done in "
             << ((high_resolution_clock::now() - t_pp)).count()/1e+9
             << "s" << endl;
        blb_step2_mark("alice_stream_preprocess_pp1");
    }
    uint64_t slot_count = he->num_slots;
    uint64_t degree = he->poly_modulus_degree;
    uint64_t num_cts = dim / slot_count;
    // ---------------------------------------------------------------
    // BLB_REPACK_BSGS (default ON): rearrange the
    // MPC-domain x_flat_avg/sigma_flat (and gamma/beta below) from the
    // legacy "row-major over the FULL 768-wide hidden dim" layout
    //
    //     vec_x_flat_avg[ct_i][s] = x_flat_avg.data[ct_i*16384 + s]
    //                             = H1[ (ct_i*16384 + s) / hidden,
    //                                   (ct_i*16384 + s) % hidden ]
    //
    // (which packs H1 rows 0..21 / 21..42 / ... into successive cts and
    // therefore puts H1[r, c] in *different* cts depending on c) into
    // the **column-first** layout that bert_cipher_plain_bsgs's
    // diagonal encoding actually consumes -- this matches the BFV-BOLT
    // reference (cc/.../bert.cpp) which packs the linear-1 input as
    //
    //     input_col[j*INPUT_DIM + i] = H1[i][j],  j=hidden, i=seq
    //
    // before slicing 8192/16384-slot cts. In our CKKS port (slot_count
    // = 16384, image_size = 128) that becomes
    //
    //     vec_x_flat_avg[ct_i][c*image_size + r]
    //         = H1[r, ct_i*image_size + c],    c=0..127, r=0..127
    //
    // i.e. each ct holds a 128(cols) x 128(rows) tile of H1's
    // ct_i-th 128-column block, with the COLUMN index running outer
    // (changing every image_size=128 slots) and the ROW index inner.
    // The bsgs's `enc_weights_q1[diag_idx][ct_i]` plaintexts broadcast
    // each weight value 128 times along that inner row dimension, so
    // multiply_plain(rotatedIR[ct_i][i], enc_weights_q1[...][ct_i])
    // correctly lines up "weight at column c" with "all 128 rows of
    // H1 at column c", and the ciphertext rotations + giant-step sum
    // accumulate the matmul over the column axis. The total payload
    // (num_cts * slot_count == seq_len * hidden) is unchanged, we are
    // only permuting which (r, c) of H1 lands in which slot.
    //
    // This permutation has to happen BEFORE encryption (i.e. on the
    // FixArray, in the MPC domain) so we never need to do a
    // ciphertext rotation to fix the layout post-encryption.
    // mpc_to_ckks is a slot-by-slot encode of the per-party share, so
    // as long as we permute both parties' shares with the SAME
    // mapping the resulting CKKS ciphertext slots also follow this
    // column-first layout. The weight (gamma) and bias (beta)
    // plaintexts that get multiplied/added into cts_x_flat further
    // down must be permuted with the matching mapping as well -- see
    // the `repack_bsgs` block guarding the w_matrix/b_matrix
    // construction below.
    // ---------------------------------------------------------------
    const bool repack_bsgs = []{
        const char* env = std::getenv("BLB_REPACK_BSGS");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    const bool input_already_col_bsgs =
        no_half_pack &&
        (blb_env_int("BLB_LN2_INPUT_ALREADY_COL_BSGS",
                     layer_id > 0 ? 1 : 0) != 0);
    const int image_size = (int)linear.data_lin1_0.image_size;   // 128 = seq_len for BERT
    const int hidden_d   = (image_size > 0) ? (int)(dim / (uint64_t)image_size) : 0;
    const int cols_per_ct = image_size > 0 ? (int)slot_count / image_size : 0;
    if (repack_bsgs) {
        cout << "[BLB_REPACK_BSGS=1] layer_norm_part2_attention: column-block"
             << " repack at MPC layer (image_size=" << image_size
             << ", hidden=" << hidden_d
             << ", cols_per_ct=" << cols_per_ct
             << ", num_cts=" << num_cts
             << ", input_already_col_bsgs="
             << (input_already_col_bsgs ? 1 : 0) << ")" << endl;
        if (cols_per_ct <= 0 || hidden_d % cols_per_ct != 0 ||
            (int)num_cts != hidden_d / cols_per_ct) {
            cerr << "[BLB_REPACK_BSGS] num_cts=" << num_cts
                 << " != hidden/cols_per_ct="
                 << (cols_per_ct > 0 ? hidden_d / cols_per_ct : -1)
                 << "; layout assumption broken!" << endl;
        }
    }
    vector<vector<HE_CKKS::scalar_t>> vec_x_flat_avg(num_cts), vec_sigma_flat(num_cts);
    if (repack_bsgs) {
        #pragma omp parallel for
        for (int ct_i = 0; ct_i < (int)num_cts; ct_i++) {
            vec_x_flat_avg[ct_i].reserve(slot_count);
            vec_sigma_flat[ct_i].reserve(slot_count);
            if (input_already_col_bsgs) {
                for (int j = 0; j < (int)slot_count; j++) {
                    int src_idx = ct_i * (int)slot_count + j;
                    vec_x_flat_avg[ct_i].push_back(
                        x_flat_avg.data[src_idx]);
                    vec_sigma_flat[ct_i].push_back(
                        sigma_flat.data[src_idx]);
                }
                continue;
            }
            // slot[c*image_size + r] = H1[r, ct_i*cols_per_ct + c]
            //                                              (column-first)
            for (int c = 0; c < cols_per_ct; c++) {
                int src_col = ct_i * cols_per_ct + c;
                for (int r = 0; r < image_size; r++) {
                    int src_idx = r * hidden_d + src_col;
                    vec_x_flat_avg[ct_i].push_back(x_flat_avg.data[src_idx]);
                    vec_sigma_flat[ct_i].push_back(sigma_flat.data[src_idx]);
                }
            }
        }
    } else {
        for(int i = 0; i < (int)num_cts; i++){
            for(int j = 0; j < (int)slot_count; j++){
                vec_x_flat_avg[i].push_back(x_flat_avg.data[i*slot_count + j]);
                vec_sigma_flat[i].push_back(sigma_flat.data[i*slot_count + j]);
            }
        }
    }
    blb_step2_mark("mpc_repack_inputs_for_qkv");
    // ---------------------------------------------------------------
    // BLB_VERIFY_LN_PART2: dump party-local FixArray share stats so
    // we can confirm whether ALICE actually carries a random/non-zero
    // share at this point. Hypothesised remaining bug after Plan A:
    // ALICE's input share stays at 0 (per run_inference_loop's
    // "BOB owns h_0; ALICE has zero-shares" setup), which makes
    // ring_to_field's "ALICE subtracts 2^bit_out" sign-correction step
    // uniformly leak a -2^bit_out constant into every poly
    // coefficient -- exactly the symptom we see in BEFORE/AFTER
    // add_plain (decoded ~Q/2 magnitude, identical BEFORE vs AFTER
    // because ALICE's plaintext is the zero plaintext and add_plain is
    // a no-op).
    // ---------------------------------------------------------------
    if (const char* env = std::getenv("BLB_VERIFY_LN_PART2")) {
        if (env[0] && env[0] != '0') {
            int nz = 0;
            uint64_t any_nz_val = 0;
            for (size_t j = 0; j < vec_x_flat_avg[0].size(); j++) {
                if (vec_x_flat_avg[0][j] != 0) {
                    nz++;
                    if (any_nz_val == 0) any_nz_val = vec_x_flat_avg[0][j];
                }
            }
            cout << "[VERIFY-LN] L" << layer_id
                 << " (party=" << party
                 << ") vec_x_flat_avg[0] nonzero=" << nz
                 << " / " << vec_x_flat_avg[0].size()
                 << " any_nz_val=0x" << std::hex << any_nz_val << std::dec
                 << " first8={" << vec_x_flat_avg[0][0] << "," << vec_x_flat_avg[0][1]
                 << "," << vec_x_flat_avg[0][2] << "," << vec_x_flat_avg[0][3]
                 << "," << vec_x_flat_avg[0][4] << "," << vec_x_flat_avg[0][5]
                 << "," << vec_x_flat_avg[0][6] << "," << vec_x_flat_avg[0][7]
                 << "}" << endl;
            int nz_s = 0;
            uint64_t any_nz_s = 0;
            for (size_t j = 0; j < vec_sigma_flat[0].size(); j++) {
                if (vec_sigma_flat[0][j] != 0) {
                    nz_s++;
                    if (any_nz_s == 0) any_nz_s = vec_sigma_flat[0][j];
                }
            }
            cout << "[VERIFY-LN] L" << layer_id
                 << " (party=" << party
                 << ") vec_sigma_flat[0] nonzero=" << nz_s
                 << " / " << vec_sigma_flat[0].size()
                 << " any_nz_val=0x" << std::hex << any_nz_s << std::dec
                 << " first8={" << vec_sigma_flat[0][0] << "," << vec_sigma_flat[0][1]
                 << "," << vec_sigma_flat[0][2] << "," << vec_sigma_flat[0][3]
                 << "," << vec_sigma_flat[0][4] << "," << vec_sigma_flat[0][5]
                 << "," << vec_sigma_flat[0][6] << "," << vec_sigma_flat[0][7]
                 << "}" << endl;
        }
    }
    
    vector<Plaintext> pts_x_flat_avg, pts_sigma_flat;
    
    FCMetadata data = linear.data_lin1_0;
    const int qk_out_cts =
        data.image_size * data.image_size * PACKING_NUM / data.slot_count;
    const int v_out_cts =
        data.image_size * data.filter_w * PACKING_NUM / data.slot_count;
    const bool block4_real_residual =
        no_half_pack && (blb_env_int("BLB_BLOCK4_REAL_RESIDUAL", 1) != 0);
    const bool block4_mpc_residual =
        block4_real_residual &&
        (blb_env_int("BLB_BLOCK4_RESIDUAL_MPC", 0) != 0);
    const int residual_out_cts =
        (block4_real_residual && !block4_mpc_residual) ? (int)num_cts : 0;
    vector<vector<HE_CKKS::scalar_t>> residual_mpc_direct;
    if (block4_real_residual) {
        cout << "[BLB residual] layer_norm_part2_attention will export LNpart2"
             << " output for Block4 residual via "
             << (block4_mpc_residual ? "MPC recompute" : "HE CKKS->MPC handoff")
             << " (#he_cts=" << residual_out_cts << ")" << endl;
    }
    if (block4_mpc_residual) {
        const int total_slots = (int)(num_cts * slot_count);
        FixArray res_x(party, total_slots, true, bitwidth, s);
        FixArray res_sigma(party, total_slots, true, bitwidth, s);
        FixArray res_w(party, total_slots, true, bitwidth, s);
        FixArray res_b(party, total_slots, true, bitwidth, s);
        #pragma omp parallel for
        for (int ct_i = 0; ct_i < (int)num_cts; ct_i++) {
            for (int j = 0; j < (int)slot_count; j++) {
                int src_idx;
                if (repack_bsgs) {
                    if (input_already_col_bsgs) {
                        src_idx = ct_i * (int)slot_count + j;
                    } else {
                        int c = j / image_size;
                        int r = j % image_size;
                        src_idx = r * hidden_d + ct_i * cols_per_ct + c;
                    }
                } else {
                    src_idx = ct_i * (int)slot_count + j;
                }
                const int dst_idx = ct_i * (int)slot_count + j;
                res_x.data[dst_idx] = x_flat_avg.data[src_idx];
                res_sigma.data[dst_idx] = sigma_flat.data[src_idx];
                res_w.data[dst_idx] = w.data[src_idx];
                res_b.data[dst_idx] = b.data[src_idx];
            }
        }
        BoolArray msb_x = fpmath->fix->MSB(res_x);
        BoolArray msb_w = fpmath->fix->MSB(res_w);
        FixArray res_x_w = fpmath->fix->mul(
            res_x, res_w, bitwidth + s, msb_x.data, msb_w.data);
        res_x_w = fpmath->fix->truncate_reduce(res_x_w, s);
        BoolArray msb_x_w = fpmath->fix->MSB(res_x_w);
        BoolArray msb_sigma = fpmath->fix->MSB(res_sigma);
        FixArray res_ln = fpmath->fix->mul(
            res_x_w, res_sigma, bitwidth + s,
            msb_x_w.data, msb_sigma.data);
        res_ln = fpmath->fix->truncate_reduce(res_ln, s);
        res_ln = fpmath->fix->add(res_ln, res_b);
        res_ln = blb_align_fixarray(
            fpmath, res_ln,
            blb_block34_ell(), blb_block34_scale(),
            "Block3->4 LNpart2 residual MPC recompute");
        residual_mpc_direct.resize(num_cts);
        for (int ct_i = 0; ct_i < (int)num_cts; ct_i++) {
            residual_mpc_direct[ct_i].resize(slot_count);
            memcpy(residual_mpc_direct[ct_i].data(),
                   res_ln.data + (size_t)ct_i * slot_count,
                   (size_t)slot_count * sizeof(uint64_t));
        }
        cout << "[BLB residual] L" << layer_id
             << " MPC recompute produced residual rows="
             << residual_mpc_direct.size() << " at (ell="
             << blb_block34_ell() << ", s=" << blb_block34_scale()
             << ")" << endl;
    }
    blb_step2_mark("mpc_residual_recompute_for_block4");
    vector<Ciphertext> output_cts(qk_out_cts + v_out_cts + residual_out_cts);
    vector<Ciphertext> output_cts_half(output_cts.size()/2);
    vector<Plaintext> output_pts(qk_out_cts + v_out_cts + residual_out_cts);
    vector<Plaintext> output_pts_half(output_pts.size()/2);
    vector<Ciphertext> residual_cts;
    cout << this->get_comm() << endl;
    cout << this->get_round() << endl;
    this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    start = high_resolution_clock::now();
    const char* old_ln2_exact_r2f_env =
        std::getenv("BLB_MPC2CKKS_EXACT_RING2FIELD");
    const std::string old_ln2_exact_r2f = old_ln2_exact_r2f_env
        ? std::string(old_ln2_exact_r2f_env)
        : std::string();
    const char* old_ln2_interactive_crt_env =
        std::getenv("BLB_MPC2CKKS_INTERACTIVE_CRT");
    const std::string old_ln2_interactive_crt = old_ln2_interactive_crt_env
        ? std::string(old_ln2_interactive_crt_env)
        : std::string();
    const bool ln2_exact_r2f =
        blb_env_int("BLB_LN2_MPC2CKKS_EXACT_RING2FIELD", 1) != 0;
    if (ln2_exact_r2f) {
        setenv("BLB_MPC2CKKS_EXACT_RING2FIELD", "1", 1);
        cout << "[BLB LN2 MPC2CKKS] exact-ring2field=1 "
             << "for LNpart2 x/sigma handoff to HE" << endl;
    }
    const char* ln2_interactive_crt_override_env =
        std::getenv("BLB_LN2_MPC2CKKS_INTERACTIVE_CRT");
    if (ln2_interactive_crt_override_env &&
        ln2_interactive_crt_override_env[0]) {
        setenv("BLB_MPC2CKKS_INTERACTIVE_CRT",
               (ln2_interactive_crt_override_env[0] != '0') ? "1" : "0",
               1);
        cout << "[BLB LN2 MPC2CKKS] interactive-CRT="
             << ((ln2_interactive_crt_override_env[0] != '0') ? 1 : 0)
             << " for LNpart2 x/sigma handoff only" << endl;
    }
    const char* old_ln2_fft_env =
        std::getenv("BLB_MPC2CKKS_FFT_SCALE");
    const std::string old_ln2_fft =
        old_ln2_fft_env ? std::string(old_ln2_fft_env) : std::string();
    const char* ln2_fft_override_env =
        std::getenv("BLB_LN2_MPC2CKKS_FFT_SCALE");
    bool ln2_fft_env_changed = false;
    if (ln2_fft_override_env && ln2_fft_override_env[0]) {
        setenv("BLB_MPC2CKKS_FFT_SCALE", ln2_fft_override_env, 1);
        ln2_fft_env_changed = true;
        cout << "[BLB LN2 MPC2CKKS] overriding FFT scale to "
             << ln2_fft_override_env
             << " for LNpart2 x/sigma handoff only" << endl;
    } else {
        const std::string standard_fft_scale_str =
            std::to_string(he->fft_scale);
        setenv("BLB_MPC2CKKS_FFT_SCALE", standard_fft_scale_str.c_str(), 1);
        ln2_fft_env_changed = true;
        cout << "[BLB LN2 MPC2CKKS] standard FFT scale="
             << he->fft_scale
             << " (he_fft=" << he->fft_scale
             << ", s_in=" << s
             << ") for LNpart2 x/sigma handoff only" << endl;
    }
    const int ln2_mpc2ckks_fft_scale =
        blb_env_int("BLB_MPC2CKKS_FFT_SCALE", he->fft_scale);
    const int ln2_mpc2ckks_min_encode_ell =
        bitwidth + std::max(0, ln2_mpc2ckks_fft_scale - s);
    // The minimum ell only accounts for the slot-domain scale lift
    // s_in -> s_fft. CKKS IFFT coefficients can need substantially more
    // headroom; using the bare minimum caused rare coefficient wrap that
    // reappeared as a 2^(ell-s_fft) slot-domain error after add_plain.
    const int ln2_mpc2ckks_default_encode_ell =
        std::max(ln2_mpc2ckks_min_encode_ell,
                 blb_env_int("BLB_LN2_MPC2CKKS_DEFAULT_ENCODE_ELL", 53));
    const int ln2_mpc2ckks_encode_ell =
        blb_env_int("BLB_LN2_MPC2CKKS_ENCODE_ELL",
                    ln2_mpc2ckks_default_encode_ell);
    cout << "[BLB LN2 MPC2CKKS] encode_ell="
         << ln2_mpc2ckks_encode_ell
         << " min=" << ln2_mpc2ckks_min_encode_ell
         << " bitwidth=" << bitwidth
         << " s_in=" << s
         << " s_fft=" << ln2_mpc2ckks_fft_scale
         << endl;
    pts_x_flat_avg = mpc_to_ckks(
        vec_x_flat_avg, slot_count, he->get_Q(), bitwidth, s,
        he->he_scale, he, false, ln2_mpc2ckks_encode_ell);
    // MARK: Can be parallel
    // cout << "mpc_to_ckks1 comm:" << this->get_comm() << endl;
    // cout << "mpc_to_ckks1 round:" << this->get_round() << endl;
    const bool ln2_sigma_nonnegative_msb =
        blb_env_int("BLB_LN2_SIGMA_NONNEGATIVE_MSB_FASTPATH", 0) != 0;
    pts_sigma_flat = mpc_to_ckks(
        vec_sigma_flat, slot_count, he->get_Q(), bitwidth, s,
        he->he_scale, he, false, ln2_mpc2ckks_encode_ell,
        ln2_sigma_nonnegative_msb);
    if (ln2_exact_r2f) {
        if (old_ln2_exact_r2f_env) {
            setenv("BLB_MPC2CKKS_EXACT_RING2FIELD",
                   old_ln2_exact_r2f.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_EXACT_RING2FIELD");
        }
    }
    if (ln2_interactive_crt_override_env &&
        ln2_interactive_crt_override_env[0]) {
        if (old_ln2_interactive_crt_env) {
            setenv("BLB_MPC2CKKS_INTERACTIVE_CRT",
                   old_ln2_interactive_crt.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_INTERACTIVE_CRT");
        }
    }
    if (ln2_fft_env_changed) {
        if (old_ln2_fft_env) {
            setenv("BLB_MPC2CKKS_FFT_SCALE", old_ln2_fft.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_FFT_SCALE");
        }
    }
    blb_step2_mark("mpc_to_ckks_x_sigma");
    // ---------------------------------------------------------------
    // BLB_VERIFY_LN_PART2: decode each party's pts_x_flat_avg[0]
    // *locally* (no encryption / network) so we can see exactly what
    // mpc_to_ckks produced for each party in slot domain. This lets
    // us separate three failure modes:
    //   (1) mpc_to_ckks encoding itself is wrong (bug local to party).
    //   (2) encrypt+transmit corrupts the plaintext.
    //   (3) add_plain combines them incorrectly.
    // The model says ALICE's plaintext encodes ~ -2^bit_in (constant
    // after my ring_to_field bit_in fix) and so should decode to a
    // constant ~-2^bit_in / 2^scale = -1/16 per slot.  BOB's encodes
    // his shifted+mod-p share ~ 2^57 (varied), so should decode to
    // ~10^4-10^6 per slot. If we instead see ~10^89 here it means
    // mpc_to_ckks is mis-encoding (multi-prime CRT issue).
    // ---------------------------------------------------------------
    if (const char* env = std::getenv("BLB_VERIFY_LN_PART2")) {
        if (env[0] && env[0] != '0') {
            std::vector<double> dec(degree/2, 0.0);
            he->encoder->decode(pts_x_flat_avg[0], dec);
            double absmx=0, sm=0;
            for (auto v : dec) { if (std::abs(v)>absmx) absmx=std::abs(v); sm+=v; }
            cout << "[VERIFY-LN] L" << layer_id
                 << " (party=" << party
                 << ") pts_x_flat_avg[0] decoded LOCALLY (no encrypt/transmit)"
                 << " (scale=2^" << log2(pts_x_flat_avg[0].scale())
                 << ") abs-max=" << absmx
                 << " mean=" << (sm/dec.size()) << " slots[0..7]:";
            for (int j = 0; j < 8; j++) cout << " " << dec[j];
            cout << endl;
        }
    }
    this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    // cout << "mpc_to_ckks2 comm:" << this->get_comm() << endl;
    // cout << "mpc_to_ckks2 round:" << this->get_round() << endl;
    this->conversion_comm += this->get_comm();
    this->conversion_round += this->get_round();
    vector<Ciphertext> cts_x_flat(pts_x_flat_avg.size()), cts_sigma_flat(pts_sigma_flat.size());
    vector<Ciphertext> cts_x_flat_half(cts_x_flat.size()/2);
    vector<Ciphertext> cts_sigma_flat_half(cts_sigma_flat.size()/2);
    if (party == sci::BOB) {
        if (no_half_pack) {
            // ----- Plan A (INPUT side only): encrypt and send ALL num_cts cts -----
            // Output side intentionally stays on the legacy half-pack path
            // for now; Plan A's purpose is just to make the LN multiply chain
            // numerically correct so BLB_VERIFY_LN_PART2 can confirm it.
            #pragma omp parallel for
            for(size_t i=0;i<num_cts;i++){
                he->encryptor->encrypt(pts_x_flat_avg[i], cts_x_flat[i]);
                he->encryptor->encrypt(pts_sigma_flat[i], cts_sigma_flat[i]);
            }
            cout << "send_encrypted_vector (no-half input) #cts=" << cts_x_flat.size() << endl;
            send_encrypted_vector(io, cts_x_flat);
            send_encrypted_vector(io, cts_sigma_flat);
            cout << "send_encrypted_vector done" << endl;
            blb_step2_mark("bob_encrypt_send_x_sigma_cts");
        } else {
            #pragma omp parallel for
            for(size_t i=0;i<num_cts/2;i++){
                Ciphertext ct1,ct2;
                he->encryptor->encrypt(pts_x_flat_avg[i], cts_x_flat_half[i]);
                he->encryptor->encrypt(pts_sigma_flat[i], cts_sigma_flat_half[i]);
            }
            cout << "send_encrypted_vector" << endl;
            // test_util();
            send_encrypted_vector(io, cts_x_flat_half);
            send_encrypted_vector(io, cts_sigma_flat_half);
            cout << "send_encrypted_vector done" << endl;
            blb_step2_mark("bob_encrypt_send_x_sigma_cts_halfpack");
        }
        /*
           TODO: output is also in x+y*j format, thus, decrypt, decode can be reduced by half
        */
        // ---------------------------------------------------------------
        // BLB_VERIFY_LN_PART2_SHARES (Plan B):
        // Per-op verification of the LN_part2 multiply chain itself,
        // bypassing linear_1.  Layer 0's HF preprocessing already
        // applies LN, so for L0 we have gamma=1, sigma=1, beta=0 and
        // the chain (x_avg*gamma)*sigma + beta is the identity.  Hence
        // the recovered MPC shares of cts_x_flat (post multiply chain)
        // must, mod 2^bitwidth, sum to the input shares stored in
        // ``vec_x_flat_avg``.  This isolates the LN-part2 + mpc<->ckks
        // round-trip from the BSGS QKV multiplication that follows.
        //
        // Protocol: ALICE sends the post-chain cts to BOB; BOB decrypts;
        // both call ckks_to_mpc with a matching plaintext setup
        // (BOB: real decrypted pt, ALICE: zero pt at same scale/parms)
        // to obtain MPC shares at (2^bitwidth, s_out=s).  The original
        // cts_x_flat is unmodified on ALICE's side so linear_1 still
        // runs on the un-disturbed cts.
        // ---------------------------------------------------------------
        if (const char* env_dbg = std::getenv("BLB_VERIFY_LN_PART2_SHARES")) {
            if (env_dbg[0] && env_dbg[0] != '0') {
                vector<Ciphertext> ln_diag_cts(num_cts);
                recv_encrypted_vector(he->context, io, ln_diag_cts);
                // BLB's ckks_intt only honours the lowest CRT limb; see
                // the comment in he.cpp::ckks_intt.  ALICE has already
                // rescale+mod_switch'd the ct down to parms_lvl=1 so
                // ckks_intt sees a single-prime coefficient.
                vector<Plaintext> ln_diag_pts(num_cts);
                #pragma omp parallel for
                for (int i = 0; i < (int)num_cts; i++) {
                    he->decryptor->decrypt(ln_diag_cts[i], ln_diag_pts[i]);
                }
                cout << "[VERIFY-LN-SHARES BOB] L" << layer_id
                     << " ln_diag_pts[0] (parms_lvl="
                     << he->context->get_context_data(ln_diag_pts[0].parms_id())->chain_index() + 1
                     << ", scale=2^" << log2(ln_diag_pts[0].scale())
                     << ") -> calling ckks_to_mpc with bit_out=" << bitwidth
                     << " s_out=" << s << " half=false" << endl;
                auto bob_shares = ckks_to_mpc(
                    ln_diag_pts, degree,
                    he->get_Q(ln_diag_pts[0]),
                    bitwidth, s, he, false);
                uint64_t mask_dbg = (bitwidth >= 64) ? ~0ULL : ((1ULL << bitwidth) - 1ULL);
                cout << "[VERIFY-LN-SHARES BOB] L" << layer_id
                     << " bob_share[0][0..7]={";
                for (int j = 0; j < 8 && j < (int)bob_shares[0].size(); j++) {
                    cout << (bob_shares[0][j] & mask_dbg);
                    if (j < 7) cout << ",";
                }
                cout << "}" << endl;
                cout << "[VERIFY-LN-SHARES BOB] L" << layer_id
                     << " input vec_x_flat_avg[0][0..7]={";
                for (int j = 0; j < 8 && j < (int)vec_x_flat_avg[0].size(); j++) {
                    cout << (vec_x_flat_avg[0][j] & mask_dbg);
                    if (j < 7) cout << ",";
                }
                cout << "}" << endl;
                cout << "[VERIFY-LN-SHARES BOB] L" << layer_id
                     << " (ALICE will print her share; "
                     << "expected: bob_share + alice_share == input mod 2^"
                     << bitwidth << " for L0 identity LN)" << endl;
            }
        }
        // -----------------------------------------------------------
        // BLB_VERIFY_BLOCK2 (BOB side): ALICE has just finished
        // ``linear.linear_1`` and produced 18 output ciphertexts
        // (``output_cts.size() = data.image_size * data.image_size *
        // PACKING_NUM / data.slot_count`` QK^T cts followed by
        // ``data.image_size * data.filter_w * PACKING_NUM /
        // data.slot_count`` V cts; for BERT-base poly=32768 that's
        // 12 QK^T + 6 V = 18). The cts hold (Bob's_share + Alice's_share)
        // pre-mask, i.e. they encode the TRUE QK^T / V values directly.
        // BOB receives the full 18 cts (independent of the legacy
        // half-pack flow) and decodes each so we can compare its slot
        // values to ``scripts/dump_block2_ref.py``'s python ground
        // truth (block2_L0_S0.summary.txt). DEBUG-ONLY: this flow
        // reveals plaintext QK^T to BOB and is gated behind the env
        // var.
        // -----------------------------------------------------------
        if (const char* env_b2 = std::getenv("BLB_VERIFY_BLOCK2")) {
            int target_layer = blb_env_int("BLB_VERIFY_BLOCK2_LAYER",
                                           layer_id);
            if (env_b2[0] && env_b2[0] != '0' &&
                target_layer == layer_id) {
                int n_qkt = data.image_size * data.image_size * PACKING_NUM
                            / data.slot_count;
                int n_v   = data.image_size * data.filter_w * PACKING_NUM
                            / data.slot_count;
                // The production Block2 output may append extra ciphertexts
                // for the Block4 residual handoff.  This verification channel
                // intentionally checks only linear_1's native QK^T+V outputs;
                // Alice sends exactly n_qkt + n_v cts below.
                vector<Ciphertext> dbg_cts(n_qkt + n_v);
                recv_encrypted_vector(he->context, io, dbg_cts);
                cout << "[VERIFY-BLOCK2 BOB] L" << layer_id
                     << " received " << dbg_cts.size()
                     << " cts (" << n_qkt << " QK^T + " << n_v << " V), "
                     << " parms_lvl=" << dbg_cts[0].coeff_modulus_size()
                     << " scale=2^" << log2(dbg_cts[0].scale()) << endl;
                // Optional: dump full 16384-slot vectors for each ct to
                // a text file. One line per ct: ``L<layer> <tag> <ct> <local>
                // <slot0> <slot1> ... <slot{degree/2-1}>`` (space-separated,
                // 17 decimal digits). This is what scripts/analyze_delta.py
                // consumes to read off the cross-packed slot <-> (head,row,col)
                // layout.
                std::ofstream dbg_full;
                if (const char* env_full = std::getenv("BLB_DUMP_FULL_SLOTS")) {
                    if (env_full[0] && env_full[0] != '0') {
                        dbg_full.open(env_full, std::ios::trunc);
                        if (!dbg_full.good()) {
                            cout << "[VERIFY-BLOCK2 BOB] BLB_DUMP_FULL_SLOTS open"
                                 << " failed: " << env_full << endl;
                        } else {
                            cout << "[VERIFY-BLOCK2 BOB] BLB_DUMP_FULL_SLOTS"
                                 << " writing to: " << env_full << endl;
                            dbg_full.precision(17);
                        }
                    }
                }
                #pragma omp parallel for ordered schedule(static, 1)
                for (int i = 0; i < (int)dbg_cts.size(); i++) {
                    Plaintext pt_dbg;
                    std::vector<double> dec(degree/2, 0.0);
                    he->decryptor->decrypt(dbg_cts[i], pt_dbg);
                    he->encoder->decode(pt_dbg, dec);
                    double absmx = 0, sm = 0, sm2 = 0;
                    for (auto v : dec) {
                        if (std::abs(v) > absmx) absmx = std::abs(v);
                        sm += v;
                        sm2 += v*v;
                    }
                    double mn = sm / dec.size();
                    double sd = std::sqrt(std::max(0.0, sm2/dec.size() - mn*mn));
                    // Per-128-slot block summary: image_size = 128, so the
                    // 16384-slot vector is 128 blocks of 128. If
                    // cipher_cipher_cross_packing fills blocks sparsely
                    // (e.g. only blocks 0..1, 64..65 carrying real QK^T,
                    // rest zero), the std-of-block-abs-max collapses and
                    // tells us "real data lives in N out of 128 blocks".
                    int blk = 128; // image_size
                    int n_blk = (int)dec.size() / blk;
                    std::vector<double> blk_abs(n_blk, 0.0), blk_mean(n_blk, 0.0);
                    int blk_nonzero = 0;
                    for (int b = 0; b < n_blk; b++) {
                        double a = 0, m = 0;
                        for (int j = 0; j < blk; j++) {
                            double v = dec[b*blk + j];
                            if (std::abs(v) > a) a = std::abs(v);
                            m += v;
                        }
                        blk_abs[b] = a;
                        blk_mean[b] = m / blk;
                        if (a > 1e-3) blk_nonzero++;
                    }
                    #pragma omp ordered
                    {
                        const char* tag = (i < n_qkt) ? "QK^T" : "V   ";
                        int local_idx  = (i < n_qkt) ? i      : (i - n_qkt);
                        cout << "[VERIFY-BLOCK2 BOB] L" << layer_id
                             << " " << tag << "[ct" << i
                             << " local=" << local_idx
                             << "] abs-max=" << absmx
                             << " mean=" << mn << " std=" << sd
                             << " slots[0..15]=";
                        for (int j = 0; j < 16; j++) {
                            cout << (j ? "," : "") << dec[j];
                        }
                        cout << endl;
                        cout << "[VERIFY-BLOCK2 BOB] L" << layer_id
                             << " " << tag << "[ct" << i
                             << "] slots[128..143]=";
                        for (int j = 128; j < 144; j++) {
                            cout << (j == 128 ? "" : ",") << dec[j];
                        }
                        cout << endl;
                        // Block-abs-max histogram: shows where real data
                        // lives. Print every 4th of 128 blocks (32 numbers)
                        // for readability + the count of "non-zero" blocks
                        // (abs-max > 1e-3 above).
                        cout << "[VERIFY-BLOCK2 BOB] L" << layer_id
                             << " " << tag << "[ct" << i
                             << "] blocks_filled(absmx>1e-3)=" << blk_nonzero
                             << "/" << n_blk
                             << " block_abs_max[step=4 of " << n_blk << "]=";
                        for (int b = 0; b < n_blk; b += 4) {
                            cout << (b ? "," : "") << blk_abs[b];
                        }
                        cout << endl;
                        if (dbg_full.is_open()) {
                            dbg_full << "L" << layer_id << " " << tag
                                     << " ct" << i << " local" << local_idx;
                            for (size_t s = 0; s < dec.size(); s++) {
                                dbg_full << " " << dec[s];
                            }
                            dbg_full << "\n";
                        }
                    }
                }
                if (const char* env_stop = std::getenv("BLB_STOP_AFTER_BLOCK2")) {
                    if (env_stop[0] && env_stop[0] != '0') {
                        if (dbg_full.is_open()) dbg_full.close();
                        cout << "[VERIFY-BLOCK2 BOB] BLB_STOP_AFTER_BLOCK2=1; exiting after dump"
                             << endl;
                        std::exit(0);
                    }
                }
            }
        }
        if (no_half_pack) {
            cout << "[BLB_DISABLE_HALF_PACK=1] layer_norm_part2_attention: "
                 << "receiving full QK^T+V output #cts=" << output_cts.size()
                 << endl;
            recv_encrypted_vector(he->context, io, output_cts);
            #pragma omp parallel for
            for(int i=0;i<(int)output_cts.size();i++){
                he->decryptor->decrypt(output_cts[i], output_pts[i]);
            }
            blb_step2_mark("bob_recv_decrypt_block2_output_cts");
        } else {
            recv_encrypted_vector(he->context, io, output_cts_half);
            #pragma omp parallel for
            for(int i=0;i<output_cts_half.size();i++){
                he->decryptor->decrypt(output_cts_half[i], output_pts_half[i]);
            }
            blb_step2_mark("bob_recv_decrypt_block2_output_cts_halfpack");
        }
	}
    else{
        // encode weight once.
        // Phase 5b-fix: ``w`` / ``b`` are MPC FixArrays whose ``data[k]``
        // already carries the fixed-point scale, i.e.
        //   data[k] = signed_extend(real_value * 2^s, ell).
        // The benchmark casts to (int64_t) and CKKS-encodes the integer
        // as a double (silently producing a plaintext that represents
        // ``real_value * 2^s`` rather than ``real_value``). The math
        // downstream then multiplies x_avg by ``gamma * 2^s`` instead of
        // ``gamma``, blowing the LN output up by 2^s (= 2^20).  We undo
        // that here by signed-extending FixArray.data back to int64 and
        // dividing by 2^s before encoding.
        vector<vector<double>> w_matrix(cts_x_flat.size(),vector<double>(slot_count, 0)),b_matrix(cts_x_flat.size(),vector<double>(slot_count, 0));
        vector<Plaintext> tmp_w(cts_x_flat.size()),tmp_b(cts_x_flat.size());
        const double w_inv_scale = std::ldexp(1.0, -w.s);
        const double b_inv_scale = std::ldexp(1.0, -b.s);
        const uint64_t w_mask = (w.ell >= 64) ? ~0ULL : ((1ULL << w.ell) - 1ULL);
        const uint64_t w_sign = 1ULL << (w.ell - 1);
        const uint64_t b_mask = (b.ell >= 64) ? ~0ULL : ((1ULL << b.ell) - 1ULL);
        const uint64_t b_sign = 1ULL << (b.ell - 1);
        #pragma omp parallel for
        for(int i=0;i<(int)cts_x_flat.size();i++){
            for(int j=0;j<(int)slot_count;j++){
                int src_idx;
                if (repack_bsgs) {
                    // slot j = c*image_size + r in column-first packing.
                    // Layer0 enters here as row-major input and must be
                    // mapped to column-block.  Later layers are already in
                    // the no-half column-block slot layout emitted by the
                    // previous layer's Block5 bridge, so re-indexing them as
                    // row-major scrambles both gamma/beta and the activations.
                    if (input_already_col_bsgs) {
                        src_idx = i * (int)slot_count + j;
                    } else {
                        int c = j / image_size;
                        int r = j % image_size;
                        src_idx = r * hidden_d + i * cols_per_ct + c;
                    }
                } else {
                    src_idx = i*slot_count + j;
                }
                uint64_t wv = w.data[src_idx] & w_mask;
                int64_t  ws = (wv & w_sign) ? (int64_t)(wv | (~w_mask)) : (int64_t)wv;
                uint64_t bv = b.data[src_idx] & b_mask;
                int64_t  bs = (bv & b_sign) ? (int64_t)(bv | (~b_mask)) : (int64_t)bv;
                w_matrix[i][j] = (double)ws * w_inv_scale;
                b_matrix[i][j] = (double)bs * b_inv_scale;
            }
        }
        if (const char* env = std::getenv("BLB_CKKS_DEBUG_DUMP")) {
            if (env[0] && env[0] != '0') {
                cout << "[DBG-LN_attn] w.s=" << w.s << " b.s=" << b.s
                     << " w_inv_scale=" << w_inv_scale
                     << " w_matrix[0][0..3]=" << w_matrix[0][0]
                     << "," << w_matrix[0][1] << "," << w_matrix[0][2]
                     << " b_matrix[0][0..3]=" << b_matrix[0][0]
                     << "," << b_matrix[0][1] << "," << b_matrix[0][2]
                     << endl;
            }
        }
	        const bool opt_he12 = blb_opt_he12_enabled_local();
	        const bool block2_strict_graph =
	            blb_block2_strict_graph_enabled_local();
            const bool block2_fused_stage = blb_fused_block2_enabled(layer_id);
	        const int ln2_gamma_scale_log = block2_fused_stage
                ? 15
                : (block2_strict_graph
	            ? 20
	            : blb_env_int("BLB_BLOCK2_GAMMA_HE_SCALE",
	                          opt_he12 ? 20 : he->he_scale));
	        const int ln2_beta_scale_log = block2_fused_stage
                ? 59
                : (block2_strict_graph
	            ? 31
	            : blb_env_int("BLB_BLOCK2_BETA_HE_SCALE",
	                          opt_he12 ? 31 : (3 * he->he_scale - 60)));
	        cout << "[BLB Block2 strict graph] LN2 part2 enabled="
	             << (block2_strict_graph ? 1 : 0)
                 << " fused_stage=" << (block2_fused_stage ? 1 : 0)
	             << " slot=" << slot_count
	             << " inv_std/x_minus_mean=2^" << he->he_scale
	             << ", gamma=2^" << ln2_gamma_scale_log
	             << ", beta=2^" << ln2_beta_scale_log
                 << ", ctct=2^" << (2 * he->he_scale)
                 << ", gamma product=2^"
                 << (2 * he->he_scale + ln2_gamma_scale_log)
                 << (block2_fused_stage
                     ? " no-rescale->2^59"
                     : "->rescale->2^31")
	             << endl;
        #pragma omp parallel for
        for(int i=0;i<cts_x_flat.size();i++){
            he->encoder->encode(w_matrix[i], he->context->first_parms_id(),
                                pow(2, ln2_gamma_scale_log), tmp_w[i]);
            he->encoder->encode(b_matrix[i], he->context->first_parms_id(), pow(2, ln2_beta_scale_log), tmp_b[i]);
        }
        blb_step2_mark("alice_encode_gamma_beta_plaintexts");
        // VERIFY-LN: dump first 8 slots of tmp_w[0] (gamma) and tmp_b[0] (beta)
        if (const char* env = std::getenv("BLB_VERIFY_LN_PART2")) {
            if (env[0] && env[0] != '0') {
                std::vector<double> dec_w(degree/2, 0.0), dec_b(degree/2, 0.0);
                he->encoder->decode(tmp_w[0], dec_w);
                he->encoder->decode(tmp_b[0], dec_b);
                double absmx_w=0, absmx_b=0;
                for (auto v : dec_w) if (std::abs(v)>absmx_w) absmx_w=std::abs(v);
                for (auto v : dec_b) if (std::abs(v)>absmx_b) absmx_b=std::abs(v);
                cout << "[VERIFY-LN] L" << layer_id
                     << " (party=" << party
                     << ") tmp_w[0] (gamma) abs-max=" << absmx_w
                     << " slots[0..7]:";
                for (int j = 0; j < 8; j++) cout << " " << dec_w[j];
                cout << endl;
                cout << "[VERIFY-LN] L" << layer_id
                     << " (party=" << party
                     << ") tmp_b[0] (beta)  abs-max=" << absmx_b
                     << " slots[0..7]:";
                for (int j = 0; j < 8; j++) cout << " " << dec_b[j];
                cout << endl;
                std::vector<double> dec_sig(degree/2, 0.0);
                he->encoder->decode(pts_sigma_flat[0], dec_sig);
                double absmx_sig=0, sm_sig=0;
                for (auto v : dec_sig) { if (std::abs(v)>absmx_sig) absmx_sig=std::abs(v); sm_sig+=v; }
                cout << "[VERIFY-LN] L" << layer_id
                     << " (party=" << party
                     << ") pts_sigma_flat[0] decoded LOCALLY (this party only)"
                     << " abs-max=" << absmx_sig
                     << " mean=" << (sm_sig/dec_sig.size())
                     << " slots[0..7]:";
                for (int j = 0; j < 8; j++) cout << " " << dec_sig[j];
                cout << endl;
            }
        }
        start = high_resolution_clock::now();
        if (no_half_pack) {
            // ----- Plan A: recv ALL num_cts cts directly, no complex unpack -----
            recv_encrypted_vector(he->context, io, cts_x_flat);
            recv_encrypted_vector(he->context, io, cts_sigma_flat);
        } else {
            recv_encrypted_vector(he->context, io, cts_x_flat_half);
            recv_encrypted_vector(he->context, io, cts_sigma_flat_half);
        }
        this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_step2_mark("alice_recv_x_sigma_cts");
        start = high_resolution_clock::now();
        if (!no_half_pack) {
            // simulate complex encoding (legacy half-pack path)
            #pragma omp parallel for
            for(int i=0;i<cts_x_flat_half.size();i++){
                seal::Ciphertext ct1,ct2;
                seal::Ciphertext tmp,tmp2;
                // x + y*j => x - y*j
                he->evaluator->complex_conjugate(cts_x_flat_half[i], *he->gal_keys, tmp);
                // x + y*j - (x - y*j)*
                // - 2 * y*j
                he->evaluator->sub(tmp, cts_x_flat_half[i], ct1);
                // - 2 * y*j => 2*y
                MulImageUnitInplace(ct1, *he->context);
                // x + y*j + (x - y*j) => 2*x
                he->evaluator->add_inplace(cts_x_flat_half[i], tmp);
                cts_x_flat[i] = cts_x_flat_half[i];
                cts_x_flat[i+cts_x_flat_half.size()] = ct1;

                he->evaluator->complex_conjugate(cts_sigma_flat_half[i], *he->gal_keys, tmp2);
                he->evaluator->sub(tmp2, cts_sigma_flat_half[i], ct2);
                MulImageUnitInplace(ct2, *he->context);
                he->evaluator->add_inplace(cts_sigma_flat_half[i], tmp2);
                cts_sigma_flat[i] = cts_sigma_flat_half[i];
                cts_sigma_flat[i+cts_sigma_flat_half.size()] = ct2;
            }
        }
        cout << "num of input cts:" << cts_x_flat.size()+cts_sigma_flat.size() << endl;
        cout << "bitwidth of input ct:" << cts_x_flat[0].coeff_modulus_size() << endl;
        cout << "recv_encrypted_vector" << endl;
        auto start2 = high_resolution_clock::now();
        // start computation
        auto start_test = high_resolution_clock::now();
        const bool ln2_deep_probe =
            blb_env_int("BLB_VERIFY_LN_PART2_DEEP", 0) != 0;
        const int ln2_probe_ct =
            blb_env_int("BLB_VERIFY_LN_PART2_CT", 0);
        const int ln2_probe_slot =
            blb_env_int("BLB_VERIFY_LN_PART2_SLOT", 0);
        auto dump_ln2_probe_ct =
            [&](int ct_i, const seal::Ciphertext &ct,
                const std::string &tag) {
                if (!ln2_deep_probe || ct_i != ln2_probe_ct) return;
                Plaintext pt_dbg;
                std::vector<double> dec(degree/2, 0.0);
                he->decryptor->decrypt(ct, pt_dbg);
                he->encoder->decode(pt_dbg, dec);
                const int slot_idx =
                    std::max(0, std::min(ln2_probe_slot,
                                         (int)dec.size() - 1));
                double absmx = 0.0;
                int absmx_idx = -1;
                for (int k = 0; k < (int)dec.size(); ++k) {
                    const double av = std::abs(dec[k]);
                    if (av > absmx) {
                        absmx = av;
                        absmx_idx = k;
                    }
                }
                #pragma omp critical
                {
                    cout << "[VERIFY-LN-DEEP] L" << layer_id
                         << " ct" << ct_i << " " << tag
                         << " level=" << ct.coeff_modulus_size()
                         << " scale=2^" << log2(ct.scale())
                         << " slot" << slot_idx << "=" << dec[slot_idx]
                         << " absmx=" << absmx
                         << " absmx_idx=" << absmx_idx
                         << endl;
                }
            };
        auto dump_ln2_probe_pt =
            [&](int ct_i, const seal::Plaintext &pt,
                const std::string &tag) {
                if (!ln2_deep_probe || ct_i != ln2_probe_ct) return;
                std::vector<double> dec(degree/2, 0.0);
                he->encoder->decode(pt, dec);
                const int slot_idx =
                    std::max(0, std::min(ln2_probe_slot,
                                         (int)dec.size() - 1));
                double absmx = 0.0;
                int absmx_idx = -1;
                for (int k = 0; k < (int)dec.size(); ++k) {
                    const double av = std::abs(dec[k]);
                    if (av > absmx) {
                        absmx = av;
                        absmx_idx = k;
                    }
                }
                #pragma omp critical
                {
                    cout << "[VERIFY-LN-DEEP] L" << layer_id
                         << " ct" << ct_i << " " << tag
                         << " pt_scale=2^" << log2(pt.scale())
                         << " slot" << slot_idx << "=" << dec[slot_idx]
                         << " absmx=" << absmx
                         << " absmx_idx=" << absmx_idx
                         << endl;
                }
            };
        // ---------------------------------------------------------------
        // BLB_VERIFY_LN_PART2: pre-chain peek at cts_x_flat[0]. This
        // ciphertext has just been recovered via the complex_conjugate
        // unpack, so it represents Bob's share of x in CKKS slot order
        // (BEFORE Alice mixes in her share via add_plain). Decoding it
        // tells us whether the ct received from Bob is sane and lets us
        // separate "input ct already broken" from "multiply chain broke it".
        // ---------------------------------------------------------------
        if (const char* env = std::getenv("BLB_VERIFY_LN_PART2")) {
            if (env[0] && env[0] != '0') {
                Plaintext pt_dbg;
                he->decryptor->decrypt(cts_x_flat[0], pt_dbg);
                std::vector<double> dec(degree/2, 0.0);
                he->encoder->decode(pt_dbg, dec);
                cout << "[VERIFY-LN] L" << layer_id
                     << " cts_x_flat[0] BEFORE add_plain (just complex-unpacked)"
                     << " (parms_lvl=" << cts_x_flat[0].coeff_modulus_size()
                     << ", scale=2^" << log2(cts_x_flat[0].scale())
                     << ") slots[0..15]:";
                for (int j = 0; j < 16; j++) cout << " " << dec[j];
                cout << endl;
                double absmx=0, sm=0;
                for (auto v : dec) { if (std::abs(v)>absmx) absmx=std::abs(v); sm+=v; }
                cout << "[VERIFY-LN] L" << layer_id
                     << " cts_x_flat[0] BEFORE add_plain abs-max=" << absmx
                     << " mean=" << (sm/dec.size()) << endl;
            }
        }
        #pragma omp parallel for
        for(int i=0;i<cts_x_flat.size();i++){
            /*
                Strict Block2 graph:
                  x_minus_mean:31 * inv_std:31 -> 62
                  * gamma:20 -> 82, black-node rescale(drop 51) -> 31
                  + beta encoded at 2^31.
            */
            Plaintext x_share_pt = pts_x_flat_avg[i];
            Plaintext sigma_share_pt = pts_sigma_flat[i];
            if (x_share_pt.parms_id() != cts_x_flat[i].parms_id()) {
                he->evaluator->mod_switch_to_inplace(
                    x_share_pt, cts_x_flat[i].parms_id());
            }
            if (sigma_share_pt.parms_id() !=
                cts_sigma_flat[i].parms_id()) {
                he->evaluator->mod_switch_to_inplace(
                    sigma_share_pt, cts_sigma_flat[i].parms_id());
            }
            x_share_pt.scale() = cts_x_flat[i].scale();
            sigma_share_pt.scale() = cts_sigma_flat[i].scale();
            dump_ln2_probe_pt(i, x_share_pt, "x_share_pt before add");
            dump_ln2_probe_pt(i, sigma_share_pt, "sigma_share_pt before add");
            dump_ln2_probe_ct(i, cts_x_flat[i], "x ct before add");
            dump_ln2_probe_ct(i, cts_sigma_flat[i], "sigma ct before add");
            he->evaluator->add_plain_inplace(cts_x_flat[i], x_share_pt);
            he->evaluator->add_plain_inplace(cts_sigma_flat[i],
                                             sigma_share_pt);
            if (opt_he12 &&
                blb_env_int("BLB_BLOCK2_PREDROP_TAIL", 0) != 0) {
                // The reduced Block2 chain keeps a 60-bit tail/special prime
                // at encryption time.  Drop it before the LN_part2
                // multiply chain so the later 82 -> 31 rescale consumes the
                // intended 51-bit prime from the user's schedule.
                he->evaluator->mod_switch_to_next_inplace(cts_x_flat[i]);
                he->evaluator->mod_switch_to_next_inplace(cts_sigma_flat[i]);
            }
            dump_ln2_probe_ct(i, cts_x_flat[i], "x ct after add");
            dump_ln2_probe_ct(i, cts_sigma_flat[i], "sigma ct after add");
            if (const char* env_stop_ln2 =
                    std::getenv("BLB_STOP_AFTER_LN2_HANDOFF")) {
                const int stop_probe_ct =
                    blb_env_int("BLB_VERIFY_LN_PART2_CT", 0);
                if (env_stop_ln2[0] && env_stop_ln2[0] != '0' &&
                    i == stop_probe_ct) {
                    cout << "[VERIFY-LN] BLB_STOP_AFTER_LN2_HANDOFF=1; "
                         << "exiting after LNpart2 x/sigma HE handoff "
                         << "add_plain probe ct=" << i << endl;
                    std::exit(0);
                }
            }
            if (i == 0) {
                if (const char* env = std::getenv("BLB_VERIFY_LN_PART2")) {
                    if (env[0] && env[0] != '0') {
                        Plaintext pt_dbg_sig;
                        he->decryptor->decrypt(cts_sigma_flat[i], pt_dbg_sig);
                        std::vector<double> dec_sig(degree/2, 0.0);
                        he->encoder->decode(pt_dbg_sig, dec_sig);
                        double absmx_s=0, sm_s=0;
                        for (auto v : dec_sig) { if (std::abs(v)>absmx_s) absmx_s=std::abs(v); sm_s+=v; }
                        #pragma omp critical
                        {
                            cout << "[VERIFY-LN] L" << layer_id
                                 << " cts_sigma_flat[0] AFTER add_plain"
                                 << " (scale=2^" << log2(cts_sigma_flat[i].scale())
                                 << ") abs-max=" << absmx_s
                                 << " mean=" << (sm_s/dec_sig.size()) << " slots[0..7]:";
                            for (int j = 0; j < 8; j++) cout << " " << dec_sig[j];
                            cout << endl;
                        }
                    }
                }
            }
            // VERIFY-LN: post-add_plain peek for i==0. cts_x_flat[0]
            // should now encode (2*Bob + Alice) which equals (Bob + x_real)
            // — i.e. STILL has Bob's share as a noise mask. So decoded
            // values are NOT x_real, they're random in [-Q/2, Q/2). The
            // expected behaviour of the multiply chain is to MASK x_real,
            // and only after Bob receives the masked output does the
            // ckks_to_mpc protocol unmask.
            if (i == 0) {
                if (const char* env = std::getenv("BLB_VERIFY_LN_PART2")) {
                    if (env[0] && env[0] != '0') {
                        Plaintext pt_dbg;
                        he->decryptor->decrypt(cts_x_flat[i], pt_dbg);
                        std::vector<double> dec(degree/2, 0.0);
                        he->encoder->decode(pt_dbg, dec);
                        double absmx=0, sm=0;
                        for (auto v : dec) { if (std::abs(v)>absmx) absmx=std::abs(v); sm+=v; }
                        #pragma omp critical
                        {
                            cout << "[VERIFY-LN] L" << layer_id
                                 << " cts_x_flat[0] AFTER add_plain (Bob+Alice in slot domain)"
                                 << " (scale=2^" << log2(cts_x_flat[i].scale())
                                 << ") abs-max=" << absmx
                                 << " mean=" << (sm/dec.size()) << " slots[0..15]:";
                            for (int j = 0; j < 16; j++) cout << " " << dec[j];
                            cout << endl;
                        }
                    }
                }
            }
            he->evaluator->multiply_inplace(cts_x_flat[i], cts_sigma_flat[i]);
            dump_ln2_probe_ct(i, cts_x_flat[i], "after mult sigma pre-relin");
            if (i == 0) {
                if (const char* env = std::getenv("BLB_VERIFY_LN_PART2")) {
                    if (env[0] && env[0] != '0') {
                        Plaintext pt_dbg_xs;
                        he->decryptor->decrypt(cts_x_flat[i], pt_dbg_xs);
                        std::vector<double> dec_xs(degree/2, 0.0);
                        he->encoder->decode(pt_dbg_xs, dec_xs);
                        double absmx_xs=0;
                        for (auto v : dec_xs) if (std::abs(v)>absmx_xs) absmx_xs=std::abs(v);
                        #pragma omp critical
                        {
                            cout << "[VERIFY-LN] L" << layer_id
                                 << " cts_x_flat[0] AFTER mult(sigma)"
                                 << " (scale=2^" << log2(cts_x_flat[i].scale())
                                 << ") abs-max=" << absmx_xs
                                 << " slots[0..7]:";
                            for (int j = 0; j < 8; j++) cout << " " << dec_xs[j];
                            cout << endl;
                        }
                    }
                }
            }
	            he->evaluator->relinearize_inplace(cts_x_flat[i], *he->relin_keys);
                if (block2_fused_stage) {
                    cts_x_flat[i].scale() =
                        std::pow(2.0, 2 * he->he_scale);
                } else if (!opt_he12) {
	                he->evaluator->rescale_to_next_inplace(cts_x_flat[i]);
	            }
            dump_ln2_probe_ct(i, cts_x_flat[i], "after relin/rescale policy");

            Plaintext weight_pt = tmp_w[i];
            if (weight_pt.parms_id() != cts_x_flat[i].parms_id()) {
                he->evaluator->mod_switch_to_inplace(
                    weight_pt, cts_x_flat[i].parms_id());
            }
            dump_ln2_probe_pt(i, weight_pt, "gamma_pt before multiply");
	            he->evaluator->multiply_plain_inplace(cts_x_flat[i], weight_pt);
	            dump_ln2_probe_ct(i, cts_x_flat[i], "after mult gamma pre-rescale");
	            if (block2_fused_stage) {
                    cts_x_flat[i].scale() = pow(2, 59);
                } else if (opt_he12) {
	                he->evaluator->rescale_to_next_inplace(cts_x_flat[i]);
	                cts_x_flat[i].scale() = pow(2, 31);
	            }
            dump_ln2_probe_ct(i, cts_x_flat[i], "after gamma rescale policy");
            if (i == 0) {
                if (const char* env = std::getenv("BLB_VERIFY_LN_PART2")) {
                    if (env[0] && env[0] != '0') {
                        Plaintext pt_dbg_xw;
                        he->decryptor->decrypt(cts_x_flat[i], pt_dbg_xw);
                        std::vector<double> dec_xw(degree/2, 0.0);
                        he->encoder->decode(pt_dbg_xw, dec_xw);
                        double absmx_xw=0;
                        for (auto v : dec_xw) if (std::abs(v)>absmx_xw) absmx_xw=std::abs(v);
                        #pragma omp critical
                        {
                            cout << "[VERIFY-LN] L" << layer_id
                                 << " cts_x_flat[0] AFTER mult_plain(w)"
                                 << " (scale=2^" << log2(cts_x_flat[i].scale())
                                 << ") abs-max=" << absmx_xw
                                 << " slots[0..7]:";
                            for (int j = 0; j < 8; j++) cout << " " << dec_xw[j];
                            cout << endl;
                        }
                    }
                }
            }
            // cout << "cts_x_flat.scale(): " << log2(cts_x_flat[i].scale()) << endl;
            // cout << "tmp_b.scale(): " << log2(tmp_b[i].scale()) << endl;
            Plaintext bias_pt = tmp_b[i];
            if (bias_pt.parms_id() != cts_x_flat[i].parms_id()) {
                he->evaluator->mod_switch_to_inplace(
                    bias_pt, cts_x_flat[i].parms_id());
            }
            bias_pt.scale() = cts_x_flat[i].scale();
            dump_ln2_probe_pt(i, bias_pt, "beta_pt before add");
            he->evaluator->add_plain_inplace(cts_x_flat[i], bias_pt);
            dump_ln2_probe_ct(i, cts_x_flat[i], "after beta add");
            // cout << "cts_x_flat.scale(): " << cts_x_flat[i].scale() << endl;
        }
        cout << "*w+b time:" << ((high_resolution_clock::now() - start_test)).count()/1e+9 << endl;
        blb_step2_mark("alice_ln2_he_chain_x_sigma_gamma_beta");
        // exit(0);
        cout << "scale:" << log2(cts_x_flat[0].scale()) << endl;
        cout << "(x_avg * sigma) * w + b done" << endl;
        // ---------------------------------------------------------------
        // BLB_VERIFY_LN_PART2: per-op correctness diagnostic. Decrypt
        // cts_x_flat[0] right after the LN-part2 multiply chain
        //   ct = (Enc(x_avg) * gamma) * sigma + beta
        // and dump the first 16 slot values. For layer 0 the LN is the
        // (identity) embedding-LN already applied by the HF preprocessor,
        // so gamma=1, sigma_inv=1, beta=0 (skip_sqrt=1 path) and the slot
        // values must match x_flat_avg[0..15] revealed by debug_reveal_stats
        // ("step1 OUT x_flat_avg") within ~1 LSB.  Any non-trivial scaling
        // (e.g. 2x, 1/2x, 2^k) here pinpoints the multiply chain as the
        // bug, isolated from BSGS.
        // ---------------------------------------------------------------
        if (const char* env = std::getenv("BLB_VERIFY_LN_PART2")) {
            if (env[0] && env[0] != '0') {
                Plaintext pt_dbg;
                he->decryptor->decrypt(cts_x_flat[0], pt_dbg);
                std::vector<double> dec(degree/2, 0.0);
                he->encoder->decode(pt_dbg, dec);
                cout << "[VERIFY-LN] L" << layer_id
                     << " cts_x_flat[0] AFTER (x*w*sigma + b) chain"
                     << " (parms_lvl=" << cts_x_flat[0].coeff_modulus_size()
                     << ", scale=2^" << log2(cts_x_flat[0].scale())
                     << ") slots[0..15]:";
                for (int j = 0; j < 16; j++) cout << " " << dec[j];
                cout << endl;
                double dec_absmax = 0.0, dec_sum = 0.0;
                for (size_t j = 0; j < dec.size(); j++) {
                    if (std::abs(dec[j]) > dec_absmax) dec_absmax = std::abs(dec[j]);
                    dec_sum += dec[j];
                }
                cout << "[VERIFY-LN] L" << layer_id
                     << " cts_x_flat[0] decoded abs-max=" << dec_absmax
                     << " mean=" << (dec_sum / dec.size()) << endl;
            }
        }
        if (const char* env_xdump = std::getenv("BLB_DUMP_X_SLOTS")) {
            if (env_xdump[0] && env_xdump[0] != '0') {
                std::ofstream xdump(env_xdump, std::ios::trunc);
                xdump.precision(17);
                for (int i = 0; i < (int)cts_x_flat.size(); i++) {
                    Plaintext pt_dbg;
                    he->decryptor->decrypt(cts_x_flat[i], pt_dbg);
                    std::vector<double> dec(degree/2, 0.0);
                    he->encoder->decode(pt_dbg, dec);
                    xdump << "L" << layer_id << " X ct" << i;
                    for (double v : dec) xdump << ' ' << v;
                    xdump << '\n';
                }
                cout << "[VERIFY-LN] L" << layer_id
                     << " BLB_DUMP_X_SLOTS wrote " << cts_x_flat.size()
                     << " cts to " << env_xdump << endl;
                xdump.close();
                if (const char* env_stop_x = std::getenv("BLB_STOP_AFTER_X_DUMP")) {
                    if (env_stop_x[0] && env_stop_x[0] != '0') {
                        std::exit(0);
                    }
                }
            }
        }
        // ---------------------------------------------------------------
        // BLB_VERIFY_LN_PART2_SHARES (Plan B): see matching BOB block.
        // ALICE sends a snapshot of the post-chain cts_x_flat over to
        // BOB so he can decrypt; both then call ckks_to_mpc with the
        // appropriate plaintext setup (ALICE encodes zeros at the
        // matching scale/parms) to obtain MPC shares at (2^bitwidth, s).
        // ``send_encrypted_vector`` only serialises the cts (does not
        // mutate them) so cts_x_flat remains intact for linear_1.
        // ---------------------------------------------------------------
        if (const char* env_dbg = std::getenv("BLB_VERIFY_LN_PART2_SHARES")) {
            if (env_dbg[0] && env_dbg[0] != '0') {
                // ALICE-side: snapshot cts_x_flat into a deep copy and
                // bring it down to parms_lvl=1 with a scale that fits
                // in a single prime so BOB's ckks_intt (which only
                // honours the bottom 64-bit CRT limb -- see
                // he.cpp::ckks_intt) recovers the correct value
                // without multi-prime CRT wrap.
                //
                // Pre-state: scale=2^scale_pre, parms_lvl=L (e.g. 2^72,
                // L=5 with primes p1..p5).  rescale_to_next once drops
                // the largest prime and divides scale by it (2^72/2^60
                // ~= 2^12), giving parms_lvl=L-1.  We then mod_switch
                // until only the bottom prime remains, keeping scale
                // unchanged.
                //
                // The original cts_x_flat is left intact for linear_1.
                vector<Ciphertext> ln_diag_cts(num_cts);
                #pragma omp parallel for
                for (int i = 0; i < (int)num_cts; i++) {
                    ln_diag_cts[i] = cts_x_flat[i];
                    he->evaluator->rescale_to_next_inplace(ln_diag_cts[i]);
                    auto cd_ptr = he->context->get_context_data(ln_diag_cts[i].parms_id());
                    while (cd_ptr->next_context_data()) {
                        he->evaluator->mod_switch_to_next_inplace(ln_diag_cts[i]);
                        cd_ptr = he->context->get_context_data(ln_diag_cts[i].parms_id());
                    }
                }
                cout << "[VERIFY-LN-SHARES ALICE] L" << layer_id
                     << " ln_diag_cts after rescale+mod_switch: parms_lvl="
                     << he->context->get_context_data(ln_diag_cts[0].parms_id())->chain_index() + 1
                     << " scale=2^" << log2(ln_diag_cts[0].scale()) << endl;
                send_encrypted_vector(io, ln_diag_cts);
                vector<Plaintext> ln_diag_pts(num_cts);
                #pragma omp parallel for
                for (int i = 0; i < (int)num_cts; i++) {
                    vector<double> zero_vec(degree/2, 0.0);
                    Plaintext tmp;
                    he->encoder->encode(
                        zero_vec,
                        ln_diag_cts[i].parms_id(),
                        ln_diag_cts[i].scale(),
                        tmp);
                    ln_diag_pts[i] = tmp;
                }
                cout << "[VERIFY-LN-SHARES ALICE] L" << layer_id
                     << " ln_diag_pts[0] AFTER mod_switch_to_lvl1 (parms_lvl="
                     << he->context->get_context_data(ln_diag_pts[0].parms_id())->chain_index() + 1
                     << ", scale=2^" << log2(ln_diag_pts[0].scale())
                     << ") -> calling ckks_to_mpc with bit_out=" << bitwidth
                     << " s_out=" << s << " half=false" << endl;
                auto alice_shares = ckks_to_mpc(
                    ln_diag_pts, degree,
                    he->get_Q(ln_diag_pts[0]),
                    bitwidth, s, he, false);
                uint64_t mask_dbg = (bitwidth >= 64) ? ~0ULL : ((1ULL << bitwidth) - 1ULL);
                cout << "[VERIFY-LN-SHARES ALICE] L" << layer_id
                     << " alice_share[0][0..7]={";
                for (int j = 0; j < 8 && j < (int)alice_shares[0].size(); j++) {
                    cout << (alice_shares[0][j] & mask_dbg);
                    if (j < 7) cout << ",";
                }
                cout << "}" << endl;
                cout << "[VERIFY-LN-SHARES ALICE] L" << layer_id
                     << " input vec_x_flat_avg[0][0..7]={";
                for (int j = 0; j < 8 && j < (int)vec_x_flat_avg[0].size(); j++) {
                    cout << (vec_x_flat_avg[0][j] & mask_dbg);
                    if (j < 7) cout << ",";
                }
                cout << "}" << endl;
                // Local check across all slots: count slots where the share
                // sum == input share (mod 2^bitwidth) up to a small window
                // of LSB tolerance. Note: this needs BOB's share which
                // ALICE doesn't have. We can however compute "how many
                // slots equal vec_x_flat_avg[0][j]" if BOB happened to
                // hold zero (the common L0 setup in run_inference_loop).
                int cnt_match_zero_bob = 0;
                int cnt_match_full_input = 0;
                for (size_t j = 0; j < alice_shares[0].size() && j < vec_x_flat_avg[0].size(); j++) {
                    uint64_t a = alice_shares[0][j] & mask_dbg;
                    uint64_t inp = vec_x_flat_avg[0][j] & mask_dbg;
                    if (a == 0) cnt_match_zero_bob++;
                    if (a == inp) cnt_match_full_input++;
                }
                cout << "[VERIFY-LN-SHARES ALICE] L" << layer_id
                     << " (slot-stats) #(alice_share==0)=" << cnt_match_zero_bob
                     << " #(alice_share==input)=" << cnt_match_full_input
                     << " /total=" << alice_shares[0].size() << endl;
            }
        }
        if (block4_real_residual && !block4_mpc_residual) {
            // LNpart2's output is also the attention residual. It still lives
            // in Block2's HE chain.  Do not first rescale it to a tiny scale
            // such as 2^12: the residual branch is later converted through
            // CKKS->MPC, and low HE scale amplifies the rescale/conversion
            // error.  Prepare the residual at a sufficiently large HE scale
            // first, then pure-mod-switch to the single-prime level required by
            // BLB's ckks_intt path.
            residual_cts = cts_x_flat;
            if (party == sci::ALICE) {
                if (const char* env_pre_dump =
                        std::getenv("BLB_DUMP_LNPART2_RESIDUAL_HE_PREP_SLOTS")) {
                    if (env_pre_dump[0]) {
                        std::ofstream pdump(env_pre_dump, std::ios::trunc);
                        pdump.precision(17);
                        for (int i = 0; i < (int)residual_cts.size(); i++) {
                            Plaintext pt_dbg;
                            he->decryptor->decrypt(residual_cts[i], pt_dbg);
                            std::vector<double> dec(he->num_slots, 0.0);
                            he->encoder->decode(pt_dbg, dec);
                            pdump << "L" << layer_id << " residual_pre ct" << i
                                  << " scale_log="
                                  << std::log2(residual_cts[i].scale())
                                  << " level="
                                  << residual_cts[i].coeff_modulus_size();
                            for (double v : dec) pdump << ' ' << v;
                            pdump << '\n';
                        }
                        cout << "[BLB residual] L" << layer_id
                             << " BLB_DUMP_LNPART2_RESIDUAL_HE_PREP_SLOTS wrote "
                             << residual_cts.size() << " cts to "
                             << env_pre_dump << endl;
                    }
                }
            }
            const int residual_ckks2mpc_target_scale = blb_env_int(
                "BLB_BLOCK2_LNPART2_RESIDUAL_CKKS2MPC_SCALE", 32);
            const int residual_ckks2mpc_min_safe_scale = blb_env_int(
                "BLB_BLOCK2_LNPART2_RESIDUAL_MIN_SAFE_SCALE", 25);
            #pragma omp parallel for
            for (int i = 0; i < (int)residual_cts.size(); i++) {
                const int before_scale = blb_scale_log2_round(residual_cts[i]);
                const bool needs_scale_prepare =
                    before_scale > residual_ckks2mpc_target_scale ||
                    before_scale < residual_ckks2mpc_min_safe_scale;
                if (needs_scale_prepare) {
                    const bool ok = blb_upscale_then_rescale_to(
                        he, residual_cts[i],
                        residual_ckks2mpc_target_scale,
                        "block2_lnpart2_residual_ckks2mpc_l" +
                            std::to_string(layer_id),
                        i == 0);
                    if (!ok) {
                        #pragma omp critical
                        {
                            cerr << "[BLB residual] L" << layer_id
                                 << " failed to prepare LNpart2 residual "
                                 << "for CKKS->MPC: ct=" << i
                                 << " before_scale=2^" << before_scale
                                 << " target=2^"
                                 << residual_ckks2mpc_target_scale << endl;
                        }
                        std::exit(1);
                    }
                }
                auto cd_ptr =
                    he->context->get_context_data(residual_cts[i].parms_id());
                while (cd_ptr->next_context_data()) {
                    he->evaluator->mod_switch_to_next_inplace(residual_cts[i]);
                    cd_ptr =
                        he->context->get_context_data(residual_cts[i].parms_id());
                }
            }
            cout << "[BLB residual] L" << layer_id
                 << " LNpart2 residual mod-switched to level="
                 << residual_cts[0].coeff_modulus_size()
                 << " scale=2^" << log2(residual_cts[0].scale())
                 << " before CKKS->MPC"
                 << " (target_safe_scale=2^"
                 << residual_ckks2mpc_target_scale
                 << ", min_safe_scale=2^"
                 << residual_ckks2mpc_min_safe_scale << ")" << endl;
            if (party == sci::ALICE) {
                if (const char* env_rdump =
                        std::getenv("BLB_DUMP_LNPART2_RESIDUAL_HE_SLOTS")) {
                    if (env_rdump[0]) {
                        std::ofstream rdump(env_rdump, std::ios::trunc);
                        rdump.precision(17);
                        for (int i = 0; i < (int)residual_cts.size(); i++) {
                            Plaintext pt_dbg;
                            he->decryptor->decrypt(residual_cts[i], pt_dbg);
                            std::vector<double> dec(he->num_slots, 0.0);
                            he->encoder->decode(pt_dbg, dec);
                            rdump << "L" << layer_id << " residual ct" << i
                                  << " scale_log="
                                  << std::log2(residual_cts[i].scale())
                                  << " level="
                                  << residual_cts[i].coeff_modulus_size();
                            for (double v : dec) rdump << ' ' << v;
                            rdump << '\n';
                        }
                        cout << "[BLB residual] L" << layer_id
                             << " BLB_DUMP_LNPART2_RESIDUAL_HE_SLOTS wrote "
                             << residual_cts.size() << " cts to "
                             << env_rdump << endl;
                    }
                }
            }
        }
        vector<Ciphertext> q_k_v = linear.linear_1(
            he,
            cts_x_flat,
            linear.pp_1[layer_id],
            data,
            layer_id
        );
        blb_step2_mark("alice_linear1_qkv_and_qk");
        // ----- BLB streaming release (pp_1) -----
        // pp_1[layer_id] is no longer needed; drop it now to free
        // ~30 GB of CKKS plaintext memory before the rest of the block
        // (which consumes pp_2 in the next call site).
        if (streaming_preprocess && party == sci::ALICE) {
            linear.release_pp_1(layer_id);
            cout << "[stream] released pp_1[" << layer_id << "]" << endl;
        }
        cout << "qkv_scale:" << log2(q_k_v[0].scale()) << endl;
        /*
            before rescale, ct scale=145, Q=(60,55,60)
            after rescale, ct scale=30, Q=(60,)
        */
        cout << "Q:" << log2(he->get_Q(q_k_v[0])) << endl;
        cout << "scale:" << log2(q_k_v[0].scale()) << endl;
        cout << "block 2 time:" << ((high_resolution_clock::now() - start2)).count()/1e+9 << endl;
        PRG128 prg;
        /*
            生成r并计算x-r，这一过程极为复杂，暂时令r=0
        */
        vector<uint64_t> r(q_k_v.size()*he->poly_modulus_degree,0);
        // prg.random_mod_p<uint64_t>(r.data(), dim, linear.he->get_Q());
        cout << "num of output cts:" << q_k_v.size() << endl;
        cout << "bitwidth of output ct:" << q_k_v[0].coeff_modulus_size() << endl;
        this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        // -----------------------------------------------------------
        // BLB_VERIFY_BLOCK2 (ALICE side): send the full ``q_k_v``
        // vector (12 QK^T + 6 V = 18 cts for BERT-base) directly to
        // BOB so he can decrypt and dump per-ct slot values for
        // comparison with the python ground truth (see scripts/
        // dump_block2_ref.py). The legacy half-pack send below is
        // unaffected; this is an additional, debug-only channel.
        // -----------------------------------------------------------
        if (const char* env_b2 = std::getenv("BLB_VERIFY_BLOCK2")) {
            int target_layer = blb_env_int("BLB_VERIFY_BLOCK2_LAYER",
                                           layer_id);
            if (env_b2[0] && env_b2[0] != '0' &&
                target_layer == layer_id) {
                cout << "[VERIFY-BLOCK2 ALICE] L" << layer_id
                     << " sending all " << q_k_v.size() << " cts (full QK^T + V) to BOB"
                     << " parms_lvl=" << q_k_v[0].coeff_modulus_size()
                     << " scale=2^" << log2(q_k_v[0].scale()) << endl;
                send_encrypted_vector(io, q_k_v);
                if (const char* env_stop = std::getenv("BLB_STOP_AFTER_BLOCK2")) {
                    if (env_stop[0] && env_stop[0] != '0') {
                        cout << "[VERIFY-BLOCK2 ALICE] BLB_STOP_AFTER_BLOCK2=1; exiting after debug send"
                             << endl;
                        std::exit(0);
                    }
                }
            }
        }
        start = high_resolution_clock::now();
        if (no_half_pack) {
            cout << "[BLB_DISABLE_HALF_PACK=1] layer_norm_part2_attention: "
                 << "sending full QK^T+V output #cts=" << q_k_v.size()
                 << endl;
            output_cts = q_k_v;
            if (block4_real_residual && !block4_mpc_residual) {
                output_cts.insert(output_cts.end(),
                                  residual_cts.begin(), residual_cts.end());
                cout << "[BLB residual] L" << layer_id
                     << " appended residual cts to Block2 output: qk="
                     << qk_out_cts << ", v=" << v_out_cts
                     << ", residual=" << residual_cts.size()
                     << ", total=" << output_cts.size() << endl;
            }
            // QK^T has already consumed the BLB rescale chain and is at a
            // single-prime level. V is still the ct-pt output and may be on
            // a short branch with an unsafe CKKS scale for the subsequent
            // CKKS->MPC decode.  Prepare only the V payload at a safe scale,
            // mirroring the residual handoff above, then pure-mod-switch all
            // non-QK outputs to the single-prime level required by ckks_to_mpc.
            const bool prepare_v_for_ckks2mpc =
                blb_env_int("BLB_BLOCK2_V_CKKS2MPC_SAFE", 1) != 0;
            const int v_ckks2mpc_target_scale =
                blb_env_int("BLB_BLOCK2_V_CKKS2MPC_SCALE", 32);
            const int v_ckks2mpc_min_safe_scale =
                blb_env_int("BLB_BLOCK2_V_CKKS2MPC_MIN_SAFE_SCALE", 25);
            if (prepare_v_for_ckks2mpc && v_out_cts > 0) {
                #pragma omp parallel for
                for (int i = qk_out_cts; i < qk_out_cts + v_out_cts; i++) {
                    const int before_scale = blb_scale_log2_round(output_cts[i]);
                    const bool needs_scale_prepare =
                        before_scale > v_ckks2mpc_target_scale ||
                        before_scale < v_ckks2mpc_min_safe_scale;
                    if (needs_scale_prepare) {
                        const bool ok = blb_upscale_then_rescale_to(
                            he, output_cts[i],
                            v_ckks2mpc_target_scale,
                            "block2_v_ckks2mpc_l" +
                                std::to_string(layer_id),
                            i == qk_out_cts);
                        if (!ok) {
                            #pragma omp critical
                            {
                                cerr << "[BLB V] L" << layer_id
                                     << " failed to prepare V for CKKS->MPC:"
                                     << " ct=" << (i - qk_out_cts)
                                     << " before_scale=2^" << before_scale
                                     << " target=2^"
                                     << v_ckks2mpc_target_scale << endl;
                            }
                            std::exit(1);
                        }
                    }
                }
                cout << "[BLB V] L" << layer_id
                     << " V CKKS->MPC safe-scale prepare enabled"
                     << " target=2^" << v_ckks2mpc_target_scale
                     << " min_safe=2^" << v_ckks2mpc_min_safe_scale
                     << " first_v_scale=2^"
                     << blb_scale_log2_round(output_cts[qk_out_cts])
                     << " first_v_level="
                     << output_cts[qk_out_cts].coeff_modulus_size()
                     << endl;
            }
            for (int i = qk_out_cts; i < (int)output_cts.size(); i++) {
                auto cd_ptr =
                    he->context->get_context_data(output_cts[i].parms_id());
                while (cd_ptr->next_context_data()) {
                    he->evaluator->mod_switch_to_next_inplace(output_cts[i]);
                    cd_ptr =
                        he->context->get_context_data(output_cts[i].parms_id());
                }
            }
            send_encrypted_vector(io, output_cts);
            blb_step2_mark("alice_send_block2_output_cts");
        } else {
            for(int i=0;i<output_cts_half.size();i++){
                output_cts_half[i] = q_k_v[i];
            }
            send_encrypted_vector(io, output_cts_half);
            blb_step2_mark("alice_send_block2_output_cts_halfpack");
        }
        this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        start = high_resolution_clock::now();
        if (no_half_pack) {
            #pragma omp parallel for
            for(int i=0;i<(int)output_pts.size();i++){
                vector<double> pod_matrix(degree/2, 0.0);
                Plaintext tmp;
                he->encoder->encode(pod_matrix, output_cts[i].parms_id(),
                                    output_cts[i].scale(), tmp);
                output_pts[i] = tmp;
            }
            blb_step2_mark("alice_prepare_zero_output_pts");
        } else {
            #pragma omp parallel for
            for(int i=0;i<output_cts_half.size();i++){
                vector<double> pod_matrix(degree/2, 0.0);
                Plaintext tmp;
                he->encoder->encode(pod_matrix, q_k_v[i].parms_id(), q_k_v[i].scale(), tmp);
                output_pts_half[i] = tmp;
            }
            blb_step2_mark("alice_prepare_zero_output_pts_halfpack");
        }
        this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    }
    start = high_resolution_clock::now();
    this->ct_transfer_comm += this->get_comm();
    this->ct_transfer_round += this->get_round();
    // cout << "send and receive comm:" << this->get_comm() << endl;
    // cout << "send and receive round:" << this->get_round() << endl;
    // he->print_parameters(he->context->get_context_data(output_pts[0].parms_id())->parms());
    vector<vector<HE_CKKS::scalar_t>> output_vector;
    const int block23_out_ell = blb_block23_ell();
    const int block23_out_s = blb_block23_scale();
    const int block34_out_ell = blb_block34_ell();
    const int block34_out_s = blb_block34_scale();
    const int block2_decode_ell =
        blb_env_int("BLB_BLOCK2_DECODE_ELL",
                    std::max(40, std::max(block23_out_ell,
                                          block34_out_ell)));
    const int block2_decode_s =
        blb_env_int("BLB_BLOCK2_DECODE_SCALE",
                    std::max(20, std::max(block23_out_s,
                                          block34_out_s)));
    const int residual_decode_ell =
        blb_env_int("BLB_BLOCK2_RESIDUAL_DECODE_ELL",
                    std::max(block2_decode_ell, 58));
    const int residual_decode_s =
        blb_env_int("BLB_BLOCK2_RESIDUAL_DECODE_SCALE",
                    block2_decode_s);
    cout << "[BLB BLOCK2 OUT] ckks_to_mpc target (ell="
         << block23_out_ell << ", s=" << block23_out_s
         << ") for QK/Block2->3, (ell=" << block34_out_ell
         << ", s=" << block34_out_s << ") for V/residual/Block3->4"
         << ", decode first at (ell=" << block2_decode_ell
         << ", s=" << block2_decode_s
         << "), residual decode first at (ell=" << residual_decode_ell
         << ", s=" << residual_decode_s
         << "), conversion ell_ext=" << blb_mpc_ext_ell(block2_decode_ell)
         << endl;
    if (no_half_pack) {
        vector<Plaintext> qk_pts(output_pts.begin(),
                                 output_pts.begin() + qk_out_cts);
        vector<Plaintext> v_pts(output_pts.begin() + qk_out_cts,
                                output_pts.begin() + qk_out_cts + v_out_cts);
        const bool merge_block2_ckks2mpc =
            blb_env_int("BLB_BLOCK2_CKKS2MPC_MERGE_OUTPUTS", 0) != 0;
        auto same_q_for = [&](const vector<Plaintext> &pts) {
            if (pts.empty()) return true;
            const uint64_t q0 = he->get_Q(pts[0]);
            for (const auto &pt : pts) {
                if (he->get_Q(pt) != q0) return false;
            }
            return true;
        };
        vector<vector<HE_CKKS::scalar_t>> qk_vector;
        vector<vector<HE_CKKS::scalar_t>> v_vector;
        vector<vector<HE_CKKS::scalar_t>> residual_vector;
        bool merged_block2_outputs = false;
        if (merge_block2_ckks2mpc && same_q_for(output_pts) &&
            (!block4_real_residual || block4_mpc_residual ||
             (residual_decode_ell == block2_decode_ell &&
              residual_decode_s == block2_decode_s))) {
            const uint64_t q_all = he->get_Q(output_pts[0]);
            const char *old_call_name =
                std::getenv("BLB_CKKS2MPC_CALL_NAME");
            const std::string old_call_name_copy =
                old_call_name ? std::string(old_call_name) : std::string();
            setenv("BLB_CKKS2MPC_CALL_NAME", "block2_qk_v_residual_merged", 1);
            auto merged_vector = ckks_to_mpc(
                output_pts, degree, q_all, block2_decode_ell,
                block2_decode_s, he, false);
            if (old_call_name) {
                setenv("BLB_CKKS2MPC_CALL_NAME",
                       old_call_name_copy.c_str(), 1);
            } else {
                unsetenv("BLB_CKKS2MPC_CALL_NAME");
            }
            qk_vector.assign(merged_vector.begin(),
                             merged_vector.begin() + qk_out_cts);
            v_vector.assign(merged_vector.begin() + qk_out_cts,
                            merged_vector.begin() + qk_out_cts + v_out_cts);
            if (block4_real_residual && !block4_mpc_residual) {
                residual_vector.assign(
                    merged_vector.begin() + qk_out_cts + v_out_cts,
                    merged_vector.end());
            }
            merged_block2_outputs = true;
            cout << "[BLB BLOCK2 CKKS2MPC MERGE] merged QK/V"
                 << ((block4_real_residual && !block4_mpc_residual)
                         ? "/residual" : "")
                 << " outputs into one conversion: pts="
                 << output_pts.size() << " q=" << q_all
                 << " decode_ell=" << block2_decode_ell
                 << " decode_s=" << block2_decode_s << endl;
        }
        if (!merged_block2_outputs) {
            auto qk_tmp = ckks_to_mpc(qk_pts, degree,
                                      he->get_Q(qk_pts[0]),
                                      block2_decode_ell, block2_decode_s,
                                      he, false);
            auto v_tmp = ckks_to_mpc(v_pts, degree,
                                     he->get_Q(v_pts[0]),
                                     block2_decode_ell, block2_decode_s,
                                     he, false);
            qk_vector = std::move(qk_tmp);
            v_vector = std::move(v_tmp);
        }
        qk_vector = blb_align_share_vectors(
            party, fpmath, qk_vector,
            block2_decode_ell, block2_decode_s,
            block23_out_ell, block23_out_s,
            "Block2->3 QK output");
        v_vector = blb_align_share_vectors(
            party, fpmath, v_vector,
            block2_decode_ell, block2_decode_s,
            block34_out_ell, block34_out_s,
            "Block3->4 V output");
        output_vector = std::move(qk_vector);
        output_vector.insert(output_vector.end(),
                             v_vector.begin(), v_vector.end());
        if (block4_real_residual && !block4_mpc_residual) {
            if (!merged_block2_outputs) {
                vector<Plaintext> residual_pts(
                    output_pts.begin() + qk_out_cts + v_out_cts,
                    output_pts.end());
                residual_vector = ckks_to_mpc(
                    residual_pts, degree,
                    he->get_Q(residual_pts[0]),
                    residual_decode_ell, residual_decode_s,
                    he, false);
            }
            const bool keep_residual_decode =
                blb_env_int("BLB_BLOCK2_RESIDUAL_KEEP_DECODE", 1) != 0;
            if (!keep_residual_decode) {
                residual_vector = blb_align_share_vectors(
                    party, fpmath, residual_vector,
                    residual_decode_ell, residual_decode_s,
                    block34_out_ell, block34_out_s,
                    "Block3->4 LNpart2 residual output");
            }
            output_vector.insert(output_vector.end(),
                                 residual_vector.begin(),
                                 residual_vector.end());
            cout << "[BLB residual] L" << layer_id
                 << " CKKS->MPC exported residual rows="
                 << residual_vector.size() << " at (ell="
                 << (keep_residual_decode ? residual_decode_ell
                                           : block34_out_ell)
                 << ", s="
                 << (keep_residual_decode ? residual_decode_s
                                           : block34_out_s)
                 << ")"
                 << endl;
        } else if (block4_mpc_residual) {
            output_vector.insert(output_vector.end(),
                                 residual_mpc_direct.begin(),
                                 residual_mpc_direct.end());
            cout << "[BLB residual] L" << layer_id
                 << " appended MPC residual rows="
                 << residual_mpc_direct.size() << " at (ell="
                 << block34_out_ell << ", s=" << block34_out_s << ")"
                 << endl;
        }
        blb_step2_mark("ckks_to_mpc_block2_outputs");
    } else {
        output_vector = ckks_to_mpc(output_pts_half, degree,
                                    he->get_Q(output_pts_half[0]),
                                    block2_decode_ell, block2_decode_s,
                                    he, true);
        output_vector = blb_align_share_vectors(
            party, fpmath, output_vector,
            block2_decode_ell, block2_decode_s,
            block23_out_ell, block23_out_s,
            "Block2 half-pack output");
        blb_step2_mark("ckks_to_mpc_block2_outputs_halfpack");
    }
    this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    // cout << "ckks_to_mpc comm:" << this->get_comm() << endl;
    // cout << "ckks_to_mpc round:" << this->get_round() << endl;
    this->conversion_comm += this->get_comm();
    this->conversion_round += this->get_round();
    return output_vector;
}

/*
    scale已经搞定了，差一个matmul_cc到matmul_cp的packing
*/
std::map<char*,FixArray> Bert_ckks::Softmax_v_linear_layer_norm_part1(
    FixArray input, int layer_id) {
    return Softmax_v_linear_layer_norm_part1(input, layer_id, nullptr,
                                             nullptr);
}

std::map<char*,FixArray> Bert_ckks::Softmax_v_linear_layer_norm_part1(
    FixArray input, int layer_id, const FixArray* v_input) {
    return Softmax_v_linear_layer_norm_part1(input, layer_id, v_input,
                                             nullptr);
}

std::map<char*,FixArray> Bert_ckks::Softmax_v_linear_layer_norm_part1(
    FixArray input, int layer_id, const FixArray* v_input,
    const FixArray* residual_input){
    FCMetadata data = linear.data_lin1_0;
    HE_CKKS* he = linear.he2;
    auto blb_block4_total_start = high_resolution_clock::now();
    auto blb_block4_phase_start = blb_block4_total_start;
    auto blb_block4_mark = [&](const std::string &phase) {
        auto now = high_resolution_clock::now();
        cout << "[BLB BLOCK4 TIMER] party=" << party
             << " layer=" << layer_id
             << " phase=" << phase
             << " seconds=" << ((now - blb_block4_phase_start).count() / 1e+9)
             << " total=" << ((now - blb_block4_total_start).count() / 1e+9)
             << endl;
        blb_block4_phase_start = now;
    };
    // data_lin1_0 follows the Block2/QKV packing.  Under the opt HE1/2
    // experiment that uses N=16384, while Block4 must keep its own N=32768
    // packing for the existing correct softmax*V/Wo path.
    data.slot_count = he->num_slots;
    int bitwidth,s;
    bitwidth = input.ell;
    s = input.s;
    int softmax_dim = data.image_size;
    int softmax_output_size = PACKING_NUM*softmax_dim*softmax_dim;
    uint64_t* softmax_output_pack = new uint64_t[softmax_output_size];
    linear.preprocess_softmax(
        input.data,
        softmax_output_pack,
        data
    );
    blb_block4_mark("mpc_repack_softmax_for_he");
    cout << "OK2" << endl;
    // ----- BLB streaming preprocess (pp_2) -----
    if (streaming_preprocess && party == sci::ALICE && weights_loaded) {
        cout << "[stream] preprocess pp_2[" << layer_id << "]" << endl;
        auto t_pp = high_resolution_clock::now();
        linear.preprocess_pp_2(bm, layer_id);
        cout << "[stream] pp_2[" << layer_id << "] done in "
             << ((high_resolution_clock::now() - t_pp)).count()/1e+9
             << "s" << endl;
        blb_block4_mark("alice_stream_preprocess_pp2_offline_reusable");
    }
    int poly_modulus_degree = he->poly_modulus_degree;
    int slot = poly_modulus_degree / 2;
    int num_cts_softmax = softmax_output_size / slot;
    int num_cts_ln = data.image_size * COMMON_DIM / slot;
    const bool no_half_pack = []{
        const char* env = std::getenv("BLB_DISABLE_HALF_PACK");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    const bool use_real_v = no_half_pack && (v_input != nullptr);
    if (use_real_v) {
        int expected_v_size = data.image_size * COMMON_DIM;
        if (v_input->size != expected_v_size) {
            cerr << "[Softmax_v] V input size mismatch: got "
                 << v_input->size << ", expected " << expected_v_size
                 << endl;
            std::exit(1);
        }
        cout << "[BLB_DISABLE_HALF_PACK=1] Softmax_v: using real V shares "
             << "from Block2 (#cts=" << num_cts_ln << ")" << endl;
    } else if (v_input != nullptr) {
        cout << "[Softmax_v] real V was provided, but full-pack path is off; "
             << "falling back to legacy V path" << endl;
    } else {
        cout << "[Softmax_v] no real V input provided; using legacy fake-V path"
             << endl;
    }
    const bool use_block4_sv_scale_plan = []{
        const char* env = std::getenv("BLB_BLOCK4_SV_SCALE_PLAN");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    const bool use_block4_mhp_all = use_block4_sv_scale_plan && []{
        const char* env = std::getenv("BLB_BLOCK4_MHP_ALL");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    const bool use_real_residual =
        no_half_pack && use_block4_sv_scale_plan && residual_input != nullptr
        && (blb_env_int("BLB_BLOCK4_REAL_RESIDUAL", 1) != 0);
    const bool export_block4_ffn_residual = false;
    if (use_real_residual) {
        int expected_residual_size = data.image_size * COMMON_DIM;
        if (residual_input->size != expected_residual_size) {
            cerr << "[Softmax_v] residual input size mismatch: got "
                 << residual_input->size << ", expected "
                 << expected_residual_size << endl;
            std::exit(1);
        }
        cout << "[BLB residual] Softmax_v will add real LNpart2 residual "
             << "after Wo (#cts=" << num_cts_ln << ")" << endl;
    } else if (residual_input != nullptr) {
        cout << "[BLB residual] residual input provided, but Block4 scale "
             << "plan/full-pack path is off; using legacy simulated residual"
             << endl;
    } else {
        cout << "[BLB residual] no residual input provided; using legacy "
             << "simulated residual" << endl;
    }
    if (use_block4_mhp_all && !use_real_v) {
        cerr << "[BLB block4 MHP] requires real V shares from Block2; "
             << "enable BLB_DISABLE_HALF_PACK=1 and pass v_input" << endl;
        std::exit(1);
    }
    const int mhp_sv_dim = data.image_size; // pad V columns to 128.
    const int mhp_virtual_heads = (PACKING_NUM == 12) ? 16 : PACKING_NUM;
    const int mhp_blocks_per_ct = slot / data.image_size;
    const int mhp_pack_count =
        mhp_virtual_heads * mhp_sv_dim / mhp_blocks_per_ct;
	    if (use_block4_mhp_all) {
	        cout << "[BLB block4 MHP] using softmax(Q-like) and V^T(K-like) "
	             << "all-head packing: virtual_heads=" << mhp_virtual_heads
	             << ", padded_dim=" << mhp_sv_dim
	             << ", pack_count=" << mhp_pack_count << endl;
	    }
	        const bool block4_strict_graph =
	            blb_env_int("BLB_BLOCK4_STRICT_GRAPH", 0) != 0;
            const bool block4_fused_stage =
                blb_fused_block4_enabled(layer_id);
			    int block4_softmax_in_scale = he->he_scale;
	    const int block4_v_direct_scale = use_block4_mhp_all
	        ? blb_env_int("BLB_BLOCK4_V_DIRECT_SCALE",
                                  block4_fused_stage
                                      ? 19
                                      : (block4_strict_graph ? 35 : 43))
	        : 26;
	    const int block4_softmax_encode_ell = use_block4_mhp_all
	        ? blb_env_int("BLB_BLOCK4_SOFTMAX_ENCODE_ELL",
	                      60)
	        : -1;
	    const int block4_v_encode_ell = use_block4_mhp_all
	        ? blb_env_int("BLB_BLOCK4_V_ENCODE_ELL",
	                      60)
	        : -1;
		    const int block4_residual_encode_ell = use_real_residual
		        ? blb_env_int("BLB_BLOCK4_RESIDUAL_ENCODE_ELL",
		                      60)
		        : -1;
		    if (use_block4_mhp_all) {
	        block4_softmax_in_scale =
	            blb_env_int("BLB_BLOCK4_SOFTMAX_IN_SCALE",
                                    block4_fused_stage
                                        ? 21
                                        : (block4_strict_graph ? 35 : 43));
	        cout << "[BLB block4 MHP] softmax MPC->CKKS input scale=2^"
	             << block4_softmax_in_scale
	             << " (mask/rescale placement is chosen inside "
	             << "softmax_v_mhp_all)" << endl;
		        cout << "[BLB block4 MHP] MPC->CKKS encode ell: softmax="
		             << block4_softmax_encode_ell
		             << ", V=" << block4_v_encode_ell << endl;
		    }
	    const int block4_predicted_attention_scale_log =
	        use_block4_mhp_all
	            ? blb_predict_block4_attention_scale_log(
	                  he->he_scale, block4_strict_graph, block4_fused_stage)
	            : (block4_strict_graph ? 67 : 78);
			    const int block4_residual_scale_log = use_real_residual
			        ? blb_env_int("BLB_BLOCK4_RESIDUAL_SCALE",
	                              block4_predicted_attention_scale_log)
			        : he->he_scale;
				    const int block4_residual_mpc2ckks_scale_log =
				        use_real_residual
				            ? blb_env_int(
				                  "BLB_BLOCK4_RESIDUAL_MPC2CKKS_SCALE",
				                  block4_fused_stage
				                      ? std::min(block4_residual_scale_log, 35)
				                      : std::min(block4_residual_scale_log, 31))
				            : he->he_scale;
			    if (use_block4_mhp_all) {
			        cout << "[BLB block4 scale sync] predicted attention add "
			             << "scale=2^" << block4_predicted_attention_scale_log
			             << "; residual final add follows "
			             << "BLB_BLOCK4_RESIDUAL_SCALE, and residual encode "
			             << "follows BLB_BLOCK4_RESIDUAL_MPC2CKKS_SCALE"
			             << endl;
			    }
		    if (use_real_residual) {
		        cout << "[BLB residual] MPC->CKKS encode scale=2^"
		             << block4_residual_mpc2ckks_scale_log
		             << ", final add target scale=2^"
		             << block4_residual_scale_log
	             << ", encode ell=" << block4_residual_encode_ell
	             << " (will HE-align to Wo output scale/parms before add)"
	             << endl;
	    }
            const bool block4_dummy_pad_default =
                use_block4_mhp_all && (mhp_virtual_heads > PACKING_NUM);
		    const bool block4_dummy_pad_lanes = use_block4_mhp_all && [&]{
		        const char* env = std::getenv("BLB_BLOCK4_DUMMY_PAD_LANES");
		        return env ? (env[0] && env[0] != '0')
                           : block4_dummy_pad_default;
		    }();
	    if (use_block4_mhp_all) {
	        cout << "[BLB block4 MHP] dummy padding lanes="
	             << (block4_dummy_pad_lanes ? "on" : "off") << endl;
	    }
    vector<vector<HE_CKKS::scalar_t>> softmax_output_pack_vector(num_cts_softmax);
    vector<vector<HE_CKKS::scalar_t>> v_pack_vector(num_cts_ln);
    vector<vector<HE_CKKS::scalar_t>> residual_pack_vector(
        use_real_residual ? num_cts_ln : 0);
    vector<vector<HE_CKKS::scalar_t>> softmax_mhp_pack_vector(
        use_block4_mhp_all ? mhp_pack_count : 0);
    vector<vector<HE_CKKS::scalar_t>> vt_mhp_pack_vector(
        use_block4_mhp_all ? mhp_pack_count : 0);
    vector<Plaintext> softmax_output_pack_pts;
    vector<Plaintext> v_pack_pts;
    vector<Plaintext> residual_pack_pts;
    const char* old_block4_skip_offset_env =
        std::getenv("BLB_MPC2CKKS_SKIP_OFFSET");
    const std::string old_block4_skip_offset =
        old_block4_skip_offset_env
        ? std::string(old_block4_skip_offset_env)
        : std::string();
    const char* old_block4_int_ifft_env =
        std::getenv("BLB_MPC2CKKS_USE_INT_IFFT");
    const std::string old_block4_int_ifft =
        old_block4_int_ifft_env
        ? std::string(old_block4_int_ifft_env)
        : std::string();
    const char* old_block4_interactive_crt_env =
        std::getenv("BLB_MPC2CKKS_INTERACTIVE_CRT");
    const std::string old_block4_interactive_crt =
        old_block4_interactive_crt_env
        ? std::string(old_block4_interactive_crt_env)
        : std::string();
    const char* old_block4_fft_scale_env =
        std::getenv("BLB_MPC2CKKS_FFT_SCALE");
    const std::string old_block4_fft_scale =
        old_block4_fft_scale_env
        ? std::string(old_block4_fft_scale_env)
        : std::string();
    const char* old_block4_exact_r2f_env =
        std::getenv("BLB_MPC2CKKS_EXACT_RING2FIELD");
    const std::string old_block4_exact_r2f =
        old_block4_exact_r2f_env
        ? std::string(old_block4_exact_r2f_env)
        : std::string();
    bool override_block4_skip_offset = false;
    bool override_block4_int_ifft = false;
    bool override_block4_interactive_crt = false;
    bool override_block4_fft_scale = false;
    bool override_block4_exact_r2f = false;
    if (use_block4_mhp_all) {
        const int L = data.image_size;
        const int head_dim = OUTPUT_DIM;
        const bool v_from_block2_layout =
            std::getenv("BLB_BLOCK4_V_FROM_BLOCK2_LAYOUT") == nullptr ||
            std::getenv("BLB_BLOCK4_V_FROM_BLOCK2_LAYOUT")[0] != '0';
        const int block2_v_source_slot =
            (v_from_block2_layout && linear.he1) ? linear.he1->num_slots : slot;
        const int block2_v_half_slot = block2_v_source_slot / 2;
        const int block2_v_cols_per_half = block2_v_half_slot / L;
        const int block2_v_col_blocks =
            (head_dim + block2_v_cols_per_half - 1) / block2_v_cols_per_half;
        if (v_from_block2_layout) {
            cout << "[BLB block4 MHP] reading V from Block2 canonical ct layout"
                 << " source_slot=" << block2_v_source_slot
                 << " cols/half=" << block2_v_cols_per_half
                 << " col_blocks=" << block2_v_col_blocks << endl;
        }
        for (int ct_i = 0; ct_i < mhp_pack_count; ct_i++) {
            softmax_mhp_pack_vector[ct_i].reserve(slot);
            vt_mhp_pack_vector[ct_i].reserve(slot);
            for (int slot_i = 0; slot_i < slot; slot_i++) {
                const int block = slot_i / L;
                const int row = slot_i % L;
                const int global_block = ct_i * mhp_blocks_per_ct + block;
                const int d = global_block / mhp_virtual_heads;
                const int head = global_block % mhp_virtual_heads;

                uint64_t s_val = 0;
                uint64_t vt_val = 0;
                if (d < L) {
                    const int real_head =
                        (head < PACKING_NUM || !block4_dummy_pad_lanes)
                        ? head : (head % PACKING_NUM);
                    const int real_row =
                        (row < head_dim || !block4_dummy_pad_lanes)
                        ? row : (row % head_dim);
                    if (real_head < PACKING_NUM) {
                    // Q-like operand: S_h[row, d].
                    s_val = input.data[real_head * L * L + row * L + d];
                    // K-like operand: V_h^T[row, d] = V_h[d, row].
                    // Rows >= head_dim are the BLB-required padding columns.
                    if (real_row < head_dim) {
                        const int pair = real_head / 2;
                        const int half = real_head % 2;
                        int src;
                        if (v_from_block2_layout) {
                            const int col_block = real_row / block2_v_cols_per_half;
                            const int local_col = real_row % block2_v_cols_per_half;
                            const int ct_index =
                                pair * block2_v_col_blocks + col_block;
                            src = ct_index * block2_v_source_slot
                                  + half * block2_v_half_slot + local_col * L + d;
                        } else {
                            const int half_slot = slot / 2;
                            src = pair * slot + half * half_slot + real_row * L + d;
                        }
                        vt_val = v_input->data[src];
                    }
                    }
                }
                softmax_mhp_pack_vector[ct_i].push_back(s_val);
                vt_mhp_pack_vector[ct_i].push_back(vt_val);
            }
        }
    } else {
        for(int i=0;i<num_cts_softmax;i++){
            for(int j=0;j<slot;j++){
                softmax_output_pack_vector[i].push_back(softmax_output_pack[i*slot+j]);
            }
        }
        if (use_real_v) {
            for(int i=0;i<num_cts_ln;i++){
                for(int j=0;j<slot;j++){
                    v_pack_vector[i].push_back(v_input->data[i*slot+j]);
                }
            }
        }
    }
    if (use_real_residual) {
        for (int i = 0; i < num_cts_ln; i++) {
            residual_pack_vector[i].reserve(slot);
            for (int j = 0; j < slot; j++) {
                residual_pack_vector[i].push_back(
                    residual_input->data[i * slot + j]);
            }
        }
    }
    blb_block4_mark("mpc_pack_softmax_v_residual_for_ckks");
    auto start = high_resolution_clock::now();
    if (const char* env = std::getenv("BLB_BLOCK4_MPC2CKKS_SKIP_OFFSET")) {
        if (env[0]) {
            setenv("BLB_MPC2CKKS_SKIP_OFFSET",
                   (env[0] != '0') ? "1" : "0", 1);
            override_block4_skip_offset = true;
            cout << "[BLB block4 MHP] local MPC2CKKS skip-offset="
                 << ((env[0] != '0') ? 1 : 0) << endl;
        }
    }
    if (const char* env = std::getenv("BLB_BLOCK4_MPC2CKKS_USE_INT_IFFT")) {
        if (env[0]) {
            setenv("BLB_MPC2CKKS_USE_INT_IFFT",
                   (env[0] != '0') ? "1" : "0", 1);
            override_block4_int_ifft = true;
            cout << "[BLB block4 MHP] local MPC2CKKS integer-IFFT="
                 << ((env[0] != '0') ? 1 : 0) << endl;
        }
    } else if (use_block4_mhp_all) {
        setenv("BLB_MPC2CKKS_USE_INT_IFFT", "0", 1);
        override_block4_int_ifft = true;
        cout << "[BLB block4 MHP] local MPC2CKKS integer-IFFT=0"
             << " (default for Block4)" << endl;
    }
    if (const char* env = std::getenv("BLB_BLOCK4_MPC2CKKS_INTERACTIVE_CRT")) {
        if (env[0]) {
            setenv("BLB_MPC2CKKS_INTERACTIVE_CRT",
                   (env[0] != '0') ? "1" : "0", 1);
            override_block4_interactive_crt = true;
            cout << "[BLB block4 MHP] local MPC2CKKS interactive-CRT="
                 << ((env[0] != '0') ? 1 : 0) << endl;
        }
    }
    if (const char* env = std::getenv("BLB_BLOCK4_MPC2CKKS_FFT_SCALE")) {
        if (env[0]) {
            setenv("BLB_MPC2CKKS_FFT_SCALE", env, 1);
            override_block4_fft_scale = true;
            cout << "[BLB block4 MHP] local MPC2CKKS fft-scale="
                 << env << endl;
        }
    }
    if (const char* env = std::getenv("BLB_BLOCK4_MPC2CKKS_EXACT_RING2FIELD")) {
        if (env[0]) {
            setenv("BLB_MPC2CKKS_EXACT_RING2FIELD",
                   (env[0] != '0') ? "1" : "0", 1);
            override_block4_exact_r2f = true;
            cout << "[BLB block4 MHP] local MPC2CKKS exact-ring2field="
                 << ((env[0] != '0') ? 1 : 0) << endl;
        }
    } else if (use_block4_mhp_all) {
        setenv("BLB_MPC2CKKS_EXACT_RING2FIELD", "1", 1);
        override_block4_exact_r2f = true;
        cout << "[BLB block4 MHP] local MPC2CKKS exact-ring2field=1"
             << " (default for Block4)" << endl;
    }
	    if (use_block4_mhp_all) {
            auto payload_start = high_resolution_clock::now();
            auto payload_comm = this->get_comm();
            auto payload_round = this->get_round();
	        softmax_output_pack_pts = mpc_to_ckks(
	            softmax_mhp_pack_vector, slot, he->get_Q(),
	            bitwidth, s, block4_softmax_in_scale, he, false,
	            block4_softmax_encode_ell);
            cout << "[BLB BLOCK4 MPC2CKKS DETAIL] party=" << party
                 << " layer=" << layer_id
                 << " payload=softmax_mhp"
                 << " seconds="
                 << ((high_resolution_clock::now() - payload_start).count()/1e+9)
                 << " comm_bytes="
                 << blb_counter_delta_or_neg1(this->get_comm(), payload_comm)
                 << " rounds="
                 << blb_counter_delta_or_neg1(this->get_round(), payload_round)
                 << " counter_reset="
                 << ((this->get_comm() < payload_comm ||
                      this->get_round() < payload_round) ? 1 : 0)
                 << " rows=" << softmax_mhp_pack_vector.size()
                 << " bitwidth=" << bitwidth
                 << " s_in=" << s
                 << " s_out=" << block4_softmax_in_scale
                 << " encode_ell=" << block4_softmax_encode_ell
                 << endl;
            payload_start = high_resolution_clock::now();
            payload_comm = this->get_comm();
            payload_round = this->get_round();
	        v_pack_pts = mpc_to_ckks(
	            vt_mhp_pack_vector, slot, he->get_Q(),
	            v_input->ell, v_input->s, block4_v_direct_scale, he, false,
	            block4_v_encode_ell);
            cout << "[BLB BLOCK4 MPC2CKKS DETAIL] party=" << party
                 << " layer=" << layer_id
                 << " payload=v_transpose_mhp"
                 << " seconds="
                 << ((high_resolution_clock::now() - payload_start).count()/1e+9)
                 << " comm_bytes="
                 << blb_counter_delta_or_neg1(this->get_comm(), payload_comm)
                 << " rounds="
                 << blb_counter_delta_or_neg1(this->get_round(), payload_round)
                 << " counter_reset="
                 << ((this->get_comm() < payload_comm ||
                      this->get_round() < payload_round) ? 1 : 0)
                 << " rows=" << vt_mhp_pack_vector.size()
                 << " bitwidth=" << v_input->ell
                 << " s_in=" << v_input->s
                 << " s_out=" << block4_v_direct_scale
                 << " encode_ell=" << block4_v_encode_ell
                 << endl;
    } else {
        auto payload_start = high_resolution_clock::now();
        auto payload_comm = this->get_comm();
        auto payload_round = this->get_round();
        softmax_output_pack_pts = mpc_to_ckks(softmax_output_pack_vector, slot, he->get_Q(), bitwidth, s, he->he_scale, he);
        cout << "[BLB BLOCK4 MPC2CKKS DETAIL] party=" << party
             << " layer=" << layer_id
             << " payload=softmax_legacy"
             << " seconds="
             << ((high_resolution_clock::now() - payload_start).count()/1e+9)
             << " comm_bytes="
             << blb_counter_delta_or_neg1(this->get_comm(), payload_comm)
             << " rounds="
             << blb_counter_delta_or_neg1(this->get_round(), payload_round)
             << " counter_reset="
             << ((this->get_comm() < payload_comm ||
                  this->get_round() < payload_round) ? 1 : 0)
             << " rows=" << softmax_output_pack_vector.size()
             << " bitwidth=" << bitwidth
             << " s_in=" << s
             << " s_out=" << he->he_scale
             << " encode_ell=-1" << endl;
    }
    if (!use_block4_mhp_all && use_real_v) {
        // Experimental BLB block4 Softmax*V scale plan.  Because V comes
        // through MPC during the he1 -> he2 config switch, it can be encoded
        // directly at the post-first-mask scale (2^26), omitting the
        // K^T-role first mask/rescale.  The legacy path keeps V at he_scale
        // so downstream linear2/LN remains runnable until that scale chain is
        // rewritten too.
        const int v_scale_log = use_block4_sv_scale_plan ? 26 : he->he_scale;
        auto payload_start = high_resolution_clock::now();
        auto payload_comm = this->get_comm();
        auto payload_round = this->get_round();
        v_pack_pts = mpc_to_ckks(v_pack_vector, slot, he->get_Q(),
                                 v_input->ell, v_input->s,
                                 v_scale_log, he);
        cout << "[BLB BLOCK4 MPC2CKKS DETAIL] party=" << party
             << " layer=" << layer_id
             << " payload=v_legacy"
             << " seconds="
             << ((high_resolution_clock::now() - payload_start).count()/1e+9)
             << " comm_bytes="
             << blb_counter_delta_or_neg1(this->get_comm(), payload_comm)
             << " rounds="
             << blb_counter_delta_or_neg1(this->get_round(), payload_round)
             << " counter_reset="
             << ((this->get_comm() < payload_comm ||
                  this->get_round() < payload_round) ? 1 : 0)
             << " rows=" << v_pack_vector.size()
             << " bitwidth=" << v_input->ell
             << " s_in=" << v_input->s
             << " s_out=" << v_scale_log
             << " encode_ell=-1" << endl;
    }
    if (use_real_residual) {
        auto payload_start = high_resolution_clock::now();
        auto payload_comm = this->get_comm();
        auto payload_round = this->get_round();
        residual_pack_pts = mpc_to_ckks(
            residual_pack_vector, slot, he->get_Q(),
            residual_input->ell, residual_input->s,
            block4_residual_mpc2ckks_scale_log, he, false,
            block4_residual_encode_ell);
        cout << "[BLB BLOCK4 MPC2CKKS DETAIL] party=" << party
             << " layer=" << layer_id
             << " payload=residual"
             << " seconds="
             << ((high_resolution_clock::now() - payload_start).count()/1e+9)
             << " comm_bytes="
             << blb_counter_delta_or_neg1(this->get_comm(), payload_comm)
             << " rounds="
             << blb_counter_delta_or_neg1(this->get_round(), payload_round)
             << " counter_reset="
             << ((this->get_comm() < payload_comm ||
                  this->get_round() < payload_round) ? 1 : 0)
             << " rows=" << residual_pack_vector.size()
             << " bitwidth=" << residual_input->ell
             << " s_in=" << residual_input->s
             << " s_out=" << block4_residual_mpc2ckks_scale_log
             << " final_add_s=" << block4_residual_scale_log
             << " encode_ell=" << block4_residual_encode_ell
             << endl;
    }
    if (override_block4_skip_offset) {
        if (old_block4_skip_offset_env) {
            setenv("BLB_MPC2CKKS_SKIP_OFFSET",
                   old_block4_skip_offset.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_SKIP_OFFSET");
        }
    }
    if (override_block4_int_ifft) {
        if (old_block4_int_ifft_env) {
            setenv("BLB_MPC2CKKS_USE_INT_IFFT",
                   old_block4_int_ifft.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_USE_INT_IFFT");
        }
    }
    if (override_block4_interactive_crt) {
        if (old_block4_interactive_crt_env) {
            setenv("BLB_MPC2CKKS_INTERACTIVE_CRT",
                   old_block4_interactive_crt.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_INTERACTIVE_CRT");
        }
    }
    if (override_block4_fft_scale) {
        if (old_block4_fft_scale_env) {
            setenv("BLB_MPC2CKKS_FFT_SCALE",
                   old_block4_fft_scale.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_FFT_SCALE");
        }
    }
    if (override_block4_exact_r2f) {
        if (old_block4_exact_r2f_env) {
            setenv("BLB_MPC2CKKS_EXACT_RING2FIELD",
                   old_block4_exact_r2f.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_EXACT_RING2FIELD");
        }
    }
    this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    this->conversion_comm += this->get_comm();
    this->conversion_round += this->get_round();
    blb_block4_mark("mpc_to_ckks_softmax_v_residual");
    vector<Plaintext> x_avg_pts(num_cts_ln);
    vector<Plaintext> x_avg_pts_half(num_cts_ln/2);
    vector<Plaintext> sigma_pts(1);
    vector<Plaintext> ffn_residual_pts(num_cts_ln);
    vector<Plaintext> ffn_residual_pts_half(num_cts_ln/2);
    vector<Ciphertext> enc_x_avg(num_cts_ln);
    vector<Ciphertext> enc_x_avg_half(num_cts_ln/2);
    vector<Ciphertext> enc_sigma(1);
    vector<Ciphertext> enc_ffn_residual(num_cts_ln);
    vector<Ciphertext> enc_ffn_residual_half(num_cts_ln/2);
    vector<Ciphertext> enc_softmax(
        use_block4_mhp_all ? mhp_pack_count : num_cts_softmax);
    vector<Ciphertext> enc_v(
        use_block4_mhp_all ? mhp_pack_count : num_cts_ln);
    vector<Ciphertext> enc_residual(use_real_residual ? num_cts_ln : 0);
    vector<Ciphertext> enc_softmax_half(num_cts_softmax/2);
    vector<Ciphertext> enc_v_half(num_cts_ln/2);
    // simulate x+y*j optimization, reduce input comm by half, send half_cts instead of cts
    if (party==sci::BOB){
        if (no_half_pack) {
            #pragma omp parallel for
            for(int i=0;i<(int)enc_softmax.size();i++){
                he->encryptor->encrypt(softmax_output_pack_pts[i], enc_softmax[i]);
            }
        } else {
            #pragma omp parallel for
            for(int i=0;i<num_cts_softmax/2;i++){
                he->encryptor->encrypt(softmax_output_pack_pts[i], enc_softmax_half[i]);
            }
        }
        if (use_real_v) {
            #pragma omp parallel for
            for(int i=0;i<(int)enc_v.size();i++){
                he->encryptor->encrypt(v_pack_pts[i], enc_v[i]);
            }
        } else {
            #pragma omp parallel for
            for(int i=0;i<num_cts_ln;i++){
                vector<double> fake_vec(slot, 1.0);
                Plaintext pt;
                Ciphertext ct;
                he->encoder->encode(
                    fake_vec,
                    pow(2, use_block4_sv_scale_plan ? 26 : he->he_scale),
                    pt);
                he->encryptor->encrypt(pt, ct);
                enc_v[i] = ct;
            }
        }
        if (use_real_residual) {
            #pragma omp parallel for
            for (int i = 0; i < (int)enc_residual.size(); i++) {
                he->encryptor->encrypt(residual_pack_pts[i],
                                       enc_residual[i]);
            }
        }
        if (no_half_pack) {
            send_encrypted_vector(io, enc_softmax);
        } else {
            send_encrypted_vector(io, enc_softmax_half);
        }
        send_encrypted_vector(io, enc_v);
        if (use_real_residual) {
            send_encrypted_vector(io, enc_residual);
        }
        // send_encrypted_vector(io, enc_v_half);
        cout << "send_encrypted_vector done" << endl;
        blb_block4_mark("bob_encrypt_send_block4_inputs");
        if (const char* env_stop = std::getenv("BLB_STOP_AFTER_SOFTMAX_V")) {
            if (env_stop[0] && env_stop[0] != '0') {
                cout << "[BLB block4] BOB exits after sending softmax/V "
                     << "inputs for BLB_STOP_AFTER_SOFTMAX_V" << endl;
                std::exit(0);
            }
        }
        //TODO: recv_encrypted_vector
        if(no_half_pack){
            recv_encrypted_vector(he->context, io, enc_x_avg);
            recv_encrypted_vector(he->context, io, enc_sigma);
            if (export_block4_ffn_residual) {
                recv_encrypted_vector(he->context, io, enc_ffn_residual);
            }
            #pragma omp parallel for
            for(int i=0;i<enc_x_avg.size();i++){
                he->decryptor->decrypt(enc_x_avg[i], x_avg_pts[i]);
            }
            if (export_block4_ffn_residual) {
                #pragma omp parallel for
                for(int i=0;i<enc_ffn_residual.size();i++){
                    he->decryptor->decrypt(enc_ffn_residual[i],
                                           ffn_residual_pts[i]);
                }
            }
        }
        else if(num_cts_ln%2==0){
            recv_encrypted_vector(he->context, io, enc_x_avg_half);
            recv_encrypted_vector(he->context, io, enc_sigma);
            if (export_block4_ffn_residual) {
                recv_encrypted_vector(he->context, io,
                                      enc_ffn_residual_half);
            }
            #pragma omp parallel for
            for(int i=0;i<enc_x_avg_half.size();i++){
                he->decryptor->decrypt(enc_x_avg_half[i], x_avg_pts_half[i]);
            }
            if (export_block4_ffn_residual) {
                #pragma omp parallel for
                for(int i=0;i<enc_ffn_residual_half.size();i++){
                    he->decryptor->decrypt(enc_ffn_residual_half[i],
                                           ffn_residual_pts_half[i]);
                }
            }
        }
        else{
            recv_encrypted_vector(he->context, io, enc_x_avg);
            recv_encrypted_vector(he->context, io, enc_sigma);
            if (export_block4_ffn_residual) {
                recv_encrypted_vector(he->context, io, enc_ffn_residual);
            }
            #pragma omp parallel for
            for(int i=0;i<enc_x_avg.size();i++){
                he->decryptor->decrypt(enc_x_avg[i], x_avg_pts[i]);
            }
            if (export_block4_ffn_residual) {
                #pragma omp parallel for
                for(int i=0;i<enc_ffn_residual.size();i++){
                    he->decryptor->decrypt(enc_ffn_residual[i],
                                           ffn_residual_pts[i]);
                }
            }
        }
        cout << "recv_encrypted_vector done" << endl;
        he->decryptor->decrypt(enc_sigma[0], sigma_pts[0]);
        blb_block4_mark("bob_recv_decrypt_block4_outputs");
    }
    else{
        start = high_resolution_clock::now();
        if (no_half_pack) {
            recv_encrypted_vector(he->context, io, enc_softmax);
        } else {
            recv_encrypted_vector(he->context, io, enc_softmax_half);
        }
        // env_v通信量需要翻倍，因为没有pack满。
        recv_encrypted_vector(he->context, io, enc_v);
        if (use_real_residual) {
            recv_encrypted_vector(he->context, io, enc_residual);
        }
        // recv_encrypted_vector(he->context, io, enc_v_half);
        this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block4_mark("alice_recv_block4_input_cts");
        start = high_resolution_clock::now();
        if (!no_half_pack) {
            #pragma omp parallel for
            for(int i=0;i<enc_softmax_half.size();i++){
                seal::Ciphertext ct1;
                seal::Ciphertext tmp;
                // x + y*j => x - y*j
                he->evaluator->complex_conjugate(enc_softmax_half[i], *he->gal_keys, tmp);
                // x + y*j - (x - y*j)*
                // - 2 * y*j
                he->evaluator->sub(tmp, enc_softmax_half[i], ct1);
                // - 2 * y*j => 2*y
                MulImageUnitInplace(ct1, *he->context);
                // x + y*j + (x - y*j) => 2*x
                he->evaluator->add_inplace(enc_softmax_half[i], tmp);
                enc_softmax[i] = enc_softmax_half[i];
                enc_softmax[i+enc_softmax_half.size()] = ct1;
            }
            #pragma omp parallel for
            for(int i=0;i<enc_v.size();i++){
                seal::Ciphertext ct1;
                seal::Ciphertext tmp;
                // x + y*j => x - y*j
                he->evaluator->complex_conjugate(enc_v[i], *he->gal_keys, tmp);
                // x + y*j - (x - y*j)*
                // - 2 * y*j
                he->evaluator->sub(tmp, enc_v[i], ct1);
                // - 2 * y*j => 2*y
                MulImageUnitInplace(ct1, *he->context);
                // x + y*j + (x - y*j) => 2*x
                he->evaluator->add_inplace(enc_v[i], tmp);
                enc_v[i] = enc_v[i];
            }
        }
        cout << "num of input cts:" << enc_softmax.size() << endl;
        cout << "recv_encrypted_vector" << endl;
        size_t block4_reconstruct_work = enc_softmax.size();
        if (use_real_v) {
            block4_reconstruct_work =
                std::max(block4_reconstruct_work, enc_v.size());
        }
        if (use_real_residual) {
            block4_reconstruct_work =
                std::max(block4_reconstruct_work, enc_residual.size());
        }
        const int block4_reconstruct_threads =
            blb_he_core_threads_for_basic("BLB_BLOCK4_RECONSTRUCT_THREADS",
                                          block4_reconstruct_work);
        #pragma omp parallel for num_threads(block4_reconstruct_threads)
        for(int i=0;i<enc_softmax.size();i++){
            he->evaluator->add_plain_inplace(enc_softmax[i], softmax_output_pack_pts[i]);
        }
        if (use_real_v) {
            #pragma omp parallel for num_threads(block4_reconstruct_threads)
            for(int i=0;i<enc_v.size();i++){
                he->evaluator->add_plain_inplace(enc_v[i], v_pack_pts[i]);
            }
        }
        if (use_block4_mhp_all) {
            const double v_bias_correction =
                blb_env_double("BLB_BLOCK4_V_VALID_LANE_BIAS", 0.0);
            if (std::abs(v_bias_correction) > 0.0) {
                cout << "[BLB block4 MHP] subtracting public V valid-lane "
                     << "bias " << v_bias_correction
                     << " after MPC->CKKS reconstruction" << endl;
                const int L = data.image_size;
                const int head_dim = OUTPUT_DIM;
                #pragma omp parallel for num_threads(block4_reconstruct_threads)
                for (int ct_i = 0; ct_i < (int)enc_v.size(); ct_i++) {
                    std::vector<double> bias(slot, 0.0);
                    for (int slot_i = 0; slot_i < slot; slot_i++) {
                        const int block = slot_i / L;
                        const int row = slot_i % L;
                        const int global_block =
                            ct_i * mhp_blocks_per_ct + block;
                        const int head =
                            global_block % mhp_virtual_heads;
                        if (head < PACKING_NUM && row < head_dim) {
                            bias[slot_i] = v_bias_correction;
                        }
                    }
                    Plaintext bias_pt;
                    he->encoder->encode(
                        bias, enc_v[ct_i].parms_id(),
                        enc_v[ct_i].scale(), bias_pt);
                    he->evaluator->sub_plain_inplace(enc_v[ct_i], bias_pt);
                }
            }
            const bool safe_valid_lane_mask =
                blb_env_int("BLB_BLOCK4_SAFE_VALID_LANE_MASK", 0) != 0;
            if (safe_valid_lane_mask) {
                cout << "[BLB block4 MHP] applying public valid-lane mask "
                     << "after MPC->CKKS reconstruction (0/1 value mask)"
                     << endl;
                const int L = data.image_size;
                const int head_dim = OUTPUT_DIM;
                const int safe_mask_scale_log =
                    blb_env_int("BLB_BLOCK4_SAFE_VALID_LANE_MASK_SCALE", 20);
                const double safe_mask_scale =
                    std::pow(2.0, safe_mask_scale_log);
                cout << "[BLB block4 MHP] public valid-lane mask mode="
                     << "graph-scale value=0/1 scale=2^"
                     << safe_mask_scale_log
                     << endl;
                auto apply_public_valid_mask =
                    [&](Ciphertext &ct, int ct_i, bool for_v) {
                        std::vector<double> mask(slot, 0.0);
                        for (int slot_i = 0; slot_i < slot; ++slot_i) {
                            const int block = slot_i / L;
                            const int row = slot_i % L;
                            const int global_block =
                                ct_i * mhp_blocks_per_ct + block;
                            const int head =
                                global_block % mhp_virtual_heads;
                            bool keep = head < PACKING_NUM;
                            if (for_v) keep = keep && row < head_dim;
                            if (keep) mask[slot_i] = 1.0;
                        }
                        Plaintext mask_pt;
                        const double old_scale = ct.scale();
                        he->encoder->encode(mask, ct.parms_id(),
                                            safe_mask_scale, mask_pt);
                        he->evaluator->multiply_plain_inplace(ct, mask_pt);
                        ct.scale() = old_scale * safe_mask_scale;
                    };
                #pragma omp parallel for num_threads(block4_reconstruct_threads)
                for (int ct_i = 0; ct_i < (int)enc_softmax.size(); ct_i++) {
                    apply_public_valid_mask(enc_softmax[ct_i], ct_i, false);
                }
                #pragma omp parallel for num_threads(block4_reconstruct_threads)
                for (int ct_i = 0; ct_i < (int)enc_v.size(); ct_i++) {
                    apply_public_valid_mask(enc_v[ct_i], ct_i, true);
                }
            }
        }
        if (use_real_residual) {
            #pragma omp parallel for num_threads(block4_reconstruct_threads)
            for (int i = 0; i < (int)enc_residual.size(); i++) {
                he->evaluator->add_plain_inplace(enc_residual[i],
                                                 residual_pack_pts[i]);
            }
        }
        cout << "OK3" << endl;
        blb_block4_mark("alice_reconstruct_block4_inputs");
        auto dump_step4_ct = [&](const Ciphertext &ct,
                                 const std::string &tag) {
            if (const char* env = std::getenv("BLB_CKKS_DEBUG_DUMP")) {
                if (!env[0] || env[0] == '0') return;
            } else {
                return;
            }
            Plaintext pt_dbg;
            std::vector<double> dec(slot, 0.0);
            he->decryptor->decrypt(ct, pt_dbg);
            he->encoder->decode(pt_dbg, dec);
            double absmx = 0.0, sm = 0.0;
            for (double v : dec) {
                if (std::abs(v) > absmx) absmx = std::abs(v);
                sm += v;
            }
            cout << "[DBG-HE step4] " << tag
                 << " lvl=" << ct.coeff_modulus_size()
                 << " scale=2^" << log2(ct.scale())
                 << " abs-max=" << absmx
                 << " mean=" << (sm / dec.size())
                 << " slots[0..7]=";
            for (int j = 0; j < 8; j++) {
                cout << (j ? "," : "") << dec[j];
            }
            cout << endl;
            const char* dump_dir = std::getenv("BLB_CKKS_DEBUG_DUMP_DIR");
            const char* dump_filter = std::getenv("BLB_CKKS_DEBUG_DUMP_TAG");
            bool dump_full = dump_dir && dump_dir[0];
            if (dump_full && dump_filter && dump_filter[0]) {
                dump_full = (tag.find(dump_filter) != std::string::npos);
            }
            if (dump_full) {
                std::string safe = tag;
                for (char &c : safe) {
                    bool ok = (c >= 'a' && c <= 'z') ||
                              (c >= 'A' && c <= 'Z') ||
                              (c >= '0' && c <= '9');
                    if (!ok) c = '_';
                }
                std::ofstream out(std::string(dump_dir) + "/" + safe + ".txt",
                                  std::ios::trunc);
                out.precision(17);
                out << "# tag=" << tag << " size=" << dec.size()
                    << " scale_log=" << log2(ct.scale()) << "\n";
                for (double v : dec) out << v << "\n";
                out.close();
            }
        };
        auto dump_step4_cts_to_dir =
            [&](const std::vector<Ciphertext> &cts,
                const char *env_name,
                const std::string &prefix) {
                const char *dump_dir = std::getenv(env_name);
                if (!(dump_dir && dump_dir[0])) return;
                for (int i = 0; i < (int)cts.size(); ++i) {
                    Plaintext pt_dbg;
                    std::vector<double> dec(slot, 0.0);
                    he->decryptor->decrypt(cts[i], pt_dbg);
                    he->encoder->decode(pt_dbg, dec);
                    std::string path = std::string(dump_dir)
                        + "/" + prefix + "_" + std::to_string(i) + ".txt";
                    std::ofstream out_file(path, std::ios::trunc);
                    out_file.precision(17);
                    out_file << "# tag=" << prefix << "_" << i
                             << " size=" << dec.size()
                             << " scale_log=" << log2(cts[i].scale())
                             << "\n";
                    for (double v : dec) out_file << v << "\n";
                }
                cout << "[BLB block4 input dump] dumped " << prefix
                     << " to " << dump_dir << endl;
            };
        if (use_block4_mhp_all) {
            dump_step4_ct(enc_softmax[0], "block4_mpc2ckks_softmax_input_0");
            dump_step4_ct(enc_v[0], "block4_mpc2ckks_v_input_0");
            dump_step4_cts_to_dir(enc_softmax, "BLB_BLOCK4_INPUT_DUMP_DIR",
                                  "block4_mpc2ckks_softmax_input");
            dump_step4_cts_to_dir(enc_v, "BLB_BLOCK4_INPUT_DUMP_DIR",
                                  "block4_mpc2ckks_v_input");
            if (const char* env_stop =
                    std::getenv("BLB_STOP_AFTER_BLOCK4_INPUTS")) {
                if (env_stop[0] && env_stop[0] != '0') {
                    cout << "[BLB block4] ALICE exits after Block4 "
                         << "MPC->CKKS input reconstruction for "
                         << "BLB_STOP_AFTER_BLOCK4_INPUTS" << endl;
                    std::exit(0);
                }
            }
        }
        auto start2 = high_resolution_clock::now();
        vector<Ciphertext> softmax_V_result;
        FCMetadata data_sv = data;
        if (use_block4_mhp_all) {
            data_sv.filter_h = data.image_size;
            data_sv.filter_w = data.image_size;
            softmax_V_result.resize(
                PACKING_NUM * data.image_size * data.image_size
                / data.slot_count);
            linear.softmax_v_mhp_all(
                he, data_sv, enc_softmax, enc_v, softmax_V_result,
                layer_id);
        } else {
            auto pack_softmax_ct =
                linear.preprocess_softmax_s1_ct_ct(he, enc_softmax, data);
            cout << "OK5" << endl;
            softmax_V_result.resize(
                PACKING_NUM * data.image_size * data.filter_w
                / data.slot_count);
            linear.softmax_v(he, pack_softmax_ct, enc_v, data,
                             softmax_V_result);
        }
        blb_block4_mark("alice_he_softmax_v");
        dump_step4_ct(softmax_V_result[0], "after softmax_v ct0");
        if (const char* env_stop = std::getenv("BLB_STOP_AFTER_SOFTMAX_V")) {
            if (env_stop[0] && env_stop[0] != '0') {
                cout << "[BLB block4] ALICE exits after softmax*V for "
                     << "BLB_STOP_AFTER_SOFTMAX_V" << endl;
                std::exit(0);
            }
        }
        const bool block4_fused_diag_wo =
            use_block4_mhp_all &&
            (blb_env_int("BLB_BLOCK4_FUSED_DIAG_WO", 0) != 0);
        if (block4_fused_diag_wo) {
            cout << "[BLB block4] using direct diagonal-packing Wo path; "
                 << "this implements the strict graph Rot Ct*Wo step without "
                 << "an extra selector-mask reorder" << endl;
        }
        data = linear.data_lin2;
        vector<Ciphertext> h3;
        if (block4_fused_diag_wo) {
            cout << "OK6-fused-diag-wo" << endl;
            h3 = linear.block4_mhp_sv_fused_wo(
                he, data_sv, softmax_V_result, linear.pp_2[layer_id], data,
                layer_id);
            blb_block4_mark("alice_he_fused_diag_wo_ctpt");
        } else {
            if (use_block4_mhp_all) {
                vector<Ciphertext> linear2_input;
                linear.block4_mhp_sv_to_linear2_input(
                    he, data_sv, softmax_V_result, linear2_input);
                softmax_V_result.swap(linear2_input);
                blb_block4_mark("alice_he_softmax_v_to_wo_layout");
            }
            // softmax_V_result's pack may be changed
            cout << "OK6" << endl;
            h3 = linear.linear_2(
                he,
                softmax_V_result,
                linear.pp_2[layer_id],
                data
            );
            blb_block4_mark("alice_he_wo_ctpt");
        }
	        dump_step4_ct(h3[0], "after linear_2 ct0");
	        if (use_block4_mhp_all) {
	            const int actual_attention_scale_log =
	                (int)std::llround(std::log2(h3[0].scale()));
	            cout << "[BLB block4 scale sync] actual Wo+bias output "
	                 << "scale=2^" << actual_attention_scale_log
	                 << ", residual encoded at 2^"
	                 << block4_residual_scale_log << endl;
	            if (use_real_residual &&
	                actual_attention_scale_log != block4_residual_scale_log) {
	                cout << "[BLB block4 scale sync] residual will be "
	                     << "real-aligned to Wo output before residual add"
	                     << endl;
	            }
	        }
	        if (const char *wo_dump_dir = std::getenv("BLB_BLOCK4_WO_DUMP_DIR")) {
            if (wo_dump_dir[0]) {
                for (int i = 0; i < (int)h3.size(); ++i) {
                    Plaintext pt_dbg;
                    vector<double> dec(slot, 0.0);
                    he->decryptor->decrypt(h3[i], pt_dbg);
                    he->encoder->decode(pt_dbg, dec);
                    std::string path = std::string(wo_dump_dir)
                        + "/block4_wo_output_" + std::to_string(i) + ".txt";
                    std::ofstream out_file(path, std::ios::trunc);
                    out_file.precision(17);
                    out_file << "# tag=block4_wo_output_" << i
                             << " size=" << dec.size()
                             << " scale_log=" << log2(h3[i].scale())
                             << "\n";
                    for (double v : dec) out_file << v << "\n";
                }
                cout << "[BLB block4 Wo] dumped Wo output to "
                     << wo_dump_dir << endl;
            }
        }
        auto dump_block4_ct_vector =
            [&](const std::vector<Ciphertext> &cts,
                const char *env_name,
                const std::string &prefix) {
                const char *dump_dir = std::getenv(env_name);
                if (!(dump_dir && dump_dir[0])) return;
                for (int i = 0; i < (int)cts.size(); ++i) {
                    Plaintext pt_dbg;
                    std::vector<double> dec(slot, 0.0);
                    he->decryptor->decrypt(cts[i], pt_dbg);
                    he->encoder->decode(pt_dbg, dec);
                    std::string path = std::string(dump_dir)
                        + "/" + prefix + "_" + std::to_string(i) + ".txt";
                    std::ofstream out_file(path, std::ios::trunc);
                    out_file.precision(17);
                    out_file << "# tag=" << prefix << "_" << i
                             << " size=" << dec.size()
                             << " scale_log=" << log2(cts[i].scale())
                             << "\n";
                    for (double v : dec) out_file << v << "\n";
                }
                cout << "[BLB block4 dump] dumped " << prefix
                     << " to " << dump_dir << endl;
            };
        if (const char* env_stop = std::getenv("BLB_STOP_AFTER_BLOCK4_WO")) {
            if (env_stop[0] && env_stop[0] != '0') {
                cout << "[BLB block4] ALICE exits after Wo projection for "
                     << "BLB_STOP_AFTER_BLOCK4_WO" << endl;
                std::exit(0);
            }
        }
        // ----- BLB streaming release (pp_2) -----
        if (streaming_preprocess && party == sci::ALICE) {
            linear.release_pp_2(layer_id);
            cout << "[stream] released pp_2[" << layer_id << "]" << endl;
        }
        vector<Ciphertext> ffn_residual_cts;
        vector<Ciphertext> sigma;
        Ciphertext X_sum2;
        if (use_block4_sv_scale_plan) {
            const int L = data.image_size;
            const int attn_out_log =
                (int)std::llround(std::log2(h3[0].scale()));
            constexpr int kBlock4LnMeanProductLog = 116;
            const int kBlock4LnInvDMeanScaleLog =
                kBlock4LnMeanProductLog - attn_out_log;
            constexpr int kBlock4LnMeanLog = 56;
            constexpr int kBlock4LnSquareLog = 52;
            constexpr int kBlock4LnInvDVarScaleLog = 43;
            constexpr int kBlock4LnVarLog = 35;
	            const char* compact_chain_env =
	                std::getenv("BLB_BLOCK4_LN_COMPACT_CHAIN");
	            const bool block4_ln_compact_chain =
	                (compact_chain_env && compact_chain_env[0])
	                    ? compact_chain_env[0] != '0'
	                    : h3[0].coeff_modulus_size() <= 3;
	    const int block4_ln_mean_pt_log =
	        blb_env_int("BLB_BLOCK4_LN_MEAN_PT_SCALE",
	                        block4_fused_stage
	                    ? 14
	                    : (block4_strict_graph
	                    ? 20
	                    : (block4_ln_compact_chain
	                ? 20
	                : kBlock4LnInvDMeanScaleLog)));
	    const int block4_ln_mean_log =
	        blb_env_int("BLB_BLOCK4_LN_MEAN_OUT_SCALE",
	                    block4_fused_stage
	                    ? 49
	                    : (block4_strict_graph
	                    ? 31
	                    : (block4_ln_compact_chain
	                ? (attn_out_log + block4_ln_mean_pt_log - 60)
	                : kBlock4LnMeanLog)));
	    const int block4_ln_square_log =
	        blb_env_int("BLB_BLOCK4_LN_SQUARE_OUT_SCALE",
	                    block4_fused_stage
	                    ? 38
	                    : (block4_strict_graph
	                    ? 62
	                    : (block4_ln_compact_chain
	                ? std::max(12, 2 * block4_ln_mean_log - 60)
	                : kBlock4LnSquareLog)));
	    const int block4_ln_var_pt_log =
	        blb_env_int("BLB_BLOCK4_LN_VAR_PT_SCALE",
                        block4_fused_stage
                    ? 15
                    : (block4_strict_graph
                    ? 20
                    : (block4_ln_compact_chain
	                ? 20
	                : kBlock4LnInvDVarScaleLog)));
	    const bool block4_ln_square_rescale =
	        blb_env_int("BLB_BLOCK4_LN_SQUARE_RESCALE",
                                block4_fused_stage
                                    ? 1
                                    : (block4_strict_graph ? 0 : 1)) != 0;
	    const bool block4_ln_var_rescale =
	        blb_env_int("BLB_BLOCK4_LN_VAR_RESCALE",
                                block4_fused_stage
                                ? 0
                                : (block4_strict_graph
                                ? 1
                                : (block4_ln_compact_chain ? 0 : 1))) != 0;
	    const int block4_ln_var_log =
	        blb_env_int("BLB_BLOCK4_LN_VAR_OUT_SCALE",
	                    block4_fused_stage
	                    ? 53
	                    : (block4_strict_graph
	                    ? 28
	                    : (block4_ln_compact_chain
	                ? (block4_ln_square_log + block4_ln_var_pt_log)
	                : kBlock4LnVarLog)));
            vector<double> inv_D(slot, 1.0 / (double)COMMON_DIM);
            vector<double> inv_D_mask(slot, 0.0);
            vector<double> all_1(slot, 1.0);
            double block4_ln_plain_encode_s = 0.0;
#define BLB_BLOCK4_LN_TIME_ENCODE(...)                                       \
            do {                                                             \
                auto blb_encode_start = high_resolution_clock::now();        \
                __VA_ARGS__;                                                 \
                block4_ln_plain_encode_s +=                                  \
                    ((high_resolution_clock::now() - blb_encode_start)       \
                     .count() / 1e+9);                                       \
            } while (0)
            const char* real_square_env =
                std::getenv("BLB_BLOCK4_LN_REAL_SQUARE");
            const bool block4_ln_real_square =
                real_square_env && real_square_env[0] &&
                real_square_env[0] != '0';
            const double variance_norm =
                (block4_ln_real_square ? 0.25 : 1.0)
                / (double)COMMON_DIM;
            for (int i = 0; i < L; i++) inv_D_mask[i] = variance_norm;
            vector<double> inv_D_var_full(slot, variance_norm);

            cout << "[BLB block4 LN] scale plan: AttnOut 2^"
                 << attn_out_log << ", mean ct*pt "
                 << (attn_out_log + block4_ln_mean_pt_log)
                 << "->" << block4_ln_mean_log
                 << " using invD/all1 scale 2^"
                 << block4_ln_mean_pt_log
                 << ", square "
                 << (2 * block4_ln_mean_log) << "->"
                 << block4_ln_square_log
                 << (block4_ln_square_rescale
                     ? " (rescale)"
                     : " (metadata/no-rescale)")
                 << ", variance ct*pt "
                 << (block4_ln_square_log + block4_ln_var_pt_log)
                 << (block4_ln_var_rescale ? "->" : " no-rescale ->")
                 << block4_ln_var_log
                 << (block4_ln_compact_chain
                     ? " (compact chain after Block4 half-pack rescale)"
                     : "")
                 << ", sigma-square="
                 << (block4_ln_real_square
                     ? "real-part via z+conj then /4"
                     : "raw complex square")
                 << endl;
            const auto block4_ln_ctx =
                he->context->get_context_data(h3[0].parms_id());
            const int block4_ln_scale_bound =
                block4_ln_ctx
                    ? (int)block4_ln_ctx->total_coeff_modulus_bit_count()
                    : 0;
            int block4_ln_safe_attn_log = attn_out_log;
            if (block4_ln_scale_bound > 0 &&
                block4_ln_safe_attn_log + block4_ln_mean_pt_log
                    >= block4_ln_scale_bound) {
                block4_ln_safe_attn_log =
                    block4_ln_scale_bound - block4_ln_mean_pt_log - 1;
                cout << "[BLB block4 LN] SEAL scale guard: using temporary "
                     << "metadata scale 2^" << block4_ln_safe_attn_log
                     << " for Block4 LN ct*pt products (actual ciphertext "
                     << "payload remains AttnOut 2^" << attn_out_log
                     << ", bound=" << block4_ln_scale_bound << ")"
                     << endl;
            }
            double block4_ln_safe_attn_scale =
                std::pow(2.0, block4_ln_safe_attn_log);
            const int block4_ln_input_target_log =
                blb_env_int("BLB_BLOCK4_LN_INPUT_TARGET_SCALE",
                            attn_out_log);

            // Real attention residual: LNpart2 output was converted through
            // CKKS->MPC, re-encoded under Block4's HE params at the Wo output
            // scale, then aligned with a real all-one lift+rescale before add
            // when the residual branch scale is not the addend scale.
            if (use_real_residual) {
                for (int i = 0; i < (int)h3.size(); i++) {
                    blb_align_residual_for_add(
                        he, enc_residual[i], h3[i],
                        "block4_attention_residual_l" +
                            std::to_string(layer_id),
                        i == 0);
                    he->evaluator->add_inplace(h3[i], enc_residual[i]);
                }
                cout << "[BLB residual] L" << layer_id
                     << " added real residual at Wo output level="
                     << h3[0].coeff_modulus_size()
                     << " scale=2^" << log2(h3[0].scale()) << endl;
                const char* project_env =
                    std::getenv("BLB_BLOCK4_REAL_PROJECT");
                const bool real_project =
                    project_env && project_env[0] && project_env[0] != '0';
                if (real_project) {
                    vector<double> half_vec(slot, 0.5);
                    Plaintext half_pt;
                    // scale=2 encodes 0.5 exactly as integer 1.  The
                    // projection is debug-only because it raises the CKKS
                    // metadata scale by one bit and changes the LN scale plan.
                    BLB_BLOCK4_LN_TIME_ENCODE(
                        he->encoder->encode(
                            half_vec, h3[0].parms_id(), 2.0, half_pt));
                    for (int i = 0; i < (int)h3.size(); i++) {
                        Ciphertext conj;
                        he->evaluator->complex_conjugate(
                            h3[i], *he->gal_keys, conj);
                        he->evaluator->add_inplace(h3[i], conj);
                        Plaintext half_i = half_pt;
                        if (half_i.parms_id() != h3[i].parms_id()) {
                            he->evaluator->mod_switch_to_inplace(
                                half_i, h3[i].parms_id());
                        }
                        he->evaluator->multiply_plain_inplace(h3[i], half_i);
                    }
                    cout << "[BLB residual] L" << layer_id
                         << " real-projected residual sum before LN square"
                         << endl;
                }
            } else {
                cout << "[BLB residual] L" << layer_id
                     << " using legacy simulated residual (h3+h3)" << endl;
                for (int i = 0; i < (int)h3.size(); i++) {
                    Ciphertext tmp = h3[i];
                    he->evaluator->add_inplace(h3[i], tmp);
                }
            }
            if (block4_ln_input_target_log > 0) {
                int bridge_count = 0;
                for (int i = 0; i < (int)h3.size(); i++) {
                    const int before_bridge_log = blb_scale_log2_round(h3[i]);
                    if (before_bridge_log > block4_ln_input_target_log) {
                        const bool ok = blb_upscale_then_rescale_to(
                            he, h3[i], block4_ln_input_target_log,
                            "block4_ln_input_bridge_l" +
                                std::to_string(layer_id),
                            i == 0);
                        if (!ok) {
                            cerr << "[BLB block4 LN input bridge] failed "
                                 << "to prepare LN input: current=2^"
                                 << before_bridge_log << " target=2^"
                                 << block4_ln_input_target_log << endl;
                            std::exit(1);
                        }
                        bridge_count++;
                    } else if (before_bridge_log <
                               block4_ln_input_target_log) {
                        cerr << "[BLB block4 LN input bridge] cannot raise "
                             << "LN input scale without changing the fused "
                             << "graph chain: current=2^" << before_bridge_log
                             << " target=2^" << block4_ln_input_target_log
                             << endl;
                        std::exit(1);
                    }
                }
                block4_ln_safe_attn_log = blb_scale_log2_round(h3[0]);
                block4_ln_safe_attn_scale =
                    std::pow(2.0, block4_ln_safe_attn_log);
                if (bridge_count > 0) {
                    cout << "[BLB block4 LN input bridge] aligned "
                         << bridge_count << " ct(s) to LN input scale=2^"
                         << block4_ln_safe_attn_log
                         << " level=" << h3[0].coeff_modulus_size()
                         << " before mean/square" << endl;
                }
            }
            dump_step4_ct(h3[0], "after residual keep AttnOut scale ct0");
            dump_block4_ct_vector(h3, "BLB_BLOCK4_POST_RESIDUAL_DUMP_DIR",
                                  "block4_post_residual");
            if (export_block4_ffn_residual) {
                ffn_residual_cts = h3;
                cout << "[BLB FFN residual legacy] L" << layer_id
                     << " captured Block4 output (unused; right-LN part2 "
                     << "residual is exported by Block5 step6) (#cts="
                     << ffn_residual_cts.size() << ", scale=2^"
                     << log2(ffn_residual_cts[0].scale()) << ")" << endl;
            }

            vector<Ciphertext> X_avg;
            X_avg.reserve(h3.size());
            for (int i = 0; i < (int)h3.size(); i++) {
                X_avg.push_back(h3[i]);
            }
            for (int i = 1; i <= std::log2(slot / L); i++) {
                for (int j = 0; j < (int)X_avg.size(); j++) {
                    Ciphertext tmp;
                    he->evaluator->rotate_vector(
                        X_avg[j], (int64_t)std::pow(2, i - 1) * L,
                        *he->gal_keys, tmp);
                    he->evaluator->add_inplace(X_avg[j], tmp);
                }
            }
            Ciphertext X_sum = X_avg[0];
            for (int i = 1; i < (int)X_avg.size(); i++) {
                he->evaluator->add_inplace(X_sum, X_avg[i]);
            }
            for (int i = 0; i < (int)X_avg.size(); i++) {
                X_avg[i] = X_sum;
            }

            Plaintext inv_D_p38;
            BLB_BLOCK4_LN_TIME_ENCODE(
                he->encoder->encode(inv_D, X_avg[0].parms_id(),
                                    std::pow(2.0, block4_ln_mean_pt_log),
                                    inv_D_p38));
            for (int i = 0; i < (int)X_avg.size(); i++) {
                Plaintext inv_i = inv_D_p38;
                if (inv_i.parms_id() != X_avg[i].parms_id())
                    he->evaluator->mod_switch_to_inplace(inv_i, X_avg[i].parms_id());
                X_avg[i].scale() = block4_ln_safe_attn_scale;
                he->evaluator->multiply_plain_inplace(X_avg[i], inv_i);
                he->evaluator->rescale_to_next_inplace(X_avg[i]);
                X_avg[i].scale() = std::pow(2.0, block4_ln_mean_log);
            }
            dump_step4_ct(X_avg[0], "after LN1 mean ct0");
            dump_block4_ct_vector(X_avg, "BLB_BLOCK4_LN_MEAN_DUMP_DIR",
                                  "block4_ln_mean");

            Plaintext one_p38;
            BLB_BLOCK4_LN_TIME_ENCODE(
                he->encoder->encode(all_1, h3[0].parms_id(),
                                    std::pow(2.0, block4_ln_mean_pt_log),
                                    one_p38));
            for (int i = 0; i < (int)h3.size(); i++) {
                Plaintext one_i = one_p38;
                if (one_i.parms_id() != h3[i].parms_id())
                    he->evaluator->mod_switch_to_inplace(one_i, h3[i].parms_id());
                h3[i].scale() = block4_ln_safe_attn_scale;
                he->evaluator->multiply_plain_inplace(h3[i], one_i);
                he->evaluator->rescale_to_next_inplace(h3[i]);
                h3[i].scale() = std::pow(2.0, block4_ln_mean_log);
                if (h3[i].parms_id() != X_avg[i].parms_id())
                    he->evaluator->mod_switch_to_inplace(h3[i], X_avg[i].parms_id());
                h3[i].scale() = X_avg[i].scale();
                he->evaluator->sub_inplace(h3[i], X_avg[i]);
            }
            dump_step4_ct(h3[0], "after LN1 x-mean ct0");
            dump_block4_ct_vector(h3, "BLB_BLOCK4_LN_XMEAN_DUMP_DIR",
                                  "block4_ln_xmean");

            const char* sigma_mpc_env_for_he =
                std::getenv("BLB_BLOCK4_SIGMA_MPC");
            const bool sigma_from_mpc_for_he =
                (sigma_mpc_env_for_he && sigma_mpc_env_for_he[0])
                    ? sigma_mpc_env_for_he[0] != '0'
                    : !block4_fused_stage;
            const bool skip_he_sigma_when_mpc =
                sigma_from_mpc_for_he &&
                (blb_env_int("BLB_BLOCK4_SKIP_HE_SIGMA_WHEN_MPC",
                             0) != 0);
            if (skip_he_sigma_when_mpc) {
                he->encryptor->encrypt_zero(h3[0].parms_id(), X_sum2);
                X_sum2.scale() = std::pow(2.0, block4_ln_var_log);
                cout << "[BLB block4 sigma] skipping HE variance placeholder "
                     << "because BLB_BLOCK4_SIGMA_MPC will recompute sigma "
                     << "from MPC x_flat_avg; placeholder scale=2^"
                     << block4_ln_var_log
                     << " level=" << X_sum2.coeff_modulus_size() << endl;
            } else {
                sigma.reserve(h3.size());
                for (int i = 0; i < (int)h3.size(); i++) {
                    sigma.push_back(h3[i]);
                    if (block4_ln_real_square) {
                        Ciphertext conj;
                        he->evaluator->complex_conjugate(
                            sigma[i], *he->gal_keys, conj);
                        he->evaluator->add_inplace(sigma[i], conj);
                    }
                    he->evaluator->square_inplace(sigma[i]);
                    he->evaluator->relinearize_inplace(sigma[i],
                                                       *he->relin_keys);
                    if (block4_ln_square_rescale) {
                        he->evaluator->rescale_to_next_inplace(sigma[i]);
                    }
                    sigma[i].scale() = std::pow(2.0, block4_ln_square_log);
                }
                dump_step4_ct(sigma[0], "after LN1 square ct0");

                const int block4_ln_default_var_reduce_steps =
                    (int)std::log2(slot / L);
                const int block4_ln_var_reduce_steps =
                    blb_env_int("BLB_BLOCK4_LN_VAR_REDUCE_STEPS",
                                block4_ln_default_var_reduce_steps);
                cout << "[BLB block4 LN] variance HE reduce steps="
                     << block4_ln_var_reduce_steps
                     << " (default="
                     << block4_ln_default_var_reduce_steps
                     << ", slot/L=" << (slot / L)
                     << ", sigma_cts=" << sigma.size()
                     << ")" << endl;
                for (int i = 1; i <= block4_ln_var_reduce_steps; i++) {
                    for (int j = 0; j < (int)sigma.size(); j++) {
                        Ciphertext tmp;
                        he->evaluator->rotate_vector(
                            sigma[j], (int64_t)std::pow(2, i - 1) * L,
                            *he->gal_keys, tmp);
                        he->evaluator->add_inplace(sigma[j], tmp);
                    }
                }
                dump_step4_ct(sigma[0], "after LN1 square reduce ct0");
                X_sum2 = sigma[0];
                for (int i = 1; i < (int)sigma.size(); i++) {
                    he->evaluator->add_inplace(X_sum2, sigma[i]);
                }
                dump_step4_ct(X_sum2, "after LN1 variance sum before invD ct0");
                const bool block4_ln_var_sparse_mask =
                    blb_env_int("BLB_BLOCK4_LN_VAR_SPARSE_MASK",
                                block4_fused_stage ? 0 : 1) != 0;
                cout << "[BLB block4 LN] variance invD plaintext="
                     << (block4_ln_var_sparse_mask ? "sparse-mask" : "full")
                     << " scale=2^" << block4_ln_var_pt_log
                     << " value=" << variance_norm << endl;
                Plaintext inv_D_var_p43;
                BLB_BLOCK4_LN_TIME_ENCODE(
                    he->encoder->encode(block4_ln_var_sparse_mask
                                             ? inv_D_mask
                                             : inv_D_var_full,
                                        X_sum2.parms_id(),
                                        std::pow(2.0, block4_ln_var_pt_log),
                                        inv_D_var_p43));
                he->evaluator->multiply_plain_inplace(X_sum2, inv_D_var_p43);
                if (block4_ln_var_rescale) {
                    he->evaluator->rescale_to_next_inplace(X_sum2);
                }
                X_sum2.scale() = std::pow(2.0, block4_ln_var_log);
                dump_step4_ct(X_sum2, "after LN1 variance ct0");
            }
            cout << "[BLB BLOCK4 OFFLINE] phase=ln_part1_constant_plain_encode_offline_reusable"
                 << " seconds=" << block4_ln_plain_encode_s << endl;
#undef BLB_BLOCK4_LN_TIME_ENCODE
        } else {
        // encode weight once
        int L = data.image_size;
        vector<double> inv_D(slot, 1.0/768);
        vector<double> all_1(slot, 1);
        vector<double> mask(slot,0);
        Plaintext inv_D_p,inv_D_p2,mask_p,scale_up;
        Ciphertext util_ct,util_ct2;
        const bool h3_needs_residual_rescale = (log2(h3[0].scale()) > 60.0);
        const bool low_scale_ln = !h3_needs_residual_rescale;
        if (h3_needs_residual_rescale) {
            he->evaluator->rescale_to_next(h3[0],util_ct);
        } else {
            util_ct = h3[0];
        }
        for(int i=0;i<L;i++){
            mask[i] = 1;
        }
        he->encoder->encode(inv_D, util_ct.parms_id(), pow(2,he->he_scale), inv_D_p);
        he->encoder->encode(all_1, util_ct.parms_id(), pow(2,he->he_scale), scale_up);
        {
            he->evaluator->multiply_plain(util_ct,scale_up,util_ct2);
            he->evaluator->rescale_to_next_inplace(util_ct2);
            util_ct2.scale() = pow(util_ct2.scale(),2);
            he->evaluator->rescale_to_next_inplace(util_ct2);
        }
        he->encoder->encode(mask, util_ct2.parms_id(), pow(2,he->he_scale), mask_p);
        he->encoder->encode(inv_D, util_ct2.parms_id(), pow(2,he->he_scale), inv_D_p2);

        // begin computation
        cout << "OK7" << endl;
        // 模拟residual.  If linear_2 already produced the LN target scale
        // (~2^41), keep it there; otherwise consume one level to align it.
        for(int i=0;i<h3.size();i++){
            Ciphertext tmp = Ciphertext(h3[i]);
            he->evaluator->add_inplace(h3[i], tmp);
            if (h3_needs_residual_rescale) {
                he->evaluator->rescale_to_next_inplace(h3[i]);
                he->evaluator->relinearize_inplace(h3[i], *he->relin_keys);
            }
        }
        dump_step4_ct(h3[0], "after residual scale-align ct0");
        cout << "OK1" << endl;
        // 开始计算layernorm
        // 1. X_sum
        vector<Ciphertext> X_avg;
        for(int i=0;i<h3.size();i++){
            Ciphertext tmp = Ciphertext(h3[i]);
            X_avg.push_back(tmp);
        }
        const int block4_ln_reduce_threads =
            blb_he_core_threads_for_basic("BLB_BLOCK4_LN_REDUCE_THREADS",
                                          std::max<size_t>(1, h3.size()));
        for(int i=1;i<=std::log2(slot/L);i++){
            #pragma omp parallel for num_threads(block4_ln_reduce_threads)
            for(int j=0;j<h3.size();j++){
                Ciphertext tmp;
                he->evaluator->rotate_vector(X_avg[j],pow(2,i-1)*L,*he->gal_keys,tmp);
                he->evaluator->add_inplace(X_avg[j],tmp);
            }
        }
        cout << "OK1" << endl;
        Ciphertext X_sum = Ciphertext(X_avg[0]);
        for(int i=1;i<X_avg.size();i++){
            he->evaluator->add_inplace(X_sum,X_avg[i]);
        }
        #pragma omp parallel for num_threads(block4_ln_reduce_threads)
        for(int i=0;i<X_avg.size();i++){
            X_avg[i] = Ciphertext(X_sum);
        }
        cout << "OK2" << endl;
        // 2. X_avg, scale=4s-60
        if (low_scale_ln) {
            Plaintext inv_D_p_low;
            he->encoder->encode(inv_D, h3[0].parms_id(), pow(2, 60),
                                inv_D_p_low);
            for(int i=0;i<X_avg.size();i++){
                he->evaluator->multiply_plain_inplace(X_avg[i],inv_D_p_low);
                he->evaluator->rescale_to_next_inplace(X_avg[i]);
            }
        } else {
            for(int i=0;i<X_avg.size();i++){
                he->evaluator->multiply_plain_inplace(X_avg[i],inv_D_p);
            }
        }
        cout << "OK3" << endl;
        /*
           3. scale up h3 (that is, x) from 3s-60 to 4s-60, thus h3 can sub X_avg
           4. sigma = h3 = h3-X_avg
           do 1*rs; then scale = 4s-60*2=52, Q = [60, 40, 60, 60]
        */ 
        cout << "h3.scale:" << log2(h3[0].scale()) << endl;
        cout << "X_avg.scale:" << log2(X_avg[0].scale()) << endl;
        if (low_scale_ln) {
            for(int i=0;i<h3.size();i++){
                he->evaluator->mod_switch_to_inplace(h3[i], X_avg[i].parms_id());
                h3[i].scale() = X_avg[i].scale();
                he->evaluator->sub_inplace(h3[i],X_avg[i]);
            }
        } else {
            for(int i=0;i<h3.size();i++){
                he->evaluator->multiply_plain_inplace(h3[i],scale_up);
                he->evaluator->sub_inplace(h3[i],X_avg[i]);
                he->evaluator->rescale_to_next_inplace(h3[i]);
            }
        }
        dump_step4_ct(h3[0], "after LN1 x-mean ct0");
        cout << "OK4" << endl;
        /*
            compute X_sum2=sigma^2, 注意sigma^2维度需要mask成(L,1),为了降低后面sqrt维度
            同时把h3转化为 scale: 12, Q:60 by 2*ms, 1*rs
            sigma scale = 52^2-60, Q = [60, 40, 60]
        */ 
        cout << "h3.scale:" << log2(h3[0].scale()) << endl;
        for(int i=0;i<h3.size();i++){
            Ciphertext tmp = Ciphertext(h3[i]);
            sigma.push_back(tmp);
            he->evaluator->square_inplace(sigma[i]);
            he->evaluator->relinearize_inplace(sigma[i], *he->relin_keys);
            he->evaluator->rescale_to_next_inplace(sigma[i]);
            if (low_scale_ln) {
                he->evaluator->mod_switch_to_inplace(h3[i], sigma[i].parms_id());
            } else {
                he->evaluator->mod_switch_to_next_inplace(h3[i]);
                he->evaluator->mod_switch_to_next_inplace(h3[i]);
            }
            // he->evaluator->rescale_to_next_inplace(h3[i]);
        }
        cout << "OK5" << endl;
        for(int i=1;i<=std::log2(slot/L);i++){
            #pragma omp parallel for num_threads(block4_ln_reduce_threads)
            for(int j=0;j<sigma.size();j++){
                Ciphertext tmp;
                he->evaluator->rotate_vector(sigma[j],pow(2,i-1)*L,*he->gal_keys,tmp);
                he->evaluator->add_inplace(sigma[j],tmp);
            }
        }
        cout << "OK5" << endl;
        X_sum2 = Ciphertext(sigma[0]);
        for(int i=1;i<sigma.size();i++){
            he->evaluator->add_inplace(X_sum2,sigma[i]);
        }
        cout << "OK5" << endl;
        if (low_scale_ln) {
            Plaintext mask_p_low;
            he->encoder->encode(mask, X_sum2.parms_id(), pow(2, 20),
                                mask_p_low);
            he->evaluator->multiply_plain_inplace(X_sum2,mask_p_low);
        } else {
            he->evaluator->multiply_plain_inplace(X_sum2,mask_p);
        }
        cout << "OK6" << endl;
        if (low_scale_ln) {
            int inv_d2_scale_log =
                60 + 20 - (int)std::round(std::log2(X_sum2.scale()));
            if (inv_d2_scale_log < 20) inv_d2_scale_log = 20;
            if (inv_d2_scale_log > 58) inv_d2_scale_log = 58;
            Plaintext inv_D_p2_low;
            he->encoder->encode(inv_D, X_sum2.parms_id(),
                                pow(2, inv_d2_scale_log), inv_D_p2_low);
            he->evaluator->multiply_plain_inplace(X_sum2,inv_D_p2_low);
            he->evaluator->rescale_to_next_inplace(X_sum2);
        } else {
            he->evaluator->multiply_plain_inplace(X_sum2,inv_D_p2);
            //before scale=130, Q=[60, 40, 60]; after 2*rs scale = 30, Q = 60
            he->evaluator->rescale_to_next_inplace(X_sum2);
        }
        dump_step4_ct(X_sum2, "after LN1 variance ct0");
        }
        // he->evaluator->rescale_to_next_inplace(X_sum2);
        blb_block4_mark("alice_he_residual_and_ln_part1");
        this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        cout << "block 4 time:" << ((high_resolution_clock::now() - start2)).count()/1e+9 << endl;
        // exit(0);
        start = high_resolution_clock::now();
        PRG128 prg;
        /*
            生成r并计算x-r，这一过程极为复杂，暂时令r=0
        */
        cout << "num of output cts:" << sigma.size()+1 << endl;
        cout << "bitwidth of h3 ct:" << h3[0].coeff_modulus_size() << endl;
        cout << "bitwidth of X_sum2 ct:" << X_sum2.coeff_modulus_size() << endl;
        const bool block4_output_safe_ckks2mpc =
            blb_env_int("BLB_BLOCK4_OUTPUT_SAFE_CKKS2MPC",
                        block4_fused_stage ? 1 : 0) != 0;
        const int block4_output_ckks2mpc_scale =
            blb_env_int("BLB_BLOCK4_OUTPUT_CKKS2MPC_SCALE",
                        block4_fused_stage ? 33 : bitwidth);
        if (block4_output_safe_ckks2mpc) {
            for (int i = 0; i < (int)h3.size(); i++) {
                const int before_scale = blb_scale_log2_round(h3[i]);
                if (before_scale > block4_output_ckks2mpc_scale) {
                    const bool ok = blb_upscale_then_rescale_to(
                        he, h3[i], block4_output_ckks2mpc_scale,
                        "block4_xmean_ckks2mpc_l" +
                            std::to_string(layer_id),
                        i == 0);
                    if (!ok) {
                        cerr << "[BLB block4 output safe ckks2mpc] failed "
                             << "to prepare h3 for CKKS->MPC: current=2^"
                             << before_scale << " target=2^"
                             << block4_output_ckks2mpc_scale << endl;
                        std::exit(1);
                    }
                }
            }
            cout << "[BLB block4 output safe ckks2mpc] h3 prepared at scale=2^"
                 << blb_scale_log2_round(h3[0])
                 << " level=" << h3[0].coeff_modulus_size()
                 << " target=2^" << block4_output_ckks2mpc_scale
                 << endl;

            const int sigma_before_scale = blb_scale_log2_round(X_sum2);
            if (sigma_before_scale > block4_output_ckks2mpc_scale &&
                X_sum2.coeff_modulus_size() > 1) {
                const bool ok = blb_upscale_then_rescale_to(
                    he, X_sum2, block4_output_ckks2mpc_scale,
                    "block4_sigma_ckks2mpc_l" + std::to_string(layer_id),
                    true);
                if (!ok) {
                    cerr << "[BLB block4 output safe ckks2mpc] failed "
                         << "to prepare sigma for CKKS->MPC: current=2^"
                         << sigma_before_scale << " target=2^"
                         << block4_output_ckks2mpc_scale << endl;
                    std::exit(1);
                }
            } else if (sigma_before_scale > block4_output_ckks2mpc_scale) {
                cout << "[BLB block4 output safe ckks2mpc] sigma kept at "
                     << "scale=2^" << sigma_before_scale
                     << " level=" << X_sum2.coeff_modulus_size()
                     << " because no lower CKKS level remains; "
                     << "use wide sigma CKKS->MPC conversion"
                     << endl;
            }
            cout << "[BLB block4 output safe ckks2mpc] sigma prepared at scale=2^"
                 << blb_scale_log2_round(X_sum2)
                 << " level=" << X_sum2.coeff_modulus_size()
                 << " target=2^" << block4_output_ckks2mpc_scale
                 << endl;
        }
        vector<Ciphertext> enc_sigma;
        enc_sigma.push_back(X_sum2);
        cout << "h3.scale:" << log2(h3[0].scale()) << endl;
        cout << "enc_sigma.scale:" << log2(enc_sigma[0].scale()) << endl;
        vector<Ciphertext> h3_half(num_cts_ln/2);
        if(no_half_pack){
            send_encrypted_vector(io, h3);
        }
        else if(num_cts_ln%2==0){
            for(int i=0;i<h3_half.size();i++){
                h3_half[i] = h3[i];
            }
            send_encrypted_vector(io, h3_half);
        }
        else{
            send_encrypted_vector(io, h3);
        }
        send_encrypted_vector(io, enc_sigma);
        if (export_block4_ffn_residual) {
            if (no_half_pack) {
                send_encrypted_vector(io, ffn_residual_cts);
            } else if (num_cts_ln % 2 == 0) {
                vector<Ciphertext> ffn_residual_half(num_cts_ln / 2);
                for (int i = 0; i < (int)ffn_residual_half.size(); i++) {
                    ffn_residual_half[i] = ffn_residual_cts[i];
                }
                send_encrypted_vector(io, ffn_residual_half);
            } else {
                send_encrypted_vector(io, ffn_residual_cts);
            }
        }
        this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block4_mark("alice_send_block4_output_cts");
        start = high_resolution_clock::now();
        Plaintext tmp;
        vector<double> pod_matrix(poly_modulus_degree/2, 0.0);
        if(no_half_pack){
            for(int i=0;i<h3.size();i++){
                he->encoder->encode(pod_matrix, h3[i].parms_id(),
                                    h3[i].scale(), tmp);
                x_avg_pts[i] = tmp;
            }
            if (export_block4_ffn_residual) {
                for(int i=0;i<(int)ffn_residual_cts.size();i++){
                    he->encoder->encode(pod_matrix,
                                        ffn_residual_cts[i].parms_id(),
                                        ffn_residual_cts[i].scale(), tmp);
                    ffn_residual_pts[i] = tmp;
                }
            }
        }
        else if(num_cts_ln%2==0){
            for(int i=0;i<h3_half.size();i++){
                he->encoder->encode(pod_matrix, h3_half[i].parms_id(), h3_half[i].scale(), tmp);
                x_avg_pts_half[i] = tmp;
            }
            if (export_block4_ffn_residual) {
                for(int i=0;i<num_cts_ln/2;i++){
                    he->encoder->encode(pod_matrix,
                                        ffn_residual_cts[i].parms_id(),
                                        ffn_residual_cts[i].scale(), tmp);
                    ffn_residual_pts_half[i] = tmp;
                }
            }
        }
        else{
            for(int i=0;i<h3.size();i++){
                he->encoder->encode(pod_matrix, h3[i].parms_id(), h3[i].scale(), tmp);
                x_avg_pts[i] = tmp;
            }
            if (export_block4_ffn_residual) {
                for(int i=0;i<(int)ffn_residual_cts.size();i++){
                    he->encoder->encode(pod_matrix,
                                        ffn_residual_cts[i].parms_id(),
                                        ffn_residual_cts[i].scale(), tmp);
                    ffn_residual_pts[i] = tmp;
                }
            }
        }
        he->encoder->encode(pod_matrix, X_sum2.parms_id(), X_sum2.scale(), tmp);
        sigma_pts[0] = tmp;
        this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block4_mark("alice_prepare_zero_block4_output_pts");
    }
    this->ct_transfer_comm += this->get_comm();
    this->ct_transfer_round += this->get_round();
    // cout << "send and receive cts, comm:" << this->get_comm() << endl;
    // cout << "send and receive cts, round:" << this->get_round() << endl;
    cout << "send and receive done in linear4_add_layernorm_part1" << endl;
    vector<vector<HE_CKKS::scalar_t>> vec_x_avg(x_avg_pts.size());
    vector<vector<HE_CKKS::scalar_t>> vec_sigma(sigma_pts.size());
    vector<vector<HE_CKKS::scalar_t>> vec_ffn_residual(
        ffn_residual_pts.size());
    const int block4_output_mpc_ell =
        blb_env_int("BLB_BLOCK4_OUTPUT_MPC_ELL",
                    blb_fused_block4_enabled(layer_id) ? 60 : bitwidth);
    const int block4_output_mpc_scale =
        blb_env_int("BLB_BLOCK4_OUTPUT_MPC_SCALE",
                    blb_fused_block4_enabled(layer_id)
                        ? blb_env_int("BLB_BLOCK4_OUTPUT_CKKS2MPC_SCALE", 33)
                        : s);
    start = high_resolution_clock::now();
    if(no_half_pack){
        vec_x_avg = ckks_to_mpc(x_avg_pts, poly_modulus_degree,
                                he->get_Q(x_avg_pts[0]),
                                block4_output_mpc_ell,
                                block4_output_mpc_scale, he, false);
        if (export_block4_ffn_residual) {
            vec_ffn_residual = ckks_to_mpc(
                ffn_residual_pts, poly_modulus_degree,
                he->get_Q(ffn_residual_pts[0]), block4_output_mpc_ell,
                block4_output_mpc_scale, he, false);
        }
    }
    else if(num_cts_ln%2==0){
        vec_x_avg = ckks_to_mpc(
            x_avg_pts_half, poly_modulus_degree, he->get_Q(x_avg_pts_half[0]),
            block4_output_mpc_ell, block4_output_mpc_scale, he, true);
        if (export_block4_ffn_residual) {
            vec_ffn_residual = ckks_to_mpc(
                ffn_residual_pts_half, poly_modulus_degree,
                he->get_Q(ffn_residual_pts_half[0]), block4_output_mpc_ell,
                block4_output_mpc_scale, he, true);
        }
    }
    else{
        vec_x_avg = ckks_to_mpc(
            x_avg_pts, poly_modulus_degree, he->get_Q(x_avg_pts[0]),
            block4_output_mpc_ell, block4_output_mpc_scale, he, false);
        if (export_block4_ffn_residual) {
            vec_ffn_residual = ckks_to_mpc(
                ffn_residual_pts, poly_modulus_degree,
                he->get_Q(ffn_residual_pts[0]), block4_output_mpc_ell,
                block4_output_mpc_scale, he, false);
        }
    }
    const int block4_sigma_ckks2mpc_bitwidth =
        blb_env_int("BLB_BLOCK4_SIGMA_CKKS2MPC_BITWIDTH",
                    blb_fused_block4_enabled(layer_id) ? 60 : bitwidth);
    const int block4_sigma_mpc_ell_out =
        blb_env_int("BLB_BLOCK4_SIGMA_MPC_ELL_OUT",
                    std::max(block4_sigma_ckks2mpc_bitwidth,
                             block4_output_mpc_ell));
    vec_sigma = ckks_to_mpc(
        sigma_pts, poly_modulus_degree, he->get_Q(sigma_pts[0]),
        block4_sigma_mpc_ell_out, block4_output_mpc_scale, he, false);
    if (block4_sigma_mpc_ell_out > block4_output_mpc_ell) {
        const uint64_t block4_sigma_mask =
            (block4_output_mpc_ell >= 64)
                ? ~uint64_t{0}
                : ((uint64_t{1} << block4_output_mpc_ell) - 1);
        for (auto &row : vec_sigma) {
            for (auto &v : row) v &= block4_sigma_mask;
        }
        cout << "[BLB block4 sigma ckks2mpc] converted with wide ell="
             << block4_sigma_mpc_ell_out
             << " then locally reduced to ell=" << block4_output_mpc_ell
             << endl;
    }
    this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    blb_block4_mark("ckks_to_mpc_block4_outputs");
    cout << "vec_sigma.size():" << vec_sigma.size() << ", should be 1" << endl;
    this->conversion_comm += this->get_comm();
    this->conversion_round += this->get_round();
    // cout << "mpc_to_ckks comm:" << this->get_comm() << endl;
    // cout << "mpc_to_ckks round:" << this->get_round() << endl;
    cout << "bitwidth,s:" << bitwidth << "," << s
         << " block4_output_mpc_ell,s:" << block4_output_mpc_ell
         << "," << block4_output_mpc_scale << endl;
    FixArray x_flat_avg, sigma_flat, ffn_residual_flat;
    FPMath *fpmath = nonlinear.fpmath[0];
    x_flat_avg = fpmath->fix->input(party, num_cts_ln*slot,1, true,
                                    block4_output_mpc_ell,
                                    block4_output_mpc_scale);
    sigma_flat = fpmath->fix->input(party, data.image_size,1, true,
                                    block4_output_mpc_ell,
                                    block4_output_mpc_scale);
    if (export_block4_ffn_residual) {
        ffn_residual_flat = fpmath->fix->input(
            party, num_cts_ln * slot, 1, true, block4_output_mpc_ell,
            block4_output_mpc_scale);
    }
    for(int i=0;i<vec_x_avg.size();i++){
        for(int j=0;j<vec_x_avg[i].size();j++){
            x_flat_avg.data[i*vec_x_avg[i].size()+j] = vec_x_avg[i][j];
        }
    }
    for(int j=0;j<data.image_size;j++){
        sigma_flat.data[j] = vec_sigma[0][j];
    }
    x_flat_avg.ell = block4_output_mpc_ell;
    x_flat_avg.s = block4_output_mpc_scale;
    sigma_flat.ell = block4_output_mpc_ell;
    sigma_flat.s = block4_output_mpc_scale;
    if (export_block4_ffn_residual) {
        for(int i=0;i<(int)vec_ffn_residual.size();i++){
            for(int j=0;j<(int)vec_ffn_residual[i].size();j++){
                ffn_residual_flat.data[i*vec_ffn_residual[i].size()+j] =
                    vec_ffn_residual[i][j];
            }
        }
        ffn_residual_flat.ell = block4_output_mpc_ell;
        ffn_residual_flat.s = block4_output_mpc_scale;
        debug_reveal_stats(ffn_residual_flat,
                           "L" + std::to_string(layer_id)
                               + " bridge OUT ffn_residual for FFN2",
                           0, 8);
    }
    const char* sigma_mpc_env = std::getenv("BLB_BLOCK4_SIGMA_MPC");
    const bool sigma_from_mpc =
        (sigma_mpc_env && sigma_mpc_env[0])
            ? sigma_mpc_env[0] != '0'
            : !blb_fused_block4_enabled(layer_id);
    if (use_block4_sv_scale_plan && sigma_from_mpc) {
        const int L = data.image_size;
        const int hidden_dim = COMMON_DIM;
        const int blocks_per_ct = slot / L;
        const int blocks_per_half = slot / (2 * L);
        const int sigma_mpc_ell = blb_env_int("BLB_BLOCK4_SIGMA_MPC_ELL", 40);
        const int inv_d_scale = blb_env_int("BLB_BLOCK4_SIGMA_INV_SCALE", 20);
        cout << "[BLB block4 sigma] recomputing variance from MPC "
             << "x_flat_avg with secure mul: ell=" << sigma_mpc_ell
             << " s=" << s << " invD_scale=2^" << inv_d_scale
             << endl;

        FixArray x_sigma = fpmath->fix->extend(x_flat_avg, sigma_mpc_ell);
        x_sigma.signed_ = true;
        BoolArray msb_x = fpmath->fix->MSB(x_sigma);
        FixArray sq = fpmath->fix->mul(
            x_sigma, x_sigma, sigma_mpc_ell + s,
            msb_x.data, msb_x.data);
        sq = fpmath->fix->truncate_reduce(sq, s);
        sq.signed_ = true;
        sq.s = s;
        if (sq.ell != sigma_mpc_ell) {
            sq = fpmath->fix->reduce(sq, sigma_mpc_ell);
            sq.s = s;
            sq.signed_ = true;
        }

        FixArray sum_sq(party, L, true, sigma_mpc_ell, s);
        const uint64_t sum_mask =
            (sigma_mpc_ell >= 64)
                ? ~0ULL
                : ((1ULL << sigma_mpc_ell) - 1ULL);
        std::fill(sum_sq.data, sum_sq.data + L, 0ULL);
        for (int ct = 0; ct < num_cts_ln; ++ct) {
            if (no_half_pack) {
                const int base_feature = ct * blocks_per_ct;
                if (base_feature >= hidden_dim) continue;
                const int feature_count =
                    std::min(blocks_per_ct, hidden_dim - base_feature);
                for (int b = 0; b < feature_count; ++b) {
                    const int slot_base = ct * slot + b * L;
                    for (int row = 0; row < L; ++row) {
                        sum_sq.data[row] =
                            (sum_sq.data[row]
                             + (sq.data[slot_base + row] & sum_mask))
                            & sum_mask;
                    }
                }
            } else {
                for (int half = 0; half < 2; ++half) {
                    const int base_feature =
                        half * (hidden_dim / 2) + ct * blocks_per_half;
                    if (base_feature >= hidden_dim) continue;
                    const int feature_count =
                        std::min(blocks_per_half,
                                 hidden_dim - base_feature);
                    for (int b = 0; b < feature_count; ++b) {
                        const int slot_base =
                            ct * slot + half * (slot / 2) + b * L;
                        for (int row = 0; row < L; ++row) {
                            sum_sq.data[row] =
                                (sum_sq.data[row]
                                 + (sq.data[slot_base + row] & sum_mask))
                                & sum_mask;
                        }
                    }
                }
            }
        }

        FixArray inv_d = fpmath->fix->input(
            sci::PUBLIC, L,
            (uint64_t)std::llround(
                std::ldexp(1.0, inv_d_scale) / (double)hidden_dim),
            true, sigma_mpc_ell, inv_d_scale);
        BoolArray msb_sum = fpmath->fix->MSB(sum_sq);
        BoolArray all_0 =
            fpmath->bool_op->input(sci::ALICE, L, uint8_t(0));
        FixArray avg = fpmath->fix->mul(
            sum_sq, inv_d, sigma_mpc_ell + inv_d_scale,
            msb_sum.data, all_0.data);
        avg = fpmath->fix->truncate_reduce(avg, inv_d_scale);
        avg.signed_ = true;
        avg.s = s;
        if (avg.ell != bitwidth) {
            avg = fpmath->fix->reduce(avg, bitwidth);
            avg.s = s;
            avg.signed_ = true;
        }
        sigma_flat = avg;
        debug_reveal_stats(sigma_flat,
                           "L" + std::to_string(layer_id)
                               + " step4 OUT sigma_flat MPC recomputed",
                           0, 8);
        blb_block4_mark("mpc_recompute_block4_sigma");
    }
    map<char*,FixArray> result;
    blb_map_set(result, k_x_flat_avg, x_flat_avg);
    blb_map_set(result, k_sigma_flat, sigma_flat);
    if (export_block4_ffn_residual) {
        result[k_ffn_residual] = ffn_residual_flat;
    }
    return result;
}

/*
    do not support multiple threads
    num_ops is sequence*dim
*/ 
// std::map<char*,FixArray> Bert_ckks::gelu_part1(uint64_t *x, int num_ops, int bitwidth, int s){
//     FPMath *fpmath = nonlinear.fpmath[0];
//     map<char*,FixArray> result;
//     int this_party = party;
//     int N = num_ops;
//     FixArray x_array;
//     x_array = fpmath->fix->input(this_party, num_ops, x, true, bitwidth, s);
//     vector<Plaintext> gelu_poly_pts = eval_gelu_poly_old(x_array);
//     vector<vector<HE_CKKS::scalar_t>> gelu_poly_mpc = ckks_to_mpc(gelu_poly_pts, poly_modulus_degree, linear.he->get_Q(gelu_poly_pts[0]), bitwidth, s);
//     FixArray gelu_poly_flat(this_party, num_ops, true, bitwidth, s);
//     for(int i=0;i<gelu_poly_mpc.size();i++){
//         for(int j=0;j<gelu_poly_mpc[i].size();j++){
//             gelu_poly_flat.data[i*gelu_poly_mpc[i].size()+j] = gelu_poly_mpc[i][j];
//         }
//     }
//     result["gelu_poly_flat"] = gelu_poly_flat;
//     result["x_array"] = x_array;
//     return result;
// }

/*
    input 的 bitwidth 与 scale 需要是正确的MPC下的值
*/
std::map<char*,FixArray> Bert_ckks::ln_part2_linear3_gelu_part1(std::map<char*,FixArray> input, int layer_id){
    // multi depth = 6
    
    FixArray x_flat_avg = blb_map_get(input, k_x_flat_avg);
    FixArray sigma_flat = blb_map_get(input, k_sigma_flat);
    FixArray w = input["w"];
    FixArray b = input["b"];
    FPMath *fpmath = nonlinear.fpmath[0];
    map<char*,FixArray> result;
    int bitwidth = x_flat_avg.ell;
    int s = x_flat_avg.s;
    cout << "in ln_part2_linear3_gelu_part1, bitwidth,s:" << bitwidth << "," << s << endl;
    cout << "should be 0! comm:" << this->get_comm() << ", round:" << this->get_round() << endl;
    const bool block5_strict_graph =
        blb_block5_strict_graph_enabled_local();
    const bool block5_fused_stage = blb_fused_block5_enabled(layer_id);
    const int block5_gelu_degree = blb_gelu_degree_for_layer(layer_id);
    BlbGeluScalePlan block5_gelu_plan =
        blb_gelu_scale_plan_for_degree(block5_gelu_degree);
    if (block5_fused_stage) {
        blb_apply_block5_fused_scale_plan(block5_gelu_plan);
    }
    auto block5_stage_env_int = [&](const char *name, int fallback) {
        return block5_fused_stage ? blb_env_int(name, fallback) : fallback;
    };
    const bool block5_degree1_exact_graph =
        block5_strict_graph &&
        block5_gelu_degree == 1 &&
        block5_gelu_plan.exact_graph &&
        linear.he3_gelu1 != nullptr;
    HE_CKKS* he = block5_degree1_exact_graph ? linear.he3_gelu1 : linear.he3;
    const int block5_mpc_to_ckks_scale =
        block5_degree1_exact_graph
            ? block5_stage_env_int("BLB_BLOCK5_MPC_TO_CKKS_SCALE",
                                   block5_gelu_plan.mpc_to_ckks_scale)
            : (block5_strict_graph
                   ? block5_stage_env_int("BLB_BLOCK5_MPC_TO_CKKS_SCALE",
                                          block5_gelu_plan.mpc_to_ckks_scale)
		                   : he->he_scale);
    const int block5_ln_product_scale =
        block5_strict_graph
            ? block5_stage_env_int("BLB_BLOCK5_LN_PRODUCT_SCALE",
                                   block5_gelu_plan.ln_product_scale)
            : blb_env_int("BLB_BLOCK5_LN_PRODUCT_SCALE", 62);
    const int block5_ln_square_out_scale =
        block5_strict_graph
            ? block5_stage_env_int("BLB_BLOCK5_LN_SQUARE_OUT_SCALE",
                                   block5_gelu_plan.ln_square_out_scale)
            : blb_env_int("BLB_BLOCK5_LN_SQUARE_OUT_SCALE", 52);
    const int block5_ln_gamma_scale =
        block5_strict_graph
            ? block5_stage_env_int("BLB_BLOCK5_GAMMA_HE_SCALE",
                                   block5_gelu_plan.gamma_scale)
            : blb_env_int("BLB_BLOCK5_GAMMA_HE_SCALE", he->he_scale);
    const int block5_ln_gamma_out_scale =
        block5_strict_graph
            ? block5_stage_env_int("BLB_BLOCK5_GAMMA_OUT_SCALE",
                                   block5_gelu_plan.gamma_out_scale)
            : blb_env_int("BLB_BLOCK5_GAMMA_OUT_SCALE", 60);
    const int block5_ffn1_weight_he_scale =
        block5_strict_graph
            ? block5_stage_env_int("BLB_BLOCK5_FFN1_WEIGHT_HE_SCALE",
                                   block5_gelu_plan.ffn1_weight_scale)
            : blb_env_int("BLB_BLOCK5_FFN1_WEIGHT_HE_SCALE", he->he_scale);
    const int block5_ffn1_out_scale_default =
        block5_strict_graph ? block5_gelu_plan.ffn1_out_scale : 60;
    auto blb_block5_total_start = high_resolution_clock::now();
    auto blb_block5_phase_start = blb_block5_total_start;
    auto blb_block5_comm_now = [&]() -> uint64_t {
        uint64_t total_comm = io->counter;
        for (int i = 0; i < blb_nonlinear_counter_threads(); i++) {
            total_comm += nonlinear.iopackArr[i]->get_comm();
        }
        return total_comm;
    };
    auto blb_block5_round_now = [&]() -> uint64_t {
        uint64_t total_round = io->num_rounds;
        uint64_t worker_rounds = 0;
        for (int i = 0; i < blb_nonlinear_counter_threads(); i++) {
            worker_rounds =
                std::max(worker_rounds,
                         nonlinear.iopackArr[i]->get_rounds());
        }
        return total_round + worker_rounds;
    };
    uint64_t blb_block5_phase_comm_start = blb_block5_comm_now();
    uint64_t blb_block5_phase_round_start = blb_block5_round_now();
    auto blb_block5_mark = [&](const std::string &phase) {
        auto now = high_resolution_clock::now();
        const uint64_t comm_now = blb_block5_comm_now();
        const uint64_t round_now = blb_block5_round_now();
        cout << "[BLB BLOCK5 TIMER] party=" << party
             << " layer=" << layer_id
             << " phase=" << phase
             << " seconds=" << ((now - blb_block5_phase_start).count() / 1e+9)
             << " total=" << ((now - blb_block5_total_start).count() / 1e+9)
             << " comm_bytes="
             << (comm_now - blb_block5_phase_comm_start)
             << " rounds="
             << (round_now - blb_block5_phase_round_start)
             << endl;
        blb_block5_phase_start = now;
        blb_block5_phase_comm_start = comm_now;
        blb_block5_phase_round_start = round_now;
    };
	    cout << "[BLB block5 scale plan] strict=" << (block5_strict_graph ? 1 : 0)
	         << " layer=" << layer_id
	         << " fused_stage=" << (block5_fused_stage ? 1 : 0)
	         << " gelu_degree=" << block5_gelu_degree
	         << " degree1_exact=" << (block5_degree1_exact_graph ? 1 : 0)
	         << " he_scale=2^" << he->he_scale
	         << " mpc_to_ckks=2^" << block5_mpc_to_ckks_scale
	         << " ln_product=2^" << block5_ln_product_scale
	         << " ln_square_out=2^" << block5_ln_square_out_scale
         << " gamma=2^" << block5_ln_gamma_scale
         << " gamma_out=2^" << block5_ln_gamma_out_scale
         << " ffn1_weight=2^" << block5_ffn1_weight_he_scale
         << " ffn1_out_default=2^" << block5_ffn1_out_scale_default
         << endl;
    const bool use_block5_col_bsgs_layout = []{
        const char *env = std::getenv("BLB_BLOCK5_FFN1_COL_BSGS");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    const bool gelu_sign_branches = []{
        const char* env = std::getenv("BLB_BLOCK5_GELU_SIGN_BRANCHES");
        return !(env && env[0] == '0');
    }();
    // ----- BLB streaming preprocess (pp_3) -----
    if (streaming_preprocess && party == sci::ALICE && weights_loaded &&
        !use_block5_col_bsgs_layout) {
        cout << "[stream] preprocess pp_3[" << layer_id << "]" << endl;
        auto t_pp = high_resolution_clock::now();
        linear.preprocess_pp_3(bm, layer_id);
        cout << "[stream] pp_3[" << layer_id << "] done in "
             << ((high_resolution_clock::now() - t_pp)).count()/1e+9
             << "s" << endl;
    }
    uint64_t dim = x_flat_avg.size;
    uint64_t poly_modulus_degree = he->poly_modulus_degree;
    uint64_t slot_count = poly_modulus_degree / 2;
    uint64_t num_cts = dim / slot_count;
    FixArray gelu_poly_flat, gelu_poly_neg_flat, x_array;

    FCMetadata data = linear.data_lin3;
    data.slot_count = slot_count;
    const bool no_half_pack = []{
        const char* env = std::getenv("BLB_DISABLE_HALF_PACK");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    auto half_pack_to_col_major = [&](const FixArray &src,
                                      int feature_dim) -> FixArray {
        FixArray dst(party, src.size, src.signed_, src.ell, src.s);
        const int L = data.image_size;
        const int slots = (int)slot_count;
        if (no_half_pack) {
            for (uint64_t idx = 0; idx < src.size; idx++)
                dst.data[idx] = src.data[idx];
            return dst;
        }
        const int blocks_per_half = slots / (2 * L);
        if (feature_dim * L != (int)src.size ||
            slots < 2 * L ||
            feature_dim % 2 != 0 ||
            blocks_per_half <= 0) {
            for (uint64_t idx = 0; idx < src.size; idx++)
                dst.data[idx] = src.data[idx];
            return dst;
        }
        for (int col = 0; col < feature_dim; col++) {
            const int half = (col >= feature_dim / 2) ? 1 : 0;
            const int rel_col = half ? (col - feature_dim / 2) : col;
            const int ct_idx = rel_col / blocks_per_half;
            const int block = rel_col % blocks_per_half;
            const uint64_t base =
                (uint64_t)ct_idx * slots +
                (uint64_t)half * (slots / 2) +
                (uint64_t)block * L;
            for (int tok = 0; tok < L; tok++)
                dst.data[(uint64_t)col * L + tok] = src.data[base + tok];
        }
        return dst;
    };
    x_flat_avg = half_pack_to_col_major(x_flat_avg, COMMON_DIM);
    sigma_flat = half_pack_to_col_major(sigma_flat, COMMON_DIM);
    w = half_pack_to_col_major(w, COMMON_DIM);
    b = half_pack_to_col_major(b, COMMON_DIM);

    vector<vector<HE_CKKS::scalar_t>> vec_x_flat_avg(num_cts), vec_sigma_flat(num_cts);
    for(int i = 0; i < num_cts; i++){
        for(int j = 0; j < slot_count; j++){
            vec_x_flat_avg[i].push_back(x_flat_avg.data[i*slot_count + j]);
            vec_sigma_flat[i].push_back(sigma_flat.data[i*slot_count + j]);
        }
    }
    blb_block5_mark("mpc_pack_ln1_part2_inputs");
    vector<Plaintext> pts_x_flat_avg, pts_sigma_flat;

    int gelu_input_size = data.image_size*INTER_DIM;
    int gelu_cts_size = gelu_input_size / slot_count;
    vector<Ciphertext> output_cts(
        gelu_cts_size
    );
    vector<Ciphertext> output_cts_half(
        gelu_cts_size/2
    );
    vector<Plaintext> output_pts(
        gelu_cts_size
    );
    vector<Plaintext> output_pts_half(
        gelu_cts_size/2
    );
    vector<Ciphertext> output_cts_neg(
        gelu_cts_size
    );
    vector<Ciphertext> output_cts_neg_half(
        gelu_cts_size/2
    );
    vector<Plaintext> output_pts_neg(
        gelu_cts_size
    );
    vector<Plaintext> output_pts_neg_half(
        gelu_cts_size/2
    );
    // cout << "gelu_cts_size:" << gelu_cts_size << endl;
    const char* old_block5_exact_r2f_env =
        std::getenv("BLB_MPC2CKKS_EXACT_RING2FIELD");
    const std::string old_block5_exact_r2f =
        old_block5_exact_r2f_env
            ? std::string(old_block5_exact_r2f_env)
            : std::string();
    const bool block5_exact_r2f =
        blb_env_int("BLB_BLOCK5_MPC2CKKS_EXACT_RING2FIELD", 1) != 0;
    if (block5_exact_r2f) {
        setenv("BLB_MPC2CKKS_EXACT_RING2FIELD", "1", 1);
        cout << "[BLB BLOCK5 MPC2CKKS] exact-ring2field=1"
             << " for LN1 x/sigma handoff to HE" << endl;
    }
    auto start = high_resolution_clock::now();
    pts_x_flat_avg = mpc_to_ckks(vec_x_flat_avg, slot_count, he->get_Q(),
                                 bitwidth, s, block5_mpc_to_ckks_scale, he);
    const bool ln1_sigma_nonnegative_msb =
        blb_env_int("BLB_LN1_SIGMA_NONNEGATIVE_MSB_FASTPATH", 0) != 0;
    pts_sigma_flat = mpc_to_ckks(vec_sigma_flat, slot_count, he->get_Q(),
                                 bitwidth, s, block5_mpc_to_ckks_scale, he,
                                 false, -1, ln1_sigma_nonnegative_msb);
    if (block5_exact_r2f) {
        if (old_block5_exact_r2f_env) {
            setenv("BLB_MPC2CKKS_EXACT_RING2FIELD",
                   old_block5_exact_r2f.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_EXACT_RING2FIELD");
        }
    }
    this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    blb_block5_mark("mpc_to_ckks_ln1_part2_inputs");
    // cout << "mpc_to_ckks comm:" << this->get_comm() << endl;
    // cout << "mpc_to_ckks round:" << this->get_round() << endl;
    this->conversion_comm += this->get_comm();
    this->conversion_round += this->get_round();
    vector<Ciphertext> cts_x_flat(pts_x_flat_avg.size()), cts_sigma_flat(pts_sigma_flat.size());
    // cout << "cts_x_flat.size():" << cts_x_flat.size() << endl;
    // cout << "cts_sigma_flat.size():" << cts_sigma_flat.size() << endl;
    bool half = (cts_x_flat.size() % 2 == 0) && (cts_sigma_flat.size() % 2 == 0);
    if (no_half_pack) {
        half = false;
        cout << "[BLB_DISABLE_HALF_PACK=1] Block5 LN/FFN1: "
             << "no-complex-packing path (full bandwidth, correct math)"
             << endl;
    }
    // simulate x+y*j optimization, reduce input comm by half
    // send half_cts instead of cts
    vector<Ciphertext> cts_x_flat_half(cts_x_flat.size()/2);
    vector<Ciphertext> cts_sigma_flat_half(cts_sigma_flat.size()/2);
    vector<Ciphertext> output_cts_x(gelu_cts_size);
    vector<Ciphertext> output_cts_x_half(gelu_cts_size/2);
    vector<Plaintext> output_pts_x(gelu_cts_size);
    vector<Plaintext> output_pts_x_half(gelu_cts_size/2);
    vector<Ciphertext> ffn_residual_cts(num_cts);
    vector<Ciphertext> ffn_residual_cts_half(num_cts/2);
    vector<Plaintext> ffn_residual_pts(num_cts);
    vector<Plaintext> ffn_residual_pts_half(num_cts/2);
    if (party == sci::BOB) {
        // cout << "send_encrypted_vector" << endl;
        if(half){
            #pragma omp parallel for
            for(size_t i=0;i<num_cts/2;i++){
                Ciphertext ct1,ct2;
                he->encryptor->encrypt(pts_x_flat_avg[i], cts_x_flat_half[i]);
                he->encryptor->encrypt(pts_sigma_flat[i], cts_sigma_flat_half[i]);
            }
            send_encrypted_vector(io, cts_x_flat_half);
            send_encrypted_vector(io, cts_sigma_flat_half);
        }
        else{
            #pragma omp parallel for
            for(size_t i=0;i<num_cts;i++){
                Ciphertext ct1,ct2;
                he->encryptor->encrypt(pts_x_flat_avg[i], cts_x_flat[i]);
                he->encryptor->encrypt(pts_sigma_flat[i], cts_sigma_flat[i]);
            }
            send_encrypted_vector(io, cts_x_flat);
            send_encrypted_vector(io, cts_sigma_flat);
        }
        blb_block5_mark("bob_encrypt_send_block5_inputs");
        // cout << "send_encrypted_vector done" << endl;
		// send_encrypted_vector(io, cts);
		// vector<Ciphertext> share_client(dim);
        if(half){
            recv_encrypted_vector(he->context, io, output_cts_x_half);
            recv_encrypted_vector(he->context, io, output_cts_half);
            if (gelu_sign_branches) {
                recv_encrypted_vector(he->context, io,
                                      output_cts_neg_half);
            }
            recv_encrypted_vector(he->context, io, ffn_residual_cts_half);
            #pragma omp parallel for
            for(int i=0;i<output_cts_half.size();i++){
                he->decryptor->decrypt(output_cts_x_half[i],
                                       output_pts_x_half[i]);
                he->decryptor->decrypt(output_cts_half[i], output_pts_half[i]);
                if (gelu_sign_branches) {
                    he->decryptor->decrypt(output_cts_neg_half[i],
                                           output_pts_neg_half[i]);
                }
            }
            #pragma omp parallel for
            for(int i=0;i<ffn_residual_cts_half.size();i++){
                he->decryptor->decrypt(ffn_residual_cts_half[i],
                                       ffn_residual_pts_half[i]);
            }
        }
        else{
            recv_encrypted_vector(he->context, io, output_cts_x);
            recv_encrypted_vector(he->context, io, output_cts);
            if (gelu_sign_branches) {
                recv_encrypted_vector(he->context, io, output_cts_neg);
            }
            recv_encrypted_vector(he->context, io, ffn_residual_cts);
            #pragma omp parallel for
            for(int i=0;i<output_cts.size();i++){
                he->decryptor->decrypt(output_cts_x[i], output_pts_x[i]);
                he->decryptor->decrypt(output_cts[i], output_pts[i]);
                if (gelu_sign_branches) {
                    he->decryptor->decrypt(output_cts_neg[i],
                                           output_pts_neg[i]);
                }
            }
            #pragma omp parallel for
            for(int i=0;i<ffn_residual_cts.size();i++){
                he->decryptor->decrypt(ffn_residual_cts[i],
                                       ffn_residual_pts[i]);
            }
        }
        blb_block5_mark("bob_recv_decrypt_block5_outputs");
	}
    else{
        // encode weight in once.
        // Phase 5b-fix: same FixArray-int-vs-double bug as in
        // ``layer_norm_part2_attention``. See comment there.
        vector<vector<double>> w_matrix(cts_x_flat.size(),vector<double>(slot_count, 0)),b_matrix(cts_x_flat.size(),vector<double>(slot_count, 0));
        vector<Plaintext> tmp_w(cts_x_flat.size()),tmp_b(cts_x_flat.size());
        const double w_inv_scale = std::ldexp(1.0, -w.s);
        const double b_inv_scale = std::ldexp(1.0, -b.s);
        const uint64_t w_mask = (w.ell >= 64) ? ~0ULL : ((1ULL << w.ell) - 1ULL);
        const uint64_t w_sign = 1ULL << (w.ell - 1);
        const uint64_t b_mask = (b.ell >= 64) ? ~0ULL : ((1ULL << b.ell) - 1ULL);
        const uint64_t b_sign = 1ULL << (b.ell - 1);
        for(int i=0;i<(int)cts_x_flat.size();i++){
            for(int j=0;j<(int)slot_count;j++){
                uint64_t wv = w.data[i*slot_count+j] & w_mask;
                int64_t  ws = (wv & w_sign) ? (int64_t)(wv | (~w_mask)) : (int64_t)wv;
                uint64_t bv = b.data[i*slot_count+j] & b_mask;
                int64_t  bs = (bv & b_sign) ? (int64_t)(bv | (~b_mask)) : (int64_t)bv;
                w_matrix[i][j] = (double)ws * w_inv_scale;
                b_matrix[i][j] = (double)bs * b_inv_scale;
            }
        }
        auto t_ln_plain = high_resolution_clock::now();
        #pragma omp parallel for
        for(int i=0;i<cts_x_flat.size();i++){
            he->encoder->encode(w_matrix[i], he->context->first_parms_id(),
                                pow(2, block5_ln_gamma_scale), tmp_w[i]);
            if (!block5_strict_graph) {
                he->encoder->encode(b_matrix[i], he->context->first_parms_id(),
                                    pow(2, he->he_scale), tmp_b[i]);
            }
        }
        cout << "[BLB BLOCK5 OFFLINE] phase=ln_gamma_beta_plain_encode_offline_reusable"
             << " seconds="
             << ((high_resolution_clock::now() - t_ln_plain).count()/1e+9)
             << endl;
        blb_block5_mark("alice_ln_plain_encode_offline_reusable");
        start = high_resolution_clock::now();
        if(half){
            recv_encrypted_vector(he->context, io, cts_x_flat_half);
            recv_encrypted_vector(he->context, io, cts_sigma_flat_half);
            #pragma omp parallel for
            for(int i=0;i<cts_x_flat_half.size();i++){
                seal::Ciphertext ct1,ct2;
                seal::Ciphertext tmp,tmp2;
                // x + y*j => x - y*j
                he->evaluator->complex_conjugate(cts_x_flat_half[i], *he->gal_keys, tmp);
                // x + y*j - (x - y*j)*
                // - 2 * y*j
                he->evaluator->sub(tmp, cts_x_flat_half[i], ct1);
                // - 2 * y*j => 2*y
                MulImageUnitInplace(ct1, *he->context);
                // x + y*j + (x - y*j) => 2*x
                he->evaluator->add_inplace(cts_x_flat_half[i], tmp);
                cts_x_flat[i] = cts_x_flat_half[i];
                cts_x_flat[i+cts_x_flat_half.size()] = ct1;

                he->evaluator->complex_conjugate(cts_sigma_flat_half[i], *he->gal_keys, tmp2);
                he->evaluator->sub(tmp2, cts_sigma_flat_half[i], ct2);
                MulImageUnitInplace(ct2, *he->context);
                he->evaluator->add_inplace(cts_sigma_flat_half[i], tmp2);
                cts_sigma_flat[i] = cts_sigma_flat_half[i];
                cts_sigma_flat[i+cts_sigma_flat_half.size()] = ct2;
            }
        }
        else{
            recv_encrypted_vector(he->context, io, cts_x_flat);
            recv_encrypted_vector(he->context, io, cts_sigma_flat);
        }
        this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block5_mark("alice_recv_reconstruct_block5_inputs");
        start = high_resolution_clock::now();
        // cout << "num of input cts:" << cts_x_flat.size()+cts_sigma_flat.size() << endl;
        // cout << "bitwidth of input ct:" << cts_x_flat[0].coeff_modulus_size() << endl;
        // cout << "recv_encrypted_vector" << endl;
        auto start2 = high_resolution_clock::now();
        // start computation
        // get x_avg and sigma, compute (x_avg * sigma) * w + b
        auto dump_block5_ct = [&](const Ciphertext &ct,
                                  const std::string &tag) {
            if (const char* env = std::getenv("BLB_CKKS_DEBUG_DUMP")) {
                if (!env[0] || env[0] == '0') return;
            } else {
                return;
            }
            Plaintext pt_dbg;
            vector<double> dec(slot_count, 0.0);
            he->decryptor->decrypt(ct, pt_dbg);
            he->encoder->decode(pt_dbg, dec);
            double absmx = 0.0, sm = 0.0;
            for (double v : dec) {
                if (std::abs(v) > absmx) absmx = std::abs(v);
                sm += v;
            }
            cout << "[DBG-HE block5] " << tag
                 << " lvl=" << ct.coeff_modulus_size()
                 << " q_bits="
                 << (he->context->get_context_data(ct.parms_id())
                         ? (long)he->context->get_context_data(
                               ct.parms_id())->total_coeff_modulus_bit_count()
                         : -1L)
                 << " scale=2^" << log2(ct.scale())
                 << " abs-max=" << absmx
                 << " mean=" << (sm / dec.size())
                 << " slots[0..7]=";
            for (int jj = 0; jj < 8; jj++) {
                cout << (jj ? "," : "") << dec[jj];
            }
            cout << endl;
        };
        auto dump_block5_cts = [&](const vector<Ciphertext> &cts,
                                   const std::string &tag) {
            if (const char* env = std::getenv("BLB_CKKS_DEBUG_DUMP")) {
                if (!env[0] || env[0] == '0') return;
            } else {
                return;
            }
            const char *layer_env =
                std::getenv("BLB_CKKS_DEBUG_DUMP_ALL_CTS_LAYER");
            if (!layer_env || !layer_env[0]) return;
            const int layer_filter =
                blb_env_int("BLB_CKKS_DEBUG_DUMP_ALL_CTS_LAYER", -1);
            if (layer_filter >= 0 && layer_filter != layer_id) return;
            const int limit =
                blb_env_int("BLB_CKKS_DEBUG_DUMP_ALL_CTS_LIMIT",
                            (int)cts.size());
            const int n = std::min((int)cts.size(), limit);
            cout << "[DBG-HE block5] " << tag << " all-cts layer="
                 << layer_id << " count=" << cts.size()
                 << " printed=" << n << endl;
            for (int ii = 0; ii < n; ++ii) {
                dump_block5_ct(cts[ii], tag + " ct" + std::to_string(ii));
            }
        };
        auto dump_block5_vec = [&](const vector<double> &v,
                                   const std::string &tag) {
            if (const char* env = std::getenv("BLB_CKKS_DEBUG_DUMP")) {
                if (!env[0] || env[0] == '0') return;
            } else {
                return;
            }
            if (v.empty()) return;
            double absmx = 0.0, sm = 0.0, mn = v[0], mx = v[0];
            for (double x : v) {
                absmx = std::max(absmx, std::abs(x));
                sm += x;
                mn = std::min(mn, x);
                mx = std::max(mx, x);
            }
            cout << "[DBG-HE block5] " << tag
                 << " len=" << v.size()
                 << " abs-max=" << absmx
                 << " mean=" << (sm / v.size())
                 << " min=" << mn
                 << " max=" << mx
                 << " slots[0..7]=";
            for (int jj = 0; jj < 8 && jj < (int)v.size(); jj++) {
                cout << (jj ? "," : "") << v[jj];
            }
            cout << endl;
        };
        const int block5_ln_debug_layer =
            blb_env_int("BLB_BLOCK5_LN_DEBUG_LAYER", -1);
        const int block5_ln_debug_ct =
            blb_env_int("BLB_BLOCK5_LN_DEBUG_CT", -1);
        const bool block5_ln_debug =
            party == sci::ALICE &&
            block5_ln_debug_layer == layer_id &&
            block5_ln_debug_ct >= 0 &&
            block5_ln_debug_ct < (int)cts_x_flat.size();
        dump_block5_cts(cts_x_flat, "before LN1 part2 x encrypted");
        dump_block5_cts(cts_sigma_flat,
                        "before LN1 part2 sigma encrypted");
        #pragma omp parallel for if(!block5_ln_debug)
        for(int i=0;i<cts_x_flat.size();i++){
            Evaluator loop_evaluator(*he->context);
            CKKSEncoder loop_encoder(*he->context);
            Plaintext x_share_pt = pts_x_flat_avg[i];
            Plaintext sigma_share_pt = pts_sigma_flat[i];
            if (x_share_pt.parms_id() != cts_x_flat[i].parms_id()) {
                loop_evaluator.mod_switch_to_inplace(
                    x_share_pt, cts_x_flat[i].parms_id());
            }
            if (sigma_share_pt.parms_id() !=
                cts_sigma_flat[i].parms_id()) {
                loop_evaluator.mod_switch_to_inplace(
                    sigma_share_pt, cts_sigma_flat[i].parms_id());
            }
            x_share_pt.scale() = cts_x_flat[i].scale();
            sigma_share_pt.scale() = cts_sigma_flat[i].scale();
            loop_evaluator.add_plain_inplace(cts_x_flat[i], x_share_pt);
            loop_evaluator.add_plain_inplace(cts_sigma_flat[i],
                                             sigma_share_pt);
            if (block5_ln_debug && i == block5_ln_debug_ct) {
                dump_block5_ct(cts_x_flat[i],
                               "LN1 part2 debug after share add x ct" +
                               std::to_string(i));
                dump_block5_ct(cts_sigma_flat[i],
                               "LN1 part2 debug after share add sigma ct" +
                               std::to_string(i));
                dump_block5_vec(w_matrix[i],
                                "LN1 part2 debug gamma matrix ct" +
                                std::to_string(i));
                dump_block5_vec(b_matrix[i],
                                "LN1 part2 debug beta matrix ct" +
                                std::to_string(i));
            }

            loop_evaluator.multiply_inplace(cts_x_flat[i],
                                            cts_sigma_flat[i]);
            loop_evaluator.relinearize_inplace(cts_x_flat[i],
                                               *he->relin_keys);
            if (block5_ln_debug && i == block5_ln_debug_ct) {
                dump_block5_ct(cts_x_flat[i],
                               "LN1 part2 debug after x*sigma before rescale ct" +
                               std::to_string(i));
            }

            Plaintext gamma_pt = tmp_w[i];
	            if (block5_fused_stage) {
	                cts_x_flat[i].scale() =
	                    std::pow(2.0, block5_ln_product_scale);
	                if (gamma_pt.parms_id() != cts_x_flat[i].parms_id()) {
	                    loop_evaluator.mod_switch_to_inplace(
	                        gamma_pt, cts_x_flat[i].parms_id());
	                }
	                if (block5_ln_debug && i == block5_ln_debug_ct) {
	                    dump_block5_ct(cts_x_flat[i],
	                                   "LN1 part2 fused after x*sigma no-rescale ct" +
	                                   std::to_string(i));
	                }
	                loop_evaluator.multiply_plain_inplace(cts_x_flat[i],
	                                                      gamma_pt);
	                cts_x_flat[i].scale() =
	                    std::pow(2.0, block5_ln_gamma_out_scale);
	            } else if (block5_degree1_exact_graph) {
	                cts_x_flat[i].scale() =
	                    std::pow(2.0, block5_gelu_plan.ln_product_scale);
                if (gamma_pt.parms_id() != cts_x_flat[i].parms_id()) {
                    loop_evaluator.mod_switch_to_inplace(
                        gamma_pt, cts_x_flat[i].parms_id());
                }
                loop_evaluator.multiply_plain_inplace(cts_x_flat[i],
                                                      gamma_pt);
                loop_evaluator.rescale_to_next_inplace(cts_x_flat[i]);
                cts_x_flat[i].scale() =
                    std::pow(2.0, block5_ln_gamma_out_scale);
            } else {
                loop_evaluator.rescale_to_next_inplace(cts_x_flat[i]);
                cts_x_flat[i].scale() =
                    std::pow(2.0, block5_ln_square_out_scale);
                if (block5_ln_debug && i == block5_ln_debug_ct) {
                    dump_block5_ct(cts_x_flat[i],
                                   "LN1 part2 debug after x*sigma rescale ct" +
                                   std::to_string(i));
                }

                if (gamma_pt.parms_id() != cts_x_flat[i].parms_id()) {
                    loop_evaluator.mod_switch_to_inplace(
                        gamma_pt, cts_x_flat[i].parms_id());
                }
                if (block5_ln_debug && i == block5_ln_debug_ct) {
                    vector<double> gamma_dec(slot_count, 0.0);
                    loop_encoder.decode(gamma_pt, gamma_dec);
                    dump_block5_vec(gamma_dec,
                                    "LN1 part2 debug gamma plaintext ct" +
                                    std::to_string(i));
                }
                loop_evaluator.multiply_plain_inplace(cts_x_flat[i],
                                                      gamma_pt);
                if (block5_ln_debug && i == block5_ln_debug_ct) {
                    dump_block5_ct(cts_x_flat[i],
                                   "LN1 part2 debug after gamma multiply ct" +
                                   std::to_string(i));
                }
                if (block5_strict_graph) {
                    cts_x_flat[i].scale() =
                        std::pow(2.0, block5_ln_gamma_out_scale);
                } else {
                    loop_evaluator.rescale_to_next_inplace(cts_x_flat[i]);
                    cts_x_flat[i].scale() =
                        std::pow(2.0, block5_ln_gamma_out_scale);
                }
            }

            vector<double> beta_slots(slot_count, 0.0);
            if (block5_strict_graph) {
                beta_slots = b_matrix[i];
            } else {
                loop_encoder.decode(tmp_b[i], beta_slots);
            }
            Plaintext beta_pt;
            loop_encoder.encode(beta_slots, cts_x_flat[i].parms_id(),
                                cts_x_flat[i].scale(), beta_pt);
            loop_evaluator.add_plain_inplace(cts_x_flat[i], beta_pt);
            if (block5_ln_debug && i == block5_ln_debug_ct) {
                dump_block5_vec(beta_slots,
                                "LN1 part2 debug beta plaintext ct" +
                                std::to_string(i));
                dump_block5_ct(cts_x_flat[i],
                               "LN1 part2 debug after beta add ct" +
                               std::to_string(i));
            }
        }
        blb_block5_mark("alice_he_ln1_part2_core");
        if (!cts_x_flat.empty()) {
            dump_block5_ct(cts_x_flat[0],
                           "after LN1 part2 gamma/beta ct0");
            dump_block5_cts(cts_x_flat,
                            "after LN1 part2 gamma/beta");
        }
        vector<Ciphertext> ffn_residual_send_cts = cts_x_flat;
        cout << "[BLB FFN2 residual] L" << layer_id
             << " captured right-LN part2 output before FFN1 (#cts="
             << ffn_residual_send_cts.size() << ", scale=2^"
             << log2(ffn_residual_send_cts[0].scale()) << ")" << endl;
        const int block5_ffn_residual_target_scale =
            block5_stage_env_int("BLB_BLOCK5_FFN_RESIDUAL_CKKS2MPC_SCALE",
                                 32);
        const bool block5_ffn_residual_safe_rescale =
            blb_env_int("BLB_BLOCK5_FFN_RESIDUAL_SAFE_CKKS2MPC", 1) != 0 &&
            !ffn_residual_send_cts.empty() &&
            blb_scale_log2_round(ffn_residual_send_cts[0]) !=
                block5_ffn_residual_target_scale;
        if (block5_ffn_residual_safe_rescale) {
            auto t_ffn_residual_safe = high_resolution_clock::now();
            #pragma omp parallel for
            for (int i = 0; i < (int)ffn_residual_send_cts.size(); i++) {
                const bool ok = blb_upscale_then_rescale_to(
                    he, ffn_residual_send_cts[i],
                    block5_ffn_residual_target_scale,
                    "block5_ffn_residual_ckks2mpc_l" +
                        std::to_string(layer_id),
                    i == 0);
                if (!ok) {
                    cerr << "[BLB FFN2 residual] failed CKKS2MPC-safe "
                         << "real lift+rescale at ct=" << i
                         << " target=2^"
                         << block5_ffn_residual_target_scale << endl;
                    std::exit(1);
                }
            }
            cout << "[BLB BLOCK5 TIMER] party=" << party
                 << " layer=" << layer_id
                 << " phase=alice_he_ffn_residual_ckks2mpc_safe_rescale"
                 << " seconds="
                 << ((high_resolution_clock::now() - t_ffn_residual_safe)
                         .count() /
                     1e+9)
                 << " target_scale=2^"
                 << block5_ffn_residual_target_scale << endl;
            if (!ffn_residual_send_cts.empty()) {
                dump_block5_ct(ffn_residual_send_cts[0],
                               "ffn_residual CKKS2MPC-safe ct0");
                dump_block5_cts(ffn_residual_send_cts,
                                "ffn_residual CKKS2MPC-safe");
            }
        }
        
        // cout << "(x_avg * sigma) * w + b done" << endl;  
        // cout << "Q, scale:" << log2(he->get_Q(cts_x_flat[0])) << "," << log2(cts_x_flat[0].scale()) << endl;
        /*
            计算linear3
        */
        FCMetadata data = linear.data_lin3;
        data.slot_count = slot_count;
        const bool use_block5_col_bsgs =
            use_block5_col_bsgs_layout && weights_loaded;
        vector<Ciphertext> linear3_output;
        double block5_ffn1_plain_encode_seconds = 0.0;
        const bool block5_ffn1_encode_critical =
            blb_env_enabled("BLB_BLOCK5_FFN1_ENCODE_CRITICAL", false);
        if (use_block5_col_bsgs) {
            cout << "[BLB block5 FFN1] using column-major CKKS BSGS "
                 << "(baby=16, giant=8, output already column-major)"
                 << endl;
            const int L = data.image_size;
            const int in_dim = data.filter_h;
            const int out_dim = data.filter_w;
            const int B = (int)slot_count / L;
            const int n1_col = blb_env_int("BLB_BLOCK5_FFN1_BSGS_BABY",
                                           blb_env_int("BLB_COL_BSGS_BABY",
                                                       16));
            if (n1_col <= 0 || B % n1_col != 0) {
                cerr << "[BLB block5 FFN1] invalid BSGS baby=" << n1_col
                     << " for B=" << B << endl;
                std::exit(1);
            }
            const int n2_col = B / n1_col;
            const int out_cts = L * out_dim / (int)slot_count;
            auto scale_from_table = [](const vector<vector<int>> &tbl,
                                       int row, int lid,
                                       int fallback) {
                if (row < 0 || row >= (int)tbl.size()) return fallback;
                if (lid < 0 || lid >= (int)tbl[row].size()) return fallback;
                return tbl[row][lid];
            };
            const int w_scale_i =
                scale_from_table(bm.w_scale, 2, layer_id, 12);
            const int b_scale_i =
                scale_from_table(bm.b_scale, 2, layer_id, 12);
            auto fixed_to_double = [](uint64_t v, int scale) {
                return (double)((int64_t)v) * std::ldexp(1.0, -scale);
            };

            const int baby_threads =
                blb_he_core_threads_for_basic(
                    "BLB_BLOCK5_FFN1_BABY_THREADS",
                    cts_x_flat.size() * n1_col);
            const int product_segments = std::max(
                1,
                blb_env_int("BLB_BLOCK5_FFN1_PRODUCT_SEGMENTS",
                            blb_env_int("BLB_COL_BSGS_PRODUCT_SEGMENTS", 1)));
            const int product_threads =
                blb_he_core_threads_for_basic(
                    "BLB_BLOCK5_FFN1_PRODUCT_THREADS",
                    (size_t)out_cts * n2_col * product_segments);
            const int product_reduce_threads =
                blb_he_core_threads_for_basic(
                    "BLB_BLOCK5_FFN1_REDUCE_THREADS",
                    (size_t)out_cts * n2_col);
            const int final_chunks =
                blb_he_core_final_chunks_for_basic(
                    "BLB_BLOCK5_FFN1_FINAL_CHUNKS",
                    "BLB_COL_BSGS_FINAL_CHUNKS",
                    out_cts, n2_col);
            const int final_threads =
                blb_he_core_threads_for_basic(
                    "BLB_BLOCK5_FFN1_FINAL_THREADS",
                    (size_t)out_cts * final_chunks);
            const int final_reduce_threads =
                blb_he_core_threads_for_basic(
                    "BLB_BLOCK5_FFN1_FINAL_REDUCE_THREADS", out_cts);
            cout << "[BLB HE THREADS] block5_ffn1_col_bsgs"
                 << " baby_threads=" << baby_threads
                 << " product_threads=" << product_threads
                 << " product_reduce_threads=" << product_reduce_threads
                 << " final_threads=" << final_threads
                 << " final_reduce_threads=" << final_reduce_threads
                 << " in_cts=" << cts_x_flat.size()
                 << " out_cts=" << out_cts
                 << " baby=" << n1_col
                 << " giant=" << n2_col
                 << " product_segments=" << product_segments
                 << " final_chunks=" << final_chunks << endl;

            vector<vector<Ciphertext>> baby(
                cts_x_flat.size(), vector<Ciphertext>(n1_col));
            #pragma omp parallel for num_threads(baby_threads) schedule(static)
            for (int idx = 0; idx < (int)cts_x_flat.size() * n1_col; idx++) {
                const int c = idx / n1_col;
                const int i = idx % n1_col;
                if (i == 0) {
                    baby[c][i] = cts_x_flat[c];
                } else {
                    he->evaluator->rotate_vector(
                        cts_x_flat[c], i * L, *(he->gal_keys), baby[c][i]);
                }
            }

            linear3_output.resize(out_cts);
            vector<vector<Ciphertext>> giant_terms(
                out_cts, vector<Ciphertext>(n2_col));
            vector<vector<char>> giant_ready(
                out_cts, vector<char>(n2_col, 0));
            vector<vector<vector<Ciphertext>>> giant_partials(
                out_cts,
                vector<vector<Ciphertext>>(
                    n2_col, vector<Ciphertext>(product_segments)));
            vector<vector<vector<char>>> giant_partial_ready(
                out_cts,
                vector<vector<char>>(
                    n2_col, vector<char>(product_segments, 0)));
            double weight_encode_seconds = 0.0;
            #pragma omp parallel for collapse(3) num_threads(product_threads) schedule(dynamic) reduction(+:weight_encode_seconds)
            for (int out_ct = 0; out_ct < out_cts; out_ct++) {
                for (int g = 0; g < n2_col; g++) {
                    for (int seg = 0; seg < product_segments; seg++) {
                    Ciphertext local_acc;
                    bool local_set = false;
                    const int out_base = out_ct * B;
                    const int c_begin =
                        (seg * (int)cts_x_flat.size()) / product_segments;
                    const int c_end =
                        ((seg + 1) * (int)cts_x_flat.size()) /
                        product_segments;
                    for (int c = c_begin; c < c_end; c++) {
                        const int in_base = c * B;
                        for (int i = 0; i < n1_col; i++) {
                            vector<double> slots(slot_count, 0.0);
                            for (int u = 0; u < B; u++) {
                                const int in_col =
                                    in_base + ((u + i) % B);
                                const int out_col =
                                    out_base +
                                    ((u - g * n1_col + B) % B);
                                const double wv = fixed_to_double(
                                    bm.w_i_1[layer_id][in_col][out_col],
                                    w_scale_i);
                                std::fill(slots.begin() + u * L,
                                          slots.begin() + (u + 1) * L,
                                          wv);
                            }
                            Plaintext w_pt;
                            auto t_w_plain = high_resolution_clock::now();
                            if (block5_ffn1_encode_critical) {
                                blb_encode_plain_safe(
                                    he, slots, baby[c][i].parms_id(),
                                    std::pow(2.0,
                                             block5_ffn1_weight_he_scale),
                                    w_pt);
                            } else {
                                he->encoder->encode(
                                    slots, baby[c][i].parms_id(),
                                    std::pow(2.0,
                                             block5_ffn1_weight_he_scale),
                                    w_pt);
                            }
                            weight_encode_seconds +=
                                (high_resolution_clock::now()
                                 - t_w_plain).count() / 1e+9;
                            Ciphertext prod;
                            he->evaluator->multiply_plain(
                                baby[c][i], w_pt, prod);
                            if (!local_set) {
                                local_acc = prod;
                                local_set = true;
                            } else {
                                he->evaluator->add_inplace(local_acc, prod);
                            }
                        }
                    }
                    if (local_set) {
                        giant_partials[out_ct][g][seg] = local_acc;
                        giant_partial_ready[out_ct][g][seg] = 1;
                    }
                    }
                }
            }

            #pragma omp parallel for collapse(2) num_threads(product_reduce_threads) schedule(dynamic)
            for (int out_ct = 0; out_ct < out_cts; out_ct++) {
                for (int g = 0; g < n2_col; g++) {
                    Ciphertext giant_acc;
                    bool giant_set = false;
                    for (int seg = 0; seg < product_segments; seg++) {
                        if (!giant_partial_ready[out_ct][g][seg]) continue;
                        if (!giant_set) {
                            giant_acc = giant_partials[out_ct][g][seg];
                            giant_set = true;
                        } else {
                            he->evaluator->add_inplace(
                                giant_acc,
                                giant_partials[out_ct][g][seg]);
                        }
                    }
                    if (!giant_set) continue;
                    if (g != 0) {
                        Ciphertext rot;
                        he->evaluator->rotate_vector(
                            giant_acc, g * n1_col * L,
                            *(he->gal_keys), rot);
                        giant_acc = rot;
                    }
                    giant_terms[out_ct][g] = giant_acc;
                    giant_ready[out_ct][g] = giant_set ? 1 : 0;
                }
            }

            double bias_encode_seconds = 0.0;
            vector<vector<Ciphertext>> final_partials(
                out_cts, vector<Ciphertext>(final_chunks));
            vector<vector<char>> final_partial_ready(
                out_cts, vector<char>(final_chunks, 0));
            #pragma omp parallel for collapse(2) num_threads(final_threads) schedule(dynamic)
            for (int out_ct = 0; out_ct < out_cts; out_ct++) {
                for (int chunk = 0; chunk < final_chunks; chunk++) {
                Ciphertext acc_ct;
                bool acc_set = false;
                const int g_begin = (chunk * n2_col) / final_chunks;
                const int g_end = ((chunk + 1) * n2_col) / final_chunks;
                for (int g = g_begin; g < g_end; g++) {
                    if (!giant_ready[out_ct][g]) continue;
                    if (!acc_set) {
                        acc_ct = giant_terms[out_ct][g];
                        acc_set = true;
                    } else {
                        he->evaluator->add_inplace(acc_ct,
                                                   giant_terms[out_ct][g]);
                    }
                }
                if (acc_set) {
                    final_partials[out_ct][chunk] = acc_ct;
                    final_partial_ready[out_ct][chunk] = 1;
                }
                }
            }

            #pragma omp parallel for num_threads(final_reduce_threads) schedule(dynamic) reduction(+:bias_encode_seconds)
            for (int out_ct = 0; out_ct < out_cts; out_ct++) {
                Ciphertext acc_ct;
                bool acc_set = false;
                const int out_base = out_ct * B;
                for (int chunk = 0; chunk < final_chunks; chunk++) {
                    if (!final_partial_ready[out_ct][chunk]) continue;
                    if (!acc_set) {
                        acc_ct = final_partials[out_ct][chunk];
                        acc_set = true;
                    } else {
                        he->evaluator->add_inplace(
                            acc_ct, final_partials[out_ct][chunk]);
                    }
                }
                if (!acc_set) {
                    cerr << "[BLB block5 FFN1] output ct " << out_ct
                         << " was not initialized" << endl;
                    std::exit(1);
                }
                const int block5_ffn1_target_scale =
                    block5_stage_env_int("BLB_BLOCK5_FFN1_OUT_SCALE",
                                         block5_ffn1_out_scale_default);
                if (!block5_degree1_exact_graph) {
                    he->evaluator->rescale_to_next_inplace(acc_ct);
                }
                const int natural_scale =
                    (int)std::llround(std::log2(acc_ct.scale()));
                if (natural_scale < block5_ffn1_target_scale) {
                    vector<double> ones(slot_count, 1.0);
                    Plaintext one_pt;
                    if (block5_ffn1_encode_critical) {
                        blb_encode_plain_safe(
                            he, ones, acc_ct.parms_id(),
                            std::pow(2.0,
                                     block5_ffn1_target_scale - natural_scale),
                            one_pt);
                    } else {
                        he->encoder->encode(
                            ones, acc_ct.parms_id(),
                            std::pow(2.0,
                                     block5_ffn1_target_scale - natural_scale),
                            one_pt);
                    }
                    he->evaluator->multiply_plain_inplace(acc_ct, one_pt);
                }
                acc_ct.scale() = std::pow(2.0, block5_ffn1_target_scale);

                vector<double> bias_slots(slot_count, 0.0);
                for (int u = 0; u < B; u++) {
                    const int out_col = out_base + u;
                    const double bv = fixed_to_double(
                        bm.b_i_1[layer_id][out_col], b_scale_i);
                    std::fill(bias_slots.begin() + u * L,
                              bias_slots.begin() + (u + 1) * L,
                              bv);
                }
                Plaintext b_pt;
                auto t_b_plain = high_resolution_clock::now();
                if (block5_ffn1_encode_critical) {
                    blb_encode_plain_safe(he, bias_slots, acc_ct.parms_id(),
                                          acc_ct.scale(), b_pt);
                } else {
                    he->encoder->encode(bias_slots, acc_ct.parms_id(),
                                        acc_ct.scale(), b_pt);
                }
                bias_encode_seconds +=
                    (high_resolution_clock::now() - t_b_plain).count() / 1e+9;
                he->evaluator->add_plain_inplace(acc_ct, b_pt);
                linear3_output[out_ct] = acc_ct;
            }
            block5_ffn1_plain_encode_seconds =
                weight_encode_seconds + bias_encode_seconds;
            cout << "[BLB BLOCK5 OFFLINE] phase=ffn1_weight_bias_plain_encode_offline_reusable"
                 << " seconds=" << block5_ffn1_plain_encode_seconds
                 << endl;
        } else {
            linear3_output = linear.linear_2(
                he,
                cts_x_flat,
                linear.pp_3[layer_id],
                data
            );
        }
        // ----- BLB streaming release (pp_3) -----
        if (streaming_preprocess && party == sci::ALICE &&
            !use_block5_col_bsgs) {
            linear.release_pp_3(layer_id);
            cout << "[stream] released pp_3[" << layer_id << "]" << endl;
        }
        // cout << "linear2 done" << endl;
        // cout << "scale:" << log2(linear3_output[0].scale()) << endl;

        if (!use_block5_col_bsgs) {
            #pragma omp parallel for
            for(int i=0;i<linear3_output.size();i++){
                const int block5_ffn1_target_scale =
                    block5_stage_env_int("BLB_BLOCK5_FFN1_OUT_SCALE",
                                         block5_ffn1_out_scale_default);
                if (!block5_degree1_exact_graph) {
                    he->evaluator->rescale_to_next_inplace(linear3_output[i]);
                }
                const int natural_scale =
                    (int)std::llround(std::log2(linear3_output[i].scale()));
                if (natural_scale < block5_ffn1_target_scale) {
                    vector<double> ones(slot_count, 1.0);
                    Plaintext one_pt;
                    if (block5_ffn1_encode_critical) {
                        blb_encode_plain_safe(
                            he, ones, linear3_output[i].parms_id(),
                            std::pow(2.0,
                                     block5_ffn1_target_scale - natural_scale),
                            one_pt);
                    } else {
                        he->encoder->encode(
                            ones, linear3_output[i].parms_id(),
                            std::pow(2.0,
                                     block5_ffn1_target_scale - natural_scale),
                            one_pt);
                    }
                    he->evaluator->multiply_plain_inplace(
                        linear3_output[i], one_pt);
                }
                linear3_output[i].scale() =
                    std::pow(2.0, block5_ffn1_target_scale);
            }
        }
        if (!linear3_output.empty()) {
            dump_block5_ct(linear3_output[0], "after FFN1 ct0");
            dump_block5_cts(linear3_output, "after FFN1");
        }
        blb_block5_mark("alice_he_ffn1_core_including_plain_encode");
        // cout << "scale:" << log2(linear3_output[0].scale()) << endl;
        /*
            before: scale 64, Q= (60, 32, 60, 60, 60)
        */
        vector<Ciphertext> gelu_output =
            eval_gelu_poly(linear3_output, he, layer_id);
        blb_block5_mark("alice_he_gelu_poly_core_including_plain_encode");
        vector<Ciphertext> linear3_output_for_mpc = linear3_output;
        const int block5_x_array_target_scale =
            block5_stage_env_int("BLB_BLOCK5_X_ARRAY_CKKS2MPC_SCALE",
                                 block5_gelu_plan.ffn1_out_scale);
        const bool block5_x_array_safe_rescale =
            block5_strict_graph &&
            !linear3_output_for_mpc.empty() &&
            blb_scale_log2_round(linear3_output_for_mpc[0]) !=
                block5_x_array_target_scale &&
            blb_env_int("BLB_BLOCK5_X_ARRAY_SAFE_CKKS2MPC", 1) != 0;
        if (block5_x_array_safe_rescale) {
            auto t_x_safe = high_resolution_clock::now();
            #pragma omp parallel for
            for (int i = 0; i < (int)linear3_output_for_mpc.size(); i++) {
                const bool ok = blb_upscale_then_rescale_to(
                    he, linear3_output_for_mpc[i],
                    block5_x_array_target_scale,
                    "block5_x_array_ckks2mpc_l" +
                        std::to_string(layer_id),
                    i == 0);
                if (!ok) {
                    cerr << "[BLB x_array] failed CKKS2MPC-safe "
                         << "real lift+rescale at ct=" << i
                         << " target=2^"
                         << block5_x_array_target_scale << endl;
                    std::exit(1);
                }
            }
            cout << "[BLB BLOCK5 TIMER] party=" << party
                 << " layer=" << layer_id
                 << " phase=alice_he_x_array_ckks2mpc_safe_rescale"
                 << " seconds="
                 << ((high_resolution_clock::now() - t_x_safe).count()/1e+9)
                 << " target_scale=2^" << block5_x_array_target_scale
                 << endl;
            if (!linear3_output_for_mpc.empty()) {
                dump_block5_ct(linear3_output_for_mpc[0],
                               "x_array CKKS2MPC-safe ct0");
            }
        }
        vector<Ciphertext> gelu_output_neg;
        const bool have_gelu_neg =
            gelu_sign_branches &&
            gelu_output.size() == 2 * linear3_output.size();
        if (have_gelu_neg) {
            gelu_output_neg.assign(gelu_output.begin() +
                                       linear3_output.size(),
                                   gelu_output.end());
            gelu_output.resize(linear3_output.size());
        }
        this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        // cout << "block 5 time:" << ((high_resolution_clock::now() - start2)).count()/1e+9 << endl;
        start = high_resolution_clock::now();
        PRG128 prg;
        /*
            生成r并计算x-r，这一过程极为复杂，暂时令r=0
        */
        // prg.random_mod_p<uint64_t>(r.data(), dim, linear.he->get_Q());
        // cout << "num of output cts:" << gelu_output.size() << endl;
        // cout << "bitwidth of output ct:" << gelu_output[0].coeff_modulus_size() << endl;
        vector<Ciphertext> gelu_output_half(gelu_output.size()/2);
        vector<Ciphertext> gelu_output_neg_half(
            have_gelu_neg ? gelu_output_neg.size()/2 : 0
        );
        vector<Ciphertext> linear3_output_half(
            linear3_output_for_mpc.size()/2);
        if(half){
            for(int i=0;i<gelu_output_half.size();i++){
                linear3_output_half[i] = linear3_output_for_mpc[i];
                gelu_output_half[i] = gelu_output[i];
                if (have_gelu_neg) {
                    gelu_output_neg_half[i] = gelu_output_neg[i];
                }
            }
            for(int i=0;i<ffn_residual_cts_half.size();i++){
                ffn_residual_cts_half[i] = ffn_residual_send_cts[i];
            }
            send_encrypted_vector(io, linear3_output_half);
            send_encrypted_vector(io, gelu_output_half);
            if (have_gelu_neg) {
                send_encrypted_vector(io, gelu_output_neg_half);
            }
            send_encrypted_vector(io, ffn_residual_cts_half);
        }
        else{
            send_encrypted_vector(io, linear3_output_for_mpc);
            send_encrypted_vector(io, gelu_output);
            if (have_gelu_neg) {
                send_encrypted_vector(io, gelu_output_neg);
            }
            send_encrypted_vector(io, ffn_residual_send_cts);
        }
        this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block5_mark("alice_send_block5_output_cts");
        start = high_resolution_clock::now();
        // cout << "linear3_output.size():" << linear3_output.size() << endl;
        // cout << "output_pts.size():" << output_pts.size() << endl;
        if(half){
            #pragma omp parallel for
            for(int i=0;i<gelu_output_half.size();i++){
                vector<double> pod_matrix(poly_modulus_degree/2, 0.0);
                Plaintext tmp;
                he->encoder->encode(pod_matrix,
                                    linear3_output_half[i].parms_id(),
                                    linear3_output_half[i].scale(), tmp);
                output_pts_x_half[i] = tmp;
                he->encoder->encode(pod_matrix, gelu_output_half[i].parms_id(), gelu_output_half[i].scale(), tmp);
                output_pts_half[i] = tmp;
                if (have_gelu_neg) {
                    he->encoder->encode(
                        pod_matrix, gelu_output_neg_half[i].parms_id(),
                        gelu_output_neg_half[i].scale(), tmp);
                    output_pts_neg_half[i] = tmp;
                }
            }
            #pragma omp parallel for
            for(int i=0;i<ffn_residual_cts_half.size();i++){
                vector<double> pod_matrix(poly_modulus_degree/2, 0.0);
                Plaintext tmp;
                he->encoder->encode(pod_matrix,
                                    ffn_residual_cts_half[i].parms_id(),
                                    ffn_residual_cts_half[i].scale(), tmp);
                ffn_residual_pts_half[i] = tmp;
            }
        }
        else{
            #pragma omp parallel for
            for(int i=0;i<gelu_output.size();i++){
                vector<double> pod_matrix(poly_modulus_degree/2, 0.0);
                Plaintext tmp;
                he->encoder->encode(
                    pod_matrix, linear3_output_for_mpc[i].parms_id(),
                    linear3_output_for_mpc[i].scale(), tmp);
                output_pts_x[i] = tmp;
                he->encoder->encode(pod_matrix, gelu_output[i].parms_id(), gelu_output[i].scale(), tmp);
                output_pts[i] = tmp;
                if (have_gelu_neg) {
                    he->encoder->encode(pod_matrix,
                                        gelu_output_neg[i].parms_id(),
                                        gelu_output_neg[i].scale(), tmp);
                    output_pts_neg[i] = tmp;
                }
            }
            #pragma omp parallel for
            for(int i=0;i<ffn_residual_send_cts.size();i++){
                vector<double> pod_matrix(poly_modulus_degree/2, 0.0);
                Plaintext tmp;
                he->encoder->encode(pod_matrix,
                                    ffn_residual_send_cts[i].parms_id(),
                                    ffn_residual_send_cts[i].scale(), tmp);
                ffn_residual_pts[i] = tmp;
            }
        }
        
        this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block5_mark("alice_prepare_zero_output_plaintexts");
    }

    this->ct_transfer_comm += this->get_comm();
    this->ct_transfer_round += this->get_round();
    // cout << "send and receive done in ln_part2_linear3_gelu_part1" << endl;
    vector<vector<HE_CKKS::scalar_t>> vec_output;
    vector<vector<HE_CKKS::scalar_t>> vec_output_neg;
    vector<vector<HE_CKKS::scalar_t>> vec_output_x;
    vector<vector<HE_CKKS::scalar_t>> vec_ffn_residual;
    const int block5_x_mpc_ell =
        blb_env_int("BLB_BLOCK5_X_ARRAY_MPC_ELL",
                    block5_fused_stage ? 60 : bitwidth);
    const int block5_x_mpc_scale =
        blb_env_int("BLB_BLOCK5_X_ARRAY_MPC_SCALE",
                    block5_stage_env_int("BLB_BLOCK5_X_ARRAY_CKKS2MPC_SCALE",
                                         s));
    const int block5_gelu_mpc_ell =
        blb_env_int("BLB_BLOCK5_GELU_MPC_ELL",
                    block5_fused_stage ? 60 : bitwidth);
    const int block5_gelu_mpc_scale =
        blb_env_int("BLB_BLOCK5_GELU_MPC_SCALE",
                    block5_stage_env_int("BLB_BLOCK5_GELU_OUT_SCALE",
                                         block5_gelu_plan.gelu_out_scale));
    const int block5_residual_mpc_ell =
        blb_env_int("BLB_BLOCK5_FFN_RESIDUAL_MPC_ELL",
                    block5_fused_stage ? 60 : bitwidth);
    const int block5_residual_mpc_scale =
        blb_env_int("BLB_BLOCK5_FFN_RESIDUAL_MPC_SCALE",
                    block5_stage_env_int(
                        "BLB_BLOCK5_FFN_RESIDUAL_CKKS2MPC_SCALE", s));
    cout << "[BLB BLOCK5 OUT] MPC targets x=(ell="
         << block5_x_mpc_ell << ", s=" << block5_x_mpc_scale
         << ") gelu=(ell=" << block5_gelu_mpc_ell
         << ", s=" << block5_gelu_mpc_scale
         << ") residual=(ell=" << block5_residual_mpc_ell
         << ", s=" << block5_residual_mpc_scale << ")" << endl;
    start = high_resolution_clock::now();
    auto block5_raw_decode_probe =
        [&](const std::string &name, const vector<Plaintext> &pts) {
            if (party != sci::BOB) return;
            if (blb_env_int("BLB_BLOCK5_RAW_DECODE_PROBE", 0) == 0) return;
            const int layer_filter =
                blb_env_int("BLB_BLOCK5_RAW_DECODE_LAYER", -1);
            if (layer_filter >= 0 && layer_filter != layer_id) return;
            const int limit =
                std::min<int>(blb_env_int("BLB_BLOCK5_RAW_DECODE_LIMIT", 2),
                              (int)pts.size());
            for (int idx = 0; idx < limit; idx++) {
                vector<double> dec(slot_count, 0.0);
                he->encoder->decode(pts[idx], dec);
                double abs_max = 0.0, sum = 0.0, mn = dec.empty() ? 0 : dec[0];
                double mx = dec.empty() ? 0 : dec[0];
                for (double v : dec) {
                    abs_max = std::max(abs_max, std::abs(v));
                    sum += v;
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                }
                long q_bits = -1;
                auto ctx_data = he->context->get_context_data(pts[idx].parms_id());
                if (ctx_data) {
                    q_bits = (long)ctx_data->total_coeff_modulus_bit_count();
                }
                cout << "[BLB BLOCK5 RAW DECODE] party=" << party
                     << " layer=" << layer_id
                     << " name=" << name
                     << " pt=" << idx
                     << " q_bits=" << q_bits
                     << " Q=" << he->get_Q(pts[idx])
                     << " scale=2^" << log2(pts[idx].scale())
                     << " slots=" << dec.size()
                     << " abs-max=" << abs_max
                     << " mean=" << (dec.empty() ? 0.0 : sum / dec.size())
                     << " min=" << mn
                     << " max=" << mx
                     << " head=";
                const int head_n = std::min<int>(8, dec.size());
                for (int j = 0; j < head_n; j++) {
                    cout << (j ? "," : "") << dec[j];
                }
                cout << endl;
            }
        };
    if (half) {
        block5_raw_decode_probe("x_array", output_pts_x_half);
        block5_raw_decode_probe("gelu_poly_flat", output_pts_half);
        if (gelu_sign_branches) {
            block5_raw_decode_probe("gelu_poly_neg_flat", output_pts_neg_half);
        }
        block5_raw_decode_probe("ffn_residual", ffn_residual_pts_half);
    } else {
        block5_raw_decode_probe("x_array", output_pts_x);
        block5_raw_decode_probe("gelu_poly_flat", output_pts);
        if (gelu_sign_branches) {
            block5_raw_decode_probe("gelu_poly_neg_flat", output_pts_neg);
        }
        block5_raw_decode_probe("ffn_residual", ffn_residual_pts);
    }
    auto block5_ckks_to_mpc_timed =
        [&](const std::string &name, vector<Plaintext> &pts,
            bool half_arg, int target_ell,
            int target_s) -> vector<vector<HE_CKKS::scalar_t>> {
            const uint64_t q = he->get_Q(pts[0]);
            const int s_in = (std::abs(pts[0].scale()) < 1)
                                 ? 0
                                 : (int)std::llround(std::log2(pts[0].scale()));
            const uint64_t comm_before = blb_block5_comm_now();
            const uint64_t round_before = blb_block5_round_now();
            auto t0 = high_resolution_clock::now();
            const char *old_call_name =
                std::getenv("BLB_CKKS2MPC_CALL_NAME");
            const std::string old_call_name_copy =
                old_call_name ? std::string(old_call_name) : std::string();
            const char *old_max_data_scale =
                std::getenv("BLB_CKKS2MPC_MAX_DATA_SCALE");
            const std::string old_max_data_scale_copy =
                old_max_data_scale ? std::string(old_max_data_scale)
                                   : std::string();
            setenv("BLB_CKKS2MPC_CALL_NAME", name.c_str(), 1);
            if (const char *block5_max_data_scale =
                    std::getenv("BLB_BLOCK5_CKKS2MPC_MAX_DATA_SCALE")) {
                if (block5_max_data_scale[0]) {
                    setenv("BLB_CKKS2MPC_MAX_DATA_SCALE",
                           block5_max_data_scale, 1);
                }
            }
            auto out = ckks_to_mpc(pts, poly_modulus_degree, q, target_ell,
                                   target_s, he, half_arg);
            if (old_call_name) {
                setenv("BLB_CKKS2MPC_CALL_NAME",
                       old_call_name_copy.c_str(), 1);
            } else {
                unsetenv("BLB_CKKS2MPC_CALL_NAME");
            }
            if (old_max_data_scale) {
                setenv("BLB_CKKS2MPC_MAX_DATA_SCALE",
                       old_max_data_scale_copy.c_str(), 1);
            } else {
                unsetenv("BLB_CKKS2MPC_MAX_DATA_SCALE");
            }
            auto t1 = high_resolution_clock::now();
            const uint64_t comm_after = blb_block5_comm_now();
            const uint64_t round_after = blb_block5_round_now();
            cout << "[BLB BLOCK5 CKKS2MPC] party=" << party
                 << " layer=" << layer_id
                 << " name=" << name
                 << " seconds=" << ((t1 - t0).count() / 1e+9)
                 << " comm_bytes=" << (comm_after - comm_before)
                 << " rounds=" << (round_after - round_before)
                 << " pts=" << pts.size()
                 << " degree=" << poly_modulus_degree
                 << " Q=" << q
                 << " bit_out=" << target_ell
                 << " s_in=" << s_in
                 << " s_fft=" << he->fft_scale
                 << " s_out=" << target_s
                 << " half=" << (half_arg ? 1 : 0)
                 << endl;
            return out;
        };
    const bool merge_block5_gelu_branches =
        gelu_sign_branches &&
        blb_env_int("BLB_BLOCK5_CKKS2MPC_MERGE_GELU_BRANCHES", 0) != 0;
    const bool block5_x_gelu_same_mpc_target =
        block5_x_mpc_ell == block5_gelu_mpc_ell &&
        block5_x_mpc_scale == block5_gelu_mpc_scale;
    const bool merge_block5_all_gelu_inputs =
        gelu_sign_branches &&
        block5_x_gelu_same_mpc_target &&
        blb_env_int("BLB_BLOCK5_CKKS2MPC_MERGE_ALL_GELU_INPUTS", 0) != 0;
    auto can_merge_block5_gelu = [&](const vector<Plaintext> &a,
                                     const vector<Plaintext> &b) {
        if (a.empty() || b.empty()) return false;
        if (he->get_Q(a[0]) != he->get_Q(b[0])) return false;
        const int sa = (std::abs(a[0].scale()) < 1)
                           ? 0
                           : (int)std::llround(std::log2(a[0].scale()));
        const int sb = (std::abs(b[0].scale()) < 1)
                           ? 0
                           : (int)std::llround(std::log2(b[0].scale()));
        if (sa != sb) return false;
        const auto pid = a[0].parms_id();
        for (const auto &pt : a) {
            const int sp = (std::abs(pt.scale()) < 1)
                               ? 0
                               : (int)std::llround(std::log2(pt.scale()));
            if (he->get_Q(pt) != he->get_Q(a[0]) ||
                pt.parms_id() != pid || sp != sa) {
                return false;
            }
        }
        for (const auto &pt : b) {
            const int sp = (std::abs(pt.scale()) < 1)
                               ? 0
                               : (int)std::llround(std::log2(pt.scale()));
            if (he->get_Q(pt) != he->get_Q(a[0]) ||
                pt.parms_id() != pid || sp != sa) {
                return false;
            }
        }
        return true;
    };
    auto split_merged_block5_gelu =
        [&](const vector<vector<HE_CKKS::scalar_t>> &merged,
            size_t first_count) {
            vec_output.assign(merged.begin(), merged.begin() + first_count);
            vec_output_neg.assign(merged.begin() + first_count,
                                  merged.end());
        };
    auto split_merged_block5_gelu_inputs =
        [&](const vector<vector<HE_CKKS::scalar_t>> &merged,
            size_t x_count, size_t pos_count) {
            vec_output_x.assign(merged.begin(), merged.begin() + x_count);
            vec_output.assign(merged.begin() + x_count,
                              merged.begin() + x_count + pos_count);
            vec_output_neg.assign(merged.begin() + x_count + pos_count,
                                  merged.end());
        };
    if(half){
        if (merge_block5_all_gelu_inputs &&
            can_merge_block5_gelu(output_pts_x_half, output_pts_half) &&
            can_merge_block5_gelu(output_pts_x_half, output_pts_neg_half)) {
            vector<Plaintext> merged_gelu_inputs = output_pts_x_half;
            merged_gelu_inputs.insert(merged_gelu_inputs.end(),
                                      output_pts_half.begin(),
                                      output_pts_half.end());
            merged_gelu_inputs.insert(merged_gelu_inputs.end(),
                                      output_pts_neg_half.begin(),
                                      output_pts_neg_half.end());
            auto merged_inputs = block5_ckks_to_mpc_timed(
                "x_gelu_pos_neg_merged", merged_gelu_inputs, true,
                block5_x_mpc_ell, block5_x_mpc_scale);
            split_merged_block5_gelu_inputs(
                merged_inputs, output_pts_x_half.size(), output_pts_half.size());
            cout << "[BLB BLOCK5 CKKS2MPC MERGE] merged x/gelu positive/"
                 << "negative inputs: pts=" << merged_gelu_inputs.size()
                 << " half=1" << endl;
        } else {
            vec_output_x = block5_ckks_to_mpc_timed(
                "x_array", output_pts_x_half, true, block5_x_mpc_ell,
                block5_x_mpc_scale);
        }
        if (vec_output.empty()) {
            if (merge_block5_gelu_branches &&
                can_merge_block5_gelu(output_pts_half, output_pts_neg_half)) {
                vector<Plaintext> merged_gelu_pts = output_pts_half;
                merged_gelu_pts.insert(merged_gelu_pts.end(),
                                       output_pts_neg_half.begin(),
                                       output_pts_neg_half.end());
                auto merged_gelu = block5_ckks_to_mpc_timed(
                    "gelu_poly_pos_neg_merged", merged_gelu_pts, true,
                    block5_gelu_mpc_ell, block5_gelu_mpc_scale);
                split_merged_block5_gelu(merged_gelu, output_pts_half.size());
                cout << "[BLB BLOCK5 CKKS2MPC MERGE] merged gelu positive/"
                     << "negative branches: pts=" << merged_gelu_pts.size()
                     << " half=1" << endl;
            } else {
                vec_output = block5_ckks_to_mpc_timed(
                    "gelu_poly_flat", output_pts_half, true,
                    block5_gelu_mpc_ell, block5_gelu_mpc_scale);
                if (gelu_sign_branches) {
                    vec_output_neg = block5_ckks_to_mpc_timed(
                        "gelu_poly_neg_flat", output_pts_neg_half, true,
                        block5_gelu_mpc_ell, block5_gelu_mpc_scale);
                }
            }
        }
        vec_ffn_residual = block5_ckks_to_mpc_timed(
            "ffn_residual", ffn_residual_pts_half, true,
            block5_residual_mpc_ell, block5_residual_mpc_scale);
    }
    else{
        if (merge_block5_all_gelu_inputs &&
            can_merge_block5_gelu(output_pts_x, output_pts) &&
            can_merge_block5_gelu(output_pts_x, output_pts_neg)) {
            vector<Plaintext> merged_gelu_inputs = output_pts_x;
            merged_gelu_inputs.insert(merged_gelu_inputs.end(),
                                      output_pts.begin(), output_pts.end());
            merged_gelu_inputs.insert(merged_gelu_inputs.end(),
                                      output_pts_neg.begin(),
                                      output_pts_neg.end());
            auto merged_inputs = block5_ckks_to_mpc_timed(
                "x_gelu_pos_neg_merged", merged_gelu_inputs, false,
                block5_x_mpc_ell, block5_x_mpc_scale);
            split_merged_block5_gelu_inputs(
                merged_inputs, output_pts_x.size(), output_pts.size());
            cout << "[BLB BLOCK5 CKKS2MPC MERGE] merged x/gelu positive/"
                 << "negative inputs: pts=" << merged_gelu_inputs.size()
                 << " half=0" << endl;
        } else {
            vec_output_x = block5_ckks_to_mpc_timed(
                "x_array", output_pts_x, false, block5_x_mpc_ell,
                block5_x_mpc_scale);
        }
        if (vec_output.empty()) {
            if (merge_block5_gelu_branches &&
                can_merge_block5_gelu(output_pts, output_pts_neg)) {
                vector<Plaintext> merged_gelu_pts = output_pts;
                merged_gelu_pts.insert(merged_gelu_pts.end(),
                                       output_pts_neg.begin(),
                                       output_pts_neg.end());
                auto merged_gelu = block5_ckks_to_mpc_timed(
                    "gelu_poly_pos_neg_merged", merged_gelu_pts, false,
                    block5_gelu_mpc_ell, block5_gelu_mpc_scale);
                split_merged_block5_gelu(merged_gelu, output_pts.size());
                cout << "[BLB BLOCK5 CKKS2MPC MERGE] merged gelu positive/"
                     << "negative branches: pts=" << merged_gelu_pts.size()
                     << " half=0" << endl;
            } else {
                vec_output = block5_ckks_to_mpc_timed(
                    "gelu_poly_flat", output_pts, false,
                    block5_gelu_mpc_ell, block5_gelu_mpc_scale);
                if (gelu_sign_branches) {
                    vec_output_neg = block5_ckks_to_mpc_timed(
                        "gelu_poly_neg_flat", output_pts_neg, false,
                        block5_gelu_mpc_ell, block5_gelu_mpc_scale);
                }
            }
        }
        vec_ffn_residual = block5_ckks_to_mpc_timed(
            "ffn_residual", ffn_residual_pts, false,
            block5_residual_mpc_ell, block5_residual_mpc_scale);
    }

    auto block5_reveal_converted_vec =
        [&](const std::string &name,
            const vector<vector<HE_CKKS::scalar_t>> &vecs, int target_ell,
            int target_s) {
            if (blb_env_int("BLB_BLOCK5_CKKS2MPC_REVEAL_PROBE", 0) == 0) {
                return;
            }
            const int reveal_layer =
                blb_env_int("BLB_BLOCK5_CKKS2MPC_REVEAL_LAYER", -1);
            if (reveal_layer >= 0 && reveal_layer != layer_id) return;
            size_t total = 0;
            for (const auto &v : vecs) total += v.size();
            if (total == 0) return;
            FixArray arr =
                fpmath->fix->input(party, (int)total, true, target_ell,
                                   target_s);
            size_t pos = 0;
            for (const auto &v : vecs) {
                for (auto value : v) arr.data[pos++] = value;
            }
            arr.ell = target_ell;
            arr.s = target_s;
            debug_reveal_stats(
                arr,
                "L" + std::to_string(layer_id)
                    + " step6 RAW_CKKS2MPC " + name,
                0, 8);
        };
    block5_reveal_converted_vec("x_array", vec_output_x, block5_x_mpc_ell,
                                block5_x_mpc_scale);
    block5_reveal_converted_vec("gelu_poly_flat", vec_output,
                                block5_gelu_mpc_ell,
                                block5_gelu_mpc_scale);
    if (gelu_sign_branches) {
        block5_reveal_converted_vec("gelu_poly_neg_flat", vec_output_neg,
                                    block5_gelu_mpc_ell,
                                    block5_gelu_mpc_scale);
    }
    block5_reveal_converted_vec("ffn_residual", vec_ffn_residual,
                                block5_residual_mpc_ell,
                                block5_residual_mpc_scale);
    
    this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    this->conversion_comm += this->get_comm();
    this->conversion_round += this->get_round();
    blb_block5_mark("ckks_to_mpc_block5_outputs");
    // cout << "mpc_to_ckks comm:" << this->get_comm() << endl;
    // cout << "mpc_to_ckks round:" << this->get_round() << endl;
    // cout << "bitwidth,s:" << bitwidth << "," << s << endl;
    gelu_poly_flat = fpmath->fix->input(party, gelu_input_size, true,
                                        block5_gelu_mpc_ell,
                                        block5_gelu_mpc_scale);
    if (gelu_sign_branches) {
        gelu_poly_neg_flat =
            fpmath->fix->input(party, gelu_input_size, true,
                               block5_gelu_mpc_ell,
                               block5_gelu_mpc_scale);
    }
    x_array = fpmath->fix->input(party, gelu_input_size,1, true,
                                 block5_x_mpc_ell, block5_x_mpc_scale);
    vector<HE_CKKS::scalar_t> raw_x(gelu_input_size), raw_gelu(gelu_input_size),
        raw_gelu_neg(gelu_input_size);
    for(int i=0;i<vec_output.size();i++){
        for(int j=0;j<vec_output[i].size();j++){
            raw_x[i*vec_output_x[i].size()+j] = vec_output_x[i][j];
            raw_gelu[i*vec_output[i].size()+j] = vec_output[i][j];
            if (gelu_sign_branches) {
                raw_gelu_neg[i*vec_output_neg[i].size()+j] =
                    vec_output_neg[i][j];
            }
        }
    }
    if (use_block5_col_bsgs_layout) {
        for (int idx = 0; idx < gelu_input_size; idx++) {
            x_array.data[idx] = raw_x[idx];
            gelu_poly_flat.data[idx] = raw_gelu[idx];
            if (gelu_sign_branches) {
                gelu_poly_neg_flat.data[idx] = raw_gelu_neg[idx];
            }
        }
    } else {
        // BOLT's legacy linear_2 emits raw cross/half-packed ciphertext
        // slots, then calls plain_col_packing_postprocess(..., true)
        // before GeLU. Recreate the same permutation on the MPC shares.
        const int L = data.image_size;
        const int blocks_per_half = slot_count / (2 * L);
        for (int ct_i = 0; ct_i < gelu_cts_size; ct_i++) {
            for (int row = 0; row < (int)slot_count; row++) {
                int j = row / L;
                int k = row % L;
                if (row >= (int)slot_count / 2) {
                    j -= blocks_per_half;
                    j += INTER_DIM / 2;
                }
                const uint64_t out_idx =
                    (uint64_t)k + (uint64_t)j * L +
                    (uint64_t)ct_i * (slot_count / 2);
                const uint64_t in_idx = (uint64_t)ct_i * slot_count + row;
                x_array.data[out_idx] = raw_x[in_idx];
                gelu_poly_flat.data[out_idx] = raw_gelu[in_idx];
                if (gelu_sign_branches) {
                    gelu_poly_neg_flat.data[out_idx] = raw_gelu_neg[in_idx];
                }
            }
        }
    }
    x_array.ell = block5_x_mpc_ell;
    x_array.s = block5_x_mpc_scale;
    gelu_poly_flat.ell = block5_gelu_mpc_ell;
    gelu_poly_flat.s = block5_gelu_mpc_scale;
    if (gelu_sign_branches) {
        gelu_poly_neg_flat.ell = block5_gelu_mpc_ell;
        gelu_poly_neg_flat.s = block5_gelu_mpc_scale;
    }
    if (blb_env_int("BLB_BLOCK5_CKKS2MPC_REVEAL_PROBE", 0) != 0) {
        const int reveal_layer =
            blb_env_int("BLB_BLOCK5_CKKS2MPC_REVEAL_LAYER", -1);
        if (reveal_layer < 0 || reveal_layer == layer_id) {
            debug_reveal_stats(x_array,
                               "L" + std::to_string(layer_id)
                                   + " step6 REPACKED_CKKS2MPC x_array",
                               0, 8);
            debug_reveal_stats(gelu_poly_flat,
                               "L" + std::to_string(layer_id)
                                   + " step6 REPACKED_CKKS2MPC gelu_poly_flat",
                               0, 8);
            if (gelu_sign_branches) {
                debug_reveal_stats(
                    gelu_poly_neg_flat,
                    "L" + std::to_string(layer_id)
                        + " step6 REPACKED_CKKS2MPC gelu_poly_neg_flat",
                    0, 8);
            }
        }
    }
    FixArray ffn_residual_flat =
        fpmath->fix->input(party, num_cts * slot_count, 1,
                           true, block5_residual_mpc_ell,
                           block5_residual_mpc_scale);
    for(int i=0;i<(int)vec_ffn_residual.size();i++){
        for(int j=0;j<(int)vec_ffn_residual[i].size();j++){
            ffn_residual_flat.data[i*vec_ffn_residual[i].size()+j] =
                vec_ffn_residual[i][j];
        }
    }
    ffn_residual_flat.ell = block5_residual_mpc_ell;
    ffn_residual_flat.s = block5_residual_mpc_scale;
    debug_reveal_stats(ffn_residual_flat,
                       "L" + std::to_string(layer_id)
                           + " step6 OUT ffn_residual right-LN part2",
                       0, 8);
    blb_block5_mark("mpc_repack_block5_outputs");
    // cout << "gelu_poly_flat, bitwidth,s:" << gelu_poly_flat.ell << "," << gelu_poly_flat.s << endl;
    result["gelu_poly_flat"] = gelu_poly_flat;
    if (gelu_sign_branches) {
        result["gelu_poly_neg_flat"] = gelu_poly_neg_flat;
    }
    result["x_array"] = x_array;
    result[k_ffn_residual] = ffn_residual_flat;
    // cout << "ln_part2_linear3_gelu_part1" << endl;
    return result;
}


/*
    input 维度是 (L,4096)，linear4后降维至 (L,1024)
*/
std::map<char*,FixArray> Bert_ckks::linear4_add_layernorm_part1(
    FixArray input, int layer_id, const FixArray* ffn_residual_input){
    cout << "in linear4_add_layernorm_part1 (FFN2 bridge -> next Block1)"
         << endl;
    FCMetadata data = linear.data_lin4;
    HE_CKKS* he = linear.he4;
    auto blb_block1_total_start = high_resolution_clock::now();
    auto blb_block1_phase_start = blb_block1_total_start;
    auto blb_block1_mark = [&](const std::string &phase) {
        auto now = high_resolution_clock::now();
        cout << "[BLB BLOCK1 TIMER] party=" << party
             << " layer=" << layer_id
             << " phase=" << phase
             << " seconds=" << ((now - blb_block1_phase_start).count() / 1e+9)
             << " total=" << ((now - blb_block1_total_start).count() / 1e+9)
             << endl;
        blb_block1_phase_start = now;
    };
    const bool no_half_pack = []{
        const char* env = std::getenv("BLB_DISABLE_HALF_PACK");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    const bool block1_inline_ffn2_requested = []{
        const char *env = std::getenv("BLB_BLOCK5_FFN2_COL_BSGS");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    const bool use_block5_ffn2_col_bsgs =
        no_half_pack && weights_loaded && block1_inline_ffn2_requested;
    if (no_half_pack && weights_loaded && block1_inline_ffn2_requested &&
        he->poly_modulus_degree == 16384) {
        cout << "[BLB FFN2 bridge] using full-slot column-major BSGS for "
             << "Block1 N=16384; the legacy pp_4/linear_2 path is "
             << "half-slot packed (num_diag=slot/L/2) and is not layout "
             << "compatible with no-half-pack Block1." << endl;
    }
    // ----- BLB streaming preprocess (pp_4) -----
    if (streaming_preprocess && party == sci::ALICE && weights_loaded &&
        !use_block5_ffn2_col_bsgs) {
        cout << "[stream] preprocess pp_4[" << layer_id << "]" << endl;
        auto t_pp = high_resolution_clock::now();
        linear.preprocess_pp_4(bm, layer_id);
        cout << "[stream] pp_4[" << layer_id << "] done in "
             << ((high_resolution_clock::now() - t_pp)).count()/1e+9
             << "s" << endl;
        blb_block1_mark("alice_stream_preprocess_pp4_offline_reusable");
    }
    int bitwidth,s;
    bitwidth = input.ell;
    s = input.s;
    int gelu_input_size = data.image_size*COMMON_DIM*4;
    int poly_modulus_degree = he->poly_modulus_degree;
    int slot = poly_modulus_degree / 2;
    int num_cts_gelu = gelu_input_size / slot;
    int num_cts_ln = data.image_size*COMMON_DIM / slot;
    const bool stop_after_ffn2_requested = []{
        const char* env = std::getenv("BLB_STOP_AFTER_FFN2");
        if (env && env[0] && env[0] != '0') return true;
        env = std::getenv("BLB_STOP_AFTER_BLOCK5_FFN2");
        return env && env[0] && env[0] != '0';
    }();
    const int stop_after_layer = blb_env_int("BLB_STOP_AFTER_LAYER", -1);
    const bool stop_after_ffn2 =
        stop_after_ffn2_requested &&
        (stop_after_layer < 0 || stop_after_layer == layer_id);
    bool reveal_ffn2_layer =
        (stop_after_layer < 0 || stop_after_layer == layer_id);
    if (const char* env = std::getenv("BLB_REVEAL_FFN2_LAYERS")) {
        if (env[0]) {
            std::string filter = "," + std::string(env) + ",";
            reveal_ffn2_layer =
                filter.find("," + std::to_string(layer_id) + ",") !=
                std::string::npos;
        }
    }
    const bool reveal_ffn2 =
        blb_env_int("BLB_REVEAL_FFN2", 0) != 0 && reveal_ffn2_layer;
    auto blb_layer_filter_allows = [&](const char *env_name,
                                       bool default_value) {
        const char *env = std::getenv(env_name);
        if (!env || !env[0]) return default_value;
        std::string filter = "," + std::string(env) + ",";
        return filter.find("," + std::to_string(layer_id) + ",") !=
               std::string::npos;
    };
    const bool reveal_next_block1_center_layer = blb_layer_filter_allows(
        "BLB_REVEAL_NEXT_BLOCK1_CENTER_LAYERS",
        (stop_after_layer < 0 || stop_after_layer == layer_id));
    const bool reveal_next_block1_center =
        blb_env_int("BLB_REVEAL_NEXT_BLOCK1_CENTER", 0) != 0 &&
        reveal_next_block1_center_layer;
    const bool reveal_next_block1_center_inputs =
        blb_env_int("BLB_REVEAL_NEXT_BLOCK1_CENTER_INPUTS", 0) != 0 &&
        reveal_next_block1_center_layer;
    const bool stop_after_next_block1_center =
        (blb_env_int("BLB_STOP_AFTER_NEXT_BLOCK1_CENTER", 0) != 0 ||
         blb_env_int("BLB_STOP_AFTER_CENTERED_H7", 0) != 0) &&
        reveal_next_block1_center_layer;
    const bool block5_sigma_from_mpc =
        no_half_pack && blb_env_int("BLB_BLOCK5_SIGMA_MPC", 1) != 0;
    const bool use_ffn2_residual =
        no_half_pack && ffn_residual_input != nullptr &&
        blb_env_int("BLB_FFN2_REAL_RESIDUAL", 1) != 0;
    const bool block1_chain40_scale = blb_block1_chain40_enabled_local();
    const bool block1_safe_scale =
        !block1_chain40_scale &&
        (blb_env_int("BLB_OPT_HE_BLOCK1_SAFE", 0) != 0 ||
         blb_env_int("BLB_BLOCK1_SAFE_CHAIN", 0) != 0);
    const int block1_ffn2_weight_pt_scale_log_default =
        blb_env_int("BLB_BLOCK1_FFN2_WEIGHT_HE_SCALE",
                    block1_chain40_scale ? 20 : he->he_scale);
    const bool block1_ffn2_skip_rescale_default =
        blb_env_int("BLB_BLOCK1_FFN2_SKIP_RESCALE",
                    1) != 0;
    const int block1_ffn2_natural_out_scale_log =
        block1_ffn2_skip_rescale_default
            ? he->he_scale + block1_ffn2_weight_pt_scale_log_default
            : std::max(1, he->he_scale + block1_ffn2_weight_pt_scale_log_default - 60);
    if (use_ffn2_residual &&
        ffn_residual_input->size != (uint64_t)(num_cts_ln * slot)) {
        cerr << "[BLB FFN2 bridge] residual size mismatch: got "
             << ffn_residual_input->size << ", expected "
             << (num_cts_ln * slot) << endl;
        std::exit(1);
    }
    vector<vector<HE_CKKS::scalar_t>> h6(num_cts_gelu);
    vector<Plaintext> h6_pts;
    cout << num_cts_gelu*slot << endl;
    for(int i=0;i<num_cts_gelu;i++){
        for(int j=0;j<slot;j++){
            h6[i].push_back(input.data[i*slot+j]);
        }
    }
    const char* old_block1_exact_r2f_env =
        std::getenv("BLB_MPC2CKKS_EXACT_RING2FIELD");
    const std::string old_block1_exact_r2f =
        old_block1_exact_r2f_env
            ? std::string(old_block1_exact_r2f_env)
            : std::string();
    const bool block1_exact_r2f =
        blb_env_int("BLB_BLOCK1_MPC2CKKS_EXACT_RING2FIELD", 1) != 0;
    auto restore_block1_exact_r2f = [&]() {
        if (!block1_exact_r2f) return;
        if (old_block1_exact_r2f_env) {
            setenv("BLB_MPC2CKKS_EXACT_RING2FIELD",
                   old_block1_exact_r2f.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_EXACT_RING2FIELD");
        }
    };
    if (block1_exact_r2f) {
        setenv("BLB_MPC2CKKS_EXACT_RING2FIELD", "1", 1);
        cout << "[BLB BLOCK1 MPC2CKKS] exact-ring2field=1"
             << " for GeLU/FFN2 MPC handoff to HE" << endl;
    }
    blb_block1_mark("mpc_pack_gelu_output_for_ckks");
    auto start = high_resolution_clock::now();
    auto payload_comm = this->get_comm();
    auto payload_round = this->get_round();
    h6_pts = mpc_to_ckks(h6, slot, he->get_Q(), bitwidth, s, he->he_scale, he);
    cout << "[BLB BLOCK1 MPC2CKKS DETAIL] party=" << party
         << " layer=" << layer_id
         << " payload=gelu_output"
         << " seconds=" << ((high_resolution_clock::now() - start).count()/1e+9)
         << " comm_bytes="
         << blb_counter_delta_or_neg1(this->get_comm(), payload_comm)
         << " rounds="
         << blb_counter_delta_or_neg1(this->get_round(), payload_round)
         << " counter_reset="
         << ((this->get_comm() < payload_comm ||
              this->get_round() < payload_round) ? 1 : 0)
         << " rows=" << h6.size()
         << " bitwidth=" << bitwidth
         << " s_in=" << s
         << " s_out=" << he->he_scale
         << " encode_ell=-1" << endl;
    this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    this->conversion_comm += this->get_comm();
    this->conversion_round += this->get_round();
    blb_block1_mark("mpc_to_ckks_gelu_output");
    vector<vector<HE_CKKS::scalar_t>> ffn_residual_share(
        use_ffn2_residual ? num_cts_ln : 0);
    vector<Plaintext> ffn_residual_bridge_pts;
    if (use_ffn2_residual) {
        const int ffn2_residual_scale =
            blb_env_int("BLB_FFN2_RESIDUAL_SCALE",
                        block1_chain40_scale
                            ? 60
                            : 52);
        cout << "[BLB FFN2 bridge] converting saved Block4 residual "
             << "MPC share -> CKKS at scale=2^" << ffn2_residual_scale
             << " for residual add after FFN2" << endl;
        for (int i = 0; i < num_cts_ln; i++) {
            ffn_residual_share[i].reserve(slot);
            for (int j = 0; j < slot; j++) {
                ffn_residual_share[i].push_back(
                    ffn_residual_input->data[i * slot + j]);
            }
        }
        start = high_resolution_clock::now();
        payload_comm = this->get_comm();
        payload_round = this->get_round();
        ffn_residual_bridge_pts = mpc_to_ckks(
            ffn_residual_share, slot, he->get_Q(),
            ffn_residual_input->ell, ffn_residual_input->s,
            ffn2_residual_scale, he, false,
            blb_env_int("BLB_FFN2_RESIDUAL_ENCODE_ELL", 60));
        cout << "[BLB BLOCK1 MPC2CKKS DETAIL] party=" << party
             << " layer=" << layer_id
             << " payload=ffn2_residual"
             << " seconds=" << ((high_resolution_clock::now() - start).count()/1e+9)
             << " comm_bytes="
             << blb_counter_delta_or_neg1(this->get_comm(), payload_comm)
             << " rounds="
             << blb_counter_delta_or_neg1(this->get_round(), payload_round)
             << " counter_reset="
             << ((this->get_comm() < payload_comm ||
                  this->get_round() < payload_round) ? 1 : 0)
             << " rows=" << ffn_residual_share.size()
             << " bitwidth=" << ffn_residual_input->ell
             << " s_in=" << ffn_residual_input->s
             << " s_out=" << ffn2_residual_scale
             << " encode_ell="
             << blb_env_int("BLB_FFN2_RESIDUAL_ENCODE_ELL", 60)
             << endl;
        this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        this->conversion_comm += this->get_comm();
        this->conversion_round += this->get_round();
        blb_block1_mark("mpc_to_ckks_ffn2_residual");
    }
    restore_block1_exact_r2f();
    vector<Ciphertext> enc_h6(num_cts_gelu);
    vector<Ciphertext> enc_ffn_residual(use_ffn2_residual ? num_cts_ln : 0);
    vector<Plaintext> x_avg_pts(num_cts_ln);
    vector<Plaintext> x_avg_pts_half(num_cts_ln/2);
    vector<Plaintext> sigma_pts(1);
    vector<Ciphertext> enc_x_avg(num_cts_ln);
    vector<Ciphertext> enc_x_avg_half(num_cts_ln/2);
    vector<Ciphertext> enc_sigma(1);
    vector<Ciphertext> enc_h6_half(num_cts_gelu/2);
    const bool next_block1_direct_decode =
        blb_env_int("BLB_NEXT_BLOCK1_DIRECT_DECODE", 0) != 0;
    std::string next_block1_direct_decode_mode_name = "long_double";
    if (const char *mode_env =
            std::getenv("BLB_NEXT_BLOCK1_DIRECT_DECODE_MODE")) {
        const std::string mode = blb_lower_ascii(mode_env);
        if (mode == "double" || mode == "float" || mode == "legacy") {
            next_block1_direct_decode_mode_name = "double";
        } else if (mode == "long_double" || mode == "longdouble" ||
                   mode == "ldouble") {
            next_block1_direct_decode_mode_name = "long_double";
        }
    }
    vector<vector<HE_CKKS::scalar_t>> direct_vec_x_avg;
    vector<vector<HE_CKKS::scalar_t>> direct_vec_sigma;
    auto decode_plaintexts_to_fixed = [&](const vector<Plaintext> &pts,
                                          bool half_pack) {
        const int slots_per_pt =
            half_pack ? poly_modulus_degree : (poly_modulus_degree / 2);
        const uint64_t mask = blb_mask_for_ell(bitwidth);
        vector<vector<HE_CKKS::scalar_t>> out(
            pts.size(), vector<HE_CKKS::scalar_t>(slots_per_pt, 0));
        if (pts.empty()) return out;
        int s_in_pt = 0;
        if (std::abs(pts[0].scale()) >= 1) {
            s_in_pt = (int)std::round(std::log2(pts[0].scale()));
        }
        const uint64_t q = he->get_Q(pts[0]);
        int l_FFT = blb_mpc_ext_ell(bitwidth);
        const int s_fft = std::max(
            0, blb_env_int("BLB_NEXT_BLOCK1_DIRECT_DECODE_DATA_SCALE",
                           he->fft_scale));
        BlbCkks2MpcDecodeMode direct_decode_mode =
            BlbCkks2MpcDecodeMode::kInt;
        if (next_block1_direct_decode_mode_name == "double") {
            direct_decode_mode = BlbCkks2MpcDecodeMode::kDouble;
        } else if (next_block1_direct_decode_mode_name == "long_double") {
            direct_decode_mode = BlbCkks2MpcDecodeMode::kLongDouble;
        }
        const int local_threads = blb_thread_count_from_env(
            "BLB_NEXT_BLOCK1_DIRECT_DECODE_THREADS", nullptr, 1, pts.size());
        cout << "[BLB next Block1 direct decode] local decode pts="
             << pts.size() << " half_pack=" << (half_pack ? 1 : 0)
             << " s_in=" << s_in_pt << " s_fft=" << s_fft
             << " out_s=" << s << " mode="
             << next_block1_direct_decode_mode_name
             << " threads=" << local_threads << endl;
        #pragma omp parallel for num_threads(local_threads)
        for (int i = 0; i < (int)pts.size(); i++) {
            Plaintext pt = pts[i];
            vector<std::complex<HE_CKKS::scalar_t>> coeffs =
                he->ckks_intt(pt);
            vector<HE_CKKS::complex_t> ring(poly_modulus_degree);
            for (int j = 0; j < poly_modulus_degree; j++) {
                ring[j] = HE_CKKS::complex_t(
                    blb_public_field_to_ring_raw(coeffs[j].real(), q, l_FFT,
                                                 s_in_pt, s_fft),
                    0);
            }
            vector<HE_CKKS::scalar_t> decoded =
                blb_ckks_decode_by_mode(he, ring, poly_modulus_degree,
                                        l_FFT, half_pack,
                                        direct_decode_mode);
            const int n = std::min(slots_per_pt, (int)decoded.size());
            for (int j = 0; j < n; j++) {
                uint64_t raw = decoded[j] & blb_mask_for_ell(l_FFT);
                if (l_FFT > bitwidth) raw &= mask;
                if (s_fft < s) {
                    raw = (raw << (s - s_fft)) & mask;
                } else if (s_fft > s) {
                    raw = blb_rescale_signed_raw(raw, bitwidth, s_fft,
                                                 bitwidth, s) & mask;
                }
                out[i][j] = raw & mask;
            }
        }
        return out;
    };
    auto zero_fixed_shares = [&](int npts, bool half_pack) {
        const int slots_per_pt =
            half_pack ? poly_modulus_degree : (poly_modulus_degree / 2);
        return vector<vector<HE_CKKS::scalar_t>>(
            npts, vector<HE_CKKS::scalar_t>(slots_per_pt, 0));
    };
    if (party==sci::BOB){
        if (no_half_pack) {
            #pragma omp parallel for
            for(int i=0;i<num_cts_gelu;i++){
                he->encryptor->encrypt(h6_pts[i], enc_h6[i]);
            }
            send_encrypted_vector(io, enc_h6);
        } else {
            #pragma omp parallel for
            for(int i=0;i<num_cts_gelu/2;i++){
                he->encryptor->encrypt(h6_pts[i], enc_h6_half[i]);
            }
            send_encrypted_vector(io, enc_h6_half);
        }
        if (use_ffn2_residual) {
            #pragma omp parallel for
            for (int i = 0; i < (int)enc_ffn_residual.size(); i++) {
                he->encryptor->encrypt(ffn_residual_bridge_pts[i],
                                       enc_ffn_residual[i]);
            }
            send_encrypted_vector(io, enc_ffn_residual);
        }
        cout << "send_encrypted_vector done" << endl;
        blb_block1_mark("bob_encrypt_send_block1_inputs");
        auto recv_debug_h7 = [&](const std::string &tag) {
            vector<Ciphertext> enc_h7(num_cts_ln);
            vector<Plaintext> h7_pts(num_cts_ln);
            recv_encrypted_vector(he->context, io, enc_h7);
            #pragma omp parallel for
            for(int i=0;i<num_cts_ln;i++){
                he->decryptor->decrypt(enc_h7[i], h7_pts[i]);
            }
            if (blb_env_int("BLB_FFN2_RAW_DECODE_PROBE", 0) != 0 &&
                !h7_pts.empty()) {
                const char *raw_dump_dir =
                    std::getenv("BLB_FFN2_RAW_DECODE_DUMP_DIR");
                const bool dump_raw =
                    raw_dump_dir && raw_dump_dir[0];
                const bool scan_all =
                    dump_raw ||
                    blb_env_int("BLB_FFN2_RAW_DECODE_PROBE_ALL", 0) != 0;
                const int pts_to_scan =
                    scan_all ? (int)h7_pts.size() : 1;
                double abs_max = 0.0;
                double sum = 0.0;
                double min_v = 0.0;
                double max_v = 0.0;
                long long seen = 0;
                long long bad_abs_gt10 = 0;
                vector<double> head_decoded;
                std::ofstream raw_out;
                if (dump_raw) {
                    std::string safe =
                        "L" + std::to_string(layer_id) + tag;
                    for (char &c : safe) {
                        const bool ok = (c >= 'a' && c <= 'z') ||
                                        (c >= 'A' && c <= 'Z') ||
                                        (c >= '0' && c <= '9');
                        if (!ok) c = '_';
                    }
                    raw_out.open(std::string(raw_dump_dir) + "/" + safe +
                                 ".raw_decode.txt", std::ios::trunc);
                    raw_out.precision(17);
                    raw_out << "# tag=L" << layer_id << tag
                            << " pts=" << h7_pts.size()
                            << " scale_log2="
                            << log2(h7_pts[0].scale()) << "\n";
                }
                for (int pi = 0; pi < pts_to_scan; pi++) {
                    vector<double> decoded;
                    he->encoder->decode(h7_pts[pi], decoded);
                    if (pi == 0) head_decoded = decoded;
                    for (double v : decoded) {
                        if (seen == 0) {
                            min_v = v;
                            max_v = v;
                        } else {
                            min_v = std::min(min_v, v);
                            max_v = std::max(max_v, v);
                        }
                        abs_max = std::max(abs_max, std::abs(v));
                        sum += v;
                        bad_abs_gt10 += (std::abs(v) > 10.0) ? 1 : 0;
                        seen++;
                        if (raw_out) raw_out << v << "\n";
                    }
                }
                if (raw_out) raw_out.close();
                for (double v : head_decoded) {
                    abs_max = std::max(abs_max, std::abs(v));
                }
                cout << "[BLB FFN2 RAW DECODE] party=" << party
                     << " layer=" << layer_id
                     << " tag=" << tag
                     << " pt0_scale=2^" << log2(h7_pts[0].scale())
                     << " slots=" << head_decoded.size()
                     << " scanned_pts=" << pts_to_scan
                     << " scanned_values=" << seen
                     << " abs-max=" << abs_max
                     << " mean=" << (seen == 0 ? 0.0 : sum / seen)
                     << " min=" << min_v
                     << " max=" << max_v
                     << " bad_abs_gt10=" << bad_abs_gt10
                     << " head=";
                for (int k = 0; k < std::min<int>(8, head_decoded.size()); k++) {
                    if (k) cout << ",";
                    cout << head_decoded[k];
                }
                cout << endl;
            }
            auto vec_h7 = ckks_to_mpc(h7_pts, poly_modulus_degree,
                                      he->get_Q(h7_pts[0]), bitwidth, s,
                                      he, false);
            FixArray h7_flat(party, num_cts_ln * slot, true, bitwidth, s);
            for (int i = 0; i < (int)vec_h7.size(); i++) {
                memcpy(h7_flat.data + (size_t)i * vec_h7[i].size(),
                       vec_h7[i].data(),
                       vec_h7[i].size() * sizeof(uint64_t));
            }
            h7_flat.ell = bitwidth;
            h7_flat.s = s;
            debug_reveal_stats(h7_flat,
                               "L" + std::to_string(layer_id) + tag);
        };
        if (stop_after_ffn2 || reveal_ffn2) {
            recv_debug_h7(" step8 OUT ffn2_core");
            recv_debug_h7(" step8 OUT ffn2");
            if (stop_after_ffn2) {
                cout << "[DBG] BLB_STOP_AFTER_FFN2=1; exiting after FFN2 bridge"
                     << endl;
                std::exit(0);
            }
        }
        if (reveal_next_block1_center_inputs) {
            recv_debug_h7(" step8 OUT center_x_aligned");
            recv_debug_h7(" step8 OUT center_mean");
        }
        if (stop_after_next_block1_center || reveal_next_block1_center) {
            recv_debug_h7(" step8 OUT centered_h7");
            if (stop_after_next_block1_center) {
                cout << "[DBG] BLB_STOP_AFTER_NEXT_BLOCK1_CENTER=1; exiting "
                     << "after centered h7 reveal" << endl;
                std::exit(0);
            }
        }
        //TODO: recv_encrypted_vector
        if (no_half_pack) {
            recv_encrypted_vector(he->context, io, enc_x_avg);
        } else {
            recv_encrypted_vector(he->context, io, enc_x_avg_half);
        }
        if (!block5_sigma_from_mpc) {
            recv_encrypted_vector(he->context, io, enc_sigma);
        }
        if (no_half_pack) {
            #pragma omp parallel for
            for(int i=0;i<(int)enc_x_avg.size();i++){
                he->decryptor->decrypt(enc_x_avg[i], x_avg_pts[i]);
            }
        } else {
            #pragma omp parallel for
            for(int i=0;i<enc_x_avg_half.size();i++){
                he->decryptor->decrypt(enc_x_avg_half[i], x_avg_pts_half[i]);
            }
        }
        if (!block5_sigma_from_mpc) {
            he->decryptor->decrypt(enc_sigma[0], sigma_pts[0]);
        }
        if (next_block1_direct_decode) {
            direct_vec_x_avg = no_half_pack
                ? decode_plaintexts_to_fixed(x_avg_pts, false)
                : decode_plaintexts_to_fixed(x_avg_pts_half, true);
            if (!block5_sigma_from_mpc) {
                direct_vec_sigma = decode_plaintexts_to_fixed(sigma_pts,
                                                              false);
            }
            cout << "[BLB next Block1 direct decode] Bob decoded plaintext "
                 << "slots directly to MPC shares for final x/sigma handoff"
                 << " (ell=" << bitwidth << ", s=" << s
                 << ", mode=" << next_block1_direct_decode_mode_name
                 << ")" << endl;
        }
        blb_block1_mark("bob_recv_decrypt_block1_outputs");
    }
    else{
        start = high_resolution_clock::now();
        if (no_half_pack) {
            recv_encrypted_vector(he->context, io, enc_h6);
        } else {
            recv_encrypted_vector(he->context, io, enc_h6_half);
        }
        if (use_ffn2_residual) {
            recv_encrypted_vector(he->context, io, enc_ffn_residual);
        }
        this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block1_mark("alice_recv_block1_input_cts");
        start = high_resolution_clock::now();
        if (!no_half_pack) {
            #pragma omp parallel for
            for(int i=0;i<enc_h6_half.size();i++){
                seal::Ciphertext ct1;
                seal::Ciphertext tmp;
                // x + y*j => x - y*j
                he->evaluator->complex_conjugate(enc_h6_half[i], *he->gal_keys, tmp);
                // x + y*j - (x - y*j)*
                // - 2 * y*j
                he->evaluator->sub(tmp, enc_h6_half[i], ct1);
                // - 2 * y*j => 2*y
                MulImageUnitInplace(ct1, *he->context);
                // x + y*j + (x - y*j) => 2*x
                he->evaluator->add_inplace(enc_h6_half[i], tmp);
                enc_h6[i] = enc_h6_half[i];
                enc_h6[i+enc_h6_half.size()] = ct1;
            }
        }
        cout << "num of input cts:" << enc_h6.size() << endl;
        cout << "recv_encrypted_vector" << endl;
        #pragma omp parallel for
        for(int i=0;i<enc_h6.size();i++){
            he->evaluator->add_plain_inplace(enc_h6[i], h6_pts[i]);
        }
        if (use_ffn2_residual) {
            #pragma omp parallel for
            for (int i = 0; i < (int)enc_ffn_residual.size(); i++) {
                he->evaluator->add_plain_inplace(
                    enc_ffn_residual[i], ffn_residual_bridge_pts[i]);
            }
        }
        blb_block1_mark("alice_reconstruct_block1_inputs");
        vector<Ciphertext> h7;
        double blb_block1_ffn2_weight_encode_s = 0.0;
        double blb_block1_ffn2_bias_encode_s = 0.0;
        if (use_block5_ffn2_col_bsgs) {
            const bool opt_he12 = blb_opt_he12_enabled_local();
            const int L = data.image_size;
            const int in_dim = data.filter_h;
            const int out_dim = data.filter_w;
            const int B = (int)slot / L;
            const int n1_col = blb_env_int("BLB_BLOCK1_FFN2_BSGS_BABY",
                                           blb_env_int("BLB_COL_BSGS_BABY",
                                                       16));
            if (n1_col <= 0 || B % n1_col != 0) {
                cerr << "[BLB FFN2 bridge] invalid BSGS baby=" << n1_col
                     << " for B=" << B << endl;
                std::exit(1);
            }
            const int n2_col = B / n1_col;
            const int out_cts = L * out_dim / slot;
            cout << "[BLB FFN2 bridge] using column-major CKKS BSGS "
                 << "(baby=" << n1_col << ", giant=" << n2_col
                 << ", no half-pack)" << endl;
            auto scale_from_table = [](const vector<vector<int>> &tbl,
                                       int row, int lid,
                                       int fallback) {
                if (row < 0 || row >= (int)tbl.size()) return fallback;
                if (lid < 0 || lid >= (int)tbl[row].size()) return fallback;
                return tbl[row][lid];
            };
            const int w_scale_i =
                scale_from_table(bm.w_scale, 3, layer_id, 12);
            const int b_scale_i =
                scale_from_table(bm.b_scale, 3, layer_id, 12);
            const int ffn2_weight_pt_scale_log =
                block1_ffn2_weight_pt_scale_log_default;
            const bool skip_ffn2_rescale =
                block1_ffn2_skip_rescale_default;
            const bool use_block4_diag_mapping =
                blb_env_int("BLB_BLOCK1_FFN2_BLOCK4_DIAG", 1) != 0;
            const bool ffn2_encode_critical =
                blb_env_enabled("BLB_BLOCK1_FFN2_ENCODE_CRITICAL", false);
            auto fixed_to_double = [](uint64_t v, int scale) {
                return (double)((int64_t)v) * std::ldexp(1.0, -scale);
            };

            const int baby_threads =
                blb_he_core_threads_for_basic(
                    "BLB_BLOCK1_FFN2_BABY_THREADS",
                    enc_h6.size() * n1_col);
            const int product_segments =
                std::max(1,
                         blb_env_int(
                             "BLB_BLOCK1_FFN2_PRODUCT_SEGMENTS",
                             blb_env_int("BLB_COL_BSGS_PRODUCT_SEGMENTS",
                                         1)));
            const int product_threads =
                blb_he_core_threads_for_basic(
                    "BLB_BLOCK1_FFN2_PRODUCT_THREADS",
                    (size_t)out_cts * n2_col * product_segments);
            const int final_chunks =
                blb_he_core_final_chunks_for_basic(
                    "BLB_BLOCK1_FFN2_FINAL_CHUNKS",
                    "BLB_COL_BSGS_FINAL_CHUNKS",
                    out_cts, n2_col);
            const int final_threads =
                blb_he_core_threads_for_basic(
                    "BLB_BLOCK1_FFN2_FINAL_THREADS",
                    (size_t)out_cts * final_chunks);
            const int final_reduce_threads =
                blb_he_core_threads_for_basic(
                    "BLB_BLOCK1_FFN2_FINAL_REDUCE_THREADS", out_cts);
            cout << "[BLB HE THREADS] block1_ffn2_col_bsgs"
                 << " baby_threads=" << baby_threads
                 << " product_threads=" << product_threads
                 << " final_threads=" << final_threads
                 << " final_reduce_threads=" << final_reduce_threads
                 << " in_cts=" << enc_h6.size()
                 << " out_cts=" << out_cts
                 << " baby=" << n1_col
                 << " giant=" << n2_col
                 << " product_segments=" << product_segments
                 << " final_chunks=" << final_chunks
                 << " block4_diag_mapping="
                 << (use_block4_diag_mapping ? 1 : 0) << endl;

            vector<vector<Ciphertext>> baby(
                enc_h6.size(), vector<Ciphertext>(n1_col));
            #pragma omp parallel for num_threads(baby_threads) schedule(static)
            for (int idx = 0; idx < (int)enc_h6.size() * n1_col; idx++) {
                const int c = idx / n1_col;
                const int i = idx % n1_col;
                if (i == 0) {
                    baby[c][i] = enc_h6[c];
                } else {
                    const int step =
                        (use_block4_diag_mapping ? -i : i) * L;
                    he->evaluator->rotate_vector(
                        enc_h6[c], step, *(he->gal_keys), baby[c][i]);
                }
            }

            h7.resize(out_cts);
            vector<vector<Ciphertext>> giant_terms(
                out_cts, vector<Ciphertext>(n2_col));
            vector<vector<char>> giant_ready(
                out_cts, vector<char>(n2_col, 0));
            vector<vector<vector<Ciphertext>>> giant_partials(
                out_cts,
                vector<vector<Ciphertext>>(
                    n2_col, vector<Ciphertext>(product_segments)));
            vector<vector<vector<char>>> giant_partial_ready(
                out_cts,
                vector<vector<char>>(
                    n2_col, vector<char>(product_segments, 0)));
            double weight_encode_seconds = 0.0;
            const double ffn2_weight_pt_scale =
                std::pow(2.0, ffn2_weight_pt_scale_log);
            #pragma omp parallel for collapse(3) num_threads(product_threads) schedule(dynamic) reduction(+:weight_encode_seconds)
            for (int out_ct = 0; out_ct < out_cts; out_ct++) {
                for (int g = 0; g < n2_col; g++) {
                    for (int seg = 0; seg < product_segments; seg++) {
                        Ciphertext giant_acc;
                        bool giant_set = false;
                        const int out_base = out_ct * B;
                        const int in_cts = (int)enc_h6.size();
                        vector<double> slots(slot);
                        Plaintext w_pt;
                        const int c_begin =
                            (seg * in_cts) / product_segments;
                        const int c_end =
                            ((seg + 1) * in_cts) / product_segments;
                        for (int c = c_begin; c < c_end; c++) {
                            const int in_base = c * B;
                        for (int i = 0; i < n1_col; i++) {
                            for (int u = 0; u < B; u++) {
                                int in_col;
                                int out_col;
                                if (use_block4_diag_mapping) {
                                    const int giant_shift = g * n1_col;
                                    in_col = in_base +
                                        ((u - i + B) % B);
                                    out_col = out_base +
                                        ((u + giant_shift) % B);
                                } else {
                                    in_col = in_base + ((u + i) % B);
                                    out_col = out_base +
                                        ((u - g * n1_col + B) % B);
                                }
                                const double wv = fixed_to_double(
                                    bm.w_i_2[layer_id][in_col][out_col],
                                    w_scale_i);
                                std::fill(slots.begin() + u * L,
                                          slots.begin() + (u + 1) * L,
                                          wv);
                            }
                            auto t_weight_encode =
                                high_resolution_clock::now();
                            if (ffn2_encode_critical) {
                                blb_encode_plain_safe(
                                    he, slots, baby[c][i].parms_id(),
                                    ffn2_weight_pt_scale, w_pt);
                            } else {
                                he->encoder->encode(
                                    slots, baby[c][i].parms_id(),
                                    ffn2_weight_pt_scale, w_pt);
                            }
                            weight_encode_seconds +=
                                ((high_resolution_clock::now()
                                  - t_weight_encode).count() / 1e+9);
                            Ciphertext prod;
                            he->evaluator->multiply_plain(
                                baby[c][i], w_pt, prod);
                            if (!giant_set) {
                                giant_acc = prod;
                                giant_set = true;
                            } else {
                                he->evaluator->add_inplace(giant_acc, prod);
                            }
                        }
                    }
                        if (giant_set) {
                            giant_partials[out_ct][g][seg] = giant_acc;
                            giant_partial_ready[out_ct][g][seg] = 1;
                        }
                    }
                }
            }

            const int product_reduce_threads =
                blb_he_core_threads_for_basic(
                    "BLB_BLOCK1_FFN2_PRODUCT_REDUCE_THREADS",
                    (size_t)out_cts * n2_col);
            #pragma omp parallel for collapse(2) num_threads(product_reduce_threads) schedule(dynamic)
            for (int out_ct = 0; out_ct < out_cts; out_ct++) {
                for (int g = 0; g < n2_col; g++) {
                    Ciphertext giant_acc;
                    bool giant_set = false;
                    for (int seg = 0; seg < product_segments; seg++) {
                        if (!giant_partial_ready[out_ct][g][seg]) continue;
                        if (!giant_set) {
                            giant_acc = giant_partials[out_ct][g][seg];
                            giant_set = true;
                        } else {
                            he->evaluator->add_inplace(
                                giant_acc, giant_partials[out_ct][g][seg]);
                        }
                    }
                    if (!giant_set) continue;
                    if (g != 0) {
                        Ciphertext rot;
                        const int step =
                            (use_block4_diag_mapping ? -g : g) *
                            n1_col * L;
                        he->evaluator->rotate_vector(
                            giant_acc, step, *(he->gal_keys), rot);
                        giant_acc = rot;
                    }
                    giant_terms[out_ct][g] = giant_acc;
                    giant_ready[out_ct][g] = giant_set ? 1 : 0;
                }
            }

            double bias_encode_seconds = 0.0;
            vector<vector<Ciphertext>> final_partials(
                out_cts, vector<Ciphertext>(final_chunks));
            vector<vector<char>> final_partial_ready(
                out_cts, vector<char>(final_chunks, 0));
            #pragma omp parallel for collapse(2) num_threads(final_threads) schedule(dynamic)
            for (int out_ct = 0; out_ct < out_cts; out_ct++) {
                for (int chunk = 0; chunk < final_chunks; chunk++) {
                Ciphertext acc_ct;
                bool acc_set = false;
                const int g_begin = (chunk * n2_col) / final_chunks;
                const int g_end = ((chunk + 1) * n2_col) / final_chunks;
                for (int g = g_begin; g < g_end; g++) {
                    if (!giant_ready[out_ct][g]) continue;
                    if (!acc_set) {
                        acc_ct = giant_terms[out_ct][g];
                        acc_set = true;
                    } else {
                        he->evaluator->add_inplace(acc_ct,
                                                   giant_terms[out_ct][g]);
                    }
                }
                if (acc_set) {
                    final_partials[out_ct][chunk] = acc_ct;
                    final_partial_ready[out_ct][chunk] = 1;
                }
                }
            }

            #pragma omp parallel for num_threads(final_reduce_threads) schedule(dynamic) reduction(+:bias_encode_seconds)
            for (int out_ct = 0; out_ct < out_cts; out_ct++) {
                Ciphertext acc_ct;
                bool acc_set = false;
                const int out_base = out_ct * B;
                for (int chunk = 0; chunk < final_chunks; chunk++) {
                    if (!final_partial_ready[out_ct][chunk]) continue;
                    if (!acc_set) {
                        acc_ct = final_partials[out_ct][chunk];
                        acc_set = true;
                    } else {
                        he->evaluator->add_inplace(
                            acc_ct, final_partials[out_ct][chunk]);
                    }
                }
                if (!acc_set) {
                    cerr << "[BLB FFN2 bridge] output ct " << out_ct
                         << " was not initialized" << endl;
                    std::exit(1);
                }
                if (!skip_ffn2_rescale) {
                    he->evaluator->rescale_to_next_inplace(acc_ct);
                }
                const int natural_scale =
                    (int)std::llround(std::log2(acc_ct.scale()));
                const char* lift_ffn2_env =
                    std::getenv("BLB_BLOCK5_FFN2_LIFT_OUTPUT");
                const bool lift_ffn2_output =
                    lift_ffn2_env && lift_ffn2_env[0] &&
                    lift_ffn2_env[0] != '0';
                const int target_scale =
                    blb_env_int("BLB_BLOCK5_FFN2_OUT_SCALE",
                                natural_scale);
                if (lift_ffn2_output && natural_scale < target_scale) {
                    vector<double> ones(slot, 1.0);
                    Plaintext one_pt;
                    he->encoder->encode(
                        ones, acc_ct.parms_id(),
                        std::pow(2.0, target_scale - natural_scale),
                        one_pt);
                    he->evaluator->multiply_plain_inplace(acc_ct, one_pt);
                    acc_ct.scale() = std::pow(2.0, target_scale);
                } else {
                    // The FFN2 output can have magnitude O(100) under the
                    // current BLB polynomial GeLU.  Lifting this ciphertext
                    // to 2^60 at a low level leaves too little decode range
                    // and wraps valid values.  Keep the natural post-rescale
                    // scale by default; LN2 part1 will align its own chain.
                    acc_ct.scale() = std::pow(2.0, natural_scale);
                }

                vector<double> bias_slots(slot, 0.0);
                for (int u = 0; u < B; u++) {
                    const int out_col = out_base + u;
                    const double bv = fixed_to_double(
                        bm.b_i_2[layer_id][out_col], b_scale_i);
                    std::fill(bias_slots.begin() + u * L,
                              bias_slots.begin() + (u + 1) * L,
                              bv);
                }
                Plaintext b_pt;
                auto t_bias_encode = high_resolution_clock::now();
                if (ffn2_encode_critical) {
                    blb_encode_plain_safe(he, bias_slots, acc_ct.parms_id(),
                                          acc_ct.scale(), b_pt);
                } else {
                    he->encoder->encode(bias_slots, acc_ct.parms_id(),
                                        acc_ct.scale(), b_pt);
                }
                bias_encode_seconds +=
                    ((high_resolution_clock::now() - t_bias_encode)
                     .count() / 1e+9);
                he->evaluator->add_plain_inplace(acc_ct, b_pt);
                h7[out_ct] = acc_ct;
            }
            blb_block1_ffn2_weight_encode_s = weight_encode_seconds;
            blb_block1_ffn2_bias_encode_s = bias_encode_seconds;
        } else {
            h7 = linear.linear_2(
                he,
                enc_h6,
                linear.pp_4[layer_id],
                data
            );
        }
        cout << "[BLB BLOCK1 TIMER] party=" << party
             << " layer=" << layer_id
             << " phase=alice_inline_ffn2_weight_plain_encode_offline_reusable"
             << " seconds=" << blb_block1_ffn2_weight_encode_s
             << endl;
        cout << "[BLB BLOCK1 TIMER] party=" << party
             << " layer=" << layer_id
             << " phase=alice_inline_ffn2_bias_plain_encode_offline_reusable"
             << " seconds=" << blb_block1_ffn2_bias_encode_s
             << endl;
        blb_block1_mark("alice_he_ffn2_ctpt_core");
        auto reveal_zero_share_h7 = [&](vector<Ciphertext> cts,
                                        const std::string &tag) {
            send_encrypted_vector(io, cts);
            vector<Plaintext> h7_pts(num_cts_ln);
            vector<double> zero_slots(slot, 0.0);
            #pragma omp parallel for
            for (int i = 0; i < num_cts_ln; i++) {
                Plaintext local_pt;
                he->encoder->encode(zero_slots, cts[i].parms_id(),
                                    cts[i].scale(), local_pt);
                h7_pts[i] = local_pt;
            }
            auto vec_h7 = ckks_to_mpc(h7_pts, poly_modulus_degree,
                                      he->get_Q(h7_pts[0]), bitwidth, s,
                                      he, false);
            FixArray h7_flat(party, num_cts_ln * slot, true, bitwidth, s);
            for (int i = 0; i < (int)vec_h7.size(); i++) {
                memcpy(h7_flat.data + (size_t)i * vec_h7[i].size(),
                       vec_h7[i].data(),
                       vec_h7[i].size() * sizeof(uint64_t));
            }
            h7_flat.ell = bitwidth;
            h7_flat.s = s;
            debug_reveal_stats(h7_flat,
                               "L" + std::to_string(layer_id) + tag);
        };
        if (stop_after_ffn2 || reveal_ffn2) {
            reveal_zero_share_h7(h7, " step8 OUT ffn2_core");
        }
        // ----- BLB streaming release (pp_4) -----
        if (streaming_preprocess && party == sci::ALICE &&
            !use_block5_ffn2_col_bsgs) {
            linear.release_pp_4(layer_id);
            cout << "[stream] released pp_4[" << layer_id << "]" << endl;
        }
        cout << "h7.size():" << h7.size() << ", should be:" << num_cts_ln << endl;
        cout << "scale:" << log2(h7[0].scale()) << endl;
        if (use_ffn2_residual) {
            cout << "[BLB FFN2 bridge] adding real FFN residual after "
                 << "config switch at FFN2 output scale=2^"
                 << log2(h7[0].scale()) << endl;
            #pragma omp parallel for
            for (int i = 0; i < (int)h7.size(); i++) {
                blb_align_residual_for_add(
                    he, enc_ffn_residual[i], h7[i],
                    "block1_ffn2_residual_l" + std::to_string(layer_id),
                    i == 0);
                he->evaluator->add_inplace(h7[i], enc_ffn_residual[i]);
            }
        } else {
            cout << "[BLB FFN2 bridge] no real residual supplied; "
                 << "FFN2 residual add is skipped" << endl;
        }
        if (stop_after_ffn2 || reveal_ffn2) {
            reveal_zero_share_h7(h7, " step8 OUT ffn2");
            if (stop_after_ffn2) {
                cout << "[DBG] BLB_STOP_AFTER_FFN2=1; exiting after FFN2 bridge"
                     << endl;
                std::exit(0);
            }
        }
        
        // encode weight once
        int L = data.image_size;
        vector<double> inv_D(slot, 1.0/768);
        vector<double> all_1(slot, 1);

        const bool simulate_residual =
            blb_env_int("BLB_BLOCK5_SIMULATE_RESIDUAL", 0) != 0;
        if (!use_ffn2_residual && simulate_residual) {
            cout << "[BLB FFN2 bridge] BLB_BLOCK5_SIMULATE_RESIDUAL=1: "
                 << "adding h7 to itself (debug only)" << endl;
            for(int i=0;i<h7.size();i++){
                Ciphertext tmp = Ciphertext(h7[i]);
                he->evaluator->add_inplace(h7[i], tmp);
            }
        } else if (use_ffn2_residual) {
            cout << "[BLB FFN2 bridge] real residual already added; "
                 << "continuing to next Block1/LN_part1" << endl;
        } else {
            cout << "[BLB FFN2 bridge] residual connection disabled" << endl;
        }
        blb_block1_mark("alice_he_ffn2_residual_add");
        cout << "[BLB next Block1 LN_part1] computing mean/center in CKKS; "
             << "variance is computed in HE by default"
             << endl;

        // 开始计算下一层 Block1 的 LayerNorm part1。
        vector<Ciphertext> X_avg;
        for(int i=0;i<h7.size();i++){
            Ciphertext tmp = Ciphertext(h7[i]);
            X_avg.push_back(tmp);
        }
        const int block1_ln_reduce_threads =
            blb_he_core_threads_for_basic("BLB_BLOCK1_LN_REDUCE_THREADS",
                                          std::max<size_t>(1, h7.size()));
        for(int i=1;i<=std::log2(slot/L);i++){
            #pragma omp parallel for num_threads(block1_ln_reduce_threads)
            for(int j=0;j<h7.size();j++){
                Ciphertext tmp;
                he->evaluator->rotate_vector(X_avg[j],pow(2,i-1)*L,*he->gal_keys,tmp);
                he->evaluator->add_inplace(X_avg[j],tmp);
            }
        }
        Ciphertext X_sum = Ciphertext(X_avg[0]);
        for(int i=1;i<num_cts_ln;i++){
            he->evaluator->add_inplace(X_sum,X_avg[i]);
        }
        #pragma omp parallel for num_threads(block1_ln_reduce_threads)
        for(int i=0;i<num_cts_ln;i++){
            X_avg[i] = Ciphertext(X_sum);
        }

        const int mean_rescale_drop_bits =
            std::max(1, blb_next_rescale_drop_bits(he, h7[0].parms_id()));
        const int ln_inv_scale =
            blb_env_int("BLB_BLOCK5_LN_INV_SCALE",
                        block1_chain40_scale
                            ? mean_rescale_drop_bits
                            : ((blb_opt_he12_enabled_local() &&
                                !block1_safe_scale)
                                   ? 20
                                   : 38));
        Plaintext inv_D_p;
        he->encoder->encode(inv_D, h7[0].parms_id(),
                            pow(2, ln_inv_scale), inv_D_p);
        cout << "[BLB next Block1 LN_part1] mean before invD/rescale: "
             << "h7_scale=2^" << blb_scale_log2_round(h7[0])
             << " invD=2^" << ln_inv_scale
             << " " << blb_pid_modulus_bits(he, h7[0].parms_id())
             << endl;
        #pragma omp parallel for num_threads(block1_ln_reduce_threads)
        for(int i=0;i<num_cts_ln;i++){
            he->evaluator->multiply_plain_inplace(X_avg[i],inv_D_p);
            he->evaluator->rescale_to_next_inplace(X_avg[i]);
        }

        int h7_scale = (int)std::llround(std::log2(h7[0].scale()));
        int mean_scale = (int)std::llround(std::log2(X_avg[0].scale()));
        cout << "[BLB next Block1 LN_part1] h7.scale before center:"
             << h7_scale << " mean.scale after invD/rescale:"
             << mean_scale << " "
             << blb_pid_modulus_bits(he, X_avg[0].parms_id())
             << endl;
        const bool align_x_to_mean_by_rescale =
            blb_env_int("BLB_NEXT_BLOCK1_ALIGN_X_TO_MEAN_RESCALE",
                        1) != 0;
        if (mean_scale < h7_scale && align_x_to_mean_by_rescale) {
            #pragma omp parallel for num_threads(block1_ln_reduce_threads)
            for (int i = 0; i < num_cts_ln; i++) {
                const bool verbose = (i == 0);
                if (!blb_upscale_then_rescale_to(
                        he, h7[i], mean_scale,
                        "block1_center_x_to_mean_l" +
                            std::to_string(layer_id),
                        verbose)) {
                    cerr << "[BLB next Block1 LN_part1] failed to align x "
                         << "to mean scale by real all-one rescale: x=2^"
                         << h7_scale << " mean=2^" << mean_scale << endl;
                    std::exit(1);
                }
            }
            h7_scale = (int)std::llround(std::log2(h7[0].scale()));
        } else if (mean_scale < h7_scale) {
            // Optional diagnostic path: keep FFN2 at its natural scale and
            // lift the mean. The default graph path rescales x down to the
            // mean scale before centering.
            vector<double> ones(slot, 1.0);
            Plaintext mean_lift_pt;
            he->encoder->encode(ones, X_avg[0].parms_id(),
                                pow(2, h7_scale - mean_scale),
                                mean_lift_pt);
            #pragma omp parallel for num_threads(block1_ln_reduce_threads)
            for (int i = 0; i < num_cts_ln; i++) {
                he->evaluator->multiply_plain_inplace(X_avg[i],
                                                      mean_lift_pt);
                X_avg[i].scale() = pow(2, h7_scale);
            }
        } else if (mean_scale > h7_scale) {
            cout << "[BLB next Block1 LN_part1] warning: mean scale is larger "
                 << "than h7 scale; keeping ciphertext metadata aligned"
                 << endl;
        }

        if (reveal_next_block1_center_inputs) {
            reveal_zero_share_h7(h7, " step8 OUT center_x_aligned");
            reveal_zero_share_h7(X_avg, " step8 OUT center_mean");
        }

        #pragma omp parallel for num_threads(block1_ln_reduce_threads)
        for(int i=0;i<num_cts_ln;i++){
            he->evaluator->mod_switch_to_inplace(h7[i],
                                                 X_avg[i].parms_id());
            h7[i].scale() = X_avg[i].scale();
            he->evaluator->sub_inplace(h7[i],X_avg[i]);
        }
        cout << "[BLB next Block1 LN_part1] centered h7.scale:"
             << log2(h7[0].scale()) << " level:"
             << h7[0].coeff_modulus_size() << endl;
        if (stop_after_next_block1_center || reveal_next_block1_center) {
            reveal_zero_share_h7(h7, " step8 OUT centered_h7");
            if (stop_after_next_block1_center) {
                cout << "[DBG] BLB_STOP_AFTER_NEXT_BLOCK1_CENTER=1; exiting "
                     << "after centered h7 reveal" << endl;
                std::exit(0);
            }
        }

        Ciphertext X_sum2;
        if (!block5_sigma_from_mpc) {
            vector<Ciphertext> sigma;
            sigma.reserve(h7.size());
            for (int i = 0; i < (int)h7.size(); i++) {
                sigma.push_back(h7[i]);
            }
            #pragma omp parallel for num_threads(block1_ln_reduce_threads)
            for (int i = 0; i < (int)sigma.size(); i++) {
                he->evaluator->square_inplace(sigma[i]);
                he->evaluator->relinearize_inplace(sigma[i],
                                                   *he->relin_keys);
            }
            const bool skip_square_rescale =
                blb_env_int("BLB_NEXT_BLOCK1_SQUARE_SKIP_RESCALE",
                            block1_chain40_scale ? 1 : 0) != 0;
            if (!skip_square_rescale) {
                #pragma omp parallel for num_threads(block1_ln_reduce_threads)
                for (int i = 0; i < (int)sigma.size(); i++) {
                    he->evaluator->rescale_to_next_inplace(sigma[i]);
                }
            }
            const int square_scale =
                (int)std::llround(std::log2(sigma[0].scale()));
            for(int i=1;i<=std::log2(slot/L);i++){
                #pragma omp parallel for num_threads(block1_ln_reduce_threads)
                for(int j=0;j<(int)sigma.size();j++){
                    Ciphertext tmp;
                    he->evaluator->rotate_vector(
                        sigma[j], pow(2,i-1)*L, *he->gal_keys, tmp);
                    he->evaluator->add_inplace(sigma[j], tmp);
                }
            }
            X_sum2 = sigma[0];
            for (int i = 1; i < (int)sigma.size(); i++) {
                he->evaluator->add_inplace(X_sum2, sigma[i]);
            }
            vector<double> inv_D_mask(slot, 0.0);
            for (int i = 0; i < L; i++) inv_D_mask[i] = 1.0 / 768.0;
            const int var_product_scale =
                blb_env_int("BLB_NEXT_BLOCK1_VAR_PRODUCT_SCALE",
                            block1_chain40_scale
                                ? 90
                                : (blb_opt_he12_enabled_local() ? 88 : 86));
            const int default_var_inv_scale =
                std::max(1, var_product_scale - square_scale);
            const int var_inv_scale =
                blb_env_int("BLB_NEXT_BLOCK1_VAR_INV_SCALE",
                            block1_chain40_scale ? 20
                                                 : default_var_inv_scale);
            Plaintext inv_D_var_pt;
            he->encoder->encode(inv_D_mask, X_sum2.parms_id(),
                                pow(2, var_inv_scale), inv_D_var_pt);
            he->evaluator->multiply_plain_inplace(X_sum2, inv_D_var_pt);
            he->evaluator->rescale_to_next_inplace(X_sum2);
            const int var_out_scale =
                blb_env_int("BLB_NEXT_BLOCK1_VAR_OUT_SCALE",
                            block1_chain40_scale
                                ? 35
                                : (blb_opt_he12_enabled_local() ? 34 : 26));
            X_sum2.scale() = pow(2, var_out_scale);
            cout << "[BLB next Block1 LN_part1] HE variance scale: square=2^"
                 << square_scale << " * invD=2^" << var_inv_scale
                 << " skip_square_rescale=" << (skip_square_rescale ? 1 : 0)
                 << " -> rescale -> sigma=2^" << log2(X_sum2.scale())
                 << " level=" << X_sum2.coeff_modulus_size() << endl;
        }
        const bool block1_ckks2mpc_single_prime =
            blb_env_int("BLB_NEXT_BLOCK1_CKKS2MPC_SINGLE_PRIME",
                        block1_chain40_scale ? 1 : 0) != 0;
        if (block1_ckks2mpc_single_prime) {
            const int default_single_prime_pre_scale =
                blb_env_int("BLB_NEXT_BLOCK1_CKKS2MPC_SINGLE_PRIME_PRE_SCALE",
                            0);
            const int single_prime_pre_scale = blb_env_int_for_layer(
                "BLB_NEXT_BLOCK1_CKKS2MPC_SINGLE_PRIME_PRE_SCALE_LAYERS",
                layer_id, default_single_prime_pre_scale);
            const bool single_prime_rescale =
                blb_env_int("BLB_NEXT_BLOCK1_CKKS2MPC_SINGLE_PRIME_RESCALE",
                            0) != 0;
            if (single_prime_rescale && single_prime_pre_scale > 0) {
                #pragma omp parallel for
                for (int i = 0; i < (int)h7.size(); i++) {
                    blb_rescale_to_single_prime_for_ckks2mpc(
                        he, h7[i], single_prime_pre_scale,
                        "block1_x_flat_avg_l" + std::to_string(layer_id),
                        i == 0);
                }
                if (!block5_sigma_from_mpc) {
                    blb_rescale_to_single_prime_for_ckks2mpc(
                        he, X_sum2, single_prime_pre_scale,
                        "block1_sigma_l" + std::to_string(layer_id),
                        true);
                }
            } else if (single_prime_pre_scale > 0) {
                auto raise_scale_for_single_prime =
                    [&](Ciphertext &ct, const std::string &tag) {
                        const int before_log = blb_scale_log2_round(ct);
                        if (before_log >= single_prime_pre_scale) return;
                        const int lift_log = single_prime_pre_scale - before_log;
                        vector<double> ones(slot, 1.0);
                        Plaintext one_pt;
                        blb_encode_plain_safe(
                            he, ones, ct.parms_id(), std::ldexp(1.0, lift_log),
                            one_pt);
                        he->evaluator->multiply_plain_inplace(ct, one_pt);
                        ct.scale() = std::ldexp(1.0, single_prime_pre_scale);
                        cout << "[BLB next Block1 CKKS2MPC single-prime "
                             << "pre-scale] " << tag << " 2^" << before_log
                             << " * 2^" << lift_log << " -> 2^"
                             << single_prime_pre_scale
                             << " level=" << ct.coeff_modulus_size() << endl;
                    };
                #pragma omp parallel for
                for (int i = 0; i < (int)h7.size(); i++) {
                    raise_scale_for_single_prime(
                        h7[i], "block1_x_flat_avg_l" +
                                   std::to_string(layer_id));
                }
                if (!block5_sigma_from_mpc) {
                    raise_scale_for_single_prime(
                        X_sum2,
                        "block1_sigma_l" + std::to_string(layer_id));
                }
            }
            #pragma omp parallel for
            for (int i = 0; i < (int)h7.size(); i++) {
                blb_mod_switch_to_single_prime_for_ckks2mpc(
                    he, h7[i],
                    "block1_x_flat_avg_l" + std::to_string(layer_id),
                    i == 0);
            }
            if (!block5_sigma_from_mpc) {
                blb_mod_switch_to_single_prime_for_ckks2mpc(
                    he, X_sum2,
                    "block1_sigma_l" + std::to_string(layer_id),
                    true);
            }
        }
        const int next_block1_pre_scale_down_bits =
            std::max(0, blb_env_int(
                            "BLB_NEXT_BLOCK1_CKKS2MPC_PRE_SCALE_DOWN_BITS",
                            0));
        if (next_block1_pre_scale_down_bits > 0) {
            const double down =
                std::ldexp(1.0, -next_block1_pre_scale_down_bits);
            vector<double> down_mask(slot, down);
            const int down_pt_scale_log = next_block1_pre_scale_down_bits;
            auto scale_down_for_ckks2mpc =
                [&](Ciphertext &ct, const std::string &tag) {
                    const int before_log = blb_scale_log2_round(ct);
                    Plaintext down_pt;
                    he->encoder->encode(down_mask, ct.parms_id(),
                                        std::ldexp(1.0, down_pt_scale_log),
                                        down_pt);
                    he->evaluator->multiply_plain_inplace(ct, down_pt);
                    cout << "[BLB next Block1 CKKS2MPC pre-scale] " << tag
                         << " /2^" << next_block1_pre_scale_down_bits
                         << " pt_scale=2^" << down_pt_scale_log
                         << " new_scale=2^" << log2(ct.scale())
                         << endl;
                };
            #pragma omp parallel for
            for (int i = 0; i < (int)h7.size(); i++) {
                Plaintext down_pt;
                he->encoder->encode(down_mask, h7[i].parms_id(),
                                    std::ldexp(1.0, down_pt_scale_log),
                                    down_pt);
                he->evaluator->multiply_plain_inplace(h7[i], down_pt);
            }
            if (!h7.empty()) {
                cout << "[BLB next Block1 CKKS2MPC pre-scale] x_flat_avg"
                     << " /2^" << next_block1_pre_scale_down_bits
                     << " pt_scale=2^" << down_pt_scale_log
                     << " new_scale=2^" << log2(h7[0].scale())
                     << endl;
            }
            if (!block5_sigma_from_mpc) {
                scale_down_for_ckks2mpc(X_sum2, "sigma_flat");
            }
        }
        blb_block1_mark("alice_he_next_layer_block1_ln_part1");

        // 6. send cts to client, and ckks to mpc
        this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        start = high_resolution_clock::now();
        PRG128 prg;
        /*
            生成r并计算x-r，这一过程极为复杂，暂时令r=0
        */
        cout << "h7.size():" << h7.size() << endl;
        cout << "bitwidth of h7 ct:" << h7[0].coeff_modulus_size() << endl;
        cout << "h7.scale:" << log2(h7[0].scale()) << endl;
        vector<Ciphertext> h7_half(h7.size()/2);
        for(int i=0;i<h7_half.size();i++){
            h7_half[i] = h7[i];
        }
        if (no_half_pack) {
            send_encrypted_vector(io, h7);
        } else {
            send_encrypted_vector(io, h7_half);
        }
        if (!block5_sigma_from_mpc) {
            vector<Ciphertext> enc_sigma;
            enc_sigma.push_back(X_sum2);
            send_encrypted_vector(io, enc_sigma);
        }
        this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block1_mark("alice_send_block1_output_cts");
        start = high_resolution_clock::now();
        Plaintext tmp;
        vector<double> pod_matrix(poly_modulus_degree/2, 0.0);
        if (no_half_pack) {
            #pragma omp parallel for
            for(int i=0;i<num_cts_ln;i++){
                Plaintext local_tmp;
                he->encoder->encode(pod_matrix, h7[i].parms_id(),
                                    h7[i].scale(), local_tmp);
                x_avg_pts[i] = local_tmp;
            }
        } else {
            #pragma omp parallel for
            for(int i=0;i<num_cts_ln/2;i++){
                Plaintext local_tmp;
                he->encoder->encode(pod_matrix, h7_half[i].parms_id(),
                                    h7_half[i].scale(), local_tmp);
                x_avg_pts_half[i] = local_tmp;
            }
        }
        if (!block5_sigma_from_mpc) {
            he->encoder->encode(pod_matrix, X_sum2.parms_id(),
                                X_sum2.scale(), tmp);
            sigma_pts[0] = tmp;
        }
        if (next_block1_direct_decode) {
            direct_vec_x_avg = no_half_pack
                ? zero_fixed_shares((int)x_avg_pts.size(), false)
                : zero_fixed_shares((int)x_avg_pts_half.size(), true);
            if (!block5_sigma_from_mpc) {
                direct_vec_sigma =
                    zero_fixed_shares((int)sigma_pts.size(), false);
            }
            cout << "[BLB next Block1 direct decode] Alice using zero MPC "
                 << "shares for final x/sigma handoff (r=0 diagnostic path)"
                 << " (ell=" << bitwidth << ", s=" << s
                 << ", mode=" << next_block1_direct_decode_mode_name
                 << ")" << endl;
        }
        this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block1_mark("alice_prepare_zero_block1_output_pts");
    }
    // cout << "send and receive cts, comm:" << this->get_comm() << endl;
    // cout << "send and receive cts, round:" << this->get_round() << endl;
    this->ct_transfer_comm += this->get_comm();
    this->ct_transfer_round += this->get_round();
    cout << "send and receive done in linear4_add_layernorm_part1" << endl;
    vector<vector<HE_CKKS::scalar_t>> vec_x_avg(x_avg_pts.size());
    vector<vector<HE_CKKS::scalar_t>> vec_sigma(sigma_pts.size());
    start = high_resolution_clock::now();
    int next_block1_output_bitwidth = bitwidth;
    if (const char *next_block1_output_ell_env =
            std::getenv("BLB_NEXT_BLOCK1_CKKS2MPC_OUTPUT_ELL")) {
        if (next_block1_output_ell_env[0]) {
            next_block1_output_bitwidth = std::min(
                63, std::max(2, blb_env_int(
                                    "BLB_NEXT_BLOCK1_CKKS2MPC_OUTPUT_ELL",
                                    bitwidth)));
        }
    }
    if (next_block1_output_bitwidth != bitwidth) {
        cout << "[BLB next Block1 CKKS2MPC] output ell override "
             << bitwidth << " -> " << next_block1_output_bitwidth
             << " for final x/sigma handoff" << endl;
        bitwidth = next_block1_output_bitwidth;
    }
    int next_block1_output_scale = s;
    if (const char *next_block1_output_scale_env =
            std::getenv("BLB_NEXT_BLOCK1_CKKS2MPC_OUTPUT_SCALE")) {
        if (next_block1_output_scale_env[0]) {
            next_block1_output_scale = std::min(
                bitwidth - 1,
                std::max(0, blb_env_int(
                                "BLB_NEXT_BLOCK1_CKKS2MPC_OUTPUT_SCALE",
                                s)));
        }
    }
    if (next_block1_output_scale != s) {
        cout << "[BLB next Block1 CKKS2MPC] output scale override "
             << s << " -> " << next_block1_output_scale
             << " for final x/sigma handoff" << endl;
        s = next_block1_output_scale;
    }
    const char *old_next_block1_ckks2mpc_cap_env =
        std::getenv("BLB_CKKS2MPC_MAX_DATA_SCALE");
    const std::string old_next_block1_ckks2mpc_cap =
        old_next_block1_ckks2mpc_cap_env
            ? std::string(old_next_block1_ckks2mpc_cap_env)
            : std::string();
    const char *old_next_block1_ckks2mpc_threads_env =
        std::getenv("BLB_CONVERSION_THREADS");
    const std::string old_next_block1_ckks2mpc_threads =
        old_next_block1_ckks2mpc_threads_env
            ? std::string(old_next_block1_ckks2mpc_threads_env)
            : std::string();
    const char *old_next_block1_ckks2mpc_local_threads_env =
        std::getenv("BLB_LOCAL_THREADS");
    const std::string old_next_block1_ckks2mpc_local_threads =
        old_next_block1_ckks2mpc_local_threads_env
            ? std::string(old_next_block1_ckks2mpc_local_threads_env)
            : std::string();
    const char *old_next_block1_ckks2mpc_decode_env =
        std::getenv("BLB_CKKS2MPC_DECODE");
    const std::string old_next_block1_ckks2mpc_decode =
        old_next_block1_ckks2mpc_decode_env
            ? std::string(old_next_block1_ckks2mpc_decode_env)
            : std::string();
    const char *old_next_block1_unsigned_fft_env =
        std::getenv("BLB_INT_FFT_UNSIGNED_SHARES");
    const std::string old_next_block1_unsigned_fft =
        old_next_block1_unsigned_fft_env
            ? std::string(old_next_block1_unsigned_fft_env)
            : std::string();
    const char *old_next_block1_stage3_direct64_env =
        std::getenv("BLB_CKKS2MPC_STAGE3_DIRECT64");
    const std::string old_next_block1_stage3_direct64 =
        old_next_block1_stage3_direct64_env
            ? std::string(old_next_block1_stage3_direct64_env)
            : std::string();
    const char *old_next_block1_ckks2mpc_call_name_env =
        std::getenv("BLB_CKKS2MPC_CALL_NAME");
    const std::string old_next_block1_ckks2mpc_call_name =
        old_next_block1_ckks2mpc_call_name_env
            ? std::string(old_next_block1_ckks2mpc_call_name_env)
            : std::string();
    auto restore_next_block1_ckks2mpc_env = [&]() {
        if (old_next_block1_ckks2mpc_cap_env) {
            setenv("BLB_CKKS2MPC_MAX_DATA_SCALE",
                   old_next_block1_ckks2mpc_cap.c_str(), 1);
        } else {
            unsetenv("BLB_CKKS2MPC_MAX_DATA_SCALE");
        }
        if (old_next_block1_ckks2mpc_threads_env) {
            setenv("BLB_CONVERSION_THREADS",
                   old_next_block1_ckks2mpc_threads.c_str(), 1);
        } else {
            unsetenv("BLB_CONVERSION_THREADS");
        }
        if (old_next_block1_ckks2mpc_local_threads_env) {
            setenv("BLB_LOCAL_THREADS",
                   old_next_block1_ckks2mpc_local_threads.c_str(), 1);
        } else {
            unsetenv("BLB_LOCAL_THREADS");
        }
        if (old_next_block1_ckks2mpc_decode_env) {
            setenv("BLB_CKKS2MPC_DECODE",
                   old_next_block1_ckks2mpc_decode.c_str(), 1);
        } else {
            unsetenv("BLB_CKKS2MPC_DECODE");
        }
        if (old_next_block1_unsigned_fft_env) {
            setenv("BLB_INT_FFT_UNSIGNED_SHARES",
                   old_next_block1_unsigned_fft.c_str(), 1);
        } else {
            unsetenv("BLB_INT_FFT_UNSIGNED_SHARES");
        }
        if (old_next_block1_stage3_direct64_env) {
            setenv("BLB_CKKS2MPC_STAGE3_DIRECT64",
                   old_next_block1_stage3_direct64.c_str(), 1);
        } else {
            unsetenv("BLB_CKKS2MPC_STAGE3_DIRECT64");
        }
        if (old_next_block1_ckks2mpc_call_name_env) {
            setenv("BLB_CKKS2MPC_CALL_NAME",
                   old_next_block1_ckks2mpc_call_name.c_str(), 1);
        } else {
            unsetenv("BLB_CKKS2MPC_CALL_NAME");
        }
    };
    const char *next_block1_cap =
        std::getenv("BLB_NEXT_BLOCK1_CKKS2MPC_MAX_DATA_SCALE");
    if (next_block1_cap && next_block1_cap[0]) {
        setenv("BLB_CKKS2MPC_MAX_DATA_SCALE", next_block1_cap, 1);
        cout << "[BLB next Block1 CKKS2MPC] max data scale cap="
             << next_block1_cap << " for final x/sigma handoff"
             << endl;
    } else if (blb_env_int(
                   "BLB_NEXT_BLOCK1_CKKS2MPC_AUTO_FFT_SCALE_CAP", 0) != 0 &&
               s > he->fft_scale) {
        // ckks_decode_int uses HE_CKKS::fft_scale for its integer twiddles.
        // Keep this final handoff's C4 data scale aligned with that FFT
        // scale, then locally lift the returned MPC shares back to s_out.
        const std::string fft_cap = std::to_string(he->fft_scale);
        setenv("BLB_CKKS2MPC_MAX_DATA_SCALE", fft_cap.c_str(), 1);
        cout << "[BLB next Block1 CKKS2MPC] auto FFT-scale cap="
             << he->fft_scale
             << " for final x/sigma handoff"
             << " (s_out=" << s << ")" << endl;
    } else if (blb_env_int("BLB_NEXT_BLOCK1_CKKS2MPC_AUTO_SAFE_CAP", 0) != 0) {
        // Opt-in fallback only.  The all4 fused step8 handoff must preserve
        // s=43; capping to a lower data scale hid wraps in some runs but made
        // the x/sigma shares sparse and broke end-to-end correlation.
        const int safe_cap =
            blb_env_int("BLB_NEXT_BLOCK1_CKKS2MPC_SAFE_DATA_SCALE",
                        std::min(s, he->fft_scale + 11));
        if (safe_cap > 0) {
            const std::string safe_cap_str = std::to_string(safe_cap);
            setenv("BLB_CKKS2MPC_MAX_DATA_SCALE", safe_cap_str.c_str(), 1);
            cout << "[BLB next Block1 CKKS2MPC] auto max data scale cap="
                 << safe_cap
                 << " for final x/sigma handoff"
                 << " (he_fft=" << he->fft_scale
                 << ", s_out=" << s << ")" << endl;
        }
    }
    if (const char *next_block1_threads =
            std::getenv("BLB_NEXT_BLOCK1_CKKS2MPC_THREADS")) {
        if (next_block1_threads[0]) {
            setenv("BLB_CONVERSION_THREADS", next_block1_threads, 1);
            cout << "[BLB next Block1 CKKS2MPC] conversion threads="
                 << next_block1_threads << " for final x/sigma handoff"
                 << endl;
        }
    }
    const char *next_block1_local_threads =
        std::getenv("BLB_NEXT_BLOCK1_CKKS2MPC_LOCAL_THREADS");
    if (next_block1_local_threads && next_block1_local_threads[0]) {
        setenv("BLB_LOCAL_THREADS", next_block1_local_threads, 1);
        cout << "[BLB next Block1 CKKS2MPC] local decode threads="
             << next_block1_local_threads
             << " for final x/sigma handoff" << endl;
    } else if (blb_env_int("BLB_NEXT_BLOCK1_CKKS2MPC_AUTO_LOCAL_SERIAL", 0) != 0) {
        setenv("BLB_LOCAL_THREADS", "1", 1);
        cout << "[BLB next Block1 CKKS2MPC] auto local decode threads=1"
             << " for final x/sigma handoff" << endl;
    }
    const char *next_block1_decode =
        std::getenv("BLB_NEXT_BLOCK1_CKKS2MPC_DECODE");
    if (next_block1_decode && next_block1_decode[0]) {
        setenv("BLB_CKKS2MPC_DECODE", next_block1_decode, 1);
        cout << "[BLB next Block1 CKKS2MPC] decode="
             << next_block1_decode << " for final x/sigma handoff" << endl;
    } else if (blb_env_int("BLB_NEXT_BLOCK1_CKKS2MPC_AUTO_LONG_DOUBLE_DECODE",
                           0) != 0) {
        setenv("BLB_CKKS2MPC_DECODE", "long_double", 1);
        cout << "[BLB next Block1 CKKS2MPC] auto decode=long_double"
             << " for final x/sigma handoff" << endl;
    }
    const char *next_block1_unsigned_fft =
        std::getenv("BLB_NEXT_BLOCK1_CKKS2MPC_UNSIGNED_FFT");
    if (next_block1_unsigned_fft && next_block1_unsigned_fft[0]) {
        setenv("BLB_INT_FFT_UNSIGNED_SHARES", next_block1_unsigned_fft, 1);
        cout << "[BLB next Block1 CKKS2MPC] unsigned FFT shares="
             << next_block1_unsigned_fft
             << " for final x/sigma handoff" << endl;
    } else if (blb_env_int("BLB_NEXT_BLOCK1_CKKS2MPC_AUTO_UNSIGNED_FFT",
                           0) != 0) {
        setenv("BLB_INT_FFT_UNSIGNED_SHARES", "1", 1);
        cout << "[BLB next Block1 CKKS2MPC] auto unsigned FFT shares=1"
             << " for final x/sigma handoff" << endl;
    }
    const char *next_block1_stage3_direct64 =
        std::getenv("BLB_NEXT_BLOCK1_CKKS2MPC_STAGE3_DIRECT64");
    if (next_block1_stage3_direct64 && next_block1_stage3_direct64[0]) {
        setenv("BLB_CKKS2MPC_STAGE3_DIRECT64",
               next_block1_stage3_direct64, 1);
        cout << "[BLB next Block1 CKKS2MPC] stage3_direct64="
             << next_block1_stage3_direct64
             << " for final x/sigma handoff" << endl;
    } else if (blb_env_int("BLB_NEXT_BLOCK1_CKKS2MPC_AUTO_STAGE3_DIRECT64",
                           0) != 0) {
        setenv("BLB_CKKS2MPC_STAGE3_DIRECT64", "1", 1);
        cout << "[BLB next Block1 CKKS2MPC] auto stage3_direct64=1"
             << " for final x/sigma handoff" << endl;
    }
    if (next_block1_direct_decode) {
        vec_x_avg.swap(direct_vec_x_avg);
    } else if (no_half_pack) {
        std::string call_name =
            "L" + std::to_string(layer_id) + "_step8_x_flat_avg";
        setenv("BLB_CKKS2MPC_CALL_NAME", call_name.c_str(), 1);
        vec_x_avg = ckks_to_mpc(x_avg_pts, poly_modulus_degree,
                                he->get_Q(x_avg_pts[0]),
                                bitwidth, s, he, false);
    } else {
        std::string call_name =
            "L" + std::to_string(layer_id) + "_step8_x_flat_avg_half";
        setenv("BLB_CKKS2MPC_CALL_NAME", call_name.c_str(), 1);
        vec_x_avg = ckks_to_mpc(x_avg_pts_half, poly_modulus_degree,
                                he->get_Q(x_avg_pts_half[0]),
                                bitwidth, s, he, true);
    }
    if (!block5_sigma_from_mpc && next_block1_direct_decode) {
        vec_sigma.swap(direct_vec_sigma);
    } else if (!block5_sigma_from_mpc) {
        std::string call_name =
            "L" + std::to_string(layer_id) + "_step8_sigma_flat";
        setenv("BLB_CKKS2MPC_CALL_NAME", call_name.c_str(), 1);
        vec_sigma = ckks_to_mpc(sigma_pts, poly_modulus_degree,
                                he->get_Q(sigma_pts[0]), bitwidth, s, he);
    }
    restore_next_block1_ckks2mpc_env();
    const int next_block1_pre_scale_down_bits =
        std::max(0, blb_env_int(
                        "BLB_NEXT_BLOCK1_CKKS2MPC_PRE_SCALE_DOWN_BITS", 0));
    if (next_block1_pre_scale_down_bits > 0) {
        const uint64_t mask =
            (bitwidth >= 64) ? ~uint64_t{0}
                             : ((uint64_t{1} << bitwidth) - 1ULL);
        const uint64_t factor =
            (next_block1_pre_scale_down_bits >= 64)
                ? 0ULL
                : (uint64_t{1} << next_block1_pre_scale_down_bits);
        auto scale_back = [&](vector<vector<HE_CKKS::scalar_t>> &values,
                              const char *tag) {
            for (auto &row : values) {
                for (auto &v : row) {
                    v = (uint64_t)(((__uint128_t)v * factor) & mask);
                }
            }
            cout << "[BLB next Block1 CKKS2MPC pre-scale] restored "
                 << tag << " *2^" << next_block1_pre_scale_down_bits
                 << " in Z_2^" << bitwidth << endl;
        };
        scale_back(vec_x_avg, "x_flat_avg");
        if (!block5_sigma_from_mpc) {
            scale_back(vec_sigma, "sigma_flat");
        }
    }
    this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    blb_block1_mark("ckks_to_mpc_block1_outputs");
    cout << "vec_sigma.size():" << vec_sigma.size()
         << (block5_sigma_from_mpc
                 ? " (sigma recomputed in MPC)"
                 : ", should be 1")
         << endl;
    this->conversion_comm += this->get_comm();
    this->conversion_round += this->get_round();
    // cout << "mpc_to_ckks comm:" << this->get_comm() << endl;
    // cout << "mpc_to_ckks round:" << this->get_round() << endl;
    cout << "bitwidth,s:" << bitwidth << "," << s << endl;
    FixArray x_flat_avg, sigma_flat;
    FPMath *fpmath = nonlinear.fpmath[0];
    x_flat_avg = fpmath->fix->input(party, num_cts_ln*slot, true, bitwidth, s);
    sigma_flat = fpmath->fix->input(party, data.image_size, true, bitwidth, s);
    for(int i=0;i<vec_x_avg.size();i++){
        for(int j=0;j<vec_x_avg[i].size();j++){
            x_flat_avg.data[i*vec_x_avg[i].size()+j] = vec_x_avg[i][j];
        }
    }
    if (!block5_sigma_from_mpc) {
        for(int j=0;j<data.image_size;j++){
            sigma_flat.data[j] = vec_sigma[0][j];
        }
    }
    x_flat_avg.ell = bitwidth;
    x_flat_avg.s = s;
    sigma_flat.ell = bitwidth;
    sigma_flat.s = s;
    if (block5_sigma_from_mpc) {
        const int L = data.image_size;
        const int hidden_dim = COMMON_DIM;
        const int blocks_per_ct = slot / L;
        const int sigma_mpc_ell =
            blb_env_int("BLB_BLOCK5_SIGMA_MPC_ELL", 40);
        const int inv_d_scale =
            blb_env_int("BLB_BLOCK5_SIGMA_INV_SCALE", 23);
        cout << "[BLB next Block1 sigma] recomputing variance from MPC "
             << "x_flat_avg with secure mul: ell=" << sigma_mpc_ell
             << " s=" << s << " invD_scale=2^" << inv_d_scale
             << " blocks_per_ct=" << blocks_per_ct << endl;

        FixArray x_sigma = fpmath->fix->extend(x_flat_avg, sigma_mpc_ell);
        x_sigma.signed_ = true;
        BoolArray msb_x = fpmath->fix->MSB(x_sigma);
        FixArray sq = fpmath->fix->mul(
            x_sigma, x_sigma, sigma_mpc_ell + s,
            msb_x.data, msb_x.data);
        sq = fpmath->fix->truncate_reduce(sq, s);
        sq.signed_ = true;
        sq.s = s;
        if (sq.ell != sigma_mpc_ell) {
            sq = fpmath->fix->reduce(sq, sigma_mpc_ell);
            sq.s = s;
            sq.signed_ = true;
        }

        FixArray sum_sq(party, L, true, sigma_mpc_ell, s);
        const uint64_t sum_mask =
            (sigma_mpc_ell >= 64)
                ? ~0ULL
                : ((1ULL << sigma_mpc_ell) - 1ULL);
        std::fill(sum_sq.data, sum_sq.data + L, 0ULL);
        for (int ct = 0; ct < num_cts_ln; ++ct) {
            const int base_feature = ct * blocks_per_ct;
            if (base_feature >= hidden_dim) continue;
            const int feature_count =
                std::min(blocks_per_ct, hidden_dim - base_feature);
            for (int b = 0; b < feature_count; ++b) {
                const int slot_base = ct * slot + b * L;
                for (int row = 0; row < L; ++row) {
                    sum_sq.data[row] =
                        (sum_sq.data[row]
                         + (sq.data[slot_base + row] & sum_mask))
                        & sum_mask;
                }
            }
        }

        FixArray inv_d = fpmath->fix->input(
            sci::PUBLIC, L,
            (uint64_t)std::llround(
                std::ldexp(1.0, inv_d_scale) / (double)hidden_dim),
            true, sigma_mpc_ell, inv_d_scale);
        BoolArray msb_sum = fpmath->fix->MSB(sum_sq);
        BoolArray all_0 =
            fpmath->bool_op->input(sci::ALICE, L, uint8_t(0));
        FixArray avg = fpmath->fix->mul(
            sum_sq, inv_d, sigma_mpc_ell + inv_d_scale,
            msb_sum.data, all_0.data);
        avg = fpmath->fix->truncate_reduce(avg, inv_d_scale);
        avg.signed_ = true;
        avg.s = s;
        if (avg.ell != bitwidth) {
            avg = fpmath->fix->reduce(avg, bitwidth);
            avg.s = s;
            avg.signed_ = true;
        }
        sigma_flat = avg;
        debug_reveal_stats(
            x_flat_avg,
            "L" + std::to_string(layer_id)
                + " step8 OUT x_flat_avg centered", 0, 8);
        debug_reveal_stats(
            sigma_flat,
            "L" + std::to_string(layer_id)
                + " step8 OUT sigma_flat MPC recomputed", 0, 8);
        blb_block1_mark("mpc_recompute_next_block1_sigma");
    }
    if (!block5_sigma_from_mpc) {
        debug_reveal_stats(
            sigma_flat,
            "L" + std::to_string(layer_id)
                + " step8 OUT sigma_flat HE variance", 0, 8);
    }
    map<char*,FixArray> result;
    blb_map_set(result, k_x_flat_avg, x_flat_avg);
    blb_map_set(result, k_sigma_flat, sigma_flat);
    return result;
}
