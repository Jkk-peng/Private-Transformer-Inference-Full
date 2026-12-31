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
#include <algorithm>
#include <fstream>
#include <iostream>
#include <thread>
#include <cmath>
#include <cctype>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <regex>
#include <stdexcept>
#include <tuple>
#include <vector>
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "ckks_bert.h"

using namespace sci;
using namespace std;
using namespace seal;

#define MAX_THREADS 1
// #define SCI_HE
#define CKKS_PERF

// File-scope keys for the FixArray maps used across BLB transformer
// stages. The original codebase types the maps as ``map<char*, FixArray>``;
// these stable string-literal pointers let helpers in this file refer to
// the same key without redeclaring it locally each time.
namespace {
char* k_x_flat_avg = const_cast<char*>("x_flat_avg");
char* k_sigma_flat = const_cast<char*>("sigma_flat");
char* k_ffn_residual = const_cast<char*>("ffn_residual");
char* k_w = const_cast<char*>("w");
char* k_b = const_cast<char*>("b");
char* k_x_array = const_cast<char*>("x_array");
char* k_gelu_poly_flat = const_cast<char*>("gelu_poly_flat");
char* k_gelu_poly_neg_flat = const_cast<char*>("gelu_poly_neg_flat");

static inline bool blb_map_key_eq(const char* lhs, const char* rhs) {
    if (lhs == rhs) return true;
    if (lhs == nullptr || rhs == nullptr) return false;
    return std::strcmp(lhs, rhs) == 0;
}

static inline bool blb_map_has(const std::map<char*, FixArray>& m,
                               const char* key) {
    for (const auto& kv : m) {
        if (blb_map_key_eq(kv.first, key)) return true;
    }
    return false;
}

static inline FixArray* blb_map_get_ptr(std::map<char*, FixArray>& m,
                                        const char* key) {
    for (auto& kv : m) {
        if (blb_map_key_eq(kv.first, key)) return &kv.second;
    }
    return nullptr;
}

static inline const FixArray* blb_map_get_ptr(
    const std::map<char*, FixArray>& m, const char* key) {
    for (const auto& kv : m) {
        if (blb_map_key_eq(kv.first, key)) return &kv.second;
    }
    return nullptr;
}

static inline FixArray& blb_map_get(std::map<char*, FixArray>& m,
                                    const char* key) {
    if (FixArray* v = blb_map_get_ptr(m, key)) return *v;
    throw std::out_of_range(std::string("missing FixArray key: ") + key);
}

static inline const FixArray& blb_map_get(
    const std::map<char*, FixArray>& m, const char* key) {
    if (const FixArray* v = blb_map_get_ptr(m, key)) return *v;
    throw std::out_of_range(std::string("missing FixArray key: ") + key);
}

static inline void blb_map_set(std::map<char*, FixArray>& m, char* key,
                               const FixArray& value) {
    bool written = false;
    for (auto it = m.begin(); it != m.end();) {
        if (!blb_map_key_eq(it->first, key)) {
            ++it;
            continue;
        }
        if (!written) {
            it->second = value;
            written = true;
            ++it;
        } else {
            it = m.erase(it);
        }
    }
    if (!written) m[key] = value;
}

uint64_t blb_mask_for_ell(int ell) {
    return (ell >= 64) ? ~0ULL : ((1ULL << ell) - 1ULL);
}

constexpr int kBlbNonlinearMaxThreads = 64;

enum class BlbCkks2MpcDecodeMode {
    kInt,
    kDouble,
    kLongDouble,
};

std::string blb_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

BlbCkks2MpcDecodeMode blb_ckks2mpc_decode_mode() {
    if (const char* mode_env = std::getenv("BLB_CKKS2MPC_DECODE")) {
        const std::string mode = blb_lower_ascii(mode_env);
        if (mode == "int" || mode == "integer" || mode == "int_fft" ||
            mode == "integer_fft") {
            return BlbCkks2MpcDecodeMode::kInt;
        }
        if (mode == "double" || mode == "float" || mode == "legacy") {
            return BlbCkks2MpcDecodeMode::kDouble;
        }
        if (mode == "long_double" || mode == "longdouble" ||
            mode == "ldouble") {
            return BlbCkks2MpcDecodeMode::kLongDouble;
        }
    }
    const char* use_int_fft_env = std::getenv("BLB_USE_INT_FFT");
    return ((use_int_fft_env == nullptr) ||
            (std::string(use_int_fft_env) != "0"))
        ? BlbCkks2MpcDecodeMode::kInt
        : BlbCkks2MpcDecodeMode::kDouble;
}

vector<HE_CKKS::scalar_t> blb_ckks_decode_by_mode(
    HE_CKKS* he,
    const vector<HE_CKKS::complex_t>& x,
    int degree,
    int l_FFT,
    bool half,
    BlbCkks2MpcDecodeMode mode) {
    switch (mode) {
        case BlbCkks2MpcDecodeMode::kDouble:
            return he->ckks_decode(x, degree, half);
        case BlbCkks2MpcDecodeMode::kLongDouble:
            return he->ckks_decode_long_double(x, degree, half);
        case BlbCkks2MpcDecodeMode::kInt:
        default:
            return he->ckks_decode_int(x, degree, l_FFT, half);
    }
}

int blb_thread_count_from_env(const char *primary,
                              const char *secondary,
                              int fallback,
                              size_t work_items) {
    int requested = fallback;
    if (primary && std::getenv(primary)) {
        requested = blb_env_int(primary, fallback);
    } else if (secondary && std::getenv(secondary)) {
        requested = blb_env_int(secondary, fallback);
    }
    if (requested < 1) requested = 1;
    if (requested > kBlbNonlinearMaxThreads)
        requested = kBlbNonlinearMaxThreads;
    if (work_items > 0 && requested > (int)work_items)
        requested = (int)work_items;
    return requested;
}

int blb_mpc_threads_for(size_t work_items) {
    return blb_thread_count_from_env(
        "BLB_CONVERSION_THREADS", "BLB_MPC_THREADS", 1, work_items);
}

int blb_local_threads_for(size_t work_items) {
    return blb_thread_count_from_env(
        "BLB_LOCAL_THREADS", "BLB_HE_LOCAL_THREADS",
        kBlbNonlinearMaxThreads, work_items);
}

int blb_omp_max_threads_basic() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

double blb_env_double_basic(const char *name, double fallback) {
    const char *env = std::getenv(name);
    if (!env || !env[0]) return fallback;
    char *end = nullptr;
    double value = std::strtod(env, &end);
    if (end == env) return fallback;
    return value;
}

int blb_ckks2mpc_data_scale(int he_fft_scale, int s_out) {
    // Standard C4 handoff: convert CKKS coefficients into the FFT working
    // scale first, run the local integer FFT at that middle scale, and only
    // then switch precision/width in the MPC domain.
    int data_scale = he_fft_scale;
    if (const char* forced = std::getenv("BLB_CKKS2MPC_DATA_SCALE")) {
        if (forced[0]) data_scale = blb_env_int("BLB_CKKS2MPC_DATA_SCALE",
                                                he_fft_scale);
    } else if (blb_env_int("BLB_CKKS2MPC_DATA_SCALE_MAX_WITH_OUTPUT", 0) != 0) {
        // Legacy diagnostic path used during V4 wrap triage.  Keep it opt-in
        // so old probes can be reproduced, but never use it as the default.
        data_scale = std::max(he_fft_scale, s_out);
    }
    const int cap = blb_env_int("BLB_CKKS2MPC_MAX_DATA_SCALE", 0);
    if (cap > 0 && data_scale > cap) data_scale = cap;
    return std::max(0, data_scale);
}

int blb_he_core_threads_for_basic(const char *primary, size_t work_items) {
    int fallback = blb_omp_max_threads_basic();
    if (fallback < 1) fallback = 1;
    int requested = fallback;
    if (primary && std::getenv(primary)) {
        requested = blb_env_int(primary, fallback);
    } else if (std::getenv("BLB_HE_CORE_THREADS")) {
        requested = blb_env_int("BLB_HE_CORE_THREADS", fallback);
    } else if (std::getenv("BLB_LOCAL_THREADS")) {
        requested = blb_env_int("BLB_LOCAL_THREADS", fallback);
    }
    const int cap = blb_env_int("BLB_HE_CORE_MAX_THREADS",
                                kBlbNonlinearMaxThreads);
    if (requested < 1) requested = 1;
    if (cap > 0 && requested > cap) requested = cap;
    if (work_items > 0 && requested > (int)work_items)
        requested = (int)work_items;
    return requested;
}

int blb_he_core_final_chunks_for_basic(const char *primary,
                                       const char *generic,
                                       size_t output_count,
                                       size_t units_per_output) {
    if (units_per_output <= 1) return 1;
    size_t outputs = output_count > 0 ? output_count : 1;
    int cap = blb_env_int("BLB_HE_CORE_MAX_THREADS",
                          blb_omp_max_threads_basic());
    if (cap < 1) cap = blb_omp_max_threads_basic();
    int chunks = (cap + (int)outputs - 1) / (int)outputs;
    if (chunks < 1) chunks = 1;
    if (chunks > (int)units_per_output) chunks = (int)units_per_output;

    if (primary && std::getenv(primary)) {
        chunks = blb_env_int(primary, chunks);
    } else if (generic && std::getenv(generic)) {
        chunks = blb_env_int(generic, chunks);
    } else if (std::getenv("BLB_COL_BSGS_FINAL_CHUNKS")) {
        chunks = blb_env_int("BLB_COL_BSGS_FINAL_CHUNKS", chunks);
    }
    if (chunks < 1) chunks = 1;
    if (chunks > (int)units_per_output) chunks = (int)units_per_output;
    return chunks;
}

struct BlbGeluCoeffConfig {
    std::vector<double> positive;
    std::vector<double> negative;
};

struct BlbGeluScalePlan {
    bool exact_graph = false;
    int mpc_to_ckks_scale = 31;
    int ln_product_scale = 62;
    int ln_square_out_scale = 31;
    int gamma_scale = 20;
    int gamma_out_scale = 51;
    int ffn1_weight_scale = 22;
    int ffn1_out_scale = 31;
    int gelu_input_scale = 31;
    int gelu_power_scale = 31;
    int gelu_lift_scale = 31;
    int gelu_coeff_scale = 20;
    int gelu_term_scale = 82;
    int gelu_out_scale = 31;
};

void blb_apply_block5_fused_scale_plan(BlbGeluScalePlan &p) {
    p.exact_graph = false;
    p.mpc_to_ckks_scale = 33;
    p.ln_product_scale = 66;
    p.ln_square_out_scale = 66;
    p.gamma_scale = 21;
    p.gamma_out_scale = 87;
    p.ffn1_weight_scale = 22;
    p.ffn1_out_scale = 49;
    p.gelu_input_scale = 49;
    p.gelu_power_scale = 39;
    p.gelu_lift_scale = 39;
    p.gelu_coeff_scale = 25;
    p.gelu_term_scale = 103;
    p.gelu_out_scale = 43;
}

struct BlbGeluApproxConfig {
    bool loaded = false;
    std::string path;
    std::string dataset = "mrpc";
    std::string stage = "stage1";
    std::vector<int> schedule;
    std::map<int, BlbGeluCoeffConfig> coeffs;
    std::map<int, BlbGeluScalePlan> scale_plans;
};

std::string blb_read_text_file(const std::string &path) {
    std::ifstream in(path);
    if (!in.good()) return "";
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool blb_match_bracket(const std::string &text, size_t open_pos,
                       char open_ch, char close_ch, size_t &close_pos) {
    if (open_pos >= text.size() || text[open_pos] != open_ch) return false;
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (size_t i = open_pos; i < text.size(); i++) {
        const char c = text[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == open_ch) {
            depth++;
        } else if (c == close_ch) {
            depth--;
            if (depth == 0) {
                close_pos = i;
                return true;
            }
        }
    }
    return false;
}

std::string blb_extract_json_block(const std::string &text,
                                   const std::string &key,
                                   char open_ch, char close_ch) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = text.find(needle);
    if (pos == std::string::npos) return "";
    size_t colon = text.find(':', pos + needle.size());
    if (colon == std::string::npos) return "";
    size_t open_pos = text.find(open_ch, colon + 1);
    if (open_pos == std::string::npos) return "";
    size_t close_pos = std::string::npos;
    if (!blb_match_bracket(text, open_pos, open_ch, close_ch, close_pos))
        return "";
    return text.substr(open_pos, close_pos - open_pos + 1);
}

std::vector<double> blb_parse_json_numbers(const std::string &array_text) {
    std::vector<double> values;
    static const std::regex number_re(
        R"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)");
    auto begin = std::sregex_iterator(array_text.begin(), array_text.end(),
                                      number_re);
    auto end = std::sregex_iterator();
    for (auto it = begin; it != end; ++it) {
        values.push_back(std::strtod(it->str().c_str(), nullptr));
    }
    return values;
}

std::vector<int> blb_parse_json_ints(const std::string &array_text) {
    std::vector<double> nums = blb_parse_json_numbers(array_text);
    std::vector<int> values;
    values.reserve(nums.size());
    for (double v : nums) values.push_back((int)std::llround(v));
    return values;
}

bool blb_json_int_value(const std::string &obj, const std::string &key,
                        int &out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    size_t colon = obj.find(':', pos + needle.size());
    if (colon == std::string::npos) return false;
    static const std::regex int_re(R"([-+]?\d+)");
    std::smatch m;
    std::string tail = obj.substr(colon + 1);
    if (!std::regex_search(tail, m, int_re)) return false;
    out = std::atoi(m.str().c_str());
    return true;
}

bool blb_json_bool_value(const std::string &obj, const std::string &key,
                         bool &out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    size_t colon = obj.find(':', pos + needle.size());
    if (colon == std::string::npos) return false;
    size_t vpos = obj.find_first_not_of(" \t\r\n", colon + 1);
    if (vpos == std::string::npos) return false;
    if (obj.compare(vpos, 4, "true") == 0) {
        out = true;
        return true;
    }
    if (obj.compare(vpos, 5, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

void blb_apply_scale_plan_overrides(BlbGeluScalePlan &p,
                                    const std::string &obj) {
    blb_json_bool_value(obj, "exact_graph", p.exact_graph);
    blb_json_int_value(obj, "mpc_to_ckks_scale", p.mpc_to_ckks_scale);
    blb_json_int_value(obj, "ln_product_scale", p.ln_product_scale);
    blb_json_int_value(obj, "ln_square_out_scale", p.ln_square_out_scale);
    blb_json_int_value(obj, "gamma_scale", p.gamma_scale);
    blb_json_int_value(obj, "gamma_out_scale", p.gamma_out_scale);
    blb_json_int_value(obj, "ffn1_weight_scale", p.ffn1_weight_scale);
    blb_json_int_value(obj, "ffn1_out_scale", p.ffn1_out_scale);
    blb_json_int_value(obj, "gelu_input_scale", p.gelu_input_scale);
    blb_json_int_value(obj, "gelu_power_scale", p.gelu_power_scale);
    blb_json_int_value(obj, "gelu_lift_scale", p.gelu_lift_scale);
    blb_json_int_value(obj, "gelu_coeff_scale", p.gelu_coeff_scale);
    blb_json_int_value(obj, "gelu_term_scale", p.gelu_term_scale);
    blb_json_int_value(obj, "gelu_out_scale", p.gelu_out_scale);
}

BlbGeluApproxConfig blb_default_gelu_config() {
    BlbGeluApproxConfig cfg;
    cfg.schedule.assign(12, 4);
    cfg.coeffs[0] = {{-0.20266642, 1.07484643},
                     {-0.20266642, -0.07484643}};
    cfg.coeffs[1] = cfg.coeffs[0];
    cfg.coeffs[2] = {{-0.12136484, 0.94386247, 0.04261206},
                     {-0.12136484, 0.05613753, 0.04261206}};
    cfg.coeffs[3] = {{-0.01524885, 0.57426473, 0.35500657, -0.07415983},
                     {-0.01524885, 0.42573527, 0.35500657, 0.07415983}};
    cfg.coeffs[4] = {{0.00746413, 0.42912546, 0.58960402, -0.20949432,
                      0.02540485},
                     {0.00746413, 0.57087454, 0.58960402, 0.20949432,
                      0.02540485}};
    BlbGeluScalePlan p1;
    p1.exact_graph = true;
    p1.mpc_to_ckks_scale = 30;
    p1.ln_product_scale = 60;
    p1.gamma_scale = 20;
    p1.gamma_out_scale = 30;
    p1.ffn1_weight_scale = 22;
    p1.ffn1_out_scale = 52;
    p1.gelu_input_scale = 52;
    p1.gelu_coeff_scale = 20;
    p1.gelu_out_scale = 30;
    cfg.scale_plans[1] = p1;
    BlbGeluScalePlan p4;
    cfg.scale_plans[4] = p4;
    return cfg;
}

void blb_load_gelu_config_once(BlbGeluApproxConfig &cfg) {
    cfg = blb_default_gelu_config();
    const char *dataset_env = std::getenv("BLB_APPROX_DATASET");
    if (!dataset_env || !dataset_env[0]) dataset_env = std::getenv("BLB_DATASET");
    if (dataset_env && dataset_env[0]) cfg.dataset = dataset_env;
    const char *stage_env = std::getenv("BLB_APPROX_STAGE");
    if (stage_env && stage_env[0]) cfg.stage = stage_env;

    std::vector<std::string> candidates;
    const char *path_env = std::getenv("BLB_GELU_APPROX_CONFIG");
    if (!path_env || !path_env[0]) path_env = std::getenv("BLB_APPROX_CONFIG");
    if (path_env && path_env[0]) candidates.push_back(path_env);
    candidates.push_back("configs/approx_per_dataset.json");
    candidates.push_back("tests/bert_large_bolt/configs/approx_per_dataset.json");
    candidates.push_back(
        "/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/"
        "bert_large_bolt/configs/approx_per_dataset.json");

    std::string json;
    for (const auto &path : candidates) {
        json = blb_read_text_file(path);
        if (!json.empty()) {
            cfg.path = path;
            cfg.loaded = true;
            break;
        }
    }
    if (!cfg.loaded) {
        cout << "[BLB GELU APPROX] config file not found; using degree-4 "
             << "fallback schedule" << endl;
        return;
    }

    std::string dataset_obj =
        blb_extract_json_block(json, cfg.dataset, '{', '}');
    std::string stage_obj =
        dataset_obj.empty() ? "" :
        blb_extract_json_block(dataset_obj, cfg.stage, '{', '}');
    std::string gelu_arr =
        stage_obj.empty() ? "" :
        blb_extract_json_block(stage_obj, "gelu", '[', ']');
    if (!gelu_arr.empty()) cfg.schedule = blb_parse_json_ints(gelu_arr);

    std::string coeff_obj =
        blb_extract_json_block(json, "gelu_coefficients", '{', '}');
    if (!coeff_obj.empty()) {
        for (int degree = 0; degree <= 4; degree++) {
            std::string d_obj =
                blb_extract_json_block(coeff_obj, std::to_string(degree),
                                       '{', '}');
            if (d_obj.empty()) continue;
            std::string pos =
                blb_extract_json_block(d_obj, "positive", '[', ']');
            std::string neg =
                blb_extract_json_block(d_obj, "negative", '[', ']');
            if (!pos.empty()) cfg.coeffs[degree].positive =
                blb_parse_json_numbers(pos);
            if (!neg.empty()) cfg.coeffs[degree].negative =
                blb_parse_json_numbers(neg);
        }
    }

    std::string plans_obj =
        blb_extract_json_block(json, "gelu_scale_plans", '{', '}');
    if (!plans_obj.empty()) {
        for (int degree = 0; degree <= 4; degree++) {
            std::string d_obj =
                blb_extract_json_block(plans_obj, std::to_string(degree),
                                       '{', '}');
            if (d_obj.empty()) continue;
            BlbGeluScalePlan p =
                cfg.scale_plans.count(degree) ? cfg.scale_plans[degree]
                                              : BlbGeluScalePlan();
            blb_apply_scale_plan_overrides(p, d_obj);
            cfg.scale_plans[degree] = p;
        }
    }

    cout << "[BLB GELU APPROX] config=" << cfg.path
         << " dataset=" << cfg.dataset
         << " stage=" << cfg.stage
         << " gelu_schedule=";
    for (size_t i = 0; i < cfg.schedule.size(); i++) {
        cout << (i ? "," : "") << cfg.schedule[i];
    }
    cout << endl;
}

const BlbGeluApproxConfig& blb_gelu_config() {
    static BlbGeluApproxConfig cfg;
    static std::once_flag once;
    std::call_once(once, [&] { blb_load_gelu_config_once(cfg); });
    return cfg;
}

int blb_gelu_degree_for_layer(int layer_id) {
    const char *force_env = std::getenv("BLB_GELU_DEGREE");
    if (force_env && force_env[0]) {
        int forced = std::atoi(force_env);
        if (forced >= 0 && forced <= 4) return forced;
    }
    const auto &cfg = blb_gelu_config();
    if (layer_id >= 0 && layer_id < (int)cfg.schedule.size()) {
        int degree = cfg.schedule[layer_id];
        if (degree >= 0 && degree <= 4) return degree;
    }
    return 4;
}

BlbGeluCoeffConfig blb_gelu_coeffs_for_degree(int degree) {
    const auto &cfg = blb_gelu_config();
    auto it = cfg.coeffs.find(degree);
    if (it != cfg.coeffs.end()) return it->second;
    auto fallback = cfg.coeffs.find(4);
    if (fallback != cfg.coeffs.end()) return fallback->second;
    return blb_default_gelu_config().coeffs[4];
}

BlbGeluScalePlan blb_gelu_scale_plan_for_degree(int degree) {
    const auto &cfg = blb_gelu_config();
    auto it = cfg.scale_plans.find(degree);
    if (it != cfg.scale_plans.end()) return it->second;
    auto fallback = cfg.scale_plans.find(4);
    if (fallback != cfg.scale_plans.end()) return fallback->second;
    return BlbGeluScalePlan();
}

double blb_poly_coeff_at(const std::vector<double> &coeffs, int k) {
    return (k >= 0 && k < (int)coeffs.size()) ? coeffs[k] : 0.0;
}

int blb_nonlinear_counter_threads() {
    return kBlbNonlinearMaxThreads;
}

uint64_t blb_signed_to_mod(__int128 value, int ell) {
    return ((uint64_t)value) & blb_mask_for_ell(ell);
}

uint64_t blb_rescale_public_raw(uint64_t raw, int raw_s,
                                int target_s, int target_ell) {
    __int128 value = (int64_t)raw;
    if (raw_s < target_s) {
        value <<= (target_s - raw_s);
    } else if (raw_s > target_s) {
        value >>= (raw_s - target_s);
    }
    return blb_signed_to_mod(value, target_ell);
}

bool blb_env_flag_basic(const char *name) {
    const char *env = std::getenv(name);
    return env && env[0] && env[0] != '0';
}

bool blb_fast_correctness_sim_enabled_basic() {
    return blb_env_flag_basic("BLB_FAST_CORRECTNESS_SIM") ||
           blb_env_flag_basic("BLB_SEMISECURE_CORRECTNESS_SIM");
}

bool blb_fast_sim_softmax_mpc_enabled_basic() {
    if (!blb_fast_correctness_sim_enabled_basic()) return false;
    const char *env = std::getenv("BLB_FAST_SIM_SOFTMAX_MPC");
    if (env && env[0]) return env[0] != '0';
    return true;
}

bool blb_fast_sim_head_mpc_enabled_basic() {
    if (!blb_fast_correctness_sim_enabled_basic()) return false;
    if (blb_env_flag_basic("BLB_FAST_SIM_STRICT_SECURE")) return true;
    const char *env = std::getenv("BLB_FAST_SIM_HEAD_MPC");
    return env && env[0] && env[0] != '0';
}

bool blb_fast_sim_ckks2mpc_secure_enabled_basic() {
    if (!blb_fast_correctness_sim_enabled_basic()) return false;
    if (blb_env_flag_basic("BLB_FAST_SIM_STRICT_SECURE")) return true;
    const char *env = std::getenv("BLB_FAST_SIM_CKKS2MPC_SECURE");
    return env && env[0] && env[0] != '0';
}

bool blb_fast_sim_mpc2ckks_secure_enabled_basic() {
    if (!blb_fast_correctness_sim_enabled_basic()) return false;
    if (blb_env_flag_basic("BLB_FAST_SIM_STRICT_SECURE")) return true;
    const char *env = std::getenv("BLB_FAST_SIM_MPC2CKKS_SECURE");
    return env && env[0] && env[0] != '0';
}

bool blb_fast_sim_align_secure_enabled_basic() {
    if (!blb_fast_correctness_sim_enabled_basic()) return false;
    if (blb_env_flag_basic("BLB_FAST_SIM_STRICT_SECURE")) return true;
    const char *env = std::getenv("BLB_FAST_SIM_ALIGN_SECURE");
    return env && env[0] && env[0] != '0';
}

bool blb_fast_sim_ln_mpc_enabled_basic() {
    if (!blb_fast_correctness_sim_enabled_basic()) return false;
    if (blb_env_flag_basic("BLB_FAST_SIM_STRICT_SECURE")) return true;
    const char *env = std::getenv("BLB_FAST_SIM_LN_MPC");
    return env && env[0] && env[0] != '0';
}

bool blb_fast_sim_gelu_mpc_enabled_basic() {
    if (!blb_fast_correctness_sim_enabled_basic()) return false;
    if (blb_env_flag_basic("BLB_FAST_SIM_STRICT_SECURE")) return true;
    const char *env = std::getenv("BLB_FAST_SIM_GELU_MPC");
    return env && env[0] && env[0] != '0';
}

bool blb_fast_sim_log_values_enabled_basic() {
    return blb_env_flag_basic("BLB_FAST_CORRECTNESS_SIM_LOG_VALUES");
}

int64_t blb_signed_raw_to_i64(uint64_t raw, int ell) {
    const uint64_t mask = blb_mask_for_ell(ell);
    raw &= mask;
    if (ell > 0 && ell < 64 && (raw & (uint64_t{1} << (ell - 1)))) {
        return (int64_t)(raw | (~mask));
    }
    return (int64_t)raw;
}

uint64_t blb_sign_extend_raw_to_u64(uint64_t raw, int ell) {
    return (uint64_t)blb_signed_raw_to_i64(raw, ell);
}

double blb_fixed_raw_to_double(uint64_t raw, int ell, int scale) {
    return (double)blb_signed_raw_to_i64(raw, ell) / std::ldexp(1.0, scale);
}

uint64_t blb_double_to_fixed_raw(double value, int ell, int scale) {
    long double scaled =
        (long double)value * std::ldexp((long double)1.0, scale);
    long double rounded = std::round(scaled);
    const long double max_i64 =
        (long double)std::numeric_limits<int64_t>::max();
    const long double min_i64 =
        (long double)std::numeric_limits<int64_t>::min();
    if (rounded > max_i64) rounded = max_i64;
    if (rounded < min_i64) rounded = min_i64;
    return blb_signed_to_mod((__int128)(int64_t)rounded, ell);
}

uint64_t blb_rescale_signed_raw(uint64_t raw, int old_ell, int old_s,
                                int target_ell, int target_s) {
    __int128 value = blb_signed_raw_to_i64(raw, old_ell);
    const int delta = target_s - old_s;
    if (delta > 0) {
        value <<= delta;
    } else if (delta < 0) {
        value >>= (-delta);
    }
    return blb_signed_to_mod(value, target_ell);
}

uint64_t blb_public_recip_sqrt_sci_raw(uint64_t raw, int bw_x, int s_x,
                                       int bw_y, int s_y) {
    // Public mirror of MathFunctions::sqrt(..., inverse=true), following
    // SCI/src/cleartext_library_fixed.cpp::cleartext_sqrt. This keeps
    // fast-sim aligned with the secure fixed-point LUT/Newton path.
    constexpr int kSqrtLookupScale = 2;
    int64_t A = blb_signed_raw_to_i64(raw, bw_x);
    if (A <= 0) A = 1;

    int m = 0;
    int iters = 0;
    if (s_y <= 14) {
        m = (s_y + 1) / 2;
        iters = 1;
    } else {
        int half = (s_y + 1) / 2;
        m = (half + 1) / 2;
        iters = 2;
    }

    uint64_t Au = (uint64_t)A;
    int msnzb = 63 - __builtin_clzll(Au);
    int adjust_amt = bw_x - 2 - msnzb;
    __int128 shifted_A = (__int128)A;
    if (adjust_amt >= 0) shifted_A <<= adjust_amt;
    else shifted_A >>= -adjust_amt;

    uint64_t m_mask = (uint64_t{1} << m) - 1;
    int top_shift = bw_x - 2 - m;
    uint64_t A_m = 0;
    if (top_shift >= 0) {
        A_m = (uint64_t)(shifted_A >> top_shift) & m_mask;
    } else {
        A_m = (uint64_t)(shifted_A << (-top_shift)) & m_mask;
    }

    int exp_parity = (msnzb - s_x) & 1;
    int k = 1 << m;
    double u = (1.0 + (double(A_m) / double(k))) * (1 << exp_parity);
    int y_init_scale = m + kSqrtLookupScale;
    uint64_t Y = (uint64_t)((1.0 / std::sqrt(u)) *
                            std::ldexp(1.0, y_init_scale));

    __int128 X = exp_parity ? (shifted_A << 1) : shifted_A;
    __int128 x_prev = Y;
    __int128 b_prev = X;
    if (bw_x - 2 > s_y) {
        b_prev >>= (bw_x - 2 - s_y);
    } else {
        b_prev <<= (s_y + 2 - bw_x);
    }

    __int128 Y_prev = Y;
    __int128 x_curr = x_prev;
    __int128 b_curr = b_prev;
    for (int j = 0; j < iters; ++j) {
        __int128 Y_sq = Y_prev * Y_prev;
        if (j == 0) {
            b_curr = (Y_sq * b_prev) >> (2 * m + 2 * kSqrtLookupScale);
        } else {
            Y_sq >>= (s_y + 2);
            b_curr = (Y_sq * b_prev) >> s_y;
        }
        __int128 Y_curr = (__int128(3) << s_y) - b_curr;
        x_curr = x_prev * Y_curr;
        if (j == 0) {
            x_curr >>= (m + kSqrtLookupScale + 1);
        } else {
            x_curr >>= (s_y + 1);
        }
        x_prev = x_curr;
        b_prev = b_curr;
        Y_prev = Y_curr;
    }

    int sqrt_adjust_scale = (int)std::floor((bw_x - 1 - s_x) / 2.0);
    int sqrt_adjust_exp =
        (int)std::floor((s_x - msnzb + 1) / 2.0) + sqrt_adjust_scale;
    __int128 sqrt_adjust = 1;
    if (sqrt_adjust_exp >= 0) sqrt_adjust <<= sqrt_adjust_exp;
    else sqrt_adjust >>= -sqrt_adjust_exp;

    __int128 res = x_curr * sqrt_adjust;
    if (sqrt_adjust_scale >= 0) res >>= sqrt_adjust_scale;
    else res <<= -sqrt_adjust_scale;
    return blb_signed_to_mod(res, bw_y);
}

uint64_t blb_public_fixed_mul_same_scale_raw(uint64_t a, uint64_t b,
                                             int in_ell, int out_ell,
                                             int scale) {
    __int128 av = blb_signed_raw_to_i64(a, in_ell);
    __int128 bv = blb_signed_raw_to_i64(b, in_ell);
    __int128 product = av * bv;
    product >>= scale;
    return blb_signed_to_mod(product, out_ell);
}

uint64_t blb_public_fixed_dot_raw(const std::vector<uint64_t> &a,
                                  const std::vector<uint64_t> &b,
                                  int head_ell, int head_s) {
    const int product_ell = head_ell + head_s;
    const uint64_t product_mask = blb_mask_for_ell(product_ell);
    uint64_t acc = 0ULL;
    for (size_t i = 0; i < a.size(); ++i) {
        __int128 av = blb_signed_raw_to_i64(a[i], head_ell);
        __int128 bv = blb_signed_raw_to_i64(b[i], head_ell);
        acc = (acc + blb_signed_to_mod(av * bv, product_ell)) & product_mask;
    }
    return blb_rescale_signed_raw(acc, product_ell, 2 * head_s,
                                  head_ell, head_s);
}

uint64_t blb_public_tanh_cheb_poly_raw(uint64_t x_raw, int x_ell, int x_s,
                                       int requested_degree,
                                       int coeff_scale) {
    static const double kCoeffOddUpTo41[] = {
        1.26795638364511709,
       -0.408935757559156565,
        0.230012364826174293,
       -0.149593643403820281,
        0.103217828879529641,
       -0.0732371296191535737,
        0.0527047211188673356,
       -0.0382110377875403279,
        0.0278132145452630632,
       -0.0202883030271368836,
        0.0148165790524745055,
       -0.0108274889094957909,
        0.00791515979389612566,
       -0.0057872883847894848,
        0.00423191004422535707,
       -0.0030947312387904647,
        0.00226320194899301119,
       -0.00165512690482568338,
        0.00121044059103511854,
       -0.00088523375183594856,
        0.000647401523350062645,
    };

    int degree = requested_degree;
    if (degree <= 0) degree = 31;
    if ((degree & 1) == 0) degree -= 1;
    degree = std::max(15, std::min(41, degree));
    const int max_odd_terms = (int)(sizeof(kCoeffOddUpTo41) /
                                    sizeof(kCoeffOddUpTo41[0]));
    const int max_degree = 2 * max_odd_terms - 1;
    degree = std::min(degree, max_degree);

    int scale = coeff_scale;
    if (scale <= x_s) scale = x_s + 8;
    scale = std::min(scale, 21);
    const int work_ell = std::min(42, 63 - scale);
    const uint64_t work_mask = blb_mask_for_ell(work_ell);

    uint64_t x_work = blb_rescale_signed_raw(
        x_raw, x_ell, x_s, work_ell, scale);
    const double clip =
        blb_env_double_basic("BLB_HEAD_TANH_POLY_CLIP", 10.0);
    if (clip > 0.0) {
        const int64_t x_signed = blb_signed_raw_to_i64(x_work, work_ell);
        const int64_t clip_raw =
            (int64_t)std::llround(clip * std::ldexp(1.0, scale));
        if (x_signed > clip_raw) {
            x_work = blb_signed_to_mod(clip_raw, work_ell);
        } else if (x_signed < -clip_raw) {
            x_work = blb_signed_to_mod(-(__int128)clip_raw, work_ell);
        }
    }

    const uint64_t inv10 = blb_double_to_fixed_raw(0.1, work_ell, scale);
    uint64_t u = blb_public_fixed_mul_same_scale_raw(
        x_work, inv10, work_ell, work_ell, scale);

    uint64_t b_kplus1 = 0ULL;
    uint64_t b_kplus2 = 0ULL;
    for (int k = degree; k >= 1; --k) {
        uint64_t two_u_b = blb_public_fixed_mul_same_scale_raw(
            u, b_kplus1, work_ell, work_ell, scale);
        two_u_b = (two_u_b << 1) & work_mask;
        uint64_t b_k = (two_u_b - b_kplus2) & work_mask;
        double coeff = 0.0;
        if (k & 1) {
            int odd_idx = (k - 1) / 2;
            if (odd_idx < max_odd_terms) coeff = kCoeffOddUpTo41[odd_idx];
        }
        if (coeff != 0.0) {
            uint64_t c = blb_double_to_fixed_raw(coeff, work_ell, scale);
            b_k = (b_k + c) & work_mask;
        }
        b_kplus2 = b_kplus1;
        b_kplus1 = b_k;
    }

    uint64_t out = blb_public_fixed_mul_same_scale_raw(
        u, b_kplus1, work_ell, work_ell, scale);
    out = (out - b_kplus2) & work_mask;
    if (scale > x_s) {
        out = blb_rescale_signed_raw(out, work_ell, scale, work_ell, x_s);
        scale = x_s;
    }
    return blb_rescale_signed_raw(out, work_ell, scale, x_ell, x_s);
}

uint64_t blb_public_extend_signed_raw(uint64_t raw, int old_ell,
                                      int target_ell) {
    return blb_signed_to_mod((__int128)blb_signed_raw_to_i64(raw, old_ell),
                             target_ell);
}

uint64_t blb_public_field_to_ring_raw(uint64_t raw, uint64_t p,
                                      int bit_out, int s_in, int s_out) {
    const int b_in = std::max(1, (int)std::ceil(std::log2((long double)p)));
    const uint64_t b_mask = blb_mask_for_ell(b_in);
    uint64_t v = raw % p;

    // Public analogue of XTProtocol::s_prime2ring: first take the unsigned
    // Z_q embedding, then add 2^b_in-Q on the MSB branch.
    const bool msb = (b_in >= 64) ? ((v >> 63) & 1ULL)
                                  : ((v & (uint64_t{1} << (b_in - 1))) != 0);
    if (msb) {
        const uint64_t two_b_minus_p =
            (b_in >= 64) ? ((~p) + 1ULL) : (((uint64_t{1} << b_in) - p) & b_mask);
        v = (v + two_b_minus_p) & b_mask;
    } else {
        v &= b_mask;
    }
    return blb_rescale_signed_raw(v, b_in, s_in, bit_out, s_out);
}

uint64_t blb_signed_int_mod_prime(__int128 value, uint64_t p) {
    __int128 mod = value % (__int128)p;
    if (mod < 0) mod += (__int128)p;
    return (uint64_t)mod;
}

uint64_t blb_public_truncate_reduce_raw(uint64_t raw, int ell, int shift) {
    if (shift <= 0) return raw & blb_mask_for_ell(ell);
    const int out_ell = std::max(1, ell - shift);
    return (raw >> shift) & blb_mask_for_ell(out_ell);
}

FixArray blb_bob_share_from_public_raw(int party, const uint64_t *raw,
                                       int size, int ell, int scale,
                                       bool signed_value = true) {
    FixArray out(party, size, signed_value, ell, scale);
    if (party == sci::BOB) {
        std::memcpy(out.data, raw, (size_t)size * sizeof(uint64_t));
    } else {
        std::fill(out.data, out.data + size, 0ULL);
    }
    return out;
}

FixArray blb_reveal_as_bob_share(FPMath *fpmath, const FixArray &x,
                                 const std::string &label) {
    FixArray pub = fpmath->fix->output(sci::PUBLIC, x);
    FixArray out = blb_bob_share_from_public_raw(
        fpmath->party, pub.data, pub.size, pub.ell, pub.s, pub.signed_);
    cout << "[BLB FAST SIM] reveal-as-Bob-share " << label
         << " size=" << pub.size << " ell=" << pub.ell
         << " s=" << pub.s << endl;
    return out;
}

std::vector<double> blb_decode_plaintext_slots_for_sim(HE_CKKS *he,
                                                       const Plaintext &pt,
                                                       int degree,
                                                       bool half) {
    const int slot_count = degree / 2;
    std::vector<double> out(half ? degree : slot_count, 0.0);
    if (pt.coeff_count() == 0) return out;
    if (half) {
        std::vector<std::complex<double>> dec_complex;
        he->encoder->decode(pt, dec_complex);
        const int n = std::min(slot_count, (int)dec_complex.size());
        for (int i = 0; i < n; i++) {
            out[i] = dec_complex[i].real();
            out[i + slot_count] = dec_complex[i].imag();
        }
    } else {
        std::vector<double> dec;
        he->encoder->decode(pt, dec);
        const int n = std::min(slot_count, (int)dec.size());
        for (int i = 0; i < n; i++) out[i] = dec[i];
    }
    return out;
}

bool blb_he_internal_debug_dump_enabled_basic() {
    return blb_env_flag_basic("BLB_HE_INTERNAL_DEBUG_DUMP") ||
           blb_env_flag_basic("BLB_CKKS_HE_INTERNAL_DEBUG");
}

bool blb_softmax_opt_scale_plan_enabled() {
    const char *env = std::getenv("BLB_SOFTMAX_OPT_SCALE_PLAN");
    if (env && env[0]) return env[0] != '0';
    return blb_env_flag_basic("BLB_OPT_HE12") ||
           blb_env_flag_basic("BLB_OPT_HE_BLOCK12");
}

bool blb_block5_strict_graph_enabled_basic() {
    return blb_env_flag_basic("BLB_BLOCK5_STRICT_GRAPH") ||
           blb_env_flag_basic("BLB_OPT_HE_BLOCK5");
}

FixArray blb_align_fixarray(FPMath *fpmath, FixArray x,
                            int target_ell, int target_s,
                            const std::string &label) {
    if (blb_fast_correctness_sim_enabled_basic() &&
        !blb_fast_sim_align_secure_enabled_basic()) {
        FixArray pub = fpmath->fix->output(sci::PUBLIC, x);
        std::vector<uint64_t> aligned(pub.size, 0ULL);
        for (int i = 0; i < pub.size; i++) {
            aligned[i] = blb_rescale_signed_raw(
                pub.data[i], pub.ell, pub.s, target_ell, target_s);
        }
        cout << "[BLB FAST SIM] public align " << label << ": (ell="
             << pub.ell << ", s=" << pub.s << ") -> (ell="
             << target_ell << ", s=" << target_s << ")" << endl;
        return blb_bob_share_from_public_raw(
            fpmath->party, aligned.data(), pub.size, target_ell, target_s,
            true);
    }
    const int old_ell = x.ell;
    const int old_s = x.s;
    if (x.s > target_s) {
        const int shift = x.s - target_s;
        BoolArray msb_x = fpmath->fix->MSB(x);
        x = fpmath->fix->right_shift(x, shift, msb_x.data);
    } else if (x.s < target_s) {
        const int shift = target_s - x.s;
        // FixOp::scale_up only widens by at most the left-shift amount.
        // When the target ring is much wider than the scale increase
        // (e.g. Block2->3 softmax 20/11 to Block3->4 30/13), first
        // sign-extend enough headroom, then shift into the target scale.
        const int min_pre_scale_ell = std::max(x.ell, target_ell - shift);
        if (x.ell < min_pre_scale_ell) {
            x = fpmath->fix->extend(x, min_pre_scale_ell, nullptr);
        }
        int widened_ell = std::max(target_ell, x.ell + shift);
        x = fpmath->fix->scale_up(x, widened_ell, target_s);
    }
    x.s = target_s;
    x.signed_ = true;
    if (x.ell > target_ell) {
        x = fpmath->fix->reduce(x, target_ell);
    } else if (x.ell < target_ell) {
        x = fpmath->fix->extend(x, target_ell, nullptr);
    }
    x.s = target_s;
    x.signed_ = true;
    if (old_ell != x.ell || old_s != x.s) {
        cout << "[BLB SS ALIGN] " << label << ": (ell=" << old_ell
             << ", s=" << old_s << ") -> (ell=" << x.ell
             << ", s=" << x.s << ")" << endl;
    }
    return x;
}

FixArray blb_tanh_legacy(FPMath *fpmath, const FixArray &x) {
    const int ell = x.ell;
    const int s = x.s;
    BoolArray sign;
    BoolArray zero_test;
    std::tie(sign, zero_test) = fpmath->fix->MSB_and_zero_test(x);
    FixArray neg_x = fpmath->fix->mul(x, -1);
    FixArray abs_x = fpmath->fix->if_else(sign, neg_x, x);
    FixArray cons_1 = fpmath->fix->input(
        sci::PUBLIC, x.size, uint64_t(1ULL << s), true, ell, s);
    BoolArray gt3 = fpmath->fix->GT(abs_x, (uint64_t)(2.855 * (1 << s)));
    FixArray abs_tanh = fpmath->fix->if_else(
        gt3, cons_1, fpmath->tanh_inner_preprocess(abs_x));
    FixArray neg_abs_tanh = fpmath->fix->mul(abs_tanh, -1);
    FixArray ret = fpmath->fix->if_else(sign, neg_abs_tanh, abs_tanh);
    ret.signed_ = true;
    ret.s = s;
    if (ret.ell != ell) {
        if (ret.ell > ell) ret = fpmath->fix->reduce(ret, ell);
        else ret = fpmath->fix->extend(ret, ell, nullptr);
        ret.signed_ = true;
        ret.s = s;
    }
    return ret;
}

FixArray blb_fixed_mul_same_scale(FPMath *fpmath, const FixArray &a,
                                  const FixArray &b, int out_ell,
                                  int scale) {
    FixArray prod = fpmath->fix->mul(a, b, out_ell + scale);
    prod = fpmath->fix->truncate_reduce(prod, scale);
    if (prod.ell > out_ell) {
        prod = fpmath->fix->reduce(prod, out_ell);
    } else if (prod.ell < out_ell) {
        prod = fpmath->fix->extend(prod, out_ell, nullptr);
    }
    prod.signed_ = true;
    prod.s = scale;
    return prod;
}

FixArray blb_public_const_fix(FPMath *fpmath, int size, double value,
                              int ell, int scale) {
    long long scaled = std::llround(value * std::ldexp(1.0, scale));
    uint64_t raw = blb_signed_to_mod((__int128)scaled, ell);
    return fpmath->fix->input(sci::PUBLIC, size, raw, true, ell, scale);
}

FixArray blb_alice_const_fix(FPMath *fpmath, int size, double value,
                             int ell, int scale) {
    long long scaled = std::llround(value * std::ldexp(1.0, scale));
    uint64_t raw = blb_signed_to_mod((__int128)scaled, ell);
    return fpmath->fix->input(sci::ALICE, size, raw, true, ell, scale);
}

FixArray blb_clip_symmetric(FPMath *fpmath, const FixArray &x,
                            double bound, int ell, int scale) {
    if (bound <= 0.0) return x;
    BoolArray sign = fpmath->fix->MSB(x);
    FixArray neg_x = fpmath->fix->mul(x, -1);
    neg_x.signed_ = true;
    neg_x.s = scale;
    FixArray abs_x = fpmath->fix->if_else(sign, neg_x, x);
    abs_x.signed_ = true;
    abs_x.s = scale;
    uint64_t bound_raw =
        (uint64_t)std::llround(bound * std::ldexp(1.0, scale));
    BoolArray above = fpmath->fix->GT(abs_x, bound_raw);
    FixArray pos_bound = blb_alice_const_fix(
        fpmath, x.size, bound, ell, scale);
    FixArray neg_bound = blb_alice_const_fix(
        fpmath, x.size, -bound, ell, scale);
    FixArray signed_bound = fpmath->fix->if_else(
        sign, neg_bound, pos_bound);
    signed_bound.signed_ = true;
    signed_bound.s = scale;
    FixArray clipped = fpmath->fix->if_else(above, signed_bound, x);
    clipped.signed_ = true;
    clipped.s = scale;
    if (clipped.ell != ell) {
        if (clipped.ell > ell) clipped = fpmath->fix->reduce(clipped, ell);
        else clipped = fpmath->fix->extend(clipped, ell, nullptr);
        clipped.signed_ = true;
        clipped.s = scale;
    }
    return clipped;
}

FixArray blb_tanh_cheb_poly(FPMath *fpmath, const FixArray &x,
                            int requested_degree, int coeff_scale) {
    // Secure polynomial tanh for the BERT pooler head.  It deliberately
    // avoids GT/MSB/if_else: the previous SCI tanh path produced wrong signs
    // on head activations, while the pooler only needs tanh over ~[-10, 10].
    //
    // We approximate tanh(10u), u=x/10, with a Chebyshev series and evaluate
    // it using Clenshaw recurrence:
    //   f(u) ~= c0/2 + sum_k c_k T_k(u), u in [-1,1].
    static const double kCoeffOddUpTo41[] = {
        1.26795638364511709,
       -0.408935757559156565,
        0.230012364826174293,
       -0.149593643403820281,
        0.103217828879529641,
       -0.0732371296191535737,
        0.0527047211188673356,
       -0.0382110377875403279,
        0.0278132145452630632,
       -0.0202883030271368836,
        0.0148165790524745055,
       -0.0108274889094957909,
        0.00791515979389612566,
       -0.0057872883847894848,
        0.00423191004422535707,
       -0.0030947312387904647,
        0.00226320194899301119,
       -0.00165512690482568338,
        0.00121044059103511854,
       -0.00088523375183594856,
        0.000647401523350062645,
    };
    int degree = requested_degree;
    if (degree <= 0) degree = 31;
    if ((degree & 1) == 0) degree -= 1;
    degree = std::max(15, std::min(41, degree));
    const int max_odd_terms = (int)(sizeof(kCoeffOddUpTo41) /
                                    sizeof(kCoeffOddUpTo41[0]));
    const int max_degree = 2 * max_odd_terms - 1;
    degree = std::min(degree, max_degree);

    int scale = coeff_scale;
    if (scale <= x.s) scale = x.s + 8;
    scale = std::min(scale, 21);
    const int work_ell = std::min(42, 63 - scale);
    FixArray x_work = blb_align_fixarray(
        fpmath, x, work_ell, scale, "head_tanh_poly_input");
    const double clip =
        blb_env_double_basic("BLB_HEAD_TANH_POLY_CLIP", 10.0);
    x_work = blb_clip_symmetric(fpmath, x_work, clip, work_ell, scale);
    FixArray inv10 = blb_public_const_fix(
        fpmath, x.size, 0.1, work_ell, scale);
    FixArray u = blb_fixed_mul_same_scale(
        fpmath, x_work, inv10, work_ell, scale);

    FixArray b_kplus1 = fpmath->fix->input(
        sci::PUBLIC, x.size, uint64_t(0), true, work_ell, scale);
    FixArray b_kplus2 = fpmath->fix->input(
        sci::PUBLIC, x.size, uint64_t(0), true, work_ell, scale);

    for (int k = degree; k >= 1; --k) {
        FixArray two_u_b = blb_fixed_mul_same_scale(
            fpmath, u, b_kplus1, work_ell, scale);
        two_u_b = fpmath->fix->mul(two_u_b, uint64_t(2), work_ell);
        two_u_b.signed_ = true;
        two_u_b.s = scale;
        two_u_b = blb_align_fixarray(
            fpmath, two_u_b, work_ell, scale, "head_tanh_two_u_b");
        FixArray b_kplus2_aligned = blb_align_fixarray(
            fpmath, b_kplus2, work_ell, scale, "head_tanh_b_kplus2");
        two_u_b.signed_ = true;
        two_u_b.s = scale;
        b_kplus2_aligned.signed_ = true;
        b_kplus2_aligned.s = scale;
        FixArray b_k = fpmath->fix->sub(two_u_b, b_kplus2_aligned);
        b_k.signed_ = true;
        b_k.s = scale;
        b_k = blb_align_fixarray(
            fpmath, b_k, work_ell, scale, "head_tanh_b_k");
        double coeff = 0.0;
        if (k & 1) {
            int odd_idx = (k - 1) / 2;
            if (odd_idx < max_odd_terms) coeff = kCoeffOddUpTo41[odd_idx];
        }
        if (coeff != 0.0) {
            FixArray c = blb_public_const_fix(
                fpmath, x.size, coeff, work_ell, scale);
            c = blb_align_fixarray(
                fpmath, c, work_ell, scale, "head_tanh_coeff");
            b_k.signed_ = true;
            b_k.s = scale;
            c.signed_ = true;
            c.s = scale;
            b_k = fpmath->fix->add(b_k, c);
            b_k.signed_ = true;
            b_k.s = scale;
        }
        b_k = blb_align_fixarray(
            fpmath, b_k, work_ell, scale, "head_tanh_b_k_post_coeff");
        b_kplus2 = b_kplus1;
        b_kplus1 = b_k;
    }

    FixArray out = blb_fixed_mul_same_scale(
        fpmath, u, b_kplus1, work_ell, scale);
    out = blb_align_fixarray(
        fpmath, out, work_ell, scale, "head_tanh_out_pre_sub");
    FixArray b_kplus2_aligned = blb_align_fixarray(
        fpmath, b_kplus2, work_ell, scale, "head_tanh_final_b_kplus2");
    out.signed_ = true;
    out.s = scale;
    b_kplus2_aligned.signed_ = true;
    b_kplus2_aligned.s = scale;
    out = fpmath->fix->sub(out, b_kplus2_aligned);
    out.signed_ = true;
    out.s = scale;
    out = blb_align_fixarray(
        fpmath, out, work_ell, scale, "head_tanh_out");

    if (scale > x.s) {
        out = fpmath->fix->truncate_reduce(out, scale - x.s);
        out.signed_ = true;
        out.s = x.s;
    }
    if (out.ell > x.ell) {
        out = fpmath->fix->reduce(out, x.ell);
    } else if (out.ell < x.ell) {
        out = fpmath->fix->extend(out, x.ell, nullptr);
    }
    out.signed_ = true;
    out.s = x.s;
    cout << "> BLB_HEAD_TANH_POLY=1 clipped Chebyshev degree=" << degree
         << " coeff_scale=" << scale << " clip=" << clip << endl;
    return out;
}

FixArray blb_load_revealed_fixarray_as_bob_share(
    int party, const std::string &path, int expected_size,
    int ell, int scale, const std::string &label) {
    FixArray out(party, expected_size, true, ell, scale);
    std::fill(out.data, out.data + expected_size, 0ULL);
    if (party != sci::BOB) return out;

    std::ifstream in(path);
    if (!in.is_open()) {
        std::cerr << "[BLB head-only] ERROR: cannot open " << path << std::endl;
        return out;
    }
    const double scale_f = std::ldexp(1.0, scale);
    std::string line;
    int idx = 0;
    while (idx < expected_size && std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        double v = 0.0;
        if (!(iss >> v)) continue;
        __int128 raw = (__int128)std::llround(v * scale_f);
        out.data[idx++] = blb_signed_to_mod(raw, ell);
    }
    if (idx != expected_size) {
        std::cerr << "[BLB head-only] WARNING: loaded " << idx
                  << " values from " << path << ", expected "
                  << expected_size << std::endl;
    } else {
        std::cout << "[BLB head-only] BOB loaded " << label
                  << " from " << path << " at (ell=" << ell
                  << ", s=" << scale << ")" << std::endl;
    }
    return out;
}

FixArray blb_align_local_signed_share(FixArray x,
                                      int target_ell, int target_s,
                                      const std::string &label) {
    const int old_ell = x.ell;
    const int old_s = x.s;
    const uint64_t old_mask = (old_ell >= 64) ? ~0ULL
                              : ((1ULL << old_ell) - 1ULL);
    const uint64_t old_sign = 1ULL << (old_ell - 1);
    const uint64_t new_mask = (target_ell >= 64) ? ~0ULL
                              : ((1ULL << target_ell) - 1ULL);
    FixArray y(x.party, x.size, true, target_ell, target_s);
    const int scale_delta = target_s - old_s;
    for (int i = 0; i < x.size; i++) {
        uint64_t raw = x.data[i] & old_mask;
        int64_t v = (raw & old_sign)
            ? (int64_t)(raw | (~old_mask))
            : (int64_t)raw;
        if (scale_delta > 0) {
            v <<= scale_delta;
        } else if (scale_delta < 0) {
            v >>= (-scale_delta);
        }
        y.data[i] = ((uint64_t)v) & new_mask;
    }
    if (old_ell != target_ell || old_s != target_s) {
        cout << "[BLB SS ALIGN] " << label << " local signed: (ell="
             << old_ell << ", s=" << old_s << ") -> (ell="
             << target_ell << ", s=" << target_s << ")" << endl;
    }
    return y;
}

vector<vector<HE_CKKS::scalar_t>> blb_align_share_vectors(
    int party, FPMath *fpmath,
    const vector<vector<HE_CKKS::scalar_t>> &input,
    int input_ell, int input_s,
    int target_ell, int target_s,
    const std::string &label) {
    if (input.empty() || (input_ell == target_ell && input_s == target_s)) {
        return input;
    }
    size_t total = 0;
    for (const auto &row : input) total += row.size();
    FixArray flat(party, (int)total, true, input_ell, input_s);
    size_t pos = 0;
    for (const auto &row : input) {
        memcpy(flat.data + pos, row.data(), row.size() * sizeof(uint64_t));
        pos += row.size();
    }
    flat = blb_align_fixarray(fpmath, flat, target_ell, target_s, label);
    vector<vector<HE_CKKS::scalar_t>> output(input.size());
    pos = 0;
    for (size_t i = 0; i < input.size(); i++) {
        output[i].resize(input[i].size());
        memcpy(output[i].data(), flat.data + pos,
               input[i].size() * sizeof(uint64_t));
        pos += input[i].size();
    }
    return output;
}

void blb_bool_to_field_share(FixOp *fix, const BoolArray &bit,
                             uint64_t p,
                             std::vector<uint64_t> &out) {
    assert(bit.party != sci::PUBLIC);
    const int n = bit.size;
    const int msg_bits = std::max(1, (int)std::ceil(std::log2((long double)p)));
    out.assign(n, 0);
    if (fix->party == sci::ALICE) {
        PRG128 prg;
        std::vector<uint64_t> r(n, 0);
        prg.random_mod_p<uint64_t>(r.data(), n, p);
        std::vector<uint64_t> message_storage((size_t)n * 2, 0);
        std::vector<uint64_t *> messages(n, nullptr);
        for (int i = 0; i < n; i++) {
            messages[i] = message_storage.data() + (size_t)i * 2;
            const uint64_t xa = uint64_t(bit.data[i] & 1);
            const uint64_t delta = xa ? (p - 1) : 1; // 1 - 2*xa mod p
            messages[i][0] = r[i];
            messages[i][1] =
                (uint64_t)(((__uint128_t)r[i] + delta) % p);
        }
        fix->otpack->kkot[0]->send_impl(messages.data(), n, msg_bits);
        for (int i = 0; i < n; i++) {
            const uint64_t xa = uint64_t(bit.data[i] & 1);
            out[i] = (uint64_t)(((__uint128_t)xa + p - (r[i] % p)) % p);
        }
    } else {
        std::vector<uint8_t> choices(n, 0);
        for (int i = 0; i < n; i++) choices[i] = bit.data[i] & 1;
        fix->otpack->kkot[0]->recv_impl(out.data(), choices.data(), n,
                                        msg_bits);
        for (int i = 0; i < n; i++) out[i] %= p;
    }
}

uint64_t blb_pow2_mod(__uint128_t exp, uint64_t mod) {
    __uint128_t base = 2 % mod;
    __uint128_t acc = 1 % mod;
    while (exp > 0) {
        if (exp & 1) acc = (acc * base) % mod;
        base = (base * base) % mod;
        exp >>= 1;
    }
    return (uint64_t)acc;
}

struct BlbParallelCrtMeta {
    int lifted_ell = 0;
    int lifted_scale = 0;
    std::vector<uint64_t> first_limb_values;
};

BlbParallelCrtMeta blb_fill_crt_residues_parallel(
    NonLinear &nonlinear,
    int party,
    const std::vector<HE_CKKS::scalar_t> &ring_coeffs,
    int poly_degree,
    int encode_ring_ell,
    int coeff_scale,
    int s_out,
    int wide_bitwidth,
    const std::vector<seal::Modulus> &coeff_modulus,
    bool exact_ring_to_field,
    bool no_field_ext,
    bool skip_ring_to_field_offset,
    std::vector<std::vector<std::vector<HE_CKKS::scalar_t>>> &residues_by_poly) {
    const int total_coeffs = (int)ring_coeffs.size();
    const int coeff_threads =
        std::max(1, blb_mpc_threads_for((size_t)total_coeffs));
    const size_t coeff_modulus_size = coeff_modulus.size();
    BlbParallelCrtMeta meta;
    meta.first_limb_values.assign(coeff_modulus_size, 0);

    cout << "[BLB MPC2CKKS CRT] parallel coeff-domain conversion threads="
         << coeff_threads
         << " coeffs=" << total_coeffs
         << " limbs=" << coeff_modulus_size
         << " exact_r2f=" << (exact_ring_to_field ? 1 : 0)
         << " no_field_ext=" << (no_field_ext ? 1 : 0)
         << endl;

    std::vector<std::thread> workers;
    workers.reserve(coeff_threads);
    std::mutex meta_mutex;
    std::exception_ptr worker_exception = nullptr;

    for (int tid = 0; tid < coeff_threads; tid++) {
        const int begin = (int)(((int64_t)total_coeffs * tid) / coeff_threads);
        const int end =
            (int)(((int64_t)total_coeffs * (tid + 1)) / coeff_threads);
        const int count = end - begin;
        workers.emplace_back([&, tid, begin, count]() {
            try {
                if (count <= 0) return;
                FPMath *fm = nonlinear.fpmath[tid];
                // NonLinear assigns alternating protocol roles to its worker
                // FPMath instances.  The input owner must match that worker
                // role; using the global party here clears odd chunks.
                FixArray coeff_fix = fm->fix->input(
                    fm->party, count,
                    const_cast<uint64_t *>(ring_coeffs.data() + begin), true,
                    encode_ring_ell, coeff_scale);
                const uint64_t coeff_mask =
                    (encode_ring_ell >= 64)
                        ? ~uint64_t{0}
                        : ((uint64_t{1} << encode_ring_ell) - 1ULL);
                for (int k = 0; k < count; k++) coeff_fix.data[k] &= coeff_mask;

                if (coeff_fix.s > s_out) {
                    const int down_shift = coeff_fix.s - s_out;
                    coeff_fix = fm->fix->truncate_reduce(coeff_fix, down_shift);
                    coeff_fix.signed_ = true;
                }
                if (!exact_ring_to_field && !no_field_ext &&
                    wide_bitwidth > coeff_fix.ell) {
                    coeff_fix.signed_ = true;
                    coeff_fix = fm->fix->extend(
                        coeff_fix, wide_bitwidth, /*msb_x=*/nullptr);
                }

                const int lifted_ell = coeff_fix.ell;
                const int lifted_scale = coeff_fix.s;
                if (exact_ring_to_field && lifted_ell >= 64) {
                    throw std::invalid_argument(
                        "BLB_MPC2CKKS_EXACT_RING2FIELD needs ring ell < 64");
                }
                if (tid == 0) {
                    std::lock_guard<std::mutex> lock(meta_mutex);
                    meta.lifted_ell = lifted_ell;
                    meta.lifted_scale = lifted_scale;
                }

                BoolArray exact_sign_bool;
                BoolArray exact_wrap_bool;
                if (exact_ring_to_field) {
                    coeff_fix.signed_ = true;
                    exact_sign_bool = fm->fix->MSB(coeff_fix);
                    exact_wrap_bool = fm->fix->wrap(coeff_fix);
                }

                for (size_t limb = 0; limb < coeff_modulus_size; limb++) {
                    const uint64_t p_limb = coeff_modulus[limb].value();
                    const uint64_t two_lift_mod_p =
                        blb_pow2_mod(lifted_ell, p_limb);
                    const uint64_t neg_two_lift_mod_p =
                        (p_limb - two_lift_mod_p) % p_limb;
                    std::vector<uint64_t> exact_sign_p;
                    std::vector<uint64_t> exact_wrap_p;
                    if (exact_ring_to_field) {
                        blb_bool_to_field_share(fm->fix, exact_sign_bool,
                                                p_limb, exact_sign_p);
                        blb_bool_to_field_share(fm->fix, exact_wrap_bool,
                                                p_limb, exact_wrap_p);
                    }
                    uint64_t scale_factor = 1 % p_limb;
                    if (lifted_scale < s_out) {
                        scale_factor =
                            blb_pow2_mod(s_out - lifted_scale, p_limb);
                    }
                    for (int kk = 0; kk < count; kk++) {
                        const int k = begin + kk;
                        uint64_t v = coeff_fix.data[kk] % p_limb;
                        if (exact_ring_to_field) {
                            const uint64_t correction_share =
                                (uint64_t)(((__uint128_t)exact_wrap_p[kk] +
                                            exact_sign_p[kk]) %
                                           p_limb);
                            const uint64_t correction =
                                (uint64_t)(((__uint128_t)two_lift_mod_p *
                                            correction_share) %
                                           p_limb);
                            v = (uint64_t)(((__uint128_t)v + p_limb -
                                            correction) %
                                           p_limb);
                        } else if (party == sci::ALICE &&
                                   !skip_ring_to_field_offset) {
                            v = (uint64_t)(((__uint128_t)v +
                                            neg_two_lift_mod_p) %
                                           p_limb);
                        }
                        if (lifted_scale < s_out) {
                            v = (uint64_t)(((__uint128_t)v * scale_factor) %
                                           p_limb);
                        }
                        const int pi = k / poly_degree;
                        const int j = k - pi * poly_degree;
                        residues_by_poly[pi][limb][j] = v;
                        if (k == 0) meta.first_limb_values[limb] = v;
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(meta_mutex);
                if (!worker_exception) worker_exception = std::current_exception();
            }
        });
    }
    for (auto &worker : workers) worker.join();
    if (worker_exception) std::rethrow_exception(worker_exception);
    return meta;
}
}

#ifdef CKKS_PERF
uint64_t c_offline = 0;
uint64_t r_offline = 0;
#endif

void check_cts(vector<Ciphertext> cts){
    for(int i =0; i < cts.size(); i++){
        if(cts[i].poly_modulus_degree()==0){
            cout << "error: " << i << endl;
            return;
        }
    }
    cout << "check_cts OK" << endl;
}
/*
example:
    auto t_load_model = high_resolution_clock::now();
    xxx code
    cout << "> [TIMING]: xxx code takes: " << interval(t_load_model) << "sec" << endl;
*/
inline double interval(chrono::_V2::system_clock::time_point start){
    auto end = high_resolution_clock::now();
    auto interval = (end - start)/1e+9;
    return interval.count();
}

inline void NegacyclicRightShiftInplace(seal::Ciphertext& ct, size_t shift,
                                 const seal::SEALContext& context) {
  if (shift == 0 || ct.size() == 0) {
    // nothing to do
    return;
  }

  auto cntxt = context.get_context_data(ct.parms_id());

  size_t num_coeff = ct.poly_modulus_degree();

  std::vector<uint64_t> tmp(shift);
  //  i < N - s  ai*X^i -> ai*X^{i + s}
  // i >= N - s ai*X^i -> -ai*X^{(i + s) % N}
  const auto& modulus = cntxt->parms().coeff_modulus();
  for (size_t k = 0; k < ct.size(); ++k) {
    uint64_t* dst_ptr = ct.data(k);

    for (const auto& prime : modulus) {
      // save [N-s, N)
      std::copy_n(dst_ptr + num_coeff - shift, shift, tmp.data());

      // X^i for i \in [0, N-s)
      for (size_t i = num_coeff - shift; i > 0; --i) {
        dst_ptr[i - 1 + shift] = dst_ptr[i - 1];
      }

      // i \n [N-s, N)
      for (size_t i = 0; i < shift; ++i) {
        dst_ptr[i] = seal::util::negate_uint_mod(tmp[i], prime);
      }

      dst_ptr += num_coeff;
    }
  }
}

inline void MulImageUnitInplace(seal::Ciphertext& ct, const seal::SEALContext& context){
    const bool is_ntt = ct.is_ntt_form();
    const size_t degree = ct.poly_modulus_degree();
    seal::Evaluator evaluator(context);
    if (is_ntt) {
        evaluator.transform_from_ntt_inplace(ct);
    }

    // * X^{N/2}
    NegacyclicRightShiftInplace(ct, degree / 2, context);

    if (is_ntt) {
        evaluator.transform_to_ntt_inplace(ct);
    }
}

// A0 \in (1/4, 1)
inline uint64_t recp_lookup_c0(uint64_t index, int m) {
  uint64_t k = 1ULL << m;
  double p = 1 + (double(index) / double(k));
  double A1 = 1.0 / (p * (p + 1.0 / double(k)));
  int32_t scale = m + 3;
  uint64_t mask = (1ULL << scale) - 1;
  uint64_t val = uint64_t(A1 * (1ULL << scale)) & mask;
  return val;
}

// A1 \in (1/2, 1)
inline uint64_t recp_lookup_c1(uint64_t index, int m) {
  uint64_t k = 1ULL << m;
  double p = 1 + (double(index) / double(k));
  double z = (p * (p + (1.0 / double(k))));
  double A1 = ((1.0 / double(k * 2)) + sqrt(z)) / z;
  int32_t scale = 2 * m + 2;
  uint64_t mask = (1ULL << scale) - 1;
  uint64_t val = uint64_t(A1 * (1ULL << scale)) & mask;
  return val;
}

Bert_ckks::Bert_ckks(int party, int port, string address){
    this->party = party;
    this->address = address;
    this->port = port;
    this->io = new sci::NetIO(party == 1 ? nullptr : address.c_str(), port);

    
    this->linear = Linear_ckks(party, io);
    cout << "> Setup Linear OK" << endl;
    
    this->nonlinear = NonLinear(party, address, port+1);
    cout << "> Setup NonLinear OK" << endl;

    this->prune = prune;

    // -------------------------------------------------------------------
    // Streaming preprocess switch. By default we run in "streaming" mode:
    // the BertModel is loaded once, but its expansion into the heavy CKKS
    // pp_1..pp_4 plaintext caches is deferred and done lazily inside each
    // transformer block (see ckks_bert.cpp::*_part1/_attention). After a
    // block consumes its pp_X[layer_id], that entry is released back to
    // SEAL, so peak resident memory stays within ~max(pp_X) instead of
    // sum_layers(sum(pp_X)). To restore the legacy eager behaviour, set
    //   BLB_CKKS_STREAM_PREPROCESS=0
    // (e.g. for tiny models or when you genuinely have RAM > 12 layers x
    // single-layer-peak). BLB_CKKS_PREPROCESS_LAYERS still caps how many
    // layers get processed when in eager mode.
    // -------------------------------------------------------------------
    if (const char* env = std::getenv("BLB_CKKS_STREAM_PREPROCESS")) {
        try {
            int v = std::stoi(env);
            this->streaming_preprocess = (v != 0);
        } catch (...) {
            this->streaming_preprocess = true;
        }
    } else {
        this->streaming_preprocess = true;
    }

    if(party == sci::ALICE){
        cout << "> Loading model weights on server" << endl;
        #ifdef BERT_PERF
        auto t_load_model = high_resolution_clock::now();
        #endif 

        // Default weights dir is now ``mrpc_uniform/`` (scale 2^12, abs-max
        // ~2148 for QKV weights), which matches the input encoding scale
        // produced by ``hf_to_blb.py --scale 12`` and the python ground-truth
        // helper ``scripts/dump_block2_ref.py``. The legacy ``mrpc/`` directory
        // ships values quantized at a much smaller scale (~2^6, abs-max ~34),
        // and silently mixing it with mrpc_uniform inputs (which is what the
        // run scripts pass via ``path=...``) used to make the loaded float
        // weights 64x too small with no error. ``BLB_WEIGHTS_DIR`` overrides
        // this default and also frees the binary from being launched out of
        // ``SCI/tests/bert_large_bolt`` (the relative path is cwd-dependent).
        std::string weights_dir = "../../dataset/quantize/mrpc_uniform/weights_txt/";
        if (const char* env = std::getenv("BLB_WEIGHTS_DIR")) {
            weights_dir = env;
            if (!weights_dir.empty() && weights_dir.back() != '/') {
                weights_dir.push_back('/');
            }
            cout << "> [BLB] BLB_WEIGHTS_DIR override: " << weights_dir << endl;
        }
        this->bm = load_model(weights_dir, NUM_CLASS);
        this->weights_loaded = true;

        // -----------------------------------------------------------------
        // BLB_DELTA_WEIGHT (debug only): replace layer 0 Q/K/V weights with
        // a single-cell delta and zero out their biases. Used by the slot-
        // layout reverse-engineering experiment (scripts/analyze_delta.py)
        // to read off the cross-packed slot <-> (head,row,col) mapping
        // emitted by ``bert_cipher_plain_bsgs`` /
        // ``bert_cipher_cipher_cross_packing``. Math under the override:
        //
        //   W_q[h=0][i=0][k=0] = 1   (int = 1 << 12 at scale 2^12),
        //   else W_q = 0;            (same for W_k, W_v)
        //   b_q = b_k = b_v = 0
        //
        //   => Q[h=0][p][k=0] = H1[p][0],  Q[h=0][p][k!=0] = 0
        //   => Q[h!=0]         = 0  (similar for K, V)
        //   => QK^T[h=0][p,q]  = H1[p][0] * H1[q][0]   (rank-1 outer product)
        //   => QK^T[h!=0]      = 0
        //
        // The C++ diagnostic dumps the full 16384 slot vector for each of
        // the 18 output cts; the python helper finds the H1[p][0] /
        // H1[p][0]*H1[q][0] fingerprints in those slots and reads off the
        // layout.
        // -----------------------------------------------------------------
        if (const char* env_c = std::getenv("BLB_CONST_WEIGHT")) {
            if (env_c[0] && env_c[0] != '0' && this->bm.w_q.size() > 0) {
                int const_v = 1;
                try { const_v = std::stoi(env_c); } catch (...) {}
                const int n_heads  = (int)this->bm.w_q[0].size();
                const int hidden_d = n_heads ? (int)this->bm.w_q[0][0].size() : 0;
                const int head_d   = (n_heads && hidden_d) ? (int)this->bm.w_q[0][0][0].size() : 0;
                const uint64_t const_at_scale = (uint64_t)((int64_t)const_v * ((int64_t)1 << 12));
                cout << "> [BLB] BLB_CONST_WEIGHT=" << const_v
                     << ": overriding layer 0 Q/K/V weights with constant"
                     << " and zero bias. n_heads=" << n_heads
                     << " hidden=" << hidden_d
                     << " head_dim=" << head_d << endl;
                for (int h = 0; h < n_heads; h++) {
                    for (int i = 0; i < hidden_d; i++) {
                        for (int k = 0; k < head_d; k++) {
                            this->bm.w_q[0][h][i][k] = const_at_scale;
                            this->bm.w_k[0][h][i][k] = const_at_scale;
                            this->bm.w_v[0][h][i][k] = const_at_scale;
                        }
                    }
                    for (int k = 0; k < head_d; k++) {
                        this->bm.b_q[0][h][k] = 0;
                        this->bm.b_k[0][h][k] = 0;
                        this->bm.b_v[0][h][k] = 0;
                    }
                }
            }
        }

        if (const char* env_d = std::getenv("BLB_DELTA_WEIGHT")) {
            if (env_d[0] && env_d[0] != '0' && !this->bm.w_q.empty()) {
                const int n_heads  = (int)this->bm.w_q[0].size();
                const int hidden_d = n_heads ? (int)this->bm.w_q[0][0].size() : 0;
                const int head_d   = (n_heads && hidden_d) ? (int)this->bm.w_q[0][0][0].size() : 0;
                auto read_delta_index = [](const char *name, int fallback) {
                    if (const char *env = std::getenv(name)) {
                        if (env[0]) {
                            try { return std::stoi(env); } catch (...) {}
                        }
                    }
                    return fallback;
                };
                const int delta_h = read_delta_index("BLB_DELTA_HEAD", 0);
                const int delta_i = read_delta_index("BLB_DELTA_ROW",  0);
                const int delta_k = read_delta_index("BLB_DELTA_COL",  0);
                const int delta_v = read_delta_index("BLB_DELTA_VALUE", 1);
                cout << "> [BLB] BLB_DELTA_WEIGHT=1: overriding layer 0"
                     << " Q/K/V weights with delta (W[h=" << delta_h
                     << "][i=" << delta_i << "][k=" << delta_k << "]=" << delta_v
                     << ", rest=0;"
                     << " bias=0). n_heads=" << n_heads
                     << " hidden=" << hidden_d
                     << " head_dim=" << head_d << endl;
                const uint64_t delta_at_scale = (uint64_t)((int64_t)delta_v * ((int64_t)1 << 12));
                for (int h = 0; h < n_heads; h++) {
                    for (int i = 0; i < hidden_d; i++) {
                        for (int k = 0; k < head_d; k++) {
                            uint64_t v = (h == delta_h && i == delta_i && k == delta_k)
                                         ? delta_at_scale : (uint64_t)0;
                            this->bm.w_q[0][h][i][k] = v;
                            this->bm.w_k[0][h][i][k] = v;
                            this->bm.w_v[0][h][i][k] = v;
                        }
                    }
                    for (int k = 0; k < head_d; k++) {
                        this->bm.b_q[0][h][k] = 0;
                        this->bm.b_k[0][h][k] = 0;
                        this->bm.b_v[0][h][k] = 0;
                    }
                }
            }
        }

        #ifdef BERT_PERF
        cout << "> [TIMING]: Loading Model takes: " << interval(t_load_model) << "sec" << endl;
        auto t_model_preprocess = high_resolution_clock::now();
        #endif 

        // Always copy the small fixed-point tensors used by nonlinear /
        // pooler / classifier paths; these are cheap (~few MB).
        this->linear.preprocess_layer_misc(this->bm);

        if (this->streaming_preprocess) {
            cout << "> [BLB] Streaming preprocess enabled "
                    "(set BLB_CKKS_STREAM_PREPROCESS=0 to disable). "
                    "pp_*[layer_id] are encoded just-in-time per block "
                    "and released afterwards." << endl;
        } else {
            cout << "> Eager preprocessing all layers up front "
                    "(BLB_CKKS_STREAM_PREPROCESS=0). This may use 10s of GB "
                    "per layer." << endl;
            this->linear.weights_preprocess(this->bm);
        }

        #ifdef BERT_PERF
        cout << "> [TIMING]: Model Preprocessing takes: " << interval(t_model_preprocess) << "sec" << endl;
        #endif 
    }
    c_offline += this->get_comm();
    r_offline += this->get_round();
    cout << "c_offline:" << c_offline << ", r_offline:" << r_offline << endl;
    cout << "> Bert intialized done!" << endl << endl;

    cout << "> Bert_ckks intialized done!" << endl << endl;

}

Bert_ckks::~Bert_ckks() {
    
}


/*
	input: 解密后的明文share，对于server，是r，对于client，是ifft(x)-r，这里r是uniform random, size是poly degree.
	step:
		1. 双方各自做intt，并且从[0,Q]转为了[-Q/2,Q/2]
		2. 将scale变成f, 位宽变成bw, bw与f均是人为定义参数, bw>log2Q
		3. 在输入l-bit, scale是f的情况下，本地进行fft变化
        4. (可选) trunc-reduce，可以先做3，2和4合并一次。
*/
vector<vector<HE_CKKS::scalar_t>> Bert_ckks::ckks_to_mpc(vector<Plaintext> pts, int degree, uint64_t Q, int bit_out, int s_out, HE_CKKS* he, bool half){
    cout << "in ckks_to_mpc, degree, Q, bit_out, s_in, s_out:" << degree << "," << Q << "," << bit_out << ","<< round(log2(pts[0].scale())) << "," << s_out << endl;
    if (blb_env_int("BLB_CKKS2MPC_SYNC", 0) != 0) {
        auto sync_one = [](sci::NetIO *channel) {
            if (channel != nullptr) channel->sync();
        };
        sync_one(this->io);
        if (blb_env_int("BLB_CKKS2MPC_SYNC_ALL_IO", 0) != 0) {
            for (int i = 0; i < kBlbNonlinearMaxThreads; i++) {
                sci::IOPack *pack = nonlinear.iopackArr[i];
                if (pack == nullptr) continue;
                sync_one(pack->io);
                sync_one(pack->io_rev);
                sync_one(pack->io_GC);
            }
        }
        cout << "[BLB CKKS2MPC SYNC] party=" << party
             << " all_io=" << blb_env_int("BLB_CKKS2MPC_SYNC_ALL_IO", 0)
             << endl;
    }
    if (blb_fast_correctness_sim_enabled_basic() &&
        !blb_fast_sim_ckks2mpc_secure_enabled_basic()) {
        const int slots_per_pt = half ? degree : degree / 2;
        vector<vector<HE_CKKS::scalar_t>> y(
            pts.size(), vector<HE_CKKS::scalar_t>(slots_per_pt, 0));

        if (blb_env_flag_basic("BLB_FAST_SIM_CKKS2MPC_IDEAL_DECODE")) {
            const uint64_t mask = blb_mask_for_ell(bit_out);
            double max_abs = 0.0;
            double sum_abs = 0.0;
            long long seen = 0;
            if (party == sci::BOB) {
                for (int i = 0; i < (int)pts.size(); i++) {
                    std::vector<double> decoded =
                        blb_decode_plaintext_slots_for_sim(he, pts[i], degree, half);
                    const int n = std::min(slots_per_pt, (int)decoded.size());
                    for (int j = 0; j < n; j++) {
                        y[i][j] = blb_double_to_fixed_raw(
                            decoded[j], bit_out, s_out) & mask;
                        const double av = std::abs(decoded[j]);
                        max_abs = std::max(max_abs, av);
                        sum_abs += av;
                        seen++;
                    }
                }
            }
            cout << "[BLB FAST SIM] ckks_to_mpc ideal slot decode"
                 << " party=" << party
                 << " pts=" << pts.size()
                 << " slots_per_pt=" << slots_per_pt
                 << " ell=" << bit_out
                 << " scale=" << s_out
                 << " half=" << (half ? 1 : 0)
                 << " bob_decoded_abs_max=" << max_abs
                 << " bob_decoded_abs_mean=" << (seen ? sum_abs / seen : 0.0)
                 << endl;
            return y;
        }

        int s_in_pt = 0;
        if (std::abs(pts[0].scale()) >= 1) {
            s_in_pt = (int)std::round(std::log2(pts[0].scale()));
        }
        int l_FFT = blb_mpc_ext_ell(bit_out);
        if (const char* d = std::getenv("BLB_LFFT_DELTA")) {
            try {
                int delta = std::stoi(d);
                l_FFT = std::min(bit_out + delta, 64);
                if (l_FFT < bit_out) l_FFT = bit_out;
            } catch (...) {}
        }
        int s_fft = blb_ckks2mpc_data_scale(he->fft_scale, s_out);

        const int num_threads = blb_local_threads_for(pts.size());
        vector<vector<std::complex<HE_CKKS::scalar_t>>> x_intt(pts.size());
        #pragma omp parallel for num_threads(num_threads)
        for (int i = 0; i < (int)pts.size(); i++) {
            x_intt[i] = he->ckks_intt(pts[i]);
        }
        const int coeffs_per_pt = (int)x_intt[0].size();
        vector<HE_CKKS::scalar_t> x_ring(
            (size_t)pts.size() * coeffs_per_pt, 0);
        #pragma omp parallel for num_threads(num_threads)
        for (int i = 0; i < (int)pts.size(); i++) {
            for (int j = 0; j < coeffs_per_pt; j++) {
                x_ring[(size_t)i * coeffs_per_pt + j] =
                    blb_public_field_to_ring_raw(
                        x_intt[i][j].real(), Q, l_FFT, s_in_pt, s_fft);
            }
        }

        vector<vector<HE_CKKS::complex_t>> x_decode(pts.size());
        #pragma omp parallel for num_threads(num_threads)
        for (int i = 0; i < (int)pts.size(); i++) {
            x_decode[i].reserve(degree);
            for (int j = 0; j < degree; j++) {
                x_decode[i].push_back(
                    HE_CKKS::complex_t(x_ring[(size_t)i * degree + j], 0));
            }
        }
        const BlbCkks2MpcDecodeMode decode_mode =
            blb_ckks2mpc_decode_mode();
        #pragma omp parallel for num_threads(num_threads)
        for (int i = 0; i < (int)pts.size(); i++) {
            y[i] = blb_ckks_decode_by_mode(
                he, x_decode[i], degree, l_FFT, half, decode_mode);
        }

        const int slot_per_pt = (int)y[0].size();
        const int total_slots = (int)pts.size() * slot_per_pt;
        vector<HE_CKKS::scalar_t> y_flat(total_slots, 0);
        #pragma omp parallel for num_threads(num_threads)
        for (int i = 0; i < (int)pts.size(); i++) {
            memcpy(y_flat.data() + (size_t)i * slot_per_pt,
                   y[i].data(),
                   (size_t)slot_per_pt * sizeof(uint64_t));
        }

        int current_ell = l_FFT;
        int current_scale = s_fft;
        const int scale_shift = std::max(0, s_fft - s_out);
        const int pre_shift_ell = std::min(l_FFT, bit_out + scale_shift);
        if (current_ell > pre_shift_ell) {
            const uint64_t pre_mask = blb_mask_for_ell(pre_shift_ell);
            for (auto &v : y_flat) v &= pre_mask;
            current_ell = pre_shift_ell;
        }
        if (scale_shift > 0) {
            for (auto &v : y_flat) {
                v = blb_rescale_signed_raw(
                    v, current_ell, current_scale, current_ell, s_out);
            }
            current_scale = s_out;
        }
        if (current_ell > bit_out) {
            const uint64_t mask = blb_mask_for_ell(bit_out);
            for (auto &v : y_flat) v &= mask;
            current_ell = bit_out;
        } else if (current_ell < bit_out) {
            for (auto &v : y_flat) {
                v = blb_public_extend_signed_raw(v, current_ell, bit_out);
            }
            current_ell = bit_out;
        }
        if (current_scale < s_out) {
            const int left = s_out - current_scale;
            const uint64_t mask = blb_mask_for_ell(bit_out);
            for (auto &v : y_flat) v = (v << left) & mask;
            current_scale = s_out;
        }

        double max_abs = 0.0;
        double sum_abs = 0.0;
        long long seen = 0;
        if (party == sci::BOB) {
            for (auto v : y_flat) {
                const double av =
                    std::abs(blb_fixed_raw_to_double(v, bit_out, s_out));
                max_abs = std::max(max_abs, av);
                sum_abs += av;
                seen++;
            }
        }
        #pragma omp parallel for num_threads(num_threads)
        for (int i = 0; i < (int)pts.size(); i++) {
            memcpy(y[i].data(),
                   y_flat.data() + (size_t)i * slot_per_pt,
                   (size_t)slot_per_pt * sizeof(uint64_t));
        }
	        cout << "[BLB FAST SIM] ckks_to_mpc plaintext C4"
	             << " party=" << party
	             << " pts=" << pts.size()
	             << " slots_per_pt=" << slot_per_pt
	             << " ell=" << bit_out
	             << " s_in=" << s_in_pt
	             << " s_fft=" << s_fft
	             << " fft_twiddle_scale=" << he->fft_scale
	             << " s_out=" << s_out
	             << " max_data_scale="
	             << blb_env_int("BLB_CKKS2MPC_MAX_DATA_SCALE", 0)
             << " l_FFT=" << l_FFT
             << " half=" << (half ? 1 : 0)
             << " bob_abs_max=" << max_abs
             << " bob_abs_mean=" << (seen ? sum_abs / seen : 0.0)
             << endl;
        return y;
    }
    const bool blb_stage_timing = [] {
        const char *env = std::getenv("BLB_CKKS2MPC_STAGE_TIMING");
        return env && env[0] && env[0] != '0';
    }();
    const char *blb_call_name_env = std::getenv("BLB_CKKS2MPC_CALL_NAME");
    const std::string blb_call_name =
        (blb_call_name_env && blb_call_name_env[0])
            ? std::string(blb_call_name_env)
            : std::string("unnamed");
    auto blb_comm_now = [&]() -> uint64_t {
        uint64_t total_comm = io->counter;
        for (int i = 0; i < blb_nonlinear_counter_threads(); i++) {
            total_comm += nonlinear.iopackArr[i]->get_comm();
        }
        return total_comm;
    };
    auto blb_round_now = [&]() -> uint64_t {
        uint64_t total_round = io->num_rounds;
        uint64_t worker_rounds = 0;
        for (int i = 0; i < blb_nonlinear_counter_threads(); i++) {
            worker_rounds =
                std::max(worker_rounds,
                         nonlinear.iopackArr[i]->get_rounds());
        }
        return total_round + worker_rounds;
    };
    auto blb_stage_start = std::chrono::high_resolution_clock::now();
    uint64_t blb_stage_comm_start = blb_comm_now();
    uint64_t blb_stage_round_start = blb_round_now();
    auto blb_mark_stage = [&](const std::string &stage,
                              int current_ell,
                              int current_scale) {
        if (!blb_stage_timing) return;
        auto now = std::chrono::high_resolution_clock::now();
        uint64_t comm_now = blb_comm_now();
        uint64_t round_now = blb_round_now();
        cout << "[BLB CKKS2MPC STAGE] party=" << party
             << " call=" << blb_call_name
             << " stage=" << stage
             << " seconds="
             << ((now - blb_stage_start).count() / 1e+9)
             << " comm_bytes="
             << (comm_now - blb_stage_comm_start)
             << " rounds="
             << (round_now - blb_stage_round_start)
             << " pts=" << pts.size()
             << " degree=" << degree
             << " Q=" << Q
             << " ell=" << current_ell
             << " scale=" << current_scale
             << endl;
        blb_stage_start = now;
        blb_stage_comm_start = comm_now;
        blb_stage_round_start = round_now;
    };

    // ------------------------------------------------------------------
    // BLB §C.4 field-to-ring conversion -- ``two-precision'' MPC pipeline:
	    //   * s_fft  = the wide-ring data scale used INSIDE the local FFT
	    //              decode.  Standard mode sets this to he->fft_scale.
	    //   * he->fft_scale = fixed-point twiddle precision for the integer FFT.
    //   * s_out  = ``MPC constant scale''  -- the final precision used for
    //                                non-linear ops downstream.
    //
    // Old flow (single-precision):  field_to_ring directly truncated
    // s_in_pt → s_out and emitted bit_out-bit shares; the FFT then ran
    // on bit_out-bit shares at scale s_out.  This concentrated all the
    // SecureML truncation noise at the LOWER (s_out) precision and let
    // the FFT amplify it by sqrt(N) → DC slot 0 picked up an N·½-LSB
    // coherent bias of order 1.0 in slot value when s_out << s_he.
    //
    // New flow (two-precision):
    //   STAGE 1.  Π_Ext^{q, 2^⌈log₂q⌉} (signed s_prime2ring) at the
    //             wide field-domain ring, scale shift s_in_pt → s_fft
    //             in the ⌈log₂q⌉-bit ring, then SiRNN signed-extend
    //             (XTProtocol::s_extend) to ell = l_FFT.
    //             ⇒ shares in Z_{2^l_FFT} at scale s_fft.
    //
	    //   STAGE 2.  Local integer FFT decode at ell = l_FFT.  Twiddles are
	    //             stored at fixed-point scale 2^he->fft_scale and every
	    //             butterfly does (y * r) >> he->fft_scale (per-stage
	    //             SecureML/Wagh probabilistic truncation).  Data scale
	    //             stays s_fft throughout.  The +40-bit l_FFT buffer (cap
    //             at 64 because per-share storage is uint64) absorbs the
    //             O(log N) accumulated wrap noise from the per-stage
    //             truncation.
    //
    //   STAGE 3.  Drop ell from l_FFT to bit_out first, then do the
    //             interactive s_fft -> s_out right_shift inside the final
    //             bit_out ring.  The order matters when s_fft > s_out:
    //             truncation's wrap correction is 2^(ell-shift), so doing
    //             it at ell=l_FFT=64 and then reducing to bit_out would erase
    //             the correction modulo 2^bit_out and leave 2^(bit_out-shift)
    //             outliers.
    //             ⇒ shares in Z_{2^bit_out} at scale s_out.
    //
    // Why move the s_out shift to AFTER the FFT?  The 1/2-LSB SecureML
    // truncation bias is now at scale s_fft (>> s_out), so the FFT
    // amplifies a much smaller bias.  The post-FFT s_fft → s_out shift
    // operates on PER-SLOT values, so its bias is not multiplied by N
    // and the DC outlier seen with the old flow vanishes.
    //
	    // In the standard path s_fft is he->fft_scale, then Stage 3 changes the
	    // post-FFT MPC shares to the caller's requested s_out.
    // ------------------------------------------------------------------

    int s_in_pt;
    if (abs(pts[0].scale())<1){
        s_in_pt = 0;
    }
    else{
        s_in_pt = round(log2(pts[0].scale()));
    }

    if (party == sci::BOB &&
        blb_env_int("BLB_CKKS2MPC_RAW_DECODE_PROBE", 0) != 0) {
        const char *raw_call_name_env = std::getenv("BLB_CKKS2MPC_CALL_NAME");
        const std::string raw_call_name =
            (raw_call_name_env && raw_call_name_env[0])
                ? std::string(raw_call_name_env)
                : std::string("unnamed");
        static std::atomic<unsigned long long> raw_probe_counter{0};
        const unsigned long long call_id = raw_probe_counter.fetch_add(1);
        const int call_limit =
            blb_env_int("BLB_CKKS2MPC_RAW_DECODE_CALL_LIMIT", 6);
        if (call_limit < 0 || call_id < (unsigned long long)call_limit) {
            double max_abs = 0.0;
            double sum_abs = 0.0;
            double min_v = 0.0;
            double max_v = 0.0;
            long long seen = 0;
            for (int i = 0; i < (int)pts.size(); i++) {
                std::vector<double> decoded =
                    blb_decode_plaintext_slots_for_sim(he, pts[i], degree, half);
                for (double v : decoded) {
                    if (seen == 0) {
                        min_v = max_v = v;
                    } else {
                        min_v = std::min(min_v, v);
                        max_v = std::max(max_v, v);
                    }
                    max_abs = std::max(max_abs, std::abs(v));
                    sum_abs += std::abs(v);
                    seen++;
                }
            }
            cout << "[BLB CKKS2MPC RAW DECODE] party=" << party
                 << " call=" << raw_call_name
                 << " call_id=" << call_id
                 << " pts=" << pts.size()
                 << " degree=" << degree
                 << " bit_out=" << bit_out
                 << " s_in=" << s_in_pt
                 << " s_out=" << s_out
                 << " half=" << (half ? 1 : 0)
                 << " decoded_abs_max=" << max_abs
                 << " decoded_abs_mean=" << (seen ? sum_abs / seen : 0.0)
                 << " decoded_min=" << min_v
                 << " decoded_max=" << max_v
                 << endl;
        }
    }

    // Step 1: ckks_intt (NTT → coef form).  Same as before.
    vector<vector<std::complex<HE_CKKS::scalar_t>>> x_intt(pts.size());
    int num_threads = blb_local_threads_for(pts.size());
    #pragma omp parallel for num_threads(num_threads)
    for(int i=0;i<pts.size();i++){
        x_intt[i] = he->ckks_intt(pts[i]);
    }
    const int coeffs_per_pt = (int)x_intt[0].size();
    vector<HE_CKKS::scalar_t> x_intt_flatten_field(
        (size_t)x_intt.size() * coeffs_per_pt);
    #pragma omp parallel for num_threads(num_threads)
    for(int i=0;i<(int)x_intt.size();i++){
        for(int j=0;j<coeffs_per_pt;j++){
            x_intt_flatten_field[(size_t)i * coeffs_per_pt + j] =
                x_intt[i][j].real();
        }
    }
    blb_mark_stage("local_ckks_intt", 0, s_in_pt);

    // l_FFT = wide-ring bitwidth used by Stages 1-3.  Make the extension
    // target explicit; the default is 64 because per-share storage uses
    // uint64_t.  BLB_LFFT_DELTA remains as an opt-in legacy A/B override.
    int l_FFT = blb_mpc_ext_ell(bit_out);
    if (const char* d = std::getenv("BLB_LFFT_DELTA")) {
        try {
            int delta = std::stoi(d);
            l_FFT = std::min(bit_out + delta, 64);
            if (l_FFT < bit_out) l_FFT = bit_out;
        } catch (...) {}
    }

	    // s_fft = data scale used inside the slot FFT.  The twiddle precision is
	    // always HE_CKKS::fft_scale; by default the data scale is the same middle
	    // FFT scale, and the final precision switch happens after the FFT.
	    int s_fft = blb_ckks2mpc_data_scale(he->fft_scale, s_out);
    if (blb_stage_timing) {
        cout << "[BLB CKKS2MPC PARAM] party=" << party
             << " call=" << blb_call_name
             << " bit_out=" << bit_out
             << " l_FFT=" << l_FFT
	             << " s_in=" << s_in_pt
	             << " s_fft=" << s_fft
	             << " fft_twiddle_scale=" << he->fft_scale
	             << " s_out=" << s_out
	             << " data_scale_mode="
	             << (std::getenv("BLB_CKKS2MPC_DATA_SCALE")
	                     ? "forced"
	                     : (blb_env_int("BLB_CKKS2MPC_DATA_SCALE_MAX_WITH_OUTPUT",
	                                    0) != 0
	                            ? "legacy_max_with_output"
	                            : "standard_fft_scale"))
	             << " max_data_scale="
	             << blb_env_int("BLB_CKKS2MPC_MAX_DATA_SCALE", 0)
             << " scale_shift=" << std::max(0, s_fft - s_out)
             << " pre_shift_ell="
             << std::min(l_FFT, bit_out + std::max(0, s_fft - s_out))
             << " half=" << (half ? 1 : 0)
             << endl;
    }

    // STAGE 1: Π_Ext^{q, 2^⌈log₂q⌉} (sign-corrected) + scale shift
    // s_in_pt → s_fft in the ⌈log₂q⌉-bit ring + SiRNN signed-extend to
    // ell = l_FFT.  Output at ell=l_FFT, scale=s_fft.  field_to_ring_thread
    // now supports b_out > b_in by appending the SiRNN s_extend lift
    // after the (in-place) scale shift -- see nonlinear.cpp for details.
    vector<HE_CKKS::scalar_t> x_intt_flatten_wide(x_intt_flatten_field.size());
    nonlinear.field_to_ring(
        blb_mpc_threads_for(x_intt_flatten_field.size()),
        x_intt_flatten_field.data(),
        Q,
        x_intt_flatten_wide.data(),
        x_intt_flatten_field.size(),
        l_FFT,
        s_in_pt,
        s_fft
    );
    blb_mark_stage("field_to_ring_wide", l_FFT, s_fft);

	    // STAGE 2: ckks_decode_int (BLB §C.4 integer FFT with per-stage
	    //          probabilistic truncation) at ell = l_FFT.  Twiddles are
	    // stored at 2^he->fft_scale; the slot data remains at scale s_fft.
	    // Per-party shares stay in Z_{2^l_FFT}.
    vector<vector<HE_CKKS::complex_t>> x_decode(pts.size());
    #pragma omp parallel for num_threads(num_threads)
    for(int i=0;i<(int)pts.size();i++){
        x_decode[i].reserve(degree);
        for(int j=0;j<degree;j++){
            x_decode[i].push_back(HE_CKKS::complex_t(x_intt_flatten_wide[i*degree+j],0));
        }
    }
    blb_mark_stage("local_integer_fft_decode", l_FFT, s_fft);
    vector<vector<HE_CKKS::scalar_t>> y(pts.size());
    // BLB_CKKS2MPC_DECODE selects int, double, or long_double local decode.
    // BLB_USE_INT_FFT=0 remains as the legacy alias for double.
    const BlbCkks2MpcDecodeMode decode_mode = blb_ckks2mpc_decode_mode();
    #pragma omp parallel for num_threads(num_threads)
    for(int i=0;i<(int)pts.size();i++){
        y[i] = blb_ckks_decode_by_mode(
            he, x_decode[i], degree, l_FFT, half, decode_mode);
    }

    // STAGE 3: remove only the statistically-random high extension bits
    //          before truncation.  The truncation still needs the lower
    //          `shift = s_fft-s_out` fractional bits, so the intermediate
    //          ring is bit_out+shift rather than bit_out.  Reducing all the
    //          way to bit_out before right_shift loses real value bits; doing
    //          right_shift directly in ell_ext=64 lets random extension bits
    //          pollute the truncation.
    //          Output: shares in Z_{2^bit_out} at scale s_out.
    int slot_per_pt = (int)y[0].size();
    int total_slots = (int)pts.size() * slot_per_pt;
    vector<HE_CKKS::scalar_t> y_flat(total_slots);
    #pragma omp parallel for num_threads(num_threads)
    for (int i = 0; i < (int)pts.size(); i++) {
        memcpy(y_flat.data() + (size_t)i * slot_per_pt,
               y[i].data(),
               (size_t)slot_per_pt * sizeof(uint64_t));
    }

    int current_ell = l_FFT;
    const int scale_shift = std::max(0, s_fft - s_out);
    const int pre_shift_ell = std::min(l_FFT, bit_out + scale_shift);
    const bool stage3_direct64 =
        blb_env_int("BLB_CKKS2MPC_STAGE3_DIRECT64", 0) != 0;
    if (current_ell > pre_shift_ell && !stage3_direct64) {
        vector<HE_CKKS::scalar_t> y_reduced(total_slots);
        nonlinear.reduce(
            blb_mpc_threads_for(total_slots),
            y_flat.data(),
            y_reduced.data(),
            total_slots,
            current_ell,
            pre_shift_ell,
            s_fft
        );
        y_flat.swap(y_reduced);
        current_ell = pre_shift_ell;
    }
    blb_mark_stage("pre_trunc_reduce", current_ell, s_fft);

    if (scale_shift > 0) {
        vector<HE_CKKS::scalar_t> y_shifted(total_slots);
        nonlinear.right_shift(
            blb_mpc_threads_for(total_slots),
            y_flat.data(),
            scale_shift,
            y_shifted.data(),
            total_slots,
            current_ell,
            s_fft);
        y_flat.swap(y_shifted);
        s_fft = s_out;
    }
    blb_mark_stage("truncate_scale", current_ell, s_fft);

    if (current_ell > bit_out) {
        vector<HE_CKKS::scalar_t> y_reduced(total_slots);
        nonlinear.reduce(
            blb_mpc_threads_for(total_slots),
            y_flat.data(),
            y_reduced.data(),
            total_slots,
            current_ell,
            bit_out,
            s_fft
        );
        y_flat.swap(y_reduced);
        current_ell = bit_out;
    } else if (current_ell < bit_out) {
        vector<HE_CKKS::scalar_t> y_extended(total_slots);
        nonlinear.extend(
            blb_mpc_threads_for(total_slots),
            y_flat.data(),
            y_extended.data(),
            total_slots,
            current_ell,
            bit_out,
            s_fft
        );
        y_flat.swap(y_extended);
        current_ell = bit_out;
    }
    blb_mark_stage("final_ell_align", current_ell, s_fft);

    if (s_fft < s_out) {
        const int left = s_out - s_fft;
        const uint64_t mask_bit_out = (bit_out == 64)
                                          ? ~uint64_t{0}
                                          : ((uint64_t{1} << bit_out) - 1ULL);
        for (int i = 0; i < total_slots; i++) {
            y_flat[i] = (y_flat[i] << left) & mask_bit_out;
        }
        s_fft = s_out;
    }
    blb_mark_stage("scale_up_to_output", current_ell, s_fft);

    // Final canonical mask in case ``reduce'' returns wider data than
    // bit_out (defensive; reduce should already produce bit_out-bit
    // shares).
    {
        uint64_t mask_bit_out = (bit_out == 64) ? ~uint64_t{0}
                                               : ((1ULL << bit_out) - 1ULL);
        for (int i = 0; i < total_slots; i++) y_flat[i] &= mask_bit_out;
    }

    #pragma omp parallel for num_threads(num_threads)
    for (int i = 0; i < (int)pts.size(); i++) {
        memcpy(y[i].data(),
               y_flat.data() + (size_t)i * slot_per_pt,
               (size_t)slot_per_pt * sizeof(uint64_t));
    }

    return y;
}

/*
	input: l-bit, scale是s_in的share, 维度是(x, slot)
    output: scale是s_out的share
	step:
		1. 先编码进复数，进行本地encode
		2. 从(l-bit, s_in)变至(Q，s_out), s_out = ckks的delta，在ntt中会构建RNS，因此预先把位宽Ext至Q，可以避免对每个RNS分量都做Ext
           这里s_out > s_in (41 vs 30)
		3. 本地做ntt
*/
vector<Plaintext> Bert_ckks::mpc_to_ckks(vector<vector<HE_CKKS::scalar_t>> x, int slot, uint64_t Q, int bitwidth, int s_in, int s_out, HE_CKKS* he, bool half, int encode_ell_override, bool known_nonnegative_msb){
    cout << "in mpc_to_ckks, slot, Q, bitwidth, s_in, s_out:" << slot << "," << Q << "," << bitwidth << "," << s_in << "," << s_out << endl;
    bool trace_scales = false;
    if (const char* env = std::getenv("BLB_EWMUL_SCALE_TRACE")) {
        trace_scales = env[0] && env[0] != '0';
    }
    const bool fine_timer =
        blb_env_int("BLB_MPC2CKKS_FINE_TIMER", 0) != 0;
    static std::atomic<unsigned long long> fine_call_counter{0};
    const unsigned long long fine_call_id =
        fine_timer ? fine_call_counter.fetch_add(1) : 0ULL;
    const auto fine_t0 = high_resolution_clock::now();
    auto fine_last = fine_t0;
    auto log2_scale = [](double v) -> double {
        return v > 0.0 ? std::log2(v) : -999.0;
    };
    // step 1
    int poly_degree = slot * 2;
    // cout << "poly_degree:" << poly_degree << endl;
	    int thread_num = blb_local_threads_for(x.size());
	    if (blb_fast_correctness_sim_enabled_basic() &&
            !blb_fast_sim_mpc2ckks_secure_enabled_basic()) {
	        size_t total_slots = 0;
	        for (const auto &row : x) total_slots += row.size();
	        vector<HE_CKKS::scalar_t> flat(total_slots, 0);
        size_t pos = 0;
        const uint64_t in_mask = blb_mask_for_ell(bitwidth);
        for (const auto &row : x) {
            for (auto v : row) flat[pos++] = v & in_mask;
        }
	        FixArray share = nonlinear.fpmath[0]->fix->input(
	            party, (int)total_slots, flat.data(), true, bitwidth, s_in);
	        FixArray pub = nonlinear.fpmath[0]->fix->output(sci::PUBLIC, share);
	        vector<Plaintext> y(x.size());
	        double max_abs = 0.0;
	        double sum_abs = 0.0;
	        long long seen = 0;
	        for (int i = 0; i < pub.size; i++) {
	            const double v =
	                blb_fixed_raw_to_double(pub.data[i], pub.ell, pub.s);
	            max_abs = std::max(max_abs, std::abs(v));
	            sum_abs += std::abs(v);
	            seen++;
	        }

	        const char *public_c3c4_env =
	            std::getenv("BLB_FAST_SIM_MPC2CKKS_PUBLIC_C3C4");
	        const bool public_c3c4_encode =
	            !blb_env_flag_basic("BLB_FAST_SIM_MPC2CKKS_IDEAL_ENCODE") &&
	            (!public_c3c4_env || !public_c3c4_env[0] ||
	             public_c3c4_env[0] != '0');
	        if (!public_c3c4_encode) {
	            std::vector<size_t> row_offsets(x.size(), 0);
	            for (int i = 1; i < (int)x.size(); i++) {
	                row_offsets[i] = row_offsets[i - 1] + x[i - 1].size();
	            }
	            const double he_scale = std::pow(2.0, s_out);
	            for (int i = 0; i < (int)x.size(); i++) {
	                const size_t row_offset = row_offsets[i];
	                if (half) {
	                    std::vector<std::complex<double>> slots(slot);
	                    const int n_real = std::min(slot, (int)x[i].size());
	                    for (int j = 0; j < n_real; j++) {
	                        slots[j].real(blb_fixed_raw_to_double(
	                            pub.data[row_offset + j], pub.ell, pub.s));
	                    }
	                    const int imag_base = slot;
	                    if ((int)x[i].size() > imag_base) {
	                        const int n_imag =
	                            std::min(slot, (int)x[i].size() - imag_base);
	                        for (int j = 0; j < n_imag; j++) {
	                            slots[j].imag(blb_fixed_raw_to_double(
	                                pub.data[row_offset + imag_base + j],
	                                pub.ell, pub.s));
	                        }
	                    }
	                    if (party == sci::BOB) {
	                        he->encoder->encode(slots, he_scale, y[i]);
	                    } else {
	                        std::vector<std::complex<double>> zero_slots(slot);
	                        he->encoder->encode(zero_slots, he_scale, y[i]);
	                    }
	                } else {
	                    std::vector<double> slots(slot, 0.0);
	                    const int n = std::min(slot, (int)x[i].size());
	                    for (int j = 0; j < n; j++) {
	                        slots[j] = blb_fixed_raw_to_double(
	                            pub.data[row_offset + j], pub.ell, pub.s);
	                    }
	                    if (party == sci::BOB) {
	                        he->encoder->encode(slots, he_scale, y[i]);
	                    } else {
	                        std::vector<double> zero_slots(slot, 0.0);
	                        he->encoder->encode(zero_slots, he_scale, y[i]);
	                    }
	                }
	            }
	            cout << "[BLB FAST SIM] mpc_to_ckks public encode"
	                 << " party=" << party
	                 << " payloads=" << x.size()
	                 << " total_slots=" << total_slots
	                 << " bitwidth=" << bitwidth
	                 << " s_in=" << s_in
	                 << " s_out=" << s_out
	                 << " half=" << (half ? 1 : 0)
	                 << " public_abs_max=" << max_abs
	                 << " public_abs_mean=" << (seen ? sum_abs / seen : 0.0)
	                 << endl;
	            return y;
	        }

	        int s_fft_local = blb_env_int("BLB_MPC2CKKS_FFT_SCALE",
	                                      he->fft_scale);
	        int wide_bitwidth = blb_mpc_ext_ell(bitwidth);
	        int slot_ell = bitwidth;
	        int slot_scale = s_in;
	        int encode_ring_ell = bitwidth;
	        if (slot_scale < s_fft_local) {
	            const int min_encode_ell =
	                bitwidth + (s_fft_local - slot_scale);
	            const int requested_encode_ell =
	                encode_ell_override > 0
	                    ? encode_ell_override
	                    : blb_env_int("BLB_MPC2CKKS_ENCODE_ELL", 53);
	            encode_ring_ell = std::min(
	                wide_bitwidth,
	                std::max(min_encode_ell, requested_encode_ell));
	        }
	        vector<HE_CKKS::scalar_t> slot_wide(total_slots, 0);
	        for (int i = 0; i < pub.size; i++) {
	            uint64_t raw = pub.data[i] & blb_mask_for_ell(bitwidth);
	            if (slot_scale < s_fft_local) {
	                raw = blb_rescale_signed_raw(
	                    raw, bitwidth, slot_scale, encode_ring_ell,
	                    s_fft_local);
	            } else if (slot_scale > s_fft_local) {
	                const int down_shift = slot_scale - s_fft_local;
	                raw = blb_public_truncate_reduce_raw(
	                    raw, bitwidth, down_shift);
	                encode_ring_ell = std::max(1, bitwidth - down_shift);
	            } else if (encode_ring_ell > bitwidth) {
	                raw = blb_public_extend_signed_raw(
	                    raw, bitwidth, encode_ring_ell);
	            }
	            slot_wide[i] = raw;
	        }
	        slot_ell = encode_ring_ell;
	        slot_scale = s_fft_local;

	        vector<vector<HE_CKKS::scalar_t>> x_wide(x.size());
	        {
	            size_t pos2 = 0;
	            for (size_t i = 0; i < x.size(); i++) {
	                x_wide[i].resize(x[i].size());
	                for (size_t j = 0; j < x[i].size(); j++) {
	                    x_wide[i][j] = slot_wide[pos2++];
	                }
	            }
	        }

	        const char* use_int_ifft_env =
	            std::getenv("BLB_MPC2CKKS_USE_INT_IFFT");
	        const bool use_int_ifft =
	            use_int_ifft_env && std::string(use_int_ifft_env) != "0";
	        vector<vector<HE_CKKS::scalar_t>> x_ifft(x.size());
	        #pragma omp parallel for num_threads(thread_num)
	        for (int i = 0; i < (int)x.size(); i++) {
	            if (use_int_ifft) {
	                x_ifft[i] = he->ckks_encode_int(
	                    x_wide[i], slot, slot_ell, half);
	            } else {
	                auto x_signed = x_wide[i];
	                if (slot_ell < 64) {
	                    for (auto &v : x_signed) {
	                        v = blb_sign_extend_raw_to_u64(v, slot_ell);
	                    }
	                }
	                x_ifft[i] = he->ckks_encode(x_signed, slot, half);
	            }
	        }

	        auto ctx = he->context->get_context_data(
	            he->context->first_parms_id());
	        auto &parms = ctx->parms();
	        auto &coeff_modulus = parms.coeff_modulus();
	        const size_t coeff_modulus_size = coeff_modulus.size();
	        vector<vector<vector<HE_CKKS::scalar_t>>> residues_by_poly(
	            x.size(),
	            vector<vector<HE_CKKS::scalar_t>>(
	                coeff_modulus_size,
	                vector<HE_CKKS::scalar_t>(poly_degree, 0)));
	        const int coeff_scale = slot_scale;
	        const int coeff_ell = slot_ell;
	        #pragma omp parallel for num_threads(thread_num)
	        for (int pi = 0; pi < (int)x.size(); pi++) {
	            for (size_t limb = 0; limb < coeff_modulus_size; limb++) {
	                const uint64_t p_limb = coeff_modulus[limb].value();
	                for (int j = 0; j < poly_degree; j++) {
	                    uint64_t raw = 0;
	                    int lifted_ell = coeff_ell;
	                    int lifted_scale = coeff_scale;
	                    if (party == sci::BOB) {
	                        raw = x_ifft[pi][j] & blb_mask_for_ell(coeff_ell);
	                        if (lifted_scale > s_out) {
	                            const int down_shift = lifted_scale - s_out;
	                            raw = blb_public_truncate_reduce_raw(
	                                raw, lifted_ell, down_shift);
	                            lifted_ell = std::max(1, lifted_ell - down_shift);
	                            lifted_scale = s_out;
	                        }
	                        __int128 signed_value =
	                            blb_signed_raw_to_i64(raw, lifted_ell);
	                        uint64_t v =
	                            blb_signed_int_mod_prime(signed_value, p_limb);
	                        if (lifted_scale < s_out) {
	                            const uint64_t scale_factor =
	                                blb_pow2_mod(s_out - lifted_scale, p_limb);
	                            v = (uint64_t)(((__uint128_t)v *
	                                            scale_factor) %
	                                           p_limb);
	                        }
	                        residues_by_poly[pi][limb][j] = v;
	                    }
	                }
	            }
	        }
	        #pragma omp parallel for num_threads(thread_num)
	        for (int i = 0; i < (int)x.size(); i++) {
	            he->ckks_ntt_crt(residues_by_poly[i], poly_degree,
	                             std::pow(2.0, s_out), y[i]);
	        }
	        cout << "[BLB FAST SIM] mpc_to_ckks public C3C4 encode"
	             << " party=" << party
	             << " payloads=" << x.size()
	             << " total_slots=" << total_slots
	             << " bitwidth=" << bitwidth
	             << " s_in=" << s_in
	             << " s_fft=" << s_fft_local
	             << " s_out=" << s_out
	             << " encode_ell=" << slot_ell
	             << " limbs=" << coeff_modulus_size
	             << " half=" << (half ? 1 : 0)
	             << " public_abs_max=" << max_abs
	             << " public_abs_mean=" << (seen ? sum_abs / seen : 0.0)
             << endl;
        return y;
    }
    vector<vector<HE_CKKS::scalar_t>> x_ifft(x.size());
    vector<vector<HE_CKKS::scalar_t>> x_ifft2(x.size(),vector<HE_CKKS::scalar_t>(poly_degree,0));
    // cout << "pts.size():" << x.size() << endl;

    // BLB Appendix C.3/C.4 MPC->CKKS conversion.
    //
    // The old path directly ran CKKS IFFT on bitwidth-bit shares and then
    // asked ring_to_field to align both precision and modulus.  That skips
    // the security slack: the IFFT sees structured narrow shares, not fresh
    // shares in Z_{2^{ell+40}}.  The correct order is:
    //   (1) signed lift:   Z_{2^ell} -> Z_{2^{ell+40}} for local encode.
    //   (2) scale in ring: s_in -> s_fft, then local IFFT/encode.
    //   (3) ring_to_field/C.3 converts coefficients into every CKKS CRT limb
    //       and aligns s_fft -> s_out.
    int s_mpc_in = s_in;
    int s_fft_local = blb_env_int("BLB_MPC2CKKS_FFT_SCALE",
                                  he->fft_scale);
    int wide_bitwidth = blb_mpc_ext_ell(bitwidth);
    auto fine_mark = [&](const char *phase, long long items = -1,
                         int ell = -1, int scale = -1,
                         size_t limbs = 0) {
        if (!fine_timer) return;
        const auto now = high_resolution_clock::now();
        const double sec = (now - fine_last).count() / 1e+9;
        const double total = (now - fine_t0).count() / 1e+9;
        cout << "[BLB MPC2CKKS FINE] party=" << party
             << " call=" << fine_call_id
             << " phase=" << phase
             << " seconds=" << sec
             << " total=" << total
             << " payloads=" << x.size()
             << " slot=" << slot
             << " items=" << items
             << " bitwidth=" << bitwidth
             << " s_in=" << s_in
             << " s_fft=" << s_fft_local
             << " s_out=" << s_out
             << " ell=" << ell
             << " scale=" << scale
             << " limbs=" << limbs
             << " half=" << (half ? 1 : 0)
             << endl;
        fine_last = now;
    };

    auto mask_for_bits = [](int bits) -> uint64_t {
        return (bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1ULL);
    };
    size_t slot_share_count = 0;
    for (const auto &row : x) slot_share_count += row.size();
    vector<HE_CKKS::scalar_t> slot_ring(slot_share_count, 0);
    {
        uint64_t in_mask = mask_for_bits(bitwidth);
        size_t pos = 0;
        for (size_t i = 0; i < x.size(); i++) {
            for (size_t j = 0; j < x[i].size(); j++) {
                slot_ring[pos++] = x[i][j] & in_mask;
            }
        }
    }
    fine_mark("slot_input_pack", (long long)slot_share_count, bitwidth, s_in);

    FixArray slot_fix = nonlinear.fpmath[0]->fix->input(
        party, (int)slot_share_count, slot_ring.data(), true,
        bitwidth, s_in);
    fine_mark("slot_fix_input", (long long)slot_share_count, slot_fix.ell,
              slot_fix.s);
    int encode_ring_ell = bitwidth;
	    if (slot_fix.s < s_fft_local) {
	        const int min_encode_ell = bitwidth + (s_fft_local - slot_fix.s);
	        const int requested_encode_ell =
	            encode_ell_override > 0
	            ? encode_ell_override
	            : blb_env_int("BLB_MPC2CKKS_ENCODE_ELL", 53);
        encode_ring_ell = std::min(wide_bitwidth,
                                   std::max(min_encode_ell,
                                            requested_encode_ell));
    }
    std::vector<uint8_t> known_msb_zero;
    uint8_t *slot_msb_hint = nullptr;
    if (known_nonnegative_msb && encode_ring_ell > slot_fix.ell) {
        // Some MPC->CKKS payloads, e.g. LayerNorm sigma/inv-sigma, are
        // mathematically non-negative.  Their sign bit is public and always 0,
        // so signed extension can use the MSB-to-wrap fast path instead of a
        // full wrap comparison without changing the represented secret value.
        known_msb_zero.assign(slot_share_count, 0);
        slot_msb_hint = known_msb_zero.data();
        cout << "[BLB MPC2CKKS] known-nonnegative MSB fast-path enabled"
             << " payloads=" << x.size()
             << " slot=" << slot
             << " items=" << slot_share_count
             << " ell=" << slot_fix.ell
             << "->" << encode_ring_ell
             << endl;
    }
    if (encode_ring_ell > slot_fix.ell) {
        slot_fix.signed_ = true;
        slot_fix = nonlinear.fpmath[0]->fix->extend(
            slot_fix, encode_ring_ell, slot_msb_hint);
    }
    if (slot_fix.s < s_fft_local) {
        slot_fix = nonlinear.fpmath[0]->fix->scale_up(
            slot_fix, encode_ring_ell, s_fft_local);
    } else if (slot_fix.s > s_fft_local) {
        const int down_shift = slot_fix.s - s_fft_local;
        // This is a scale change together with a ring-width drop.  Use the
        // combined truncation protocol so wrap/carry is handled before the
        // smaller ring is formed; right_shift()+reduce() can mis-read the
        // carry on sparse padded lanes.
        slot_fix = nonlinear.fpmath[0]->fix->truncate_reduce(
            slot_fix, down_shift);
        slot_fix.signed_ = true;
    }
    slot_fix.signed_ = true;
    int slot_scale = slot_fix.s;
    fine_mark("slot_scale_align", (long long)slot_share_count, slot_fix.ell,
              slot_fix.s);

    vector<HE_CKKS::scalar_t> slot_wide(slot_share_count, 0);
    memcpy(slot_wide.data(), slot_fix.data,
           slot_share_count * sizeof(HE_CKKS::scalar_t));
    encode_ring_ell = slot_fix.ell;

    vector<vector<HE_CKKS::scalar_t>> x_wide(x.size());
    {
        size_t pos = 0;
        for (size_t i = 0; i < x.size(); i++) {
            x_wide[i].resize(x[i].size());
            for (size_t j = 0; j < x[i].size(); j++) {
                x_wide[i][j] = slot_wide[pos++];
            }
        }
    }
    fine_mark("slot_unflatten", (long long)slot_share_count, encode_ring_ell,
              slot_scale);

    const char* use_int_ifft_env = std::getenv("BLB_MPC2CKKS_USE_INT_IFFT");
    // The integer-IFFT path truncates inside the local CKKS encoder and breaks
    // additive reconstruction of MPC shares in slot space.  The double FFT
    // path preserves the linearity needed by BLB C.3/C.4; keep the integer
    // path as an explicit opt-in diagnostic only.
    const bool use_int_ifft =
        use_int_ifft_env && std::string(use_int_ifft_env) != "0";
    if (trace_scales) {
        cout << "[BLB MPC2CKKS SCALE] C3/C4 pipeline ell=" << bitwidth
             << " -> local_ifft_ell=" << encode_ring_ell
             << " -> ring_to_field_ext=" << wide_bitwidth
             << " s_mpc=" << s_mpc_in
             << " -> s_fft=" << s_fft_local
             << " -> s_he=" << s_out
             << " local_integer_ifft=" << (use_int_ifft ? 1 : 0) << endl;
    }

    #pragma omp parallel for num_threads(thread_num)
    for(int i=0;i<x.size();i++){
        if (use_int_ifft) {
            x_ifft[i] = he->ckks_encode_int(
                x_wide[i], slot, encode_ring_ell, half);
        } else {
            x_ifft[i] = he->ckks_encode(x_wide[i], slot, half);
        }
    }
    fine_mark("local_ifft_encode", (long long)x_ifft.size() * poly_degree,
              encode_ring_ell, slot_scale);
    if (trace_scales) {
        cout << "[BLB MPC2CKKS SCALE] after local IFFT payload scale=2^"
             << slot_scale << " ell=" << encode_ring_ell << endl;
    }
    // cout << "encode ok" << endl;
    // uint8_t* msb_x = new uint8_t[x_ifft[0].size()];
    // for(int i=0;i<x_ifft.size();i++){
    //     // TODO, now is fake trunc
    //     nonlinear.fpmath[0]->fix->trunc->truncate_with_lsb(x_ifft[i].size(), x_ifft[i].data(), x_ifft2[i].data(),
    //                      1, bitwidth, true,
    //                      msb_x);
    // }
    // cout << "trunc comm:" << get_comm() << endl;
    // cout << "trunc round:" << get_round() << endl;
    // cout<<"step 1 done" << endl;
    // step 2
    const int ifft_coeffs_per_pt = (int)x_ifft[0].size();
    vector<HE_CKKS::scalar_t> x_intt_flatten_field(
        x_ifft.size() * ifft_coeffs_per_pt);
    vector<HE_CKKS::scalar_t> x_intt_flatten_ring(
        x_ifft.size() * ifft_coeffs_per_pt);
    #pragma omp parallel for num_threads(thread_num)
    for(int i=0;i<(int)x_ifft.size();i++){
        for(int j=0;j<ifft_coeffs_per_pt;j++){
            x_intt_flatten_ring[(size_t)i * ifft_coeffs_per_pt + j] =
                x_ifft[i][j];
        }
    }
    fine_mark("flatten_ifft_coeffs",
              (long long)x_intt_flatten_ring.size(), encode_ring_ell,
              slot_scale);
    int coeff_scale = slot_scale;
    if (trace_scales) {
        cout << "[BLB MPC2CKKS SCALE] before ring_to_field ring_ell="
             << encode_ring_ell << " ring_to_field_ext=" << wide_bitwidth
             << " coeff_scale=2^" << coeff_scale
             << " target field/plain scale=2^" << s_out << endl;
    }

    // Multi-prime CKKS chains need CRT-aware MPC->HE conversion.  A single
    // uint64 `Q` cannot represent the full coefficient modulus product; using
    // `he->get_Q()` (the low 64-bit limb/window) and then decomposing that
    // value across all CRT primes makes Alice and Bob disagree modulo every
    // prime except the chosen window.  Convert the ring shares separately into
    // each coefficient prime and write those residues directly into the
    // plaintext RNS limbs before NTT.
    {
        auto ctx = he->context->get_context_data(he->context->first_parms_id());
        auto &parms = ctx->parms();
        auto &coeff_modulus = parms.coeff_modulus();
        const size_t coeff_modulus_size = coeff_modulus.size();
        if (coeff_modulus_size > 1) {
            const int total_coeffs = (int)x_intt_flatten_ring.size();
            vector<vector<vector<HE_CKKS::scalar_t>>> residues_by_poly(
                x.size(),
                vector<vector<HE_CKKS::scalar_t>>(
                    coeff_modulus_size,
                    vector<HE_CKKS::scalar_t>(poly_degree, 0)));
            fine_mark("crt_residue_alloc", (long long)total_coeffs,
                      encode_ring_ell, coeff_scale, coeff_modulus_size);
            cout << "[BLB MPC2CKKS CRT] multi-prime conversion: limbs="
                 << coeff_modulus_size
                 << " coeffs=" << total_coeffs
                 << " ell=" << encode_ring_ell
                 << " ell_ext=" << wide_bitwidth
                 << " s_in=" << coeff_scale << " s_out=" << s_out << endl;

            // BLB Appendix C.3 converts one ring sharing into a field
            // sharing.  For a CKKS RNS plaintext all CRT limbs must represent
            // the SAME ring share, reduced modulo different primes.  Calling
            // ring_to_field independently for each prime while it performs a
            // fresh Pi_Ext creates different random extended shares per limb;
            // the resulting plaintext is not a consistent CRT encoding.
            //
            // Default path: lift once in Z_{2^ell_ext}, then reduce that one
            // lifted share to every CKKS coefficient prime.
            //
            // BLB_MPC2CKKS_NO_FIELD_EXT=1 path: use the IFFT working ring as
            // the ring-to-field ring directly.  This is useful for Block3:
            // the slots are at MPC scale 2^13, the integer IFFT works at
            // 2^25, while the HE graph starts at 2^40.  Extending again to
            // 64 and treating that extension as part of ring-to-field ties
            // the field conversion to a local precision alignment that can
            // exceed the uint64 share budget.  In this mode the only ring
            // extension before C.3 is the one already used to make the IFFT
            // accurate; scale 2^25 -> 2^40 is applied in each Z_q limb after
            // the deterministic ring-to-field reduction.
            const bool no_field_ext =
                blb_env_int("BLB_MPC2CKKS_NO_FIELD_EXT", 0) != 0;
            const bool skip_ring_to_field_offset =
                blb_env_int("BLB_MPC2CKKS_SKIP_OFFSET", 0) != 0;
            const bool interactive_crt_ring_to_field =
                blb_env_int("BLB_MPC2CKKS_INTERACTIVE_CRT", 0) != 0;
            const char *exact_r2f_env =
                std::getenv("BLB_MPC2CKKS_EXACT_RING2FIELD");
            bool exact_ring_to_field =
                exact_r2f_env
                    ? (blb_env_int("BLB_MPC2CKKS_EXACT_RING2FIELD", 0) != 0)
                    : false;
            const bool auto_exact_ring_to_field =
                !exact_r2f_env &&
                blb_env_int("BLB_MPC2CKKS_AUTO_EXACT_RING2FIELD", 0) != 0 &&
                !skip_ring_to_field_offset;
            if (auto_exact_ring_to_field) {
                int exact_ell = encode_ring_ell;
                if (coeff_scale > s_out) {
                    exact_ell -= (coeff_scale - s_out);
                }
                if (exact_ell > 0 && exact_ell < 64) {
                    exact_ring_to_field = true;
                    cout << "[BLB MPC2CKKS CRT] auto exact-ring2field=1"
                         << " ell=" << exact_ell
                         << " encode_ell=" << encode_ring_ell
                         << " coeff_scale=2^" << coeff_scale
                         << " he_scale=2^" << s_out
                         << endl;
                } else {
                    cout << "[BLB MPC2CKKS CRT] auto exact-ring2field=0"
                         << " reason=ell_limit"
                         << " ell=" << exact_ell
                         << " encode_ell=" << encode_ring_ell
                         << " coeff_scale=2^" << coeff_scale
                         << " he_scale=2^" << s_out
                         << endl;
                }
            }
            if (interactive_crt_ring_to_field) {
                cout << "[BLB MPC2CKKS CRT] using interactive ring_to_field "
                     << "per RNS limb" << endl;
                for (size_t limb = 0; limb < coeff_modulus_size; limb++) {
                    const uint64_t p_limb = coeff_modulus[limb].value();
                    vector<HE_CKKS::scalar_t> field_limb(total_coeffs, 0);
                    nonlinear.ring_to_field(
                        blb_mpc_threads_for(total_coeffs),
                        x_intt_flatten_ring.data(), p_limb,
                        field_limb.data(), total_coeffs, encode_ring_ell,
                        coeff_scale, s_out);
                    for (int pi = 0; pi < (int)x.size(); pi++) {
                        for (int j = 0; j < poly_degree; j++) {
                            residues_by_poly[pi][limb][j] =
                                field_limb[(size_t)pi * poly_degree + j];
                        }
                    }
                    if (trace_scales) {
                        cout << "[BLB MPC2CKKS CRT] interactive limb "
                             << limb
                             << " p_bits=" << std::log2((double)p_limb)
                             << " p=" << p_limb
                             << " ring_ell=" << encode_ring_ell
                             << " ring_scale=2^" << coeff_scale
                             << " he_scale=2^" << s_out
                             << " first=" << field_limb[0] << endl;
                    }
                }
                fine_mark("interactive_ring_to_field_limb_loop",
                          (long long)total_coeffs, encode_ring_ell,
                          coeff_scale, coeff_modulus_size);
                vector<Plaintext> y(x.size());
                #pragma omp parallel for num_threads(thread_num)
                for(int i=0;i<(int)x.size();i++){
                    he->ckks_ntt_crt(residues_by_poly[i], poly_degree,
                                     pow(2, s_out), y[i]);
                }
                fine_mark("interactive_ckks_ntt_crt",
                          (long long)x.size() * poly_degree,
                          encode_ring_ell, s_out, coeff_modulus_size);
                if (trace_scales && !y.empty()) {
                    auto yctx = he->context->get_context_data(y[0].parms_id());
                    cout << "[BLB MPC2CKKS SCALE] plaintext after "
                         << "interactive ckks_ntt_crt"
                         << " level=" << (yctx ? (long)yctx->chain_index() : -1L)
                         << " q_bits=" << (yctx ? (long)yctx->total_coeff_modulus_bit_count() : -1L)
                         << " scale=2^" << log2_scale(y[0].scale())
                         << " raw_scale=" << y[0].scale() << endl;
                }
                return y;
            }
            BlbParallelCrtMeta crt_meta = blb_fill_crt_residues_parallel(
                nonlinear, party, x_intt_flatten_ring, poly_degree,
                encode_ring_ell, coeff_scale, s_out, wide_bitwidth,
                coeff_modulus, exact_ring_to_field, no_field_ext,
                skip_ring_to_field_offset, residues_by_poly);
            const int lifted_ell = crt_meta.lifted_ell;
            const int lifted_scale = crt_meta.lifted_scale;
            if (exact_ring_to_field) {
                cout << "[BLB MPC2CKKS CRT] exact ring_to_field parallel: "
                     << "subtract 2^ell*(wrap+sign), ell=" << lifted_ell
                     << " scale=2^" << lifted_scale
                     << " limbs=" << coeff_modulus_size << endl;
            }
            if ((std::getenv("BLB_VERIFY_LN_PART2") &&
                 std::getenv("BLB_VERIFY_LN_PART2")[0] &&
                 std::getenv("BLB_VERIFY_LN_PART2")[0] != '0') ||
                trace_scales) {
                for (size_t limb = 0; limb < coeff_modulus_size; limb++) {
                    const uint64_t p_limb = coeff_modulus[limb].value();
                    cout << "[BLB MPC2CKKS CRT] limb " << limb
                         << " p_bits=" << std::log2((double)p_limb)
                         << " p=" << p_limb
                         << " no_field_ext=" << (no_field_ext ? 1 : 0)
                         << " exact_r2f=" << (exact_ring_to_field ? 1 : 0)
                         << " skip_offset=" << (skip_ring_to_field_offset ? 1 : 0)
                         << " ring_ell=" << lifted_ell
                         << " ring_scale=2^" << lifted_scale
                         << " he_scale=2^" << s_out
                         << " first=" << crt_meta.first_limb_values[limb]
                         << endl;
                }
            }
            fine_mark("parallel_coeff_crt_fill", total_coeffs, lifted_ell,
                      lifted_scale, coeff_modulus_size);
            vector<Plaintext> y(x.size());
            #pragma omp parallel for num_threads(thread_num)
            for(int i=0;i<(int)x.size();i++){
                he->ckks_ntt_crt(residues_by_poly[i], poly_degree,
                                 pow(2, s_out), y[i]);
            }
            fine_mark("ckks_ntt_crt", (long long)x.size() * poly_degree,
                      lifted_ell, s_out, coeff_modulus_size);
            if (trace_scales && !y.empty()) {
                auto yctx = he->context->get_context_data(y[0].parms_id());
                cout << "[BLB MPC2CKKS SCALE] plaintext after ckks_ntt_crt"
                     << " level=" << (yctx ? (long)yctx->chain_index() : -1L)
                     << " q_bits=" << (yctx ? (long)yctx->total_coeff_modulus_bit_count() : -1L)
                     << " scale=2^" << log2_scale(y[0].scale())
                     << " raw_scale=" << y[0].scale() << endl;
            }
            return y;
        }
    }
    // cout << "num ops:"  << x_intt_flatten_ring.size() << endl;
    nonlinear.ring_to_field(
        blb_mpc_threads_for(x_intt_flatten_ring.size()),
        x_intt_flatten_ring.data(), Q, x_intt_flatten_field.data(),
        x_intt_flatten_ring.size(), encode_ring_ell, coeff_scale, s_out);
    fine_mark("single_ring_to_field",
              (long long)x_intt_flatten_ring.size(), encode_ring_ell,
              coeff_scale, 1);
    // ----------------------------------------------------------------
    // BLB-CRT fix: ``ring_to_field`` returns each share in ``[0, Q)``
    // where Q = he->get_Q() is the LOWEST CRT prime ~ 2^60. The
    // downstream ``ckks_ntt`` then CRT-decomposes each value across
    // *all* primes p_j of the ciphertext modulus chain via
    //   destination[i + j*N] = barrett_reduce_64(v, p_j).
    // For j=0 (p_0 == Q) this is the correct CRT digit of either
    // (a) the unsigned integer v itself, or
    // (b) the signed integer v - Q (because v == (v - Q) mod p_0).
    // For j>=1, however, those two integers differ mod p_j, and
    // ckks_ntt picks (a) -- treating v as a raw uint64 -- so the
    // multi-prime CRT is INCONSISTENT and the encoded plaintext
    // does NOT represent the signed value (v - Q) the BLB protocol
    // intended. Empirically this corrupts add_plain results to
    // ~Q_full/2 magnitude (decoded ~10^89 in slot domain on the BERT
    // 6-prime chain), see [VERIFY-LN] log.
    //
    // Fix: lift the share into the signed window [-Q/2, Q/2) BEFORE
    // ckks_ntt sees it. For v >= Q/2 we store ``(int64_t)(v - Q)``
    // (i.e. negative, with the high bit set in uint64 two's
    // complement). ckks_ntt's ``is_negative = (int64_t)v < 0`` path
    // then performs CRT consistently for the SIGNED integer,
    // yielding ``-(Q - v) mod p_j`` for every j.  This matches what
    // the round-trip test sees -- it works there only because its
    // single-prime context (coeff_modulus_size == 1) hides the bug.
    //
    // Note: Q can be larger than INT64_MAX when he->get_Q() returns a
    // single 64-bit CRT product/window for a deep chain.  Do not cast Q
    // itself to int64_t; convert the negative branch as -(Q - v), whose
    // magnitude is < Q/2 and fits the signed window used by ckks_ntt.
    // ----------------------------------------------------------------
    {
        const uint64_t Q_half = Q >> 1;
        size_t lifted = 0;
        uint64_t max_before = 0, max_after_abs = 0;
        for (size_t k = 0; k < x_intt_flatten_field.size(); k++) {
            uint64_t v = x_intt_flatten_field[k];
            if (v > max_before) max_before = v;
            if (v >= Q_half) {
                uint64_t mag = Q - v;
                int64_t signed_v = -static_cast<int64_t>(mag);
                x_intt_flatten_field[k] = (uint64_t)signed_v;
                if (mag > max_after_abs) max_after_abs = mag;
                lifted++;
            } else {
                if (v > max_after_abs) max_after_abs = v;
            }
        }
        if (const char* env = std::getenv("BLB_VERIFY_LN_PART2")) {
            if (env[0] && env[0] != '0') {
                cout << "[BLB-CRT] mpc_to_ckks(party=" << party
                     << ") sign-correct: Q=" << Q
                     << " Q/2=" << Q_half
                     << " lifted=" << lifted
                     << " / " << x_intt_flatten_field.size()
                     << " max_before_uint=" << max_before
                     << " max_after_abs_signed=" << max_after_abs << endl;
            }
        }
    }
    fine_mark("single_sign_correct",
              (long long)x_intt_flatten_field.size(), encode_ring_ell,
              s_out, 1);
    // cout << "step 2 done" << endl;
    // step 3
    vector<vector<HE_CKKS::scalar_t>> x_encode(poly_degree);
    // #pragma omp parallel for
    for(int i=0;i<x.size();i++){
        for(int j=0;j<poly_degree;j++){
            x_encode[i].push_back(x_intt_flatten_field[i*poly_degree+j]);
        }
    }
    fine_mark("single_encode_vector_build",
              (long long)x_intt_flatten_field.size(), encode_ring_ell,
              s_out, 1);
    vector<Plaintext> y(x.size());
    #pragma omp parallel for num_threads(thread_num)
    for(int i=0;i<x.size();i++){
        he->ckks_ntt(x_encode[i],poly_degree,pow(2,s_out),y[i]);
    }
    fine_mark("single_ckks_ntt", (long long)x.size() * poly_degree,
              encode_ring_ell, s_out, 1);
    if (trace_scales && !y.empty()) {
        auto ctx = he->context->get_context_data(y[0].parms_id());
        cout << "[BLB MPC2CKKS SCALE] plaintext after ckks_ntt"
             << " level=" << (ctx ? (long)ctx->chain_index() : -1L)
             << " q_bits=" << (ctx ? (long)ctx->total_coeff_modulus_bit_count() : -1L)
             << " scale=2^" << log2_scale(y[0].scale())
             << " raw_scale=" << y[0].scale() << endl;
    }
    
    // cout << "mpc_to_ckks done" << endl;
    return y;
}

// // evaluate input^2, 输入输出均是mpc share, use CKKS in default
// FixArray Bert_ckks::element_wise_square(int32_t dim, FixArray input){
//     int bitwidth = input.ell; //bw
//     int s = input.s;
//     cout << "in element_wise_square, bitwidth, s:" << bitwidth << "," << s << endl;
//     cout << "should be 0! comm:" << this->get_comm() << ", round:" << this->get_round() << endl;
//     linear.set_HE(poly_modulus_degree,vector<int>{bitwidth, s, bitwidth}, s);
//     c_offline += this->get_comm();
//     r_offline += this->get_round();
//     cout << "c_offline:" << c_offline << ", r_offline:" << r_offline << endl;
//     if (dim!=input.size){
//         cout << "Error: input size does not match" << endl;
//         return input;
//     }
//     uint64_t slot_count = poly_modulus_degree / 2;
//     uint64_t num_cts = dim / slot_count;
//     cout << "slot_count:" << slot_count << endl;
//     cout << "num_cts:" << num_cts << endl;
//     vector<vector<HE_CKKS::scalar_t>> vec(num_cts);
//     vector<Plaintext> pts;
//     vector<Ciphertext> cts(num_cts);
//     vector<Plaintext> output_pts(num_cts);
//     for(int i = 0; i < num_cts; i++){
//         Plaintext pt;
//         Ciphertext ct;
//         for(int j = 0; j < slot_count; ++j){
//             vec[i].push_back(input.data[i*slot_count + j]);
//         }
//     }
//     cout << "Q:" << linear.he->get_Q() << endl;
//     this->get_comm();
//     this->get_round();
//     pts = mpc_to_ckks(vec, slot_count, linear.he->get_Q(), bitwidth, s, s);
//     cout << "mpc_to_ckks comm:" << this->get_comm() << endl;
//     cout << "mpc_to_ckks round:" << this->get_round() << endl;
//     cout << "pts.size():" << pts.size() << endl;
//     vector<Ciphertext> half_cts(num_cts/2);
//     // Alice is server, Bob is client
//     if (party == sci::BOB) {
//         for(size_t i=0;i<num_cts;i++){
//             Ciphertext ct;
//             linear.he->encryptor->encrypt(pts[i], ct);
//             cts[i] = ct;
//             if(i<num_cts/2){
//                 half_cts[i] = ct;
//             }
//         }
//         cout << "client send_encrypted_vector" << endl;
// 		// simulate x+y*j optimization, reduce input comm by half
//         // send half_cts instead of cts
// 		send_encrypted_vector(io, half_cts);
// 		// send_encrypted_vector(io, cts);
// 		// vector<Ciphertext> share_client(dim);
// 		recv_encrypted_vector(linear.he->context, io, cts);
//         for(int i=0;i<num_cts;i++){
//             linear.he->decryptor->decrypt(cts[i], output_pts[i]);
//         }
// 	}
//     else{
//         // receive half_cts instead of cts
//         recv_encrypted_vector(linear.he->context, io, half_cts);
//         for(int i=0;i<half_cts.size();i++){
//             seal::Ciphertext ct1;
//             seal::Ciphertext tmp;
//             // x + y*j => x - y*j
//             linear.he->evaluator->complex_conjugate(half_cts[i], *linear.he->gal_keys, tmp);
//             // x + y*j - (x - y*j)*
//             // - 2 * y*j
//             linear.he->evaluator->sub(tmp, half_cts[i], ct1);
//             // - 2 * y*j => 2*y
//             MulImageUnitInplace(ct1, *linear.he->context);
//             // x + y*j + (x - y*j) => 2*x
//             linear.he->evaluator->add_inplace(half_cts[i], tmp);
//             cts[i] = half_cts[i];
//             cts[i+half_cts.size()] = ct1;
//         }
//         linear.he->print_parameters(linear.he->context->get_context_data(cts[0].parms_id())->parms());
//         for(int i=0;i<cts.size();i++){
//             linear.he->evaluator->add_plain_inplace(cts[i], pts[i]);
//             linear.he->evaluator->square_inplace(cts[i]);
//             RelinKeys* relin_keys = linear.he->relin_keys;
//             linear.he->evaluator->relinearize_inplace(cts[i], *relin_keys);
//             linear.he->evaluator->rescale_to_next_inplace(cts[i]);
//         }
//         PRG128 prg;
//         /*
//             生成r并计算x-r，这一过程极为复杂，暂时令r=0
//         */
//         vector<uint64_t> r(dim,0);
//         // prg.random_mod_p<uint64_t>(r.data(), dim, linear.he->get_Q());
//         cout << "server send_encrypted_vector" << endl;
//         send_encrypted_vector(io, cts);
//         for(int i=0;i<num_cts;i++){
//             vector<double> pod_matrix(poly_modulus_degree/2, 0.0);
//             Plaintext tmp;
//             linear.he->encoder->encode(pod_matrix, cts[i].parms_id(), cts[i].scale(), tmp);
//             output_pts[i] = tmp;
//         }
//     }
//     linear.he->print_parameters(linear.he->context->get_context_data(cts[0].parms_id())->parms());
//     vector<vector<HE_CKKS::scalar_t>> output_vector;
//     cout << "send and receive comm:" << this->get_comm() << endl;
//     cout << "send and receive round:" << this->get_round() << endl;
//     output_vector = ckks_to_mpc(output_pts, poly_modulus_degree, linear.he->get_Q(cts[0]), bitwidth, s);
//     cout << "ckks_to_mpc comm:" << this->get_comm() << endl;
//     cout << "ckks_to_mpc round:" << this->get_round() << endl;
//     FixArray output(party, dim, input.signed_, bitwidth, s);
//     for(int i = 0; i < num_cts; i++){
//         for(int j = 0; j < slot_count; ++j){
//             output.data[i*slot_count + j] = output_vector[i][j];
//         }
//     }
//     cout << "element_wise_square done" << endl;
//     return output;
// }

// // evaluate input^2, 输入输出均是mpc share, use BFV in default
// FixArray Bert_ckks::element_wise_square_bfv(int32_t dim, FixArray input){
//     int bitwidth = input.ell; //bw
//     int s = input.s;
//     cout << "in element_wise_square, bitwidth, s:" << bitwidth << "," << s << endl;
//     cout << "should be 0! comm:" << this->get_comm() << ", round:" << this->get_round() << endl;
//     linear.set_HE_bfv(poly_modulus_degree,vector<int>{bitwidth, s, bitwidth}, bitwidth+s);
//     c_offline += this->get_comm();
//     r_offline += this->get_round();
//     cout << "c_offline:" << c_offline << ", r_offline:" << r_offline << endl;
//     if (dim!=input.size){
//         cout << "Error: input size does not match" << endl;
//         return input;
//     }
//     uint64_t slot_count = poly_modulus_degree / 2;
//     uint64_t num_cts = dim / slot_count;
//     cout << "slot_count:" << slot_count << endl;
//     cout << "num_cts:" << num_cts << endl;
//     vector<vector<HE_CKKS::scalar_t>> vec(num_cts);
//     vector<Plaintext> pts;
//     vector<Ciphertext> cts(num_cts);
//     vector<Plaintext> output_pts(num_cts);
//     for(int i = 0; i < num_cts; i++){
//         Plaintext pt;
//         Ciphertext ct;
//         for(int j = 0; j < slot_count; ++j){
//             vec[i].push_back(input.data[i*slot_count + j]);
//         }
//     }
//     cout << "Q:" << linear.he->get_Q() << endl;
//     this->get_comm();
//     this->get_round();
//     pts = mpc_to_ckks(vec, slot_count, linear.he->get_Q(), bitwidth, s, s);
//     cout << "mpc_to_ckks comm:" << this->get_comm() << endl;
//     cout << "mpc_to_ckks round:" << this->get_round() << endl;
//     cout << "pts.size():" << pts.size() << endl;
//     vector<Ciphertext> half_cts(num_cts/2);
//     // Alice is server, Bob is client
//     if (party == sci::BOB) {
//         for(size_t i=0;i<num_cts;i++){
//             Ciphertext ct;
//             linear.he->encryptor->encrypt(pts[i], ct);
//             cts[i] = ct;
//             if(i<num_cts/2){
//                 half_cts[i] = ct;
//             }
//         }
//         cout << "client send_encrypted_vector" << endl;
// 		// simulate x+y*j optimization, reduce input comm by half
//         // send half_cts instead of cts
// 		send_encrypted_vector(io, half_cts);
// 		// send_encrypted_vector(io, cts);
// 		// vector<Ciphertext> share_client(dim);
// 		recv_encrypted_vector(linear.he->context, io, cts);
//         for(int i=0;i<num_cts;i++){
//             linear.he->decryptor->decrypt(cts[i], output_pts[i]);
//         }
// 	}
//     else{
//         // receive half_cts instead of cts
//         recv_encrypted_vector(linear.he->context, io, half_cts);
//         for(int i=0;i<half_cts.size();i++){
//             seal::Ciphertext ct1;
//             seal::Ciphertext tmp;
//             // x + y*j => x - y*j
//             linear.he->evaluator->complex_conjugate(half_cts[i], *linear.he->gal_keys, tmp);
//             // x + y*j - (x - y*j)*
//             // - 2 * y*j
//             linear.he->evaluator->sub(tmp, half_cts[i], ct1);
//             // - 2 * y*j => 2*y
//             MulImageUnitInplace(ct1, *linear.he->context);
//             // x + y*j + (x - y*j) => 2*x
//             linear.he->evaluator->add_inplace(half_cts[i], tmp);
//             cts[i] = half_cts[i];
//             cts[i+half_cts.size()] = ct1;
//         }
//         linear.he->print_parameters(linear.he->context->get_context_data(cts[0].parms_id())->parms());
//         for(int i=0;i<cts.size();i++){
//             linear.he->evaluator->add_plain_inplace(cts[i], pts[i]);
//             linear.he->evaluator->square_inplace(cts[i]);
//             RelinKeys* relin_keys = linear.he->relin_keys;
//             linear.he->evaluator->relinearize_inplace(cts[i], *relin_keys);
//             linear.he->evaluator->rescale_to_next_inplace(cts[i]);
//         }
//         PRG128 prg;
//         /*
//             生成r并计算x-r，这一过程极为复杂，暂时令r=0
//         */
//         vector<uint64_t> r(dim,0);
//         // prg.random_mod_p<uint64_t>(r.data(), dim, linear.he->get_Q());
//         cout << "server send_encrypted_vector" << endl;
//         send_encrypted_vector(io, cts);
//         for(int i=0;i<num_cts;i++){
//             vector<double> pod_matrix(poly_modulus_degree/2, 0.0);
//             Plaintext tmp;
//             linear.he->encoder->encode(pod_matrix, cts[i].parms_id(), cts[i].scale(), tmp);
//             output_pts[i] = tmp;
//         }
//     }
//     linear.he->print_parameters(linear.he->context->get_context_data(cts[0].parms_id())->parms());
//     vector<vector<HE_CKKS::scalar_t>> output_vector;
//     cout << "send and receive comm:" << this->get_comm() << endl;
//     cout << "send and receive round:" << this->get_round() << endl;
//     output_vector = ckks_to_mpc(output_pts, poly_modulus_degree, linear.he->get_Q(cts[0]), bitwidth, s);
//     cout << "ckks_to_mpc comm:" << this->get_comm() << endl;
//     cout << "ckks_to_mpc round:" << this->get_round() << endl;
//     FixArray output(party, dim, input.signed_, bitwidth, s);
//     for(int i = 0; i < num_cts; i++){
//         for(int j = 0; j < slot_count; ++j){
//             output.data[i*slot_count + j] = output_vector[i][j];
//         }
//     }
//     cout << "element_wise_square done" << endl;
//     return output;
// }


/*
    evaluate gelu poly, 输入输出均是mpc share
    ax^4+bx^3+cx^2+dx+e+0.5x
    a = 0.020848611754127593
    b = -0.18352506127082727
    c = 0.5410550166368381
    d = -0.03798164612714154
    e = 0.001620808531841547
*/ 
vector<Ciphertext> Bert_ckks::eval_gelu_poly(vector<Ciphertext> poly1, HE_CKKS* he, int layer_id){
    const int gelu_degree = blb_gelu_degree_for_layer(layer_id);
    const BlbGeluCoeffConfig gelu_coeff =
        blb_gelu_coeffs_for_degree(gelu_degree);
    BlbGeluScalePlan gelu_plan =
        blb_gelu_scale_plan_for_degree(gelu_degree);
    const bool block5_fused_stage = blb_fused_block5_enabled(layer_id);
    if (block5_fused_stage) {
        blb_apply_block5_fused_scale_plan(gelu_plan);
    }
    auto block5_stage_env_int = [&](const char *name, int fallback) {
        return block5_fused_stage ? blb_env_int(name, fallback) : fallback;
    };
    double cons_list[] = {
        blb_poly_coeff_at(gelu_coeff.positive, 4),
        blb_poly_coeff_at(gelu_coeff.positive, 3),
        blb_poly_coeff_at(gelu_coeff.positive, 2),
        blb_poly_coeff_at(gelu_coeff.positive, 1) - 0.5,
        blb_poly_coeff_at(gelu_coeff.positive, 0)
    };
    int num_cts = poly1.size();
    int poly_modulus_degree = he->poly_modulus_degree;
    int slot_num = poly_modulus_degree / 2;
    if (blb_block5_strict_graph_enabled_basic()) {
        const int input_scale_log =
            block5_stage_env_int("BLB_BLOCK5_GELU_INPUT_SCALE",
                                 gelu_plan.gelu_input_scale);
        const int power_scale_log =
            block5_stage_env_int("BLB_BLOCK5_GELU_POWER_SCALE",
                                 gelu_plan.gelu_power_scale);
        const int lift_scale_log =
            block5_stage_env_int("BLB_BLOCK5_GELU_LIFT_SCALE",
                                 gelu_plan.gelu_lift_scale);
        const int coeff_scale_log =
            block5_stage_env_int("BLB_BLOCK5_GELU_COEFF_SCALE",
                                 gelu_plan.gelu_coeff_scale);
        const int term_scale_log =
            block5_stage_env_int("BLB_BLOCK5_GELU_TERM_SCALE",
                                 gelu_plan.gelu_term_scale > 0
                                     ? gelu_plan.gelu_term_scale
                                     : 2 * power_scale_log + coeff_scale_log);
        const int output_scale_log =
            block5_stage_env_int("BLB_BLOCK5_GELU_OUT_SCALE",
                                 gelu_plan.gelu_out_scale);
        const char* branch_env = std::getenv("BLB_BLOCK5_GELU_SIGN_BRANCHES");
        const bool emit_sign_branches =
            !(branch_env && branch_env[0] == '0');
        vector<Ciphertext> output_cts(emit_sign_branches ? 2 * num_cts
                                                         : num_cts);
        double plain_encode_seconds = 0.0;
        auto dump_ct = [&](const Ciphertext &ct, const std::string &tag) {
            if (const char* env = std::getenv("BLB_CKKS_DEBUG_DUMP")) {
                if (!env[0] || env[0] == '0') return;
            } else {
                return;
            }
            Plaintext pt_dbg;
            vector<double> dec(slot_num, 0.0);
            he->decryptor->decrypt(ct, pt_dbg);
            he->encoder->decode(pt_dbg, dec);
            double absmx = 0.0, sm = 0.0;
            for (double v : dec) {
                if (std::abs(v) > absmx) absmx = std::abs(v);
                sm += v;
            }
            cout << "[DBG-HE block5 gelu strict] " << tag
                 << " lvl=" << ct.coeff_modulus_size()
                 << " scale=2^" << log2(ct.scale())
                 << " abs-max=" << absmx
                 << " mean=" << (sm / dec.size())
                 << " slots[0..7]=";
            for (int j = 0; j < 8; j++) {
                cout << (j ? "," : "") << dec[j];
            }
            cout << endl;
        };
        auto encode_constant = [&](double value, parms_id_type parms_id,
                                   int scale_log) {
            vector<double> slots(slot_num, value);
            Plaintext pt;
            auto t_plain = high_resolution_clock::now();
            he->encoder->encode(slots, parms_id, std::pow(2.0, scale_log),
                                pt);
            double seconds =
                (high_resolution_clock::now() - t_plain).count() / 1e+9;
#pragma omp atomic
            plain_encode_seconds += seconds;
            return pt;
        };
        auto lift_to_square_scale = [&](const Ciphertext &base) {
            Ciphertext lifted = base;
            Plaintext one_pt =
                encode_constant(1.0, lifted.parms_id(), lift_scale_log);
            he->evaluator->multiply_plain_inplace(lifted, one_pt);
            lifted.scale() = std::pow(2.0, 2 * power_scale_log);
            return lifted;
        };
        auto coeff_term_no_rescale = [&](const Ciphertext &base,
                                         double coeff) {
            Ciphertext term = base;
            Plaintext coeff_pt =
                encode_constant(coeff, term.parms_id(), coeff_scale_log);
            he->evaluator->multiply_plain_inplace(term, coeff_pt);
            term.scale() = std::pow(2.0, term_scale_log);
            return term;
        };
        auto coeff_term_rescale = [&](const Ciphertext &base, double coeff) {
            Ciphertext term = base;
            Plaintext coeff_pt =
                encode_constant(coeff, term.parms_id(), coeff_scale_log);
            he->evaluator->multiply_plain_inplace(term, coeff_pt);
            he->evaluator->rescale_to_next_inplace(term);
            term.scale() = std::pow(2.0, output_scale_log);
            return term;
        };
        auto real_align_scale = [&](Ciphertext &ct, int target_log,
                                    const std::string &tag, bool verbose) {
            const int curr =
                (int)std::llround(std::log2(ct.scale()));
            if (curr == target_log) return;
            auto ctx = he->context->get_context_data(ct.parms_id());
            if (!ctx) {
                cerr << "[BLB block5 GeLU strict] " << tag
                     << " missing parms context for scale align" << endl;
                std::exit(1);
            }
            if (curr < target_log) {
                const int lift_log = target_log - curr;
                if (lift_log > 60) {
                    cerr << "[BLB block5 GeLU strict] " << tag
                         << " cannot direct-lift from 2^" << curr
                         << " to 2^" << target_log << endl;
                    std::exit(1);
                }
                Plaintext one_pt =
                    encode_constant(1.0, ct.parms_id(), lift_log);
                he->evaluator->multiply_plain_inplace(ct, one_pt);
                ct.scale() = std::pow(2.0, target_log);
                if (verbose) {
                    cout << "[BLB block5 GeLU strict] " << tag
                         << " all-one direct lift: 2^" << curr
                         << " + 2^" << lift_log
                         << " -> 2^" << target_log
                         << " level=" << ct.coeff_modulus_size()
                         << endl;
                }
                return;
            }
            auto next_ctx = ctx->next_context_data();
            if (!next_ctx) {
                cerr << "[BLB block5 GeLU strict] " << tag
                     << " cannot rescale: no next parms level"
                     << " current=2^" << curr
                     << " target=2^" << target_log << endl;
                std::exit(1);
            }
            const int drop_bits =
                (int)ctx->total_coeff_modulus_bit_count() -
                (int)next_ctx->total_coeff_modulus_bit_count();
            const int lift_log = target_log + drop_bits - curr;
            if (lift_log < 0 || lift_log > 60) {
                cerr << "[BLB block5 GeLU strict] " << tag
                     << " cannot form all-one lift+rescale"
                     << " current=2^" << curr
                     << " target=2^" << target_log
                     << " drop_bits=" << drop_bits
                     << " lift=2^" << lift_log << endl;
                std::exit(1);
            }
            if (lift_log > 0) {
                Plaintext one_pt =
                    encode_constant(1.0, ct.parms_id(), lift_log);
                he->evaluator->multiply_plain_inplace(ct, one_pt);
            }
            he->evaluator->rescale_to_next_inplace(ct);
            ct.scale() = std::pow(2.0, target_log);
            if (verbose) {
                cout << "[BLB block5 GeLU strict] " << tag
                     << " all-one lift+rescale: 2^" << curr
                     << " + 2^" << lift_log
                     << " - drop" << drop_bits
                     << " -> 2^" << target_log
                     << " level=" << ct.coeff_modulus_size()
                     << endl;
            }
        };

        const bool exact_degree1_graph =
            (gelu_degree == 1 && gelu_plan.exact_graph);

        if (exact_degree1_graph) {
            cout << "[BLB block5 GeLU strict] layer=" << layer_id
                 << " degree=1 exact graph: x=2^" << input_scale_log
                 << ", coeff=2^" << coeff_scale_log
                 << ", ct*pt -> rescale -> 2^" << output_scale_log
                 << endl;
            const bool debug_gelu =
                std::getenv("BLB_CKKS_DEBUG_DUMP") &&
                std::getenv("BLB_CKKS_DEBUG_DUMP")[0] &&
                std::getenv("BLB_CKKS_DEBUG_DUMP")[0] != '0';
            const int gelu_work_items =
                emit_sign_branches ? 2 * num_cts : num_cts;
            const int gelu_he_threads =
                blb_he_core_threads_for_basic("BLB_BLOCK5_GELU_HE_THREADS",
                                              gelu_work_items);
            cout << "[BLB HE THREADS] block5_gelu_degree1_strict threads="
                 << gelu_he_threads
                 << " requested=" << gelu_he_threads
                 << " omp_max=" << blb_omp_max_threads_basic()
                 << " num_cts=" << num_cts
                 << " work_items=" << gelu_work_items
                 << " sign_branches=" << (emit_sign_branches ? 1 : 0)
                 << " debug=" << (debug_gelu ? 1 : 0) << endl;
#pragma omp parallel for num_threads(gelu_he_threads) schedule(dynamic) \
    if(gelu_he_threads > 1)
            for (int work = 0; work < gelu_work_items; work++) {
                const bool neg = emit_sign_branches && work >= num_cts;
                const int i = neg ? (work - num_cts) : work;
                Ciphertext x = poly1[i];
                x.scale() = std::pow(2.0, input_scale_log);
                Ciphertext branch =
                    coeff_term_rescale(
                        x,
                        blb_poly_coeff_at(neg ? gelu_coeff.negative
                                               : gelu_coeff.positive,
                                           1));
                Plaintext c0_pt =
                    encode_constant(blb_poly_coeff_at(neg ? gelu_coeff.negative
                                                          : gelu_coeff.positive,
                                                      0),
                                    branch.parms_id(),
                                    output_scale_log);
                he->evaluator->add_plain_inplace(branch, c0_pt);
                output_cts[neg ? i + num_cts : i] = branch;
            }
            if (debug_gelu && num_cts > 0) {
                dump_ct(output_cts[0], "gelu_degree1_pos_out ct0");
                if (emit_sign_branches) {
                    dump_ct(output_cts[num_cts],
                            "gelu_degree1_neg_out ct0");
                }
            }
            cout << "[BLB BLOCK5 OFFLINE] phase=gelu_plain_encode_offline_reusable"
                 << " seconds=" << plain_encode_seconds << endl;
            cout << "eval_gelu_poly done" << endl;
            return output_cts;
        }

        cout << "[BLB block5 GeLU strict] layer=" << layer_id
             << " degree=" << gelu_degree
             << " fused_stage=" << (block5_fused_stage ? 1 : 0)
             << " x=2^" << input_scale_log
             << ", x2 " << (2 * input_scale_log)
             << "->rescale->2^" << power_scale_log
             << ", x/x2 lift=2^" << lift_scale_log
             << ", coeff=2^" << coeff_scale_log
             << ", term=2^" << term_scale_log
             << ", final rescale->2^" << output_scale_log
             << endl;

        const bool debug_gelu =
            std::getenv("BLB_CKKS_DEBUG_DUMP") &&
            std::getenv("BLB_CKKS_DEBUG_DUMP")[0] &&
            std::getenv("BLB_CKKS_DEBUG_DUMP")[0] != '0';
        const int gelu_he_threads =
            blb_he_core_threads_for_basic("BLB_BLOCK5_GELU_HE_THREADS",
                                          num_cts);
        cout << "[BLB HE THREADS] block5_gelu_poly_strict threads="
             << gelu_he_threads
             << " requested=" << gelu_he_threads
             << " omp_max=" << blb_omp_max_threads_basic()
             << " num_cts=" << num_cts
             << " debug=" << (debug_gelu ? 1 : 0) << endl;
        Ciphertext dbg_x2, dbg_x3, dbg_x4;
        bool dbg_power_ready = false;
#pragma omp parallel for num_threads(gelu_he_threads) schedule(dynamic) \
    if(gelu_he_threads > 1)
        for (int i = 0; i < num_cts; i++) {
            Ciphertext x = poly1[i];
            x.scale() = std::pow(2.0, input_scale_log);

            Ciphertext x2;
            he->evaluator->square(x, x2);
            he->evaluator->relinearize_inplace(x2, *he->relin_keys);
            he->evaluator->rescale_to_next_inplace(x2);
            real_align_scale(x2, power_scale_log,
                             "gelu_x2_l" + std::to_string(layer_id),
                             debug_gelu && i == 0);

            Ciphertext x_at_x2 = x;
            real_align_scale(x_at_x2, power_scale_log,
                             "gelu_x_branch_l" +
                                 std::to_string(layer_id),
                             debug_gelu && i == 0);
            if (x_at_x2.parms_id() != x2.parms_id()) {
                he->evaluator->mod_switch_to_inplace(x_at_x2,
                                                     x2.parms_id());
            }
            x_at_x2.scale() = std::pow(2.0, power_scale_log);

            Ciphertext x3;
            he->evaluator->multiply(x2, x_at_x2, x3);
            he->evaluator->relinearize_inplace(x3, *he->relin_keys);
            x3.scale() = std::pow(2.0, 2 * power_scale_log);

            Ciphertext x4;
            he->evaluator->square(x2, x4);
            he->evaluator->relinearize_inplace(x4, *he->relin_keys);
            x4.scale() = std::pow(2.0, 2 * power_scale_log);

            Ciphertext x_lift = lift_to_square_scale(x_at_x2);
            Ciphertext x2_lift = lift_to_square_scale(x2);

            Ciphertext t4 = coeff_term_no_rescale(
                x4, blb_poly_coeff_at(gelu_coeff.positive, 4));
            Ciphertext t3 = coeff_term_no_rescale(
                x3, blb_poly_coeff_at(gelu_coeff.positive, 3));
            Ciphertext t2 = coeff_term_no_rescale(
                x2_lift, blb_poly_coeff_at(gelu_coeff.positive, 2));
            Ciphertext t1 =
                coeff_term_no_rescale(
                    x_lift, blb_poly_coeff_at(gelu_coeff.positive, 1));

            he->evaluator->add(t4, t3, output_cts[i]);
            he->evaluator->add_inplace(output_cts[i], t2);
            he->evaluator->add_inplace(output_cts[i], t1);
            Plaintext c0_pt =
                encode_constant(blb_poly_coeff_at(gelu_coeff.positive, 0),
                                output_cts[i].parms_id(),
                                term_scale_log);
            he->evaluator->add_plain_inplace(output_cts[i], c0_pt);
            he->evaluator->rescale_to_next_inplace(output_cts[i]);
            output_cts[i].scale() = std::pow(2.0, output_scale_log);

            if (emit_sign_branches) {
                Ciphertext n4 = coeff_term_no_rescale(
                    x4, blb_poly_coeff_at(gelu_coeff.negative, 4));
                Ciphertext n3 = coeff_term_no_rescale(
                    x3, blb_poly_coeff_at(gelu_coeff.negative, 3));
                Ciphertext n2 = coeff_term_no_rescale(
                    x2_lift, blb_poly_coeff_at(gelu_coeff.negative, 2));
                Ciphertext n1 =
                    coeff_term_no_rescale(
                        x_lift, blb_poly_coeff_at(gelu_coeff.negative, 1));
                Ciphertext neg_branch;
                he->evaluator->add(n4, n3, neg_branch);
                he->evaluator->add_inplace(neg_branch, n2);
                he->evaluator->add_inplace(neg_branch, n1);
                Plaintext c0_neg_pt =
                    encode_constant(blb_poly_coeff_at(gelu_coeff.negative, 0),
                                    neg_branch.parms_id(),
                                    term_scale_log);
                he->evaluator->add_plain_inplace(neg_branch, c0_neg_pt);
                he->evaluator->rescale_to_next_inplace(neg_branch);
                neg_branch.scale() = std::pow(2.0, output_scale_log);
                output_cts[i + num_cts] = neg_branch;
            }

            if (debug_gelu && i == 0) {
                dbg_x2 = x2;
                dbg_x3 = x3;
                dbg_x4 = x4;
                dbg_power_ready = true;
            }
        }
        if (debug_gelu && num_cts > 0) {
            if (dbg_power_ready) {
                dump_ct(dbg_x2, "x2 ct0");
                dump_ct(dbg_x3, "x3 ct0");
                dump_ct(dbg_x4, "x4 ct0");
            }
            dump_ct(output_cts[0], "gelu_poly_pos_out ct0");
            if (emit_sign_branches) {
                dump_ct(output_cts[num_cts],
                        "gelu_poly_neg_out ct0");
            }
        }
        cout << "[BLB BLOCK5 OFFLINE] phase=gelu_plain_encode_offline_reusable"
             << " seconds=" << plain_encode_seconds << endl;
        cout << "eval_gelu_poly done" << endl;
        return output_cts;
    }
    const char* block5_plan_env = std::getenv("BLB_BLOCK5_SCALE_PLAN");
    const bool use_block5_scale_plan =
        !(block5_plan_env && block5_plan_env[0] == '0');
    if (use_block5_scale_plan) {
        const int power_scale_log = blb_env_int("BLB_BLOCK5_GELU_POWER_SCALE", 60);
        const int coeff_scale_log = blb_env_int("BLB_BLOCK5_GELU_COEFF_SCALE", 36);
        const int output_scale_log = blb_env_int("BLB_BLOCK5_GELU_OUT_SCALE", 60);
        const char* lift_env = std::getenv("BLB_BLOCK5_GELU_LIFT_OUTPUT");
        const bool lift_output_scale =
            lift_env && lift_env[0] && lift_env[0] != '0';
        const char* branch_env = std::getenv("BLB_BLOCK5_GELU_SIGN_BRANCHES");
        const bool emit_sign_branches =
            !(branch_env && branch_env[0] == '0');
        vector<Ciphertext> output_cts(emit_sign_branches ? 2 * num_cts
                                                         : num_cts);
        auto dump_ct = [&](const Ciphertext &ct, const std::string &tag) {
            if (const char* env = std::getenv("BLB_CKKS_DEBUG_DUMP")) {
                if (!env[0] || env[0] == '0') return;
            } else {
                return;
            }
            Plaintext pt_dbg;
            vector<double> dec(slot_num, 0.0);
            he->decryptor->decrypt(ct, pt_dbg);
            he->encoder->decode(pt_dbg, dec);
            double absmx = 0.0, sm = 0.0;
            for (double v : dec) {
                if (std::abs(v) > absmx) absmx = std::abs(v);
                sm += v;
            }
            cout << "[DBG-HE block5 gelu] " << tag
                 << " lvl=" << ct.coeff_modulus_size()
                 << " scale=2^" << log2(ct.scale())
                 << " abs-max=" << absmx
                 << " mean=" << (sm / dec.size())
                 << " slots[0..7]=";
            for (int j = 0; j < 8; j++) {
                cout << (j ? "," : "") << dec[j];
            }
            cout << endl;
        };
        auto rescale_to = [&](Ciphertext &ct, int target_log) {
            he->evaluator->rescale_to_next_inplace(ct);
            ct.scale() = std::pow(2.0, target_log);
        };
        auto scale_up_to = [&](Ciphertext &ct, int target_log) {
            int curr = (int)std::llround(std::log2(ct.scale()));
            if (curr >= target_log) {
                ct.scale() = std::pow(2.0, target_log);
                return;
            }
            auto ctx = he->context->get_context_data(ct.parms_id());
            int q_bits = ctx ? (int)ctx->total_coeff_modulus_bit_count() : 0;
            int effective_target = target_log;
            if (q_bits > 0 && effective_target >= q_bits) {
                effective_target = std::max(curr, q_bits - 2);
                cout << "[BLB block5 GeLU] clamp output scale target 2^"
                     << target_log << " to 2^" << effective_target
                     << " at lvl=" << ct.coeff_modulus_size()
                     << " (q_bits=" << q_bits
                     << ") to satisfy SEAL scale bounds" << endl;
            }
            if (curr >= effective_target) {
                ct.scale() = std::pow(2.0, effective_target);
                return;
            }
            vector<double> ones(slot_num, 1.0);
            Plaintext one_pt;
            he->encoder->encode(ones, ct.parms_id(),
                                std::pow(2.0, effective_target - curr),
                                one_pt);
            he->evaluator->multiply_plain_inplace(ct, one_pt);
            ct.scale() = std::pow(2.0, effective_target);
        };
        auto coeff_term = [&](Ciphertext base, double coeff) {
            vector<double> coeff_slots(slot_num, coeff);
            Plaintext coeff_pt;
            he->encoder->encode(coeff_slots, base.parms_id(),
                                std::pow(2.0, coeff_scale_log), coeff_pt);
            he->evaluator->multiply_plain_inplace(base, coeff_pt);
            rescale_to(base, coeff_scale_log);
            return base;
        };

        cout << "[BLB block5 GeLU] scale plan: x 2^"
             << log2(poly1[0].scale())
             << ", x2/x3/x4 ct*ct -> 2^" << power_scale_log
             << ", coeff scale 2^" << coeff_scale_log
             << ", natural output scale 2^" << coeff_scale_log
             << (lift_output_scale
                 ? (", lift output to 2^" + std::to_string(output_scale_log))
                 : ", keep natural output scale for CKKS->MPC")
             << endl;

        for (int i = 0; i < num_cts; i++) {
            Ciphertext x = poly1[i];
            x.scale() = std::pow(2.0, power_scale_log);

            Ciphertext x2;
            he->evaluator->square(x, x2);
            he->evaluator->relinearize_inplace(x2, *he->relin_keys);
            rescale_to(x2, power_scale_log);

            Ciphertext x_at_x2 = x;
            he->evaluator->mod_switch_to_inplace(x_at_x2, x2.parms_id());
            x_at_x2.scale() = x2.scale();

            Ciphertext x3;
            he->evaluator->multiply(x2, x_at_x2, x3);
            he->evaluator->relinearize_inplace(x3, *he->relin_keys);
            rescale_to(x3, power_scale_log);

            Ciphertext x4;
            he->evaluator->square(x2, x4);
            he->evaluator->relinearize_inplace(x4, *he->relin_keys);
            rescale_to(x4, power_scale_log);

            Ciphertext x_term = x;
            he->evaluator->mod_switch_to_inplace(x_term, x3.parms_id());
            x_term.scale() = std::pow(2.0, power_scale_log);
            Ciphertext x2_term = x2;
            he->evaluator->mod_switch_to_inplace(x2_term, x3.parms_id());
            x2_term.scale() = std::pow(2.0, power_scale_log);
            x3.scale() = std::pow(2.0, power_scale_log);
            x4.scale() = std::pow(2.0, power_scale_log);

            // BOLT/SCI's GeLU polynomial is p(|x|) + 0.5*x on the
            // inner interval, and max(x,0) outside it.  HE cannot take
            // abs(x), so emit two polynomial branches and let MPC mux by
            // sign before the |x|<2.7 mux:
            //   x>=0: p(x)  + 0.5*x
            //   x<0 : p(-x) + 0.5*x
            Ciphertext t4 = coeff_term(x4, cons_list[0]);
            Ciphertext t3 = coeff_term(x3, cons_list[1]);
            Ciphertext t2 = coeff_term(x2_term, cons_list[2]);
            Ciphertext t1 = coeff_term(x_term, cons_list[3] + 0.5);

            he->evaluator->add(t4, t3, output_cts[i]);
            he->evaluator->add_inplace(output_cts[i], t2);
            he->evaluator->add_inplace(output_cts[i], t1);

            vector<double> c0_slots(slot_num, cons_list[4]);
            Plaintext c0_pt;
            he->encoder->encode(c0_slots, output_cts[i].parms_id(),
                                output_cts[i].scale(), c0_pt);
            he->evaluator->add_plain_inplace(output_cts[i], c0_pt);
            if (emit_sign_branches) {
                Ciphertext n4 = coeff_term(x4, cons_list[0]);
                Ciphertext n3 = coeff_term(x3, -cons_list[1]);
                Ciphertext n2 = coeff_term(x2_term, cons_list[2]);
                Ciphertext n1 = coeff_term(x_term, -cons_list[3] + 0.5);
                Ciphertext neg_branch;
                he->evaluator->add(n4, n3, neg_branch);
                he->evaluator->add_inplace(neg_branch, n2);
                he->evaluator->add_inplace(neg_branch, n1);
                Plaintext c0_neg_pt;
                he->encoder->encode(c0_slots, neg_branch.parms_id(),
                                    neg_branch.scale(), c0_neg_pt);
                he->evaluator->add_plain_inplace(neg_branch, c0_neg_pt);
                output_cts[i + num_cts] = neg_branch;
            }
            // At this point the polynomial is at the natural coefficient
            // scale (2^36 by the BLB Block5 plan) and usually has only one
            // 60-bit prime left.  Lifting the label to 2^58/2^60 here makes
            // the CKKS decode range roughly [-2, 2], so valid GeLU values
            // around 4 wrap by one modulus and appear as value-4.  Keep the
            // natural scale for the CKKS->MPC handoff; the next MPC->CKKS
            // transition is responsible for aligning to the FFN2 HE scale.
            if (lift_output_scale) {
                scale_up_to(output_cts[i], output_scale_log);
            }

            if (i == 0) {
                dump_ct(x2, "x2 ct0");
                dump_ct(x3, "x3 ct0");
                dump_ct(x4, "x4 ct0");
                dump_ct(output_cts[i], "gelu_poly_pos_out ct0");
                if (emit_sign_branches) {
                    dump_ct(output_cts[i + num_cts],
                            "gelu_poly_neg_out ct0");
                }
            }
        }
        cout << "eval_gelu_poly done" << endl;
        return output_cts;
    }
    vector<Ciphertext> poly4(num_cts),poly3(num_cts),poly2(num_cts), output_cts(num_cts);
    // 先计算x,x^2,x^3,x^4，再对齐它们的level和scale
    // he->print_parameters(he->context->get_context_data(poly1[0].parms_id())->parms());

    // encode weight once
    vector<double> scale_up(slot_num, 1);
    Plaintext scale_up1, scale_up2, scale_up3;
    Ciphertext util_ct,util_ct2;
    {
        util_ct = poly1[0];
        util_ct.scale() = pow(util_ct.scale(),2);
        he->evaluator->rescale_to_next_inplace(util_ct);
        util_ct.scale() = pow(util_ct.scale(),2);
        he->evaluator->rescale_to_next_inplace(util_ct);

        util_ct2 = poly1[0];
        he->evaluator->mod_switch_to_next_inplace(util_ct2);
        he->evaluator->mod_switch_to_next_inplace(util_ct2);
        util_ct2.scale() = util_ct2.scale()*pow(2,12+he->he_scale);
        he->evaluator->rescale_to_next_inplace(util_ct2);
        he->evaluator->rescale_to_next_inplace(util_ct2);
    }
    he->encoder->encode(scale_up, util_ct.parms_id(), pow(2,12), scale_up1);
    he->encoder->encode(scale_up, util_ct.parms_id(), pow(2,8), scale_up2);
    he->encoder->encode(scale_up, util_ct.parms_id(), pow(2,4), scale_up3);

    // encode cons_list
    vector<Plaintext> cons_pts(5);
    vector<double> cons_matrix4(slot_num, cons_list[0]);
    vector<double> cons_matrix3(slot_num, cons_list[1]);
    vector<double> cons_matrix2(slot_num, cons_list[2]);
    vector<double> cons_matrix1(slot_num, cons_list[3]);
    vector<double> cons_matrix0(slot_num, cons_list[4]);
    vector<double> cons_matrix(slot_num, 0.5);
    he->encoder->encode(cons_matrix4, util_ct.parms_id(), pow(2,he->he_scale), cons_pts[0]);
    he->encoder->encode(cons_matrix3, util_ct.parms_id(), pow(2,he->he_scale), cons_pts[1]);
    he->encoder->encode(cons_matrix2, util_ct.parms_id(), pow(2,he->he_scale), cons_pts[2]);
    he->encoder->encode(cons_matrix1, util_ct.parms_id(), pow(2,he->he_scale), cons_pts[3]);
    he->encoder->encode(cons_matrix0, util_ct2.parms_id(), util_ct2.scale(), cons_pts[4]);
    auto start = high_resolution_clock::now();
    // start computation
    cout << "num_cts:" << num_cts << endl;
    #pragma omp parallel for
    for(int i=0;i<num_cts;i++){
        he->evaluator->square(poly1[i], poly2[i]);
        he->evaluator->relinearize_inplace(poly2[i], *he->relin_keys);
        he->evaluator->rescale_to_next_inplace(poly2[i]);
        he->evaluator->square(poly2[i], poly4[i]);
        he->evaluator->relinearize_inplace(poly4[i], *he->relin_keys);
        he->evaluator->rescale_to_next_inplace(poly4[i]);
        // cout << "part1 ok" << endl;
        he->evaluator->mod_switch_to_next_inplace(poly1[i]);
        he->evaluator->multiply(poly2[i], poly1[i], poly3[i]);
        he->evaluator->relinearize_inplace(poly3[i], *he->relin_keys);
        he->evaluator->rescale_to_next_inplace(poly3[i]);
        
        he->evaluator->mod_switch_to_next_inplace(poly1[i]);
        he->evaluator->mod_switch_to_next_inplace(poly2[i]);
        he->evaluator->multiply_plain_inplace(poly1[i], scale_up1);
        he->evaluator->multiply_plain_inplace(poly2[i], scale_up2);
        he->evaluator->multiply_plain_inplace(poly3[i], scale_up3);
        // poly1[i].scale() = poly3[i].scale();
        // poly2[i].scale() = poly3[i].scale();
        // poly4[i].scale() = poly3[i].scale();
    }
    // he->print_parameters(he->context->get_context_data(poly2[0].parms_id())->parms());
    // he->print_parameters(he->context->get_context_data(poly3[0].parms_id())->parms());
    // he->print_parameters(he->context->get_context_data(poly4[0].parms_id())->parms());
    cout << "poly1~4 scale:" << endl;
    cout << log2(poly1[0].scale()) << "," << poly1[0].scale() << endl;
    cout << log2(poly2[0].scale()) << "," << poly2[0].scale() << endl;
    cout << log2(poly3[0].scale()) << "," << poly3[0].scale() << endl;
    cout << log2(poly4[0].scale()) << "," << poly4[0].scale() << endl;
    cout << "part2 ok" << endl;
    
    // 注意规则：相同level才可乘，相同level且相同scale才可加，我们忽略了0.5x，显然这一项可以和|x|合并
    #pragma omp parallel for
    for(int i=0;i<num_cts;i++){
        // cout << "poly4 (Q,scale):" <<log2(he->get_Q(poly4[i]))<<","<< log2(poly4[i].scale()) << endl;
        // cout << "cons_pts[0] (Q,scale):" <<log2(he->get_Q(cons_pts[0]))<<","<< log2(cons_pts[0].scale()) << endl;
        he->evaluator->multiply_plain_inplace(poly4[i], cons_pts[0]);
        he->evaluator->multiply_plain_inplace(poly3[i], cons_pts[1]);
        he->evaluator->multiply_plain_inplace(poly2[i], cons_pts[2]);
        he->evaluator->multiply_plain_inplace(poly1[i], cons_pts[3]);
        // Ciphertext ct_half_x;
        // Plaintext pt_half_x;
        // he->encoder->encode(cons_matrix, poly1[i].parms_id(), poly1[i].scale(), pt_half_x);
        // he->evaluator->multiply_plain(poly1[i], pt_half_x, ct_half_x);
        // cout << "part3 ok" << endl;
        
        // cout << poly1[0].scale() << endl;
        // cout << poly2[0].scale() << endl;
        // cout << poly3[0].scale() << endl;
        // cout << poly4[0].scale() << endl;
        he->evaluator->rescale_to_next_inplace(poly4[i]);
        he->evaluator->rescale_to_next_inplace(poly3[i]);
        he->evaluator->rescale_to_next_inplace(poly2[i]);
        he->evaluator->rescale_to_next_inplace(poly1[i]);
        he->evaluator->rescale_to_next_inplace(poly4[i]);
        he->evaluator->rescale_to_next_inplace(poly3[i]);
        he->evaluator->rescale_to_next_inplace(poly2[i]);
        he->evaluator->rescale_to_next_inplace(poly1[i]);
        // now, scale=30, Q=60
        // cout << "scale" << endl;
        // cout << log2(poly1[0].scale()) << endl;
        // cout << log2(poly2[0].scale()) << endl;
        // cout << log2(poly3[0].scale()) << endl;
        // cout << log2(poly4[0].scale()) << endl;
        poly2[i].scale() = poly1[i].scale();
        poly3[i].scale() = poly1[i].scale();
        poly4[i].scale() = poly1[i].scale();
        he->evaluator->add(poly1[i], poly2[i], output_cts[i]);
        // he->evaluator->mod_switch_to_next_inplace(output_cts[i]);
        // cout << "part4 ok" << endl;
        // cout << output_cts[i].scale() << endl;
        // cout << poly3[i].scale() << endl;
        // cout << poly4[i].scale() << endl;
        // output_cts[i].scale() = poly3[i].scale();
        he->evaluator->add_inplace(output_cts[i], poly3[i]);
        // output_cts[i].scale() = poly4[i].scale();
        he->evaluator->add_inplace(output_cts[i], poly4[i]);
        
        // cout << "part5 ok" << endl;
        // cout << output_cts[i].scale() << endl;
        // cout << cons_pts[i].scale() << endl;
        he->evaluator->add_plain_inplace(output_cts[i], cons_pts[4]);
        // cout << "part6 ok" << endl;
    }
    cout << "gelu poly time:" << ((high_resolution_clock::now() - start)).count()/1e+9 << endl;
    // exit(0);
    cout << "eval_gelu_poly done" << endl;
    return output_cts;
}

// void Bert_ckks::mp2ml_test(){
//     #ifdef BERT_PERF
//     auto t_conversion = high_resolution_clock::now();
//     #endif 
//     if (party == sci::BOB) {
//         vector<double> x = {1,2,3,4,5,6,7,8};
//     }
//     // step 1
//     vector<vector<std::complex<HE_CKKS::scalar_t>>> x_intt(pts.size());
//     cout << "pts.size():" << pts.size() << endl;
//     for(int i=0;i<pts.size();i++){
//         // cout << "i:" << i << endl;
//         x_intt[i] = linear.he->ckks_intt(pts[i]);
//     }
//     vector<HE_CKKS::scalar_t> x_intt_flatten_field,x_intt_flatten_ring(x_intt.size()*x_intt[0].size());
//     for(int i=0;i<x_intt.size();i++){
//         for(int j=0;j<x_intt[i].size();j++){
//             x_intt_flatten_field.push_back(x_intt[i][j].real());
//         }
//     }
//     cout << "step 1 done" << endl;
// 	// step 2
//     int s_in = ceil(log2(pts[0].scale()));
//     s_in = s_out;
//     nonlinear.field_to_ring(
//         1,
//         x_intt_flatten_field.data(),
//         Q,
//         x_intt_flatten_ring.data(),
//         x_intt_flatten_field.size(),
//         bit_out,
//         s_in,
//         s_out
//     );
//     cout << "step 2 done" << endl;
// 	// step 3
//     vector<vector<HE_CKKS::complex_t>> x_decode(pts.size());
//     for(int i=0;i<pts.size();i++){
//         for(int j=0;j<size;j++){
//             x_decode[i].push_back(HE_CKKS::complex_t(x_intt_flatten_ring[i*size+j],0));
//         }
//     }
//     cout << "x_decode[0][0]:" << x_decode[0][0].real() << endl;
//     vector<vector<HE_CKKS::scalar_t>> y(pts.size());
//     for(int i=0;i<pts.size();i++){
//         y[i] = linear.he->ckks_decode(x_decode[i],size);
//     }
//     cout << "ckks_to_mpc done" << endl;
// 	return y;
// }


std::map<char*,FixArray> Bert_ckks::layer_norm_nonlinear(
    map<char*,FixArray> input,
    const std::vector<uint64_t> *gamma,
    const std::vector<uint64_t> *beta,
    bool skip_sqrt,
    bool feature_major_layout,
    int feature_slot_count) {
    FPMath *fpmath = nonlinear.fpmath[0];
    FixArray x_flat_avg = blb_map_get(input, k_x_flat_avg);
    FixArray sigma = blb_map_get(input, k_sigma_flat);
    int bitwidth = x_flat_avg.ell;
    int s = x_flat_avg.s;
    int num_ops = sigma.size;
    int dim = x_flat_avg.size / num_ops;
    cout << "in layer_norm_nonlinear, bitwidth,s,num_ops,dim:" << bitwidth << "," << s << "," << num_ops << "," << dim << " skip_sqrt=" << skip_sqrt
         << " feature_major_layout=" << feature_major_layout
         << " feature_slot_count=" << feature_slot_count << endl;
    cout << "sigma.size, should be L:" << sigma.size << endl;
    // ============================================================
    // Phase 4b-A1: restore real inverse-sqrt. The benchmark code
    // shipped with this repository replaced ``fpmath->sqrt(sigma, true)``
    // with a fresh dummy FixArray (party-private random bits), which
    // made the CKKS LN output cryptographically-correct but numerically
    // garbage. The real implementation is provided by
    // ``FPMath::sqrt`` -> ``MathFunctions::sqrt`` in
    // SCI/src/FloatingPoint/fp-math.cpp.
    //
    // Phase 5b: ``skip_sqrt=true`` is used by the layer-0 "identity LN"
    // bridge in ``run_inference_loop``. The Hugging Face embedding LN
    // already normalised h_0, so layer 0's pre-attn LN is a no-op
    // (gamma=1, beta=0, sigma_inv=1). The MPC sqrt protocol degenerates
    // numerically when fed an exact ``2^s`` value (msnzb at the scale
    // boundary; LUT/Newton produce ~2^(s/2) shares per token) so we
    // bypass it and treat ``sigma`` itself as the (already-computed)
    // sigma_inv share. Caller guarantees the bypass is correct (i.e.,
    // sigma == sigma_inv for that path).
    // ============================================================
    debug_reveal_stats(sigma, "  layer_norm_nonlinear INPUT sigma (pre-sqrt)", 0, 4);
    FixArray sigma_sqrt(party, sigma.size, true, bitwidth, s);
    if (blb_fast_correctness_sim_enabled_basic() &&
        !blb_fast_sim_ln_mpc_enabled_basic()) {
        x_flat_avg = blb_reveal_as_bob_share(
            fpmath, x_flat_avg, "layer_norm/x_flat_avg");
        FixArray sigma_pub = fpmath->fix->output(sci::PUBLIC, sigma);
        std::vector<uint64_t> sigma_raw(sigma_pub.size, 0ULL);
        for (int i = 0; i < sigma_pub.size; i++) {
            if (skip_sqrt) {
                sigma_raw[i] = blb_rescale_signed_raw(
                    sigma_pub.data[i], sigma_pub.ell, sigma_pub.s,
                    bitwidth, s);
            } else {
                sigma_raw[i] = blb_public_recip_sqrt_sci_raw(
                    sigma_pub.data[i], sigma_pub.ell, sigma_pub.s,
                    bitwidth, s);
            }
        }
        sigma_sqrt = blb_bob_share_from_public_raw(
            party, sigma_raw.data(), sigma_pub.size, bitwidth, s, true);
        cout << "[BLB FAST SIM] layer_norm reciprocal sqrt in plaintext"
             << " (SCI fixed-point mirror) skip_sqrt="
             << (skip_sqrt ? 1 : 0)
             << " num_ops=" << num_ops
             << " dim=" << dim << endl;
    } else {
        const int default_rsqrt_work_s = (s > 28) ? 28 : s;
        const int rsqrt_work_s =
            blb_env_int("BLB_LN_RSQRT_WORK_SCALE", default_rsqrt_work_s);
        const int default_rsqrt_work_ell =
            (rsqrt_work_s < s)
                ? std::min(bitwidth, std::max(rsqrt_work_s + 18, 46))
                : bitwidth;
        const int rsqrt_work_ell =
            blb_env_int("BLB_LN_RSQRT_WORK_ELL", default_rsqrt_work_ell);
        if (skip_sqrt) {
            sigma_sqrt = sigma;
        } else if (rsqrt_work_s < s) {
            FixArray sigma_for_sqrt =
                fpmath->fix->right_shift(sigma, s - rsqrt_work_s);
            if (rsqrt_work_ell < sigma_for_sqrt.ell) {
                sigma_for_sqrt =
                    fpmath->fix->reduce(sigma_for_sqrt, rsqrt_work_ell);
            } else if (rsqrt_work_ell > sigma_for_sqrt.ell) {
                sigma_for_sqrt =
                    fpmath->fix->extend(sigma_for_sqrt, rsqrt_work_ell);
            }
            sigma_for_sqrt.s = rsqrt_work_s;
            cout << "[BLB LN rsqrt] work precision: input (ell="
                 << bitwidth << ", s=" << s << ") -> work (ell="
                 << sigma_for_sqrt.ell << ", s=" << sigma_for_sqrt.s
                 << "), output restored to (ell=" << bitwidth
                 << ", s=" << s << ")" << endl;
            sigma_sqrt = fpmath->sqrt(sigma_for_sqrt,
                                      /*recp_sqrt=*/true);
            if (sigma_sqrt.ell < bitwidth) {
                sigma_sqrt = fpmath->fix->extend(sigma_sqrt, bitwidth);
            } else if (sigma_sqrt.ell > bitwidth) {
                sigma_sqrt = fpmath->fix->reduce(sigma_sqrt, bitwidth);
            }
            const int scale_up = s - rsqrt_work_s;
            const uint64_t mask = sigma_sqrt.ell_mask();
            for (int i = 0; i < sigma_sqrt.size; i++) {
                sigma_sqrt.data[i] =
                    (sigma_sqrt.data[i] << scale_up) & mask;
            }
            sigma_sqrt.s = s;
        } else {
            sigma_sqrt = fpmath->sqrt(sigma, /*recp_sqrt=*/true);
        }
    }
    debug_reveal_stats(sigma_sqrt,
                       "  layer_norm_nonlinear sigma_sqrt (post-sqrt)", 0, 4);
    //point8
    FixArray sigma_flat(party, x_flat_avg.size, sigma_sqrt.signed_, bitwidth, s);
    const bool no_half_pack = []{
        const char* env = std::getenv("BLB_DISABLE_HALF_PACK");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    auto feature_col_for_idx = [&](int idx) -> int {
        if (!feature_major_layout) return idx % dim;

        // CKKS linear outputs are kept in raw ciphertext slot order:
        //   no-half-pack: ct p -> features p*B ... p*B+B-1
        //   half-pack:    ct p, first half  -> features p*B ... p*B+B-1
        //                 ct p, second half -> features dim/2+p*B ... dim/2+p*B+B-1
        // where each feature block contains all sequence tokens.  The
        // previous `idx / num_ops` mapping only worked for a purely
        // column-contiguous buffer and silently assigned the wrong LN
        // gamma/beta to every second half and every later ciphertext.
        int slot_count = feature_slot_count;
        if (slot_count <= 0) {
            if (linear.he4 != nullptr && x_flat_avg.size % (int)linear.he4->num_slots == 0) {
                slot_count = (int)linear.he4->num_slots;
            } else if (linear.he2 != nullptr && x_flat_avg.size % (int)linear.he2->num_slots == 0) {
                slot_count = (int)linear.he2->num_slots;
            } else if (linear.he3 != nullptr) {
                slot_count = (int)linear.he3->num_slots;
            }
        }
        if (slot_count > 0 && x_flat_avg.size % slot_count == 0 &&
            slot_count >= num_ops) {
            const int ct_idx = idx / slot_count;
            const int slot = idx % slot_count;
            if (no_half_pack) {
                const int blocks_per_ct = slot_count / num_ops;
                const int block = slot / num_ops;
                const int col = ct_idx * blocks_per_ct + block;
                if (0 <= col && col < dim) return col;
            }
        }
        if (slot_count > 0 && x_flat_avg.size % slot_count == 0 &&
            slot_count >= 2 * num_ops && dim % 2 == 0) {
            const int blocks_per_half = slot_count / (2 * num_ops);
            const int ct_idx = idx / slot_count;
            const int slot = idx % slot_count;
            const int half = slot / (slot_count / 2);
            const int block = (slot % (slot_count / 2)) / num_ops;
            const int col = half * (dim / 2) + ct_idx * blocks_per_half + block;
            if (0 <= col && col < dim) return col;
        }
        return (idx / num_ops) % dim;
    };
    if (feature_major_layout) {
        for (int idx = 0; idx < x_flat_avg.size; idx++) {
            int token = idx % num_ops;
            sigma_flat.data[idx] = sigma_sqrt.data[token];
        }
    } else {
        for(int i = 0; i < num_ops; i++){
            for(int j = 0; j < dim; j++){
                sigma_flat.data[i*dim + j] = sigma_sqrt.data[i];
            }
        }
    }
    // 广播乘法
    // cout << "x_flat_avg bitwidth,s:" << x_flat_avg.ell << "," << x_flat_avg.s << endl;
    map<char*,FixArray> result;
    blb_map_set(result, k_x_flat_avg, x_flat_avg);
    blb_map_set(result, k_sigma_flat, sigma_flat);
    // ============================================================
    // Phase 4b-A2 / Phase 4d wiring: real LN gamma / beta.
    //
    // The downstream HE-side ``layer_norm_part2_*`` evaluates the
    // fused (LN x Linear) as
    //     ((x_avg + r_x) * w * (sigma_inv + r_sigma)) + b
    // where the SEAL plaintexts ``tmp_w`` / ``tmp_b`` are encoded
    // **only on ALICE's side** from ``input["w"].data`` /
    // ``input["b"].data``. BOB's local w / b are never encoded into
    // the SEAL plaintexts and thus must be 0 to avoid an invisible
    // contribution; ALICE's w / b must be the FULL gamma / beta
    // values (this matches BLB's "ALICE knows the model weights"
    // assumption and the BFV path's ``params_preprocessing``).
    //
    // The two arrays must be broadcast to the (image_size, dim_per_row)
    // = (seq_len, hidden_dim) shape that ``input["x_flat_avg"]`` already
    // has, so we replicate the per-feature gamma / beta vector along
    // every row (= every token / image position).
    //
    // When `gamma` / `beta` are nullptr the function falls back to
    // the legacy single-block-benchmark behaviour (party-private
    // dummy `1` share). transformer_block_test still exercises this
    // path, so we keep it for backwards compatibility.
    // ============================================================
    FixArray w(party, x_flat_avg.size, /*signed_=*/true, bitwidth, s);
    FixArray b(party, x_flat_avg.size, /*signed_=*/true, bitwidth, s);
    if (gamma != nullptr && beta != nullptr) {
        // hf_to_blb.py exports gamma / beta as raw uint64 at fixed-point
        // scale 2^WEIGHTS_INPUT_SCALE (default 12), but the CKKS pipeline
        // here keeps every FixArray at scale 2^s (s == 20). Upscale by
        // ``s - WEIGHTS_INPUT_SCALE`` bits so the encoded values match.
        // ALICE encodes, BOB sends 0 share (matches BLB's "model is on
        // ALICE" convention; the HE side only consumes ALICE's share).
        constexpr int WEIGHTS_INPUT_SCALE = 12;
        const int up = (s > WEIGHTS_INPUT_SCALE) ? (s - WEIGHTS_INPUT_SCALE) : 0;
        if (party == sci::ALICE) {
            if (feature_major_layout) {
                for (int idx = 0; idx < x_flat_avg.size; idx++) {
                    int col = feature_col_for_idx(idx);
                    w.data[idx] = (*gamma)[col % gamma->size()] << up;
                    b.data[idx] = (*beta) [col % beta ->size()] << up;
                }
            } else {
                for (int row = 0; row < num_ops; row++) {
                    for (int col = 0; col < dim; col++) {
                        w.data[row*dim + col] =
                            (*gamma)[col % gamma->size()] << up;
                        b.data[row*dim + col] =
                            (*beta) [col % beta ->size()] << up;
                    }
                }
            }
        } else {
            for (int idx = 0; idx < x_flat_avg.size; idx++) {
                w.data[idx] = 0;
                b.data[idx] = 0;
            }
        }
    } else {
        FixArray dummy_w = fpmath->fix->input(party, x_flat_avg.size, 1, true, bitwidth, s);
        FixArray dummy_b = fpmath->fix->input(party, x_flat_avg.size, 1, true, bitwidth, s);
        for (int idx = 0; idx < x_flat_avg.size; idx++) {
            w.data[idx] = dummy_w.data[idx];
            b.data[idx] = dummy_b.data[idx];
        }
    }
    result["w"] = w;
    result["b"] = b;
    // cout << "layer_norm_nonlinear done" << endl;
    return result;
}

void gelu_nonlinear_thread(int tid, int party, uint64_t *x1, uint64_t* x2,
        uint64_t* x2_neg, uint64_t* output, int array_size,
        int x_ell, int x_s, int poly_ell, int poly_s,
        int out_ell, int out_s, FPMath *fpmath){
    // cout << "in gelu thread, tid:" << tid << endl;
    int this_party;
    if (tid & 1) {
        this_party = 3 - party;
    } else {
        this_party = party;
    }
    // ============================================================
    // GeLU nonlinear (BLB Phase 4b-A3 follow-up):
    //
    // The original BLB/BOLT benchmark inflated x_array to size
    // ``array_size * 3`` to "simulate three comparisons in one
    // round" and then hacked ``msb_x.size /= 3`` to forward only
    // the first chunk. Downstream ``neg_x`` / ``x_array`` still
    // had size 3N, so ``if_else(msb_x[N], neg_x[3N], x_array[3N])``
    // would always fire ``cond.size == x.size && cond.size == y.size``.
    // The benchmark masked this by replacing ``LT(y, 2.7*(1<<s))``
    // with an all-zero BoolArray and (we suspect) never actually
    // executing this path end-to-end -- on top of that, it dropped
    // the ``(x + |x|) / 2`` right_shift, leaving ``half_x_plus_y``
    // at twice the intended magnitude.
    //
    // For end-to-end correctness we:
    //   1. drop the ``* 3`` size inflation so all FixArrays here
    //      are size ``array_size``;
    //   2. keep the real ``LT(y, 2.7 << s)`` branch selector;
    //   3. restore the right-shift-by-1 so ``half_x_plus_y`` is
    //      ``max(x, 0) = (x + |x|) / 2`` at scale ``x_s``.
    //
    // V4 fused Block5 has x at scale 49 but polynomial GeLU at scale 43.
    // Keep the sign/threshold tests on x, then align both mux branches to
    // the graph's final GeLU scale before if_else.
    // ============================================================
    FixArray x_array =
        fpmath->fix->input(this_party, array_size, x1, true, x_ell, x_s);
    FixArray gelu_poly_flat =
        fpmath->fix->input(this_party, array_size, x2, true,
                           poly_ell, poly_s);
    FixArray gelu_poly_selected = gelu_poly_flat;
    auto start = high_resolution_clock::now();
    BoolArray msb_x = fpmath->fix->MSB(x_array);
    FixArray neg_x = fpmath->fix->mul(x_array, -1);

    // y = |x|: if msb (sign bit) is 1, take -x; otherwise x.
    FixArray y = fpmath->fix->if_else(msb_x, neg_x, x_array);

    // 4-piece GeLU approximation branch selector: |x| < 2.7 ->
    // polynomial; |x| >= 2.7 -> max(x, 0). 2.7 is encoded at
    // scale ``x_s``; cast to uint64_t to avoid an implicit
    // double->int truncation.
    if (x2_neg != nullptr) {
        FixArray gelu_poly_neg_flat = fpmath->fix->input(
            this_party, array_size, x2_neg, true, poly_ell, poly_s);
        gelu_poly_selected =
            fpmath->fix->if_else(msb_x, gelu_poly_neg_flat, gelu_poly_flat);
    }
    const long double threshold_ld = std::ldexp((long double)2.7, x_s);
    const uint64_t threshold =
        threshold_ld >= (long double)std::numeric_limits<uint64_t>::max()
            ? std::numeric_limits<uint64_t>::max()
            : (uint64_t)std::llround(threshold_ld);
    BoolArray lt27 = fpmath->fix->LT(y, threshold);

    // half_x_plus_y = (x + |x|) / 2 = max(x, 0). x+|x| is always
    // non-negative, so we can pass an all-zero MSB hint to
    // right_shift (skipping the wrap-correction).
    BoolArray all_0 = fpmath->bool_op->input(sci::ALICE, array_size, uint8_t(0));
    FixArray x_plus_y = fpmath->fix->add(x_array, y);
    FixArray half_x_plus_y = fpmath->fix->right_shift(x_plus_y, 1, all_0.data);
    half_x_plus_y.s = x_s;
    auto align_branch = [&](FixArray v, bool known_nonnegative) {
        uint8_t *msb_hint = known_nonnegative ? all_0.data : nullptr;
        if (v.ell < out_ell) {
            v.signed_ = true;
            v = fpmath->fix->extend(v, out_ell, msb_hint);
        } else if (v.ell > out_ell) {
            v = fpmath->fix->reduce(v, out_ell);
        }
        if (v.s > out_s) {
            v = fpmath->fix->right_shift(v, v.s - out_s, msb_hint);
        } else if (v.s < out_s) {
            const int left = out_s - v.s;
            const uint64_t mask = v.ell_mask();
            for (int idx = 0; idx < v.size; idx++) {
                v.data[idx] = (v.data[idx] << left) & mask;
            }
            v.s = out_s;
        }
        if (v.ell < out_ell) {
            v.signed_ = true;
            v = fpmath->fix->extend(v, out_ell, msb_hint);
        } else if (v.ell > out_ell) {
            v = fpmath->fix->reduce(v, out_ell);
        }
        v.signed_ = true;
        return v;
    };
    FixArray poly_branch = align_branch(gelu_poly_selected, false);
    FixArray relu_branch = align_branch(half_x_plus_y, true);
    FixArray ret = fpmath->fix->if_else(lt27, poly_branch, relu_branch);
    // cout << "OK1" << endl;
    for(int i = 0; i < array_size; i++){
        output[i] = ret.data[i];
    }
    // cout << "OK2" << endl;
}


FixArray Bert_ckks::gelu_nonlinear(std::map<char*,FixArray> input){
    FixArray x_array = input["x_array"];
    FixArray gelu_poly_flat = input["gelu_poly_flat"];
    FixArray gelu_poly_neg_flat;
    bool have_neg_branch = false;
    auto neg_it = input.find(const_cast<char*>("gelu_poly_neg_flat"));
    if (neg_it != input.end()) {
        gelu_poly_neg_flat = neg_it->second;
        have_neg_branch = (gelu_poly_neg_flat.size == gelu_poly_flat.size);
    }
    const int gelu_output_ell =
        blb_env_int("BLB_GELU_MPC_OUTPUT_ELL",
                    std::max(x_array.ell, gelu_poly_flat.ell));
    const int gelu_output_scale =
        blb_env_int("BLB_GELU_MPC_OUTPUT_SCALE", gelu_poly_flat.s);
    FixArray ret = this->nonlinear.fpmath[0]->fix->input(
        party, x_array.size, 1, true, gelu_output_ell, gelu_output_scale);
    FPMath* fpmath = this->nonlinear.fpmath[0];
    if (blb_fast_correctness_sim_enabled_basic() &&
        !blb_fast_sim_gelu_mpc_enabled_basic()) {
        FixArray x_pub = fpmath->fix->output(sci::PUBLIC, x_array);
        FixArray poly_pub = fpmath->fix->output(sci::PUBLIC, gelu_poly_flat);
        FixArray poly_neg_pub = have_neg_branch
            ? fpmath->fix->output(sci::PUBLIC, gelu_poly_neg_flat)
            : poly_pub;
        std::vector<uint64_t> out_raw(x_array.size, 0ULL);
        double max_abs = 0.0;
        double sum_abs = 0.0;
        for (int i = 0; i < x_array.size; i++) {
            double xv = blb_fixed_raw_to_double(
                x_pub.data[i], x_pub.ell, x_pub.s);
            double poly_pos = blb_fixed_raw_to_double(
                poly_pub.data[i], poly_pub.ell, poly_pub.s);
            double poly_neg = have_neg_branch
                ? blb_fixed_raw_to_double(poly_neg_pub.data[i],
                                          poly_neg_pub.ell,
                                          poly_neg_pub.s)
                : poly_pos;
            double poly = (have_neg_branch && xv < 0.0) ? poly_neg : poly_pos;
            double y = (std::abs(xv) < 2.7) ? poly : std::max(xv, 0.0);
            out_raw[i] =
                blb_double_to_fixed_raw(y, gelu_output_ell,
                                        gelu_output_scale);
            max_abs = std::max(max_abs, std::abs(y));
            sum_abs += std::abs(y);
        }
        cout << "[BLB FAST SIM] gelu plaintext fixed-point branch"
             << " size=" << x_array.size
             << " x=(ell=" << x_array.ell << ", s=" << x_array.s
             << ") poly=(ell=" << gelu_poly_flat.ell
             << ", s=" << gelu_poly_flat.s
             << ") out=(ell=" << gelu_output_ell
             << ", s=" << gelu_output_scale << ")"
             << " have_neg_branch=" << (have_neg_branch ? 1 : 0)
             << " abs_max=" << max_abs
             << " abs_mean=" << (x_array.size ? sum_abs / x_array.size : 0.0)
             << endl;
        return blb_bob_share_from_public_raw(
            party, out_raw.data(), x_array.size, gelu_output_ell,
            gelu_output_scale, true);
    }
    int nthreads = blb_mpc_threads_for(x_array.size);
    int array_size =  x_array.size;
    std::thread threads[nthreads];
    int chunk_size = array_size / nthreads;
    cout << "chunk_size, x_ell,x_s,poly_ell,poly_s,out_ell,out_s:"
         << chunk_size << "," << x_array.ell << "," << x_array.s
         << "," << gelu_poly_flat.ell << "," << gelu_poly_flat.s
         << "," << gelu_output_ell << "," << gelu_output_scale << endl;
    auto start = high_resolution_clock::now();
    for (int i = 0; i < nthreads; ++i) {
        int offset = i * chunk_size;
        int lnum_ops;
        if (i == (nthreads - 1)) {
            lnum_ops = array_size - offset;
        } else {
            lnum_ops = chunk_size;
        }
        // num_ops = chunk_size
        threads[i] =
            std::thread(
                gelu_nonlinear_thread, 
                i, 
                party, 
                &x_array.data[offset], 
                &gelu_poly_flat.data[offset],
                have_neg_branch ? &gelu_poly_neg_flat.data[offset] : nullptr,
                &ret.data[offset],
                lnum_ops,
                x_array.ell,
                x_array.s,
                gelu_poly_flat.ell,
                gelu_poly_flat.s,
                gelu_output_ell,
                gelu_output_scale,
                this->nonlinear.fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }
    cout << "gelu time:" << ((high_resolution_clock::now() - start)).count()/1e+9 << endl;
    // exit(0);
    // int this_party = party;
    // int N = x_array.size;
    // int bitwidth = x_array.ell;
    // int s = x_array.s;
    // auto start = high_resolution_clock::now();
    // cout << "x_array.size:" << x_array.size << endl;
    // BoolArray msb_x = fpmath->fix->MSB(x_array);
    // cout << "MSB time:" << ((high_resolution_clock::now() - start)).count()/1e+9 << endl;
    
    // // no communication
    // FixArray neg_x = fpmath->fix->mul(x_array, -1);
    // // point 2
    
    // FixArray y = fpmath->fix->if_else(msb_x, neg_x, x_array);
    // start = high_resolution_clock::now();
    // BoolArray lt27 = fpmath->fix->LT(y, 2.7*(1 << s));
    // cout << "LT time:" << ((high_resolution_clock::now() - start)).count()/1e+9 << endl;
    // // point 8
    // BoolArray all_0 = fpmath->bool_op->input(sci::ALICE, N, uint8_t(0));
    // FixArray x_plus_y = fpmath->fix->add(x_array, y);   
    // FixArray half_x_plus_y = x_plus_y;
    // // FixArray half_x_plus_y = fpmath->fix->right_shift(x_plus_y, 1, all_0.data);
    // // point 9
    // cout << "gelu_poly_flat(bitwidth,s):" << gelu_poly_flat.ell << "," << gelu_poly_flat.s << endl;
    // cout << "x array bitwidth,s:" << x_array.ell << "," << x_array.s << endl;
    // cout << "half_x_plus_y(bitwidth,s):" << half_x_plus_y.ell << "," << half_x_plus_y.s << endl;
    // half_x_plus_y.s = s;
    // //half_x_plus_y = (x+|x|)/2 = max(x,0), if |x|<2.7, 则 gelu_y, 否则half_x_plus_y
    // FixArray ret = fpmath->fix->if_else(lt27, gelu_poly_flat, half_x_plus_y);
    // cout << "other time:" << ((high_resolution_clock::now() - start)).count()/1e+9 << endl;
    // BoolArray msb_ret = fpmath->bool_op->AND(msb_x, lt27);
    // point 10
    
    // ret = fpmath->fix->extend(ret, 37, msb_ret.data);
    // ret = fpmath->fix->right_shift(ret, 7, msb_ret.data);
    return ret;
}

FixArray Bert_ckks::exp_he(const FixArray &x, int exp_iters){
    auto blb_block3_exp_total_start = high_resolution_clock::now();
    auto blb_block3_exp_phase_start = blb_block3_exp_total_start;
    auto blb_block3_exp_mark = [&](const std::string &phase) {
        auto now = high_resolution_clock::now();
        cout << "[BLB BLOCK3 TIMER] party=" << party
             << " phase=he_exp_" << phase
             << " seconds=" << ((now - blb_block3_exp_phase_start).count() / 1e+9)
             << " total=" << ((now - blb_block3_exp_total_start).count() / 1e+9)
             << endl;
        blb_block3_exp_phase_start = now;
    };
    int ell = x.ell;
    int scale = x.s;
    exp_iters = std::max(1, std::min(exp_iters, std::max(1, ell - scale - 2)));
    HE_CKKS* he = this->linear.he_softmax;
    const int poly_degree = he->poly_modulus_degree;
    const int slots = he->num_slots;
    const int num_cts = (x.size + slots - 1) / slots;
    auto first_ctx = he->context->get_context_data(he->context->first_parms_id());
    const uint64_t Q_encode = *first_ctx->parms().coeff_modulus().front().data();

    bool trace_scales = false;
    if (const char* env = std::getenv("BLB_EWMUL_SCALE_TRACE")) {
        trace_scales = env[0] && env[0] != '0';
    }
    auto log2_scale = [](double v) -> double {
        return v > 0.0 ? std::log2(v) : -999.0;
    };
    auto chain_index_of = [&](auto const& obj) -> long {
        auto ctx = he->context->get_context_data(obj.parms_id());
        return ctx ? static_cast<long>(ctx->chain_index()) : -1L;
    };
    auto modulus_bits_of = [&](auto const& obj) -> long {
        auto ctx = he->context->get_context_data(obj.parms_id());
        return ctx ? static_cast<long>(ctx->total_coeff_modulus_bit_count()) : -1L;
    };
    auto print_pt_scale = [&](const string& tag, const Plaintext& pt) {
        if (!trace_scales) return;
        cout << "[BLB SOFTMAX HEEXP] " << tag
             << " level=" << chain_index_of(pt)
             << " q_bits=" << modulus_bits_of(pt)
             << " scale=2^" << log2_scale(pt.scale())
             << " raw_scale=" << pt.scale() << endl;
    };
    auto print_ct_scale = [&](const string& tag, const Ciphertext& ct) {
        if (!trace_scales) return;
        cout << "[BLB SOFTMAX HEEXP] " << tag
             << " level=" << chain_index_of(ct)
             << " q_bits=" << modulus_bits_of(ct)
             << " coeff_mod_size=" << ct.coeff_modulus_size()
             << " scale=2^" << log2_scale(ct.scale())
             << " raw_scale=" << ct.scale() << endl;
    };
    const bool stage_decode =
        blb_env_int("BLB_SOFTMAX_HEEXP_STAGE_DECODE", 0) != 0;
    auto print_decoded_pt = [&](const string& tag, const Plaintext& pt) {
        std::vector<double> decoded;
        he->encoder->decode(pt, decoded);
        double abs_max = 0.0;
        double sum = 0.0;
        for (double v : decoded) {
            abs_max = std::max(abs_max, std::abs(v));
            sum += v;
        }
        cout << "[BLB SOFTMAX HEEXP] stage " << tag
             << " slots=" << decoded.size()
             << " abs-max=" << abs_max
             << " mean=" << (decoded.empty() ? 0.0 : sum / decoded.size())
             << " [0:16]=";
        for (int k = 0; k < std::min<int>(16, decoded.size()); k++) {
            if (k) cout << ",";
            cout << decoded[k];
        }
        cout << endl;
    };

    cout << "slots, num_cts:" << slots << "," << num_cts << endl;
    if (trace_scales) {
        cout << "[BLB SOFTMAX HEEXP] begin ell=" << ell
             << " s=" << scale
             << " exp_iters=" << exp_iters
             << " he_scale=" << he->he_scale
             << " fft_scale=" << he->fft_scale
             << " poly_degree=" << poly_degree
             << " encode_Q_bits=" << (uint64_t)std::ceil(std::log2(Q_encode))
             << " encode_Q=" << Q_encode
             << endl;
    }

    vector<vector<uint64_t>> vec_x(num_cts);
    auto start = high_resolution_clock::now();
    for(int i = 0; i < num_cts; i++){
        vec_x[i].reserve(slots);
        for(int j = 0; j < slots; j++){
            const int idx = i * slots + j;
            vec_x[i].push_back(idx < x.size ? x.data[idx] : uint64_t{0});
        }
    }
    cout << "exp_he data copy time:" << ((high_resolution_clock::now() - start)).count()/1e+9 << endl;
    cout << "vec_x.size:" << vec_x.size()*vec_x[0].size() << endl;
    blb_block3_exp_mark("mpc_pack_input_slots");

    const bool force_double_conv =
        blb_env_int("BLB_SOFTMAX_HEEXP_DOUBLE_CONV", 0) != 0;
    const bool force_softmax_double_mpc2 =
        !force_double_conv &&
        (blb_env_int("BLB_SOFTMAX_MPC2CKKS_DOUBLE_IFFT", 1) != 0);
    const bool force_softmax_no_field_ext =
        blb_env_int("BLB_SOFTMAX_MPC2CKKS_NO_FIELD_EXT", 0) != 0;
    const bool force_softmax_skip_offset =
        blb_env_int("BLB_SOFTMAX_MPC2CKKS_SKIP_OFFSET", 0) != 0;
    const char* old_mpc2ckks_int = std::getenv("BLB_MPC2CKKS_USE_INT_IFFT");
    const char* old_ckks2mpc_int = std::getenv("BLB_USE_INT_FFT");
    const char* old_no_field_ext = std::getenv("BLB_MPC2CKKS_NO_FIELD_EXT");
    const char* old_skip_offset = std::getenv("BLB_MPC2CKKS_SKIP_OFFSET");
    const char* old_exact_r2f = std::getenv("BLB_MPC2CKKS_EXACT_RING2FIELD");
    std::string old_mpc2ckks_int_s =
        old_mpc2ckks_int ? std::string(old_mpc2ckks_int) : std::string();
    std::string old_ckks2mpc_int_s =
        old_ckks2mpc_int ? std::string(old_ckks2mpc_int) : std::string();
    std::string old_no_field_ext_s =
        old_no_field_ext ? std::string(old_no_field_ext) : std::string();
    std::string old_skip_offset_s =
        old_skip_offset ? std::string(old_skip_offset) : std::string();
    std::string old_exact_r2f_s =
        old_exact_r2f ? std::string(old_exact_r2f) : std::string();
    if (force_double_conv) {
        setenv("BLB_MPC2CKKS_USE_INT_IFFT", "0", 1);
        setenv("BLB_USE_INT_FFT", "0", 1);
        cout << "[BLB SOFTMAX HEEXP] using double FFT conversion for exp_he"
             << endl;
    } else if (force_softmax_double_mpc2) {
        setenv("BLB_MPC2CKKS_USE_INT_IFFT", "0", 1);
        cout << "[BLB SOFTMAX HEEXP] using double IFFT for softmax"
             << " MPC->CKKS only; CKKS->MPC stays integer FFT" << endl;
    }
    if (force_softmax_no_field_ext) {
        setenv("BLB_MPC2CKKS_NO_FIELD_EXT", "1", 1);
        cout << "[BLB SOFTMAX HEEXP] using no-field-extension MPC->CKKS"
             << " conversion for exp_he only" << endl;
    }
    if (force_softmax_skip_offset) {
        setenv("BLB_MPC2CKKS_SKIP_OFFSET", "1", 1);
        cout << "[BLB SOFTMAX HEEXP] skipping ALICE -2^ell offset in"
             << " MPC->CKKS for exp_he only" << endl;
    }
    const bool force_softmax_exact_r2f =
        blb_env_int("BLB_SOFTMAX_MPC2CKKS_EXACT_RING2FIELD", 1) != 0;
    if (force_softmax_exact_r2f) {
        setenv("BLB_MPC2CKKS_EXACT_RING2FIELD", "1", 1);
        cout << "[BLB SOFTMAX HEEXP] exact ring_to_field for softmax"
             << " MPC->CKKS input" << endl;
    }

    start = high_resolution_clock::now();
    vector<Plaintext> pts_x = mpc_to_ckks(vec_x, slots, Q_encode,
                                          ell, scale, he->he_scale, he);
    if (force_softmax_double_mpc2) {
        if (old_mpc2ckks_int) {
            setenv("BLB_MPC2CKKS_USE_INT_IFFT",
                   old_mpc2ckks_int_s.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_USE_INT_IFFT");
        }
    }
    if (force_softmax_no_field_ext) {
        if (old_no_field_ext) {
            setenv("BLB_MPC2CKKS_NO_FIELD_EXT",
                   old_no_field_ext_s.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_NO_FIELD_EXT");
        }
    }
    if (force_softmax_skip_offset) {
        if (old_skip_offset) {
            setenv("BLB_MPC2CKKS_SKIP_OFFSET",
                   old_skip_offset_s.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_SKIP_OFFSET");
        }
    }
    if (force_softmax_exact_r2f) {
        if (old_exact_r2f) {
            setenv("BLB_MPC2CKKS_EXACT_RING2FIELD",
                   old_exact_r2f_s.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_EXACT_RING2FIELD");
        }
    }
    if (trace_scales && !pts_x.empty()) {
        print_pt_scale("pt_x[0] after mpc_to_ckks", pts_x[0]);
    }
    cout << "pts.size:" << pts_x.size() << endl;
    this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    this->conversion_comm += this->get_comm();
    this->conversion_round += this->get_round();
    blb_block3_exp_mark("mpc_to_ckks_input");

    vector<Ciphertext> cts_x(num_cts);
    vector<Ciphertext> cts_y(num_cts);
    vector<Plaintext> pts_y(num_cts);
    const bool passthrough_roundtrip =
        blb_env_int("BLB_SOFTMAX_HEEXP_PASSTHROUGH", 0) != 0;

    if (party == sci::BOB) {
        cout << "send_encrypted_vector" << endl;
        for(size_t i=0;i<cts_x.size();i++){
            he->encryptor->encrypt(pts_x[i], cts_x[i]);
        }
        if (trace_scales && !cts_x.empty()) {
            print_ct_scale("client encrypted ct_x[0]", cts_x[0]);
        }
        send_encrypted_vector(io, cts_x);

        cout << "send_encrypted_vector done" << endl;
        blb_block3_exp_mark("bob_encrypt_send_input_cts");
        if (stage_decode) {
            const std::vector<string> tags = {
                "after share reconstruct",
                "after real projection",
                "after add one base"
            };
            for (const string& tag : tags) {
                vector<Ciphertext> dbg_cts(1);
                recv_encrypted_vector(he->context, io, dbg_cts);
                Plaintext dbg_pt;
                he->decryptor->decrypt(dbg_cts[0], dbg_pt);
                print_decoded_pt(tag, dbg_pt);
            }
        }
        recv_encrypted_vector(he->context, io, cts_y);
        for(int i=0;i<cts_y.size();i++){
            he->decryptor->decrypt(cts_y[i], pts_y[i]);
        }
        blb_block3_exp_mark("bob_recv_decrypt_output_cts");
        if (trace_scales && !pts_y.empty()) {
            print_pt_scale("pt_y[0] decrypted before ckks_to_mpc", pts_y[0]);
            double abs_max = 0.0;
            double sum = 0.0;
            int seen = 0;
            std::vector<double> first_vals;
            for (int ci = 0; ci < (int)pts_y.size(); ci++) {
                std::vector<double> decoded;
                he->encoder->decode(pts_y[ci], decoded);
                for (double v : decoded) {
                    if (seen < 16) first_vals.push_back(v);
                    abs_max = std::max(abs_max, std::abs(v));
                    sum += v;
                    seen++;
                }
            }
            cout << "[BLB SOFTMAX HEEXP] direct CKKS decode"
                 << " slots=" << seen
                 << " abs-max=" << abs_max
                 << " mean=" << (seen ? sum / seen : 0.0)
                 << " [0:16]=";
            for (size_t i = 0; i < first_vals.size(); i++) {
                if (i) cout << ",";
                cout << first_vals[i];
            }
            cout << endl;
        }
    }
    else{
        start = high_resolution_clock::now();
        recv_encrypted_vector(he->context, io, cts_x);
        this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block3_exp_mark("alice_recv_input_cts");
        start = high_resolution_clock::now();

        Plaintext inv_2n, one, half_real_project;
        // The MPC->CKKS conversion has already aligned the IFFT payload to
        // the HE plaintext scale.  The softmax HE graph therefore performs
        // only the BLB operation x -> x / 2^n here.
        const bool opt_exp_scale_plan = blb_softmax_opt_scale_plan_enabled();
        const int inv_2n_scale_log =
            blb_env_int("BLB_SOFTMAX_INV_2N_HE_SCALE",
                        opt_exp_scale_plan ? 15 : he->he_scale);
        const int base_scale_log =
            blb_env_int("BLB_SOFTMAX_BASE_HE_SCALE",
                        opt_exp_scale_plan ? 43 : he->he_scale);
        const int square_out_scale_log =
            blb_env_int("BLB_SOFTMAX_SQUARE_OUT_SCALE",
                        opt_exp_scale_plan ? 31 : he->he_scale);
        const double inv = std::ldexp(1.0, -exp_iters);
        he->encoder->encode(inv, std::pow(2.0, inv_2n_scale_log), inv_2n);
        bool project_real_after_share_reconstruct =
            blb_env_int("BLB_SOFTMAX_HEEXP_REAL_PROJECT", 0) != 0;
        if (project_real_after_share_reconstruct) {
            he->encoder->encode(0.5, cts_x[0].parms_id(), 1.0,
                                half_real_project);
        }
        Ciphertext util_ct = cts_x[0];
        he->evaluator->add_plain_inplace(util_ct, pts_x[0]);
        if (project_real_after_share_reconstruct) {
            double old_scale = util_ct.scale();
            Ciphertext util_conj;
            he->evaluator->complex_conjugate(util_ct, *he->gal_keys,
                                             util_conj);
            he->evaluator->add_inplace(util_ct, util_conj);
            he->evaluator->multiply_plain_inplace(util_ct,
                                                  half_real_project);
            util_ct.scale() = old_scale;
        }
        he->evaluator->multiply_plain_inplace(util_ct, inv_2n);
        if (opt_exp_scale_plan) {
            util_ct.scale() = std::pow(2.0, base_scale_log);
        } else {
            he->evaluator->rescale_to_next_inplace(util_ct);
        }
        he->encoder->encode(1.0, util_ct.parms_id(), util_ct.scale(), one);

        // Keep the HE softmax chain serial for correctness. In this codebase
        // the shared SEAL encryptor/decryptor/evaluator path can corrupt a
        // single ciphertext when the six-square chain is run in parallel.
        auto send_stage_ct0 = [&](const Ciphertext& ct) {
            if (!stage_decode) return;
            vector<Ciphertext> dbg_cts(1);
            dbg_cts[0] = ct;
            send_encrypted_vector(io, dbg_cts);
        };
        for(int i=0;i<cts_x.size();i++){
            if (trace_scales && i == 0) {
                print_ct_scale("server ct_x[0] before add_plain share", cts_x[i]);
                print_pt_scale("server pt_x[0] before add_plain share", pts_x[i]);
            }
            he->evaluator->add_plain_inplace(cts_x[i], pts_x[i]);
            if (i == 0) send_stage_ct0(cts_x[i]);
            if (trace_scales && i == 0) {
                print_ct_scale("server ct_x[0] after add_plain share", cts_x[i]);
                print_pt_scale("server inv_2n pt", inv_2n);
            }
            if (project_real_after_share_reconstruct) {
                double old_scale = cts_x[i].scale();
                Ciphertext conj_ct;
                he->evaluator->complex_conjugate(cts_x[i], *he->gal_keys,
                                                 conj_ct);
                he->evaluator->add_inplace(cts_x[i], conj_ct);
                Plaintext half_i = half_real_project;
                if (half_i.parms_id() != cts_x[i].parms_id()) {
                    he->evaluator->mod_switch_to_inplace(
                        half_i, cts_x[i].parms_id());
                }
                he->evaluator->multiply_plain_inplace(cts_x[i], half_i);
                cts_x[i].scale() = old_scale;
                if (trace_scales && i == 0) {
                    print_ct_scale("server ct_x[0] after real projection",
                                   cts_x[i]);
                }
            }
            if (i == 0) send_stage_ct0(cts_x[i]);
            if (passthrough_roundtrip) {
                if (blb_env_int("BLB_SOFTMAX_HEEXP_PASSTHROUGH_MODSWITCH", 1) != 0) {
                    auto ctx_ptr = he->context->get_context_data(cts_x[i].parms_id());
                    while (ctx_ptr && ctx_ptr->next_context_data()) {
                        he->evaluator->mod_switch_to_next_inplace(cts_x[i]);
                        ctx_ptr = he->context->get_context_data(cts_x[i].parms_id());
                    }
                }
                continue;
            }
            he->evaluator->multiply_plain_inplace(cts_x[i], inv_2n);
            if (trace_scales && i == 0) {
                print_ct_scale("server ct_x[0] after ct*pt x_over_2n", cts_x[i]);
            }
            if (opt_exp_scale_plan) {
                cts_x[i].scale() = std::pow(2.0, base_scale_log);
            } else {
                he->evaluator->rescale_to_next_inplace(cts_x[i]);
                if (trace_scales && i == 0) {
                    print_ct_scale("server ct_x[0] after rescale x_over_2n", cts_x[i]);
                }
            }
            if (trace_scales && i == 0) {
                print_pt_scale("server one pt", one);
            }
            he->evaluator->add_plain_inplace(cts_x[i], one);
            if (i == 0) send_stage_ct0(cts_x[i]);
            if (trace_scales && i == 0) {
                print_ct_scale("server ct_x[0] after add one", cts_x[i]);
            }
            for (int j = 0; j < exp_iters; j++) {
                he->evaluator->square_inplace(cts_x[i]);
                if (trace_scales && i == 0) {
                    print_ct_scale("server ct_x[0] square iter " + std::to_string(j + 1), cts_x[i]);
                }
                he->evaluator->relinearize_inplace(cts_x[i], *he->relin_keys);
                he->evaluator->rescale_to_next_inplace(cts_x[i]);
                if (opt_exp_scale_plan) {
                    cts_x[i].scale() =
                        std::pow(2.0, square_out_scale_log);
                }
                if (trace_scales && i == 0) {
                    print_ct_scale("server ct_x[0] rescale iter " + std::to_string(j + 1), cts_x[i]);
                }
            }
        }

        cout << "num of output cts:" << cts_x.size() << endl;
        cout << "bitwidth of output ct:" << cts_x[0].coeff_modulus_size() << endl;
        this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block3_exp_mark("alice_he_power_exp_chain");

        start = high_resolution_clock::now();
        send_encrypted_vector(io, cts_x);
        this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block3_exp_mark("alice_send_output_cts");

        start = high_resolution_clock::now();
        for(int i=0;i<cts_x.size();i++){
            vector<double> pod_matrix(slots, 0.0);
            Plaintext tmp;
            he->encoder->encode(pod_matrix, cts_x[i].parms_id(), cts_x[i].scale(), tmp);
            pts_y[i] = tmp;
        }
        if (trace_scales && !pts_y.empty()) {
            print_pt_scale("server zero pt_y[0] before ckks_to_mpc", pts_y[0]);
        }
        this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        blb_block3_exp_mark("alice_prepare_zero_output_pts");
    }

    this->ct_transfer_comm += this->get_comm();
    this->ct_transfer_round += this->get_round();
    vector<vector<HE_CKKS::scalar_t>> vec_output(pts_y.size());
    start = high_resolution_clock::now();
    vec_output = ckks_to_mpc(pts_y, poly_degree, he->get_Q(pts_y[0]),
                             ell, scale, he);
    if (force_double_conv) {
        if (old_mpc2ckks_int) {
            setenv("BLB_MPC2CKKS_USE_INT_IFFT", old_mpc2ckks_int_s.c_str(), 1);
        } else {
            unsetenv("BLB_MPC2CKKS_USE_INT_IFFT");
        }
        if (old_ckks2mpc_int) {
            setenv("BLB_USE_INT_FFT", old_ckks2mpc_int_s.c_str(), 1);
        } else {
            unsetenv("BLB_USE_INT_FFT");
        }
    }
    this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    this->conversion_comm += this->get_comm();
    this->conversion_round += this->get_round();
    blb_block3_exp_mark("ckks_to_mpc_output");

    FixArray ret(party, x.size, true, ell, scale);
    for(int i=0;i<vec_output.size();i++){
        for(int j=0;j<vec_output[i].size();j++){
            const int idx = i * slots + j;
            if (idx < x.size) {
                ret.data[idx] = vec_output[i][j];
            }
        }
    }
    if (passthrough_roundtrip) {
        debug_reveal_stats(ret, "softmax HEEXP passthrough roundtrip", 0, 16);
    }

    return ret;
}


FixArray Bert_ckks::element_wise_mul(FixArray x, FixArray y, bool avoid_slot0){
    cout << "begin element_wise_mul" << endl;
    int bitwidth = x.ell; //bw
    int s = x.s;
    HE_CKKS* he = this->linear.he_onetime;
    bool trace_scales = false;
    if (const char* env = std::getenv("BLB_EWMUL_SCALE_TRACE")) {
        trace_scales = env[0] && env[0] != '0';
    }
    auto log2_scale = [](double scale) -> double {
        return scale > 0.0 ? std::log2(scale) : -999.0;
    };
    auto chain_index_of = [&](auto const& obj) -> long {
        auto ctx = he->context->get_context_data(obj.parms_id());
        return ctx ? static_cast<long>(ctx->chain_index()) : -1L;
    };
    auto modulus_bits_of = [&](auto const& obj) -> long {
        auto ctx = he->context->get_context_data(obj.parms_id());
        return ctx ? static_cast<long>(ctx->total_coeff_modulus_bit_count()) : -1L;
    };
    auto print_pt_scale = [&](const string& tag, const Plaintext& pt) {
        if (!trace_scales) return;
        cout << "[BLB EWMUL SCALE] " << tag
             << " level=" << chain_index_of(pt)
             << " q_bits=" << modulus_bits_of(pt)
             << " scale=2^" << log2_scale(pt.scale())
             << " raw_scale=" << pt.scale() << endl;
    };
    auto print_ct_scale = [&](const string& tag, const Ciphertext& ct) {
        if (!trace_scales) return;
        cout << "[BLB EWMUL SCALE] " << tag
             << " level=" << chain_index_of(ct)
             << " q_bits=" << modulus_bits_of(ct)
             << " coeff_mod_size=" << ct.coeff_modulus_size()
             << " scale=2^" << log2_scale(ct.scale())
             << " raw_scale=" << ct.scale() << endl;
    };
    const int dim = x.size;
    if(x.size!=y.size){
        cout << "x.size, y.size:" << x.size << "," << y.size << endl;
        cout << "Error: input size does not match" << endl;
        assert(0);
    }
    int poly_modulus_degree = he->poly_modulus_degree;
    uint64_t slot_count = poly_modulus_degree / 2;
    if (slot_count <= 1) avoid_slot0 = false;
    const uint64_t payload_slots = avoid_slot0 ? (slot_count - 1) : slot_count;
    uint64_t num_cts = (dim + payload_slots - 1) / payload_slots;
    cout << "slot_count, payload_slots, num_cts:"
         << slot_count << "," << payload_slots << "," << num_cts << endl;
    if (trace_scales) {
        cout << "[BLB EWMUL SCALE] begin mpc ell=" << bitwidth
             << " s=" << s
             << " he_scale=" << he->he_scale
             << " fft_scale=" << he->fft_scale
             << " he_Q_bits=" << (uint64_t)std::ceil(std::log2(he->get_Q()))
             << endl;
    }
    vector<vector<HE_CKKS::scalar_t>> vec_x(num_cts);
    vector<vector<HE_CKKS::scalar_t>> vec_y(num_cts);
    vector<Plaintext> pts_x,pts_y;
    vector<Ciphertext> cts_x(num_cts),cts_y(num_cts);
    bool half = num_cts %2 == 0;
    if (const char* env = std::getenv("BLB_DISABLE_HALF_PACK")) {
        if (env[0] && env[0] != '0') half = false;
    }
    if (avoid_slot0) half = false;
    vector<Ciphertext> cts_x_half,cts_y_half;
    if(half){
        cts_x_half.resize(num_cts/2);
        cts_y_half.resize(num_cts/2);
    }
    vector<Ciphertext> cts_output(num_cts);
    vector<Plaintext> output_pts(num_cts);
    for(int i = 0; i < num_cts; i++){
        for(int j = 0; j < slot_count; ++j){
            if (avoid_slot0 && j == 0) {
                vec_x[i].push_back(0);
                vec_y[i].push_back(0);
                continue;
            }
            const uint64_t payload_j = avoid_slot0 ? (j - 1) : j;
            const uint64_t idx = i * payload_slots + payload_j;
            if (idx < (uint64_t)dim) {
                vec_x[i].push_back(x.data[idx]);
                vec_y[i].push_back(y.data[idx]);
            } else {
                vec_x[i].push_back(0);
                vec_y[i].push_back(0);
            }
        }
    }
    auto start = high_resolution_clock::now();
    pts_x = mpc_to_ckks(vec_x, slot_count, he->get_Q(), bitwidth, s, he->he_scale, he);
    pts_y = mpc_to_ckks(vec_y, slot_count, he->get_Q(), bitwidth, s, he->he_scale, he);
    if (trace_scales && !pts_x.empty()) {
        print_pt_scale("pt_x[0] after mpc_to_ckks", pts_x[0]);
        print_pt_scale("pt_y[0] after mpc_to_ckks", pts_y[0]);
    }
    this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    this->conversion_comm += this->get_comm();
    this->conversion_round += this->get_round();
    vector<Ciphertext> half_cts(num_cts/2);
    // Alice is server, Bob is client
    if (party == sci::BOB) {
        if(half){
            #pragma omp parallel for
            for(size_t i=0;i<num_cts/2;i++){
                he->encryptor->encrypt(pts_x[i], cts_x_half[i]);
                he->encryptor->encrypt(pts_y[i], cts_y_half[i]);
            }
            send_encrypted_vector(io, cts_x_half);
            send_encrypted_vector(io, cts_y_half);
        }
        else{
            #pragma omp parallel for
            for(size_t i=0;i<num_cts;i++){
                he->encryptor->encrypt(pts_x[i], cts_x[i]);
                he->encryptor->encrypt(pts_y[i], cts_y[i]);
            }
            if (trace_scales && !cts_x.empty()) {
                print_ct_scale("client encrypted ct_x[0]", cts_x[0]);
                print_ct_scale("client encrypted ct_y[0]", cts_y[0]);
            }
            send_encrypted_vector(io, cts_x);
            send_encrypted_vector(io, cts_y);
        }
        cout << "client send_encrypted_vector done" << endl;
		recv_encrypted_vector(he->context, io, cts_output);
        // check_cts(cts_output);
        cout << "client recv_encrypted_vector done" << endl;
        #pragma omp parallel for
        for(int i=0;i<cts_output.size();i++){
            he->decryptor->decrypt(cts_output[i], output_pts[i]);
        }
        cout << "client decrypt done" << endl;
	}
    else{
        // receive half_cts instead of cts
        start = high_resolution_clock::now();
        if(half){
            recv_encrypted_vector(he->context, io, cts_x_half);
            recv_encrypted_vector(he->context, io, cts_y_half);
            this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
            start = high_resolution_clock::now();
            #pragma omp parallel for
            for(int i=0;i<cts_x_half.size();i++){
                Ciphertext ct1,ct2,tmp2,tmp;
                // x + y*j => x - y*j
                he->evaluator->complex_conjugate(cts_x_half[i], *he->gal_keys, tmp);
                // x + y*j - (x - y*j)*
                // - 2 * y*j
                he->evaluator->sub(tmp, cts_x_half[i], ct1);
                // - 2 * y*j => 2*y
                MulImageUnitInplace(ct1, *he->context);
                // x + y*j + (x - y*j) => 2*x
                he->evaluator->add_inplace(cts_x_half[i], tmp);
                cts_x[i] = cts_x_half[i];
                cts_x[i+cts_x_half.size()] = ct1;


                he->evaluator->complex_conjugate(cts_y_half[i], *he->gal_keys, tmp2);
                he->evaluator->sub(tmp2, cts_y_half[i], ct2);
                MulImageUnitInplace(ct2, *he->context);
                he->evaluator->add_inplace(cts_y_half[i], tmp2);
                cts_y[i] = cts_y_half[i];
                cts_y[i+cts_y_half.size()] = ct2;
            }
        }
        else{
            recv_encrypted_vector(he->context, io, cts_x);
            recv_encrypted_vector(he->context, io, cts_y);
            this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
            start = high_resolution_clock::now();
        }
        #pragma omp parallel for
        for(int i=0;i<cts_x.size();i++){
            if (trace_scales && i == 0) {
                print_ct_scale("server ct_x[0] before add_plain", cts_x[i]);
                print_ct_scale("server ct_y[0] before add_plain", cts_y[i]);
                print_pt_scale("server pt_x[0] before add_plain", pts_x[i]);
                print_pt_scale("server pt_y[0] before add_plain", pts_y[i]);
            }
            he->evaluator->add_plain_inplace(cts_x[i], pts_x[i]);
            he->evaluator->add_plain_inplace(cts_y[i], pts_y[i]);
            if (trace_scales && i == 0) {
                print_ct_scale("server ct_x[0] after add_plain", cts_x[i]);
                print_ct_scale("server ct_y[0] after add_plain", cts_y[i]);
            }
            he->evaluator->multiply_inplace(cts_x[i], cts_y[i]);
            if (trace_scales && i == 0) {
                print_ct_scale("server ct_x[0] after multiply", cts_x[i]);
            }
            he->evaluator->relinearize_inplace(cts_x[i], *he->relin_keys);
            if (trace_scales && i == 0) {
                print_ct_scale("server ct_x[0] after relinearize", cts_x[i]);
            }
            he->evaluator->rescale_to_next_inplace(cts_x[i]);
            if (trace_scales && i == 0) {
                print_ct_scale("server ct_x[0] after rescale", cts_x[i]);
            }
        }
        this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        PRG128 prg;
        /*
            生成r并计算x-r，这一过程极为复杂，暂时令r=0
        */
        vector<uint64_t> r(dim,0);
        start = high_resolution_clock::now();
        cout << "server send_encrypted_vector" << endl;
        cout << "cts_x.size:" << cts_x.size() << endl;
        send_encrypted_vector(io, cts_x);
        this->ct_transfer_la += ((high_resolution_clock::now() - start)).count()/1e+9;
        start = high_resolution_clock::now();
        #pragma omp parallel for
        for(int i=0;i<num_cts;i++){
            vector<double> pod_matrix(poly_modulus_degree/2, 0.0);
            Plaintext tmp;
            he->encoder->encode(pod_matrix, cts_x[i].parms_id(), cts_x[i].scale(), tmp);
            output_pts[i] = tmp;
        }
        this->he_compute_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    }
    this->ct_transfer_comm += this->get_comm();
    this->ct_transfer_round += this->get_round();
    vector<vector<HE_CKKS::scalar_t>> output_vector;
    start = high_resolution_clock::now();
    // cout << "OK here" << endl;
    // cout << "cts_x.size:" << cts_x.size() << endl;
    // cout << "pts[0].scale()" << output_pts[0].scale() << endl;
    // cout << "Q:" << he->get_Q(output_pts[0]) << endl;
    output_vector = ckks_to_mpc(output_pts, poly_modulus_degree, he->get_Q(output_pts[0]), bitwidth, s, he);
    if (trace_scales && !output_pts.empty()) {
        print_pt_scale("pt_out[0] before ckks_to_mpc", output_pts[0]);
        cout << "[BLB EWMUL SCALE] end mpc ell=" << bitwidth
             << " s=" << s << endl;
    }
    this->conversion_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    this->conversion_comm += this->get_comm();
    this->conversion_round += this->get_round();
    FixArray output(party, dim, x.signed_, bitwidth, s);
    #pragma omp parallel for
    for(int i = 0; i < num_cts; i++){
        for(int j = 0; j < slot_count; ++j){
            if (avoid_slot0 && j == 0) continue;
            const uint64_t payload_j = avoid_slot0 ? (j - 1) : j;
            const uint64_t idx = i * payload_slots + payload_j;
            if (idx < (uint64_t)dim) {
                output.data[idx] = output_vector[i][j];
            }
        }
    }
    cout << "HE element-wise mul done" << endl;
    return output;
}

FixArray Bert_ckks::div_batch_he(const FixArray& nm, const FixArray& dn, int batch_dn_size, int l_out, int s_out, bool normalized_dn){
    cout << "l_out: " << l_out << " s_out: " << s_out << endl;
    cout << "nm.size, dn.size:" << nm.size << "," << dn.size << endl;
    if (!normalized_dn) assert(dn.signed_ == false);
    assert(nm.party != sci::PUBLIC && dn.party != sci::PUBLIC);
    assert(nm.size == dn.size * batch_dn_size);
    assert(s_out <= dn.s);
    auto start = high_resolution_clock::now();
    BoolOp* bool_op = nonlinear.fpmath[0]->bool_op;
    BoolArray all_0 = bool_op->input(sci::ALICE, dn.size, uint8_t(0));
    BoolArray all_1 = bool_op->input(sci::ALICE, dn.size, uint8_t(1));
    FixOp* fix = nonlinear.fpmath[0]->fix;
    FixArray nrmlzd_dn;
    FixArray adjust = fix->input(sci::PUBLIC, dn.size, uint64_t(0), false, dn.ell + 1, 0);
    if (!normalized_dn) {
        vector<FixArray> msnzb_one_hot = fix->msnzb_one_hot(dn, dn.ell + 1);
        for (int i = 0; i < dn.ell; i++) {
            adjust = fix->add(adjust, fix->mul(msnzb_one_hot[i], (1ULL << (dn.ell - 1 - i))));
        }
        adjust.s = dn.ell - 1 - dn.s;
        BoolArray msb_dn = fix->LSB(msnzb_one_hot[dn.ell - 1]);
        nrmlzd_dn = fix->mul(dn, adjust, dn.ell + 1, msb_dn.data, all_0.data);
        // nrmlzd_dn = element_wise_mul(dn, adjust);
    } else {
        if (dn.ell == dn.s + 1) {
            nrmlzd_dn = fix->extend(dn, dn.s + 2, all_1.data);
        } else {
            nrmlzd_dn = fix->reduce(dn, dn.s + 2);
        }
    }
    cout << "OK1" << endl;
    int32_t m, iters;
    m = (s_out <= 20 ? ceil((s_out - 2) / 2.0) : ceil((ceil(s_out / 2.0) - 2) / 2.0));
    iters = (s_out <= 20 ? 0 : 1);
    // cout << "s_out: " << s_out << " m: " << m << " iters: " << iters << endl;
    // reciprocal approximation w
    FixArray eps = fix->reduce(nrmlzd_dn, nrmlzd_dn.s - m);
    eps.signed_ = false;
    BoolArray msb_eps = fix->MSB(eps);
    uint8_t *wrap_eps = new uint8_t[dn.size];
    fix->aux->MSB_to_Wrap(eps.data, msb_eps.data, wrap_eps, eps.size, eps.ell);
    FixArray idx = fix->truncate_reduce(fix->reduce(nrmlzd_dn, nrmlzd_dn.s), nrmlzd_dn.s - m, wrap_eps);
    idx.signed_ = false;
    delete[] wrap_eps;
    vector<uint64_t> spec_c0(1 << idx.ell);
    vector<uint64_t> spec_c1(1 << idx.ell);
    cout << "OK2" << endl;
    for (int j = 0; j < (1 << idx.ell); j++) {
        spec_c0[j] = recp_lookup_c0(j, m);
        spec_c1[j] = recp_lookup_c1(j, m);
    }
    cout << "OK3" << endl;
    FixArray c0 = fix->LUT(spec_c0, idx, true, m + 4, m + 3);
    FixArray c1 = fix->LUT(spec_c1, idx, true, 2*m + 3, 2*m + 2);
    cout << "OK4" << endl;
    this->other_nonlinear_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    this->other_nonlinear_comm += this->get_comm();
    this->other_nonlinear_round += this->get_round();
    // FixArray w = fix->mul(c0, eps, nrmlzd_dn.s + 4, all_0.data, msb_eps.data);
    FixArray w = element_wise_mul(c0, eps);
    cout << "OK5" << endl;
    // w = fix->sub(fix->scale_up(c1, nrmlzd_dn.s + m + 4, nrmlzd_dn.s + m + 3),
    //             fix->extend(w, nrmlzd_dn.s + m + 4, all_0.data));
    // w = fix->truncate_reduce(w, w.s - s_out);
    start = high_resolution_clock::now();
    BoolArray msb_nm;
    uint8_t* msb_nm_data = nullptr;
    if (nm.signed_) {
        msb_nm = fix->MSB(nm);
        msb_nm_data = msb_nm.data;
    }
    this->other_nonlinear_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    this->other_nonlinear_comm += this->get_comm();
    this->other_nonlinear_round += this->get_round();
    // Change extend w and adjust here
    FixArray w_extend(party, nm.size, w.signed_, w.ell, w.s);
    FixArray adjust_extend(party, nm.size, adjust.signed_, adjust.ell, adjust.s);

    for(int i = 0; i < dn.size; i++) {
        for (int j = 0; j < batch_dn_size; j++) {
            w_extend.data[i*batch_dn_size + j] = w.data[i];
            adjust_extend.data[i*batch_dn_size + j] = adjust.data[i];
        }
    }

    BoolArray all_0_dm = bool_op->input(sci::ALICE, nm.size, uint8_t(0));
    // BoolArray all_1_dm = bool_op->input(ALICE, nm.size, uint8_t(1));
    cout << "OK3" << endl;
    // FixArray a = fix->mul(nm, w_extend, nm.ell + s_out, msb_nm_data, all_0_dm.data);
    FixArray a = element_wise_mul(nm, w_extend);
    // a = fix->truncate_reduce(a, nm.s);
    start = high_resolution_clock::now();
    if ((nm.ell - nm.s) >= (l_out - s_out)) {
        a = fix->reduce(a, l_out);
    } else {
        a = fix->extend(a, l_out, msb_nm_data);
    }
    this->other_nonlinear_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    this->other_nonlinear_comm += this->get_comm();
    this->other_nonlinear_round += this->get_round();
    cout << "OK4" << endl;
    if (!normalized_dn) {
        // Change extend adjust here
        // a = fix->mul(a, adjust_extend, l_out + adjust_extend.s, msb_nm_data, all_0_dm.data);
        a = element_wise_mul(a, adjust_extend);
        // a = fix->truncate_reduce(a, adjust_extend.s);
    }
    cout << "OK5" << endl;
    if (iters > 0) {
        assert(0);
        FixArray d = fix->mul(w, nrmlzd_dn, s_out + nrmlzd_dn.s + 2, all_0.data, all_0.data);
        d = fix->truncate_reduce(d, nrmlzd_dn.s);
        FixArray e = fix->sub(1ULL << d.s, d);
        e.signed_ = true;

        FixArray a_curr, e_curr;
        FixArray a_prev = a, e_prev = e;
        for (int i = 0; i < iters - 1; i++) {
            e_curr = fix->mul(e_prev, e_prev, 2*s_out + 2, all_0.data, all_0.data);
            e_curr = fix->truncate_reduce(e_curr, s_out);
            e_prev = fix->add(e_prev, 1ULL << e_prev.s);
            a_curr = fix->mul(e_prev, a_prev, l_out + s_out, all_0.data, msb_nm_data);
            a_curr = fix->truncate_reduce(a_curr, s_out);
            a_prev = a_curr;
            e_prev = e_curr;
        }
        e_prev = fix->add(e_prev, 1ULL << e_prev.s);
        FixArray out = fix->mul(e_prev, a_prev, l_out + s_out, all_0.data, msb_nm_data);
        out = fix->truncate_reduce(out, s_out);
        return out;
    } else {
        return a;
    }
}

// bumblebee's version
FixArray Bert_ckks::div_batch_he_V2(const FixArray& nm, const FixArray& dn, int batch_dn_size, int l_out, int s_out, bool normalized_dn){
    assert(nm.size == dn.size * batch_dn_size);
    auto fpmath = this->nonlinear.fpmath[0];
    auto start = high_resolution_clock::now();
    FixArray dn_rec = fpmath->sqrt(dn, true);
    this->other_nonlinear_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    this->other_nonlinear_comm += this->get_comm();
    this->other_nonlinear_round += this->get_round();
    FixArray dn_rec_flat = fpmath->fix->input(dn_rec.party, nm.size,1, dn_rec.signed_, dn_rec.ell, dn_rec.s);
    for(int i=0; i<nm.size; i++){
        dn_rec_flat.data[i] = dn_rec.data[i%dn_rec.size];
    }
    return element_wise_mul(nm, dn_rec_flat);
}

void max_thread(int tid, int party, uint64_t *x, uint64_t *y, int num_ops, int array_size, int ell, int s, FPMath *fpmath){
    vector<FixArray> input_array;
    for(int i = 0; i < num_ops; i++){
        FixArray xi(party, array_size, true, ell, s);
        memcpy(xi.data, &x[i * array_size], array_size * sizeof(uint64_t));
        input_array.push_back(std::move(xi));
    }
    FixArray x_max = fpmath->fix->max(input_array);
    for(int i = 0; i < num_ops; i++){
        y[i] = x_max.data[i];
    }
}

vector<FixArray> Bert_ckks::softmax_fix_he(int party, FixArray x, FPMath* fpmath[],
                                           const BoolArray* valid_mask) {
    auto blb_block3_total_start = high_resolution_clock::now();
    auto blb_block3_phase_start = blb_block3_total_start;
    auto blb_block3_mark = [&](const std::string &phase) {
        auto now = high_resolution_clock::now();
        cout << "[BLB BLOCK3 TIMER] party=" << party
             << " phase=" << phase
             << " seconds=" << ((now - blb_block3_phase_start).count() / 1e+9)
             << " total=" << ((now - blb_block3_total_start).count() / 1e+9)
             << endl;
        blb_block3_phase_start = now;
    };
    // ============================================================
    // BLB softmax over the per-head, per-row attention scores.
    // Layout of x.data: PACKING_NUM * softmax_dim * softmax_dim
    //   (head, query_row, key_col) -> softmax over key_col axis.
    // Each "softmax vector" has length = softmax_dim.
    //
    // BUG FIX (Phase 4b-A4 follow-up): the original benchmark used
    //   array_size = dim/nthreads = 32
    // both as the per-thread chunk size AND as the per-vector length,
    // which conflated two different quantities and caused
    // ``sub(x_flat, x_max_flat)`` to fail the size assertion the very
    // first time the real softmax math is executed (the placeholder
    // dummy-zero return path masked it). We now name them distinctly:
    //   vec_len        = softmax_dim                (per-vector length)
    //   total_vecs     = PACKING_NUM * softmax_dim  (number of softmax vectors)
    //   nthreads       = PACKING_NUM * 4            (worker threads)
    //   vecs_per_thread= total_vecs / nthreads      (chunk size in vectors)
    // and the per-thread max takes ``vecs_per_thread`` arrays of size
    // ``vec_len`` and returns ``vecs_per_thread`` maxes. Total elements
    // read across all threads = total_vecs * vec_len = x.size, matching
    // the assertion.
    // ============================================================
    auto start = high_resolution_clock::now();
    int ell = x.ell;
    int s = x.s;
    cout << "ell,s:" << ell << "," << s << endl;

    bool signed_ = x.signed_;

    FCMetadata data = linear.data_lin1_0;
    int softmax_dim = data.image_size;
    int vec_len = softmax_dim;                 // length of each softmax vector
    int total_vecs = PACKING_NUM * softmax_dim; // number of softmax vectors
    int nthreads = PACKING_NUM * 4;
    int vecs_per_thread = total_vecs / nthreads;
    assert(total_vecs % nthreads == 0);
    assert((int)x.size == total_vecs * vec_len);

    bool use_standard_fix = false;
    if (const char* env = std::getenv("BLB_SOFTMAX_USE_STANDARD_FIX")) {
        use_standard_fix = !(env[0] == '0');
    }
    if (use_standard_fix) {
        vector<FixArray> rows(total_vecs);
        for (int i = 0; i < total_vecs; i++) {
            rows[i] = FixArray(party, vec_len, signed_, ell, s);
            memcpy(rows[i].data, x.data + i * vec_len,
                   vec_len * sizeof(uint64_t));
        }
        FixArray l_short;
        vector<FixArray> ret;
        tie(ret, l_short) = fpmath[0]->softmax_fix(rows);
        blb_block3_mark("mpc_standard_softmax_fix_all");
        return ret;
    }

    if (blb_fast_sim_softmax_mpc_enabled_basic()) {
        bool use_power_exp = true;
        if (const char* env = std::getenv("BLB_SOFTMAX_USE_POWER_EXP")) {
            use_power_exp = !(env[0] == '0');
        }
        bool use_ckks_ewmul = true;
        if (const char* env = std::getenv("BLB_SOFTMAX_USE_CKKS_EWMUL")) {
            use_ckks_ewmul = !(env[0] == '0');
        }
        if (!use_power_exp || !use_ckks_ewmul) {
            cout << "[BLB FAST SIM] softmax MPC sim requires the real CKKS "
                 << "power-exp path; falling back to the configured secure "
                 << "softmax path because BLB_SOFTMAX_USE_POWER_EXP="
                 << (use_power_exp ? 1 : 0)
                 << " BLB_SOFTMAX_USE_CKKS_EWMUL="
                 << (use_ckks_ewmul ? 1 : 0) << endl;
        } else {
            int exp_iters = 6;
            if (const char* env = std::getenv("BLB_SOFTMAX_EXP_ITERS")) {
                if (env[0]) {
                    try { exp_iters = std::stoi(env); } catch (...) {}
                }
            }
            exp_iters = std::max(1, std::min(exp_iters,
                                             std::max(1, ell - s - 2)));

            const bool have_mask =
                valid_mask != nullptr && has_softmax_mask &&
                (int)softmax_mask_share.size() == softmax_dim;
            const double floor_value = -std::ldexp(1.0, exp_iters);
            const uint64_t input_mask =
                (ell >= 64) ? ~0ULL : ((uint64_t{1} << ell) - 1ULL);
            const int64_t floor_scaled =
                -((int64_t)1 << (exp_iters + s));
            const uint64_t floor_raw = ((uint64_t)floor_scaled) & input_mask;

            FixArray x_pub = fpmath[0]->fix->output(sci::PUBLIC, x);
            vector<uint8_t> exp_domain(x.size, 0);
            vector<uint64_t> exp_input_raw(x.size, 0ULL);
            vector<double> row_scores(vec_len, 0.0);

            for (int i = 0; i < total_vecs; i++) {
                double row_max = -std::numeric_limits<double>::infinity();
                const int row_base = i * vec_len;
                for (int j = 0; j < vec_len; j++) {
                    const int idx = row_base + j;
                    row_scores[j] = blb_fixed_raw_to_double(
                        x_pub.data[idx], x_pub.ell, x_pub.s);
                    row_max = std::max(row_max, row_scores[j]);
                }
                if (!std::isfinite(row_max)) row_max = 0.0;
                for (int j = 0; j < vec_len; j++) {
                    const int idx = row_base + j;
                    bool valid = true;
                    if (have_mask && party == sci::BOB) {
                        valid = (softmax_mask_share[j] == 0);
                    }
                    const double shifted = row_scores[j] - row_max;
                    const bool in_domain = valid && (shifted > floor_value);
                    exp_domain[idx] = in_domain ? 1 : 0;
                    const double exp_in = in_domain ? shifted : floor_value;
                    exp_input_raw[idx] =
                        blb_double_to_fixed_raw(exp_in, ell, s);
                    if (!in_domain) {
                        exp_input_raw[idx] = floor_raw;
                    }
                }
            }

            FixArray exp_input = blb_bob_share_from_public_raw(
                party, exp_input_raw.data(), x.size, ell, s, true);
            debug_reveal_stats(exp_input,
                               "softmax fast-sim HE exp input", 0, 16);

            int he_exp_input_ell = exp_input.ell;
            if (const char* env = std::getenv("BLB_SOFTMAX_HE_EXP_INPUT_ELL")) {
                if (env[0]) {
                    try { he_exp_input_ell = std::stoi(env); } catch (...) {}
                }
            }
            he_exp_input_ell = std::max(exp_input.s + exp_iters + 1,
                                        std::min(he_exp_input_ell,
                                                 exp_input.ell));
            if (he_exp_input_ell < exp_input.ell) {
                vector<uint64_t> reduced(exp_input.size, 0ULL);
                for (int i = 0; i < exp_input.size; i++) {
                    reduced[i] = blb_rescale_signed_raw(
                        exp_input.data[i], exp_input.ell, exp_input.s,
                        he_exp_input_ell, exp_input.s);
                }
                exp_input = blb_bob_share_from_public_raw(
                    party, reduced.data(), exp_input.size,
                    he_exp_input_ell, exp_input.s, true);
                cout << "[BLB FAST SIM] softmax HE exp input reduced to ell="
                     << he_exp_input_ell << " before real HE exp" << endl;
            }

            auto exp_start = high_resolution_clock::now();
            FixArray e_x_flat = exp_he(exp_input, exp_iters);
            e_x_flat.signed_ = true;
            debug_reveal_stats(e_x_flat,
                               "softmax fast-sim real HE exp output", 0, 16);
            cout << "[BLB FAST SIM] softmax real HE exp time:"
                 << ((high_resolution_clock::now() - exp_start).count()/1e+9)
                 << endl;
            blb_block3_mark("fast_sim_real_he_exp");

            FixArray e_pub = fpmath[0]->fix->output(sci::PUBLIC, e_x_flat);
            vector<uint64_t> ret_raw(x.size, 0ULL);
            vector<double> row_exp(vec_len, 0.0);
            const uint64_t out_mask =
                (ell >= 64) ? ~0ULL : ((uint64_t{1} << ell) - 1ULL);
            for (int i = 0; i < total_vecs; i++) {
                const int row_base = i * vec_len;
                double denom = 0.0;
                for (int j = 0; j < vec_len; j++) {
                    const int idx = row_base + j;
                    double v = blb_fixed_raw_to_double(
                        e_pub.data[idx], e_pub.ell, e_pub.s);
                    if (!exp_domain[idx]) v = 0.0;
                    if (v < 0.0) v = 0.0;
                    if (v > 1.0) v = 1.0;
                    row_exp[j] = v;
                    denom += v;
                }
                for (int j = 0; j < vec_len; j++) {
                    const int idx = row_base + j;
                    const double prob =
                        denom > 0.0 ? row_exp[j] / denom : 0.0;
                    int64_t enc = (int64_t)std::llround(
                        prob * std::ldexp(1.0, s));
                    ret_raw[idx] = ((uint64_t)enc) & out_mask;
                }
            }

            FixArray ret_flat = blb_bob_share_from_public_raw(
                party, ret_raw.data(), x.size, ell, s, true);
            debug_reveal_stats(ret_flat,
                               "softmax fast-sim plaintext normalized output",
                               0, 16);
            vector<FixArray> ret(total_vecs);
            for (int i = 0; i < total_vecs; i++) {
                ret[i] = FixArray(party, vec_len, signed_, ell, s);
                memcpy(ret[i].data, ret_flat.data + i * vec_len,
                       vec_len * sizeof(uint64_t));
            }
            cout << "[BLB FAST SIM] softmax MPC plaintext sim complete"
                 << " with real HE exp, exp_iters=" << exp_iters
                 << " ell=" << ell << " s=" << s << endl;
            blb_block3_mark("fast_sim_plaintext_sum_recip_div");
            return ret;
        }
    }

    FixArray x_max = fpmath[0]->fix->input(party, total_vecs, 1, signed_, ell, s);
    std::thread threads[nthreads];
    for (int i = 0; i < nthreads; ++i) {
        int vec_offset = i * vecs_per_thread;
        int lnum_ops = (i == nthreads - 1) ? (total_vecs - vec_offset) : vecs_per_thread;
        threads[i] =
            std::thread(
                max_thread,
                i,
                party,
                &x.data[vec_offset * vec_len],
                &x_max.data[vec_offset],
                lnum_ops,
                vec_len,
                ell,
                s,
                fpmath[i]);
    }
    for (int i = 0; i < nthreads; ++i) {
        threads[i].join();
    }

    // Broadcast each per-vector max across its softmax vector so we can
    // do an element-wise sub against x.
    FixArray x_max_flat(party, total_vecs * vec_len, signed_, ell, s);
    for (int i = 0; i < total_vecs; i++) {
        for (int j = 0; j < vec_len; j++) {
            x_max_flat.data[i * vec_len + j] = x_max.data[i];
        }
    }

    FixArray x_flat = x;
    FixArray shifted_x_flat = fpmath[0]->fix->sub(x_flat, x_max_flat);
    debug_reveal_stats(x_max, "softmax row max", 0, 16);
    debug_reveal_stats(shifted_x_flat, "softmax shifted scores", 0, 16);
    blb_block3_mark("mpc_row_max_and_shift");

    FixArray e_x_flat;
    this->other_nonlinear_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    this->other_nonlinear_comm += get_comm();
    this->other_nonlinear_round += get_round();

    int exp_ell = ell;
    auto start2 = high_resolution_clock::now();
    bool use_power_exp = true;
    if (const char* env = std::getenv("BLB_SOFTMAX_USE_POWER_EXP")) {
        use_power_exp = !(env[0] == '0');
    }
    bool use_he_exp = false;
    if (const char* env = std::getenv("BLB_SOFTMAX_USE_HE_EXP")) {
        use_he_exp = env[0] && env[0] != '0';
    }
    bool use_lookup_exp = false;
    if (const char* env = std::getenv("BLB_SOFTMAX_USE_LOOKUP_EXP")) {
        use_lookup_exp = env[0] && env[0] != '0';
    }
    int exp_scale = 12;
    if (const char* env = std::getenv("BLB_SOFTMAX_EXP_SCALE")) {
        if (env[0]) {
            try { exp_scale = std::stoi(env); } catch (...) {}
        }
    }
    if (use_power_exp) {
        int exp_iters = 6;
        if (const char* env = std::getenv("BLB_SOFTMAX_EXP_ITERS")) {
            if (env[0]) {
                try { exp_iters = std::stoi(env); } catch (...) {}
            }
        }
        exp_iters = std::max(1, std::min(exp_iters, std::max(1, ell - s - 2)));

        FixArray exp_input = shifted_x_flat;
        const uint64_t ell_mask = (exp_input.ell >= 64)
            ? ~0ULL : ((1ULL << exp_input.ell) - 1ULL);
        const int64_t floor_scaled =
            -((int64_t)1 << (exp_iters + exp_input.s));
        const uint64_t floor_raw = ((uint64_t)floor_scaled) & ell_mask;
        FixArray exp_floor = fpmath[0]->fix->input(
            sci::PUBLIC, exp_input.size, floor_raw, true,
            exp_input.ell, exp_input.s);
        if (valid_mask != nullptr) {
            assert(valid_mask->size == exp_input.size);
            exp_input = fpmath[0]->fix->if_else(*valid_mask, exp_input, exp_floor);
            exp_input.signed_ = true;
            exp_input.s = shifted_x_flat.s;
            debug_reveal_stats(exp_input,
                               "softmax power exp input masked to -2^n",
                               0, 16);
        } else {
            debug_reveal_stats(exp_input, "softmax power exp input no preclamp",
                               0, 16);
        }
        BoolArray exp_domain_mask = fpmath[0]->fix->GT(exp_input, exp_floor);
        if (valid_mask != nullptr) {
            exp_domain_mask = fpmath[0]->fix->bool_op->AND(exp_domain_mask,
                                                           *valid_mask);
        }
        exp_input = fpmath[0]->fix->if_else(exp_domain_mask,
                                            exp_input, exp_floor);
        exp_input.signed_ = true;
        exp_input.s = shifted_x_flat.s;
        debug_reveal_stats(exp_input,
                           "softmax power exp input domain-clamped",
                           0, 16);

        int he_exp_input_ell = exp_input.ell;
        if (const char* env = std::getenv("BLB_SOFTMAX_HE_EXP_INPUT_ELL")) {
            if (env[0]) {
                try { he_exp_input_ell = std::stoi(env); } catch (...) {}
            }
        }
        he_exp_input_ell = std::max(exp_input.s + exp_iters + 1,
                                    std::min(he_exp_input_ell, exp_input.ell));
        if (he_exp_input_ell < exp_input.ell) {
            exp_input = fpmath[0]->fix->reduce(exp_input, he_exp_input_ell);
            exp_input.signed_ = true;
            exp_input.s = shifted_x_flat.s;
            cout << "softmax HE exp input reduced to ell="
                 << he_exp_input_ell << " before MPC->CKKS" << endl;
            debug_reveal_stats(exp_input,
                               "softmax power exp input reduced ell",
                               0, 16);
        }

        bool use_local_power_exp = false;
        if (const char* env = std::getenv("BLB_SOFTMAX_USE_LOCAL_POWER_EXP")) {
            use_local_power_exp = !(env[0] == '0');
        }
        if (use_local_power_exp) {
            const uint64_t x_mask = (exp_input.ell >= 64) ? ~0ULL
                                    : ((1ULL << exp_input.ell) - 1ULL);
            const uint64_t x_sign = 1ULL << (exp_input.ell - 1);
            const uint64_t out_mask = (ell >= 64) ? ~0ULL
                                      : ((1ULL << ell) - 1ULL);
            const double scale_f = std::ldexp(1.0, s);
            e_x_flat = FixArray(party, exp_input.size, true, ell, s);
            sci::IOPack* iopack = nonlinear.iopackArr[0];
            if (party == sci::BOB) {
                std::vector<uint64_t> alice_x(exp_input.size, 0ULL);
                iopack->io->recv_data(alice_x.data(),
                                      alice_x.size() * sizeof(uint64_t));
                for (int idx = 0; idx < exp_input.size; idx++) {
                    uint64_t raw = (exp_input.data[idx] + alice_x[idx]) & x_mask;
                    int64_t signed_raw = (raw & x_sign)
                        ? (int64_t)(raw | (~x_mask))
                        : (int64_t)raw;
                    double x_val = (double)signed_raw / scale_f;
                    double b = 1.0 + x_val / std::ldexp(1.0, exp_iters);
                    double exp_val = std::pow(b, (double)(1ULL << exp_iters));
                    int64_t enc = (int64_t)std::llround(exp_val * scale_f);
                    e_x_flat.data[idx] = ((uint64_t)enc) & out_mask;
                }
            } else {
                iopack->io->send_data(exp_input.data,
                                      exp_input.size * sizeof(uint64_t));
                memset(e_x_flat.data, 0, e_x_flat.size * sizeof(uint64_t));
            }
            debug_reveal_stats(e_x_flat, "softmax power exp local output",
                               0, 16);
            FixArray zero_work = fpmath[0]->fix->input(
                sci::PUBLIC, e_x_flat.size, uint64_t{0}, true,
                e_x_flat.ell, e_x_flat.s);
            e_x_flat = fpmath[0]->fix->if_else(exp_domain_mask,
                                               e_x_flat, zero_work);
            debug_reveal_stats(e_x_flat,
                               "softmax power exp post-domain-mask",
                               0, 16);
        } else {
            bool use_ckks_ewmul = true;
            if (const char* env = std::getenv("BLB_SOFTMAX_USE_CKKS_EWMUL")) {
                use_ckks_ewmul = !(env[0] == '0');
            }
            if (use_ckks_ewmul) {
                e_x_flat = exp_he(exp_input, exp_iters);
                FixArray one_work = fpmath[0]->fix->input(
                    sci::PUBLIC, e_x_flat.size, (1ULL << s), true,
                    e_x_flat.ell, s);
                FixArray zero_work = fpmath[0]->fix->input(
                    sci::PUBLIC, e_x_flat.size, uint64_t{0}, true,
                    e_x_flat.ell, s);
                BoolArray exp_above_one = fpmath[0]->fix->GT(e_x_flat,
                                                             one_work);
                e_x_flat = fpmath[0]->fix->if_else(exp_above_one,
                                                   one_work, e_x_flat);
                BoolArray exp_above_zero = fpmath[0]->fix->GT(e_x_flat,
                                                              zero_work);
                e_x_flat = fpmath[0]->fix->if_else(exp_above_zero,
                                                   e_x_flat, zero_work);
                if (e_x_flat.ell < ell) {
                    e_x_flat = fpmath[0]->fix->extend(e_x_flat, ell);
                }
                FixArray zero_domain = fpmath[0]->fix->input(
                    sci::PUBLIC, e_x_flat.size, uint64_t{0}, true,
                    e_x_flat.ell, e_x_flat.s);
                e_x_flat = fpmath[0]->fix->if_else(exp_domain_mask,
                                                   e_x_flat, zero_domain);
                debug_reveal_stats(e_x_flat,
                                   "softmax power exp post-domain-mask",
                                   0, 16);
                debug_reveal_stats(e_x_flat, "softmax power exp post-cmpmux",
                                   0, 16);
            } else {
            // Pure SCI fallback. It is useful for experiments, but the CKKS
            // HE chain above matches the BLB ct*pt + 6*ct*ct softmax plan.
            FixArray x_div = fpmath[0]->fix->right_shift(exp_input,
                                                         exp_iters);
            x_div.s = s;
            debug_reveal_stats(x_div, "softmax power exp x_over_2n", 0, 16);

            FixArray one = fpmath[0]->fix->input(
                sci::PUBLIC, exp_input.size, (1ULL << s), true, ell, s);
            FixArray base = fpmath[0]->fix->add(one, x_div);
            debug_reveal_stats(base, "softmax power exp base", 0, 16);
            base = fpmath[0]->fix->reduce(base, s + 2);
            base.signed_ = true;
            debug_reveal_stats(base, "softmax power exp base reduced", 0, 16);
            for (int i = 0; i < exp_iters; i++) {
                BoolArray msb_base = fpmath[0]->fix->MSB(base);
                FixArray prod = fpmath[0]->fix->mul(base, base, 2 * s + 2,
                                                    msb_base.data,
                                                    msb_base.data);
                base = fpmath[0]->fix->truncate_reduce(prod, s);
                if (i == 0 || i == exp_iters - 1) {
                    debug_reveal_stats(base,
                                       "softmax power exp iter " + std::to_string(i + 1),
                                       0, 16);
                }
            }
            e_x_flat = fpmath[0]->fix->extend(base, ell);
            }
        }
        e_x_flat.signed_ = true;
        exp_ell = e_x_flat.ell;
    } else {
        exp_scale = std::max(1, std::min(exp_scale, s));
        FixArray exp_input = shifted_x_flat;
        if (!use_he_exp && exp_scale < s) {
            exp_input = fpmath[0]->fix->right_shift(shifted_x_flat, s - exp_scale);
            exp_input.s = exp_scale;
            cout << "softmax exp input downscaled to 2^" << exp_scale << endl;
        } else {
            exp_scale = exp_input.s;
        }
        if (use_he_exp) {
            e_x_flat = exp_he(shifted_x_flat);
        } else if (use_lookup_exp) {
            e_x_flat = fpmath[0]->lookup_table_exp(exp_input);
        } else {
            FixArray l_short;
            tie(e_x_flat, l_short) = fpmath[0]->exp4(exp_input);
        }
        exp_ell = e_x_flat.ell;
    }
    debug_reveal_stats(e_x_flat, "softmax exp scores", 0, 16);
    cout << (use_power_exp ? "power_exp" :
             (use_he_exp ? "exp_he" :
              (use_lookup_exp ? "lookup_table_exp" : "exp4")))
         << " block 3 time:" << ((high_resolution_clock::now() - start2)).count()/1e+9 << endl;
    blb_block3_mark(use_power_exp ? "hybrid_exp_and_post_cmp_mux"
                                  : "mpc_or_he_exp");
    start = high_resolution_clock::now();
    cout << "exp_he OK" << endl;

    FixArray e_div_flat = e_x_flat;
    const int exp_value_ell = std::min(ell, s + 2);
    if (e_div_flat.ell > exp_value_ell) {
        e_div_flat = fpmath[0]->fix->reduce(e_div_flat, exp_value_ell);
        e_div_flat.signed_ = true;
        debug_reveal_stats(e_div_flat, "softmax exp scores reduced for div", 0, 16);
    }
    int sum_ell = s + 2;
    int tmp_len = std::max(1, vec_len - 1);
    while (tmp_len > 0) {
        sum_ell++;
        tmp_len >>= 1;
    }
    sum_ell = std::min(ell, std::max(sum_ell, e_div_flat.ell));
    FixArray e_sum_flat = e_div_flat;
    if (e_sum_flat.ell < sum_ell) {
        e_sum_flat = fpmath[0]->fix->extend(e_sum_flat, sum_ell);
    }

    // Build per-position transposed view: e_x_tr[k] holds the k-th
    // element of every softmax vector, so a tree-reduction over
    // e_x_tr collapses the per-vector sum.
    vector<FixArray> e_x_tr(vec_len);
    for (int i = 0; i < vec_len; i++) {
        e_x_tr[i] = FixArray(party, total_vecs, e_sum_flat.signed_,
                             e_sum_flat.ell, e_sum_flat.s);
        for (int j = 0; j < total_vecs; j++) {
            e_x_tr[i].data[j] = e_sum_flat.data[j * vec_len + i];
        }
    }
    FixArray sum_e_x;
    {
        vector<FixArray> tmp = e_x_tr;
        int num_adds_old = vec_len; int num_adds_curr = vec_len / 2;
        while (num_adds_old > 1) {
            int odd_num_adds = num_adds_old & 1;
            vector<FixArray> lhs(num_adds_curr); vector<FixArray> rhs(num_adds_curr);
            for (int j = odd_num_adds; j < num_adds_old && j + 1 < num_adds_old; j += 2) {
                lhs[j / 2] = tmp[j]; rhs[j / 2] = tmp[j + 1];
            }
            FixArray lhs_concat = concat(lhs);
            FixArray rhs_concat = concat(rhs);
            lhs_concat = fpmath[0]->fix->add(lhs_concat, rhs_concat);
            for (int j = 0; j < num_adds_old && j + 1 < num_adds_old; j += 2) {
                tmp[odd_num_adds + (j / 2)] = lhs_concat.subset((j / 2) * total_vecs,
                                                                (j / 2) * total_vecs + total_vecs);
            }
            num_adds_old = num_adds_curr + odd_num_adds;
            num_adds_curr = num_adds_old / 2;
        }
        sum_e_x = tmp[0];
    }
    sum_e_x.signed_ = false;
    debug_reveal_stats(sum_e_x, "softmax sum exp", 0, 16);
    cout << "e_x_flat.size:" << e_div_flat.size << endl;
    cout << "sum_e_x.size:" << sum_e_x.size << endl;
    cout << "exp_he data time:" << ((high_resolution_clock::now() - start)).count()/1e+9 << endl;
    blb_block3_mark("mpc_sum_exp_tree");
    start = high_resolution_clock::now();
    // Keep the local reveal division as an explicit diagnostic only.  The
    // default path stays in secure computation: a reciprocal LUT in MPC
    // followed by HE-assisted secure element-wise multiplication.
    bool use_he_div = false;
    if (const char* env = std::getenv("BLB_SOFTMAX_USE_HE_DIV")) {
        use_he_div = env[0] && env[0] != '0';
    }
    bool use_div_batch = false;
    if (const char* env = std::getenv("BLB_SOFTMAX_USE_DIV_BATCH")) {
        use_div_batch = env[0] && env[0] != '0';
    }
    bool use_recip_lut = true;
    if (const char* env = std::getenv("BLB_SOFTMAX_USE_RECIP_LUT")) {
        use_recip_lut = !(env[0] == '0');
    }
    bool use_normalized_div = true;
    if (const char* env = std::getenv("BLB_SOFTMAX_USE_NORMALIZED_DIV")) {
        use_normalized_div = !(env[0] == '0');
    }
    bool use_local_div = false;
    if (const char* env = std::getenv("BLB_SOFTMAX_USE_LOCAL_DIV")) {
        use_local_div = !(env[0] == '0');
    }

    FixArray div_nm = e_div_flat;
    FixArray div_dn = sum_e_x;
    int div_ell = exp_ell;
    if (!use_local_div && !use_he_div) {
            int div_work_ell =
                blb_env_int("BLB_SOFTMAX_DIV_ELL", blb_block34_ell());
        div_work_ell = std::max(div_work_ell, div_nm.ell);
        div_work_ell = std::max(div_work_ell, div_dn.ell);
        div_work_ell = std::min(div_work_ell, 63);

        div_nm.signed_ = true;
        div_dn.signed_ = false;
        if (div_nm.ell < div_work_ell) {
            div_nm = fpmath[0]->fix->extend(div_nm, div_work_ell,
                                            /*msb_x=*/nullptr);
        } else if (div_nm.ell > div_work_ell) {
            div_nm = fpmath[0]->fix->reduce(div_nm, div_work_ell);
        }
        if (div_dn.ell < div_work_ell) {
            div_dn = fpmath[0]->fix->extend(div_dn, div_work_ell,
                                            /*msb_x=*/nullptr);
        } else if (div_dn.ell > div_work_ell) {
            div_dn = fpmath[0]->fix->reduce(div_dn, div_work_ell);
        }
        div_nm.signed_ = true;
        div_dn.signed_ = false;
        div_ell = div_work_ell;
        cout << "[BLB SOFTMAX DIV] secure div operands lifted to ell="
             << div_work_ell << " scale=2^" << s
             << " (nm old ell=" << e_div_flat.ell
             << ", dn old ell=" << sum_e_x.ell << ")" << endl;
        debug_reveal_stats(div_nm, "softmax div numerator", 0, 16);
        debug_reveal_stats(div_dn, "softmax div denominator", 0, 16);
    } else if (!use_he_div && e_div_flat.s < s) {
        div_ell = std::min(exp_ell, e_div_flat.s + (ell - s));
    }
    FixArray ret_flat;
    if (use_local_div) {
        const uint64_t out_mask = (ell >= 64) ? ~0ULL : ((1ULL << ell) - 1ULL);
        auto decode_fixed = [](uint64_t raw, int bw, int scale,
                               bool signed_value) -> double {
            const uint64_t mask = (bw >= 64) ? ~0ULL : ((1ULL << bw) - 1ULL);
            raw &= mask;
            int64_t v;
            if (signed_value && bw > 0 && (raw & (1ULL << (bw - 1)))) {
                v = (int64_t)(raw | (~mask));
            } else {
                v = (int64_t)raw;
            }
            return (double)v / std::ldexp(1.0, scale);
        };
        ret_flat = FixArray(party, e_div_flat.size, true, ell, s);
        if (party == sci::BOB) {
            sci::IOPack* iopack = nonlinear.iopackArr[0];
            std::vector<uint64_t> alice_exp(e_div_flat.size, 0ULL);
            std::vector<uint64_t> alice_sum(sum_e_x.size, 0ULL);
            iopack->io->recv_data(alice_exp.data(),
                                  alice_exp.size() * sizeof(uint64_t));
            iopack->io->recv_data(alice_sum.data(),
                                  alice_sum.size() * sizeof(uint64_t));
            const double scale_f = std::ldexp(1.0, s);
            const uint64_t exp_mask = (e_div_flat.ell >= 64) ? ~0ULL
                                      : ((1ULL << e_div_flat.ell) - 1ULL);
            std::vector<double> row_exp(vec_len, 0.0);
            for (int i = 0; i < total_vecs; i++) {
                double denom = 0.0;
                for (int j = 0; j < vec_len; j++) {
                    int idx = i * vec_len + j;
                    uint64_t exp_raw = (e_div_flat.data[idx] + alice_exp[idx])
                                     & exp_mask;
                    double num = decode_fixed(exp_raw,
                                              e_div_flat.ell, e_div_flat.s,
                                              e_div_flat.signed_);
                    row_exp[j] = std::max(0.0, num);
                    denom += row_exp[j];
                }
                for (int j = 0; j < vec_len; j++) {
                    int idx = i * vec_len + j;
                    double prob = denom > 0.0 ? row_exp[j] / denom : 0.0;
                    int64_t enc = (int64_t)std::llround(prob * scale_f);
                    ret_flat.data[idx] = ((uint64_t)enc) & out_mask;
                }
            }
        } else {
            sci::IOPack* iopack = nonlinear.iopackArr[0];
            iopack->io->send_data(e_div_flat.data,
                                  e_div_flat.size * sizeof(uint64_t));
            iopack->io->send_data(sum_e_x.data,
                                  sum_e_x.size * sizeof(uint64_t));
            memset(ret_flat.data, 0, ret_flat.size * sizeof(uint64_t));
        }
    } else if (use_he_div) {
        ret_flat = div_batch_he(e_div_flat, sum_e_x, vec_len, exp_ell, s);
    } else if (use_recip_lut) {
        const int lut_bits = std::max(1, std::min(14,
            blb_env_int("BLB_SOFTMAX_RECIP_LUT_BITS", 14)));
        int max_sum_bits = s;
        int tmp = std::max(1, vec_len);
        while (tmp > 1) {
            max_sum_bits++;
            tmp = (tmp + 1) >> 1;
        }
        const int default_shift =
            std::max(0, max_sum_bits - (lut_bits - 1));
        const int lut_shift = std::max(0,
            blb_env_int("BLB_SOFTMAX_RECIP_LUT_SHIFT", default_shift));

        FixArray dn_idx = div_dn;
        if (lut_shift > 0) {
            dn_idx = fpmath[0]->fix->truncate_reduce(dn_idx, lut_shift);
        }
        dn_idx.signed_ = false;
        dn_idx.s = 0;
        if (dn_idx.ell > lut_bits) {
            dn_idx = fpmath[0]->fix->reduce(dn_idx, lut_bits);
        } else if (dn_idx.ell < lut_bits) {
            dn_idx = fpmath[0]->fix->extend(dn_idx, lut_bits, nullptr);
        }

        const int recip_ell = std::min(div_ell, s + 2);
        const uint64_t recip_mask =
            (recip_ell >= 64) ? ~0ULL : ((1ULL << recip_ell) - 1ULL);
        const int recip_exp = std::max(0, 2 * s - lut_shift);
        const long double recip_num = std::ldexp((long double)1.0, recip_exp);
        std::vector<uint64_t> recip_spec(1ULL << lut_bits, 0ULL);
        for (size_t i = 1; i < recip_spec.size(); i++) {
            long double raw = recip_num / (long double)i;
            unsigned long long enc =
                (unsigned long long)std::llround((double)raw);
            recip_spec[i] = ((uint64_t)enc) & recip_mask;
        }

        FixArray recip = fpmath[0]->fix->LUT(recip_spec, dn_idx,
                                             /*signed_=*/true,
                                             recip_ell, s, lut_bits);
        debug_reveal_stats(dn_idx, "softmax recip LUT denominator index", 0, 16);
        debug_reveal_stats(recip, "softmax recip LUT reciprocal", 0, 16);

        FixArray recip_rep(party, div_nm.size, recip.signed_,
                           recip.ell, recip.s);
        for (int i = 0; i < total_vecs; i++) {
            for (int j = 0; j < vec_len; j++) {
                recip_rep.data[i * vec_len + j] = recip.data[i];
            }
        }
        FixArray lut_nm = e_div_flat;
        lut_nm.signed_ = true;
        if (lut_nm.ell > recip_ell) {
            lut_nm = fpmath[0]->fix->reduce(lut_nm, recip_ell);
        } else if (lut_nm.ell < recip_ell) {
            lut_nm = fpmath[0]->fix->extend(lut_nm, recip_ell, nullptr);
        }
        lut_nm.signed_ = true;
        recip_rep.signed_ = true;
        bool use_he_recip_mul =
            blb_env_int("BLB_SOFTMAX_RECIP_USE_HE_MUL", 0) != 0;
        if (use_he_recip_mul) {
            ret_flat = element_wise_mul(lut_nm, recip_rep);
        } else {
            const int mul_operand_ell = std::min(30, div_ell);
            if (lut_nm.ell < mul_operand_ell) {
                lut_nm = fpmath[0]->fix->extend(lut_nm, mul_operand_ell,
                                                nullptr);
            }
            if (recip_rep.ell < mul_operand_ell) {
                recip_rep = fpmath[0]->fix->extend(recip_rep, mul_operand_ell,
                                                   nullptr);
            }
            lut_nm.signed_ = true;
            recip_rep.signed_ = true;
            int mul_ell = std::min(63, lut_nm.ell + recip_rep.ell);
            FixArray recip_prod = fpmath[0]->fix->mul(lut_nm, recip_rep,
                                                      mul_ell,
                                                      nullptr, nullptr);
            debug_reveal_stats(recip_prod, "softmax recip LUT product raw", 0,
                               16);
            ret_flat = fpmath[0]->fix->truncate_reduce(recip_prod, s);
        }
    } else if (use_div_batch) {
        ret_flat = fpmath[0]->fix->div_batch(div_nm, div_dn, vec_len,
                                             div_ell, div_nm.s);
    } else {
        FixArray sum_e_x_replicated(party, div_nm.size, div_dn.signed_,
                                    div_dn.ell, div_dn.s);
        for (int i = 0; i < total_vecs; i++) {
            for (int j = 0; j < vec_len; j++) {
                sum_e_x_replicated.data[i * vec_len + j] = div_dn.data[i];
            }
        }
        if (use_normalized_div) {
            int norm_shift = 4;
            if (const char* env = std::getenv("BLB_SOFTMAX_DIV_NORM_SHIFT")) {
                if (env[0]) {
                    try { norm_shift = std::stoi(env); } catch (...) {}
                }
            }
            norm_shift = std::max(0, std::min(norm_shift, s));
            FixArray nm_norm = div_nm;
            FixArray dn_norm = sum_e_x_replicated;
            if (norm_shift > 0) {
                nm_norm = fpmath[0]->fix->right_shift(nm_norm, norm_shift);
                dn_norm = fpmath[0]->fix->right_shift(dn_norm, norm_shift);
                nm_norm.s = div_nm.s;
                dn_norm.s = sum_e_x_replicated.s;
            }
            dn_norm.signed_ = false;
            debug_reveal_stats(dn_norm, "softmax normalized sum exp", 0, 16);
            ret_flat = fpmath[0]->fix->div(nm_norm, dn_norm,
                                           div_ell, div_nm.s,
                                           /*normalized_dn=*/true);
        } else {
            ret_flat = fpmath[0]->fix->div(div_nm, sum_e_x_replicated,
                                           div_ell, div_nm.s);
        }
    }
    cout << (use_local_div ? "local_div" :
             (use_he_div ? "div_batch_he" :
              (use_recip_lut ? "fix->recip_lut" :
               (use_div_batch ? "fix->div_batch" : "fix->div_replicated"))))
         << " time:" << ((high_resolution_clock::now() - start)).count()/1e+9 << endl;
    blb_block3_mark(use_he_div ? "he_assisted_division"
                               : "mpc_reciprocal_and_division");
    if (!use_he_div && ret_flat.s < s) {
        ret_flat = fpmath[0]->fix->scale_up(ret_flat, ell, s);
    }
    debug_reveal_stats(ret_flat, "softmax ret_flat before extend", 0, 16);
    start = high_resolution_clock::now();

    cout << "ret_flat.size:" << ret_flat.size << endl;
    // ret_flat is unsigned (LUT-based reciprocal output), so MSB is
    // implicitly 0 and extend can synthesize the wrap bit itself; passing
    // a stale ``all_0`` array sized to total_vecs (instead of ret_flat.size
    // = total_vecs * vec_len) was a latent OOB in the original code.
    if (ret_flat.ell > ell) {
        ret_flat = fpmath[0]->fix->reduce(ret_flat, ell);
    } else if (ret_flat.ell < ell) {
        ret_flat = fpmath[0]->fix->extend(ret_flat, ell, /*msb_x=*/nullptr);
    }

    vector<FixArray> ret(total_vecs);
    for (int i = 0; i < total_vecs; i++) {
        ret[i] = FixArray(party, vec_len, signed_, ell, s);
        memcpy(ret[i].data, ret_flat.data + i * vec_len, vec_len * sizeof(uint64_t));
    }
    this->other_nonlinear_la += ((high_resolution_clock::now() - start)).count()/1e+9;
    blb_block3_mark("mpc_output_reshape");
    return ret;
}

FixArray Bert_ckks::softmax_he(FixArray input) {
    auto blb_block3_outer_total_start = high_resolution_clock::now();
    auto blb_block3_outer_phase_start = blb_block3_outer_total_start;
    auto blb_block3_outer_mark = [&](const std::string &phase) {
        auto now = high_resolution_clock::now();
        cout << "[BLB BLOCK3 TIMER] party=" << party
             << " phase=outer_" << phase
             << " seconds=" << ((now - blb_block3_outer_phase_start).count() / 1e+9)
             << " total=" << ((now - blb_block3_outer_total_start).count() / 1e+9)
             << endl;
        blb_block3_outer_phase_start = now;
    };
    FPMath *fpmath = nonlinear.fpmath[0];
    FCMetadata data = linear.data_lin1_0;
    int softmax_dim = data.image_size;
    int qk_size = PACKING_NUM*softmax_dim*softmax_dim;
    int softmax_output_size = PACKING_NUM*softmax_dim*softmax_dim;
    uint64_t* softmax_input_row = new uint64_t[qk_size];
    cout << "qk_size:" << qk_size << endl;
    cout << "OK" << endl;
    auto start = high_resolution_clock::now();
    linear.plain_cross_packing_postprocess(
        input.data, 
        softmax_input_row,
        // we need row packing
        false,
        data);
    cout << "softmax packing time:" << ((high_resolution_clock::now() - start)).count()/1e+9 << endl;
    blb_block3_outer_mark("mpc_repack_qk_scores_row_layout");
    int ell = input.ell;
    int s = input.s;
    cout << "OK2" << endl;
    FixArray softmax_input(party, qk_size, input.signed_, ell, s);
    memcpy(softmax_input.data, softmax_input_row, qk_size * sizeof(uint64_t));
    BoolArray softmax_valid_mask;
    bool have_softmax_valid_mask = false;

    bool scale_qk = false;
    if (const char* env = std::getenv("BLB_SOFTMAX_SCALE_QK")) {
        scale_qk = !(env[0] == '0');
    }
    if (scale_qk) {
        // Optional HF-style QK^T/sqrt(head_dim) scaling.  The BOLT
        // quantized-weight path encodes the intended attention scale in
        // its qkv/qk scale schedule, so this is off by default.
        softmax_input = fpmath->fix->right_shift(softmax_input, 3);
        softmax_input.s = s;
        cout << "softmax applied QK/sqrt(d_k) via >>3, keep s=" << s << endl;
    }

    bool have_mask = has_softmax_mask &&
                     ((int)softmax_mask_share.size() == softmax_dim);
    if (have_mask) {
        std::vector<uint8_t> valid_bits(qk_size, 0);
        for (int h = 0; h < PACKING_NUM; h++) {
            for (int row = 0; row < softmax_dim; row++) {
                for (int col = 0; col < softmax_dim; col++) {
                    int idx = h * softmax_dim * softmax_dim +
                              row * softmax_dim + col;
                    if (party == sci::BOB && softmax_mask_share[col] == 0) {
                        valid_bits[idx] = 1;
                    }
                }
            }
        }
        softmax_valid_mask =
            fpmath->fix->bool_op->input(sci::BOB, qk_size, valid_bits.data());
        have_softmax_valid_mask = true;
    }

    bool add_mask = have_mask;
    if (const char* env = std::getenv("BLB_SOFTMAX_ADD_MASK")) {
        add_mask = add_mask && !(env[0] == '0');
    }
    if (add_mask) {
        int mask_input_scale = 0;
        if (const char* env = std::getenv("BLB_SOFTMAX_MASK_SCALE")) {
            if (env[0]) {
                try { mask_input_scale = std::stoi(env); } catch (...) {}
            }
        }
        const int up = (s > mask_input_scale) ? (s - mask_input_scale) : 0;
        const uint64_t mask_ell = (ell >= 64) ? ~0ULL : ((1ULL << ell) - 1ULL);
        const bool full_mask_fits = (ell >= s + 15);
        int compact_floor_log2 = 6;
        if (const char* env = std::getenv("BLB_SOFTMAX_COMPACT_MASK_FLOOR_LOG2")) {
            if (env[0]) {
                try { compact_floor_log2 = std::stoi(env); } catch (...) {}
            }
        }
        compact_floor_log2 = std::max(1, std::min(compact_floor_log2, 20));
        const int compact_floor_shift = compact_floor_log2 + s;
        const int64_t compact_floor_scaled =
            (compact_floor_shift < 62)
                ? -((int64_t)1 << compact_floor_shift)
                : std::numeric_limits<int64_t>::min();
        const uint64_t compact_floor_raw =
            ((uint64_t)compact_floor_scaled) & mask_ell;
        FixArray mask_flat(party, qk_size, true, ell, s);
        for (int h = 0; h < PACKING_NUM; h++) {
            for (int row = 0; row < softmax_dim; row++) {
                for (int col = 0; col < softmax_dim; col++) {
                    uint64_t mv = 0;
                    if (softmax_mask_share[col] != 0) {
                        if (full_mask_fits) {
                            mv = softmax_mask_share[col];
                            if (up > 0) mv <<= up;
                        } else {
                            mv = compact_floor_raw;
                        }
                    }
                    int idx = h * softmax_dim * softmax_dim +
                              row * softmax_dim + col;
                    mask_flat.data[idx] = mv & mask_ell;
                }
            }
        }
        softmax_input = fpmath->fix->add(softmax_input, mask_flat);
        cout << "softmax added attention mask at scale 2^" << s
             << (full_mask_fits ? " (full mask)" : " (compact -2^")
             << (full_mask_fits ? "" : std::to_string(compact_floor_log2))
             << (full_mask_fits ? "" : " floor)")
             << endl;
    }
    blb_block3_outer_mark("mpc_scale_and_attention_mask");
    debug_reveal_stats(softmax_input, "softmax INPUT row scores", 0, 16);
    if (const char* env = std::getenv("BLB_SOFTMAX_ORACLE")) {
        if (env[0] && env[0] != '0') {
            cout << "[DBG] BLB_SOFTMAX_ORACLE=1; using plaintext softmax"
                 << " for downstream correctness isolation" << endl;
            const uint64_t mask_ell = (ell >= 64) ? ~0ULL : ((1ULL << ell) - 1ULL);
            const uint64_t sign_bit = 1ULL << (ell - 1);
            const double scale_f = std::ldexp(1.0, s);
            sci::IOPack* iopack = nonlinear.iopackArr[0];
            FixArray oracle(party, softmax_output_size, true, ell, s);
            if (party == sci::ALICE) {
                iopack->io->send_data(softmax_input.data,
                                      softmax_input.size * sizeof(uint64_t));
                memset(oracle.data, 0, softmax_output_size * sizeof(uint64_t));
            } else {
                std::vector<uint64_t> alice_share(softmax_input.size, 0ULL);
                iopack->io->recv_data(alice_share.data(),
                                      softmax_input.size * sizeof(uint64_t));
                std::vector<double> scores(softmax_dim);
                for (int h = 0; h < PACKING_NUM; h++) {
                    for (int row = 0; row < softmax_dim; row++) {
                        int base = h * softmax_dim * softmax_dim
                                 + row * softmax_dim;
                        double row_max = -std::numeric_limits<double>::infinity();
                        for (int col = 0; col < softmax_dim; col++) {
                            uint64_t combined =
                                (softmax_input.data[base + col] +
                                 alice_share[base + col]) & mask_ell;
                            int64_t signed_v = (combined & sign_bit)
                                ? (int64_t)(combined | (~mask_ell))
                                : (int64_t)combined;
                            scores[col] = (double)signed_v / scale_f;
                            row_max = std::max(row_max, scores[col]);
                        }
                        double denom = 0.0;
                        for (int col = 0; col < softmax_dim; col++) {
                            scores[col] = std::exp(scores[col] - row_max);
                            denom += scores[col];
                        }
                        for (int col = 0; col < softmax_dim; col++) {
                            double prob = denom > 0.0 ? scores[col] / denom : 0.0;
                            int64_t enc = (int64_t)std::llround(prob * scale_f);
                            oracle.data[base + col] = ((uint64_t)enc) & mask_ell;
                        }
                    }
                }
            }
            debug_reveal_stats(oracle, "softmax ORACLE output", 0, 16);
            delete[] softmax_input_row;
            return oracle;
        }
    }
    // may be need a truncation
    uint64_t* softmax_output_row = new uint64_t[softmax_output_size];
    int num_ops = PACKING_NUM*softmax_dim;
    int array_size = softmax_dim;
    // Softmax
    // vector<FixArray> input_array;
    // for(int i = 0; i < num_ops; i++){
    //     input_array.push_back(fpmath->fix->input(party, array_size, input.data[i*array_size], true, ell, s));
    // }

    vector<FixArray> output_array;
    cout << "begin softmax_fix_he" << endl;
    bool use_nl_scale_softmax = false;
    if (const char* env = std::getenv("BLB_SOFTMAX_USE_NL_SCALE")) {
        use_nl_scale_softmax = env[0] && env[0] != '0';
    }
    if (use_nl_scale_softmax) {
        FixArray softmax_nl = softmax_input;
        if (s > NL_SCALE) {
            softmax_nl = fpmath->fix->right_shift(softmax_nl, s - NL_SCALE);
            softmax_nl.s = NL_SCALE;
        }
        bool reduce_nl_ell = false;
        if (const char* env = std::getenv("BLB_SOFTMAX_REDUCE_NL_ELL")) {
            reduce_nl_ell = env[0] && env[0] != '0';
        }
        if (reduce_nl_ell && softmax_nl.ell > NL_ELL) {
            softmax_nl = fpmath->fix->reduce(softmax_nl, NL_ELL);
        }
        vector<FixArray> rows(num_ops);
        for(int i = 0; i < num_ops; i++){
            rows[i] = FixArray(party, array_size, true,
                               softmax_nl.ell, softmax_nl.s);
            memcpy(rows[i].data, softmax_nl.data + i*array_size,
                   array_size * sizeof(uint64_t));
        }
        FixArray l_short;
        tie(output_array, l_short) = fpmath->softmax_fix(rows);
        FixArray flat_nl = concat(output_array);
        if (NL_SCALE < s) {
            flat_nl = fpmath->fix->scale_up(flat_nl, ell, s);
        } else if (flat_nl.ell < ell) {
            flat_nl = fpmath->fix->extend(flat_nl, ell);
        }
        output_array.resize(num_ops);
        for(int i = 0; i < num_ops; i++){
            output_array[i] = FixArray(party, array_size, true, ell, s);
            memcpy(output_array[i].data, flat_nl.data + i*array_size,
                   array_size * sizeof(uint64_t));
        }
    } else {
        output_array = softmax_fix_he(
            party, softmax_input, this->nonlinear.fpmath,
            have_softmax_valid_mask ? &softmax_valid_mask : nullptr);
    }
    blb_block3_outer_mark("hybrid_softmax_core");
    for(int i = 0; i < num_ops; i++){
        memcpy(&softmax_output_row[i*array_size], output_array[i].data, array_size * sizeof(uint64_t));
    }
    cout << "OK3" << endl;
    FixArray result(party, softmax_output_size, true, ell, s);
    memcpy(result.data, softmax_output_row,
           softmax_output_size * sizeof(uint64_t));
    result = blb_align_fixarray(fpmath, result,
                                blb_block34_ell(), blb_block34_scale(),
                                "Block3->4 softmax output");
    blb_block3_outer_mark("mpc_output_flatten_and_align_to_block4");
    delete[] softmax_input_row;
    delete[] softmax_output_row;
    return result;
}


FixArray Bert_ckks::softmax_ot(FixArray input) {
    FPMath *fpmath = nonlinear.fpmath[0];
    FCMetadata data = linear.data_lin1_0;
    int softmax_dim = data.image_size;
    int qk_size = PACKING_NUM*softmax_dim*softmax_dim;
    int softmax_output_size = PACKING_NUM*softmax_dim*softmax_dim;
    uint64_t* softmax_input_row = new uint64_t[qk_size];
    cout << "OK" << endl;
    linear.plain_cross_packing_postprocess(
        input.data, 
        softmax_input_row,
        // we need row packing
        false,
        data);
    cout << "OK2" << endl;
    // may be need a truncation
    uint64_t* softmax_output_row = new uint64_t[softmax_output_size];
    uint64_t* softmax_l_row = new uint64_t[softmax_output_size];
    // Softmax
    nonlinear.softmax(
        1,
        softmax_input_row,
        softmax_output_row,
        softmax_l_row,
        PACKING_NUM*softmax_dim,
        softmax_dim,
        NL_ELL,
        NL_SCALE);
    cout << "OK3" << endl;
    FixArray result = fpmath->fix->input(party, softmax_output_size, softmax_output_row, true, 40, 20);
    return result;
}

Ciphertext inner_rot(Ciphertext x, HE_CKKS* he,int i){
    Ciphertext tmp1,tmp2,result;
    vector<double> mask_1(he->num_slots,1),mask_2(he->num_slots,1);
    Plaintext mask_1_pt,mask_2_pt;
    he->encoder->encode(mask_1, x.parms_id(), pow(2,he->he_scale), mask_1_pt);
    he->encoder->encode(mask_2, x.parms_id(), pow(2,he->he_scale), mask_2_pt);
    he->evaluator->multiply_plain(x, mask_1_pt, tmp1);
    he->evaluator->multiply_plain(x, mask_2_pt, tmp2);
    he->evaluator->rotate_vector_inplace(tmp1, i,*(he->gal_keys));
    he->evaluator->rotate_vector_inplace(tmp2, -i,*(he->gal_keys));
    he->evaluator->add(tmp1,tmp2,result);
    return result;
}

//只测bert-large+GPT2
vector<Ciphertext> Bert_ckks::ct_ct_mul_blb(vector<Ciphertext> x,vector<Ciphertext> y, HE_CKKS* he){
    auto data = this->linear.data_lin1_0;
    //bert-large
    // int num_x=8,num_y=8,num_res=16;
    // int rot1 = 6*8,rot2=22*8,rot3=128;
    // int mul1 = 16*8,mul2=128*8,mul3=128;
    //GPT2
    int num_x=6,num_y=6,num_res=12;
    int rot1 = 44,rot2=84,rot3=128;
    int mul1 = 16*4+32*2,mul2=64*6,mul3=128;
    vector<Ciphertext> HE_result(
        num_res
    );
    vector<double> mask_1(he->num_slots,1);
    Plaintext mask_1_pt,mask_2_pt;
    he->encoder->encode(mask_1, x[0].parms_id(), pow(2,he->he_scale), mask_1_pt);
    // step 1
    #pragma omp parallel for num_threads(rot1/2)
    for(int i=0;i<rot1;i++){
        auto tmp = inner_rot(x[0],he,i%6);
    }
    #pragma omp parallel for
    for(int i=0;i<mul1-rot1;i++){
        Ciphertext tmp;
        he->evaluator->multiply_plain(x[0], mask_1_pt, tmp);
        he->evaluator->multiply_plain(x[0], mask_1_pt, tmp);
    }
    for(int i=0;i<y.size();i++){
        y[i].scale() = pow(2,he->he_scale+he->he_scale);
    }
    cout << "step1 ok" << endl;
    // step 2
    #pragma omp parallel for num_threads(rot2/4)
    for(int i=0;i<rot2;i++){
        auto tmp = inner_rot(y[0],he,i%22);
    }
    #pragma omp parallel for num_threads(64)
    for(int i=0;i<mul2-y.size();i++){
        Ciphertext tmp;
        he->evaluator->multiply(y[0], x[0], tmp);
    }

    #pragma omp parallel for num_threads(2)
    for(int i=0;i<y.size();i++){
        y[i].scale() = pow(2,he->he_scale+he->he_scale+he->he_scale);
        x[i].scale() = pow(2,he->he_scale+he->he_scale);
        he->evaluator->rescale_to_next_inplace(y[i]);
        he->evaluator->rescale_to_next_inplace(x[i]);
        he->evaluator->multiply(x[i], y[i], HE_result[i]);
        HE_result[i+y.size()] = HE_result[i];
        he->evaluator->relinearize_inplace(HE_result[i], *he->relin_keys);
        he->evaluator->relinearize_inplace(HE_result[i+y.size()], *he->relin_keys);
        he->evaluator->rescale_to_next_inplace(HE_result[i]);
        he->evaluator->rescale_to_next_inplace(HE_result[i+y.size()]);
    }
    cout << "step2 ok" << endl;
    // step3
    #pragma omp parallel for num_threads(64)
    for(int i=0;i<rot3;i++){
        auto tmp = inner_rot(HE_result[0],he,i%120);
    }
    #pragma omp parallel for num_threads(2)
    for(int i =0;i<HE_result.size();i++){
        HE_result[i].scale() = HE_result[i].scale() * pow(2,he->he_scale);
        he->evaluator->rescale_to_next_inplace(HE_result[i]);
    }
    cout << "step3 ok" << endl;
    return HE_result;
}

vector<Ciphertext> Bert_ckks::ct_ct_mul_powerformer(vector<Ciphertext> x,vector<Ciphertext> y, HE_CKKS* he){
    auto data = this->linear.data_lin1_0;
    //bert-large
    int num_x=8,num_y=8,num_res=16;
    int rot1 = 856/2,rot2=4872/2,rot3=128/2;
    int mul1 = 16*8,mul2=128*8,mul3=128;
    //GPT2
    // int num_x=6,num_y=6,num_res=12;
    // int rot1 = 152,rot2=872,rot3=128;
    // int mul1 = 16*4+32*2,mul2=64*6,mul3=128;
    vector<Ciphertext> HE_result(
        num_res
    );
    vector<double> mask_1(he->num_slots,1);
    Plaintext mask_1_pt,mask_2_pt;
    he->encoder->encode(mask_1, x[0].parms_id(), pow(2,he->he_scale), mask_1_pt);
    // step 1
    #pragma omp parallel for num_threads(rot1/2)
    for(int i=0;i<rot1;i++){
        auto tmp = inner_rot(x[0],he,i%6);
    }
    #pragma omp parallel for
    for(int i=0;i<mul1-rot1;i++){
        Ciphertext tmp;
        he->evaluator->multiply_plain(x[0], mask_1_pt, tmp);
        he->evaluator->multiply_plain(x[0], mask_1_pt, tmp);
    }
    for(int i=0;i<y.size();i++){
        y[i].scale() = pow(2,he->he_scale+he->he_scale);
    }
    cout << "step1 ok" << endl;
    // step 2
    #pragma omp parallel for num_threads(64)
    for(int i=0;i<rot2;i++){
        auto tmp = inner_rot(y[0],he,i%22);
    }
    // #pragma omp parallel for num_threads(64)
    // for(int i=0;i<mul2-y.size();i++){
    //     Ciphertext tmp;
    //     he->evaluator->multiply(y[0], x[0], tmp);
    // }

    #pragma omp parallel for num_threads(2)
    for(int i=0;i<y.size();i++){
        y[i].scale() = pow(2,he->he_scale+he->he_scale+he->he_scale);
        x[i].scale() = pow(2,he->he_scale+he->he_scale);
        he->evaluator->rescale_to_next_inplace(y[i]);
        he->evaluator->rescale_to_next_inplace(x[i]);
        he->evaluator->multiply(x[i], y[i], HE_result[i]);
        HE_result[i+y.size()] = HE_result[i];
        he->evaluator->relinearize_inplace(HE_result[i], *he->relin_keys);
        he->evaluator->relinearize_inplace(HE_result[i+y.size()], *he->relin_keys);
        he->evaluator->rescale_to_next_inplace(HE_result[i]);
        he->evaluator->rescale_to_next_inplace(HE_result[i+y.size()]);
    }
    cout << "step2 ok" << endl;
    // step3
    #pragma omp parallel for num_threads(64)
    for(int i=0;i<rot3;i++){
        auto tmp = inner_rot(HE_result[0],he,i%120);
    }
    #pragma omp parallel for num_threads(2)
    for(int i =0;i<HE_result.size();i++){
        HE_result[i].scale() = HE_result[i].scale() * pow(2,he->he_scale);
        he->evaluator->rescale_to_next_inplace(HE_result[i]);
    }
    cout << "step3 ok" << endl;
    return HE_result;
}

// =====================================================================
// Phase 4d driver: per-block helper + multi-layer end-to-end loop.
// =====================================================================
//
// transformer_block_one mirrors the sequence in transformer_block_test
// (steps 1..8 of the BLB CKKS pipeline) but parameterised by layer_id
// and the LN gamma / beta that the LN preceding QKV (i.e., the LN
// **between** the previous block's residual and this block's QKV)
// should apply. For layer 0 we synthesise an "identity LN"
// (gamma=1, beta=0, sigma_var=1) inside ``run_inference_loop`` so the
// fused LN x Linear_1 reduces to ``Linear_1(h_0)``.
//
// run_inference_loop loads input + mask via the existing read_data /
// read_bias helpers, builds the synthetic initial state, iterates the
// transformer blocks (controlled by ATTENTION_LAYERS, optionally
// truncated by env var BLB_CKKS_NUM_LAYERS), and reports per-block
// timing. Pooler / classifier / argmax are still TODO (Phase 4d step
// E); we instead print a fingerprint of the post-loop FixArray state
// so we can tell the loop ran end-to-end without crashing.

namespace {
bool blb_debug_tag_matches(const std::string& tag, const char* filter) {
    if (!filter || !filter[0]) return false;
    const char* p = filter;
    while (*p) {
        while (*p == ',' || *p == ';' || *p == '|') p++;
        const char* start = p;
        while (*p && *p != ',' && *p != ';' && *p != '|') p++;
        const char* end = p;
        while (start < end && (*start == ' ' || *start == '\t')) start++;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) end--;
        if (end > start) {
            std::string needle(start, end);
            if (tag.find(needle) != std::string::npos) return true;
        }
    }
    return false;
}
}

void Bert_ckks::debug_reveal_stats(const FixArray& arr, const std::string& tag,
                                   int offset, int count) {
    bool dbg_all = false;
    if (const char* env = std::getenv("BLB_CKKS_DEBUG_DUMP")) {
        if (env[0] && env[0] != '0') dbg_all = true;
    }
    const char* reveal_filter = std::getenv("BLB_CKKS_REVEAL_ONLY_TAG");
    const bool selective_reveal = reveal_filter && reveal_filter[0];
    const bool reveal_match = selective_reveal &&
        blb_debug_tag_matches(tag, reveal_filter);
    if (selective_reveal) {
        if (!reveal_match) return;
    } else if (!dbg_all) {
        return;
    }
    const char* layer_filter = std::getenv("BLB_CKKS_DEBUG_DUMP_LAYERS");
    if (!layer_filter || !layer_filter[0]) {
        layer_filter = std::getenv("BLB_REVEAL_FFN2_LAYERS");
    }
    if (layer_filter && layer_filter[0] && tag.size() > 1 && tag[0] == 'L') {
        int layer = 0;
        int pos = 1;
        bool have_layer = false;
        while (pos < (int)tag.size() && tag[pos] >= '0' && tag[pos] <= '9') {
            have_layer = true;
            layer = layer * 10 + (tag[pos] - '0');
            pos++;
        }
        if (have_layer) {
            std::string padded = std::string(",") + layer_filter + ",";
            std::string needle = std::string(",") + std::to_string(layer) + ",";
            if (padded.find(needle) == std::string::npos) return;
        }
    }
    if (arr.size == 0) {
        if (party == sci::BOB) cout << "[DBG] " << tag << " (size=0)" << endl;
        return;
    }
    sci::IOPack* iopack = nonlinear.iopackArr[0];
    const uint64_t mask_x = (arr.ell >= 64) ? ~0ULL
                            : ((1ULL << arr.ell) - 1ULL);
    const uint64_t sign_bit = 1ULL << (arr.ell - 1);
    const double scale_f = std::ldexp(1.0, arr.s);
    if (party == sci::BOB) {
        iopack->io->send_data(arr.data, arr.size * sizeof(uint64_t));
    } else {
        std::vector<uint64_t> bob_share(arr.size, 0ULL);
        iopack->io->recv_data(bob_share.data(),
                              arr.size * sizeof(uint64_t));
        const char* dump_dir = std::getenv("BLB_CKKS_DEBUG_DUMP_DIR");
        const char* dump_filter = std::getenv("BLB_CKKS_DEBUG_DUMP_TAG");
        bool dump_full = dump_dir && dump_dir[0];
        if (dump_full && dump_filter && dump_filter[0]) {
            dump_full = blb_debug_tag_matches(tag, dump_filter);
        }
        std::vector<double> revealed;
        if (dump_full) revealed.resize(arr.size);
        double abs_max = 0.0;
        double sum = 0.0;
        double min_v = std::numeric_limits<double>::infinity();
        double max_v = -std::numeric_limits<double>::infinity();
        int abs_max_idx = -1;
        for (int i = 0; i < arr.size; i++) {
            uint64_t combined = (arr.data[i] + bob_share[i]) & mask_x;
            int64_t signed_v = (combined & sign_bit)
                ? (int64_t)(combined | (~mask_x))
                : (int64_t)combined;
            double v = (double)signed_v / scale_f;
            if (dump_full) revealed[i] = v;
            if (std::abs(v) > abs_max) {
                abs_max = std::abs(v);
                abs_max_idx = i;
            }
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
            sum += v;
        }
        double mean = sum / std::max(1, arr.size);
        cout << "[DBG] " << tag
             << " (size=" << arr.size << ", ell=" << arr.ell
             << ", s=" << arr.s << ") abs-max=" << abs_max
             << " abs-max-idx=" << abs_max_idx
             << " mean=" << mean
             << " min=" << min_v
             << " max=" << max_v;
        if (count > 0) {
            int n = std::min<int>(count, arr.size - offset);
            cout << " [" << offset << ":" << (offset + n) << "]=";
            for (int i = 0; i < n; i++) {
                int idx = offset + i;
                uint64_t combined = (arr.data[idx] + bob_share[idx]) & mask_x;
                int64_t signed_v = (combined & sign_bit)
                    ? (int64_t)(combined | (~mask_x))
                    : (int64_t)combined;
                cout << (i ? "," : "") << ((double)signed_v / scale_f);
            }
        }
        cout << endl;
        if (dump_full) {
            std::string safe = tag;
            for (char &c : safe) {
                bool ok = (c >= 'a' && c <= 'z') ||
                          (c >= 'A' && c <= 'Z') ||
                          (c >= '0' && c <= '9');
                if (!ok) c = '_';
            }
            std::string path = std::string(dump_dir) + "/" + safe + ".txt";
            std::ofstream out(path, std::ios::trunc);
            out.precision(17);
            out << "# tag=" << tag << " size=" << arr.size
                << " ell=" << arr.ell << " s=" << arr.s << "\n";
            for (double v : revealed) out << v << "\n";
            out.close();
            cout << "[DBG] dumped " << tag << " to " << path << endl;
        }
    }
}

std::map<char*,FixArray> Bert_ckks::transformer_block_one(
    int layer_id,
    std::map<char*,FixArray> input,
    const std::vector<uint64_t>* prev_ln_gamma,
    const std::vector<uint64_t>* prev_ln_beta) {
    using namespace std::chrono;
    auto t_block_start = high_resolution_clock::now();
    cout << "===== Bert_ckks layer " << layer_id << " : begin =====" << endl;

    debug_reveal_stats(blb_map_get(input, k_x_flat_avg),
                       "L" + std::to_string(layer_id) + " step0 INPUT x_flat_avg");
    debug_reveal_stats(blb_map_get(input, k_sigma_flat),
                       "L" + std::to_string(layer_id) + " step0 INPUT sigma_flat", 0, 4);

    // Layer 0's "pre-attention LN" is a no-op (HF embedding LN already
    // normalised h_0). ``run_inference_loop`` initialises the bridge
    // state with sigma_flat = 1 *as the already-computed sigma_inv*,
    // so we skip the (numerically-degenerate at 2^s) sqrt protocol on
    // that path. Layers 1..L-1 take the real LN_2 sigma^2 produced by
    // the previous block's ``linear4_add_layernorm_part1`` and need
    // sqrt.
    auto t_step = high_resolution_clock::now();
    bool skip_sqrt_pre = (layer_id == 0);
    bool pre_ln_feature_major = (layer_id > 0);
    int pre_ln_feature_slot_count =
        (pre_ln_feature_major && linear.he4 != nullptr)
            ? (int)linear.he4->num_slots : 0;
    auto state1 = layer_norm_nonlinear(input, prev_ln_gamma, prev_ln_beta,
                                       skip_sqrt_pre,
                                       pre_ln_feature_major,
                                       pre_ln_feature_slot_count);
    cout << "[layer " << layer_id << "] step1 LN nonlinear (pre-QKV) "
         << ((high_resolution_clock::now() - t_step)).count()/1e+9 << "s" << endl;
    if (blb_map_has(state1, k_x_flat_avg))
        debug_reveal_stats(blb_map_get(state1, k_x_flat_avg),
                           "L" + std::to_string(layer_id) + " step1 OUT x_flat_avg");
    if (blb_map_has(state1, k_sigma_flat))
        debug_reveal_stats(blb_map_get(state1, k_sigma_flat),
                           "L" + std::to_string(layer_id) + " step1 OUT sigma_inv (or sigma)", 0, 4);
    if (const char* env_stop = std::getenv("BLB_STOP_AFTER_STEP1")) {
        if (env_stop[0] && env_stop[0] != '0') {
            int target_layer = blb_env_int("BLB_STOP_AFTER_LAYER", layer_id);
            if (target_layer == layer_id) {
                cout << "[DBG] BLB_STOP_AFTER_STEP1=1; exiting after layer "
                     << layer_id << " Block1/step1" << endl;
                std::exit(0);
            }
        }
    }

    t_step = high_resolution_clock::now();
    auto qkv = layer_norm_part2_attention(state1, layer_id);
    cout << "[layer " << layer_id << "] step2 LN_part2 + linear_1 (QKV) "
         << ((high_resolution_clock::now() - t_step)).count()/1e+9 << "s" << endl;
    {
        // qkv is vector<vector<HE_CKKS::scalar_t>>; flatten the first row
        // (Q[0]) into a temporary FixArray and reveal it. This lets us
        // see the magnitude of Q after LN_part2 + linear_1.
        if (!qkv.empty()) {
            int qkv_row = (int)qkv[0].size();
            FixArray q0(party, qkv_row, true,
                        blb_block23_ell(), blb_block23_scale());
            for (int j = 0; j < qkv_row; j++) q0.data[j] = qkv[0][j];
            debug_reveal_stats(q0, "L" + std::to_string(layer_id)
                                       + " step2 OUT qkv[0] (Q row 0)");
        }
    }

    // Pack QK^T into a flat FixArray of shape [PACKING_NUM, INPUT_DIM,
    // INPUT_DIM] (= 12 * 128 * 128 = 196608) and run softmax_he. Layout
    // matches transformer_block_test exactly.
    t_step = high_resolution_clock::now();
    int qk_bitwidth = blb_block23_ell();
    int qk_s = blb_block23_scale();
    int block4_bitwidth = blb_block34_ell();
    int block4_s = blb_block34_scale();
    FPMath* fpmath = nonlinear.fpmath[0];
    FixArray qk = fpmath->fix->input(party, INPUT_DIM*INPUT_DIM*PACKING_NUM,
                                     1, true, qk_bitwidth, qk_s);
    int row_len = (int)qkv[0].size();
    for (int i = 0; i < qk.size; i++) {
        qk.data[i] = qkv[i / row_len][i % row_len];
    }
    FixArray v = fpmath->fix->input(party, INPUT_DIM*COMMON_DIM,
                                    uint64_t(0), true,
                                    block4_bitwidth, block4_s);
    bool have_v = ((long long)qkv.size() * row_len
                   >= (long long)qk.size + v.size);
    if (have_v) {
        for (int i = 0; i < v.size; i++) {
            int flat = qk.size + i;
            v.data[i] = qkv[flat / row_len][flat % row_len];
        }
        debug_reveal_stats(v, "L" + std::to_string(layer_id)
                              + " step2 OUT packed V");
    } else {
        cout << "[layer " << layer_id << "] step2 WARNING: qkv output has "
             << ((long long)qkv.size() * row_len)
             << " slots, cannot extract V after QK slots=" << qk.size
             << "; step4 will use legacy V path" << endl;
    }
    int residual_bitwidth = block4_bitwidth;
    int residual_s = block4_s;
    const bool block4_real_residual =
        blb_env_int("BLB_BLOCK4_REAL_RESIDUAL", 1) != 0;
    const bool block4_mpc_residual =
        block4_real_residual &&
        blb_env_int("BLB_BLOCK4_RESIDUAL_MPC", 0) != 0;
    const bool keep_residual_decode =
        block4_real_residual && !block4_mpc_residual &&
        blb_env_int("BLB_BLOCK2_RESIDUAL_KEEP_DECODE", 1) != 0;
    if (keep_residual_decode) {
        residual_bitwidth = blb_env_int(
            "BLB_BLOCK2_RESIDUAL_DECODE_ELL",
            std::max(blb_env_int("BLB_BLOCK2_DECODE_ELL", 40), 58));
        residual_s = blb_env_int(
            "BLB_BLOCK2_RESIDUAL_DECODE_SCALE",
            blb_env_int("BLB_BLOCK2_DECODE_SCALE", 20));
        cout << "[BLB residual] interpreting Block2 HE residual handoff at "
             << "(ell=" << residual_bitwidth << ", s=" << residual_s
             << ") for Block4 MPC->CKKS; V remains (ell="
             << block4_bitwidth << ", s=" << block4_s << ")" << endl;
    }
    FixArray residual = fpmath->fix->input(party, INPUT_DIM*COMMON_DIM,
                                           uint64_t(0), true,
                                           residual_bitwidth, residual_s);
    bool have_residual = have_v &&
        ((long long)qkv.size() * row_len
         >= (long long)qk.size + v.size + residual.size);
    if (have_residual) {
        for (int i = 0; i < residual.size; i++) {
            int flat = qk.size + v.size + i;
            residual.data[i] = qkv[flat / row_len][flat % row_len];
        }
        debug_reveal_stats(residual, "L" + std::to_string(layer_id)
                                     + " step2 OUT LNpart2 residual");
    } else {
        cout << "[layer " << layer_id << "] step2 WARNING: qkv output has "
             << ((long long)qkv.size() * row_len)
             << " slots, cannot extract residual after QK+V slots="
             << ((long long)qk.size + v.size)
             << "; step4 will use legacy simulated residual" << endl;
    }
    if (const char* env_stop = std::getenv("BLB_STOP_AFTER_STEP2")) {
        if (env_stop[0] && env_stop[0] != '0') {
            int target_layer = blb_env_int("BLB_STOP_AFTER_LAYER", layer_id);
            if (target_layer == layer_id) {
                cout << "[DBG] BLB_STOP_AFTER_STEP2=1; exiting after layer "
                     << layer_id << " Block2/step2" << endl;
                std::exit(0);
            }
        }
    }
    debug_reveal_stats(qk, "L" + std::to_string(layer_id)
                            + " step2 OUT qk pre-softmax");
    qk = softmax_he(qk);
    cout << "[layer " << layer_id << "] step3 softmax_he "
         << ((high_resolution_clock::now() - t_step)).count()/1e+9 << "s" << endl;
    debug_reveal_stats(qk, "L" + std::to_string(layer_id)
                                + " step3 OUT softmax(qk)");
    if (const char* env_stop = std::getenv("BLB_STOP_AFTER_SOFTMAX")) {
        if (env_stop[0] && env_stop[0] != '0') {
            int target_layer = blb_env_int("BLB_STOP_AFTER_LAYER", layer_id);
            if (target_layer == layer_id) {
                cout << "[DBG] BLB_STOP_AFTER_SOFTMAX=1; exiting after layer "
                     << layer_id << " step3" << endl;
                std::exit(0);
            }
        }
    }

    t_step = high_resolution_clock::now();
    auto state4 = Softmax_v_linear_layer_norm_part1(
        qk, layer_id, have_v ? &v : nullptr,
        have_residual ? &residual : nullptr);
    cout << "[layer " << layer_id << "] step4 Softmax_v + linear_out + LN1_part1 "
         << ((high_resolution_clock::now() - t_step)).count()/1e+9 << "s" << endl;
    if (blb_map_has(state4, k_x_flat_avg))
        debug_reveal_stats(blb_map_get(state4, k_x_flat_avg),
                           "L" + std::to_string(layer_id) + " step4 OUT x_flat_avg");
    if (blb_map_has(state4, k_sigma_flat))
        debug_reveal_stats(blb_map_get(state4, k_sigma_flat),
                           "L" + std::to_string(layer_id) + " step4 OUT sigma_flat", 0, 4);
    if (const char* env_stop = std::getenv("BLB_STOP_AFTER_STEP4")) {
        if (env_stop[0] && env_stop[0] != '0') {
            int target_layer = blb_env_int("BLB_STOP_AFTER_LAYER", layer_id);
            if (target_layer == layer_id) {
                cout << "[DBG] BLB_STOP_AFTER_STEP4=1; exiting after layer "
                     << layer_id << " step4" << endl;
                std::exit(0);
            }
        }
    }

    const std::vector<uint64_t>* gamma_ln1 = nullptr;
    const std::vector<uint64_t>* beta_ln1 = nullptr;
    if (party == sci::ALICE && weights_loaded) {
        gamma_ln1 = &bm.w_ln_1[layer_id];
        beta_ln1  = &bm.b_ln_1[layer_id];
    }
    t_step = high_resolution_clock::now();
    int ln1_feature_slot_count =
        (linear.he2 != nullptr) ? (int)linear.he2->num_slots : 0;
    auto state5 = layer_norm_nonlinear(state4, gamma_ln1, beta_ln1,
                                       /*skip_sqrt=*/false,
                                       /*feature_major_layout=*/true,
                                       ln1_feature_slot_count);
    cout << "[layer " << layer_id << "] step5 LN1 nonlinear "
         << ((high_resolution_clock::now() - t_step)).count()/1e+9 << "s" << endl;
    if (blb_map_has(state5, k_x_flat_avg))
        debug_reveal_stats(blb_map_get(state5, k_x_flat_avg),
                           "L" + std::to_string(layer_id) + " step5 OUT x_flat_avg");
    if (blb_map_has(state5, k_sigma_flat))
        debug_reveal_stats(blb_map_get(state5, k_sigma_flat),
                           "L" + std::to_string(layer_id) + " step5 OUT sigma_flat", 0, 8);
    if (const char* env_stop = std::getenv("BLB_STOP_AFTER_STEP5")) {
        if (env_stop[0] && env_stop[0] != '0') {
            int target_layer = blb_env_int("BLB_STOP_AFTER_LAYER", layer_id);
            if (target_layer == layer_id) {
                cout << "[DBG] BLB_STOP_AFTER_STEP5=1; exiting after layer "
                     << layer_id << " step5" << endl;
                std::exit(0);
            }
        }
    }

    t_step = high_resolution_clock::now();
    auto state6 = ln_part2_linear3_gelu_part1(state5, layer_id);
    cout << "[layer " << layer_id << "] step6 LN1_part2 + linear_3 + GeLU_part1 "
         << ((high_resolution_clock::now() - t_step)).count()/1e+9 << "s" << endl;
    {
        // state6 should contain x1, x2 (gelu inputs); reveal x1 if present.
        for (auto& kv : state6) {
            std::string name(kv.first);
            debug_reveal_stats(kv.second, "L" + std::to_string(layer_id)
                                            + " step6 OUT " + name);
        }
    }
    if (const char* env_stop = std::getenv("BLB_STOP_AFTER_STEP6")) {
        if (env_stop[0] && env_stop[0] != '0') {
            int target_layer = blb_env_int("BLB_STOP_AFTER_LAYER", layer_id);
            if (target_layer == layer_id) {
                cout << "[DBG] BLB_STOP_AFTER_STEP6=1; exiting after layer "
                     << layer_id << " step6" << endl;
                std::exit(0);
            }
        }
    }

    t_step = high_resolution_clock::now();
    auto post_gelu = gelu_nonlinear(state6);
    cout << "[layer " << layer_id << "] step7 Block5 GeLU output "
         << ((high_resolution_clock::now() - t_step)).count()/1e+9 << "s" << endl;
    debug_reveal_stats(post_gelu, "L" + std::to_string(layer_id) + " step7 OUT post_gelu");
    if (const char* env_stop = std::getenv("BLB_STOP_AFTER_STEP7")) {
        if (env_stop[0] && env_stop[0] != '0') {
            int target_layer = blb_env_int("BLB_STOP_AFTER_LAYER", layer_id);
            if (target_layer == layer_id) {
                cout << "[DBG] BLB_STOP_AFTER_STEP7=1; exiting after layer "
                     << layer_id << " step7" << endl;
                std::exit(0);
            }
        }
    }

    t_step = high_resolution_clock::now();
    const FixArray* ffn_residual =
        state6.count(k_ffn_residual) ? &state6[k_ffn_residual] : nullptr;
    auto state8 = linear4_add_layernorm_part1(post_gelu, layer_id,
                                              ffn_residual);
    cout << "[layer " << layer_id
         << "] step8 FFN2 bridge + residual + next Block1/LN_part1 "
         << ((high_resolution_clock::now() - t_step)).count()/1e+9 << "s" << endl;
    if (blb_map_has(state8, k_x_flat_avg))
        debug_reveal_stats(blb_map_get(state8, k_x_flat_avg),
                           "L" + std::to_string(layer_id) + " step8 OUT x_flat_avg");
    if (blb_map_has(state8, k_sigma_flat))
        debug_reveal_stats(blb_map_get(state8, k_sigma_flat),
                           "L" + std::to_string(layer_id) + " step8 OUT sigma_flat",
                           0, 8);
    if (const char* env_stop = std::getenv("BLB_STOP_AFTER_STEP8")) {
        if (env_stop[0] && env_stop[0] != '0') {
            int target_layer = blb_env_int("BLB_STOP_AFTER_LAYER", layer_id);
            if (target_layer == layer_id) {
                cout << "[DBG] BLB_STOP_AFTER_STEP8=1; exiting after layer "
                     << layer_id << " step8" << endl;
                std::exit(0);
            }
        }
    }

    cout << "===== Bert_ckks layer " << layer_id << " : end ("
         << ((high_resolution_clock::now() - t_block_start)).count()/1e+9
         << "s) =====" << endl;
    return state8;
}

void Bert_ckks::run_inference_loop(const std::string& input_dir, int sample_id) {
    using namespace std::chrono;
    int seq_len = INPUT_DIM;       // 128
    int hidden  = COMMON_DIM;      // 768
    int bitwidth = 40, s = 20;     // matches transformer_block_test
    uint64_t one_scaled = (uint64_t)1ULL << s;

    cout << "> Bert_ckks::run_inference_loop input_dir=" << input_dir
         << " sample_id=" << sample_id << endl;

    // BOB owns h_0 / mask; ALICE has zero-shares.
    std::vector<uint64_t> h0_flat(seq_len * hidden, 0ULL);
    std::vector<uint64_t> mask  (seq_len, 0ULL);
    if (party == sci::BOB) {
        std::string in_data = input_dir + "/inputs_" + std::to_string(sample_id) + "_data.txt";
        std::string in_mask = input_dir + "/inputs_" + std::to_string(sample_id) + "_mask.txt";
        cout << "> BOB reading " << in_data << endl;
        auto h0_2d = read_data(in_data);
        if ((int)h0_2d.size() != seq_len ||
            (h0_2d.empty() ? 0 : (int)h0_2d[0].size()) != hidden) {
            cerr << "[run_inference_loop] WARNING: " << in_data
                 << " has shape (" << h0_2d.size() << ", "
                 << (h0_2d.empty() ? 0 : h0_2d[0].size())
                 << "), expected (" << seq_len << ", " << hidden
                 << "); falling back to all-zero h_0." << endl;
            h0_2d.assign(seq_len, std::vector<uint64_t>(hidden, 0ULL));
        }
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < hidden; j++) {
                h0_flat[i*hidden + j] = h0_2d[i][j];
            }
        }
        cout << "> BOB reading " << in_mask << endl;
        mask = read_bias(in_mask, seq_len);
        if ((int)mask.size() != seq_len) {
            cerr << "[run_inference_loop] WARNING: " << in_mask
                 << " has length " << mask.size()
                 << ", expected " << seq_len
                 << "; falling back to all-zero mask." << endl;
            mask.assign(seq_len, 0ULL);
        }
    }
    // softmax_he consumes this per-column additive mask after QK^T is
    // converted back to MPC row-major form. BOB holds the real input
    // mask and ALICE holds the all-zero share.
    softmax_mask_share = mask;
    has_softmax_mask = true;

    // Synthetic identity LN for layer 0: bypass the embedding LN
    // (already applied in plaintext by hf_to_blb.py). With
    // x_flat_avg=h_0, sigma_var=1, gamma=1, beta=0 the fused HE compute
    // becomes h_0 -> Linear_1(h_0).
    //
    // Scale convention: hf_to_blb.py emits everything at scale
    // 2^WEIGHTS_INPUT_SCALE (12). The CKKS pipeline carries FixArrays
    // at scale 2^s (20). The upscale (<< s - 12) is applied **once**
    // inside ``layer_norm_nonlinear`` for gamma/beta and here for the
    // raw input embedding h_0. ``sigma_var`` is constructed locally as
    // sigma^2 == 1.0 and goes straight into ``fpmath->sqrt(...)`` with
    // no upscale step, so it must already be at scale 2^s.
    constexpr int WEIGHTS_INPUT_SCALE = 12;
    const int up_in = (s > WEIGHTS_INPUT_SCALE) ? (s - WEIGHTS_INPUT_SCALE) : 0;
    FixArray x_flat_avg(party, seq_len * hidden, /*signed_=*/true, bitwidth, s);
    FixArray sigma_var (party, seq_len,           /*signed_=*/true, bitwidth, s);
    for (int i = 0; i < x_flat_avg.size; i++) {
        x_flat_avg.data[i] = h0_flat[i] << up_in;   // BOB has h_0; ALICE has 0
    }
    if (party == sci::ALICE) {
        for (int i = 0; i < seq_len; i++) sigma_var.data[i] = one_scaled;
    } else {
        for (int i = 0; i < seq_len; i++) sigma_var.data[i] = 0;
    }
    // gamma = 1.0 / beta = 0 expressed at the *input* (weights) scale
    // 2^12; ``layer_norm_nonlinear`` will perform the same << (s - 12)
    // upscale that the real bm.w_ln_*[L] / bm.b_ln_*[L] go through.
    std::vector<uint64_t> gamma_l0(hidden, 1ULL << WEIGHTS_INPUT_SCALE);
    std::vector<uint64_t> beta_l0 (hidden, 0ULL);

    std::map<char*, FixArray> state;
    blb_map_set(state, k_x_flat_avg, x_flat_avg);
    blb_map_set(state, k_sigma_flat, sigma_var);

    const int head_ell = blb_env_int("BLB_HEAD_ELL", NL_ELL);
    const int head_s   = blb_env_int("BLB_HEAD_SCALE", NL_SCALE);
    const int head_default_weight_raw_scale = WEIGHTS_INPUT_SCALE;
    const int head_default_bias_raw_scale = 2 * WEIGHTS_INPUT_SCALE;
    const int head_weight_raw_scale =
        blb_env_int("BLB_HEAD_WEIGHT_RAW_SCALE",
                    blb_env_int("BLB_HEAD_RAW_SCALE",
                                head_default_weight_raw_scale));
    const int head_bias_raw_scale =
        blb_env_int("BLB_HEAD_BIAS_RAW_SCALE",
                    head_default_bias_raw_scale);
    const int head_pool_weight_raw_scale =
        blb_env_int("BLB_HEAD_POOL_WEIGHT_RAW_SCALE",
                    head_weight_raw_scale);
    const int head_pool_bias_raw_scale =
        blb_env_int("BLB_HEAD_POOL_BIAS_RAW_SCALE",
                    head_bias_raw_scale);
    const int head_class_weight_raw_scale =
        blb_env_int("BLB_HEAD_CLASS_WEIGHT_RAW_SCALE",
                    head_weight_raw_scale);
    const int head_class_bias_raw_scale =
        blb_env_int("BLB_HEAD_CLASS_BIAS_RAW_SCALE",
                    head_bias_raw_scale);
    const int head_ln_raw_scale =
        blb_env_int("BLB_HEAD_LN_RAW_SCALE", WEIGHTS_INPUT_SCALE);
    const uint64_t head_mask = blb_mask_for_ell(head_ell);

    // ----------------------------------------------------------------
    // Phase 5b debug helper.  When BLB_CKKS_DEBUG_DUMP=1 we reveal a
    // FixArray's first ``count`` elements (default = first CLS-row 16
    // values), recombine the two parties' shares modulo 2^ell, convert
    // to signed double using the FixArray's own ``s`` scale, and print
    // abs-max + mean + the first values.  Pure diagnostic, costs one
    // extra send_data per call.
    // ----------------------------------------------------------------
    bool dbg_dump = false;
    if (const char* env = std::getenv("BLB_CKKS_DEBUG_DUMP")) {
        if (env[0] && env[0] != '0') dbg_dump = true;
    }
    const bool head_dbg_reveal =
        blb_env_int("BLB_HEAD_DEBUG_REVEAL", 0) != 0;
    auto reveal_stats = [&](const FixArray& arr, const std::string& tag,
                             int offset = 0, int count = 16) {
        debug_reveal_stats(arr, tag, offset, count);
    };
    if (dbg_dump) {
        cout << "> BLB_CKKS_DEBUG_DUMP=1 enabled (per-layer reveal)" << endl;
        reveal_stats(blb_map_get(state, k_x_flat_avg), "h0_pre  layer 0 x_flat_avg (=h0)");
    }

    int num_layers = ATTENTION_LAYERS;
    if (const char* env = std::getenv("BLB_CKKS_NUM_LAYERS")) {
        try {
            int n = std::stoi(env);
            if (n > 0 && n <= ATTENTION_LAYERS) {
                num_layers = n;
                cout << "> BLB_CKKS_NUM_LAYERS=" << env
                     << " -> running " << num_layers << "/"
                     << ATTENTION_LAYERS << " transformer blocks" << endl;
            }
        } catch (...) {}
    }
    bool head_only = false;
    if (const char* env = std::getenv("BLB_HEAD_ONLY_X_DUMP")) {
        if (env[0]) {
            head_only = true;
            num_layers = ATTENTION_LAYERS;
            blb_map_set(state, k_x_flat_avg, blb_load_revealed_fixarray_as_bob_share(
                party, env, seq_len * hidden, head_ell, head_s,
                "encoder final x_flat_avg"));
            if (const char* sigma_env = std::getenv("BLB_HEAD_ONLY_SIGMA_DUMP")) {
                if (sigma_env[0]) {
                    blb_map_set(state, k_sigma_flat, blb_load_revealed_fixarray_as_bob_share(
                        party, sigma_env, seq_len, head_ell, head_s,
                        "encoder final sigma_flat"));
                }
            }
            if (!blb_map_has(state, k_sigma_flat) ||
                blb_map_get(state, k_sigma_flat).size != (uint64_t)seq_len) {
                FixArray dummy_sigma(party, seq_len, true, head_ell, head_s);
                std::fill(dummy_sigma.data,
                          dummy_sigma.data + seq_len, 0ULL);
                blb_map_set(state, k_sigma_flat, dummy_sigma);
                cout << "> BLB_HEAD_ONLY_SIGMA_DUMP not set; using dummy "
                     << "sigma_flat=0 for head-only debug" << endl;
            }
            cout << "> BLB_HEAD_ONLY_X_DUMP enabled: skipping encoder loop,"
                 << " feeding revealed encoder-final x_flat_avg into secure"
                 << " MPC head at (ell=" << head_ell << ", s="
                 << head_s << ")" << endl;
        }
    }
    auto t_loop = high_resolution_clock::now();
    for (int layer = 0; !head_only && layer < num_layers; layer++) {
        const std::vector<uint64_t>* prev_g = nullptr;
        const std::vector<uint64_t>* prev_b = nullptr;
        if (layer == 0) {
            prev_g = &gamma_l0;
            prev_b = &beta_l0;
        } else if (party == sci::ALICE && weights_loaded) {
            // For layer >= 1 the LN preceding QKV is LN2 of layer-1.
            prev_g = &bm.w_ln_2[layer - 1];
            prev_b = &bm.b_ln_2[layer - 1];
        }
        // BOB on layer >= 1: prev_g/prev_b stay nullptr; the dummy
        // fallback inside layer_norm_nonlinear sets BOB's w/b which
        // are unused by the HE-side encoding (only ALICE encodes).
        state = transformer_block_one(layer, state, prev_g, prev_b);
        if (dbg_dump) {
            // x_flat_avg at end of layer i = (h_i_post_residual - mean(.)),
            // which is the input to LN_2 of layer i.  Magnitudes here
            // should stay O(1) for healthy BERT activations.
            std::string tag = "after layer " + std::to_string(layer)
                            + " x_flat_avg (CLS row)";
            reveal_stats(blb_map_get(state, k_x_flat_avg), tag, /*offset=*/0, /*count=*/8);
            std::string tag2 = "after layer " + std::to_string(layer)
                             + " sigma_flat (CLS scalar)";
            reveal_stats(blb_map_get(state, k_sigma_flat), tag2, /*offset=*/0, /*count=*/4);
        }
    }
    cout << "> "<< num_layers <<"-layer loop done in "
         << ((high_resolution_clock::now() - t_loop)).count()/1e+9 << "s" << endl;

    if (const char* env = std::getenv("BLB_ENCODER_FINAL_REVEAL")) {
        if (env[0] && env[0] != '0') {
            debug_reveal_stats(blb_map_get(state, k_x_flat_avg),
                               "encoder final x_flat_avg");
            debug_reveal_stats(blb_map_get(state, k_sigma_flat),
                               "encoder final sigma_flat");
        }
    }

    // ================================================================
    // Phase 4d.4: final LN_2 of the last block + pooler + tanh +
    // classifier + argmax, all in MPC at a configurable nonlinear
    // boundary scale.  This mirrors the BFV pooling
    // head in ``Bert::run`` (bert.cpp), but we operate directly on
    // the MPC FixArray returned by ``linear4_add_layernorm_part1``.
    // We rely on ``nl.layer_norm`` re-deriving the (zero) row mean
    // from x_flat_avg = (h - mu_layer11), which is mathematically a
    // no-op (mean(x - mu) == 0), so feeding it the centred residual
    // directly produces the correct gamma * (h - mu) / sigma + beta.
    // ================================================================

    // Only run the head if we actually went through every encoder layer,
    // unless explicitly disabled for encoder-only correctness runs.
    const bool skip_head =
        blb_env_int("BLB_SKIP_HEAD", 0) != 0;
    if (num_layers != ATTENTION_LAYERS || skip_head) {
        FixArray fin_x = blb_map_get(state, k_x_flat_avg);
        FixArray fin_s = blb_map_get(state, k_sigma_flat);
        const bool reveal_postloop_true_cls =
            blb_env_int("BLB_REVEAL_POSTLOOP_TRUE_CLS", 0) != 0;
        if (reveal_postloop_true_cls) {
            const bool feature_major =
                blb_env_int("BLB_HEAD_INPUT_FEATURE_MAJOR", 1) != 0;
            FixArray true_cls_x = fin_x;
            if (feature_major) {
                // The post-loop boundary is produced by Block1/he4
                // (FFN2 bridge + next LN part1), so its feature-major slot
                // layout must be decoded with he4's slot count.  Using he3
                // here is wrong once Block1 is moved to N=16384 while Block5
                // remains at N=32768.
                const int slot = (linear.he4 != nullptr)
                    ? (int)linear.he4->num_slots
                    : (linear.he3 != nullptr)
                        ? (int)linear.he3->num_slots
                        : (1 << 14);
                if (slot > 0 && fin_x.size == (uint64_t)(seq_len * hidden) &&
                    slot % seq_len == 0) {
                    const int blocks_per_ct = slot / seq_len;
                    FixArray row_major(party, fin_x.size, fin_x.signed_,
                                       fin_x.ell, fin_x.s);
                    std::fill(row_major.data, row_major.data + row_major.size,
                              0ULL);
                    for (int col = 0; col < hidden; ++col) {
                        const int ct = col / blocks_per_ct;
                        const int block = col % blocks_per_ct;
                        const int src_base = ct * slot + block * seq_len;
                        for (int row = 0; row < seq_len; ++row) {
                            row_major.data[row * hidden + col] =
                                fin_x.data[src_base + row];
                        }
                    }
                    true_cls_x = row_major;
                    cout << "> post-loop true-CLS debug reorder: "
                         << "feature-major CKKS slots -> row-major tokens "
                         << "(slot=" << slot
                         << ", blocks_per_ct=" << blocks_per_ct << ")"
                         << endl;
                } else {
                    cout << "> post-loop true-CLS debug reorder skipped: "
                         << "unexpected shape/slot (size=" << fin_x.size
                         << ", slot=" << slot << ")" << endl;
                }
            }
            const char* old_reveal_tag =
                std::getenv("BLB_CKKS_REVEAL_ONLY_TAG");
            std::string old_reveal_tag_value =
                old_reveal_tag ? old_reveal_tag : "";
            setenv("BLB_CKKS_REVEAL_ONLY_TAG", "post-loop", 1);
            reveal_stats(true_cls_x,
                         "post-loop true CLS row after feature-major reorder",
                         /*offset=*/0, /*count=*/16);
            reveal_stats(fin_s, "post-loop sigma_flat", /*offset=*/0,
                         /*count=*/8);
            if (old_reveal_tag) {
                setenv("BLB_CKKS_REVEAL_ONLY_TAG",
                       old_reveal_tag_value.c_str(), 1);
            } else {
                unsetenv("BLB_CKKS_REVEAL_ONLY_TAG");
            }
        }
        cout << "> num_layers=" << num_layers
             << (skip_head ? " with BLB_SKIP_HEAD=1" : " < ")
             << (skip_head ? "" : std::to_string(ATTENTION_LAYERS))
             << ", skipping pooler/classifier head" << endl;
        cout << "> post-loop: x_flat_avg.size=" << fin_x.size
             << " sigma_flat.size=" << fin_s.size << endl;
        cout << "> post-loop n_comm=" << n_comm
             << " n_rounds=" << n_rounds << endl;
        return;
    }

    auto t_head = high_resolution_clock::now();
    int last = num_layers - 1;
    const int head_mpc_threads =
        blb_env_int("BLB_HEAD_MPC_THREADS",
                    blb_env_int("BLB_MPC_THREADS", 1));
    const int head_threads =
        std::max(1, std::min(kBlbNonlinearMaxThreads, head_mpc_threads));
    cout << "[BLB MPC THREADS] head_mpc threads=" << head_threads
         << " requested=" << head_mpc_threads
         << " mpc_env=" << blb_env_int("BLB_MPC_THREADS", 1)
         << endl;

    // ================================================================
    // The verified encoder now exits with a per-boundary FixArray
    // scale, not the old hard-coded (ell=40, s=20).  Align the final
    // centred residual into the head ring cooperatively, then rescale
    // all public raw head parameters to the selected head scale before
    // secret sharing.  The legacy BLB integer head uses its own effective
    // scales, so pooler/classifier weight and bias scales are independently
    // configurable via BLB_HEAD_*_RAW_SCALE.
    // ================================================================
    FPMath* fp_head = nonlinear.fpmath[0];
    FixArray pre_ln_full = blb_map_get(state, k_x_flat_avg);
    FixArray head_sigma_var = blb_map_get(state, k_sigma_flat);
    const bool head_input_feature_major =
        blb_env_int("BLB_HEAD_INPUT_FEATURE_MAJOR", 1) != 0;
    if (head_input_feature_major) {
        // The CKKS bridge keeps the encoder output in ciphertext slot order:
        // ct -> feature block -> token.  SCI's layer_norm expects
        // row-major token order, so materialize the CLS/token rows before
        // entering the MPC-only head.
        // The encoder output entering the MPC head is the Block1/he4
        // CKKS->MPC boundary tensor.  Decode its feature-major layout with
        // he4's slot count, not he3's Block5 slot count.
        const int slot = (linear.he4 != nullptr)
            ? (int)linear.he4->num_slots
            : (linear.he3 != nullptr)
                ? (int)linear.he3->num_slots
                : (1 << 14);
        if (slot > 0 && pre_ln_full.size == (uint64_t)(seq_len * hidden) &&
            slot % seq_len == 0) {
            const int blocks_per_ct = slot / seq_len;
            FixArray row_major(party, pre_ln_full.size, pre_ln_full.signed_,
                               pre_ln_full.ell, pre_ln_full.s);
            std::fill(row_major.data, row_major.data + row_major.size, 0ULL);
            for (int col = 0; col < hidden; ++col) {
                const int ct = col / blocks_per_ct;
                const int block = col % blocks_per_ct;
                const int src_base = ct * slot + block * seq_len;
                for (int row = 0; row < seq_len; ++row) {
                    row_major.data[row * hidden + col] =
                        pre_ln_full.data[src_base + row];
                }
            }
            pre_ln_full = row_major;
            cout << "> head input reorder: feature-major CKKS slots -> "
                 << "row-major tokens (slot=" << slot
                 << ", blocks_per_ct=" << blocks_per_ct << ")" << endl;
        } else {
            cout << "> head input reorder skipped: unexpected shape/slot"
                 << " (size=" << pre_ln_full.size
                 << ", slot=" << slot << ")" << endl;
        }
    }
    if (dbg_dump || head_dbg_reveal) {
        reveal_stats(pre_ln_full,
                     "head/pre_ln (post-encoder x_flat_avg) CLS row",
                     /*offset=*/0, /*count=*/16);
    }
    FixArray pre_ln = blb_align_fixarray(fp_head, pre_ln_full,
                                         head_ell, head_s,
                                         "head/pre_ln");
    head_sigma_var = blb_align_fixarray(fp_head, head_sigma_var,
                                        head_ell, head_s,
                                        "head/sigma_var");
    if (dbg_dump || head_dbg_reveal) {
        reveal_stats(pre_ln,
                     "head/pre_ln AFTER boundary align CLS row",
                     /*offset=*/0, /*count=*/16);
        reveal_stats(head_sigma_var,
                     "head/sigma_var AFTER boundary align",
                     /*offset=*/0, /*count=*/8);
    }

    if (blb_fast_correctness_sim_enabled_basic() &&
        !blb_fast_sim_head_mpc_enabled_basic()) {
        cout << "[BLB FAST SIM] final head plaintext fixed-point path"
             << " (replaces MPC LN/pooler/tanh/classifier only)" << endl;
        FixArray pre_pub = fp_head->fix->output(sci::PUBLIC, pre_ln);
        FixArray sigma_pub = fp_head->fix->output(sci::PUBLIC,
                                                  head_sigma_var);
        if (party == sci::BOB) {
            cout << "[BLB FAST SIM] BOB reconstructed head inputs; "
                 << "Alice computes/report final plaintext head logits"
                 << endl;
            cout << "> head wall time: "
                 << ((high_resolution_clock::now() - t_head)).count()/1e+9
                 << "s" << endl;
            cout << "> end-to-end n_comm=" << n_comm
                 << " n_rounds=" << n_rounds << endl;
            return;
        }
        if (!weights_loaded) {
            cerr << "[BLB FAST SIM] ERROR: Alice model weights are not loaded; "
                 << "cannot run plaintext fixed-point head" << endl;
            return;
        }
        std::vector<uint64_t> h12_cls_raw(hidden, 0ULL);
        const uint64_t inv_sigma0_raw = blb_public_recip_sqrt_sci_raw(
            sigma_pub.data[0], sigma_pub.ell, sigma_pub.s,
            head_ell, head_s);
        for (int col = 0; col < hidden; col++) {
            uint64_t norm_raw = blb_public_fixed_mul_same_scale_raw(
                pre_pub.data[col], inv_sigma0_raw, head_ell, head_ell, head_s);
            uint64_t gamma_raw = blb_rescale_public_raw(
                bm.w_ln_2[last][col % bm.w_ln_2[last].size()],
                head_ln_raw_scale, head_s, head_ell);
            uint64_t beta_raw = blb_rescale_public_raw(
                bm.b_ln_2[last][col % bm.b_ln_2[last].size()],
                head_ln_raw_scale, head_s, head_ell);
            uint64_t h_raw = blb_public_fixed_mul_same_scale_raw(
                norm_raw, gamma_raw, head_ell, head_ell, head_s);
            h12_cls_raw[col] = (h_raw + beta_raw) & head_mask;
        }

        std::vector<uint64_t> h99_raw(hidden, 0ULL);
        for (int j = 0; j < hidden; j++) {
            std::vector<uint64_t> w_col(hidden, 0ULL);
            for (int i = 0; i < hidden; i++) {
                w_col[i] = blb_rescale_public_raw(
                    bm.w_p[i][j], head_pool_weight_raw_scale,
                    head_s, head_ell);
            }
            uint64_t dot = blb_public_fixed_dot_raw(
                h12_cls_raw, w_col, head_ell, head_s);
            uint64_t b_raw = blb_rescale_public_raw(
                bm.b_p[j], head_pool_bias_raw_scale, head_s, head_ell);
            h99_raw[j] = (dot + b_raw) & head_mask;
        }

        std::vector<uint64_t> h100_raw(hidden, 0ULL);
        for (int i = 0; i < hidden; i++) {
            h100_raw[i] = blb_public_tanh_cheb_poly_raw(
                h99_raw[i], head_ell, head_s,
                blb_env_int("BLB_HEAD_TANH_POLY_DEGREE", 31),
                blb_env_int("BLB_HEAD_TANH_POLY_SCALE", 20));
        }

        std::vector<double> logits_f(NUM_CLASS, 0.0);
        for (int cls = 0; cls < NUM_CLASS; cls++) {
            std::vector<uint64_t> w_col(hidden, 0ULL);
            for (int i = 0; i < hidden; i++) {
                w_col[i] = blb_rescale_public_raw(
                    bm.w_c[i][cls], head_class_weight_raw_scale,
                    head_s, head_ell);
            }
            uint64_t dot = blb_public_fixed_dot_raw(
                h100_raw, w_col, head_ell, head_s);
            uint64_t b_raw = blb_rescale_public_raw(
                bm.b_c[cls], head_class_bias_raw_scale, head_s, head_ell);
            uint64_t logit_raw = (dot + b_raw) & head_mask;
            logits_f[cls] =
                blb_fixed_raw_to_double(logit_raw, head_ell, head_s);
        }

        cout << "================ Final logits (Alice reveal) ================" << endl;
        int argmax_idx = 0;
        for (int i = 0; i < NUM_CLASS; i++) {
            cout << "  logit[" << i << "] = " << logits_f[i]
                 << " (fast-sim plaintext fixed-point head)" << endl;
            if (logits_f[i] > logits_f[argmax_idx]) argmax_idx = i;
        }
        cout << "> Predicted class = " << argmax_idx << endl;
        if (NUM_CLASS == 2) {
            double mx = std::max(logits_f[0], logits_f[1]);
            double e0 = std::exp(logits_f[0] - mx);
            double e1 = std::exp(logits_f[1] - mx);
            double z  = e0 + e1;
            cout << "> Probabilities: [" << e0/z << ", " << e1/z << "]" << endl;
        }
        std::string labels_path = input_dir + "/labels.txt";
        std::ifstream labels_in(labels_path);
        if (labels_in.is_open()) {
            std::string line;
            int true_label = -1;
            for (int row = 0; row <= sample_id && std::getline(labels_in, line); row++) {
                if (row == sample_id) {
                    std::istringstream iss(line);
                    iss >> true_label;
                }
            }
            if (true_label >= 0) {
                cout << "> True label = " << true_label
                     << " -> " << (true_label == argmax_idx ? "MATCH" : "MISMATCH")
                     << endl;
            }
        }
        if (const char* dump_dir = std::getenv("BLB_CKKS_DEBUG_DUMP_DIR")) {
            if (dump_dir[0]) {
                std::string out_path = std::string(dump_dir)
                                     + "/final_logits_alice.txt";
                std::ofstream out(out_path);
                for (double v : logits_f) out << v << "\n";
                cout << "> dumped Alice final logits to " << out_path << endl;
            }
        }
        cout << "==============================================" << endl;
        cout << "> head wall time: "
             << ((high_resolution_clock::now() - t_head)).count()/1e+9
             << "s" << endl;
        cout << "> end-to-end n_comm=" << n_comm
             << " n_rounds=" << n_rounds << endl;
        return;
    }

    // ----- 1. Final LN_2 of the last layer in MPC -----
    std::vector<uint64_t> gamma_bc(seq_len * hidden, 0ULL);
    std::vector<uint64_t> beta_bc (seq_len * hidden, 0ULL);
    if (party == sci::ALICE && weights_loaded) {
        const auto& g  = bm.w_ln_2[last];
        const auto& bv = bm.b_ln_2[last];
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < hidden; j++) {
                gamma_bc[i*hidden + j] =
                    blb_rescale_public_raw(g[j % g.size()],
                                           head_ln_raw_scale,
                                           head_s, head_ell);
                beta_bc[i*hidden + j] =
                    blb_rescale_public_raw(bv[j % bv.size()],
                                           head_ln_raw_scale,
                                           head_s, head_ell);
            }
        }
    }
    std::vector<uint64_t> h12(seq_len * hidden, 0ULL);
    cout << "> head step1: centered LN part2 (final LN_2 of layer " << last
         << ", ell=" << head_ell << ", s=" << head_s << ")" << endl;
    FixArray sigma_inv = fp_head->sqrt(head_sigma_var, /*recp_sqrt=*/true);
    sigma_inv.signed_ = true;
    sigma_inv.s = head_s;
    if (sigma_inv.ell != head_ell) {
        if (sigma_inv.ell > head_ell) {
            sigma_inv = fp_head->fix->reduce(sigma_inv, head_ell);
        } else {
            sigma_inv = fp_head->fix->extend(sigma_inv, head_ell, nullptr);
        }
        sigma_inv.s = head_s;
        sigma_inv.signed_ = true;
    }
    FixArray sigma_inv_flat(party, seq_len * hidden, true, head_ell, head_s);
    for (int row = 0; row < seq_len; ++row) {
        for (int col = 0; col < hidden; ++col) {
            sigma_inv_flat.data[row * hidden + col] = sigma_inv.data[row];
        }
    }
    BoolArray msb_pre = fp_head->fix->MSB(pre_ln);
    BoolArray all_0 =
        fp_head->bool_op->input(sci::ALICE, seq_len * hidden, uint8_t(0));
    FixArray norm = fp_head->fix->mul(pre_ln, sigma_inv_flat,
                                      head_ell + head_s,
                                      msb_pre.data, all_0.data);
    norm = fp_head->fix->truncate_reduce(norm, head_s);
    norm.signed_ = true;
    norm.s = head_s;

    FixArray gamma_fx(party, seq_len * hidden, true, head_ell, head_s);
    FixArray beta_fx (party, seq_len * hidden, true, head_ell, head_s);
    std::memcpy(gamma_fx.data, gamma_bc.data(),
                seq_len * hidden * sizeof(uint64_t));
    std::memcpy(beta_fx.data, beta_bc.data(),
                seq_len * hidden * sizeof(uint64_t));
    FixArray h12_fx = fp_head->fix->mul(norm, gamma_fx,
                                        head_ell + head_s);
    h12_fx = fp_head->fix->truncate_reduce(h12_fx, head_s);
    h12_fx = fp_head->fix->add(h12_fx, beta_fx);
    h12_fx.signed_ = true;
    h12_fx.s = head_s;
    std::memcpy(h12.data(), h12_fx.data,
                seq_len * hidden * sizeof(uint64_t));
    if (dbg_dump || head_dbg_reveal) {
        reveal_stats(h12_fx, "head step1 OUT h12 (post final-LN) CLS row",
                     /*offset=*/0, /*count=*/16);
    }

    // ----- 2. Secret-share pooler / classifier weights at NL_* scale -----
    int wp_len = hidden * hidden;
    int bp_len = hidden;
    int wc_len = hidden * NUM_CLASS;
    int bc_len = NUM_CLASS;
    std::vector<uint64_t> wp(wp_len, 0ULL), bp(bp_len, 0ULL);
    std::vector<uint64_t> wc(wc_len, 0ULL), bc(bc_len, 0ULL);
    {
        int total = wp_len + bp_len + wc_len + bc_len;
        std::vector<uint64_t> rnd(total, 0ULL);
        sci::IOPack* iopack = nonlinear.iopackArr[0];
        if (party == sci::ALICE) {
            sci::PRG128 prg;
            prg.random_data(rnd.data(), total * sizeof(uint64_t));
            for (int i = 0; i < total; i++) rnd[i] &= head_mask;
            iopack->io->send_data(rnd.data(), total * sizeof(uint64_t));

            int off = 0;
            for (int i = 0; i < hidden; i++)
                for (int j = 0; j < hidden; j++)
                    wp[i*hidden + j] =
                        (blb_rescale_public_raw(bm.w_p[i][j],
                                                head_pool_weight_raw_scale,
                                                head_s, head_ell)
                         - rnd[off++]) & head_mask;
            for (int i = 0; i < hidden; i++)
                bp[i] =
                    (blb_rescale_public_raw(bm.b_p[i],
                                            head_pool_bias_raw_scale,
                                            head_s, head_ell)
                     - rnd[off++]) & head_mask;
            for (int i = 0; i < hidden; i++)
                for (int j = 0; j < NUM_CLASS; j++)
                    wc[i*NUM_CLASS + j] =
                        (blb_rescale_public_raw(bm.w_c[i][j],
                                                head_class_weight_raw_scale,
                                                head_s, head_ell)
                         - rnd[off++]) & head_mask;
            for (int i = 0; i < NUM_CLASS; i++)
                bc[i] =
                    (blb_rescale_public_raw(bm.b_c[i],
                                            head_class_bias_raw_scale,
                                            head_s, head_ell)
                     - rnd[off++]) & head_mask;
        } else {
            std::vector<uint64_t> share(total, 0ULL);
            iopack->io->recv_data(share.data(), total * sizeof(uint64_t));
            std::memcpy(wp.data(), &share[0],                     wp_len * sizeof(uint64_t));
            std::memcpy(bp.data(), &share[wp_len],                bp_len * sizeof(uint64_t));
            std::memcpy(wc.data(), &share[wp_len + bp_len],       wc_len * sizeof(uint64_t));
            std::memcpy(bc.data(), &share[wp_len + bp_len + wc_len], bc_len * sizeof(uint64_t));
        }
    }
    cout << "> head step2: pooler/classifier weights shared" << endl;
    cout << "> head raw scales: pool_w=" << head_pool_weight_raw_scale
         << " pool_b=" << head_pool_bias_raw_scale
         << " class_w=" << head_class_weight_raw_scale
         << " class_b=" << head_class_bias_raw_scale
         << " -> runtime s=" << head_s << endl;

    // ----- 3. Pooler matmul: h99[hidden] = h12[CLS] @ wp + bp -----
    // BFV uses p_matrix_mul_iron with dim1=1 so it implicitly takes the
    // first row (CLS token).  scales: in=head_s, out=2*head_s.
    std::vector<uint64_t> h99(hidden, 0ULL);
    std::vector<uint64_t> h99_wide(hidden, 0ULL);
    const int head_pool_product_ell = head_ell + head_s;
    cout << "> head step3: pooler matmul (768x768)" << endl;
    nonlinear.p_matrix_mul_iron(/*nthreads=*/head_threads,
        h12.data(), wp.data(), h99_wide.data(),
        /*dim1=*/1, /*dim2=*/hidden, /*dim3=*/hidden,
        /*ell_in_1=*/head_ell, /*ell_in_2=*/head_ell,
        /*ell_out=*/head_pool_product_ell,
        /*s_in_1=*/head_s, /*s_in_2=*/head_s, /*s_out=*/2*head_s);

    nonlinear.right_shift(/*nthreads=*/head_threads,
        h99_wide.data(), head_s, h99_wide.data(),
        hidden, head_pool_product_ell, 2*head_s);
    {
        FixArray h99_wide_fx(party, hidden, true,
                             head_pool_product_ell, head_s);
        std::memcpy(h99_wide_fx.data, h99_wide.data(),
                    hidden * sizeof(uint64_t));
        FixArray h99_head_fx =
            fp_head->fix->reduce(h99_wide_fx, head_ell);
        h99_head_fx.signed_ = true;
        h99_head_fx.s = head_s;
        std::memcpy(h99.data(), h99_head_fx.data,
                    hidden * sizeof(uint64_t));
    }
    for (int i = 0; i < hidden; i++) h99[i] = (h99[i] + bp[i]) & head_mask;
    if (dbg_dump || head_dbg_reveal) {
        FixArray h99_fx(party, hidden, true, head_ell, head_s);
        std::memcpy(h99_fx.data, h99.data(), hidden * sizeof(uint64_t));
        reveal_stats(h99_fx, "head step3 OUT h99 (post pooler matmul + bp, pre-tanh)",
                     /*offset=*/0, /*count=*/16);
    }

    // ----- 4. tanh -----
    std::vector<uint64_t> h100(hidden, 0ULL);
    cout << "> head step4: tanh" << endl;
    if (blb_env_int("BLB_HEAD_TANH_REVEAL_ORACLE", 0) != 0) {
        // Diagnostic only: reveal h99 to ALICE, compute tanh in the clear,
        // then re-share h100. This isolates head tanh from classifier/layout.
        sci::IOPack* iopack = nonlinear.iopackArr[0];
        if (party == sci::BOB) {
            iopack->io->send_data(h99.data(), hidden * sizeof(uint64_t));
            iopack->io->recv_data(h100.data(), hidden * sizeof(uint64_t));
        } else {
            std::vector<uint64_t> bob_share(hidden, 0ULL);
            iopack->io->recv_data(bob_share.data(), hidden * sizeof(uint64_t));
            std::vector<uint64_t> rnd(hidden, 0ULL);
            sci::PRG128 prg;
            prg.random_data(rnd.data(), hidden * sizeof(uint64_t));
            for (int i = 0; i < hidden; ++i) rnd[i] &= head_mask;
            iopack->io->send_data(rnd.data(), hidden * sizeof(uint64_t));

            const uint64_t sign_bit = 1ULL << (head_ell - 1);
            const double scale_f = std::ldexp(1.0, head_s);
            for (int i = 0; i < hidden; ++i) {
                uint64_t combined = (h99[i] + bob_share[i]) & head_mask;
                int64_t signed_v = (combined & sign_bit)
                    ? (int64_t)(combined | (~head_mask))
                    : (int64_t)combined;
                double y = std::tanh((double)signed_v / scale_f);
                long long scaled = std::llround(y * scale_f);
                uint64_t raw = ((uint64_t)scaled) & head_mask;
                h100[i] = (raw - rnd[i]) & head_mask;
            }
        }
        cout << "> BLB_HEAD_TANH_REVEAL_ORACLE=1 (diagnostic insecure tanh)"
             << endl;
    } else if (blb_env_int("BLB_HEAD_TANH_POLY", 1) != 0) {
        FixArray h99_fx(party, hidden, true, head_ell, head_s);
        std::memcpy(h99_fx.data, h99.data(), hidden * sizeof(uint64_t));
        FixArray h100_fx = blb_tanh_cheb_poly(
            fp_head, h99_fx,
            blb_env_int("BLB_HEAD_TANH_POLY_DEGREE", 31),
            blb_env_int("BLB_HEAD_TANH_POLY_SCALE", 20));
        std::memcpy(h100.data(), h100_fx.data, hidden * sizeof(uint64_t));
    } else if (blb_env_int("BLB_HEAD_TANH_LEGACY", 1) != 0) {
        FixArray h99_fx(party, hidden, true, head_ell, head_s);
        std::memcpy(h99_fx.data, h99.data(), hidden * sizeof(uint64_t));
        FixArray h100_fx = blb_tanh_legacy(fp_head, h99_fx);
        std::memcpy(h100.data(), h100_fx.data, hidden * sizeof(uint64_t));
    } else {
        nonlinear.tanh(/*nthreads=*/1,
            h99.data(), h100.data(),
            /*size=*/hidden, /*ell=*/head_ell, /*s=*/head_s);
    }
    if (dbg_dump || head_dbg_reveal) {
        FixArray h100_fx(party, hidden, true, head_ell, head_s);
        std::memcpy(h100_fx.data, h100.data(), hidden * sizeof(uint64_t));
        reveal_stats(h100_fx, "head step4 OUT h100 (post tanh)",
                     /*offset=*/0, /*count=*/16);
    }

    // ----- 5. Classifier matmul: h101[NUM_CLASS] = h100 @ wc + bc -----
    std::vector<uint64_t> h101(NUM_CLASS, 0ULL);
    cout << "> head step5: classifier secure dot products (768x"
         << NUM_CLASS << ")" << endl;
    {
        const int product_ell = head_ell + head_s;
        const uint64_t product_mask = blb_mask_for_ell(product_ell);
        FixArray h100_fx(party, hidden, true, head_ell, head_s);
        std::memcpy(h100_fx.data, h100.data(), hidden * sizeof(uint64_t));
        BoolArray msb_h100 = fp_head->fix->MSB(h100_fx);

        for (int cls = 0; cls < NUM_CLASS; ++cls) {
            FixArray wc_col(party, hidden, true, head_ell, head_s);
            for (int i = 0; i < hidden; ++i) {
                wc_col.data[i] = wc[i * NUM_CLASS + cls];
            }
            BoolArray msb_wc = fp_head->fix->MSB(wc_col);
            FixArray prod = fp_head->fix->mul(
                h100_fx, wc_col, product_ell,
                msb_h100.data, msb_wc.data);

            uint64_t acc = 0ULL;
            for (int i = 0; i < hidden; ++i) {
                acc = (acc + prod.data[i]) & product_mask;
            }

            FixArray sum_fx(party, 1, true, product_ell, 2 * head_s);
            sum_fx.data[0] = acc;
            FixArray trunc = fp_head->fix->truncate_reduce(sum_fx, head_s);
            if (trunc.ell != head_ell) {
                if (trunc.ell > head_ell) trunc = fp_head->fix->reduce(trunc, head_ell);
                else trunc = fp_head->fix->extend(trunc, head_ell, nullptr);
            }
            trunc.signed_ = true;
            trunc.s = head_s;
            h101[cls] = (trunc.data[0] + bc[cls]) & head_mask;
        }
    }

    // ----- 6. Reveal logits + argmax -----
    cout << "> head step6: reveal logits" << endl;
    sci::IOPack* iopack = nonlinear.iopackArr[0];
    if (party == sci::BOB) {
        iopack->io->send_data(h101.data(), NUM_CLASS * sizeof(uint64_t));
    } else {
        std::vector<uint64_t> bob_share(NUM_CLASS, 0ULL);
        iopack->io->recv_data(bob_share.data(), NUM_CLASS * sizeof(uint64_t));
        const uint64_t sign_bit = 1ULL << (head_ell - 1);
        const double scale_f = std::ldexp(1.0, head_s);
        cout << "================ Final logits (Alice reveal) ================" << endl;
        int argmax_idx = 0;
        int64_t argmax_raw = std::numeric_limits<int64_t>::min();
        std::vector<double> logits_f(NUM_CLASS, 0.0);
        for (int i = 0; i < NUM_CLASS; i++) {
            uint64_t combined = (h101[i] + bob_share[i]) & head_mask;
            int64_t signed_v = (combined & sign_bit)
                ? (int64_t)(combined | (~head_mask))
                : (int64_t)combined;
            double float_v = (double)signed_v / scale_f;
            logits_f[i] = float_v;
            cout << "  logit[" << i << "] = " << float_v
                 << " (raw " << signed_v << ", combined=" << combined << ")" << endl;
            if (signed_v > argmax_raw) {
                argmax_raw = signed_v;
                argmax_idx = i;
            }
        }
        cout << "> Predicted class = " << argmax_idx << endl;
        if (NUM_CLASS == 2) {
            double mx = std::max(logits_f[0], logits_f[1]);
            double e0 = std::exp(logits_f[0] - mx);
            double e1 = std::exp(logits_f[1] - mx);
            double z  = e0 + e1;
            cout << "> Probabilities: [" << e0/z << ", " << e1/z << "]" << endl;
        }
        std::string preds_path = input_dir + "/preds.txt";
        std::ifstream preds_in(preds_path);
        if (preds_in.is_open()) {
            std::string line;
            for (int row = 0; row <= sample_id && std::getline(preds_in, line); row++) {
                if (row != sample_id) continue;
                std::stringstream ss(line);
                std::string field;
                std::vector<double> ref_logits;
                int ref_pred = -1;
                if (std::getline(ss, field, ',')) {
                    try { ref_pred = std::stoi(field); } catch (...) {}
                }
                while (std::getline(ss, field, ',')) {
                    try { ref_logits.push_back(std::stod(field)); } catch (...) {}
                }
                if ((int)ref_logits.size() == NUM_CLASS) {
                    cout << "> Reference logits (preds.txt): [";
                    for (int i = 0; i < NUM_CLASS; i++) {
                        if (i) cout << ", ";
                        cout << ref_logits[i];
                    }
                    cout << "], pred=" << ref_pred << endl;
                    double mse = 0.0;
                    double max_abs = 0.0;
                    for (int i = 0; i < NUM_CLASS; i++) {
                        double diff = logits_f[i] - ref_logits[i];
                        mse += diff * diff;
                        max_abs = std::max(max_abs, std::abs(diff));
                    }
                    cout << "> Logit error vs preds.txt: rmse="
                         << std::sqrt(mse / NUM_CLASS)
                         << " max_abs=" << max_abs << endl;
                    if (NUM_CLASS == 2) {
                        double mx = std::max(ref_logits[0], ref_logits[1]);
                        double e0 = std::exp(ref_logits[0] - mx);
                        double e1 = std::exp(ref_logits[1] - mx);
                        double z  = e0 + e1;
                        cout << "> Reference probabilities: ["
                             << e0/z << ", " << e1/z << "]" << endl;
                    }
                }
                break;
            }
        }
        std::string labels_path = input_dir + "/labels.txt";
        std::ifstream labels_in(labels_path);
        if (labels_in.is_open()) {
            std::string line;
            int true_label = -1;
            for (int row = 0; row <= sample_id && std::getline(labels_in, line); row++) {
                if (row == sample_id) {
                    std::istringstream iss(line);
                    iss >> true_label;
                }
            }
            if (true_label >= 0) {
                cout << "> True label = " << true_label
                     << " -> " << (true_label == argmax_idx ? "MATCH" : "MISMATCH")
                     << endl;
            } else {
                cout << "> True label unavailable in " << labels_path << endl;
            }
        }
        if (const char* dump_dir = std::getenv("BLB_CKKS_DEBUG_DUMP_DIR")) {
            if (dump_dir[0]) {
                std::string out_path = std::string(dump_dir)
                                     + "/final_logits_alice.txt";
                std::ofstream out(out_path);
                for (double v : logits_f) out << v << "\n";
                cout << "> dumped Alice final logits to " << out_path << endl;
            }
        }
        cout << "==============================================" << endl;
    }

    cout << "> head wall time: "
         << ((high_resolution_clock::now() - t_head)).count()/1e+9 << "s" << endl;
    cout << "> end-to-end n_comm=" << n_comm << " n_rounds=" << n_rounds << endl;
}
