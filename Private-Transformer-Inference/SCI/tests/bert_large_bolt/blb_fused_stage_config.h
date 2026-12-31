#ifndef BLB_FUSED_STAGE_CONFIG_H__
#define BLB_FUSED_STAGE_CONFIG_H__

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

struct BlbFusedStageConfig {
    bool loaded = false;
    std::string path;
    std::string dataset = "mrpc";
    std::string stage = "all4";
    std::map<std::string, std::vector<int>> schedules;
};

static inline bool blb_fused_env_flag(const char *name) {
    const char *env = std::getenv(name);
    return env && env[0] && env[0] != '0';
}

static inline int blb_fused_env_tristate(const char *name) {
    const char *env = std::getenv(name);
    if (!env || !env[0]) return -1;
    return env[0] != '0' ? 1 : 0;
}

static inline std::string blb_fused_read_text_file(const std::string &path) {
    std::ifstream in(path);
    if (!in.good()) return "";
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static inline bool blb_fused_match_bracket(const std::string &text,
                                           size_t open_pos,
                                           char open_ch,
                                           char close_ch,
                                           size_t &close_pos) {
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

static inline std::string blb_fused_extract_json_block(
    const std::string &text,
    const std::string &key,
    char open_ch,
    char close_ch) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = text.find(needle);
    if (pos == std::string::npos) return "";
    size_t colon = text.find(':', pos + needle.size());
    if (colon == std::string::npos) return "";
    size_t open_pos = text.find(open_ch, colon + 1);
    if (open_pos == std::string::npos) return "";
    size_t close_pos = std::string::npos;
    if (!blb_fused_match_bracket(text, open_pos, open_ch, close_ch,
                                 close_pos)) {
        return "";
    }
    return text.substr(open_pos, close_pos - open_pos + 1);
}

static inline std::vector<int> blb_fused_parse_json_ints(
    const std::string &array_text) {
    std::vector<int> values;
    static const std::regex int_re(R"([-+]?\d+)");
    auto begin = std::sregex_iterator(array_text.begin(), array_text.end(),
                                      int_re);
    auto end = std::sregex_iterator();
    for (auto it = begin; it != end; ++it) {
        values.push_back(std::atoi(it->str().c_str()));
    }
    return values;
}

static inline BlbFusedStageConfig blb_load_fused_stage_config_once() {
    BlbFusedStageConfig cfg;
    const char *dataset_env = std::getenv("BLB_FUSED_STAGE_DATASET");
    if (!dataset_env || !dataset_env[0]) dataset_env = std::getenv("BLB_DATASET");
    if (dataset_env && dataset_env[0]) cfg.dataset = dataset_env;

    const char *stage_env = std::getenv("BLB_FUSED_STAGE_NAME");
    if (stage_env && stage_env[0]) cfg.stage = stage_env;

    const bool enabled =
        blb_fused_env_flag("BLB_ENABLE_FUSED_STAGE_CONFIG") ||
        blb_fused_env_flag("BLB_FUSED_STAGE_CONFIG_ENABLE") ||
        (std::getenv("BLB_FUSED_STAGE_CONFIG") &&
         std::getenv("BLB_FUSED_STAGE_CONFIG")[0]);
    if (!enabled) return cfg;

    std::vector<std::string> candidates;
    const char *path_env = std::getenv("BLB_FUSED_STAGE_CONFIG");
    if (path_env && path_env[0]) candidates.push_back(path_env);
    candidates.push_back("configs/fused_stage_per_dataset.json");
    candidates.push_back("tests/bert_large_bolt/configs/fused_stage_per_dataset.json");
    candidates.push_back("SCI/tests/bert_large_bolt/configs/fused_stage_per_dataset.json");
    candidates.push_back(
        "/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/"
        "bert_large_bolt/configs/fused_stage_per_dataset.json");

    std::string json;
    for (const auto &path : candidates) {
        json = blb_fused_read_text_file(path);
        if (!json.empty()) {
            cfg.path = path;
            cfg.loaded = true;
            break;
        }
    }
    if (!cfg.loaded) return cfg;

    std::string dataset_obj =
        blb_fused_extract_json_block(json, cfg.dataset, '{', '}');
    std::string stage_obj =
        dataset_obj.empty()
            ? ""
            : blb_fused_extract_json_block(dataset_obj, cfg.stage, '{', '}');
    for (const std::string &block : {"block2", "block4", "block5"}) {
        std::string arr = stage_obj.empty()
                              ? ""
                              : blb_fused_extract_json_block(stage_obj, block,
                                                             '[', ']');
        if (!arr.empty()) cfg.schedules[block] = blb_fused_parse_json_ints(arr);
    }
    return cfg;
}

static inline const BlbFusedStageConfig &blb_fused_stage_config() {
    static BlbFusedStageConfig cfg;
    static std::once_flag once;
    std::call_once(once, [] { cfg = blb_load_fused_stage_config_once(); });
    return cfg;
}

static inline bool blb_fused_stage_enabled_for_block(const char *block,
                                                     int layer_id) {
    std::string b(block ? block : "");
    std::string upper = b;
    std::transform(upper.begin(), upper.end(), upper.begin(),
                   [](unsigned char c) { return (char)std::toupper(c); });
    const std::string direct_env = "BLB_FUSED_" + upper;
    int forced = blb_fused_env_tristate(direct_env.c_str());
    if (forced >= 0) return forced != 0;
    const std::string stage_env = "BLB_FUSED_STAGE_" + upper;
    forced = blb_fused_env_tristate(stage_env.c_str());
    if (forced >= 0) return forced != 0;
    forced = blb_fused_env_tristate("BLB_FUSED_STAGE");
    if (forced >= 0) return forced != 0;

    const auto &cfg = blb_fused_stage_config();
    auto it = cfg.schedules.find(b);
    if (it == cfg.schedules.end()) return false;
    const auto &schedule = it->second;
    if (layer_id < 0 || schedule.empty()) return false;
    if (layer_id >= (int)schedule.size()) return schedule.back() != 0;
    return schedule[layer_id] != 0;
}

static inline bool blb_fused_block2_enabled(int layer_id) {
    return blb_fused_stage_enabled_for_block("block2", layer_id);
}

static inline bool blb_fused_block4_enabled(int layer_id) {
    return blb_fused_stage_enabled_for_block("block4", layer_id);
}

static inline bool blb_fused_block5_enabled(int layer_id) {
    return blb_fused_stage_enabled_for_block("block5", layer_id);
}

#endif // BLB_FUSED_STAGE_CONFIG_H__
