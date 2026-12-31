#ifndef BERT_UTILS_H
#define BERT_UTILS_H

#include <fstream>
#include <iostream>
#include <thread>
#include <math.h>
#include <vector>
#include <sstream>

using namespace std;


struct BertModel {

    // Attention
    vector<vector<vector<vector<uint64_t>>>> w_q;
    vector<vector<vector<vector<uint64_t>>>> w_k;
    vector<vector<vector<vector<uint64_t>>>> w_v;
    vector<vector<vector<uint64_t>>> w_o;
    vector<vector<vector<uint64_t>>> w_i_1;
    vector<vector<vector<uint64_t>>> w_i_2;

    vector<vector<vector<uint64_t>>> b_q;
    vector<vector<vector<uint64_t>>> b_k;
    vector<vector<vector<uint64_t>>> b_v;
    vector<vector<uint64_t>> b_o;
    vector<vector<uint64_t>> b_i_1;
    vector<vector<uint64_t>> b_i_2;

    // Layer Norm
    vector<vector<uint64_t>> w_ln_1;
    vector<vector<uint64_t>> b_ln_1;

    vector<vector<uint64_t>> w_ln_2;
    vector<vector<uint64_t>> b_ln_2;

    // Pooling
    vector<vector<uint64_t>> w_p;
    vector<uint64_t> b_p;

    // Classification
    vector<vector<uint64_t>> w_c;
    vector<uint64_t> b_c;

    // Per-linear fixed-point scales emitted by scripts/hf_to_blb.py.
    // Rows: 0=QKV, 1=attention.output, 2=intermediate, 3=output.
    // Columns: transformer layer id.
    vector<vector<int>> x_scale;
    vector<vector<int>> w_scale;
    vector<vector<int>> b_scale;
};

// Architecture parameters describing a (BERT-style) model checkpoint sitting
// on disk. The exporter in scripts/hf_to_blb.py emits files whose dimensions
// match these fields. ``read_qkv_weights`` / ``read_qkv_bias`` need ``hidden``
// and ``head_dim`` to know how many lines comprise one head's slice of a Q/K/V
// matrix; ``load_model`` uses ``num_layers`` to size the BertModel arrays and
// ``inter`` for the intermediate-layer bias length.
struct BertConfig {
    int num_layers;     // 12 for bert-base, 24 for bert-large
    int hidden;         // 768 for bert-base, 1024 for bert-large
    int num_heads;      // 12 / 16
    int head_dim;       // hidden / num_heads (typically 64)
    int inter;          // 4 * hidden
    int max_seq_len;    // 128 in this codebase
    int num_class;      // task-dependent, e.g. 2 for MRPC

    static BertConfig bert_base(int num_class = 2) {
        return BertConfig{
            /*num_layers=*/12, /*hidden=*/768, /*num_heads=*/12, /*head_dim=*/64,
            /*inter=*/3072, /*max_seq_len=*/128, /*num_class=*/num_class};
    }
    static BertConfig bert_large(int num_class = 2) {
        return BertConfig{
            /*num_layers=*/24, /*hidden=*/1024, /*num_heads=*/16, /*head_dim=*/64,
            /*inter=*/4096, /*max_seq_len=*/128, /*num_class=*/num_class};
    }
};

vector<vector<uint64_t>> read_data(const string& filename);
vector<uint64_t> read_bias(const string& filename, int output_dim);

// New, parameterized signatures (preferred). The default arguments preserve
// historical (BERT-base) behaviour so existing callers compile unchanged.
vector<vector<vector<uint64_t>>> read_qkv_weights(const string& filename,
                                                  int hidden = 768);
vector<vector<uint64_t>> read_qkv_bias(const string& filename,
                                       int head_dim = 64);

// Preferred: load a checkpoint described by an explicit ``BertConfig``.
BertModel load_model(const string& model_dir, const BertConfig& config);

// Backwards-compatible: old callers pass only ``num_class`` and implicitly
// get the BERT-base architecture used by the rest of the codebase.
BertModel load_model(string model_dir, int num_class);

#endif
