#ifndef BERT_H__
#define BERT_H__

#include <fstream>
#include <iostream>
#include <thread>
#include <math.h>
#include <cstdlib>
#include <string>
// #include "linear.h"
#include "linear_ckks.h"
#include "nonlinear.h"

#define NL_NTHREADS 32
#define NL_ELL 37

#define GELU_ELL 20
#define GELU_SCALE 11
#define NL_SCALE 12
#define NUM_CLASS 2

static inline int blb_env_int(const char *name, int fallback) {
    const char *env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') return fallback;
    char *end = nullptr;
    long value = std::strtol(env, &end, 10);
    if (end == env) return fallback;
    return (int)value;
}

static inline double blb_env_double(const char *name, double fallback) {
    const char *env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') return fallback;
    char *end = nullptr;
    double value = std::strtod(env, &end);
    if (end == env) return fallback;
    return value;
}

static inline int blb_nonlinear_counter_threads_header() {
    return 64;
}

static inline int blb_mpc_ext_ell(int bitwidth) {
    int ell_ext = blb_env_int("BLB_MPC_EXT_ELL", 64);
    if (ell_ext < bitwidth) ell_ext = bitwidth;
    if (ell_ext > 64) ell_ext = 64;
    return ell_ext;
}

static inline int blb_block12_ell() {
    return blb_env_int("BLB_BLOCK12_ELL",
                       blb_env_int("BLB_LN2_BLOCK2_ELL", 26));
}

static inline int blb_block12_scale() {
    return blb_env_int("BLB_BLOCK12_SCALE",
                       blb_env_int("BLB_LN2_BLOCK2_SCALE", 10));
}

static inline int blb_block23_ell() {
    return blb_env_int("BLB_BLOCK23_ELL",
                       blb_env_int("BLB_BLOCK2_OUT_ELL", 20));
}

static inline int blb_block23_scale() {
    return blb_env_int("BLB_BLOCK23_SCALE",
                       blb_env_int("BLB_BLOCK2_OUT_SCALE", 11));
}

static inline int blb_block34_ell() {
    return blb_env_int("BLB_BLOCK34_ELL", 40);
}

static inline int blb_block34_scale() {
    return blb_env_int("BLB_BLOCK34_SCALE", 13);
}

static inline int blb_ln2_block2_ell() {
    return blb_block12_ell();
}

static inline int blb_ln2_block2_scale() {
    return blb_block12_scale();
}

static inline int blb_block2_out_ell() {
    return blb_block23_ell();
}

static inline int blb_block2_out_scale() {
    return blb_block23_scale();
}

// #define BERT_DEBUG
#define BERT_PERF
#define XTS
// #define BERT_SAVE_RESULTS


using namespace std;
using namespace sci;


class Bert_ckks
{
public:
    int party;
    string address;
    int port;

    sci::NetIO *io;
    double n_rounds = 0;
    double n_comm = 0;
    double ct_transfer_comm = 0;
    double ct_transfer_round = 0;
    double conversion_comm = 0;
    double conversion_round = 0;
    double other_nonlinear_comm = 0;
    double other_nonlinear_round = 0;
    double total_la = 0;
    double ct_transfer_la = 0;
    double conversion_la = 0;
    double other_nonlinear_la = 0;
    double he_compute_la = 0;
    Linear_ckks linear;
    NonLinear nonlinear;
    uint64_t poly_modulus_degree = 8192;
    bool prune;

    // BLB streaming preprocess support: ALICE-side weights are kept
    // alive in `bm`, and `streaming_preprocess` controls whether the
    // four transformer blocks lazily preprocess pp_*[layer_id] just
    // before they consume it (releasing right after) versus relying on
    // a one-shot `weights_preprocess(bm)` having pre-encoded all layers.
    // When streaming_preprocess is true, peak resident memory drops
    // from sum(pp_1..pp_4) per layer (~115 GB at BERT-base, INPUT_DIM
    // 128, BLB CKKS poly=32768) to max(pp_1..pp_4) (~38 GB), at the
    // cost of one CKKS encode pass per block.
    BertModel bm;
    bool weights_loaded = false;
    bool streaming_preprocess = true;
    std::vector<uint64_t> softmax_mask_share;
    bool has_softmax_mask = false;

    Bert_ckks(int party, int port, string address);
    ~Bert_ckks();
    Bert_ckks();

    inline uint64_t get_comm(){
        uint64_t total_comm = io->counter;
        for(int i = 0; i < blb_nonlinear_counter_threads_header(); i++){
            total_comm += nonlinear.iopackArr[i]->get_comm();
        }
        uint64_t ret_comm = total_comm - n_comm;
        n_comm = total_comm;
        return ret_comm;
    }

    inline uint64_t get_round(){
        uint64_t total_round = io->num_rounds;
        uint64_t tmp = 0;
        for(int i = 0; i < blb_nonlinear_counter_threads_header(); i++){
            tmp = max(tmp, nonlinear.iopackArr[i]->get_rounds());
        }
        total_round += tmp;
        uint64_t ret_round = total_round - n_rounds;
        n_rounds = total_round;
        return ret_round;
    }

    vector<vector<HE_CKKS::scalar_t>> ckks_to_mpc(vector<Plaintext> pts, int degree, uint64_t Q, int bit_out, int s_out, HE_CKKS* he, bool half=false);

    // size是slot_num
    vector<Plaintext> mpc_to_ckks(vector<vector<HE_CKKS::scalar_t>> input, int slot, uint64_t Q, int bit_out, int s_in, int s_out, HE_CKKS* he,bool half=false, int encode_ell_override=-1, bool known_nonnegative_msb=false);
    
    FixArray element_wise_square(int32_t dim, FixArray input);

    FixArray div_batch_he(const FixArray& nm, const FixArray& dn, int batch_dn_size, int l_out, int s_out, bool normalized_dn = false);

    FixArray div_batch_he_V2(const FixArray& nm, const FixArray& dn, int batch_dn_size, int l_out, int s_out, bool normalized_dn = false);

    FixArray element_wise_mul(FixArray x, FixArray y, bool avoid_slot0 = false);

    FixArray element_wise_square_bfv(int32_t dim, FixArray input);

    // ------------------------------------------------------------------
    // layer_norm_nonlinear (Phase 4b-A2 follow-up):
    //
    // Computes 1/std broadcast and produces the (gamma, beta) shares the
    // downstream HE-side ``layer_norm_part2_*`` consumes. When
    // ``gamma`` / ``beta`` are non-null, ALICE encodes the FULL gamma /
    // beta values into ``result["w"]`` / ``result["b"]`` (BOB stores 0,
    // because the BLB fused-LN-x-Linear protocol only encodes ALICE's
    // weights into the SEAL plaintexts inside ``layer_norm_part2_*``);
    // when both are null the function falls back to the legacy
    // single-block-benchmark behaviour (each party privately puts ``1``)
    // for backwards compatibility with the existing test scaffolding.
    //
    // ``gamma`` / ``beta`` are size ``COMMON_DIM`` (= 768 for BERT-base)
    // and at fixed-point scale ``input["x_flat_avg"].s``.
    // ------------------------------------------------------------------
    map<char*,FixArray> layer_norm_nonlinear(
        map<char*,FixArray> input,
        const std::vector<uint64_t> *gamma = nullptr,
        const std::vector<uint64_t> *beta = nullptr,
        bool skip_sqrt = false,
        bool feature_major_layout = false,
        int feature_slot_count = 0);

    vector<vector<HE_CKKS::scalar_t>> layer_norm_part2_attention(std::map<char*,FixArray> input, int layer_id = 0);

    std::map<char*,FixArray> gelu_part1(uint64_t *x, int num_ops, int bitwidth, int s);

    FixArray gelu_nonlinear(std::map<char*,FixArray> input);
    // my softmax
    FixArray softmax_ot(FixArray input);

    FixArray softmax_he(FixArray input);

    vector<FixArray> softmax_fix_he(int party, FixArray x, FPMath* fpmath[],
                                    const BoolArray* valid_mask = nullptr);

    FixArray exp_he(const FixArray &x, int exp_iters = 6);

    vector<Plaintext> eval_gelu_poly_old(FixArray x);

    vector<Ciphertext> eval_gelu_poly(vector<Ciphertext> x, HE_CKKS* he, int layer_id = 0);
    vector<Ciphertext> ct_ct_mul_blb(vector<Ciphertext> x,vector<Ciphertext> y, HE_CKKS* he);
    vector<Ciphertext> ct_ct_mul_powerformer(vector<Ciphertext> x,vector<Ciphertext> y, HE_CKKS* he);
    std::map<char*,FixArray> Softmax_v_linear_layer_norm_part1(
        FixArray input, int layer_id);
    std::map<char*,FixArray> Softmax_v_linear_layer_norm_part1(
        FixArray input, int layer_id, const FixArray* v_input);
    std::map<char*,FixArray> Softmax_v_linear_layer_norm_part1(
        FixArray input, int layer_id, const FixArray* v_input,
        const FixArray* residual_input);
    std::map<char*,FixArray> ln_part2_linear3_gelu_part1(std::map<char*,FixArray> input, int layer_id = 0);
    std::map<char*,FixArray> linear4_add_layernorm_part1(
        FixArray input, int layer_id,
        const FixArray* ffn_residual_input = nullptr);
	void mp2ml_test();

    // ------------------------------------------------------------------
    // Phase 4d driver
    // ------------------------------------------------------------------
    // One BLB transformer block. Consumes the (x_flat_avg, sigma_flat)
    // state produced by the previous block's LN_part1 (i.e., the
    // pre-LN tensor split into x - mean and variance), applies the LN
    // that precedes QKV using ``prev_ln_gamma`` / ``prev_ln_beta``.
    // In the BLB block naming used here, Block5 ends at the GeLU output.
    // The following FFN2 + residual + next-LayerNorm-part1 is the bridge
    // that prepares layer_id+1 Block1's (x_flat_avg, sigma_flat) state.
    //
    // ``prev_ln_gamma`` / ``prev_ln_beta`` size COMMON_DIM (= 768).
    // ``prev_ln_*`` may be nullptr on BOB (BOB does not hold model
    // weights); see ``layer_norm_nonlinear`` for how that path is
    // handled.
    std::map<char*,FixArray> transformer_block_one(
        int layer_id,
        std::map<char*,FixArray> input,
        const std::vector<uint64_t>* prev_ln_gamma,
        const std::vector<uint64_t>* prev_ln_beta);

    // Reveal helper for diagnostics (BLB_CKKS_DEBUG_DUMP=1). ALICE sends
    // her share to BOB which combines and prints abs-max / mean / first
    // few elements as float values.
    void debug_reveal_stats(const FixArray& arr, const std::string& tag,
                            int offset = 0, int count = 8);

    // End-to-end inference driver: load real input + mask, build the
    // synthetic initial (x_flat_avg, sigma_flat) state for layer 0
    // (identity LN: gamma=1, beta=0, sigma_var=1 so the fused LN x
    // Linear_1 in layer 0 reduces to ``Linear_1(h_0)``), iterate the
    // 12 transformer blocks, and emit the post-loop state. Pooler /
    // classifier / argmax are TODO (Phase 4d step E).
    //
    // ``input_dir`` is expected to contain ``inputs_<i>_data.txt`` and
    // ``inputs_<i>_mask.txt`` produced by ``scripts/hf_to_blb.py`` (we
    // currently always read sample 0). Path resolution mirrors
    // ``ckks_bert_basic.cpp::Bert_ckks::Bert_ckks``: defaults to a
    // workspace-relative path, overridable via BLB_INPUT_DIR.
    void run_inference_loop(const std::string& input_dir, int sample_id = 0);
};

#endif
