#include "linear_ckks.h"
#include <atomic>      // std::atomic_flag for one-shot diagnostics
#include <algorithm>   // std::max/std::min for thread chunk planning
#include <cstdlib>     // std::getenv, std::stoi for BLB_CKKS_PREPROCESS_LAYERS
#include <exception>   // std::exception for OpenMP-side diagnostics
#include <fstream>     // std::ifstream for optional GeLU config detection
#include "seal/memorymanager.h"
#include "seal/util/uintarithsmallmod.h"  // seal::util::multiply_uint_mod
#include <memory>      // std::make_unique
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>    // malloc_trim
#endif

// ---------------------------------------------------------------------------
// preprocess_with_fresh_pool(...)
// ---------------------------------------------------------------------------
// Wraps `body` in a SEAL MMProfGuard that forces every Plaintext (and any
// other SEAL allocation) inside `body` to come from a single fresh
// MemoryPoolHandle::New(true). The pool is also returned so callers can
// store it alongside the produced plaintexts; that keeps the pool alive
// for the lifetime of the cache and lets a later assignment drop the cache
// and the pool together, returning the pool's arena to the OS.
//
// Without this wrapper, all SEAL Plaintexts share the single global pool,
// which only reuses freed slots of identical size; mixing pp_1 (he1
// 32768/7-prime), pp_3 (he3 32768/8-prime) and pp_4 (he4 16384/6-prime)
// fragments the global pool and makes peak RSS grow as sum(pp_i) rather
// than max(pp_i). With the wrapper, peak RSS stays at ~max(pp_i).
// ---------------------------------------------------------------------------
template <typename F>
static seal::MemoryPoolHandle preprocess_with_fresh_pool(F &&body) {
    auto pool = seal::MemoryPoolHandle::New(true);
    {
        seal::MMProfGuard guard(std::make_unique<seal::MMProfFixed>(pool));
        body();
    }
    return pool;
}

// Best-effort hint to glibc to release freed arenas back to the OS. SEAL
// pool destruction frees underlying memory via free(), but glibc's malloc
// keeps top-of-heap chunks; malloc_trim(0) walks all arenas and madvises
// unused pages back. Safe to call any time.
static inline void blb_release_to_os() {
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}

// ---------------------------------------------------------------------------
// w_uint_to_double(...)
// ---------------------------------------------------------------------------
// BertModel weights/biases are stored as ``uint64_t`` carrying signed
// fixed-point integers at the per-linear scales emitted by ``hf_to_blb.py``.
// Uniform exports use 12 everywhere; protocol exports use rows from
// w_scale.txt / b_scale.txt. The CKKS pipeline encodes plaintexts with
// ``encoder->encode(double_vec, delta=2^he_scale, pt)`` which expects
// ``double_vec[i]`` to be the *real-valued* weight (delta supplies the
// scaling). Pushing the raw uint64 (or using the wrong scale) into the
// double vector changes the model being evaluated, multiplying the
// downstream ciphertext by 2^12 = 4096 per plaintext-multiplication.
//
// This helper performs the correct (signed-extend, divide-by-2^s)
// conversion that every weight/bias plaintext-encode site in the CKKS
// linear preprocessing should use.
// ---------------------------------------------------------------------------
namespace {
inline double w_uint_to_double(uint64_t v, int scale = 12) {
    return (double)((int64_t)v) * std::ldexp(1.0, -scale);
}

inline int blb_get_scale(const vector<vector<int>> &tbl, int row,
                         int layer_id, int fallback = 12) {
    if (row < 0 || row >= (int)tbl.size()) return fallback;
    if (layer_id < 0 || layer_id >= (int)tbl[row].size()) return fallback;
    return tbl[row][layer_id];
}

inline bool blb_opt_he12_enabled() {
    const char *env = std::getenv("BLB_OPT_HE12");
    if (env && env[0] && env[0] != '0') return true;
    env = std::getenv("BLB_OPT_HE_BLOCK12");
    return env && env[0] && env[0] != '0';
}

inline bool blb_block2_strict_graph_enabled() {
    const char *env = std::getenv("BLB_BLOCK2_STRICT_GRAPH");
    if (env && env[0]) return env[0] != '0';
    return blb_opt_he12_enabled();
}

inline bool blb_layerwise_gelu_enabled_local() {
    const char *env = std::getenv("BLB_ENABLE_LAYERWISE_GELU");
    if (env && env[0]) return env[0] != '0';
    env = std::getenv("BLB_GELU_APPROX_CONFIG");
    if (env && env[0]) return true;
    env = std::getenv("BLB_APPROX_CONFIG");
    if (env && env[0]) return true;
    return false;
}

inline int blb_env_int_local(const char *name, int fallback) {
    const char *env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') return fallback;
    char *end = nullptr;
    long value = std::strtol(env, &end, 10);
    if (end == env) return fallback;
    return (int)value;
}

inline bool blb_env_flag_local(const char *name) {
    const char *env = std::getenv(name);
    return env && env[0] && env[0] != '0';
}

inline bool blb_he_internal_debug_dump_enabled() {
    return blb_env_flag_local("BLB_HE_INTERNAL_DEBUG_DUMP") ||
           blb_env_flag_local("BLB_CKKS_HE_INTERNAL_DEBUG");
}

inline int blb_omp_max_threads_local() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

inline int blb_he_core_threads_for(const char *specific_env,
                                   int work_items,
                                   int fallback = -1) {
    int requested = fallback > 0 ? fallback : blb_omp_max_threads_local();
    if (specific_env && std::getenv(specific_env)) {
        requested = blb_env_int_local(specific_env, requested);
    } else if (std::getenv("BLB_HE_CORE_THREADS")) {
        requested = blb_env_int_local("BLB_HE_CORE_THREADS", requested);
    } else if (std::getenv("BLB_LOCAL_THREADS")) {
        requested = blb_env_int_local("BLB_LOCAL_THREADS", requested);
    }
    const int cap = blb_env_int_local("BLB_HE_CORE_MAX_THREADS", 64);
    if (requested < 1) requested = 1;
    if (cap > 0 && requested > cap) requested = cap;
    if (work_items > 0 && requested > work_items) requested = work_items;
    return requested;
}

inline int blb_he_core_final_chunks_for(const char *specific_env,
                                        const char *generic_env,
                                        int output_count,
                                        int units_per_output) {
    if (units_per_output <= 1) return 1;
    const int outputs = std::max(1, output_count);
    int max_threads =
        blb_env_int_local("BLB_HE_CORE_MAX_THREADS",
                          blb_omp_max_threads_local());
    if (max_threads <= 0) max_threads = blb_omp_max_threads_local();
    int chunks = (max_threads + outputs - 1) / outputs;
    chunks = std::max(1, std::min(units_per_output, chunks));

    if (specific_env && std::getenv(specific_env)) {
        chunks = blb_env_int_local(specific_env, chunks);
    } else if (generic_env && std::getenv(generic_env)) {
        chunks = blb_env_int_local(generic_env, chunks);
    } else if (std::getenv("BLB_COL_BSGS_FINAL_CHUNKS")) {
        chunks = blb_env_int_local("BLB_COL_BSGS_FINAL_CHUNKS", chunks);
    }
    return std::max(1, std::min(units_per_output, chunks));
}

inline bool blb_use_mhp_all_qk_layout(const FCMetadata &data) {
    const char *env_disable = std::getenv("BLB_DISABLE_MHP_ALL_QK");
    if (env_disable && env_disable[0] && env_disable[0] != '0') return false;
    return data.image_size == 128
        && data.filter_w == 64
        && (data.slot_count == 16384 || data.slot_count == 8192)
        && (PACKING_NUM == 12 || PACKING_NUM == 16)
        && ((PACKING_NUM == 12 ? 16 : PACKING_NUM) * data.filter_w)
               % (data.slot_count / data.image_size) == 0;
}

inline int blb_mhp_all_virtual_heads() {
    return PACKING_NUM == 12 ? 16 : PACKING_NUM;
}

inline int blb_mhp_all_blocks_per_ct(const FCMetadata &data) {
    return data.slot_count / data.image_size;
}

inline int blb_mhp_all_qkv_cts_per_kind(const FCMetadata &data) {
    return blb_mhp_all_virtual_heads() * data.filter_w
           / blb_mhp_all_blocks_per_ct(data);
}

inline int blb_mhp_all_qk_cts(const FCMetadata &data) {
    return PACKING_NUM * data.image_size / blb_mhp_all_blocks_per_ct(data);
}
}

// ---------------------------------------------------------------------------
// per_half_mask_pair(he, parms_id, k, scale_log2)
// ---------------------------------------------------------------------------
// Build the {mask_no_wrap, mask_wrap} plaintext pair that emulates BFV's
// `rotate_rows` (per-half cyclic rotation) on top of CKKS's `rotate_vector`
// (global cyclic rotation over `slot_count` slots).
//
// Background: BLB §5.1 packs two attention heads back-to-back per ciphertext
// (Multi-Head Packing, MHP):
//
//      slots [0,         half_slot)  -> head 2*p
//      slots [half_slot, slot_count) -> head 2*p+1
//
// The BFV-BOLT BSGS algorithms were written assuming that some rotations
// happen *within each half independently* (BFV's `rotate_rows` does exactly
// that). CKKS's `rotate_vector` is a *global* cyclic shift across all
// slot_count slots, so a direct primitive replacement can cross the half
// boundary.
//
// For Q/K/V ct-pt BSGS we avoid runtime ciphertext masks: the boundary choice
// is absorbed into the plaintext weight packing, so the hot path is just
// global rotate_vector + ct-pt multiply + one rescale. The helpers below are
// still used by other CKKS BSGS paths that need to emulate rotate_rows after
// ciphertext values are already formed.
//
// Per-half rotate by k can be expressed as
//
//      result[s] = ct[ (s_in_half + k) mod half_slot
//                       + (s_in_half >= half_slot ? half_slot : 0) ]
//
// which equals
//
//      result = mask_no_wrap * rotate_vector(ct, k_eff)
//             + mask_wrap    * rotate_vector(ct, k_eff - half_slot)
//
// with k_eff = ((k mod half_slot) + half_slot) mod half_slot,
// mask_no_wrap[s] = 1 iff (s mod half_slot) + k_eff <  half_slot,
// mask_wrap[s]    = 1 iff (s mod half_slot) + k_eff >= half_slot.
//
// CKKS cannot encode sharp sparse masks accurately at scale=1.0, so callers
// that still need these helpers must either compensate the mask scale in their
// plaintext data or pay an explicit rescale.
// ---------------------------------------------------------------------------
namespace blb_bsgs_helpers {

static constexpr int kCoeffMaskScaleLog = 14;
static constexpr int kGiantMaskRescaleLog = 60;

// Build {mask_no_wrap, mask_wrap} plaintexts for per-half rotation by k_eff.
static inline void build_per_half_masks(
    HE_CKKS *he, const seal::parms_id_type &parms_id, int k_eff,
    Plaintext &pt_no_wrap, Plaintext &pt_wrap) {
    const int slot_count = (int)he->num_slots;
    const int half_slot  = slot_count / 2;
    const double coeff_mask_scale = std::pow(2.0, kCoeffMaskScaleLog);
    const double effective_one = 1.0 / coeff_mask_scale;
    std::vector<double> v_no_wrap(slot_count, 0.0);
    std::vector<double> v_wrap   (slot_count, 0.0);
    for (int s = 0; s < slot_count; ++s) {
        int s_in = s % half_slot;
        if (s_in + k_eff <  half_slot) v_no_wrap[s] = effective_one;
        if (s_in + k_eff >= half_slot) v_wrap[s]    = effective_one;
    }
    he->encoder->encode(v_no_wrap, parms_id, coeff_mask_scale, pt_no_wrap);
    he->encoder->encode(v_wrap,    parms_id, coeff_mask_scale, pt_wrap);
}

// Source-side masks for per-half rotation by k_eff. Slots with
// s_in >= k_eff can use rotate_vector(k_eff); slots with s_in < k_eff need the
// wrap branch rotate_vector(k_eff - half_slot).
static inline void build_per_half_source_masks(
    HE_CKKS *he, const seal::parms_id_type &parms_id, int k_eff,
    Plaintext &pt_no_wrap, Plaintext &pt_wrap) {
    const int slot_count = (int)he->num_slots;
    const int half_slot  = slot_count / 2;
    const double mask_scale = std::pow(2.0, kGiantMaskRescaleLog);
    std::vector<double> v_no_wrap(slot_count, 0.0);
    std::vector<double> v_wrap   (slot_count, 0.0);
    for (int s = 0; s < slot_count; ++s) {
        int s_in = s % half_slot;
        if (s_in >= k_eff) v_no_wrap[s] = 1.0;
        if (s_in <  k_eff) v_wrap[s]    = 1.0;
    }
    he->encoder->encode(v_no_wrap, parms_id, mask_scale, pt_no_wrap);
    he->encoder->encode(v_wrap,    parms_id, mask_scale, pt_wrap);
}

static inline void build_per_half_masks_plain_scaled(
    HE_CKKS *he, const seal::parms_id_type &parms_id, int k_eff,
    int scale_log, Plaintext &pt_no_wrap, Plaintext &pt_wrap) {
    const int slot_count = (int)he->num_slots;
    const int half_slot  = slot_count / 2;
    const double mask_scale = std::pow(2.0, scale_log);
    std::vector<double> v_no_wrap(slot_count, 0.0);
    std::vector<double> v_wrap   (slot_count, 0.0);
    for (int s = 0; s < slot_count; ++s) {
        int s_in = s % half_slot;
        if (s_in + k_eff <  half_slot) v_no_wrap[s] = 1.0;
        if (s_in + k_eff >= half_slot) v_wrap[s]    = 1.0;
    }
    he->encoder->encode(v_no_wrap, parms_id, mask_scale, pt_no_wrap);
    he->encoder->encode(v_wrap,    parms_id, mask_scale, pt_wrap);
}

static inline void build_per_half_masks_plain(
    HE_CKKS *he, const seal::parms_id_type &parms_id, int k_eff,
    Plaintext &pt_no_wrap, Plaintext &pt_wrap) {
    build_per_half_masks_plain_scaled(
        he, parms_id, k_eff, kCoeffMaskScaleLog, pt_no_wrap, pt_wrap);
}

static inline void build_dense_one_mask_plain(
    HE_CKKS *he, const seal::parms_id_type &parms_id, Plaintext &pt) {
    const int slot_count = (int)he->num_slots;
    const double mask_scale = std::pow(2.0, kCoeffMaskScaleLog);
    std::vector<double> v(slot_count, 1.0);
    he->encoder->encode(v, parms_id, mask_scale, pt);
}

static inline void build_dense_one_mask_scaled(
    HE_CKKS *he, const seal::parms_id_type &parms_id, int scale_log,
    Plaintext &pt) {
    const int slot_count = (int)he->num_slots;
    const double mask_scale = std::pow(2.0, scale_log);
    std::vector<double> v(slot_count, 1.0);
    he->encoder->encode(v, parms_id, mask_scale, pt);
}

// Apply per-half rotation by k slots to ct (rotate each half independently).
// Mutates ct in place. Costs 0 modulus levels (mask scale=1).
static inline void rotate_within_each_half_inplace(
    HE_CKKS *he, Ciphertext &ct, int k) {
    const int slot_count = (int)he->num_slots;
    const int half_slot  = slot_count / 2;
    int k_eff = ((k % half_slot) + half_slot) % half_slot;
    if (k_eff == 0) return;  // identity

    Plaintext pt_no_wrap, pt_wrap;
    build_per_half_masks(he, ct.parms_id(), k_eff, pt_no_wrap, pt_wrap);

    Ciphertext rot_a, rot_b;
    double old_scale = ct.scale();
    he->evaluator->rotate_vector(ct, k_eff,             *(he->gal_keys), rot_a);
    he->evaluator->rotate_vector(ct, k_eff - half_slot, *(he->gal_keys), rot_b);
    he->evaluator->multiply_plain_inplace(rot_a, pt_no_wrap);
    he->evaluator->multiply_plain_inplace(rot_b, pt_wrap);
    rot_a.scale() = old_scale;
    rot_b.scale() = old_scale;
    he->evaluator->add(rot_a, rot_b, ct);
    ct.scale() = old_scale;
}

// Variant that uses precomputed masks (for hot loops where the caller has
// pre-built masks at the right parms_id). Mutates ct in place.
static inline void rotate_within_each_half_inplace_precomputed(
    HE_CKKS *he, Ciphertext &ct, int k_eff,
    const Plaintext &pt_no_wrap, const Plaintext &pt_wrap) {
    if (k_eff == 0) return;
    const int slot_count = (int)he->num_slots;
    const int half_slot  = slot_count / 2;
    Ciphertext rot_a, rot_b;
    double old_scale = ct.scale();
    he->evaluator->rotate_vector(ct, k_eff,             *(he->gal_keys), rot_a);
    he->evaluator->rotate_vector(ct, k_eff - half_slot, *(he->gal_keys), rot_b);
    he->evaluator->multiply_plain_inplace(rot_a, pt_no_wrap);
    he->evaluator->multiply_plain_inplace(rot_b, pt_wrap);
    rot_a.scale() = old_scale;
    rot_b.scale() = old_scale;
    he->evaluator->add(rot_a, rot_b, ct);
    ct.scale() = old_scale;
}

static inline void rotate_within_each_half_source_mask_inplace_precomputed(
    HE_CKKS *he, Ciphertext &ct, int k_eff,
    const Plaintext &pt_no_wrap_src, const Plaintext &pt_wrap_src) {
    if (k_eff == 0) return;
    const int slot_count = (int)he->num_slots;
    const int half_slot  = slot_count / 2;
    double old_scale = ct.scale();

    Ciphertext src_no_wrap = ct;
    Ciphertext src_wrap = ct;
    he->evaluator->multiply_plain_inplace(src_no_wrap, pt_no_wrap_src);
    he->evaluator->multiply_plain_inplace(src_wrap, pt_wrap_src);

    Ciphertext rot_a, rot_b;
    he->evaluator->rotate_vector(src_no_wrap, k_eff,             *(he->gal_keys), rot_a);
    he->evaluator->rotate_vector(src_wrap,    k_eff - half_slot, *(he->gal_keys), rot_b);
    he->evaluator->add(rot_a, rot_b, ct);
    he->evaluator->rescale_to_next_inplace(ct);
    ct.scale() = old_scale;
}

static inline void rotate_within_each_half_lifted_inplace_precomputed(
    HE_CKKS *he, Ciphertext &ct, int k_eff,
    const Plaintext &pt_no_wrap, const Plaintext &pt_wrap) {
    if (k_eff == 0) return;
    const int slot_count = (int)he->num_slots;
    const int half_slot  = slot_count / 2;
    Ciphertext rot_a, rot_b;
    he->evaluator->rotate_vector(ct, k_eff,             *(he->gal_keys), rot_a);
    he->evaluator->rotate_vector(ct, k_eff - half_slot, *(he->gal_keys), rot_b);
    he->evaluator->multiply_plain_inplace(rot_a, pt_no_wrap);
    he->evaluator->multiply_plain_inplace(rot_b, pt_wrap);
    he->evaluator->add(rot_a, rot_b, ct);
}

// Returns true iff env BLB_DISABLE_PER_HALF_ROT is set to a non-zero value.
// Default behavior is per-half ON (the fix), so the env disables it.
static inline bool per_half_disabled() {
    const char *env = std::getenv("BLB_DISABLE_PER_HALF_ROT");
    return env && env[0] && env[0] != '0';
}

}  // namespace blb_bsgs_helpers


vector<Plaintext> Linear_ckks::generate_cross_packing_masks(HE_CKKS* he, const FCMetadata &data) {
    vector<Plaintext> result(data.image_size * 2);
    #pragma omp parallel for num_threads(64)
    for (int i = 0; i < data.image_size; i++) {
        vector<double> mask1(data.slot_count, 0ULL);
        vector<double> mask2(data.slot_count, 0ULL);
        for (int k = 0; k < data.image_size - i; k++) {
            mask1[k + (i * data.image_size) % (data.slot_count / 2)] = 1;
            mask1[k + data.slot_count / 2 + (i * data.image_size) % (data.slot_count / 2)] = 1;
        }
        for (int k = data.image_size - i; k < data.image_size; k++) {
            mask2[k + (i * data.image_size) % (data.slot_count / 2)] = 1;
            mask2[k + data.slot_count / 2 + (i * data.image_size) % (data.slot_count / 2)] = 1;
        }
        Plaintext pt1, pt2;
        he->encoder->encode(mask1, pow(2,he->he_scale), pt1);
        he->encoder->encode(mask2, pow(2,he->he_scale), pt2);
        result[i] = pt1;
        result[i + data.image_size] = pt2;
    }
    return result;
}

PreprocessParams_1 Linear_ckks::params_preprocessing_ct_ct(
    HE_CKKS* he,
    vector<vector<vector<uint64_t>>> w_q,
    vector<vector<vector<uint64_t>>> w_k,
    vector<vector<vector<uint64_t>>> w_v,
    vector<vector<uint64_t>> b_q,
    vector<vector<uint64_t>> b_k,
    vector<vector<uint64_t>> b_v,
    const FCMetadata &data,
    int weight_scale,
    int bias_scale,
    int layer_id
){
    PreprocessParams_1 pp;

    cout << "filter.h, filter.w:" << data.filter_h << "," << data.filter_w << endl;
    cout << "[BLB scales] pp_1 QKV weight_scale=" << weight_scale
         << " bias_scale=" << bias_scale << endl;
    
    if (blb_use_mhp_all_qk_layout(data)) {
        cout << "[BLB MHP-ALL] preprocessing Q/K with all-head dense layout "
             << "(heads=" << PACKING_NUM
             << ", qkv_cts/kind=" << blb_mhp_all_qkv_cts_per_kind(data)
             << ", qk_cts=" << blb_mhp_all_qk_cts(data) << ")"
             << endl;
        pp.wq_pack = bert_cross_packing_single_matrix_mhp_all(
            he, w_q, data, weight_scale, layer_id);
        pp.wk_pack = bert_cross_packing_single_matrix_mhp_all(
            he, w_k, data, weight_scale, layer_id);
    } else {
        pp.wq_pack = bert_cross_packing_single_matrix(
            he, w_q, data, weight_scale, layer_id);
        pp.wk_pack = bert_cross_packing_single_matrix(
            he, w_k, data, weight_scale, layer_id);
    }
    pp.wv_pack = bert_cross_packing_single_matrix(he, w_v, data,
                                                  weight_scale, layer_id);
    // cout << "OK here" << endl;
    // exit(0);
    if (blb_use_mhp_all_qk_layout(data)) {
        pp.bq_pack = bert_cross_packing_bias_mhp_all(he, b_q, data,
                                                     bias_scale, layer_id);
        pp.bk_pack = bert_cross_packing_bias_mhp_all(he, b_k, data,
                                                     bias_scale, layer_id);
    } else {
        pp.bq_pack = bert_cross_packing_bias(he, b_q, data, bias_scale,
                                             layer_id);
        pp.bk_pack = bert_cross_packing_bias(he, b_k, data, bias_scale,
                                             layer_id);
    }
    pp.bv_pack = bert_cross_packing_bias(he, b_v, data, bias_scale,
                                         layer_id);

	pp.cross_masks = generate_cross_packing_masks(he, data);

    return pp;
}

PreprocessParams_2 Linear_ckks::params_preprocessing_ct_pt(
    HE_CKKS* he,
    int32_t input_dim, 
    int32_t common_dim, 
    int32_t output_dim,
    vector<vector<uint64_t>> w,
    vector<uint64_t> b,
    const FCMetadata &data,
    int weight_scale,
    int bias_scale
){
    PreprocessParams_2 pp;
    cout << "[BLB scales] ct-pt weight_scale=" << weight_scale
         << " bias_scale=" << bias_scale
         << " filter=(" << data.filter_h << "," << data.filter_w << ")"
         << endl;
    pp.raw_w = w;
    pp.raw_b = b;
    pp.raw_weight_scale = weight_scale;
    pp.raw_bias_scale = bias_scale;

    const bool is_block4_wo =
        data.filter_h == COMMON_DIM &&
        data.filter_w == COMMON_DIM &&
        data.image_size == INPUT_DIM;
    const bool block4_colhead_input = is_block4_wo && []{
        const char *env = std::getenv("BLB_BLOCK4_WO_COLHEAD_INPUT");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    const bool block4_direct_diag = block4_colhead_input && []{
        const char *env = std::getenv("BLB_BLOCK4_WO_DIRECT_DIAG");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    if (block4_direct_diag) {
        cout << "[BLB block4 Wo] skipping legacy BSGS plaintext cache; "
             << "raw cyclic-BSGS/direct path will encode masks on demand"
             << endl;
        return pp;
    }

    vector<uint64_t *> matrix_mod_p1(common_dim);
    vector<uint64_t *> matrix_mod_p2(common_dim);

    vector<uint64_t *> matrix1(common_dim);
    vector<uint64_t *> matrix2(common_dim);
    cout << "common_dim, output_dim/2:" << common_dim << "," << output_dim/2 << endl;
    #pragma omp parallel for num_threads(128)
    for (int i = 0; i < common_dim; i++) {
        matrix_mod_p1[i] = new uint64_t[output_dim / 2];
        matrix_mod_p2[i] = new uint64_t[output_dim / 2];

        matrix1[i] = new uint64_t[output_dim / 2];
        matrix2[i] = new uint64_t[output_dim / 2];
        #pragma omp parallel for num_threads(32)
        for (int j = 0; j < output_dim / 2; j++) {
            matrix_mod_p1[i][j] = w[i][j];
            matrix_mod_p2[i][j] = w[i][j + output_dim / 2];
        }
    }
    
    pp.cross_mat_single = bert_cross_packing_single_matrix_2(
        he, matrix_mod_p1.data(), matrix_mod_p2.data(), data,
        weight_scale);
    cout << "here OK" << endl;
    pp.cross_bias_single = bert_cross_packing_bias_2(he, b.data(), data,
                                                     bias_scale);
    return pp;
}

// ---------------------------------------------------------------------------
// Streaming preprocessing helpers
// ---------------------------------------------------------------------------
// Each preprocess_* helper produces exactly one (layer, pp_index) cache
// entry; release_* drops it to free its CKKS plaintexts. They are designed
// so callers can interleave preprocess / forward / release per block, which
// keeps peak resident memory at ~max(pp_1, pp_2, pp_3, pp_4) instead of
// pp_1 + pp_2 + pp_3 + pp_4 simultaneously.
// ---------------------------------------------------------------------------

void Linear_ckks::preprocess_pp_1(BertModel &bm, int layer_id){
    // BLB attention block (Q,K,V cross-packed). he1 is the deepest CKKS
    // instance; pp_1 is the heaviest pp_* (~30 GB at poly=32768).
    FCMetadata data = (layer_id == 0) ? data_lin1_0 : data_lin1_1;
    auto pool = preprocess_with_fresh_pool([&]{
        pp_1[layer_id] = params_preprocessing_ct_ct(
            he1,
            bm.w_q[layer_id],
            bm.w_k[layer_id],
            bm.w_v[layer_id],
            bm.b_q[layer_id],
            bm.b_k[layer_id],
            bm.b_v[layer_id],
            data,
            blb_get_scale(bm.w_scale, 0, layer_id),
            blb_get_scale(bm.b_scale, 0, layer_id),
            layer_id
        );
    });
    pp_1[layer_id].pool = pool;
}

void Linear_ckks::preprocess_pp_2(BertModel &bm, int layer_id){
    // Linear-Out (attention output projection) at he2.
    auto pool = preprocess_with_fresh_pool([&]{
        const bool block4_mhp_all_enabled = []{
            const char *env = std::getenv("BLB_BLOCK4_MHP_ALL");
            return env == nullptr || env[0] == '\0' || env[0] != '0';
        }();
        const bool wo_colhead_input = block4_mhp_all_enabled && []{
            const char *env = std::getenv("BLB_BLOCK4_WO_COLHEAD_INPUT");
            return env == nullptr || env[0] == '\0' || env[0] != '0';
        }();
        std::vector<std::vector<uint64_t>> wo_colhead;
        const std::vector<std::vector<uint64_t>> *wo_weights = &bm.w_o[layer_id];
        if (wo_colhead_input) {
            wo_colhead.assign(COMMON_DIM, std::vector<uint64_t>(COMMON_DIM, 0));
            for (int col = 0; col < OUTPUT_DIM; ++col) {
                for (int h = 0; h < PACKING_NUM; ++h) {
                    const int colhead_row = col * PACKING_NUM + h;
                    const int hidden_row  = h * OUTPUT_DIM + col;
                    wo_colhead[colhead_row] = bm.w_o[layer_id][hidden_row];
                }
            }
            wo_weights = &wo_colhead;
            cout << "[BLB block4 Wo] preprocessing Wo for col*head+h input "
                 << "layout produced by softmax*V MHP" << endl;
        }
        pp_2[layer_id] = params_preprocessing_ct_pt(
            he2,
            INPUT_DIM,
            COMMON_DIM,
            COMMON_DIM,
            *wo_weights,
            bm.b_o[layer_id],
            data_lin2,
            blb_get_scale(bm.w_scale, 1, layer_id),
            blb_get_scale(bm.b_scale, 1, layer_id)
        );
    });
    pp_2[layer_id].pool = pool;
}

void Linear_ckks::preprocess_pp_3(BertModel &bm, int layer_id){
    // FFN-1 (768 -> 3072) at he3. Together with pp_4 these are the heaviest.
    auto pool = preprocess_with_fresh_pool([&]{
        pp_3[layer_id] = params_preprocessing_ct_pt(
            he3,
            INPUT_DIM,
            COMMON_DIM,
            INTER_DIM,
            bm.w_i_1[layer_id],
            bm.b_i_1[layer_id],
            data_lin3,
            blb_get_scale(bm.w_scale, 2, layer_id),
            blb_get_scale(bm.b_scale, 2, layer_id)
        );
    });
    pp_3[layer_id].pool = pool;
}

void Linear_ckks::preprocess_pp_4(BertModel &bm, int layer_id){
    // FFN-2 feeds the next LayerNorm part1, so its ct-pt preprocessing must
    // use the same Block1 bridge context as linear4_add_layernorm_part1().
    // Keep all variants on he4; otherwise legacy pp_4 can silently fall back
    // to the old Block5 context when the inline FFN2 BSGS path is disabled.
    HE_CKKS *he_bridge = he4;
    auto pool = preprocess_with_fresh_pool([&]{
        pp_4[layer_id] = params_preprocessing_ct_pt(
            he_bridge,
            INPUT_DIM,
            INTER_DIM,
            COMMON_DIM,
            bm.w_i_2[layer_id],
            bm.b_i_2[layer_id],
            data_lin4,
            blb_get_scale(bm.w_scale, 3, layer_id),
            blb_get_scale(bm.b_scale, 3, layer_id)
        );
    });
    pp_4[layer_id].pool = pool;
}

void Linear_ckks::preprocess_w_ln_pt(BertModel &bm, int layer_id){
    // Per-layer encoded LN gamma broadcast plaintexts. NOTE: in the
    // current ckks_bert.cpp these plaintexts are not consumed (the
    // fused LN x Linear fast path was disabled in favor of nonlinear
    // gamma/beta). They are still produced for parity with the BFV
    // path and as a hook for future re-enablement; they are tiny
    // compared to pp_*.
    int slot_count = he1->poly_modulus_degree/2;
    int w_length = data_lin2.image_size*COMMON_DIM;
    int64_t* w_1 = new int64_t[w_length];
    int64_t* w_2 = new int64_t[w_length];

    vector<Plaintext> pt_w_1(w_length / slot_count);
    vector<Plaintext> pt_w_2(w_length / slot_count);
    for(int j = 0; j < data_lin2.image_size; j++){
        memcpy(&w_1[j*COMMON_DIM], bm.w_ln_1[layer_id].data(), COMMON_DIM*sizeof(uint64_t));
        memcpy(&w_2[j*COMMON_DIM], bm.w_ln_2[layer_id].data(), COMMON_DIM*sizeof(uint64_t));
    }
    for(int k = 0; k < (int)pt_w_1.size(); k++){
        vector<double> tmp_1(&w_1[k*slot_count], &w_1[(k+1)*slot_count]);
        Plaintext pt_1;
        he1->encoder->encode(tmp_1, pow(2,he1->he_scale), pt_1);
        pt_w_1[k] = pt_1;

        vector<double> tmp_2(&w_2[k*slot_count], &w_2[(k+1)*slot_count]);
        Plaintext pt_2;
        he2->encoder->encode(tmp_2, pow(2,he2->he_scale), pt_2);
        pt_w_2[k] = pt_2;
    }
    w_ln_1_pt[layer_id] = pt_w_1;
    w_ln_2_pt[layer_id] = pt_w_2;
    delete[] w_1;
    delete[] w_2;
}

void Linear_ckks::preprocess_layer_misc(BertModel &bm){
    // One-shot copies of small fixed-point tensors used by nonlinear /
    // pooler / classifier paths. Cheap (~few MB total).
    w_ln_1 = bm.w_ln_1;
    b_ln_1 = bm.b_ln_1;
    w_ln_2 = bm.w_ln_2;
    b_ln_2 = bm.b_ln_2;
    w_c = bm.w_c;
    b_c = bm.b_c;
    w_p = bm.w_p;
    b_p = bm.b_p;
}

void Linear_ckks::release_pp_1(int layer_id){
    // Drops every Plaintext in pp_1[layer_id] AND the per-pp pool handle
    // stored in pp_1[layer_id].pool. Once both reach refcount 0, SEAL
    // destroys the pool and frees its arena. malloc_trim then asks glibc
    // to madvise unused top-of-heap pages back to the OS so RSS actually
    // drops.
    pp_1[layer_id] = PreprocessParams_1{};
    blb_release_to_os();
}
void Linear_ckks::release_pp_2(int layer_id){
    pp_2[layer_id] = PreprocessParams_2{};
    blb_release_to_os();
}
void Linear_ckks::release_pp_3(int layer_id){
    pp_3[layer_id] = PreprocessParams_2{};
    blb_release_to_os();
}
void Linear_ckks::release_pp_4(int layer_id){
    pp_4[layer_id] = PreprocessParams_2{};
    blb_release_to_os();
}
void Linear_ckks::release_w_ln_pt(int layer_id){
    w_ln_1_pt[layer_id].clear();
    w_ln_1_pt[layer_id].shrink_to_fit();
    w_ln_2_pt[layer_id].clear();
    w_ln_2_pt[layer_id].shrink_to_fit();
}

void Linear_ckks::weights_preprocess(BertModel &bm){
    // Eager (legacy) variant: preprocess every layer's every pp_* up
    // front. Use only if you have >= 12 * single-layer-peak RAM. Most
    // callers should set BLB_CKKS_STREAM_PREPROCESS=1 (the default in
    // Bert_ckks::Bert_ckks) and rely on the per-block lazy preprocess.
    //
    // BLB_CKKS_PREPROCESS_LAYERS still caps how many layers get
    // preprocessed in this eager path, useful for benchmarking subsets.
    // OpenMP parallelism inside each pp_* (via the omp pragmas in
    // bert_cross_packing_*) is left untouched; only the outer per-layer
    // loop is serial here, because running the per-layer loop in
    // parallel multiplies peak memory by num_threads.
    int max_layers = ATTENTION_LAYERS;
    if (const char* env = std::getenv("BLB_CKKS_PREPROCESS_LAYERS")) {
        try {
            int n = std::stoi(env);
            if (n > 0 && n < ATTENTION_LAYERS) {
                max_layers = n;
                std::cout << "[BLB] BLB_CKKS_PREPROCESS_LAYERS="
                          << env << " -> eagerly preprocessing only "
                          << max_layers << "/" << ATTENTION_LAYERS
                          << " layers" << std::endl;
            }
        } catch (...) {
            // Invalid value, fall back to ATTENTION_LAYERS.
        }
    }
    for(int i = 0; i < max_layers; i++){
        cout << "Preprocessing layer " << i << endl;
        preprocess_pp_1(bm, i);
        cout << "pp_1 done" << endl;
        preprocess_pp_2(bm, i);
        cout << "pp_2 done" << endl;
        preprocess_pp_3(bm, i);
        cout << "pp_3 done" << endl;
        preprocess_pp_4(bm, i);
        cout << "pp_4 done" << endl;
        preprocess_w_ln_pt(bm, i);
    }
    preprocess_layer_misc(bm);
}

vector<Ciphertext> Linear_ckks::linear_1(
		HE_CKKS* he,
		vector<Ciphertext> input_cts, 
		PreprocessParams_1 &pp,
		const FCMetadata &data,
		int layer_id) {

    cout << "input_cts.size: " << input_cts.size() << endl;
    const int qkv_cts_per_kind = blb_use_mhp_all_qk_layout(data)
        ? blb_mhp_all_qkv_cts_per_kind(data)
        : data.image_size * data.filter_w * PACKING_NUM / data.slot_count;
    const int qk_cts = blb_use_mhp_all_qk_layout(data)
        ? blb_mhp_all_qk_cts(data)
        : data.image_size * data.image_size * PACKING_NUM / data.slot_count;
    const int v_cts =
        data.image_size * data.filter_w * PACKING_NUM / data.slot_count;
	vector<Ciphertext> Cipher_plain_results(qkv_cts_per_kind * 2 + v_cts);
    auto start = high_resolution_clock::now();
	// Q,K,V — real-weight matmul consuming preprocessed pp.{wq,wk,wv}_pack and pp.{bq,bk,bv}_pack
    bert_cipher_plain_bsgs(
        he,
        input_cts,
        pp.wq_pack, pp.wk_pack, pp.wv_pack,
        pp.bq_pack, pp.bk_pack, pp.bv_pack,
        data,
        Cipher_plain_results,
        layer_id
    );
    cout << "attention part1 time:" << (high_resolution_clock::now() - start).count()/1e+9 << endl;
    // in bert_cipher_plain_bsgs, there is a rescale already
    #pragma omp parallel for
    for(int i=0;i<Cipher_plain_results.size();i++){
        he->evaluator->relinearize_inplace(Cipher_plain_results[i], *he->relin_keys);
    }
    cout << "scale after WX: " << log2(Cipher_plain_results[0].scale()) << endl;
    cout << "bert_cipher_plain_bsgs done" << endl;
	vector<Ciphertext> HE_result(qk_cts + v_cts);
	//QK^T
    {
        const char *env_skip_qk = std::getenv("BLB_SKIP_QK");
        const bool skip_qk = env_skip_qk && env_skip_qk[0] && env_skip_qk[0] != '0';
        if (skip_qk) {
            cout << "[BLB matmulcc] BLB_SKIP_QK=1; zero-filling QK^T debug cts" << endl;
            Ciphertext zero_ct;
            he->evaluator->sub(Cipher_plain_results[0], Cipher_plain_results[0], zero_ct);
            int n_qk = qk_cts;
            for (int i = 0; i < n_qk; i++) {
                HE_result[i] = zero_ct;
            }
        } else {
        // Opt-in BLB §5.1 MHP matmulcc implementation (default ON).
        // Set BLB_USE_LEGACY_MATMULCC=1 to fall back to the BFV-BOLT-style
        // stub kept in `bert_cipher_cipher_cross_packing` for A/B comparison.
        const char *env_legacy = std::getenv("BLB_USE_LEGACY_MATMULCC");
        const bool use_legacy = env_legacy && env_legacy[0] && env_legacy[0] != '0';
        if (use_legacy) {
            cout << "[BLB matmulcc] DISABLED via BLB_USE_LEGACY_MATMULCC=1; falling back to legacy" << endl;
            bert_cipher_cipher_cross_packing(he, data, Cipher_plain_results, HE_result);
        } else {
            bert_cipher_cipher_cross_packing_blb(
                he, data, Cipher_plain_results, HE_result, layer_id);
        }
        }
    }

    // #pragma omp parallel for
    for (int i = 0; i < v_cts; i++) {
        HE_result[qk_cts + i] =
            Cipher_plain_results[2 * qkv_cts_per_kind + i];
    }
    cout << "attention total time:" << (high_resolution_clock::now() - start).count()/1e+9 << endl;
    // exit(0);
    return HE_result;
}

vector<Ciphertext> Linear_ckks::linear_2(
    HE_CKKS* he,
    vector<Ciphertext> input_cts, 
    PreprocessParams_2 &pp,
    const FCMetadata &data
    ){
    vector<Ciphertext> Cipher_plain_results(data.image_size * data.filter_w / data.slot_count);
    const bool is_block4_wo =
        data.filter_h == COMMON_DIM &&
        data.filter_w == COMMON_DIM &&
        data.image_size == INPUT_DIM;
    const bool block4_colhead_input = is_block4_wo && []{
        const char *env = std::getenv("BLB_BLOCK4_WO_COLHEAD_INPUT");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    const bool block4_direct_diag = block4_colhead_input && []{
        const char *env = std::getenv("BLB_BLOCK4_WO_DIRECT_DIAG");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    if (block4_direct_diag) {
        if ((int)pp.raw_w.size() != data.filter_h ||
            pp.raw_w.empty() ||
            (int)pp.raw_w[0].size() != data.filter_w ||
            (int)pp.raw_b.size() != data.filter_w) {
            cerr << "[BLB block4 Wo direct] raw weights unavailable or "
                 << "dimension mismatch" << endl;
            std::exit(1);
        }
        const int L = data.image_size;
        const int slot_count = data.slot_count;
        const int blocks_per_ct = slot_count / L;
        const int blocks_per_half = slot_count / (2 * L);
        const int out_cts = data.image_size * data.filter_w / data.slot_count;
        const int in_cts = (int)input_cts.size();
        const int expected_in_cts =
            data.image_size * data.filter_h / data.slot_count;
        if (in_cts != expected_in_cts || out_cts != (int)Cipher_plain_results.size()) {
            cerr << "[BLB block4 Wo direct] unexpected ct count: in="
                 << in_cts << " expected=" << expected_in_cts
                 << " out=" << out_cts << endl;
            std::exit(1);
        }

	        auto env_int = [](const char *name, int default_value) {
	            const char *env = std::getenv(name);
	            if (!(env && env[0])) return default_value;
	            try { return std::stoi(env); } catch (...) { return default_value; }
	        };
            const bool strict_graph =
                env_int("BLB_BLOCK4_STRICT_GRAPH", 0) != 0;

	        const seal::parms_id_type pid = input_cts[0].parms_id();
	        const double in_scale = input_cts[0].scale();
	        const int weight_pt_scale_log =
	            env_int("BLB_BLOCK4_WO_WEIGHT_SCALE",
                        strict_graph ? 22 : he->he_scale);
        const double weight_pt_scale = std::pow(2.0, weight_pt_scale_log);
        const double out_scale = in_scale * weight_pt_scale;
        int num_rot = 0;
        int num_pt = 0;
        double blb_block4_wo_plain_encode_s = 0.0;
        auto t_start = high_resolution_clock::now();
#define BLB_BLOCK4_WO_TIME_ENCODE(...)                                       \
    do {                                                                     \
        auto blb_encode_start = high_resolution_clock::now();                \
        __VA_ARGS__;                                                         \
        blb_block4_wo_plain_encode_s +=                                      \
            ((high_resolution_clock::now() - blb_encode_start).count()       \
             / 1e+9);                                                        \
    } while (0)
        cout << "[BLB block4 Wo direct] feature-major ct-pt diagonal path "
             << "(no-half output): "
             << "in_scale=2^" << log2(in_scale)
             << " weight_pt=2^" << weight_pt_scale_log
             << " out_scale=2^" << log2(out_scale)
             << " in_cts=" << in_cts
             << " out_cts=" << out_cts << endl;

        const bool block4_wo_bsgs = []{
            const char *env = std::getenv("BLB_BLOCK4_WO_BSGS");
            return env == nullptr || env[0] == '\0' || env[0] != '0';
        }();
        if (block4_wo_bsgs) {
            int baby_steps = env_int("BLB_BLOCK4_WO_BSGS_BABY", 16);
            if (baby_steps <= 0 || baby_steps > blocks_per_ct) {
                cerr << "[BLB block4 Wo BSGS] invalid baby step count: "
                     << baby_steps << endl;
                std::exit(1);
            }
            const int giant_steps =
                (blocks_per_ct + baby_steps - 1) / baby_steps;
            vector<vector<Ciphertext>> giant_acc(
                out_cts, vector<Ciphertext>(giant_steps));
            vector<vector<char>> giant_init(
                out_cts, vector<char>(giant_steps, 0));
            vector<vector<Ciphertext>> baby_all(
                in_cts, vector<Ciphertext>(baby_steps));
            int num_baby_rot = 0;
            int num_giant_rot = 0;
            cout << "[BLB block4 Wo BSGS] cyclic diagonal ct-pt path: "
                 << "blocks_per_ct=" << blocks_per_ct
                 << " baby=" << baby_steps
                 << " giant=" << giant_steps << endl;

            const int baby_threads =
                blb_he_core_threads_for("BLB_BLOCK4_WO_BABY_THREADS",
                                        in_cts * baby_steps);
            const int product_segments =
                std::max(1,
                         env_int("BLB_BLOCK4_WO_PRODUCT_SEGMENTS",
                                 env_int("BLB_COL_BSGS_PRODUCT_SEGMENTS",
                                         1)));
            const int product_threads =
                blb_he_core_threads_for("BLB_BLOCK4_WO_PRODUCT_THREADS",
                                        out_cts * giant_steps *
                                            product_segments);
            const int product_reduce_threads =
                blb_he_core_threads_for(
                    "BLB_BLOCK4_WO_PRODUCT_REDUCE_THREADS",
                    out_cts * giant_steps);
            const int final_chunks =
                blb_he_core_final_chunks_for(
                    "BLB_BLOCK4_WO_FINAL_CHUNKS",
                    "BLB_COL_BSGS_FINAL_CHUNKS",
                    out_cts, giant_steps);
            const int final_threads =
                blb_he_core_threads_for("BLB_BLOCK4_WO_FINAL_THREADS",
                                        out_cts * final_chunks);
            const int final_reduce_threads =
                blb_he_core_threads_for(
                    "BLB_BLOCK4_WO_FINAL_REDUCE_THREADS", out_cts);
            cout << "[BLB HE THREADS] block4_wo_direct_bsgs"
                 << " baby_threads=" << baby_threads
                 << " product_threads=" << product_threads
                 << " product_reduce_threads=" << product_reduce_threads
                 << " final_threads=" << final_threads
                 << " final_reduce_threads=" << final_reduce_threads
                 << " in_cts=" << in_cts
                 << " out_cts=" << out_cts
                 << " baby=" << baby_steps
                 << " giant=" << giant_steps
                 << " product_segments=" << product_segments
                 << " final_chunks=" << final_chunks << endl;

            #pragma omp parallel for num_threads(baby_threads) schedule(static) reduction(+:num_baby_rot)
            for (int idx = 0; idx < in_cts * baby_steps; ++idx) {
                const int src_ct = idx / baby_steps;
                const int baby = idx % baby_steps;
                if (baby == 0) {
                    baby_all[src_ct][baby] = input_cts[src_ct];
                } else {
                    // rotate(-baby*L) moves source block b to b+baby,
                    // matching the validated direct-diagonal convention.
                    he->evaluator->rotate_vector(
                        input_cts[src_ct], -baby * L,
                        *(he->gal_keys), baby_all[src_ct][baby]);
                    num_baby_rot++;
                }
            }

            vector<vector<vector<Ciphertext>>> giant_partials(
                out_cts,
                vector<vector<Ciphertext>>(
                    giant_steps, vector<Ciphertext>(product_segments)));
            vector<vector<vector<char>>> giant_partial_init(
                out_cts,
                vector<vector<char>>(
                    giant_steps, vector<char>(product_segments, 0)));

            #pragma omp parallel for collapse(3) num_threads(product_threads) schedule(dynamic) reduction(+:num_pt, blb_block4_wo_plain_encode_s)
            for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
                for (int giant = 0; giant < giant_steps; ++giant) {
                    for (int seg = 0; seg < product_segments; ++seg) {
                        const int giant_shift_blocks = giant * baby_steps;
                        const int src_begin =
                            (seg * in_cts) / product_segments;
                        const int src_end =
                            ((seg + 1) * in_cts) / product_segments;
                        Ciphertext local_acc;
                        bool local_init = false;
                        for (int src_ct = src_begin; src_ct < src_end;
                             ++src_ct) {
                            for (int baby = 0; baby < baby_steps; ++baby) {
                                const int diag = giant_shift_blocks + baby;
                                if (diag >= blocks_per_ct) continue;

                                vector<double> mask(slot_count, 0.0);
                                int nonzero = 0;
                                for (int interm_block = 0;
                                     interm_block < blocks_per_ct;
                                     ++interm_block) {
                                    const int dst_block =
                                        (interm_block + giant_shift_blocks)
                                        % blocks_per_ct;
                                    const int out_feature =
                                        dst_ct * blocks_per_ct + dst_block;
                                    if (out_feature < 0 ||
                                        out_feature >= data.filter_w)
                                        continue;

                                    int src_block = interm_block - baby;
                                    if (src_block < 0)
                                        src_block += blocks_per_ct;
                                    const int in_feature =
                                        src_ct * blocks_per_ct + src_block;
                                    if (in_feature < 0 ||
                                        in_feature >= data.filter_h)
                                        continue;

                                    const double wv = w_uint_to_double(
                                        pp.raw_w[in_feature][out_feature],
                                        pp.raw_weight_scale);
                                    if (wv == 0.0) continue;
                                    const int base = interm_block * L;
                                    for (int row = 0; row < L; ++row)
                                        mask[base + row] = wv;
                                    nonzero++;
                                }
                                if (nonzero == 0) continue;

                                Ciphertext branch = baby_all[src_ct][baby];
                                Plaintext mask_pt;
                                BLB_BLOCK4_WO_TIME_ENCODE(
                                    he->encoder->encode(
                                        mask, pid, weight_pt_scale, mask_pt));
                                he->evaluator->multiply_plain_inplace(
                                    branch, mask_pt);
                                branch.scale() = out_scale;
                                num_pt++;
                                if (!local_init) {
                                    local_acc = branch;
                                    local_init = true;
                                } else {
                                    he->evaluator->add_inplace(local_acc,
                                                               branch);
                                    local_acc.scale() = out_scale;
                                }
                            }
                        }
                        if (local_init) {
                            giant_partials[dst_ct][giant][seg] = local_acc;
                            giant_partial_init[dst_ct][giant][seg] = 1;
                        }
                    }
                }
            }

            #pragma omp parallel for collapse(2) num_threads(product_reduce_threads) schedule(dynamic)
            for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
                for (int giant = 0; giant < giant_steps; ++giant) {
                    Ciphertext local_acc;
                    bool local_init = false;
                    for (int seg = 0; seg < product_segments; ++seg) {
                        if (!giant_partial_init[dst_ct][giant][seg])
                            continue;
                        if (!local_init) {
                            local_acc = giant_partials[dst_ct][giant][seg];
                            local_init = true;
                        } else {
                            he->evaluator->add_inplace(
                                local_acc,
                                giant_partials[dst_ct][giant][seg]);
                            local_acc.scale() = out_scale;
                        }
                    }
                    if (local_init) {
                        giant_acc[dst_ct][giant] = local_acc;
                        giant_init[dst_ct][giant] = 1;
                    }
                }
            }

            vector<vector<Ciphertext>> final_partials(
                out_cts, vector<Ciphertext>(final_chunks));
            vector<vector<char>> final_partial_init(
                out_cts, vector<char>(final_chunks, 0));
            #pragma omp parallel for collapse(2) num_threads(final_threads) schedule(dynamic) reduction(+:num_giant_rot)
            for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
                for (int chunk = 0; chunk < final_chunks; ++chunk) {
                bool dst_init = false;
                Ciphertext dst_acc;
                const int giant_begin = (chunk * giant_steps) / final_chunks;
                const int giant_end =
                    ((chunk + 1) * giant_steps) / final_chunks;
                for (int giant = giant_begin; giant < giant_end; ++giant) {
                    if (!giant_init[dst_ct][giant]) continue;
                    Ciphertext term;
                    if (giant == 0) {
                        term = giant_acc[dst_ct][giant];
                    } else {
                        he->evaluator->rotate_vector(
                            giant_acc[dst_ct][giant],
                            -giant * baby_steps * L,
                            *(he->gal_keys), term);
                        term.scale() = out_scale;
                        num_giant_rot++;
                    }
                    if (!dst_init) {
                        dst_acc = term;
                        dst_init = true;
                    } else {
                        he->evaluator->add_inplace(dst_acc, term);
                        dst_acc.scale() = out_scale;
                    }
                }
                if (dst_init) {
                    final_partials[dst_ct][chunk] = dst_acc;
                    final_partial_init[dst_ct][chunk] = 1;
                }
                }
            }

            #pragma omp parallel for num_threads(final_reduce_threads) schedule(dynamic) reduction(+:blb_block4_wo_plain_encode_s)
            for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
                bool dst_init = false;
                Ciphertext dst_acc;
                for (int chunk = 0; chunk < final_chunks; ++chunk) {
                    if (!final_partial_init[dst_ct][chunk]) continue;
                    if (!dst_init) {
                        dst_acc = final_partials[dst_ct][chunk];
                        dst_init = true;
                    } else {
                        he->evaluator->add_inplace(
                            dst_acc, final_partials[dst_ct][chunk]);
                        dst_acc.scale() = out_scale;
                    }
                }
                if (!dst_init) {
                    cerr << "[BLB block4 Wo BSGS] output ct " << dst_ct
                         << " was not initialized" << endl;
                    std::exit(1);
                }

                vector<double> bias_slots(slot_count, 0.0);
                for (int dst_block = 0; dst_block < blocks_per_ct; ++dst_block) {
                    const int out_feature =
                        dst_ct * blocks_per_ct + dst_block;
                    if (out_feature < 0 || out_feature >= data.filter_w)
                        continue;
                    const double bv = w_uint_to_double(pp.raw_b[out_feature],
                                                       pp.raw_bias_scale);
                    const int base = dst_block * L;
                    for (int row = 0; row < L; ++row)
                        bias_slots[base + row] = bv;
                }
                Plaintext bias_pt;
                BLB_BLOCK4_WO_TIME_ENCODE(
                    he->encoder->encode(
                        bias_slots, pid, out_scale, bias_pt));
                he->evaluator->add_plain_inplace(dst_acc, bias_pt);
                dst_acc.scale() = out_scale;
                Cipher_plain_results[dst_ct] = dst_acc;
            }
            num_rot = num_baby_rot + num_giant_rot;
            cout << "[BLB block4 Wo BSGS] num_baby_rot=" << num_baby_rot
                 << " num_giant_rot=" << num_giant_rot
                 << " num_rot=" << num_rot
                 << " num_ct_pt=" << num_pt
                 << " offline_plain_encode="
                 << blb_block4_wo_plain_encode_s
                 << " time="
                 << ((high_resolution_clock::now() - t_start)).count()/1e+9
                 << "s" << endl;
            cout << "[BLB BLOCK4 OFFLINE] phase=wo_plain_encode_offline_reusable"
                 << " seconds=" << blb_block4_wo_plain_encode_s << endl;
            return Cipher_plain_results;
        }
#undef BLB_BLOCK4_WO_TIME_ENCODE

        for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
            bool dst_init = false;
            Ciphertext dst_acc;
            for (int src_ct = 0; src_ct < in_cts; ++src_ct) {
                const int min_delta = -(blocks_per_ct - 1);
                const int max_delta = blocks_per_ct - 1;
                for (int delta = min_delta; delta <= max_delta; ++delta) {
                    vector<double> mask(slot_count, 0.0);
                    int nonzero = 0;
                    for (int src_block = 0; src_block < blocks_per_ct;
                         ++src_block) {
                        const int dst_block = src_block + delta;
                        if (dst_block < 0 || dst_block >= blocks_per_ct)
                            continue;
                        const int out_feature =
                            dst_ct * blocks_per_ct + dst_block;
                        if (out_feature < 0 || out_feature >= data.filter_w)
                            continue;

                        const int in_feature =
                            src_ct * blocks_per_ct + src_block;
                        if (in_feature < 0 || in_feature >= data.filter_h)
                            continue;
                        const double wv = w_uint_to_double(
                            pp.raw_w[in_feature][out_feature],
                            pp.raw_weight_scale);
                        if (wv == 0.0) continue;
                        const int base = dst_block * L;
                        for (int row = 0; row < L; ++row)
                            mask[base + row] = wv;
                        nonzero++;
                    }
                    if (nonzero == 0) continue;

                    Ciphertext branch;
                    // SEAL rotate_vector uses the opposite slot-flow direction:
                    // the already-validated diag->col reorder moves a source
                    // block to source+delta with rotate(-delta*L).
                    const int rot_slots = -delta * L;
                    if (rot_slots == 0) {
                        branch = input_cts[src_ct];
                    } else {
                        he->evaluator->rotate_vector(
                            input_cts[src_ct], rot_slots,
                            *(he->gal_keys), branch);
                        num_rot++;
                    }
                    Plaintext mask_pt;
                    he->encoder->encode(mask, pid, weight_pt_scale, mask_pt);
                    he->evaluator->multiply_plain_inplace(branch, mask_pt);
                    branch.scale() = out_scale;
                    num_pt++;
                    if (!dst_init) {
                        dst_acc = branch;
                        dst_init = true;
                    } else {
                        he->evaluator->add_inplace(dst_acc, branch);
                        dst_acc.scale() = out_scale;
                    }
                }
            }
            if (!dst_init) {
                cerr << "[BLB block4 Wo direct] output ct " << dst_ct
                     << " was not initialized" << endl;
                std::exit(1);
            }
            vector<double> bias_slots(slot_count, 0.0);
            for (int dst_block = 0; dst_block < blocks_per_ct; ++dst_block) {
                const int out_feature =
                    dst_ct * blocks_per_ct + dst_block;
                if (out_feature < 0 || out_feature >= data.filter_w)
                    continue;
                const double bv = w_uint_to_double(pp.raw_b[out_feature],
                                                   pp.raw_bias_scale);
                const int base = dst_block * L;
                for (int row = 0; row < L; ++row)
                    bias_slots[base + row] = bv;
            }
            Plaintext bias_pt;
            he->encoder->encode(bias_slots, pid, out_scale, bias_pt);
            he->evaluator->add_plain_inplace(dst_acc, bias_pt);
            dst_acc.scale() = out_scale;
            Cipher_plain_results[dst_ct] = dst_acc;
        }
        cout << "[BLB block4 Wo direct] num_rot=" << num_rot
             << " num_ct_pt=" << num_pt
             << " time=" << ((high_resolution_clock::now() - t_start)).count()/1e+9
             << "s" << endl;
        return Cipher_plain_results;
    }
    bert_cipher_plain_bsgs_2(he, input_cts,
                             pp.cross_mat_single.first,
                             pp.cross_mat_single.second,
                             pp.cross_bias_single,
                             data, Cipher_plain_results);
    return Cipher_plain_results;
}

pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>> 
Linear_ckks::bert_cross_packing_matrix(
	HE_CKKS* he,
	const uint64_t *const *matrix1, 
	const uint64_t *const *matrix2, 
	const FCMetadata &data) {

    vector<vector<Plaintext>> weightMatrix1; // 64 x 48
    vector<vector<Plaintext>> weightMatrix2; // 64 x 48
    vector<double> temp2;
    int num_diag = data.slot_count / data.image_size / 2; // should be 8
    int num_matrix_per_row = data.filter_h / num_diag; // should be 48
    int num_matrix_per_col = data.filter_w / num_diag; // should be 8

    int n1;
    int n2;
    if (data.slot_count == 4096) {
        n1 = 4;
        n2 = 4;
    }
    else {
        n1 = 8;
        n2 = 4;
    }

    for (int col_ind = 0; col_ind < num_matrix_per_col; col_ind++) {
        int matrix_flag = 0;
        for (int l = 0; l < num_diag; l++) {
            vector<Plaintext> temp_matrix_diag(data.filter_h * data.image_size / data.slot_count);
            int matrix_diag_index = 0;
            for (int i = 0; i < num_matrix_per_row; i++) {
                for (int j = 0; j < num_diag; j++) {
                    for (int k = 0; k < data.image_size; k++) {
                        if (matrix_flag == 0)
                            temp2.push_back((int64_t)matrix1[i * num_diag + j][(j + l) % num_diag + col_ind * num_diag]);
                        else
                            temp2.push_back((int64_t)matrix2[i * num_diag + j][(j + l) % num_diag + col_ind * num_diag]);
                    }
                    if (temp2.size() % (data.slot_count / 2) == 0) {
                        matrix_flag = (matrix_flag + 1) % 2;
                        std::rotate(temp2.begin() + (temp2.size() / (data.slot_count / 2) - 1) * data.slot_count / 2, temp2.begin() + temp2.size() - (l % n1) * data.image_size, temp2.end());
                        if (temp2.size() == data.slot_count) {
                            Plaintext pt;
                            he->encoder->encode(temp2,pow(2, he->he_scale), pt);
                            temp_matrix_diag[matrix_diag_index] = pt;
                            matrix_diag_index++;
                            temp2.clear();
                        }
                    }
                }
            }
            weightMatrix1.push_back(temp_matrix_diag);
        }
    }

    for (int col_ind = 0; col_ind < num_matrix_per_col; col_ind++) {
        int matrix_flag = 0;
        for (int l = 0; l < num_diag; l++) {
            vector<Plaintext> temp_matrix_diag(data.filter_h * data.image_size / data.slot_count);
            int matrix_diag_index = 0;
            for (int i = 0; i < num_matrix_per_row; i++) {
                for (int j = 0; j < num_diag; j++) {
                    for (int k = 0; k < data.image_size; k++) {
                        if (matrix_flag == 0)
                            temp2.push_back((int64_t)matrix2[i * num_diag + j][(j + l) % num_diag + col_ind * num_diag]);
                        else
                            temp2.push_back((int64_t)matrix1[i * num_diag + j][(j + l) % num_diag + col_ind * num_diag]);
                    }
                    if (temp2.size() % (data.slot_count / 2) == 0) {
                        matrix_flag = (matrix_flag + 1) % 2;
                        std::rotate(temp2.begin() + (temp2.size() / (data.slot_count / 2) - 1) * data.slot_count / 2, temp2.begin() + temp2.size() - (l % n1) * data.image_size, temp2.end());
                        if (temp2.size() == data.slot_count) {
                            std::rotate(temp2.begin(), temp2.begin() + temp2.size() / 2, temp2.end());
                            Plaintext pt;
                            he->encoder->encode(temp2, pow(2, he->he_scale), pt);
                            temp_matrix_diag[matrix_diag_index] = pt;
                            matrix_diag_index++;
                            temp2.clear();
                        }
                    }
                }
            }
            weightMatrix2.push_back(temp_matrix_diag);
        }
    }
    return std::make_pair(weightMatrix1, weightMatrix2);
}

vector<pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>>
Linear_ckks::bert_cross_packing_single_matrix(
    HE_CKKS* he,
    const vector<vector<vector<uint64_t>>> &weights,
    const FCMetadata &data,
    int weight_scale,
    int layer_id) {
    vector<pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>> result(6);
    int num_diag = data.slot_count / data.image_size / 2;

    // -----------------------------------------------------------------------
    // BLB_VERIFY_BLOCK2: dump raw weights[0][0][0..15] (signed int64) and
    // the post-encode slot values for the FIRST encoded plaintext, so we
    // can pinpoint whether a value is lost between read_qkv_weights ->
    // w_uint_to_double -> encoder.encode. Prints once per call.
    // -----------------------------------------------------------------------
    static std::atomic_flag blb_packing_logged = ATOMIC_FLAG_INIT;
    if (const char* env_b2 = std::getenv("BLB_VERIFY_BLOCK2")) {
        if (env_b2[0] && env_b2[0] != '0'
            && !blb_packing_logged.test_and_set()) {
            cout << "[VERIFY-BLOCK2 PACK-IN] weights tensor"
                 << " shape=(" << weights.size()
                 << "," << (weights.empty() ? 0 : weights[0].size())
                 << "," << (weights.empty() || weights[0].empty() ? 0 : weights[0][0].size())
                 << ")" << endl;
            cout << "[VERIFY-BLOCK2 PACK-IN] weights[0][0][0..15] (signed int64)=";
            for (int j = 0; j < 16 && j < (int)weights[0][0].size(); j++) {
                cout << (j ? "," : "") << (int64_t)weights[0][0][j];
            }
            cout << endl;
            cout << "[VERIFY-BLOCK2 PACK-IN] weights[0][1][0..7] = ";
            for (int j = 0; j < 8 && (int)weights[0].size() > 1; j++) {
                cout << (j ? "," : "") << (int64_t)weights[0][1][j];
            }
            cout << endl;
            cout << "[VERIFY-BLOCK2 PACK-IN] w_uint_to_double samples"
                 << " scale=" << weight_scale
                 << " w[0][0][0]=" << w_uint_to_double(weights[0][0][0], weight_scale)
                 << " w[0][1][1]=" << w_uint_to_double(weights[0][1][1], weight_scale)
                 << " w[0][2][2]=" << w_uint_to_double(weights[0][2][2], weight_scale)
                 << " w[0][0][1]=" << w_uint_to_double(weights[0][0][1], weight_scale)
                 << endl;
        }
    }

    int n1 = 8;
    if (data.image_size == 64) {
        n1 = 16;
    }

    const int slot_count = data.slot_count;
    const int image_size = data.image_size;
    const int half_slot = slot_count / 2;
    const int weight_height = data.filter_h;
    const int cols_per_ct = slot_count / image_size;
    const int num_matrix_per_col = data.filter_w / num_diag;
    const int num_pt_per_diag = weight_height * image_size / slot_count;
    const bool block2_strict_graph = blb_block2_strict_graph_enabled();
    const bool block2_fused_stage = blb_fused_block2_enabled(layer_id);
    const int qkv_weight_pt_scale_log = block2_fused_stage
        ? 16
        : (block2_strict_graph
        ? 22
        : blb_env_int_local("BLB_BLOCK2_QKV_WEIGHT_HE_SCALE",
                            blb_opt_he12_enabled() ? 22 : he->he_scale));
    const double pt_scale = std::pow(2.0, qkv_weight_pt_scale_log);
    auto pos_mod = [](long long x, int m) {
        x %= m;
        if (x < 0) x += m;
        return (int)x;
    };

    {
        static std::atomic_flag blb_global_pack_logged = ATOMIC_FLAG_INIT;
        if (!blb_global_pack_logged.test_and_set()) {
            cout << "[BLB BSGS PACK] Q/K/V plaintexts packed for CKKS global "
                 << "rotate_vector (boundary handled in weights; n1=" << n1
                 << ", num_diag=" << num_diag
                 << ", cols_per_ct=" << cols_per_ct
                 << ", num_pt_per_diag=" << num_pt_per_diag
                 << ", strict_block2_graph=" << (block2_strict_graph ? 1 : 0)
                 << ", fused_stage=" << (block2_fused_stage ? 1 : 0)
                 << ", pt_scale=2^" << qkv_weight_pt_scale_log
                 << ")" << endl;
        }
    }

    for (int packing_ind = 0; packing_ind < PACKING_NUM/2; packing_ind++) {
        result[packing_ind].first.resize(num_matrix_per_col * num_diag);
        result[packing_ind].second.resize(num_matrix_per_col * num_diag);
    }

    const int qkv_pack_work_items =
        (PACKING_NUM / 2) * num_matrix_per_col * num_diag;
    const int qkv_pack_threads =
        blb_he_core_threads_for("BLB_BLOCK2_QKV_PACK_THREADS",
                                qkv_pack_work_items);
    cout << "[BLB HE THREADS] block2_qkv_plain_pack work_items="
         << qkv_pack_work_items
         << " threads=" << qkv_pack_threads << endl;

    #pragma omp parallel for num_threads(qkv_pack_threads) schedule(dynamic)
    for (int work = 0; work < qkv_pack_work_items; work++) {
        const int diag = work % num_diag;
        const int col_pack = work / num_diag;
        const int col_ind = col_pack % num_matrix_per_col;
        const int packing_ind = col_pack / num_matrix_per_col;
        const int head_low = packing_ind * 2;
        const int head_high = packing_ind * 2 + 1;
        const int giant = diag / n1;
        const int baby = diag % n1;
        const int giant_shift = n1 * giant * image_size;
        const int baby_shift = baby * image_size;
        vector<Plaintext> pt1(num_pt_per_diag), pt2(num_pt_per_diag);

        for (int ct_i = 0; ct_i < num_pt_per_diag; ct_i++) {
            vector<double> slots1(slot_count, 0.0);
            vector<double> slots2(slot_count, 0.0);
            for (int p = 0; p < slot_count; p++) {
                // temp_results[giant][p] is moved to final slot s by
                // rotate_vector(..., -giant_shift). Choose the output
                // head/dimension from s, while choosing the input column
                // from the baby-rotated source slot at p.
                const int s = (p + giant_shift) % slot_count;
                const int local_s = s % half_slot;
                const int out_col_local = local_s / image_size;
                const int out_col = col_ind * num_diag + out_col_local;
                if (out_col >= data.filter_w) continue;

                const int head = (s < half_slot) ? head_low : head_high;
                const int src_slot1 = pos_mod((long long)p - baby_shift,
                                              slot_count);
                const int src_slot2 = pos_mod((long long)p + half_slot
                                              - baby_shift, slot_count);
                const int in_col1 = ct_i * cols_per_ct
                                    + src_slot1 / image_size;
                const int in_col2 = ct_i * cols_per_ct
                                    + src_slot2 / image_size;

                if (in_col1 < weight_height) {
                    slots1[p] = w_uint_to_double(
                        weights[head][in_col1][out_col],
                        weight_scale);
                }
                if (in_col2 < weight_height) {
                    slots2[p] = w_uint_to_double(
                        weights[head][in_col2][out_col],
                        weight_scale);
                }
            }
            he->encoder->encode(slots1, pt_scale, pt1[ct_i]);
            he->encoder->encode(slots2, pt_scale, pt2[ct_i]);
        }

        const int diag_idx = col_ind * num_diag + diag;
        result[packing_ind].first[diag_idx] = std::move(pt1);
        result[packing_ind].second[diag_idx] = std::move(pt2);
    }
    return result;
}

vector<pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>>
Linear_ckks::bert_cross_packing_single_matrix_mhp_all(
    HE_CKKS* he,
    const vector<vector<vector<uint64_t>>> &weights,
    const FCMetadata &data,
    int weight_scale,
    int layer_id) {

    const int slot_count = data.slot_count;
    const int image_size = data.image_size;
    const int half_slot = slot_count / 2;
    const int blocks_per_ct = blb_mhp_all_blocks_per_ct(data); // 128
    const int pack_count = blb_mhp_all_qkv_cts_per_kind(data); // 6/8
    const int virtual_heads = blb_mhp_all_virtual_heads();
    const int num_diag = half_slot / image_size;            // 64
    // In all-head MHP, pack_ind already tiles the full head*output-column
    // block space.  The legacy column multiplier would duplicate output
    // columns when slot_count is reduced to 8192.
    const int num_matrix_per_col = 1;
    const int num_pt_per_diag = data.filter_h * image_size / slot_count;
    const int weight_height = data.filter_h;
    const int cols_per_input_ct = slot_count / image_size;
    const bool block2_strict_graph = blb_block2_strict_graph_enabled();
    const bool block2_fused_stage = blb_fused_block2_enabled(layer_id);
    const int qkv_weight_pt_scale_log = block2_fused_stage
        ? 16
        : (block2_strict_graph
        ? 22
        : blb_env_int_local("BLB_BLOCK2_QKV_WEIGHT_HE_SCALE",
                            blb_opt_he12_enabled() ? 22 : he->he_scale));
    const double pt_scale = std::pow(2.0, qkv_weight_pt_scale_log);
    cout << "[BLB MHP-ALL PACK] Q/K pt_scale=2^"
         << qkv_weight_pt_scale_log
         << " strict_block2_graph=" << (block2_strict_graph ? 1 : 0)
         << " fused_stage=" << (block2_fused_stage ? 1 : 0)
         << " slot=" << slot_count << endl;

    if ((int)weights.size() < PACKING_NUM) {
        cerr << "[BLB MHP-ALL PACK] missing Q/K weights: got heads="
             << weights.size() << ", expected at least " << PACKING_NUM
             << ". Check BLB_WEIGHTS_DIR/path so Alice loads real weights."
             << endl;
        std::exit(1);
    }

    vector<pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>>
        result(pack_count);

    int n1 = 8;
    if (data.image_size == 64) n1 = 16;

    auto pos_mod = [](long long x, int m) {
        x %= m;
        if (x < 0) x += m;
        return (int)x;
    };

    static std::atomic_flag mhp4_pack_logged = ATOMIC_FLAG_INIT;
    if (!mhp4_pack_logged.test_and_set()) {
        cout << "[BLB MHP-ALL PACK] Q/K plaintexts: heads=" << PACKING_NUM
             << ", virtual_heads=" << virtual_heads
             << ", blocks/ct=" << blocks_per_ct
             << ", pack_count=" << pack_count << endl;
    }

    for (int pack_ind = 0; pack_ind < pack_count; pack_ind++) {
        result[pack_ind].first.resize(num_matrix_per_col * num_diag);
        result[pack_ind].second.resize(num_matrix_per_col * num_diag);
    }

    const int mhp_pack_work_items = pack_count * num_matrix_per_col * num_diag;
    const int mhp_pack_threads =
        blb_he_core_threads_for("BLB_BLOCK2_MHP_PACK_THREADS",
                                mhp_pack_work_items);
    cout << "[BLB HE THREADS] block2_mhp_all_plain_pack work_items="
         << mhp_pack_work_items
         << " threads=" << mhp_pack_threads << endl;

    #pragma omp parallel for num_threads(mhp_pack_threads) schedule(dynamic)
    for (int work = 0; work < mhp_pack_work_items; work++) {
        const int diag = work % num_diag;
        const int col_pack = work / num_diag;
        const int col_ind = col_pack % num_matrix_per_col;
        const int pack_ind = col_pack / num_matrix_per_col;
        const int giant = diag / n1;
        const int baby = diag % n1;
        const int giant_shift = n1 * giant * image_size;
        const int baby_shift = baby * image_size;
        vector<Plaintext> pt1(num_pt_per_diag), pt2(num_pt_per_diag);

        for (int ct_i = 0; ct_i < num_pt_per_diag; ct_i++) {
            vector<double> slots1(slot_count, 0.0);
            vector<double> slots2(slot_count, 0.0);
            for (int p = 0; p < slot_count; p++) {
                const int s = (p + giant_shift) % slot_count;
                const int local_block = s / image_size;
                const int global_block =
                    pack_ind * blocks_per_ct + local_block;
                if (global_block >= virtual_heads * data.filter_w)
                    continue;
                const int out_col = global_block / virtual_heads
                                    + col_ind * num_diag;
                const int head = global_block % virtual_heads;
                if (head >= PACKING_NUM || out_col >= data.filter_w)
                    continue;

                const int src_slot1 =
                    pos_mod((long long)p - baby_shift, slot_count);
                const int src_slot2 =
                    pos_mod((long long)p + half_slot - baby_shift,
                            slot_count);
                const int in_col1 = ct_i * cols_per_input_ct
                                    + src_slot1 / image_size;
                const int in_col2 = ct_i * cols_per_input_ct
                                    + src_slot2 / image_size;

                if (in_col1 < weight_height) {
                    slots1[p] = w_uint_to_double(
                        weights[head][in_col1][out_col],
                        weight_scale);
                }
                if (in_col2 < weight_height) {
                    slots2[p] = w_uint_to_double(
                        weights[head][in_col2][out_col],
                        weight_scale);
                }
            }
            he->encoder->encode(slots1, pt_scale, pt1[ct_i]);
            he->encoder->encode(slots2, pt_scale, pt2[ct_i]);
        }

        const int diag_idx = col_ind * num_diag + diag;
        result[pack_ind].first[diag_idx] = std::move(pt1);
        result[pack_ind].second[diag_idx] = std::move(pt2);
    }

    return result;
}

pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>
Linear_ckks::bert_cross_packing_single_matrix_2(
    HE_CKKS* he,
    const uint64_t *const *matrix1,
    const uint64_t *const *matrix2,
    const FCMetadata &data,
    int weight_scale){
    
    vector<vector<Plaintext>> weightMatrix1; // 64 x 48
    vector<vector<Plaintext>> weightMatrix2; // 64 x 48
    
    int num_diag = data.slot_count / data.image_size / 2; // should be 8
    int num_matrix_per_row = data.filter_h / num_diag; // should be 48
    int num_matrix_per_col = data.filter_w / num_diag / 2; // should be 8
    auto env_int = [](const char *name, int default_value) {
        const char *env = std::getenv(name);
        if (!(env && env[0])) return default_value;
        try { return std::stoi(env); } catch (...) { return default_value; }
    };
    const bool is_block4_wo =
        data.filter_h == COMMON_DIM && data.filter_w == COMMON_DIM &&
        data.image_size == INPUT_DIM;
    const bool wo_colhead_input = is_block4_wo && []{
        const char *env = std::getenv("BLB_BLOCK4_WO_COLHEAD_INPUT");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    const bool diag_reorder_rescale = []{
        const char *env = std::getenv("BLB_BLOCK4_DIAG_REORDER_RESCALE");
        return env && env[0] && env[0] != '0';
    }();
	    const bool diag_reorder_rescale_after_accum = []{
	        const char *env = std::getenv(
	            "BLB_BLOCK4_DIAG_REORDER_RESCALE_AFTER_ACCUM");
	        return env == nullptr || env[0] == '\0' || env[0] != '0';
	    }() && !diag_reorder_rescale;
        const bool strict_graph =
            env_int("BLB_BLOCK4_STRICT_GRAPH", 0) != 0;
	    const int block4_wo_default_pt_scale =
	        strict_graph ? 22
            : ((diag_reorder_rescale || diag_reorder_rescale_after_accum)
	            ? he->he_scale
	            : 35);
    const int pt_scale_log = wo_colhead_input
        ? env_int("BLB_BLOCK4_WO_WEIGHT_SCALE",
                  block4_wo_default_pt_scale)
        : he->he_scale;
    const double pt_scale = std::pow(2.0, pt_scale_log);
	    if (wo_colhead_input) {
	        cout << "[BLB block4 Wo] encoding Wo plaintexts at 2^"
	             << pt_scale_log
		             << (strict_graph
		                 ? " for strict Block4 graph (softmax*V 2^45 -> AttnOut 2^67)"
	                 : ((diag_reorder_rescale || diag_reorder_rescale_after_accum)
	                 ? " for the rescale-preserving col*head+h input"
	                 : " so col*head+h input at 2^43 still yields AttnOut 2^78"))
	             << endl;
	    }

    int n1;
    int n2;
    if (data.filter_h == 3072 && data.filter_w == 768) {
        n1 = 2;
        n2 = 16;
        if (data.image_size == 64) {
            n1 = 4;
            n2 = 16;
        }
    }
    else if (data.filter_h == 768 && data.filter_w == 3072) {
        n1 = 8;
        n2 = 4;
        if (data.image_size == 64) {
            n1 = 16;
            n2 = 4;
        }
    }
    else if (data.filter_h == 768 && data.filter_w == 768) {
        n1 = 4;
        n2 = 8;
        if (data.image_size == 64) {
            n1 = 8;
            n2 = 8;
        }
    }
    else {
        n1=4;
        n2=4;
        // assert (0);
    }
    cout << "num_matrix_per_col: " << num_matrix_per_col << endl;
    int cot = 0;
    vector<double> temp2(data.slot_count);
    // #pragma omp parallel for
    for (int col_ind = 0; col_ind < num_matrix_per_col; col_ind++) {
        int matrix_flag = 0;
        cout << "col_ind: " << col_ind << endl;
        for (int l = 0; l < num_diag; l++) {
            vector<vector<double>> temp_matrix_diag(data.filter_h * data.image_size / data.slot_count);
            vector<Plaintext> temp_matrix_diag2(data.filter_h * data.image_size / data.slot_count);
            int matrix_diag_index = 0;
            for (int i = 0; i < num_matrix_per_row; i++) {
                for (int j = 0; j < num_diag; j++) {
                    if (matrix_flag == 0)
                        std::fill(temp2.begin() + cot*data.image_size, temp2.begin()+(cot+1)*data.image_size, w_uint_to_double(matrix1[i * num_diag + j][(j + l) % num_diag + col_ind * num_diag], weight_scale));
                    else
                        std::fill(temp2.begin() + cot*data.image_size, temp2.begin()+(cot+1)*data.image_size, w_uint_to_double(matrix2[i * num_diag + j][(j + l) % num_diag + col_ind * num_diag], weight_scale));
                    cot++;
                    if (cot==(data.slot_count / 2/ data.image_size)) {
                        matrix_flag = (matrix_flag + 1) % 2;
                        std::rotate(temp2.begin(), temp2.begin() + data.slot_count / 2 - (l % n1) * data.image_size, temp2.begin()+data.slot_count / 2);
                    }
                    else if (cot==(data.slot_count / data.image_size)) {
                        matrix_flag = (matrix_flag + 1) % 2;
                        std::rotate(temp2.begin() + (temp2.size() / (data.slot_count / 2) - 1) * data.slot_count / 2, temp2.begin() + temp2.size() - (l % n1) * data.image_size, temp2.end());
                        temp_matrix_diag[matrix_diag_index] = temp2;
                        matrix_diag_index++;
                        cot = 0;
                    }
                }
            }
            // cout << "temp_matrix_diag[].size: " << temp_matrix_diag.size() << endl;
            #pragma omp parallel for num_threads(temp_matrix_diag.size())
            for(int i=0;i<temp_matrix_diag.size();i++){
                Plaintext pt;
                he->encoder->encode(temp_matrix_diag[i], pt_scale, pt);
                temp_matrix_diag2[i] = pt;
            }
            weightMatrix1.push_back(temp_matrix_diag2);
        }
    }
    
    for (int col_ind = 0; col_ind < num_matrix_per_col; col_ind++) {
        int matrix_flag = 0;
        for (int l = 0; l < num_diag; l++) {
            vector<vector<double>> temp_matrix_diag(data.filter_h * data.image_size / data.slot_count);
            vector<Plaintext> temp_matrix_diag2(data.filter_h * data.image_size / data.slot_count);
            int matrix_diag_index = 0;
            for (int i = 0; i < num_matrix_per_row; i++) {
                for (int j = 0; j < num_diag; j++) {
                    if (matrix_flag==0)
                        std::fill(temp2.begin() + cot*data.image_size, temp2.begin()+(cot+1)*data.image_size, w_uint_to_double(matrix2[i * num_diag + j][(j + l) % num_diag + col_ind * num_diag], weight_scale));
                    else
                        std::fill(temp2.begin() + cot*data.image_size, temp2.begin()+(cot+1)*data.image_size, w_uint_to_double(matrix1[i * num_diag + j][(j + l) % num_diag + col_ind * num_diag], weight_scale));
                        cot++;
                    if (cot==(data.slot_count / 2/ data.image_size)) {
                        matrix_flag = (matrix_flag + 1) % 2;
                        std::rotate(temp2.begin(), temp2.begin() + data.slot_count / 2 - (l % n1) * data.image_size, temp2.begin()+data.slot_count / 2);
                    }
                    else if (cot==(data.slot_count / data.image_size)) {
                        matrix_flag = (matrix_flag + 1) % 2;
                        std::rotate(temp2.begin() + (temp2.size() / (data.slot_count / 2) - 1) * data.slot_count / 2, temp2.begin() + temp2.size() - (l % n1) * data.image_size, temp2.end());
                        std::rotate(temp2.begin(), temp2.begin() + temp2.size() / 2, temp2.end());
                        temp_matrix_diag[matrix_diag_index] = temp2;
                        matrix_diag_index++;
                        cot = 0;
                    }
                }
            }
            
            #pragma omp parallel for num_threads(temp_matrix_diag.size())
            for(int i=0;i<temp_matrix_diag.size();i++){
                Plaintext pt;
                he->encoder->encode(temp_matrix_diag[i], pt_scale, pt);
                temp_matrix_diag2[i] = pt;
            }
            weightMatrix2.push_back(temp_matrix_diag2);
        }
    }
    
    return std::make_pair(weightMatrix1, weightMatrix2);
}


vector<vector<Plaintext>> Linear_ckks::bert_cross_packing_bias(
    HE_CKKS* he,
    const vector<vector<uint64_t>> &bias, 
    const FCMetadata &data,
    int bias_scale,
    int layer_id) {
    vector<vector<Plaintext>> cross_bias_packing(PACKING_NUM/2);
    int current_packing = 0, matrix1_pointer = 0, matrix2_pointer = 0;
    // -----------------------------------------------------------------------
    // Bias plaintexts in the QKV BSGS path are added after the ct-pt product.
    // The add site must match the plaintext's encoded scale to the ciphertext's
    // actual scale; simply relabeling plaintext metadata attenuates the bias.
    // Non-fused opt_he12 meets Q/K/V at ~2^53. Fused Block2 skips the Q/K/V
    // product rescale, so the same bias meets Q/K/V at ~2^75.
    const bool block2_fused_stage = blb_fused_block2_enabled(layer_id);
    const int bias_target_log = blb_env_int_local(
        "BLB_BLOCK2_QKV_BIAS_HE_SCALE",
        block2_fused_stage
            ? 75
            : (blb_opt_he12_enabled() ? 53 : he->he_scale + 12));
    const double bias_target_scale = std::pow(2.0, bias_target_log);
    while(current_packing < PACKING_NUM/2) {
        vector<double> temp(data.slot_count, 0);
        int next_flag = 0;
        int row = 0;
        if (matrix1_pointer == data.filter_w && matrix2_pointer == data.filter_w) {
            matrix1_pointer = 0;
            matrix2_pointer = 0;
            current_packing += 1;
            if (current_packing >= PACKING_NUM/2)
                break;
        }
        while (row < data.slot_count) {
            if (row >= data.slot_count / 2) {
                next_flag = 1;
            }
            if (next_flag == 0) {
                for (int i = 0; i < data.image_size; i++) {
                    temp[row + i] = w_uint_to_double(
                        bias[current_packing * 2][matrix1_pointer],
                        bias_scale);
                }
                matrix1_pointer++;
            }
            else {
                for (int i = 0; i < data.image_size; i++) {
                    temp[row + i] = w_uint_to_double(
                        bias[current_packing * 2 + 1][matrix2_pointer],
                        bias_scale);
                }
                matrix2_pointer++;
            }
            row += data.image_size;
        }
        Plaintext pt;
        he->encoder->encode(temp, bias_target_scale, pt);
        cross_bias_packing[current_packing].push_back(pt);
    }
    return cross_bias_packing;
}

vector<vector<Plaintext>> Linear_ckks::bert_cross_packing_bias_mhp_all(
    HE_CKKS* he,
    const vector<vector<uint64_t>> &bias,
    const FCMetadata &data,
    int bias_scale,
    int layer_id) {

    const int slot_count = data.slot_count;
    const int image_size = data.image_size;
    const int blocks_per_ct = blb_mhp_all_blocks_per_ct(data);
    const int pack_count = blb_mhp_all_qkv_cts_per_kind(data);
    const int virtual_heads = blb_mhp_all_virtual_heads();
    const bool block2_fused_stage = blb_fused_block2_enabled(layer_id);
    const int bias_target_log = blb_env_int_local(
        "BLB_BLOCK2_QKV_BIAS_HE_SCALE",
        block2_fused_stage
            ? 75
            : (blb_opt_he12_enabled() ? 53 : he->he_scale + 12));
    const double bias_target_scale = std::pow(2.0, bias_target_log);

    vector<vector<Plaintext>> cross_bias_packing(pack_count);

    #pragma omp parallel for num_threads(pack_count)
    for (int pack_ind = 0; pack_ind < pack_count; pack_ind++) {
        vector<double> slots(slot_count, 0.0);

        for (int s = 0; s < slot_count; s++) {
            const int local_block = s / image_size;
            const int global_block = pack_ind * blocks_per_ct + local_block;
            if (global_block >= virtual_heads * data.filter_w) continue;
            const int out_col = global_block / virtual_heads;
            const int head = global_block % virtual_heads;
            if (head < PACKING_NUM && out_col < data.filter_w) {
                slots[s] = w_uint_to_double(bias[head][out_col],
                                            bias_scale);
            }
        }

        Plaintext pt;
        he->encoder->encode(slots, bias_target_scale, pt);
        cross_bias_packing[pack_ind].push_back(pt);
    }

    return cross_bias_packing;
}

vector<Plaintext> Linear_ckks::bert_cross_packing_bias_2(
    HE_CKKS* he,
    const uint64_t *matrix, 
    const FCMetadata &data,
    int bias_scale){

    vector<Plaintext> cross_bias_packing(data.image_size * data.filter_w / data.slot_count);
    cout << "num for loop: " << data.image_size * data.filter_w / data.slot_count << endl;
    const int blocks_per_half = data.slot_count / 2 / data.image_size;
    #pragma omp parallel for num_threads(data.image_size * data.filter_w / data.slot_count)
    for (int packing_num = 0; packing_num < data.image_size * data.filter_w / data.slot_count; packing_num++) {
        vector<double> temp(data.slot_count, 0);
        int row = 0;
        const int matrix_pointer1_base = packing_num * blocks_per_half;
        const int matrix_pointer2_base = data.filter_w / 2 + packing_num * blocks_per_half;
        while (row < data.slot_count) {
            if (row < data.slot_count / 2) {
                const int col = matrix_pointer1_base + row / data.image_size;
                for (int i = 0; i < data.image_size; i++) {
                    temp[row + i] = w_uint_to_double(matrix[col],
                                                     bias_scale);
                }
            }
            else {
                const int col = matrix_pointer2_base + (row - data.slot_count / 2) / data.image_size;
                for (int i = 0; i < data.image_size; i++) {
                    temp[row + i] = w_uint_to_double(matrix[col],
                                                     bias_scale);
                }
            }
            row += data.image_size;
        }
        Plaintext pt;
        he->encoder->encode(temp,pow(2, he->he_scale), pt);
        cross_bias_packing[packing_num] = pt;
        temp.clear();
    }
    return cross_bias_packing;
}

// ckks only support rotate_vector, hence we change all rotate_row and rotate_column to rotate_vector
//
// Real-weight BSGS following EzPC/SCI/tests/bert_bolt/linear.cpp Q/K/V matmul.
// Plaintext indexing: enc_w[n1*j + i + l*num_diag][ct_i].
// Bias indexing: b[packing_index][l].
// Bias plaintexts are encoded fresh; we mod_switch + scale-align them to match
// the post-rescale ciphertext at runtime.
void Linear_ckks::bert_cipher_plain_bsgs(
    HE_CKKS* he,
    const vector<Ciphertext> &cts,
    vector<pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>> &wq_pack,
    vector<pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>> &wk_pack,
    vector<pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>> &wv_pack,
    vector<vector<Plaintext>> &bq_pack,
    vector<vector<Plaintext>> &bk_pack,
    vector<vector<Plaintext>> &bv_pack,
    const FCMetadata &data,
    vector<Ciphertext> &result,
    int layer_id) {

    // -----------------------------------------------------------------------
    // BLB_VERIFY_BLOCK2: one-shot inspection of the first preprocessed Q
    // weight + bias plaintexts, decoded to slot values, to confirm we are
    // really feeding the BSGS real (non-zero) weight data and not a stub /
    // zero-init / all-ones placeholder. Decoded slot magnitudes should match
    // the float w_q / b_q values (~|w| <= 1, ~|b| <= ~1 after dequant by 2^12).
    // -----------------------------------------------------------------------
    static std::atomic_flag blb_verify_block2_bsgs_logged = ATOMIC_FLAG_INIT;
    if (const char* env_b2 = std::getenv("BLB_VERIFY_BLOCK2")) {
        if (env_b2[0] && env_b2[0] != '0'
            && !blb_verify_block2_bsgs_logged.test_and_set()) {
            int degree = he->poly_modulus_degree;
            auto pt_lvl = [&](const Plaintext &pt) -> int {
                auto cdata = he->context->get_context_data(pt.parms_id());
                return cdata ? (int)cdata->parms().coeff_modulus().size() : -1;
            };
            auto dump_pt = [&](const Plaintext &pt, const std::string &name) {
                try {
                    std::vector<double> dec(degree/2, 0.0);
                    he->encoder->decode(pt, dec);
                    double absmx = 0, sm = 0, sm2 = 0;
                    for (auto v : dec) {
                        if (std::abs(v) > absmx) absmx = std::abs(v);
                        sm += v; sm2 += v*v;
                    }
                    double mn = sm / dec.size();
                    double sd = std::sqrt(std::max(0.0, sm2/dec.size() - mn*mn));
                    cout << "[VERIFY-BLOCK2 BSGS-IN] " << name
                         << " parms_lvl=" << pt_lvl(pt)
                         << " scale=2^" << log2(pt.scale())
                         << " abs-max=" << absmx
                         << " mean=" << mn << " std=" << sd
                         << " slots[0..15]=";
                    for (int j = 0; j < 16; j++) {
                        cout << (j ? "," : "") << dec[j];
                    }
                    cout << endl;
                } catch (const std::exception &e) {
                    cout << "[VERIFY-BLOCK2 BSGS-IN] decode " << name
                         << " failed: " << e.what() << endl;
                }
            };
            cout << "[VERIFY-BLOCK2 BSGS-IN] wq_pack.size=" << wq_pack.size()
                 << " (PACKING_NUM/2=" << (PACKING_NUM/2) << "), "
                 << " wq_pack[0].first.size=" << wq_pack[0].first.size()
                 << " (expect num_diag * num_matrix_per_col"
                 << " = " << (data.slot_count/data.image_size/2) << " * "
                 << (data.filter_w * 2 / (data.slot_count / data.image_size))
                 << " ?)" << endl;
            cout << "[VERIFY-BLOCK2 BSGS-IN] wq_pack[0].first[0].size="
                 << wq_pack[0].first[0].size()
                 << " (expect filter_h*image_size/slot_count="
                 << (data.filter_h * data.image_size / data.slot_count)
                 << ")" << endl;
            dump_pt(wq_pack[0].first[0][0], "wq_pack[0].first[0][0]");
            if (wq_pack[0].first[0].size() > 1)
                dump_pt(wq_pack[0].first[0][1], "wq_pack[0].first[0][1]");
            dump_pt(wv_pack[0].first[0][0], "wv_pack[0].first[0][0]");
            dump_pt(bq_pack[0][0], "bq_pack[0][0]");
            dump_pt(bv_pack[0][0], "bv_pack[0][0]");
        }
    }

    int n1 = 8;
    int n2 = 4;
    if (data.image_size == 64) {
        n1 = 16;
        n2 = 4;
    }

    // ---------------------------------------------------------------
    // BLB CKKS port bug-fix: the legacy n1/n2 above were inherited from
    // the BFV/BOLT reference (cc/.../linear.cpp) which uses
    // slot_count=8192 -> num_diag=32 and n1*n2 = 8*4 = 32 == num_diag,
    // i.e. the inner BSGS loops cover ALL diagonals exactly once. The
    // CKKS port doubles slot_count to 16384 (poly_modulus_degree=32768),
    // which doubles num_diag to 64, but n2 was never updated. With
    // n1*n2*temp_result_size = 8*4*1 = 32 vs num_diag=64, the BSGS
    // silently dropped the 32..63 diagonal contributions, halving the
    // matmul accumulation and producing nonsense Q/K/V outputs (verified
    // empirically with the BLB_DELTA_WEIGHT slot-layout experiment).
    //
    // Fix: derive n2 = num_diag / n1 (with n1 left at the encoded baby-
    // step value of 8 / 16 above) so n1*n2 == num_diag and the giant-
    // step rotation `-n1*k*data.image_size` for k=0..n2-1 walks the
    // ciphertext through every encoded diagonal exactly once. The
    // weight encoding in bert_cross_packing_single_matrix (which loops
    // l=0..num_diag-1 and packs num_diag plaintexts per ct_i regardless
    // of n2) is unchanged, so the extra plaintexts that used to be
    // generated and discarded are now consumed correctly.
    // ---------------------------------------------------------------
    {
        int num_diag_calc = data.slot_count / data.image_size / 2;
        if (num_diag_calc > 0 && num_diag_calc % n1 == 0) {
            int n2_full = num_diag_calc / n1;
            if (n2_full != n2) {
                cout << "[BLB BSGS] generalising n2: " << n2
                     << " -> " << n2_full
                     << " (n1=" << n1
                     << ", num_diag=" << num_diag_calc
                     << ", slot_count=" << data.slot_count
                     << ", image_size=" << data.image_size << ")" << endl;
                n2 = n2_full;
            }
        }
    }

    // CKKS level alignment: weight plaintexts were encoded at FRESH parms_id.
    // The input cts may be at a lower level (e.g. after LN math's multiply_plain
    // chain). multiply_plain requires same parms_id, so we mod_switch the weight
    // plaintexts down to cts[0].parms_id() once before the BSGS loop. Bias
    // plaintexts (added post-rescale) are aligned later at the bias-add site.
    {
        const auto target_parms = cts[0].parms_id();
        auto switch_pt_pack = [&](pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>> &pck){
            #pragma omp parallel for
            for (size_t i = 0; i < pck.first.size(); i++) {
                for (auto &pt : pck.first[i])
                    if (pt.parms_id() != target_parms)
                        he->evaluator->mod_switch_to_inplace(pt, target_parms);
                for (auto &pt : pck.second[i])
                    if (pt.parms_id() != target_parms)
                        he->evaluator->mod_switch_to_inplace(pt, target_parms);
            }
        };
        for (auto &pck : wq_pack) switch_pt_pack(pck);
        for (auto &pck : wk_pack) switch_pt_pack(pck);
        for (auto &pck : wv_pack) switch_pt_pack(pck);
    }

    vector<vector<Ciphertext>> rotatedIR(cts.size(), vector<Ciphertext>(2 * n1));

    int num_diag = data.slot_count / data.image_size / 2;

    // -----------------------------------------------------------------
    // CKKS Q/K/V BSGS uses only global rotate_vector.  The half-boundary
    // correction that BFV got from rotate_rows is absorbed into the
    // plaintext weight layout in bert_cross_packing_single_matrix:
    //
    //   rotatedIR_i[p]      = ct[p - i*image_size]
    //   rotatedIR_i+n1[p]   = ct[p + half_slot - i*image_size]
    //   final slot s        = p + giant*image_size*n1
    //
    // so the plaintext at p is packed with the weight selected by final
    // output slot s and by the corresponding source input column.  This
    // keeps the runtime path at one ct-pt multiply + one rescale, matching
    // the BLB scale plan for XWq/XWk/XWv.
    // -----------------------------------------------------------------
    {
        static std::atomic_flag bsgs_per_half_logged = ATOMIC_FLAG_INIT;
        if (!bsgs_per_half_logged.test_and_set()) {
            cout << "[BLB BSGS] Q/K/V rotation: global rotate_vector; "
                 << "half-boundary handled by plaintext packing"
                 << " (n1=" << n1 << ", n2=" << n2
                 << ", num_diag=" << num_diag
                 << ", image_size=" << data.image_size
                 << ", slot_count=" << data.slot_count
                 << ")" << endl;
        }
    }

    #pragma omp parallel for
    for (int k = 0; k < cts.size() * n1; k++) {
        int i = k % cts.size();
        int j = k / cts.size();
        Ciphertext temp_rot;
        if (j == 0) {
            rotatedIR[i][j] = cts[i];
        } else {
            he->evaluator->rotate_vector(cts[i], -j * data.image_size, *(he->gal_keys), temp_rot);
            rotatedIR[i][j] = temp_rot;
        }
        // Half-swap rotation: global rotate by half_slot.  The plaintext
        // packer chooses the matching source column for this branch.
        he->evaluator->rotate_vector(rotatedIR[i][j], he->poly_modulus_degree/4, *(he->gal_keys), temp_rot);
        rotatedIR[i][j + n1] = temp_rot;
    }
    if (const char *env_src = std::getenv("BLB_DUMP_QKV_SOURCE_CTS")) {
        if (env_src[0] && env_src[0] != '0') {
            std::ofstream sdump(env_src, std::ios::trunc);
            sdump.precision(17);
            for (int i = 0; i < (int)cts.size(); ++i) {
                Plaintext pt_dbg;
                he->decryptor->decrypt(cts[i], pt_dbg);
                std::vector<double> dec(he->poly_modulus_degree / 2, 0.0);
                he->encoder->decode(pt_dbg, dec);
                sdump << "src ct" << i;
                for (double v : dec) sdump << ' ' << v;
                sdump << '\n';
            }
            sdump.close();
            cout << "[BLB BSGS] BLB_DUMP_QKV_SOURCE_CTS wrote "
                 << cts.size() << " cts to " << env_src << endl;
        }
    }
    if (const char *env_rot = std::getenv("BLB_DUMP_ROTATED_IR")) {
        if (env_rot[0] && env_rot[0] != '0') {
            std::ofstream rdump(env_rot, std::ios::trunc);
            rdump.precision(17);
            int max_j = std::min(n1, 8);
            for (int j = 0; j < max_j; j++) {
                Plaintext pt_dbg;
                he->decryptor->decrypt(rotatedIR[0][j], pt_dbg);
                std::vector<double> dec(he->poly_modulus_degree / 2, 0.0);
                he->encoder->decode(pt_dbg, dec);
                rdump << "rot ct0 j" << j;
                for (double v : dec) rdump << ' ' << v;
                rdump << '\n';
            }
            int probe_steps[4] = {
                data.image_size,
                -data.image_size,
                (num_diag - 1) * data.image_size,
                -(num_diag - 1) * data.image_size
            };
            for (int step : probe_steps) {
                Ciphertext probe_ct;
                he->evaluator->rotate_vector(cts[0], step, *(he->gal_keys), probe_ct);
                Plaintext pt_dbg;
                he->decryptor->decrypt(probe_ct, pt_dbg);
                std::vector<double> dec(he->poly_modulus_degree / 2, 0.0);
                he->encoder->decode(pt_dbg, dec);
                rdump << "global_step " << step;
                for (double v : dec) rdump << ' ' << v;
                rdump << '\n';
            }
            rdump.close();
            cout << "[BLB BSGS] BLB_DUMP_ROTATED_IR wrote ct0 j=0.."
                 << (max_j - 1) << " to " << env_rot << endl;
        }
    }

    const bool mhp_all_qk_layout = blb_use_mhp_all_qk_layout(data);
    const bool opt_he12 = blb_opt_he12_enabled();
    const bool block2_strict_graph = blb_block2_strict_graph_enabled();
    const bool block2_fused_stage = blb_fused_block2_enabled(layer_id);
    const int legacy_temp_result_size =
        data.image_size * data.filter_w * 2 / data.slot_count;
    const int qk_temp_result_size =
        mhp_all_qk_layout ? 1 : legacy_temp_result_size;
    const int v_temp_result_size = legacy_temp_result_size;
    const int loop_temp_result_size =
        std::max(qk_temp_result_size, v_temp_result_size);
    const int qkv_pack_count = (int)wq_pack.size();
    const int v_pack_count = (int)wv_pack.size();
    const int max_pack_count = std::max(qkv_pack_count, v_pack_count);
    const int qkv_cts_per_kind_runtime =
        qkv_pack_count * qk_temp_result_size;
    const int qkv_product_out_scale = block2_fused_stage
        ? 75
        : (block2_strict_graph
        ? 53
        : blb_env_int_local("BLB_BLOCK2_QKV_OUT_HE_SCALE",
                            opt_he12 ? 53 : 56));
    const bool skip_qkv_product_rescale = block2_fused_stage
        ? true
        : (block2_strict_graph
        ? true
        : (blb_env_int_local("BLB_BLOCK2_QKV_SKIP_RESCALE",
                             opt_he12 ? 1 : 0) != 0));
    cout << "[BLB BSGS] qk_temp_result_size=" << qk_temp_result_size
         << " v_temp_result_size=" << v_temp_result_size
         << " qkv_cts/kind=" << qkv_cts_per_kind_runtime
         << " slot=" << data.slot_count
         << " strict_block2_graph=" << (block2_strict_graph ? 1 : 0)
         << " fused_stage=" << (block2_fused_stage ? 1 : 0)
         << " qkv_out_scale=2^" << qkv_product_out_scale
         << " qkv_rescale=" << (skip_qkv_product_rescale ? "skip" : "on")
         << endl;
    int omp_thread1 = 2, omp_thread2 = 16;
    if (data.image_size == 64) {
        omp_thread1 = 3;
        omp_thread2 = 8;
    }

    // Giant step is now a pure global rotation.  Boundary correction was
    // already baked into the plaintext weights.
    {
        static std::atomic_flag bsgs_giant_logged = ATOMIC_FLAG_INIT;
        if (!bsgs_giant_logged.test_and_set()) {
            cout << "[BLB BSGS] giant-step rotation: global rotate_vector "
                 << "(no mask/rescale)" << endl;
        }
    }

    omp_set_nested(1);
    #pragma omp parallel for num_threads(max_pack_count)
    for (int packing_index = 0; packing_index < max_pack_count; packing_index++) {
        const bool do_qk = packing_index < qkv_pack_count;
        const bool do_v = packing_index < v_pack_count;
        vector<vector<Ciphertext>> temp_results_q(
            do_qk ? qk_temp_result_size : 0,
            vector<Ciphertext>(n2 * cts.size()));
        vector<vector<Ciphertext>> temp_results_k(
            do_qk ? qk_temp_result_size : 0,
            vector<Ciphertext>(n2 * cts.size()));
        vector<vector<Ciphertext>> temp_results_v(
            do_v ? v_temp_result_size : 0,
            vector<Ciphertext>(n2 * cts.size()));

        const auto *enc_weights_q1 = do_qk ? &wq_pack[packing_index].first : nullptr;
        const auto *enc_weights_q2 = do_qk ? &wq_pack[packing_index].second : nullptr;
        const auto *enc_weights_k1 = do_qk ? &wk_pack[packing_index].first : nullptr;
        const auto *enc_weights_k2 = do_qk ? &wk_pack[packing_index].second : nullptr;
        const auto *enc_weights_v1 = do_v ? &wv_pack[packing_index].first : nullptr;
        const auto *enc_weights_v2 = do_v ? &wv_pack[packing_index].second : nullptr;

        #pragma omp parallel for num_threads(omp_thread2)
        for (int k = 0; k < cts.size() * n2; k++) {
            int j = k / cts.size();
            int ct_i = k % cts.size();
            for (int l = 0; l < loop_temp_result_size; l++) {
                if (do_qk && l < qk_temp_result_size) {
                    for (int i = 0; i < n1; i++) {
                        Ciphertext ct_l_q, ct_r_q, ct_l_k, ct_r_k;
                        int diag_idx = n1 * j + i + l * num_diag;
                        he->evaluator->multiply_plain(
                            rotatedIR[ct_i][i],
                            (*enc_weights_q1)[diag_idx][ct_i], ct_l_q);
                        he->evaluator->multiply_plain(
                            rotatedIR[ct_i][i + n1],
                            (*enc_weights_q2)[diag_idx][ct_i], ct_r_q);
                        he->evaluator->multiply_plain(
                            rotatedIR[ct_i][i],
                            (*enc_weights_k1)[diag_idx][ct_i], ct_l_k);
                        he->evaluator->multiply_plain(
                            rotatedIR[ct_i][i + n1],
                            (*enc_weights_k2)[diag_idx][ct_i], ct_r_k);
                        if (i == 0) {
                            he->evaluator->add(ct_l_q, ct_r_q,
                                               temp_results_q[l][k]);
                            he->evaluator->add(ct_l_k, ct_r_k,
                                               temp_results_k[l][k]);
                        } else {
                            Ciphertext temp_add_ct;
                            he->evaluator->add(ct_l_q, ct_r_q, temp_add_ct);
                            he->evaluator->add_inplace(temp_results_q[l][k],
                                                       temp_add_ct);
                            he->evaluator->add(ct_l_k, ct_r_k, temp_add_ct);
                            he->evaluator->add_inplace(temp_results_k[l][k],
                                                       temp_add_ct);
                        }
                    }
                    if (!skip_qkv_product_rescale) {
                        he->evaluator->rescale_to_next_inplace(
                            temp_results_q[l][k]);
                        he->evaluator->rescale_to_next_inplace(
                            temp_results_k[l][k]);
                    }
                    temp_results_q[l][k].scale() =
                        std::pow(2.0, qkv_product_out_scale);
                    temp_results_k[l][k].scale() =
                        std::pow(2.0, qkv_product_out_scale);
                }
                if (do_v) {
                    if (l >= v_temp_result_size) continue;
                    for (int i = 0; i < n1; i++) {
                        Ciphertext ct_l_v, ct_r_v;
                        int diag_idx = n1 * j + i + l * num_diag;
                        he->evaluator->multiply_plain(
                            rotatedIR[ct_i][i],
                            (*enc_weights_v1)[diag_idx][ct_i], ct_l_v);
                        he->evaluator->multiply_plain(
                            rotatedIR[ct_i][i + n1],
                            (*enc_weights_v2)[diag_idx][ct_i], ct_r_v);
                        if (i == 0) {
                            he->evaluator->add(ct_l_v, ct_r_v,
                                               temp_results_v[l][k]);
                        } else {
                            Ciphertext temp_add_ct;
                        he->evaluator->add(ct_l_v, ct_r_v, temp_add_ct);
                            he->evaluator->add_inplace(temp_results_v[l][k],
                                                       temp_add_ct);
                        }
                    }
                    if (!skip_qkv_product_rescale) {
                        he->evaluator->rescale_to_next_inplace(
                            temp_results_v[l][k]);
                    }
                    temp_results_v[l][k].scale() =
                        std::pow(2.0, qkv_product_out_scale);
                }
            }
        }

        vector<vector<Ciphertext>> giant_q(
            do_qk ? qk_temp_result_size : 0, vector<Ciphertext>(n2));
        vector<vector<Ciphertext>> giant_k(
            do_qk ? qk_temp_result_size : 0, vector<Ciphertext>(n2));
        vector<vector<Ciphertext>> giant_v(
            do_v ? v_temp_result_size : 0, vector<Ciphertext>(n2));
        #pragma omp parallel for num_threads(n2)
        for (int j = 0; j < n2; j++) {
            for (int ct_i = 0; ct_i < cts.size(); ct_i++) {
                for (int l = 0; l < loop_temp_result_size; l++) {
                    int src = j * cts.size() + ct_i;
                    if (do_qk && l < qk_temp_result_size) {
                        if (ct_i == 0) {
                            giant_q[l][j] = temp_results_q[l][src];
                            giant_k[l][j] = temp_results_k[l][src];
                        } else {
                            he->evaluator->add_inplace(giant_q[l][j],
                                                       temp_results_q[l][src]);
                            he->evaluator->add_inplace(giant_k[l][j],
                                                       temp_results_k[l][src]);
                        }
                    }
                    if (do_v && l < v_temp_result_size) {
                        if (ct_i == 0) {
                            giant_v[l][j] = temp_results_v[l][src];
                        } else {
                            he->evaluator->add_inplace(giant_v[l][j],
                                                       temp_results_v[l][src]);
                        }
                    }
                }
            }
        }
        #pragma omp parallel for num_threads(loop_temp_result_size)
        for (int l = 0; l < loop_temp_result_size; l++) {
            if (do_qk) {
                if (l >= qk_temp_result_size) {
                    // nothing for Q/K in this output slot; V may still use it.
                } else {
                Ciphertext ct_q, ct_k;
                for (int k = 0; k < n2; k++) {
                    if (k == 0) {
                        ct_q = giant_q[l][0];
                        ct_k = giant_k[l][0];
                    } else {
                        Ciphertext temp_rot_ct;
                        he->evaluator->rotate_vector(
                            giant_q[l][k], -n1 * k * data.image_size,
                            *(he->gal_keys), temp_rot_ct);
                        he->evaluator->add_inplace(ct_q, temp_rot_ct);
                        he->evaluator->rotate_vector(
                            giant_k[l][k], -n1 * k * data.image_size,
                            *(he->gal_keys), temp_rot_ct);
                        he->evaluator->add_inplace(ct_k, temp_rot_ct);
                    }
                }
                int idx_q = l + packing_index * qk_temp_result_size;
                int idx_k = idx_q + qkv_cts_per_kind_runtime;
                result[idx_q] = ct_q;
                result[idx_k] = ct_k;

                Plaintext bq_pt = bq_pack[packing_index][l];
                Plaintext bk_pt = bk_pack[packing_index][l];
                he->evaluator->mod_switch_to_inplace(
                    bq_pt, result[idx_q].parms_id());
                he->evaluator->mod_switch_to_inplace(
                    bk_pt, result[idx_k].parms_id());
                bq_pt.scale() = result[idx_q].scale();
                bk_pt.scale() = result[idx_k].scale();
                he->evaluator->add_plain_inplace(result[idx_q], bq_pt);
                he->evaluator->add_plain_inplace(result[idx_k], bk_pt);
                }
            }

            if (do_v && l < v_temp_result_size) {
                Ciphertext ct_v;
                for (int k = 0; k < n2; k++) {
                    if (k == 0) {
                        ct_v = giant_v[l][0];
                    } else {
                        Ciphertext temp_rot_ct;
                        he->evaluator->rotate_vector(
                            giant_v[l][k], -n1 * k * data.image_size,
                            *(he->gal_keys), temp_rot_ct);
                        he->evaluator->add_inplace(ct_v, temp_rot_ct);
                    }
                }
                int idx_v = 2 * qkv_cts_per_kind_runtime
                            + l + packing_index * v_temp_result_size;
                result[idx_v] = ct_v;

                Plaintext bv_pt = bv_pack[packing_index][l];
                he->evaluator->mod_switch_to_inplace(
                    bv_pt, result[idx_v].parms_id());
                bv_pt.scale() = result[idx_v].scale();
                he->evaluator->add_plain_inplace(result[idx_v], bv_pt);
            }
        }
    }
    cout << "bert_cipher_plain_bsgs done" << endl;
}

/*
    ckks only support rotate_vector, hence we change all rotate_row and rotate_column to rotate_vector

    Real-weight version mirroring EzPC/SCI/tests/bert_bolt/linear.cpp::bert_cipher_plain_bsgs_2.
    Plaintext indexing: enc_mat1/2[n1*j + i + l*num_diag][ct_i].
    Bias indexing: enc_bias[l].
    NOTE on rescale: BLB downstream code (LayerNorm pre-amble that follows
    linear_2/3/4) expects `h3` to retain the (c*p) scale (no rescale here). The
    BFV reference also doesn't rescale. So do NOT call rescale_to_next_inplace
    inside the loop; the bias plaintext is mod_switched + scale-aligned at the
    same (c*p) scale at the bias-add site.
*/
void Linear_ckks::bert_cipher_plain_bsgs_2(
    HE_CKKS* he,
    const vector<Ciphertext> &cts,
    vector<vector<Plaintext>> &enc_mat1,
    vector<vector<Plaintext>> &enc_mat2,
    vector<Plaintext> &enc_bias,
    const FCMetadata &data,
    vector<Ciphertext> &result){
    int n1;
    int n2;
    if (data.filter_h == 3072 && data.filter_w == 768) {
        n1 = 2;
        n2 = 16;
        if (data.image_size == 64) {
            n1 = 4;
            n2 = 16;
        }
    }
    else if (data.filter_h == 768 && data.filter_w == 3072) {
        n1 = 8;
        n2 = 4;
        if (data.image_size == 64) {
            n1 = 16;
            n2 = 4;
        }
    }
    else if (data.filter_h == 768 && data.filter_w == 768) {
        n1 = 4;
        n2 = 8;
        if (data.image_size == 64) {
            n1 = 8;
            n2 = 8;
        }
    }
    else {
        n1=4;
        n2=4;
    }
    {
        int num_diag_calc = data.slot_count / data.image_size / 2;
        if (num_diag_calc > 0 && num_diag_calc % n1 == 0) {
            int n2_full = num_diag_calc / n1;
            if (n2_full != n2) {
                cout << "[BLB BSGS2] generalising n2: " << n2
                     << " -> " << n2_full
                     << " (n1=" << n1
                     << ", num_diag=" << num_diag_calc
                     << ", slot_count=" << data.slot_count
                     << ", image_size=" << data.image_size << ")" << endl;
                n2 = n2_full;
            }
        }
    }

    // CKKS level alignment for weight plaintexts (see comment in bert_cipher_plain_bsgs).
    {
        const auto target_parms = cts[0].parms_id();
        #pragma omp parallel for
        for (size_t i = 0; i < enc_mat1.size(); i++) {
            for (auto &pt : enc_mat1[i])
                if (pt.parms_id() != target_parms)
                    he->evaluator->mod_switch_to_inplace(pt, target_parms);
            for (auto &pt : enc_mat2[i])
                if (pt.parms_id() != target_parms)
                    he->evaluator->mod_switch_to_inplace(pt, target_parms);
        }
    }

	    int num_diag = data.slot_count / data.image_size / 2;
	    auto start = chrono::high_resolution_clock::now();
	    vector<vector<Ciphertext>> rotatedIR(cts.size(), vector<Ciphertext>(n1 * 2));
	    cout << "cts.size() * n1: " << cts.size() * n1 << endl;
	    const bool use_block4_sv_scale_plan = []{
	        const char *env = std::getenv("BLB_BLOCK4_SV_SCALE_PLAN");
	        return env == nullptr || env[0] == '\0' || env[0] != '0';
	    }();
	    const bool is_linear2 =
	        (data.filter_h == 768 && data.filter_w == 768);
	    const bool is_ffn1 =
	        (data.filter_h == 768 && data.filter_w == 3072);
	    const bool is_ffn2 =
	        (data.filter_h == 3072 && data.filter_w == 768);
	    const int out_block_count =
	        data.image_size * data.filter_w / data.slot_count;
	    const char *bsgs2_tag = is_linear2 ? "block4_wo_bsgs2"
	        : (is_ffn1 ? "block5_ffn1_bsgs2"
	           : (is_ffn2 ? "block1_ffn2_bsgs2" : "bsgs2"));
	    const char *rot_env = is_linear2 ? "BLB_BLOCK4_WO_ROT_THREADS"
	        : (is_ffn1 ? "BLB_BLOCK5_FFN1_ROT_THREADS"
	           : (is_ffn2 ? "BLB_BLOCK1_FFN2_ROT_THREADS"
	              : "BLB_BSGS2_ROT_THREADS"));
	    const char *prod_env = is_linear2 ? "BLB_BLOCK4_WO_PRODUCT_THREADS"
	        : (is_ffn1 ? "BLB_BLOCK5_FFN1_PRODUCT_THREADS"
	           : (is_ffn2 ? "BLB_BLOCK1_FFN2_PRODUCT_THREADS"
	              : "BLB_BSGS2_PRODUCT_THREADS"));
	    const char *reduce_env = is_linear2 ? "BLB_BLOCK4_WO_REDUCE_THREADS"
	        : (is_ffn1 ? "BLB_BLOCK5_FFN1_REDUCE_THREADS"
	           : (is_ffn2 ? "BLB_BLOCK1_FFN2_REDUCE_THREADS"
	              : "BLB_BSGS2_REDUCE_THREADS"));
	    const char *final_env = is_linear2 ? "BLB_BLOCK4_WO_FINAL_THREADS"
	        : (is_ffn1 ? "BLB_BLOCK5_FFN1_FINAL_THREADS"
	           : (is_ffn2 ? "BLB_BLOCK1_FFN2_FINAL_THREADS"
	              : "BLB_BSGS2_FINAL_THREADS"));
	    const char *final_chunks_env = is_linear2 ? "BLB_BLOCK4_WO_FINAL_CHUNKS"
	        : (is_ffn1 ? "BLB_BLOCK5_FFN1_FINAL_CHUNKS"
	           : (is_ffn2 ? "BLB_BLOCK1_FFN2_FINAL_CHUNKS"
	              : "BLB_BSGS2_FINAL_CHUNKS"));
	    const bool bsgs2_parallel =
	        blb_env_int_local("BLB_BSGS2_PARALLEL", 1) != 0;
	    const int bsgs2_rot_threads = bsgs2_parallel
	        ? blb_he_core_threads_for(rot_env, (int)cts.size() * n1)
	        : 1;
	    const int bsgs2_product_threads = bsgs2_parallel
	        ? blb_he_core_threads_for(
	              prod_env,
	              std::max(1, (int)cts.size() * n2 * out_block_count))
	        : 1;
	    const int bsgs2_reduce_threads = bsgs2_parallel
	        ? blb_he_core_threads_for(reduce_env,
	                                  std::max(1, out_block_count * n2))
	        : 1;
	    const int bsgs2_final_chunks = bsgs2_parallel
	        ? blb_he_core_final_chunks_for(final_chunks_env,
	                                      "BLB_BSGS2_FINAL_CHUNKS",
	                                      out_block_count, n2)
	        : 1;
	    const int bsgs2_final_threads = bsgs2_parallel
	        ? blb_he_core_threads_for(
	              final_env,
	              std::max(1, out_block_count * bsgs2_final_chunks))
	        : 1;
	    cout << "[BLB HE THREADS] " << bsgs2_tag
	         << " rot_threads=" << bsgs2_rot_threads
	         << " product_threads=" << bsgs2_product_threads
	         << " reduce_threads=" << bsgs2_reduce_threads
	         << " final_threads=" << bsgs2_final_threads
	         << " final_chunks=" << bsgs2_final_chunks
	         << " cts=" << cts.size()
	         << " n1=" << n1
	         << " n2=" << n2
	         << " out_blocks=" << out_block_count
	         << endl;
	    const bool rescale_linear2_products =
	        is_linear2 && !use_block4_sv_scale_plan;
	    if (rescale_linear2_products) {
	        cout << "[linear_2] rescale ct-pt BSGS products to 2^41 "
	             << "and keep this scale for LN"
	             << endl;
	    } else if (is_linear2 && use_block4_sv_scale_plan) {
	        cout << "[linear_2] BLB block4 scale plan: keep Wo ct-pt "
	             << "products at 2^78 for LN rescale chain" << endl;
	    }

    // BLB CKKS port: per-half rotation for MHP (see bert_cipher_plain_bsgs)
    // The bsgs_2 path is used by linear_2/3/4 in later blocks. Enabling
    // per-half here triggered downstream crashes (level/scale alignment
    // of the linear_2 input from softmax_he is different from linear_1's),
    // so we keep it OPT-IN behind BLB_PER_HALF_ROT_BSGS2=1 until the
    // post-softmax pipeline is debugged. Default = legacy global rotate.
    const bool enable_per_half_2 = []{
        const char *e = std::getenv("BLB_PER_HALF_ROT_BSGS2");
        return e && e[0] && e[0] != '0';
    }() && !blb_bsgs_helpers::per_half_disabled();
    const int  half_slot_2 = (int)he->num_slots / 2;
    std::vector<Plaintext> baby_mask_no_wrap_2(n1), baby_mask_wrap_2(n1);
    std::vector<int>       baby_keff_2(n1, 0);
    if (enable_per_half_2) {
        const auto pid_in = cts[0].parms_id();
        #pragma omp parallel for
        for (int j = 1; j < n1; ++j) {
            int k = (num_diag - j) * data.image_size;
            int k_eff = ((k % half_slot_2) + half_slot_2) % half_slot_2;
            baby_keff_2[j] = k_eff;
            if (k_eff != 0) {
                blb_bsgs_helpers::build_per_half_masks(
                    he, pid_in, k_eff,
                    baby_mask_no_wrap_2[j], baby_mask_wrap_2[j]);
            }
        }
    }

#pragma omp parallel for num_threads(bsgs2_rot_threads) schedule(dynamic)
	    for (int k = 0; k < cts.size() * n1; k++) {
        int i = k % cts.size();
        int j = k / cts.size();
        Ciphertext temp_rot;
        if (j == 0) {
            rotatedIR[i][j] = cts[i];
        } else if (!enable_per_half_2) {
            he->evaluator->rotate_vector(cts[i], (num_diag - j) * data.image_size, *(he->gal_keys), temp_rot);
            rotatedIR[i][j] = temp_rot;
        } else {
            rotatedIR[i][j] = cts[i];
            blb_bsgs_helpers::rotate_within_each_half_inplace_precomputed(
                he, rotatedIR[i][j], baby_keff_2[j],
                baby_mask_no_wrap_2[j], baby_mask_wrap_2[j]);
        }
        he->evaluator->rotate_vector(rotatedIR[i][j], he->poly_modulus_degree/4, *(he->gal_keys), temp_rot);
        rotatedIR[i][j + n1] = temp_rot;
    }

    vector<vector<Ciphertext>> temp_results(out_block_count, vector<Ciphertext>(n2));
    vector<vector<Ciphertext>> temp_results1(out_block_count, vector<Ciphertext>(n2 * cts.size()));

    cout << "cts.size() * n2, out_block_count, n1: " << cts.size() * n2 << "," << out_block_count << "," << n1 << endl;
    const int bsgs2_product_work =
        (int)cts.size() * n2 * out_block_count;
#pragma omp parallel for num_threads(bsgs2_product_threads) schedule(dynamic)
	    for (int work = 0; work < bsgs2_product_work; work++) {
        const int k = work / out_block_count;
        const int l = work % out_block_count;
        int j = k / cts.size();
        int ct_i = k % cts.size();
	            for (int i = 0; i < n1; i++) {
	                Ciphertext ct1_l;
	                Ciphertext ct1_r;
	                int diag_idx = n1 * j + i + l * num_diag;
                he->evaluator->multiply_plain(rotatedIR[ct_i][i],     enc_mat1[diag_idx][ct_i], ct1_l);
                he->evaluator->multiply_plain(rotatedIR[ct_i][i + n1],enc_mat2[diag_idx][ct_i], ct1_r);
                if (i == 0)
                    he->evaluator->add(ct1_l, ct1_r, temp_results1[l][k]);
                else {
                    Ciphertext temp_add_ct;
                    he->evaluator->add(ct1_l, ct1_r, temp_add_ct);
	                    he->evaluator->add_inplace(temp_results1[l][k], temp_add_ct);
	                }
	            }
			            if (rescale_linear2_products) {
			                he->evaluator->rescale_to_next_inplace(temp_results1[l][k]);
                if (blb_he_internal_debug_dump_enabled()) {
			                    Plaintext pt_dbg;
			                    vector<double> dec(data.slot_count, 0.0);
			                    he->decryptor->decrypt(temp_results1[l][k], pt_dbg);
			                    he->encoder->decode(pt_dbg, dec);
			                    double absmx = 0.0, sm = 0.0;
		                    for (double v : dec) {
		                        if (std::abs(v) > absmx) absmx = std::abs(v);
		                        sm += v;
		                    }
			                    if ((k == 0 && l == 0) || absmx > 1000.0) {
			                        cout << "[DBG-HE linear_2] BSGS term"
			                             << " k=" << k << " l=" << l
			                             << " lvl=" << temp_results1[l][k].coeff_modulus_size()
			                             << " scale=2^" << log2(temp_results1[l][k].scale())
			                             << " abs-max=" << absmx
			                             << " mean=" << (sm / dec.size())
			                             << " slots[0..7]=";
			                        for (int jj = 0; jj < 8; jj++) {
			                            cout << (jj ? "," : "") << dec[jj];
			                        }
			                        cout << endl;
			                    }
			                }
			            }
	    }

#pragma omp parallel for collapse(2) num_threads(bsgs2_reduce_threads) schedule(dynamic)
	    for (int j = 0; j < n2; j++) {
        for (int l = 0; l < out_block_count; l++) {
            for (int ct_i = 0; ct_i < cts.size(); ct_i++) {
                if (ct_i == 0)
                    temp_results[l][j] = temp_results1[l][j * cts.size() + ct_i];
                else
                    he->evaluator->add_inplace(temp_results[l][j], temp_results1[l][j * cts.size() + ct_i]);
            }
        }
    }
    // Precompute per-half giant-step masks for bsgs_2 (same gate as baby-step).
    std::vector<Plaintext> giant_mask_no_wrap_2(n2), giant_mask_wrap_2(n2);
    std::vector<int>       giant_keff_2(n2, 0);
    if (enable_per_half_2) {
        seal::parms_id_type pid_giant = temp_results[0][0].parms_id();
        #pragma omp parallel for
        for (int kk = 1; kk < n2; ++kk) {
            int k = -n1 * kk * data.image_size;
            int k_eff = ((k % half_slot_2) + half_slot_2) % half_slot_2;
            giant_keff_2[kk] = k_eff;
            if (k_eff != 0) {
                blb_bsgs_helpers::build_per_half_masks(
                    he, pid_giant, k_eff,
                    giant_mask_no_wrap_2[kk], giant_mask_wrap_2[kk]);
            }
        }
    }

	    vector<vector<Ciphertext>> final_partials(
	        out_block_count, vector<Ciphertext>(bsgs2_final_chunks));
	    vector<vector<char>> final_partial_init(
	        out_block_count, vector<char>(bsgs2_final_chunks, 0));
	#pragma omp parallel for collapse(2) num_threads(bsgs2_final_threads) schedule(dynamic)
		    for (int l = 0; l < out_block_count; l++) {
	        for (int chunk = 0; chunk < bsgs2_final_chunks; chunk++) {
	        Ciphertext ct;
	        bool ct_init = false;
	        const int k_begin = (chunk * n2) / bsgs2_final_chunks;
	        const int k_end = ((chunk + 1) * n2) / bsgs2_final_chunks;
	        for (int k = k_begin; k < k_end; k++) {
	            if (k == 0) {
	                ct = temp_results[l][0];
	                ct_init = true;
	            } else if (!enable_per_half_2) {
	                Ciphertext temp_rot_ct;
	                he->evaluator->rotate_vector(temp_results[l][k], -n1 * k * data.image_size, *(he->gal_keys), temp_rot_ct);
	                if (!ct_init) {
	                    ct = temp_rot_ct;
	                    ct_init = true;
	                } else {
	                    he->evaluator->add_inplace(ct, temp_rot_ct);
	                }
	            } else {
	                Ciphertext temp_rot_ct = temp_results[l][k];
	                blb_bsgs_helpers::rotate_within_each_half_inplace_precomputed(
	                    he, temp_rot_ct, giant_keff_2[k],
	                    giant_mask_no_wrap_2[k], giant_mask_wrap_2[k]);
	                if (!ct_init) {
	                    ct = temp_rot_ct;
	                    ct_init = true;
	                } else {
	                    he->evaluator->add_inplace(ct, temp_rot_ct);
	                }
	            }
	        }
	        if (ct_init) {
	            final_partials[l][chunk] = ct;
	            final_partial_init[l][chunk] = 1;
	        }
	        }
	    }
	#pragma omp parallel for num_threads(blb_he_core_threads_for(final_env, std::max(1, out_block_count))) schedule(dynamic)
		    for (int l = 0; l < out_block_count; l++) {
	        Ciphertext ct;
	        bool ct_init = false;
	        for (int chunk = 0; chunk < bsgs2_final_chunks; chunk++) {
	            if (!final_partial_init[l][chunk]) continue;
	            if (!ct_init) {
	                ct = final_partials[l][chunk];
	                ct_init = true;
	            } else {
	                he->evaluator->add_inplace(ct, final_partials[l][chunk]);
	            }
	        }
	        if (!ct_init) {
	            cerr << "[BLB BSGS2] output block " << l
	                 << " was not initialized in final reduce" << endl;
	            std::exit(1);
	        }
		        result[l] = ct;
	        if (rescale_linear2_products ||
	            (is_linear2 && use_block4_sv_scale_plan)) {
            if (blb_he_internal_debug_dump_enabled()) {
	                Plaintext pt_dbg;
	                vector<double> dec(data.slot_count, 0.0);
	                he->decryptor->decrypt(result[l], pt_dbg);
	                he->encoder->decode(pt_dbg, dec);
	                double absmx = 0.0, sm = 0.0;
	                for (double v : dec) {
	                    if (std::abs(v) > absmx) absmx = std::abs(v);
	                    sm += v;
	                }
	                cout << "[DBG-HE linear_2] pre-bias result"
	                     << " l=" << l
	                     << " lvl=" << result[l].coeff_modulus_size()
	                     << " scale=2^" << log2(result[l].scale())
	                     << " abs-max=" << absmx
	                     << " mean=" << (sm / dec.size())
	                     << " slots[0..7]=";
	                for (int jj = 0; jj < 8; jj++) {
	                    cout << (jj ? "," : "") << dec[jj];
	                }
	                cout << endl;
	            }
	        }
	        Plaintext bias_pt;
	        vector<double> bias_slots(data.slot_count, 0.0);
	        he->encoder->decode(enc_bias[l], bias_slots);
	        he->encoder->encode(
	            bias_slots,
	            result[l].parms_id(),
	            result[l].scale(),
	            bias_pt);
	        he->evaluator->add_plain_inplace(result[l], bias_pt);
	        if (rescale_linear2_products ||
	            (is_linear2 && use_block4_sv_scale_plan)) {
            if (blb_he_internal_debug_dump_enabled()) {
	                Plaintext pt_dbg;
	                vector<double> dec(data.slot_count, 0.0);
	                he->decryptor->decrypt(result[l], pt_dbg);
	                he->encoder->decode(pt_dbg, dec);
	                double absmx = 0.0, sm = 0.0;
	                for (double v : dec) {
	                    if (std::abs(v) > absmx) absmx = std::abs(v);
	                    sm += v;
	                }
	                cout << "[DBG-HE linear_2] post-bias result"
	                     << " l=" << l
	                     << " lvl=" << result[l].coeff_modulus_size()
	                     << " scale=2^" << log2(result[l].scale())
	                     << " abs-max=" << absmx
	                     << " mean=" << (sm / dec.size())
	                     << " slots[0..7]=";
	                for (int jj = 0; jj < 8; jj++) {
	                    cout << (jj ? "," : "") << dec[jj];
	                }
	                cout << endl;
	            }
	        }
	    }

    parms_id_type parms_id = result[0].parms_id();
    shared_ptr<const SEALContext::ContextData> context_data = he->context->get_context_data(parms_id);
    uint32_t flood_bits = SMUDGING_BITLEN_bert2;
    const bool disable_flood = []{
        const char *e = std::getenv("BLB_DISABLE_FLOOD");
        return e && e[0] && e[0] != '0';
    }();
    const bool enable_linear2_flood = []{
        const char *e = std::getenv("BLB_ENABLE_LINEAR2_FLOOD");
        return e && e[0] && e[0] != '0';
    }();
    const bool correctness_scaled_bsgs2 =
        rescale_linear2_products ||
        (is_linear2 && use_block4_sv_scale_plan) ||
        is_ffn2;
    if (correctness_scaled_bsgs2) {
        // The original 81-bit smudging budget assumed the linear_2 output
        // was still carried by the old large-modulus layout. In correctness
        // paths (Block4 Wo with explicit scale planning and Block1 FFN2 at
        // N=16384) the output is immediately consumed by the next LN bridge.
        // A full 81-bit coefficient flood can dominate or exhaust the hidden
        // CKKS noise budget on the short chain, so keep flooding numerically
        // below the fixed-point payload and skip it by default for exact
        // model-vs-plaintext validation.
        int scaled_bits = (int)std::floor(std::log2(result[0].scale())) - 25;
        if (scaled_bits < 1) scaled_bits = 1;
        if (scaled_bits > (int)SMUDGING_BITLEN_bert2)
            scaled_bits = SMUDGING_BITLEN_bert2;
        flood_bits = (uint32_t)scaled_bits;
        if (const char *env = std::getenv("BLB_LINEAR2_FLOOD_BITS")) {
            if (env[0]) {
                try {
                    int v = std::stoi(env);
                    if (v > 0 && v < 128) flood_bits = (uint32_t)v;
                } catch (...) {}
            }
        }
        cout << "[linear_2] flood bits=" << flood_bits
             << " for result scale 2^" << log2(result[0].scale()) << endl;
        if (!enable_linear2_flood) {
            cout << "[linear_2] skip flooding on correctness-scale CKKS output "
                 << "(set BLB_ENABLE_LINEAR2_FLOOD=1 to force)" << endl;
        }
    }
    #pragma omp parallel for
    for (int i = 0; i < result.size(); i++) {
        if (!disable_flood &&
            (!correctness_scaled_bsgs2 || enable_linear2_flood))
            flood_ciphertext(result[i], context_data, flood_bits);
    }
    if (correctness_scaled_bsgs2) {
        if (blb_he_internal_debug_dump_enabled() && !result.empty()) {
            Plaintext pt_dbg;
            vector<double> dec(data.slot_count, 0.0);
            he->decryptor->decrypt(result[0], pt_dbg);
            he->encoder->decode(pt_dbg, dec);
            double absmx = 0.0, sm = 0.0;
            for (double v : dec) {
                if (std::abs(v) > absmx) absmx = std::abs(v);
                sm += v;
            }
            cout << "[DBG-HE linear_2] post-flood result l=0"
                 << " lvl=" << result[0].coeff_modulus_size()
                 << " scale=2^" << log2(result[0].scale())
                 << " abs-max=" << absmx
                 << " mean=" << (sm / dec.size())
                 << " slots[0..7]=";
            for (int jj = 0; jj < 8; jj++) {
                cout << (jj ? "," : "") << dec[jj];
            }
            cout << endl;
        }
    }
    cout << "bert_cp_bsgs_2 time:" << ((high_resolution_clock::now() - start)).count()/1e+9 << endl;
}

// Compute QK^T
// 1. rotate rhs for 128 x 1-step rotations
// 2. mult with lhs (producing 128 cts)
// 3. for each of the 128 cts, rotate for log(32) times, sum together + 1 time batch rotation
// 4. mult masks (1, 0 (x31), 1, 0 (x31), ... ) and sum together (do the first 32 (1st batch) and then the second batch).

void Linear_ckks::bert_cipher_cipher_cross_packing(
	HE_CKKS* he,
	const FCMetadata &data, 
	vector<Ciphertext> Cipher_plain_result, 
	vector<Ciphertext> &results) {
    int rot_ours; // #rot of each head
    auto start = chrono::high_resolution_clock::now();
    if(INPUT_DIM==128){
        if(COMMON_DIM==768){
            rot_ours=840/2;
        }
        else{
            rot_ours=640/2;
        }
    }
    else{
        rot_ours=244/2;
    }
    uint32_t num_rot=0;
    int packing_gap = data.image_size * data.filter_w / data.slot_count * 3;
    int temp_result_size = data.image_size * data.filter_w * 2 / data.slot_count;
    // encode weight/mask once (fake)
    vector<double> pt_1(data.slot_count, 1);
    Plaintext mask_1;
    he->encoder->encode(pt_1,Cipher_plain_result[0].parms_id(), pow(2, he->he_scale), mask_1);
    Ciphertext util_ct;
    {
        he->evaluator->multiply_plain(Cipher_plain_result[0], mask_1,util_ct);
        he->evaluator->relinearize_inplace(util_ct, *(he->relin_keys));
        he->evaluator->rescale_to_next_inplace(util_ct);
        util_ct.scale() = pow(util_ct.scale(),2);
        he->evaluator->rescale_to_next_inplace(util_ct);
    }
    Plaintext mask_2;
    vector<double> vec_mask(data.slot_count,1.0);
    he->encoder->encode(vec_mask, util_ct.parms_id(), pow(2,he->he_scale), mask_2);
    
    // begin computation
    // simulate initial packing transfer from secure outsource ...
    #pragma omp parallel for num_threads(Cipher_plain_result.size())
    for(int i=0;i<Cipher_plain_result.size();i++){
        he->evaluator->multiply_plain_inplace(Cipher_plain_result[i], mask_1);
        he->evaluator->relinearize_inplace(Cipher_plain_result[i], *(he->relin_keys));
        he->evaluator->rescale_to_next_inplace(Cipher_plain_result[i]);
    }
    int num_cmul = 0;
    cout << "scale: " << log2(Cipher_plain_result[0].scale()) << endl;
    #pragma omp parallel for num_threads(PACKING_NUM/2)
    for (int packing_index = 0; packing_index < PACKING_NUM/2; packing_index++) {
        int rot_count=0;
        vector<Ciphertext> rotation_results(data.image_size * 2);
        for (int l = 0; l < temp_result_size; l++) {
            Ciphertext Qi = Cipher_plain_result[l + packing_index * data.image_size * data.filter_w * 2 / data.slot_count];
            Ciphertext Ki = Cipher_plain_result[l + packing_index * data.image_size * data.filter_w * 2 / data.slot_count + data.image_size * data.filter_w * PACKING_NUM / data.slot_count];
            #pragma omp parallel for num_threads(16)
            for (int i = 0; i < data.image_size; i++) {
                vector<Ciphertext> temp_mult;
                if(rot_count<rot_ours){
                    // two rotations inside
                    temp_mult = rotation_by_one_depth3(he, data, Ki, i);
                    rot_count+=2;
                }
                else{
                    temp_mult.push_back(Ki);
                    temp_mult.push_back(Ki);
                }
                if (l == 0) {
                    he->evaluator->multiply(Qi, temp_mult[0], rotation_results[i]);
                    he->evaluator->multiply(Qi, temp_mult[1], rotation_results[i + data.image_size]);
                }
                else {
                    Ciphertext temp_qk;
                    he->evaluator->multiply(Qi, temp_mult[0], temp_qk);
                    he->evaluator->add_inplace(rotation_results[i], temp_qk);
                    he->evaluator->multiply(Qi, temp_mult[1], temp_qk);
                    he->evaluator->add_inplace(rotation_results[i + data.image_size], temp_qk);
                }
                num_cmul+=2;
            }
        }
        // cout << "part 1 ok" << endl;
        // cout << "scale: " << log2(rotation_results[0].scale()) << endl;
        #pragma omp parallel for num_threads(16)
        for (int i = 0; i < data.image_size * 2; i++) {
            he->evaluator->relinearize_inplace(rotation_results[i], *(he->relin_keys));
            he->evaluator->rescale_to_next_inplace(rotation_results[i]);
        }
        // cout << "part 2 ok" << endl;
        int local_rotation = std::ceil(std::log2(data.slot_count / data.image_size / 2));

        // -----------------------------------------------------------------
        // BLB CKKS port: the BFV-BOLT reference originally executed a
        // log-style sum-reduction here ("for k=0..local_rotation-1: ct
        // += rotate_rows(ct, 2^k*image_size)") to combine the d_k stride.
        // The CKKS port disabled the loop ("no need to rotate, all
        // rotations are done before"). Empirically:
        //   * loop OFF: delta QK^T ct0 abs-max = 9.0 (~9x off from 1.04).
        //   * loop ON (per-half): delta QK^T ct0 abs-max = 1093 (~1000x).
        // Neither matches the per-(p,q) outer product. Root cause: the
        // CKKS linear_1's V/Q/K output slot layout differs from the BFV
        // reference's (single-head per ct, 32 d_k strides) — in CKKS we
        // pack 2 heads x 64 d_k strides per ct, which changes the
        // semantics of `local_rotation`. Determining the correct fix
        // (re-pack QKV outputs vs. re-derive log-sum count) is a SEPARATE
        // todo (mhp5b); for now we keep the loop OFF so V remains correct
        // and the QK^T magnitude error stays at the legacy ~10x. Block 3
        // (softmax) consumes QK^T anyway — the magnitude can be folded
        // into the softmax temperature once the layout is identified.
        // -----------------------------------------------------------------
        #pragma omp parallel for num_threads(16)
        for (int i = 0; i < data.image_size * 2; i++) {
            // Local-rotation sum-reduction is intentionally not executed
            // here pending the QK^T layout fix (see comment above).
            // for (int k = 0; k < local_rotation; k++) {
            //     Ciphertext temp2;
            //     blb_bsgs_helpers::rotate_within_each_half_inplace(he, temp2, (int)std::pow(2, k) * data.image_size);
            //     he->evaluator->add_inplace(rotation_results[i], temp2);
            // }
            he->evaluator->multiply_plain_inplace(rotation_results[i], mask_2);
            he->evaluator->rescale_to_next_inplace(rotation_results[i]);
        }
        // cout << "part 3 ok" << endl;
        int num_cts_per_res = data.image_size * data.image_size * 2 / data.slot_count; // 1 or 4
        int num_col_per_ct = data.slot_count / 2 / data.image_size; // 64 or 32

        #pragma omp parallel for num_threads(num_cts_per_res)
        for (int i = 0; i < num_cts_per_res; i++) {
            he->evaluator->add(rotation_results[num_col_per_ct * i], rotation_results[num_col_per_ct * i + data.image_size], results[packing_index * num_cts_per_res + i]);
            for (int j = 1; j < num_col_per_ct; j++) {
                he->evaluator->add_inplace(results[packing_index * num_cts_per_res + i], rotation_results[num_col_per_ct * i + j]);
                he->evaluator->add_inplace(results[packing_index * num_cts_per_res + i], rotation_results[num_col_per_ct * i + j + data.image_size]);
            }
        }
        // cout << "part 4 ok" << endl;
    }
    cout << "num rotations: " << num_rot << endl;
    cout << "cmul: " << num_cmul << endl;
    cout << "qk time:" << ((high_resolution_clock::now() - start)).count()/1e+9 << endl;
    // exit(0);
}

// ===========================================================================
// bert_cipher_cipher_cross_packing_blb: BLB §5.1 matmulcc (Q @ K^T) under MHP
// ===========================================================================
// Algorithm (proven bit-exact correct by `scripts/bsgs_matmulcc.py`):
//
//   For each packing_index pi in [0, PACKING_NUM/2):
//     Q_ct = Cipher_plain_result[pi]                           // 2 heads/ct
//     K_ct = Cipher_plain_result[pi + PACKING_NUM/2]           // 2 heads/ct
//
//     # Step 1+2+3: build prod_t for t in [0, L=image_size)
//     for t in [0, L):
//       if t == 0: K_t = K_ct
//       else:
//         # Inner rotation of K by t (rotate-each-row-of-the-K-block by t).
//         # Composite mask handles BOTH the K-block boundary AND the MHP
//         # head boundary at slot=half_slot.
//         rot_a = rotate_vector(K_ct, t)
//         rot_b = rotate_vector(K_ct, t - L)
//         K_t   = mask_a * rot_a + mask_b * rot_b
//       prod = Q_ct * K_t                                     // ct-ct mult
//       relinearize, rescale
//       # Sum-reduce d_k strides via per-half rotations by 2^j*L
//       for j in [0, log2(D/H)):
//         prod += per_half_rot(prod, 2^j * L)
//       # rescale once at end to control scale growth
//       rescale_to_next(prod)
//
//     # Step 4: assemble num_cts_per_res output cts per packing_index using
//     # a SINGLE combined mask per (c, t_local) that selects the right
//     # block of prod_{t_global} directly at its target slot range.
//     for c in [0, num_cts_per_res):
//       out = 0
//       for t_local in [0, num_col_per_ct):
//         t_global       = c * num_col_per_ct + t_local
//         mask_block_t   = 1 iff slot in [t_local*L, (t_local+1)*L) (per half)
//         out += mask_block_t * prod_{t_global}
//
// Output layout (per ct, after step 4):
//   slot[p + t_local*L]                  = QK^T[2*pi,   p, (p+t_global) mod L]
//   slot[p + t_local*L + half_slot]      = QK^T[2*pi+1, p, (p+t_global) mod L]
//   t_global = c * num_col_per_ct + t_local
//
// Scale strategy follows the BLB block2 diagram used for this port:
//   Q/K input 2^56 -> K baby mask 2^54 -> 2^50
//                  -> K giant mask 2^54 -> 2^44
//   Q input 2^56   -> Q mask slot 2^54 -> 2^50
//                  -> all-1 align 2^60 -> 2^50
//   Q*K            -> 2^94 rescale -> 2^34
//   final mask     -> 2^69 rescale by the 35-bit bottom prime -> 2^34
// The sum-reduce rotations use scale-1 masks only to emulate BFV
// rotate_rows on CKKS's global rotate_vector; they are treated as
// rotations/additions in the logical BLB scale chain.
// ===========================================================================
namespace {

// Inner-rotation mask pair for `t`. For combined use with global rotations
// rot_a = rotate_vector(K, t), rot_b = rotate_vector(K, t - L):
//   K_t = mask_a*rot_a + mask_b*rot_b correctly rotates each L-block by t,
// AND naturally avoids cross-half head leakage because (s mod L) + t < L
// implies (s + t) is in the same half as s.
inline void build_inner_rot_masks_at_scale(
    HE_CKKS *he, const seal::parms_id_type &parms_id, double scale,
    int t, int slot_count, int image_size,
    Plaintext &pt_a, Plaintext &pt_b) {
    std::vector<double> v_a(slot_count, 0.0);
    std::vector<double> v_b(slot_count, 0.0);
    for (int s = 0; s < slot_count; ++s) {
        int s_in_block = s % image_size;
        if (s_in_block + t < image_size) v_a[s] = 1.0;
        else                              v_b[s] = 1.0;
    }
    he->encoder->encode(v_a, parms_id, scale, pt_a);
    he->encoder->encode(v_b, parms_id, scale, pt_b);
}

// Per-half (BFV rotate_rows-emulation) mask pair for rotation amount k_eff
// in [0, half_slot). Used in CKKS to rotate each MHP half independently.
inline void build_per_half_masks_at_scale(
    HE_CKKS *he, const seal::parms_id_type &parms_id, double scale,
    int k_eff, int slot_count,
    Plaintext &pt_no_wrap, Plaintext &pt_wrap) {
    int half_slot = slot_count / 2;
    std::vector<double> v_no_wrap(slot_count, 0.0);
    std::vector<double> v_wrap   (slot_count, 0.0);
    for (int s = 0; s < slot_count; ++s) {
        int s_in = s % half_slot;
        if (s_in + k_eff <  half_slot) v_no_wrap[s] = 1.0;
        if (s_in + k_eff >= half_slot) v_wrap[s]    = 1.0;
    }
    he->encoder->encode(v_no_wrap, parms_id, scale, pt_no_wrap);
    he->encoder->encode(v_wrap,    parms_id, scale, pt_wrap);
}

// Step-4 combined mask: 1 in slots [t_local*L, (t_local+1)*L) of each
// MHP half, 0 elsewhere. Selects the t_local-th L-block of prod_{t_global}
// at its existing slot range (no rotation needed in step 4).
inline void build_step4_block_mask_at_scale(
    HE_CKKS *he, const seal::parms_id_type &parms_id, double scale,
    int t_local, int slot_count, int image_size,
    Plaintext &pt) {
    int half_slot = slot_count / 2;
    std::vector<double> v(slot_count, 0.0);
    for (int half_off : {0, half_slot}) {
        for (int j = 0; j < image_size; ++j) {
            v[half_off + t_local * image_size + j] = 1.0;
        }
    }
    he->encoder->encode(v, parms_id, scale, pt);
}

// MHP4 step-4 mask: select the t_local-th block for every packed head in
// exactly one ciphertext half. Each half is laid out as
//   [head0 R blocks][head1 R blocks][head2 R blocks][head3 R blocks].
inline void build_mhp4_step4_mask_at_scale(
    HE_CKKS *he, const seal::parms_id_type &parms_id, double scale,
    int t_local, bool upper_half, int slot_count, int image_size,
    int head_pack, int slice_cols, Plaintext &pt) {
    int half_slot = slot_count / 2;
    int half_off = upper_half ? half_slot : 0;
    std::vector<double> v(slot_count, 0.0);
    for (int h = 0; h < head_pack; ++h) {
        int block = h * slice_cols + t_local;
        for (int row = 0; row < image_size; ++row) {
            v[half_off + block * image_size + row] = 1.0;
        }
    }
    he->encoder->encode(v, parms_id, scale, pt);
}

// Step-4 half mask: select the t_local-th L-block in exactly one MHP half.
inline void build_step4_half_block_mask_at_scale(
    HE_CKKS *he, const seal::parms_id_type &parms_id, double scale,
    int t_local, int slot_count, int image_size, bool upper_half,
    Plaintext &pt) {
    int half_slot = slot_count / 2;
    int half_off = upper_half ? half_slot : 0;
    std::vector<double> v(slot_count, 0.0);
    for (int j = 0; j < image_size; ++j) {
        v[half_off + t_local * image_size + j] = 1.0;
    }
    he->encoder->encode(v, parms_id, scale, pt);
}

// Dense effective half mask used only as a coefficient selector: multiply by
// this plaintext and reset the ciphertext scale to its old value.
inline void build_effective_half_mask(
    HE_CKKS *he, const seal::parms_id_type &parms_id,
    int slot_count, bool upper_half, Plaintext &pt) {
    const double coeff_mask_scale = std::pow(2.0, blb_bsgs_helpers::kCoeffMaskScaleLog);
    const double effective_one = 1.0 / coeff_mask_scale;
    int half_slot = slot_count / 2;
    int begin = upper_half ? half_slot : 0;
    int end = begin + half_slot;
    std::vector<double> v(slot_count, 0.0);
    for (int s = begin; s < end; ++s) v[s] = effective_one;
    he->encoder->encode(v, parms_id, coeff_mask_scale, pt);
}

inline void multiply_plain_effective_mask_inplace(
    HE_CKKS *he, Ciphertext &ct, const Plaintext &mask) {
    double old_scale = ct.scale();
    he->evaluator->multiply_plain_inplace(ct, mask);
    ct.scale() = old_scale;
}

inline seal::parms_id_type next_parms_id_or_same(
    HE_CKKS *he, const seal::parms_id_type &parms_id) {
    auto cd = he->context->get_context_data(parms_id);
    if (cd && cd->next_context_data()) return cd->next_context_data()->parms_id();
    return parms_id;
}

inline void build_all_one_mask_at_scale(
    HE_CKKS *he, const seal::parms_id_type &parms_id, double scale,
    int slot_count, Plaintext &pt) {
    std::vector<double> v(slot_count, 1.0);
    he->encoder->encode(v, parms_id, scale, pt);
}

inline void rescale_to_next_and_set_scale(
    HE_CKKS *he, Ciphertext &ct, int log_scale) {
    he->evaluator->rescale_to_next_inplace(ct);
    ct.scale() = std::pow(2.0, log_scale);
}

inline int blb_rescale_drop_bits(
    HE_CKKS *he, const seal::parms_id_type &parms_id) {
    auto cd = he->context->get_context_data(parms_id);
    if (!cd) return 60;
    const auto &mods = cd->parms().coeff_modulus();
    if (mods.empty()) return 60;
    return mods.back().bit_count();
}

// Apply per-half rotation by k_eff using PRECOMPUTED masks at INNER_MASK_SCALE.
// Mutates ct in-place. Result has ct.scale = original.scale * INNER_MASK_SCALE.
inline void blb_per_half_rot_inplace_scaled(
    HE_CKKS *he, Ciphertext &ct, int k_eff,
    const Plaintext &pt_no_wrap, const Plaintext &pt_wrap, int slot_count) {
    if (k_eff == 0) return;  // identity
    int half_slot = slot_count / 2;
    Ciphertext rot_a, rot_b;
    he->evaluator->rotate_vector(ct, k_eff,             *(he->gal_keys), rot_a);
    he->evaluator->rotate_vector(ct, k_eff - half_slot, *(he->gal_keys), rot_b);
    he->evaluator->multiply_plain_inplace(rot_a, pt_no_wrap);
    he->evaluator->multiply_plain_inplace(rot_b, pt_wrap);
    he->evaluator->add(rot_a, rot_b, ct);
}

}  // namespace

void Linear_ckks::bert_cipher_cipher_cross_packing_blb(
    HE_CKKS* he,
    const FCMetadata &data,
    vector<Ciphertext> Cipher_plain_result,
    vector<Ciphertext> &results,
    int layer_id) {

    auto t_start = chrono::high_resolution_clock::now();

    const int L              = data.image_size;          // 128
    const int slot_count     = data.slot_count;          // 16384
    const int half_slot      = slot_count / 2;           // 8192
    if (!blb_use_mhp_all_qk_layout(data)) {
        cout << "[BLB MHP-ALL matmulcc] unsupported layout; falling back to legacy"
             << endl;
        bert_cipher_cipher_cross_packing(he, data, Cipher_plain_result, results);
        return;
    }
    const int num_heads      = PACKING_NUM;              // 12 / 16
    const int virtual_heads  = blb_mhp_all_virtual_heads(); // 16 for BERT-base
    const int blocks_per_ct  = blb_mhp_all_blocks_per_ct(data); // 128
    const int qkv_cts_per_kind =
        blb_mhp_all_qkv_cts_per_kind(data);              // 8
    const int qk_cts = blb_mhp_all_qk_cts(data);         // 12 / 16
    const bool aligned_power2 =
        (blocks_per_ct % virtual_heads == 0)
        && ((blocks_per_ct / virtual_heads)
            & ((blocks_per_ct / virtual_heads) - 1)) == 0;

    cout << "[BLB MHP-ALL matmulcc] L=" << L
         << " heads=" << num_heads
         << " virtual_heads=" << virtual_heads
         << " blocks/ct=" << blocks_per_ct
         << " slot=" << data.slot_count
         << " qkv_cts/kind=" << qkv_cts_per_kind
         << " qk_cts=" << qk_cts
         << " reduction=" << (aligned_power2 ? "binary" : "dense-direct")
         << endl;
    cout.flush();

    // -----------------------------------------------------------------
    // Strict MRPC Block2 schedule from the user's diagram:
    //   LN part2:
    //     inv_std 2^31, x-mean 2^31
    //     ct*ct x_mean_over_std 2^62
    //     gamma 2^20 -> ct*pt 2^82, black-node rescale(drop 51) -> 2^31
    //   Q/K projection:
    //     Wq/Wk 2^22 -> ct*pt Q/K 2^53, no rescale
    //   Q branch:
    //     rotQ_mask2 2^15 -> 2^68, no rescale
    //     alignment mask 2^15 -> 2^83, black-node rescale(drop 52) -> 2^31
    //   K branch:
    //     rotKT_mask1 2^15 -> 2^68, no rescale
    //     rotKT_mask2 2^15 -> 2^83, black-node rescale(drop 52) -> 2^31
    //   QK:
    //     ct*ct preprocess_QKT 2^62, no rescale
    //     final mask 2^15 -> 2^77, black-node rescale(drop 49) -> 2^28
    //
    // In strict mode the constants below ignore environment overrides so
    // only the black nodes rescale and the slot count stays at 16384.
    // -----------------------------------------------------------------
    const bool opt_he12 = blb_opt_he12_enabled();
    const bool block2_strict_graph = blb_block2_strict_graph_enabled();
    const bool block2_fused_stage = blb_fused_block2_enabled(layer_id);
    const int kRotMaskScaleLog = block2_fused_stage
        ? 15
        : (block2_strict_graph
        ? 15
        : blb_env_int_local("BLB_BLOCK2_ROT_MASK_HE_SCALE",
                            opt_he12 ? 15 : 54));
    const int kAlignMaskScaleLog = block2_fused_stage
        ? 15
        : (block2_strict_graph
        ? 15
        : blb_env_int_local("BLB_BLOCK2_ALIGN_MASK_HE_SCALE",
                            opt_he12 ? 15 : 60));
    const int kFinalMaskScaleLog = block2_fused_stage
        ? 16
        : (block2_strict_graph
        ? 15
        : blb_env_int_local("BLB_BLOCK2_FINAL_MASK_HE_SCALE",
                            opt_he12 ? 15 : 35));
    const int kAfterFirstMaskLog = block2_fused_stage
        ? 30
        : (block2_strict_graph
        ? 68
        : blb_env_int_local("BLB_BLOCK2_AFTER_MASK1_HE_SCALE",
                            opt_he12 ? 68 : 50));
    const int kAfterSecondKMaskLog = block2_fused_stage
        ? 45
        : (block2_strict_graph
        ? 31
        : blb_env_int_local("BLB_BLOCK2_AFTER_K_MASK2_HE_SCALE",
                            opt_he12 ? 31 : 44));
    const int kAfterSecondQMaskLog = block2_fused_stage
        ? 45
        : (block2_strict_graph
        ? 31
        : blb_env_int_local("BLB_BLOCK2_AFTER_Q_MASK2_HE_SCALE",
                            opt_he12 ? 31 : 50));
    const int kAfterQKLog = block2_fused_stage
        ? 30
        : (block2_strict_graph
        ? 62
        : blb_env_int_local("BLB_BLOCK2_AFTER_QK_HE_SCALE",
                            opt_he12 ? 62 : 34));
    const int kFinalOutLog = block2_fused_stage
        ? 46
        : (block2_strict_graph
        ? 28
        : blb_env_int_local("BLB_BLOCK2_FINAL_OUT_HE_SCALE",
                            opt_he12 ? 28 : 34));
    const bool skip_first_mask_rescale = block2_fused_stage
        ? false
        : (block2_strict_graph
        ? true
        : (blb_env_int_local("BLB_BLOCK2_SKIP_MASK1_RESCALE",
                             opt_he12 ? 1 : 0) != 0));
    const bool skip_second_mask_rescale = block2_fused_stage
        ? true
        : (blb_env_int_local("BLB_BLOCK2_SKIP_MASK2_RESCALE", 0) != 0);
    const bool skip_qk_rescale = block2_fused_stage
        ? false
        : (block2_strict_graph
        ? true
        : (blb_env_int_local("BLB_BLOCK2_SKIP_QK_RESCALE",
                             opt_he12 ? 1 : 0) != 0));
    const bool skip_final_mask_rescale = block2_fused_stage
        ? true
        : (blb_env_int_local("BLB_BLOCK2_SKIP_FINAL_MASK_RESCALE", 0) != 0);

    const char *env_disable_real_project =
        std::getenv("BLB_DISABLE_CTCT_REAL_PROJECT");
    const bool project_ctct_inputs_real =
        !(env_disable_real_project && env_disable_real_project[0] &&
          env_disable_real_project[0] != '0');
    const double qk_final_mask_value =
        project_ctct_inputs_real ? 0.25 : 1.0;

    const double rot_mask_scale   = std::pow(2.0, kRotMaskScaleLog);
    const double align_mask_scale = std::pow(2.0, kAlignMaskScaleLog);
    const double final_mask_scale = std::pow(2.0, kFinalMaskScaleLog);

    const int qk_input_scale_log =
        block2_fused_stage ? 75 : (block2_strict_graph ? 53 : 56);
    cout << "[BLB Block2 strict graph] enabled=" << (block2_strict_graph ? 1 : 0)
         << " fused_stage=" << (block2_fused_stage ? 1 : 0)
         << " slot=" << data.slot_count
         << " scales: Q/K=2^" << qk_input_scale_log
         << ", mask1=2^" << kRotMaskScaleLog
         << " ->2^" << kAfterFirstMaskLog << " (no-rescale="
         << (skip_first_mask_rescale ? 1 : 0) << "), mask2/align=2^"
         << kAlignMaskScaleLog
         << (skip_second_mask_rescale ? " no-rescale->2^" : " ->rescale->2^")
         << kAfterSecondQMaskLog
         << ", QK=2^" << kAfterQKLog << " (no-rescale="
         << (skip_qk_rescale ? 1 : 0) << "), final mask=2^"
         << kFinalMaskScaleLog
         << (skip_final_mask_rescale ? " no-rescale->2^" : " ->rescale->2^")
         << kFinalOutLog
         << endl;

    cout << "[BLB matmulcc DBG] scale-chain input ct count="
         << Cipher_plain_result.size()
         << " raw Q level=" << Cipher_plain_result[0].coeff_modulus_size()
         << " scale=2^" << log2(Cipher_plain_result[0].scale())
         << " (target before QK BSGS: 2^"
         << qk_input_scale_log << ")" << endl; cout.flush();

    // The Q/K input parms_id and the derived parms_id after each rescale.
    const seal::parms_id_type pid_in = Cipher_plain_result[0].parms_id();
    const seal::parms_id_type pid_after_mask1 =
        skip_first_mask_rescale ? pid_in : next_parms_id_or_same(he, pid_in);
    const seal::parms_id_type pid_after_mask2 =
        skip_second_mask_rescale
            ? pid_after_mask1
            : next_parms_id_or_same(he, pid_after_mask1);
    const seal::parms_id_type pid_after_qk =
        skip_qk_rescale ? pid_after_mask2 : next_parms_id_or_same(he, pid_after_mask2);

    // -----------------------------------------------------------------
    // Pre-compute the K baby-step masks at the diagram mask scale.
    // In strict Block2 mode this is 2^15, so Q/K 2^53 multiplied by the
    // first mask reaches 2^68 without a rescale. The second mask/alignment
    // is the black-node rescale point: 2^83 -> 2^31.
    // -----------------------------------------------------------------
    std::vector<Plaintext> mask_a(L), mask_b(L);
    #pragma omp parallel for
    for (int t = 1; t < L; ++t) {
        build_inner_rot_masks_at_scale(he, pid_in, rot_mask_scale, t,
                                       slot_count, L, mask_a[t], mask_b[t]);
    }
    Plaintext one_rot_in_pt, one_rot_after_mask1_pt, one_align_after_mask1_pt;
    build_all_one_mask_at_scale(he, pid_in,          rot_mask_scale,
                                slot_count, one_rot_in_pt);
    build_all_one_mask_at_scale(he, pid_after_mask1, rot_mask_scale,
                                slot_count, one_rot_after_mask1_pt);
    build_all_one_mask_at_scale(he, pid_after_mask1, align_mask_scale,
                                slot_count, one_align_after_mask1_pt);
    cout << "[BLB matmulcc DBG] baby masks built at 2^"
         << kRotMaskScaleLog << " (count=" << (L-1)
         << "), Q alignment mask at 2^" << kAlignMaskScaleLog << endl;
    cout.flush();

    // -----------------------------------------------------------------
    // All-head reduction:
    //   H=16: blocks_per_ct/H = 8, so a binary stride reduction by H*L is
    //         exact and cheap.
    //   H=12: 128 blocks do not divide by 12.  We keep the dense layout and
    //         use direct rotations for each d-slice, masking only boundary
    //         partial slices with effective no-rescale masks.
    // -----------------------------------------------------------------
    std::vector<int> sum_steps;
    if (aligned_power2) {
        int cols_per_chunk = blocks_per_ct / virtual_heads;
        for (int step = 1; step < cols_per_chunk; step <<= 1) {
            sum_steps.push_back(step * virtual_heads * L);
        }
    }
    cout << "[BLB MHP-ALL matmulcc DBG] reduction steps="
         << sum_steps.size()
         << " mode=" << (aligned_power2 ? "binary" : "dense-direct")
         << endl;
    cout.flush();

    auto encode_final_block_mask = [&](int t, int out_idx, Plaintext &pt) {
        const double base_mask_one = aligned_power2
            ? 1.0
            : 1.0 / std::pow(2.0, blb_bsgs_helpers::kCoeffMaskScaleLog);
        const double mask_one = base_mask_one * qk_final_mask_value;
        std::vector<double> v(slot_count, 0.0);
        for (int h = 0; h < num_heads; ++h) {
            int gb = t * num_heads + h;
            if (gb / blocks_per_ct != out_idx) continue;
            int block = gb % blocks_per_ct;
            for (int row = 0; row < L; ++row) {
                v[block * L + row] = mask_one;
            }
        }
        he->encoder->encode(v, pid_after_qk, final_mask_scale, pt);
    };

    auto encode_effective_head_mask =
        [&](uint32_t head_bits, Plaintext &pt) {
            const double coeff_mask_scale =
                std::pow(2.0, blb_bsgs_helpers::kCoeffMaskScaleLog);
            std::vector<double> v(slot_count, 0.0);
            for (int h = 0; h < num_heads; ++h) {
                if ((head_bits & (1u << h)) == 0) continue;
                for (int row = 0; row < L; ++row) {
                    v[h * L + row] = 1.0;
                }
            }
            he->encoder->encode(v, pid_after_qk, coeff_mask_scale, pt);
        };

    std::vector<Plaintext> effective_head_masks;
    std::vector<char> effective_head_mask_ready;
    auto get_effective_head_mask = [&](uint32_t head_bits) -> Plaintext& {
        if (effective_head_masks.empty()) {
            effective_head_masks.resize(1u << num_heads);
            effective_head_mask_ready.assign(1u << num_heads, 0);
        }
        if (!effective_head_mask_ready[head_bits]) {
            encode_effective_head_mask(head_bits,
                                       effective_head_masks[head_bits]);
            effective_head_mask_ready[head_bits] = 1;
        }
        return effective_head_masks[head_bits];
    };

    struct Step4Op {
        int out_idx;
        int rotate_slots;
        Plaintext mask;
    };
    std::vector<std::vector<Step4Op>> step4_ops(L);
    for (int t = 0; t < L; ++t) {
        int base_block = (t * num_heads) % blocks_per_ct;
        int out0 = (t * num_heads) / blocks_per_ct;
        Step4Op op0;
        op0.out_idx = out0;
        op0.rotate_slots = -base_block * L;
        encode_final_block_mask(t, out0, op0.mask);
        step4_ops[t].push_back(std::move(op0));
        int out1 = ((t * num_heads) + (num_heads - 1)) / blocks_per_ct;
        if (out1 != out0) {
            Step4Op op1;
            op1.out_idx = out1;
            op1.rotate_slots = -base_block * L;
            encode_final_block_mask(t, out1, op1.mask);
            step4_ops[t].push_back(std::move(op1));
        }
    }
    cout << "[BLB MHP-ALL matmulcc DBG] final step4 masks built at 2^"
         << kFinalMaskScaleLog << " (t-count=" << L << ")" << endl;
    cout.flush();

    // -----------------------------------------------------------------
    // Diagnostics: dump the t=0 case for pi=0, slot[0..15], to confirm
    // each step produces the right values.
    // -----------------------------------------------------------------
	    auto dump_ct = [&](const Ciphertext &ct, const std::string &tag) {
        if (const char* env = std::getenv("BLB_VERIFY_BLOCK2")) {
            if (!env[0] || env[0] == '0') return;
            Plaintext pt_dbg;
            std::vector<double> dec(slot_count, 0.0);
            std::vector<std::complex<double>> dec_complex;
            he->decryptor->decrypt(ct, pt_dbg);
            he->encoder->decode(pt_dbg, dec);
            he->encoder->decode(pt_dbg, dec_complex);
            double absmx = 0;
            int absmx_idx = -1;
            double imag_absmx = 0;
            for (int idx = 0; idx < (int)dec.size(); idx++) {
                double av = std::abs(dec[idx]);
                if (av > absmx) {
                    absmx = av;
                    absmx_idx = idx;
                }
            }
            for (auto v : dec_complex)
                if (std::abs(v.imag()) > imag_absmx)
                    imag_absmx = std::abs(v.imag());
            cout << "[BLB matmulcc DBG] " << tag
                 << " parms_lvl=" << ct.coeff_modulus_size()
                 << " scale=2^" << log2(ct.scale())
                 << " absmx=" << absmx
                 << " max_idx=" << absmx_idx
                 << " imag_absmx=" << imag_absmx
                 << " slots[0..7]=";
            for (int j = 0; j < 8; j++) cout << (j ? "," : "") << dec[j];
            cout << " imag[0..7]=";
            for (int j = 0; j < 8 && j < (int)dec_complex.size(); j++)
                cout << (j ? "," : "") << dec_complex[j].imag();
            cout << " slots[128..131]=";
            for (int j = 128; j < 132; j++) cout << (j == 128 ? "" : ",") << dec[j];
            cout << endl;
        }
    };
    auto dump_pt = [&](const Plaintext &pt, int n_decode_slots, const std::string &tag) {
        if (const char* env = std::getenv("BLB_VERIFY_BLOCK2")) {
            if (!env[0] || env[0] == '0') return;
            std::vector<double> dec(slot_count, 0.0);
            he->encoder->decode(pt, dec);
            double absmx = 0;
            int n_one = 0;
            for (auto v : dec) {
                if (std::abs(v) > absmx) absmx = std::abs(v);
                if (v > 0.5) n_one++;
            }
            cout << "[BLB matmulcc DBG] " << tag
                 << " scale=2^" << log2(pt.scale())
                 << " absmx=" << absmx
                 << " ones=" << n_one << "/" << slot_count
                 << " slots[0..7]=";
            for (int j = 0; j < 8; j++) cout << (j ? "," : "") << dec[j];
            cout << " slots[128..131]=";
            for (int j = 128; j < 132; j++) cout << (j == 128 ? "" : ",") << dec[j];
            cout << endl;
        }
    };
    if (mask_a.size() > 1) dump_pt(mask_a[1], 16, "inner_mask_a[t=1]");
    if (mask_b.size() > 1) dump_pt(mask_b[1], 16, "inner_mask_b[t=1]");
    if (!step4_ops.empty() && !step4_ops[0].empty())
        dump_pt(step4_ops[0][0].mask, 16, "step4_mask[t=0]");
    // Dump first Q and K cipher inputs (post-QKV BSGS) so we can compare to
    // expected packed input slot[p + k*L] = X[p, k] (or H1[p, k]).
    dump_ct(Cipher_plain_result[0], "INPUT Q_ct[all-head chunk=0] (post-QKV)");
    dump_ct(Cipher_plain_result[qkv_cts_per_kind],
            "INPUT K_ct[all-head chunk=0] (post-QKV)");
    if ((int)Cipher_plain_result.size() > 2 * qkv_cts_per_kind)
        dump_ct(Cipher_plain_result[2 * qkv_cts_per_kind],
                "INPUT V_ct[legacy pi=0] (post-QKV)");
    if (const char *env_qkv_dump = std::getenv("BLB_DUMP_QKV_INPUT_SLOTS")) {
        if (env_qkv_dump[0] && env_qkv_dump[0] != '0') {
            std::ofstream qkv_dump(env_qkv_dump, std::ios::trunc);
            qkv_dump.precision(17);
            for (int i = 0; i < (int)Cipher_plain_result.size(); ++i) {
                Plaintext pt_dbg;
                std::vector<double> dec(slot_count, 0.0);
                he->decryptor->decrypt(Cipher_plain_result[i], pt_dbg);
                he->encoder->decode(pt_dbg, dec);
                const char *tag = "V";
                int local = i - 2 * qkv_cts_per_kind;
                if (i < qkv_cts_per_kind) {
                    tag = "Q";
                    local = i;
                } else if (i < 2 * qkv_cts_per_kind) {
                    tag = "K";
                    local = i - qkv_cts_per_kind;
                }
                qkv_dump << tag << " ct" << i << " local" << local;
                for (double v : dec) qkv_dump << ' ' << v;
                qkv_dump << '\n';
            }
            cout << "[BLB MHP-ALL matmulcc DBG] BLB_DUMP_QKV_INPUT_SLOTS wrote "
                 << Cipher_plain_result.size() << " cts to " << env_qkv_dump
                 << endl;
            cout.flush();
        }
    }

    // -----------------------------------------------------------------
    // Main loop: compute QK^T for all real heads in dense MHP.
    // -----------------------------------------------------------------
    int num_rot = 0, num_cmul = 0, num_coeff_mask = 0, num_ct_ct = 0;
    bool diag = std::getenv("BLB_VERIFY_BLOCK2") &&
                std::getenv("BLB_VERIFY_BLOCK2")[0] &&
                std::getenv("BLB_VERIFY_BLOCK2")[0] != '0';
    auto project_real_inplace = [&](Ciphertext &ct) {
        const double old_scale = ct.scale();
        Ciphertext conj_ct;
        he->evaluator->complex_conjugate(ct, *he->gal_keys, conj_ct);
        he->evaluator->add_inplace(ct, conj_ct);
        ct.scale() = old_scale;
        num_rot += 1;
    };
    if (project_ctct_inputs_real) {
        for (int i = 0; i < 2 * qkv_cts_per_kind; ++i) {
            project_real_inplace(Cipher_plain_result[i]);
        }
        if (diag) {
            cout << "[BLB MHP-ALL matmulcc] projected Q/K ctct inputs to real slots"
                 << " using " << (2 * qkv_cts_per_kind)
                 << " conjugation rotations; final QK mask x"
                 << qk_final_mask_value << endl;
            dump_ct(Cipher_plain_result[0],
                    "INPUT Q_ct[all-head chunk=0] after real projection");
            dump_ct(Cipher_plain_result[qkv_cts_per_kind],
                    "INPUT K_ct[all-head chunk=0] after real projection");
        }
    }

    const char *env_disable_step2_bsgs =
        std::getenv("BLB_DISABLE_QK_STEP2_BSGS");
    const bool use_step2_bsgs =
        aligned_power2 && L == 128
        && !(env_disable_step2_bsgs && env_disable_step2_bsgs[0]
             && env_disable_step2_bsgs[0] != '0');

    if (use_step2_bsgs) {
        constexpr int kBaby = 16;
        const int baby = kBaby;
        const int giant = L / baby;
        cout << "[BLB MHP-ALL matmulcc] step2 BSGS enabled"
             << " baby=" << baby << " giant=" << giant << endl;

        std::vector<Plaintext> q_giant_a(giant), q_giant_b(giant);
        for (int g = 1; g < giant; ++g) {
            int t_q = (L - g * baby) % L;
            build_inner_rot_masks_at_scale(he, pid_after_mask1,
                                           align_mask_scale, t_q,
                                           slot_count, L,
                                           q_giant_a[g], q_giant_b[g]);
        }

        auto encode_bsgs_final_mask =
            [&](int t, int out_idx, int row_shift, bool wrap,
                Plaintext &pt) {
                std::vector<double> v(slot_count, 0.0);
                for (int h = 0; h < num_heads; ++h) {
                    int gb = t * num_heads + h;
                    if (gb / blocks_per_ct != out_idx) continue;
                    int block = gb % blocks_per_ct;
                    for (int row = 0; row < L; ++row) {
                        bool take = true;
                        if (row_shift != 0) {
                            bool row_wrap = row + row_shift >= L;
                            take = (row_wrap == wrap);
                        }
                        if (take) {
                            v[block * L + row] = qk_final_mask_value;
                        }
                    }
                }
                he->encoder->encode(v, pid_after_qk, final_mask_scale, pt);
            };

        struct BsgsStep4Op {
            int out_idx;
            int rotate_no_wrap;
            int rotate_wrap;
            bool has_wrap;
            Plaintext mask_no_wrap;
            Plaintext mask_wrap;
        };
        std::vector<std::vector<BsgsStep4Op>> bsgs_step4_ops(L);
        for (int t = 0; t < L; ++t) {
            int g = t / baby;
            int row_shift = g * baby;
            int base_block = (t * num_heads) % blocks_per_ct;
            int out0 = (t * num_heads) / blocks_per_ct;
            int out1 = ((t * num_heads) + (num_heads - 1)) / blocks_per_ct;
            auto add_step4_op = [&](int out_idx) {
                if (out_idx < 0 || out_idx >= qk_cts) return;
                BsgsStep4Op op;
                op.out_idx = out_idx;
                op.rotate_no_wrap = -base_block * L + row_shift;
                op.rotate_wrap = -base_block * L + row_shift - L;
                op.has_wrap = row_shift != 0;
                encode_bsgs_final_mask(t, out_idx, row_shift, false,
                                       op.mask_no_wrap);
                if (op.has_wrap) {
                    encode_bsgs_final_mask(t, out_idx, row_shift, true,
                                           op.mask_wrap);
                }
                bsgs_step4_ops[t].push_back(std::move(op));
            };
            add_step4_op(out0);
            if (out1 != out0) add_step4_op(out1);
        }

        std::vector<Ciphertext> Q_mid(qkv_cts_per_kind);
        std::vector<std::vector<Ciphertext>> Q_giant(
            qkv_cts_per_kind, std::vector<Ciphertext>(giant));
        std::vector<std::vector<Ciphertext>> K_baby(
            qkv_cts_per_kind, std::vector<Ciphertext>(baby));
        const int qk_prep_q_mid_threads = diag ? 1 :
            blb_he_core_threads_for("BLB_BLOCK2_QK_PREP_THREADS",
                                    qkv_cts_per_kind);
        const int qk_prep_q_giant_threads = diag ? 1 :
            blb_he_core_threads_for("BLB_BLOCK2_QK_PREP_THREADS",
                                    qkv_cts_per_kind * giant);
        const int qk_prep_k_baby_threads = diag ? 1 :
            blb_he_core_threads_for("BLB_BLOCK2_QK_PREP_THREADS",
                                    qkv_cts_per_kind * baby);
        cout << "[BLB HE THREADS] block2_qk_bsgs_prep"
             << " q_mid_threads=" << qk_prep_q_mid_threads
             << " q_giant_threads=" << qk_prep_q_giant_threads
             << " k_baby_threads=" << qk_prep_k_baby_threads
             << " q_mid_items=" << qkv_cts_per_kind
             << " q_giant_items=" << (qkv_cts_per_kind * giant)
             << " k_baby_items=" << (qkv_cts_per_kind * baby) << endl;

#pragma omp parallel for num_threads(qk_prep_q_mid_threads) schedule(dynamic) reduction(+:num_cmul)
        for (int ci = 0; ci < qkv_cts_per_kind; ++ci) {
            Q_mid[ci] = Cipher_plain_result[ci];
            he->evaluator->multiply_plain_inplace(Q_mid[ci], one_rot_in_pt);
            if (skip_first_mask_rescale) {
                Q_mid[ci].scale() = std::pow(2.0, kAfterFirstMaskLog);
            } else {
                rescale_to_next_and_set_scale(he, Q_mid[ci],
                                              kAfterFirstMaskLog);
            }
            num_cmul += 1;
        }

#pragma omp parallel for num_threads(qk_prep_q_giant_threads) schedule(dynamic) reduction(+:num_rot,num_cmul)
        for (int idx = 0; idx < qkv_cts_per_kind * giant; ++idx) {
            const int ci = idx / giant;
            const int g = idx % giant;
            if (g == 0) {
                Q_giant[ci][g] = Q_mid[ci];
                he->evaluator->multiply_plain_inplace(
                    Q_giant[ci][g], one_align_after_mask1_pt);
                num_cmul += 1;
            } else {
                int t_q = (L - g * baby) % L;
                Ciphertext rot_a, rot_b;
                he->evaluator->rotate_vector(
                    Q_mid[ci], t_q, *(he->gal_keys), rot_a);
                he->evaluator->rotate_vector(
                    Q_mid[ci], t_q - L, *(he->gal_keys), rot_b);
                he->evaluator->multiply_plain_inplace(rot_a, q_giant_a[g]);
                he->evaluator->multiply_plain_inplace(rot_b, q_giant_b[g]);
                he->evaluator->add(rot_a, rot_b, Q_giant[ci][g]);
                num_rot += 2;
                num_cmul += 2;
            }
            if (skip_second_mask_rescale) {
                Q_giant[ci][g].scale() =
                    std::pow(2.0, kAfterSecondQMaskLog);
            } else {
                rescale_to_next_and_set_scale(
                    he, Q_giant[ci][g], kAfterSecondQMaskLog);
            }
        }
        if (diag)
            dump_ct(Q_giant[0][0],
                    "Q_giant[chunk=0,g=0] after mask+alignment");

#pragma omp parallel for num_threads(qk_prep_k_baby_threads) schedule(dynamic) reduction(+:num_rot,num_cmul)
        for (int idx = 0; idx < qkv_cts_per_kind * baby; ++idx) {
            const int ci = idx / baby;
            const int i = idx % baby;
            const Ciphertext &K_ct = Cipher_plain_result[qkv_cts_per_kind + ci];
            if (i == 0) {
                K_baby[ci][i] = K_ct;
                he->evaluator->multiply_plain_inplace(
                    K_baby[ci][i], one_rot_in_pt);
                num_cmul += 1;
            } else {
                Ciphertext rot_a, rot_b;
                he->evaluator->rotate_vector(K_ct, i, *(he->gal_keys), rot_a);
                he->evaluator->rotate_vector(K_ct, i - L, *(he->gal_keys),
                                             rot_b);
                he->evaluator->multiply_plain_inplace(rot_a, mask_a[i]);
                he->evaluator->multiply_plain_inplace(rot_b, mask_b[i]);
                he->evaluator->add(rot_a, rot_b, K_baby[ci][i]);
                num_rot += 2;
                num_cmul += 2;
            }
            if (skip_first_mask_rescale) {
                K_baby[ci][i].scale() = std::pow(2.0, kAfterFirstMaskLog);
            } else {
                rescale_to_next_and_set_scale(he, K_baby[ci][i],
                                              kAfterFirstMaskLog);
            }
            he->evaluator->multiply_plain_inplace(
                K_baby[ci][i], one_rot_after_mask1_pt);
            if (skip_second_mask_rescale) {
                K_baby[ci][i].scale() =
                    std::pow(2.0, kAfterSecondKMaskLog);
            } else {
                rescale_to_next_and_set_scale(he, K_baby[ci][i],
                                              kAfterSecondKMaskLog);
            }
            num_cmul += 1;
        }
        if (diag)
            dump_ct(K_baby[0][0], "K_baby[chunk=0,i=0] after masks");

        std::vector<Ciphertext> out_acc(qk_cts);
        std::vector<char> out_init(qk_cts, 0);

        const int qk_product_threads = diag
            ? 1
            : std::max(1, blb_env_int_local(
                            "BLB_BLOCK2_QK_PRODUCT_THREADS", 1));
        if (qk_product_threads > 1) {
            cout << "[BLB MHP-ALL matmulcc] parallel QK product/final-mask "
                 << "threads=" << qk_product_threads
                 << " accum=thread_local_reduce"
                 << " schedule=static" << endl;
        }
        std::vector<std::vector<Ciphertext>> out_acc_by_thread(
            qk_product_threads, std::vector<Ciphertext>(qk_cts));
        std::vector<std::vector<char>> out_init_by_thread(
            qk_product_threads, std::vector<char>(qk_cts, 0));
        auto qk_product_start = std::chrono::high_resolution_clock::now();
        #pragma omp parallel num_threads(qk_product_threads) \
            reduction(+:num_rot,num_cmul,num_ct_ct)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto &local_out_acc = out_acc_by_thread[tid];
            auto &local_out_init = out_init_by_thread[tid];
            #pragma omp for schedule(static)
            for (int t = 0; t < L; ++t) {
                int g = t / baby;
                int i = t % baby;
                Ciphertext prod_acc;
                bool prod_acc_init = false;
                for (int ci = 0; ci < qkv_cts_per_kind; ++ci) {
                    Ciphertext prod;
                    he->evaluator->multiply(Q_giant[ci][g],
                                            K_baby[ci][i], prod);
                    he->evaluator->relinearize_inplace(
                        prod, *(he->relin_keys));
                    if (skip_qk_rescale) {
                        prod.scale() = std::pow(2.0, kAfterQKLog);
                    } else {
                        rescale_to_next_and_set_scale(he, prod,
                                                      kAfterQKLog);
                    }
                    num_ct_ct += 1;
                    if (diag && g == 0 && i == 0 && ci == 0)
                        dump_ct(prod, "prod_bsgs[chunk=0,g=0,i=0] post-Q*K+rescale");
                    if (!prod_acc_init) {
                        prod_acc = prod;
                        prod_acc_init = true;
                    } else {
                        he->evaluator->add_inplace(prod_acc, prod);
                    }
                }

                Ciphertext head_acc = prod_acc;
                for (int step_slots : sum_steps) {
                    Ciphertext rot_pj;
                    he->evaluator->rotate_vector(
                        head_acc, step_slots, *(he->gal_keys), rot_pj);
                    he->evaluator->add_inplace(head_acc, rot_pj);
                    head_acc.scale() = std::pow(2.0, kAfterQKLog);
                    num_rot += 1;
                }

                if (diag && t == 0)
                    dump_ct(head_acc, "head_acc[t=0] all-head reduced");

                for (const BsgsStep4Op &op : bsgs_step4_ops[t]) {
                    Ciphertext branch_acc;
                    bool branch_init = false;
                    auto add_final_branch =
                        [&](int rotate_slots, const Plaintext &mask) {
                            Ciphertext branch = head_acc;
                            if (rotate_slots != 0) {
                                Ciphertext rotated;
                                he->evaluator->rotate_vector(
                                    branch, rotate_slots, *(he->gal_keys),
                                    rotated);
                                branch = rotated;
                                num_rot += 1;
                            }
                            he->evaluator->multiply_plain_inplace(
                                branch, mask);
                            num_cmul += 1;
                            if (!branch_init) {
                                branch_acc = branch;
                                branch_init = true;
                            } else {
                                he->evaluator->add_inplace(branch_acc,
                                                           branch);
                            }
                        };
                    add_final_branch(op.rotate_no_wrap, op.mask_no_wrap);
                    if (op.has_wrap)
                        add_final_branch(op.rotate_wrap, op.mask_wrap);
                    if (skip_final_mask_rescale) {
                        branch_acc.scale() = std::pow(2.0, kFinalOutLog);
                    } else {
                        rescale_to_next_and_set_scale(he, branch_acc,
                                                      kFinalOutLog);
                    }
                    if (diag && t == 0)
                        dump_ct(branch_acc, "step4 masked[t=0,out="
                                             + std::to_string(op.out_idx)
                                             + "]");
                    if (!local_out_init[op.out_idx]) {
                        local_out_acc[op.out_idx] = branch_acc;
                        local_out_init[op.out_idx] = 1;
                    } else {
                        he->evaluator->add_inplace(
                            local_out_acc[op.out_idx], branch_acc);
                    }
                }
            }
        }
        for (int out_idx = 0; out_idx < qk_cts; ++out_idx) {
            for (int tid = 0; tid < qk_product_threads; ++tid) {
                if (!out_init_by_thread[tid][out_idx]) continue;
                if (!out_init[out_idx]) {
                    out_acc[out_idx] = out_acc_by_thread[tid][out_idx];
                    out_init[out_idx] = 1;
                } else {
                    he->evaluator->add_inplace(
                        out_acc[out_idx], out_acc_by_thread[tid][out_idx]);
                }
            }
        }
        cout << "[BLB BLOCK2 QK TIMER] phase=qk_product_thread_local_reduce"
             << " seconds="
             << ((std::chrono::high_resolution_clock::now()
                  - qk_product_start)).count()/1e+9
             << " threads=" << qk_product_threads << endl;

        for (int i = 0; i < qk_cts; ++i) {
            results[i] = out_acc[i];
            if (diag && i < 2)
                dump_ct(results[i],
                        "FINAL out_ct[" + std::to_string(i) + "]");
        }

        cout << "[BLB MHP-ALL matmulcc] num_rot=" << num_rot
             << " num_cmul_rescale_chain=" << num_cmul
             << " num_coeff_masks_no_rescale=" << num_coeff_mask
             << " num_ct_ct=" << num_ct_ct
             << " step2_bsgs=1"
             << " time=" << ((std::chrono::high_resolution_clock::now()
                              - t_start)).count()/1e+9
             << "s" << endl;
        return;
    }

    std::vector<Ciphertext> Q_pre(qkv_cts_per_kind);
    for (int ci = 0; ci < qkv_cts_per_kind; ++ci) {
        Q_pre[ci] = Cipher_plain_result[ci];
        he->evaluator->multiply_plain_inplace(Q_pre[ci], one_rot_in_pt);
        if (skip_first_mask_rescale) {
            Q_pre[ci].scale() = std::pow(2.0, kAfterFirstMaskLog);
        } else {
            rescale_to_next_and_set_scale(he, Q_pre[ci],
                                          kAfterFirstMaskLog);
        }
        he->evaluator->multiply_plain_inplace(Q_pre[ci],
                                              one_align_after_mask1_pt);
        if (skip_second_mask_rescale) {
            Q_pre[ci].scale() = std::pow(2.0, kAfterSecondQMaskLog);
        } else {
            rescale_to_next_and_set_scale(he, Q_pre[ci],
                                          kAfterSecondQMaskLog);
        }
        num_cmul += 2;
        if (diag && ci == 0)
            dump_ct(Q_pre[ci], "Q_pre[chunk=0] after mask+alignment");
    }

    std::vector<Ciphertext> out_acc(qk_cts);
    std::vector<char> out_init(qk_cts, 0);

    for (int t = 0; t < L; ++t) {
        Ciphertext head_acc;
        bool head_acc_init = false;
        Ciphertext prod_acc;
        bool prod_acc_init = false;

        for (int ci = 0; ci < qkv_cts_per_kind; ++ci) {
            Ciphertext K_ct = Cipher_plain_result[qkv_cts_per_kind + ci];
            Ciphertext K_t;
            if (t == 0) {
                K_t = K_ct;
                he->evaluator->multiply_plain_inplace(K_t, one_rot_in_pt);
                num_cmul += 1;
            } else {
                Ciphertext rot_a, rot_b;
                he->evaluator->rotate_vector(K_ct, t, *(he->gal_keys), rot_a);
                he->evaluator->rotate_vector(K_ct, t - L, *(he->gal_keys),
                                             rot_b);
                num_rot += 2;
                he->evaluator->multiply_plain_inplace(rot_a, mask_a[t]);
                he->evaluator->multiply_plain_inplace(rot_b, mask_b[t]);
                num_cmul += 2;
                he->evaluator->add(rot_a, rot_b, K_t);
            }
            if (skip_first_mask_rescale) {
                K_t.scale() = std::pow(2.0, kAfterFirstMaskLog);
            } else {
                rescale_to_next_and_set_scale(he, K_t,
                                              kAfterFirstMaskLog);
            }
            if (diag && ci == 0 && t == 0)
                dump_ct(K_t, "K_t[chunk=0,t=0] after baby mask");
            if (diag && ci == 0 && t == 1)
                dump_ct(K_t, "K_t[chunk=0,t=1] after baby mask");

            he->evaluator->multiply_plain_inplace(K_t, one_rot_after_mask1_pt);
            if (skip_second_mask_rescale) {
                K_t.scale() = std::pow(2.0, kAfterSecondKMaskLog);
            } else {
                rescale_to_next_and_set_scale(he, K_t,
                                              kAfterSecondKMaskLog);
            }
            num_cmul += 1;
            if (diag && ci == 0 && t == 0)
                dump_ct(K_t, "K_t[chunk=0,t=0] after giant mask");

            Ciphertext prod;
            he->evaluator->multiply(Q_pre[ci], K_t, prod);
            he->evaluator->relinearize_inplace(prod, *(he->relin_keys));
            if (skip_qk_rescale) {
                prod.scale() = std::pow(2.0, kAfterQKLog);
            } else {
                rescale_to_next_and_set_scale(he, prod, kAfterQKLog);
            }
            num_ct_ct += 1;
            if (diag && ci == 0 && t == 0)
                dump_ct(prod, "prod[chunk=0,t=0] post-Q*K+rescale");

            if (aligned_power2) {
                if (!prod_acc_init) {
                    prod_acc = prod;
                    prod_acc_init = true;
                } else {
                    he->evaluator->add_inplace(prod_acc, prod);
                }
                continue;
            }

            Ciphertext reduced;
            bool reduced_init = false;
            int start_block = ci * blocks_per_ct;
            int end_block = std::min(start_block + blocks_per_ct,
                                     num_heads * data.filter_w);
            int d0 = start_block / num_heads;
            int d1 = (end_block - 1) / num_heads;
            for (int d = d0; d <= d1; ++d) {
                int src_first = d * num_heads;
                int src_last = src_first + num_heads;
                int valid_begin = std::max(start_block, src_first);
                int valid_end = std::min(end_block, src_last);
                if (valid_begin >= valid_end) continue;
                int shift_blocks = src_first - start_block;
                Ciphertext contrib;
                if (shift_blocks == 0) {
                    contrib = prod;
                } else {
                    he->evaluator->rotate_vector(
                        prod, shift_blocks * L, *(he->gal_keys), contrib);
                    num_rot += 1;
                }
                uint32_t head_bits = 0;
                for (int gb = valid_begin; gb < valid_end; ++gb)
                    head_bits |= (1u << (gb % num_heads));
                Plaintext &slice_mask =
                    get_effective_head_mask(head_bits);
                multiply_plain_effective_mask_inplace(
                    he, contrib, slice_mask);
                num_coeff_mask += 1;
                if (!reduced_init) {
                    reduced = contrib;
                    reduced_init = true;
                } else {
                    he->evaluator->add_inplace(reduced, contrib);
                }
            }

            if (!head_acc_init) {
                head_acc = reduced;
                head_acc_init = true;
            } else {
                he->evaluator->add_inplace(head_acc, reduced);
            }
        }

        if (aligned_power2) {
            head_acc = prod_acc;
            head_acc_init = prod_acc_init;
            for (int step_slots : sum_steps) {
                Ciphertext rot_pj;
                he->evaluator->rotate_vector(head_acc, step_slots,
                                             *(he->gal_keys), rot_pj);
                he->evaluator->add_inplace(head_acc, rot_pj);
                head_acc.scale() = std::pow(2.0, kAfterQKLog);
                num_rot += 1;
            }
        }

        if (diag && t == 0)
            dump_ct(head_acc, "head_acc[t=0] all-head reduced");
        if (diag && t == 1)
            dump_ct(head_acc, "head_acc[t=1] all-head reduced");

        for (const Step4Op &op : step4_ops[t]) {
            Ciphertext masked = head_acc;
            if (op.rotate_slots != 0) {
                Ciphertext rotated;
                he->evaluator->rotate_vector(masked, op.rotate_slots,
                                             *(he->gal_keys), rotated);
                masked = rotated;
                num_rot += 1;
            }
            he->evaluator->multiply_plain_inplace(masked, op.mask);
            if (skip_final_mask_rescale) {
                masked.scale() = std::pow(2.0, kFinalOutLog);
            } else {
                rescale_to_next_and_set_scale(he, masked, kFinalOutLog);
            }
            num_cmul += 1;
            if (diag && t == 0)
                dump_ct(masked, "step4 masked[t=0,out="
                                  + std::to_string(op.out_idx) + "]");
            if (!out_init[op.out_idx]) {
                out_acc[op.out_idx] = masked;
                out_init[op.out_idx] = 1;
            } else {
                he->evaluator->add_inplace(out_acc[op.out_idx], masked);
            }
        }
    }

    for (int i = 0; i < qk_cts; ++i) {
        results[i] = out_acc[i];
        if (diag && i < 2)
            dump_ct(results[i], "FINAL out_ct[" + std::to_string(i) + "]");
    }

    cout << "[BLB MHP-ALL matmulcc] num_rot=" << num_rot
         << " num_cmul_rescale_chain=" << num_cmul
         << " num_coeff_masks_no_rescale=" << num_coeff_mask
         << " num_ct_ct=" << num_ct_ct
         << " time=" << ((std::chrono::high_resolution_clock::now() - t_start)).count()/1e+9
         << "s" << endl;
}

vector<Ciphertext> Linear_ckks::rotation_by_one_depth3(
	HE_CKKS* he,
	const FCMetadata &data,
	const Ciphertext &ct,
	int k) {

    // BLB CKKS port bug-fix: BFV-BOLT's reference (linear.cpp) uses
    // rotate_rows here, which rotates each N/2 half independently.
    // CKKS's rotate_vector is a global cyclic shift and leaks slots
    // across the half boundary, mixing head 2p and head 2p+1 data
    // packed in the lower/upper halves under MHP (BLB §5.1, Fig.7e).
    // For small rotation amounts (|k|, |m| < image_size = 128) the
    // leakage hits ~k slots near each half boundary; downstream Q*K
    // multiply + accumulate amplifies those leaked products into the
    // final QK^T ct, which is empirically ~10x of the correct value.
    int m = -(data.image_size - k);
    Ciphertext ct1 = ct;
    Ciphertext ct2 = ct;
    if (blb_bsgs_helpers::per_half_disabled()) {
        he->evaluator->rotate_vector(ct, k, *(he->gal_keys), ct1);
        he->evaluator->rotate_vector(ct, m, *(he->gal_keys), ct2);
    } else {
        blb_bsgs_helpers::rotate_within_each_half_inplace(he, ct1, k);
        blb_bsgs_helpers::rotate_within_each_half_inplace(he, ct2, m);
    }

    return {ct1, ct2};
}

void Linear_ckks::softmax_v_mhp_all(
    HE_CKKS* he,
    const FCMetadata &data,
    vector<Ciphertext> &softmax_q,
    vector<Ciphertext> &v_t_k,
    vector<Ciphertext> &result,
    int layer_id) {

    auto t_start = chrono::high_resolution_clock::now();
    double blb_plain_encode_s = 0.0;
#define BLB_BLOCK4_SV_TIME_ENCODE(...)                                       \
    do {                                                                     \
        auto blb_encode_start = chrono::high_resolution_clock::now();        \
        __VA_ARGS__;                                                         \
        blb_plain_encode_s +=                                                \
            ((chrono::high_resolution_clock::now() - blb_encode_start)       \
             .count() / 1e+9);                                               \
    } while (0)

    const int L             = data.image_size;     // 128
    const int D_pad         = data.filter_w;       // 128 for S * V_pad
    const int slot_count    = data.slot_count;     // 16384
    const int blocks_per_ct = blb_mhp_all_blocks_per_ct(data);
    const int virtual_heads = blb_mhp_all_virtual_heads();
    const int pack_count    = virtual_heads * D_pad / blocks_per_ct;
    const int out_cts       = PACKING_NUM * L / blocks_per_ct;
    const bool slot_supported =
        slot_count == 16384 ||
        (blb_opt_he12_enabled() && slot_count == 8192);

    if (L != 128 || D_pad != 128 || !slot_supported ||
        (PACKING_NUM != 12 && PACKING_NUM != 16) ||
        (int)softmax_q.size() != pack_count ||
        (int)v_t_k.size() != pack_count ||
        (int)result.size() != out_cts) {
        cerr << "[BLB block4 softmax_v_mhp_all] unsupported layout: "
             << "L=" << L << " D_pad=" << D_pad
             << " slot=" << slot_count
             << " heads=" << PACKING_NUM
             << " softmax_cts=" << softmax_q.size()
             << " v_cts=" << v_t_k.size()
             << " result_cts=" << result.size()
             << " expected pack_count=" << pack_count
             << " out_cts=" << out_cts << endl;
        std::exit(1);
    }

    auto env_int = [](const char *name, int default_value) {
        const char *env = std::getenv(name);
        if (!(env && env[0])) return default_value;
        try { return std::stoi(env); } catch (...) { return default_value; }
    };

    const bool strict_graph =
        env_int("BLB_BLOCK4_STRICT_GRAPH", 0) != 0;
    const bool block4_fused_stage = blb_fused_block4_enabled(layer_id);
		    const bool accurate_inner_masks =
		        env_int("BLB_BLOCK4_INNER_MASK_RESCALE",
	                    strict_graph ? 0 : 1) != 0;
		    const int softmax_in_log =
		        env_int("BLB_BLOCK4_SOFTMAX_IN_SCALE",
                        block4_fused_stage
                            ? 21
                            : (strict_graph ? 35
                                            : (accurate_inner_masks ? 43 : 26)));
	        const int softmax_source_mask_log =
	            env_int("BLB_BLOCK4_SOFTMAX_SOURCE_MASK_SCALE",
                        block4_fused_stage ? 13 : (strict_graph ? 14 : 0));
		    const int after_mask_log =
		        env_int("BLB_BLOCK4_AFTER_MASK_SCALE",
                        block4_fused_stage
                            ? 34
                            : (strict_graph
                                   ? softmax_in_log + softmax_source_mask_log
                                   : 26));
	    const bool skip_softmax_first_mask =
	        env_int("BLB_BLOCK4_SKIP_SOFTMAX_FIRST_MASK",
                    strict_graph ? 0 : 1) != 0;
		    const int kFinalOutLog =
		        env_int("BLB_BLOCK4_FINAL_OUT_SCALE",
                        block4_fused_stage ? 80 : (strict_graph ? 31 : 35));
	    constexpr int kCoeffMaskLog   = blb_bsgs_helpers::kCoeffMaskScaleLog;
		    const int v_direct_log =
		        env_int("BLB_BLOCK4_V_DIRECT_SCALE",
                        block4_fused_stage
                            ? 19
                            : (strict_graph
                                   ? 35
                                   : (accurate_inner_masks ? softmax_in_log
                                                           : after_mask_log)));
	        const int v_source_mask_log =
	            env_int("BLB_BLOCK4_V_SOURCE_MASK_SCALE",
                        block4_fused_stage ? 13 : (strict_graph ? 15 : 0));
	        const int v_after_mask_log =
	            env_int("BLB_BLOCK4_V_AFTER_MASK_SCALE",
                        block4_fused_stage
                            ? 32
                            : (strict_graph
                                   ? v_direct_log + v_source_mask_log
                                   : v_direct_log));
	    const int coeff_mask_log =
	        env_int("BLB_BLOCK4_COEFF_MASK_SCALE", kCoeffMaskLog);
	        const int softmax_coeff_mask_log =
	            env_int("BLB_BLOCK4_SOFTMAX_COEFF_MASK_SCALE",
                        block4_fused_stage ? 13
                                           : (strict_graph ? 14 : coeff_mask_log));
	        const int v_coeff_mask_log =
	            env_int("BLB_BLOCK4_V_COEFF_MASK_SCALE",
                        block4_fused_stage ? 13
                                           : (strict_graph ? 15 : coeff_mask_log));
        const seal::parms_id_type pid_in = softmax_q[0].parms_id();
        const seal::parms_id_type pid_after_softmax_mask =
            ((strict_graph || skip_softmax_first_mask) && !accurate_inner_masks)
            ? pid_in : next_parms_id_or_same(he, pid_in);
        const int accurate_inner_rescale_drop_log =
            blb_rescale_drop_bits(he, pid_in);
        const int accurate_softmax_mask_log =
            after_mask_log + accurate_inner_rescale_drop_log -
            softmax_in_log;
        const int accurate_v_mask_log =
            v_after_mask_log + accurate_inner_rescale_drop_log -
            v_direct_log;
        const int valid_lane_mask_default =
            (virtual_heads > PACKING_NUM) ? 1 : 0;
	    const bool clean_softmax_lanes =
	        env_int("BLB_BLOCK4_SOFTMAX_VALID_LANE_MASK",
                    valid_lane_mask_default) != 0;
	    const bool clean_v_lanes =
	        env_int("BLB_BLOCK4_V_VALID_LANE_MASK",
                    valid_lane_mask_default) != 0;
	    const bool clean_valid_lanes = clean_softmax_lanes || clean_v_lanes;
	    const bool valid_lane_mask_no_rescale =
	        (env_int("BLB_BLOCK4_VALID_LANE_MASK_NORESCALE", 1) != 0) ||
            accurate_inner_masks;
	    const int valid_lane_mask_extra_log =
	        std::max(
	            env_int("BLB_BLOCK4_VALID_LANE_MASK_EXTRA_SCALE",
	                    valid_lane_mask_default ? 0 : 20),
	            valid_lane_mask_no_rescale
	                ? env_int("BLB_BLOCK4_VALID_LANE_MASK_MIN_EFFECTIVE_SCALE",
	                          valid_lane_mask_default ? 8 : 0)
	                : 0);
        const int valid_lane_rescale_drop_log =
            blb_rescale_drop_bits(he, pid_after_softmax_mask);
	    const int valid_lane_mask_log =
	        env_int("BLB_BLOCK4_VALID_LANE_MASK_SCALE",
	                valid_lane_rescale_drop_log);
        const int valid_lane_mask_encode_log =
            env_int("BLB_BLOCK4_VALID_LANE_MASK_ENCODE_SCALE",
                    valid_lane_mask_no_rescale ? 20 : valid_lane_mask_log);
        const int valid_lane_rescale_delta_log =
            valid_lane_mask_no_rescale
            ? 0 : (valid_lane_mask_log - valid_lane_rescale_drop_log);
        const bool merge_valid_lanes_into_graph_source_masks =
            strict_graph && clean_valid_lanes;
        const bool apply_extra_softmax_valid_lane =
            clean_softmax_lanes && !merge_valid_lanes_into_graph_source_masks;
        const bool apply_extra_v_valid_lane =
            clean_v_lanes && !merge_valid_lanes_into_graph_source_masks;
	    const int softmax_operand_log =
	        after_mask_log
	        + ((apply_extra_softmax_valid_lane && valid_lane_mask_no_rescale)
	           ? valid_lane_mask_extra_log
               : ((apply_extra_softmax_valid_lane && !valid_lane_mask_no_rescale)
	              ? valid_lane_rescale_delta_log : 0));
	    const int v_operand_base_log =
	        v_after_mask_log;
	    const int v_operand_log =
	        v_operand_base_log
	        + ((apply_extra_v_valid_lane && valid_lane_mask_no_rescale)
	           ? valid_lane_mask_extra_log
               : ((apply_extra_v_valid_lane && !valid_lane_mask_no_rescale)
	              ? valid_lane_rescale_delta_log : 0));
	    const int product_log = softmax_operand_log + v_operand_log;
        const int product_rescale_drop_log =
            env_int("BLB_BLOCK4_PRODUCT_RESCALE_DROP",
                    strict_graph ? 60 : 60);
	    int final_mask_log = block4_fused_stage
            ? 14
            : (product_rescale_drop_log + kFinalOutLog - product_log);
	    final_mask_log =
	        env_int("BLB_BLOCK4_FINAL_MASK_SCALE",
                        final_mask_log);
	    const bool product_rescale_before_reduction =
	        env_int("BLB_BLOCK4_PRODUCT_RESCALE_BEFORE_REDUCTION",
                        block4_fused_stage ? 0 : (strict_graph ? 1 : 0)) != 0;
		    const bool product_rescale_each_product =
		        product_rescale_before_reduction &&
		        env_int("BLB_BLOCK4_PRODUCT_RESCALE_EACH_PRODUCT", 0) != 0;
	    const bool real_project_inputs =
	        env_int("BLB_BLOCK4_REAL_PROJECT_INPUTS", 0) != 0;
	    const double final_mask_value = real_project_inputs ? 0.25 : 1.0;
	    const seal::parms_id_type pid_operand =
	        clean_valid_lanes
	        ? (valid_lane_mask_no_rescale
	           ? pid_after_softmax_mask
	           : next_parms_id_or_same(he, pid_after_softmax_mask))
	        : pid_after_softmax_mask;
	    const int reduction_log =
	        product_rescale_before_reduction ? kFinalOutLog : product_log;
	    const int placement_mask_log =
	        product_rescale_before_reduction
	        ? env_int("BLB_BLOCK4_PLACEMENT_MASK_SCALE",
                      strict_graph ? 14 : 60)
	        : final_mask_log;
	        const bool final_placement_no_rescale =
	            (block4_fused_stage || product_rescale_before_reduction) &&
	            (env_int("BLB_BLOCK4_FINAL_PLACEMENT_NO_RESCALE",
                         block4_fused_stage ? 1 : (strict_graph ? 1 : 0)) != 0);
        const int placement_output_log = reduction_log + placement_mask_log;
	    int softmax_mask_log = strict_graph
            ? softmax_source_mask_log
            : (60 + after_mask_log - softmax_in_log);
    softmax_mask_log =
        env_int("BLB_BLOCK4_SOFTMAX_FIRST_MASK_SCALE",
                softmax_mask_log);

    const int baby  = 16;
    const int giant = L / baby;
    const int active_softmax_pack_count_default = pack_count;
    const int active_softmax_pack_count = std::min(
        pack_count,
        std::max(0, env_int("BLB_BLOCK4_ACTIVE_SOFTMAX_PACK_CTS",
                            active_softmax_pack_count_default)));
    const int final_row_shift_mode =
        env_int("BLB_BLOCK4_FINAL_ROW_SHIFT_MODE", 0);
    const int wrap_rot_delta =
        env_int("BLB_BLOCK4_WRAP_ROT_DELTA", -L);
    const bool wrap_mask_flip =
        env_int("BLB_BLOCK4_WRAP_MASK_FLIP",
                0) != 0;
    const bool wrap_boundary_drop =
        env_int("BLB_BLOCK4_WRAP_BOUNDARY_DROP",
                0) != 0;
    const bool wrap_boundary_head_offset =
        env_int("BLB_BLOCK4_WRAP_BOUNDARY_HEAD_OFFSET", 0) != 0;
	    const bool inner_boundary_drop =
	        env_int("BLB_BLOCK4_INNER_BOUNDARY_DROP",
	                0) != 0;
	    const int inner_rot_sign =
	        env_int("BLB_BLOCK4_INNER_ROT_SIGN", 1) < 0 ? -1 : 1;
	    const bool inner_mask_pre_rotate =
	        env_int("BLB_BLOCK4_INNER_MASK_PRE_ROTATE",
	                strict_graph ? 1 : 0) != 0;
    const bool aligned_power2 =
        (blocks_per_ct % virtual_heads == 0)
        && (((blocks_per_ct / virtual_heads)
             & ((blocks_per_ct / virtual_heads) - 1)) == 0);
    if (!aligned_power2) {
        cerr << "[BLB block4 softmax_v_mhp_all] expected power-of-two "
             << "virtual-head slice; got blocks_per_ct=" << blocks_per_ct
             << " virtual_heads=" << virtual_heads << endl;
        std::exit(1);
    }

    cout << "[BLB block4 softmax_v_mhp_all] L=" << L
         << " heads=" << PACKING_NUM
         << " virtual_heads=" << virtual_heads
         << " D_pad=" << D_pad
         << " blocks/ct=" << blocks_per_ct
         << " pack_count=" << pack_count
         << " active_softmax_pack_count=" << active_softmax_pack_count
         << " out_cts=" << out_cts
         << " baby=" << baby
         << " giant=" << giant << endl;
		    cout << "[BLB block4 softmax_v_mhp_all] scale chain"
	             << (strict_graph ? " [strict graph]" : "")
                 << (block4_fused_stage ? " [fused stage]" : "")
	             << ": softmax 2^" << softmax_in_log
	         << (strict_graph
                 ? (" --ctpt mask2 no-rescale 2^" +
                    std::to_string(softmax_source_mask_log) + "--> 2^")
                 : (skip_softmax_first_mask
                    ? " --MPC-side aligned--> 2^"
                    : " --mask/rescale--> 2^"))
	         << after_mask_log
	         << ", V^T direct 2^" << v_direct_log
             << (strict_graph
                 ? (" --ctpt mask2 no-rescale 2^" +
                    std::to_string(v_source_mask_log) + "--> 2^" +
                    std::to_string(v_after_mask_log))
                 : "")
	         << ", ct*ct 2^" << product_log;
	    if (product_rescale_before_reduction) {
	        cout << ", dense product mask/rescale -> 2^" << kFinalOutLog
	             << (product_rescale_each_product ? " per-product" : "")
	             << ", placement mask 2^" << placement_mask_log
	             << (final_placement_no_rescale
                     ? (" no-rescale -> 2^" +
                        std::to_string(placement_output_log))
                     : (" -> rescale 2^" +
                        std::to_string(kFinalOutLog)));
		    } else {
		        cout << ", final mask 2^" << final_mask_log
                     << (final_placement_no_rescale
                         ? (" no-rescale -> 2^" +
                            std::to_string(placement_output_log))
                         : (" -> rescale 2^" +
                            std::to_string(kFinalOutLog)));
		    }
	    cout << ", no-rescale coeff masks S=2^" << softmax_coeff_mask_log
             << " V=2^" << v_coeff_mask_log
	         << ", inner-mask="
	         << (accurate_inner_masks
                 ? ("rescale S=2^" +
                    std::to_string(accurate_softmax_mask_log) +
                    " V=2^" + std::to_string(accurate_v_mask_log))
                 : "no-rescale")
	         << ", real-project="
	         << (real_project_inputs ? "on(final mask x1/4)" : "off")
	         << " final-row-shift="
	         << (final_row_shift_mode ? "t" : "giant")
	         << " wrap-delta=" << wrap_rot_delta
	         << " wrap-mask-flip=" << (wrap_mask_flip ? "on" : "off")
	         << " wrap-boundary-drop="
	         << (wrap_boundary_drop ? "on" : "off")
	         << " wrap-boundary-head-offset="
	         << (wrap_boundary_head_offset ? "on" : "off")
		         << " inner-boundary-drop="
		         << (inner_boundary_drop ? "on" : "off")
		         << " inner-rot-sign=" << inner_rot_sign
		         << " inner-mask-order="
		         << (inner_mask_pre_rotate ? "pre-rotate" : "post-rotate")
		         << " valid-lane-mask="
	         << (clean_valid_lanes
                 ? (merge_valid_lanes_into_graph_source_masks
                    ? ("merged-into-source-masks S=2^" +
                       std::to_string(softmax_source_mask_log) +
                       " V=2^" + std::to_string(v_source_mask_log) +
                       " value=0/1")
                    : (valid_lane_mask_no_rescale
                       ? ("no-rescale@2^" +
                          std::to_string(valid_lane_mask_extra_log) +
                          " encode=2^" +
                          std::to_string(valid_lane_mask_encode_log) +
                          " value=0/1")
	                : ("rescale@2^" + std::to_string(valid_lane_mask_log) +
	                   " drop=2^" +
	                   std::to_string(valid_lane_rescale_drop_log) +
	                   " delta=" +
	                   std::to_string(valid_lane_rescale_delta_log))))
	             : "off")
	         << " (S=" << (clean_softmax_lanes ? "on" : "off")
	         << ", V=" << (clean_v_lanes ? "on" : "off") << ")"
	         << endl;
	    cout.flush();
        const bool pure_impl_masks_scale0 =
            env_int("BLB_BLOCK4_IMPL_MASK_SCALE0",
                    0) != 0;
        const bool graph_inner_masks =
            strict_graph && !accurate_inner_masks &&
            (env_int("BLB_BLOCK4_GRAPH_INNER_MASKS", 1) != 0);

	    const seal::parms_id_type pid_for_placement_masks =
	        product_rescale_before_reduction
	        ? next_parms_id_or_same(he, pid_operand)
	        : pid_operand;

	    Plaintext softmax_one_mask;
	    if ((!skip_softmax_first_mask || accurate_inner_masks) &&
            !(merge_valid_lanes_into_graph_source_masks && clean_softmax_lanes)) {
	        const int mask_log =
	            accurate_inner_masks ? accurate_softmax_mask_log
	                                 : softmax_mask_log;
	        BLB_BLOCK4_SV_TIME_ENCODE(build_all_one_mask_at_scale(
	            he, pid_in, std::pow(2.0, mask_log),
	            slot_count, softmax_one_mask));
	    }
        Plaintext v_source_mask;
        if (strict_graph && v_source_mask_log != 0 &&
            !(merge_valid_lanes_into_graph_source_masks && clean_v_lanes)) {
            const int mask_log =
                accurate_inner_masks ? accurate_v_mask_log
                                     : v_source_mask_log;
            const seal::parms_id_type v_source_mask_pid =
                accurate_inner_masks ? pid_in : pid_after_softmax_mask;
            BLB_BLOCK4_SV_TIME_ENCODE(build_all_one_mask_at_scale(
                he, v_source_mask_pid,
                std::pow(2.0, mask_log),
                slot_count, v_source_mask));
        }
	    Plaintext product_rescale_one_mask;
	    if (product_rescale_before_reduction) {
	        BLB_BLOCK4_SV_TIME_ENCODE(build_all_one_mask_at_scale(
	            he, pid_operand, std::pow(2.0, final_mask_log),
	            slot_count, product_rescale_one_mask));
	    }

	        auto build_lane_mask_at_scale =
	            [&](int ct_idx, bool for_v, int mask_scale_log,
	                const seal::parms_id_type &mask_pid, Plaintext &pt,
                    double keep_value = 1.0) {
	            std::vector<double> v(slot_count, 0.0);
	            for (int s = 0; s < slot_count; ++s) {
	                const int block = s / L;
                const int row = s % L;
                const int global_block = ct_idx * blocks_per_ct + block;
                const int head = global_block % virtual_heads;
	                bool keep = head < PACKING_NUM;
	                if (for_v) keep = keep && (row < OUTPUT_DIM);
		                if (keep) v[s] = keep_value;
	            }
	            BLB_BLOCK4_SV_TIME_ENCODE(
	                he->encoder->encode(v, mask_pid,
	                                    std::pow(2.0, mask_scale_log), pt));
	        };

	    auto build_valid_lane_mask =
	        [&](int ct_idx, bool for_v, Plaintext &pt) {
                const int scale_log = valid_lane_mask_no_rescale
                    ? valid_lane_mask_encode_log
                    : valid_lane_mask_log;
                const double keep_value = valid_lane_mask_no_rescale
                    ? std::ldexp(1.0, valid_lane_mask_extra_log - scale_log)
                    : 1.0;
                const seal::parms_id_type mask_pid =
                    accurate_inner_masks
                    ? pid_in
                    : (valid_lane_mask_no_rescale
                       ? pid_after_softmax_mask
                       : next_parms_id_or_same(he, pid_after_softmax_mask));
                build_lane_mask_at_scale(ct_idx, for_v, scale_log, mask_pid,
                                         pt, keep_value);
	        };

        std::vector<Plaintext> softmax_source_lane_masks(pack_count);
        std::vector<Plaintext> v_source_lane_masks(pack_count);
	        if (merge_valid_lanes_into_graph_source_masks) {
	            for (int ci = 0; ci < pack_count; ++ci) {
	                if (clean_softmax_lanes) {
	                    const int mask_log =
	                        accurate_inner_masks ? accurate_softmax_mask_log
	                                             : softmax_source_mask_log;
	                    build_lane_mask_at_scale(ci, false, mask_log,
	                                             pid_in,
	                                             softmax_source_lane_masks[ci]);
	                }
	                if (clean_v_lanes) {
	                    const int mask_log =
	                        accurate_inner_masks ? accurate_v_mask_log
	                                             : v_source_mask_log;
	                    const seal::parms_id_type v_source_mask_pid =
	                        accurate_inner_masks ? pid_in : pid_after_softmax_mask;
	                    build_lane_mask_at_scale(ci, true, mask_log,
	                                             v_source_mask_pid,
	                                             v_source_lane_masks[ci]);
	                }
            }
        }

	    auto build_inner_effective_masks =
	        [&](int t, int no_rescale_mask_log, bool for_v,
	            Plaintext &pt_a, Plaintext &pt_b) {
	            const int mask_log =
	                accurate_inner_masks
                    ? (for_v ? accurate_v_mask_log
                             : accurate_softmax_mask_log)
                    : (graph_inner_masks
                       ? no_rescale_mask_log
                       : (pure_impl_masks_scale0 ? 0 : no_rescale_mask_log));
	            const double coeff_scale = std::pow(2.0, mask_log);
	            const double effective_one =
	                (accurate_inner_masks || graph_inner_masks ||
                     pure_impl_masks_scale0)
                    ? 1.0 : (1.0 / coeff_scale);
            std::vector<double> v_a(slot_count, 0.0);
            std::vector<double> v_b(slot_count, 0.0);
            for (int s = 0; s < slot_count; ++s) {
                const int block = s / L;
                const int row = s % L;
                const int head = block % virtual_heads;
                if (head >= PACKING_NUM) continue;

	                if (inner_mask_pre_rotate) {
	                    if (row >= t) {
	                        if (!for_v || row < OUTPUT_DIM)
	                            v_a[s] = effective_one;
	                    } else {
	                        if (!for_v || row < OUTPUT_DIM)
	                            v_b[s] = effective_one;
	                    }
	                } else {
	                    const int src_row_no_wrap = row + t;
	                    if (inner_boundary_drop && src_row_no_wrap == L) {
	                        continue;
	                    }
	                    const bool no_wrap = src_row_no_wrap < L;
	                    const int src_row_wrap = src_row_no_wrap - L;
	                    if (no_wrap) {
	                        if (!for_v || src_row_no_wrap < OUTPUT_DIM)
	                            v_a[s] = effective_one;
	                    } else {
	                        if (!for_v || src_row_wrap < OUTPUT_DIM)
	                            v_b[s] = effective_one;
	                    }
	                }
            }
	            BLB_BLOCK4_SV_TIME_ENCODE(
	                he->encoder->encode(
	                    v_a,
	                    accurate_inner_masks ? pid_in : pid_operand,
	                    coeff_scale, pt_a));
	            BLB_BLOCK4_SV_TIME_ENCODE(
	                he->encoder->encode(
	                    v_b,
	                    accurate_inner_masks ? pid_in : pid_operand,
	                    coeff_scale, pt_b));
	        };

    auto rotate_inner_no_rescale =
        [&](const Ciphertext &src, int t,
            const Plaintext &pt_a, const Plaintext &pt_b,
            int graph_output_log,
            Ciphertext &dst, int &num_rot, int &num_coeff_masks,
            int &num_cmul_rescale) {
            if (t == 0) {
                dst = src;
                return;
            }
	            Ciphertext rot_a, rot_b;
	            const double old_scale = src.scale();
	            auto multiply_plain_nontransparent =
	                [&](Ciphertext &ct, const Plaintext &pt) {
	                    try {
	                        he->evaluator->multiply_plain_inplace(ct, pt);
                        if (ct.is_transparent()) {
                            return false;
                        }
                        return true;
                    } catch (const std::exception &e) {
                        if (std::string(e.what()).find("transparent") !=
                            std::string::npos) {
                            return false;
                        }
	                        throw;
	                    }
	                };
	            bool has_a = false;
	            bool has_b = false;
	            if (inner_mask_pre_rotate) {
	                Ciphertext masked_a = src;
	                Ciphertext masked_b = src;
	                has_a = multiply_plain_nontransparent(masked_a, pt_a);
	                has_b = multiply_plain_nontransparent(masked_b, pt_b);
	                if (accurate_inner_masks) {
	                    if (has_a) {
	                        rescale_to_next_and_set_scale(
	                            he, masked_a, graph_output_log);
	                        num_cmul_rescale += 1;
	                    }
	                    if (has_b) {
	                        rescale_to_next_and_set_scale(
	                            he, masked_b, graph_output_log);
	                        num_cmul_rescale += 1;
	                    }
	                } else if (graph_inner_masks) {
	                    if (has_a) {
	                        masked_a.scale() = std::pow(2.0, graph_output_log);
	                        num_coeff_masks += 1;
	                    }
	                    if (has_b) {
	                        masked_b.scale() = std::pow(2.0, graph_output_log);
	                        num_coeff_masks += 1;
	                    }
	                } else {
	                    if (has_a) {
	                        masked_a.scale() = old_scale;
	                        num_coeff_masks += 1;
	                    }
	                    if (has_b) {
	                        masked_b.scale() = old_scale;
	                        num_coeff_masks += 1;
	                    }
	                }
	                if (has_a) {
	                    he->evaluator->rotate_vector(
	                        masked_a, inner_rot_sign * t, *(he->gal_keys),
	                        rot_a);
	                    num_rot += 1;
	                }
	                if (has_b) {
	                    he->evaluator->rotate_vector(
	                        masked_b, inner_rot_sign * (t - L),
	                        *(he->gal_keys), rot_b);
	                    num_rot += 1;
	                }
	            } else {
	                he->evaluator->rotate_vector(
	                    src, inner_rot_sign * t, *(he->gal_keys), rot_a);
	                he->evaluator->rotate_vector(
	                    src, inner_rot_sign * (t - L), *(he->gal_keys), rot_b);
	                has_a = multiply_plain_nontransparent(rot_a, pt_a);
	                has_b = multiply_plain_nontransparent(rot_b, pt_b);
	                num_rot += 2;
	            }
	            if (has_a && has_b) {
	                he->evaluator->add(rot_a, rot_b, dst);
	            } else if (has_a) {
	                dst = rot_a;
            } else if (has_b) {
                dst = rot_b;
            } else {
                he->encryptor->encrypt_zero(src.parms_id(), dst);
                dst.scale() = old_scale;
            }
	            if (inner_mask_pre_rotate) {
	                dst.scale() = std::pow(2.0, graph_output_log);
	            } else if (accurate_inner_masks) {
	                rescale_to_next_and_set_scale(he, dst, graph_output_log);
	                num_cmul_rescale += 1;
	            } else if (graph_inner_masks) {
                rot_a.scale() = std::pow(2.0, graph_output_log);
                rot_b.scale() = std::pow(2.0, graph_output_log);
                dst.scale() = std::pow(2.0, graph_output_log);
                num_coeff_masks += 2;
            } else {
                rot_a.scale() = old_scale;
                rot_b.scale() = old_scale;
                dst.scale() = old_scale;
                num_coeff_masks += 2;
            }
        };

	    auto project_real_slots =
	        [&](Ciphertext &ct, int &num_rot) {
	            if (!real_project_inputs) return;
	            const double old_scale = ct.scale();
	            Ciphertext conj;
	            he->evaluator->complex_conjugate(
	                ct, *(he->gal_keys), conj);
	            he->evaluator->add_inplace(ct, conj);
	            ct.scale() = old_scale;
	            num_rot += 1;
	        };

	    std::vector<Plaintext> q_giant_a(giant), q_giant_b(giant);
	    for (int g = 1; g < giant; ++g) {
	        int t_q = (L - g * baby) % L;
	        build_inner_effective_masks(
                t_q, softmax_coeff_mask_log, false,
                q_giant_a[g], q_giant_b[g]);
	    }

	    std::vector<Plaintext> v_baby_a(baby), v_baby_b(baby);
	    for (int i = 1; i < baby; ++i) {
	        build_inner_effective_masks(
                i, v_coeff_mask_log, true,
                v_baby_a[i], v_baby_b[i]);
	    }

    std::vector<int> sum_steps;
    int cols_per_chunk = blocks_per_ct / virtual_heads;
    for (int step = 1; step < cols_per_chunk; step <<= 1) {
        sum_steps.push_back(step * virtual_heads * L);
    }

    std::vector<Plaintext> softmax_valid_lane_masks(pack_count);
    std::vector<Plaintext> v_valid_lane_masks(pack_count);
		    if (apply_extra_softmax_valid_lane || apply_extra_v_valid_lane) {
		        for (int ci = 0; ci < pack_count; ++ci) {
		            if (apply_extra_softmax_valid_lane) {
		                build_valid_lane_mask(ci, false,
		                                      softmax_valid_lane_masks[ci]);
		            }
		            if (apply_extra_v_valid_lane) {
		                build_valid_lane_mask(ci, true, v_valid_lane_masks[ci]);
		            }
		        }
	    }

	    auto encode_bsgs_final_mask =
		        [&](int t, int out_idx, int row_shift, bool wrap,
		            Plaintext &pt) {
		            std::vector<double> v(slot_count, 0.0);
                    bool nonzero = false;
		            for (int h = 0; h < PACKING_NUM; ++h) {
		                int gb = t * PACKING_NUM + h;
		                if (gb / blocks_per_ct != out_idx) continue;
	                int block = gb % blocks_per_ct;
	                for (int row = 0; row < L; ++row) {
                    bool take = true;
                    if (row_shift != 0) {
	                        const int shifted_row = row + row_shift;
	                        const int wrap_boundary =
	                            L + (wrap_boundary_head_offset ? (h + 1) : 0);
	                        if (wrap_boundary_drop &&
	                            shifted_row == wrap_boundary) {
	                            take = false;
	                        } else {
	                            bool row_wrap =
	                                shifted_row >= wrap_boundary;
	                            take = (row_wrap == wrap);
	                        }
	                    }
	                    // V is padded from OUTPUT_DIM=64 to D_pad=128 for
	                    // BLB's square MHP multiply.  The output diagonal is
	                    // cyclic in the padded dimension, but only slots that
	                    // map back to a real V column should survive.
		                    const int real_col = (row + t) % L;
		                    if (take && real_col < OUTPUT_DIM) {
		                        v[block * L + row] = final_mask_value;
                                nonzero = true;
                            }
		                }
		            }
                    if (!nonzero) return false;
		            BLB_BLOCK4_SV_TIME_ENCODE(
		                he->encoder->encode(
		                    v, pid_for_placement_masks,
		                    std::pow(2.0, placement_mask_log), pt));
                    return true;
		        };

	    struct BsgsStep4Op {
	        int out_idx;
	        int rotate_no_wrap;
	        int rotate_wrap;
            bool has_no_wrap;
	        bool has_wrap;
	        Plaintext mask_no_wrap;
	        Plaintext mask_wrap;
    };
    std::vector<std::vector<BsgsStep4Op>> step4_ops(L);
	    for (int t = 0; t < L; ++t) {
	        int g = t / baby;
	        int row_shift = final_row_shift_mode ? t : g * baby;
	        int base_block = (t * PACKING_NUM) % blocks_per_ct;
	        const bool final_source_virtual_base =
	            env_int("BLB_BLOCK4_FINAL_SOURCE_VIRTUAL_BASE", 0) != 0;
	        if (final_source_virtual_base) {
	            const int target_base_block = base_block;
	            const int source_base_block = (t * virtual_heads) % blocks_per_ct;
	            base_block = (source_base_block - target_base_block) % blocks_per_ct;
	            if (base_block < 0) base_block += blocks_per_ct;
	        }
        int out0 = (t * PACKING_NUM) / blocks_per_ct;
        int out1 = ((t * PACKING_NUM) + (PACKING_NUM - 1)) / blocks_per_ct;
        auto add_step4_op = [&](int out_idx) {
            if (out_idx < 0 || out_idx >= out_cts) return;
	            BsgsStep4Op op;
	            op.out_idx = out_idx;
	            op.rotate_no_wrap = -base_block * L + row_shift;
	            op.rotate_wrap = -base_block * L + row_shift + wrap_rot_delta;
	            op.has_no_wrap = encode_bsgs_final_mask(
                    t, out_idx, row_shift, false, op.mask_no_wrap);
	            op.has_wrap = row_shift != 0 &&
                    encode_bsgs_final_mask(
                        t, out_idx, row_shift, wrap_mask_flip ? false : true,
                        op.mask_wrap);
	            if (op.has_no_wrap || op.has_wrap) {
	                step4_ops[t].push_back(std::move(op));
	            }
	        };
        add_step4_op(out0);
        if (out1 != out0) add_step4_op(out1);
    }

    auto dump_ct = [&](const Ciphertext &ct, const std::string &tag) {
        const bool dbg_enabled = blb_he_internal_debug_dump_enabled();
        const char* final_dump_dir = std::getenv("BLB_BLOCK4_RESULT_DUMP_DIR");
        const char* stage_dump_dir = std::getenv("BLB_BLOCK4_STAGE_DUMP_DIR");
        const bool final_dump =
            final_dump_dir && final_dump_dir[0] &&
            tag.find("block4_step4_result_") != std::string::npos;
        const bool stage_dump =
            stage_dump_dir && stage_dump_dir[0] &&
            tag.find("block4_step4_") != std::string::npos &&
            tag.find("block4_step4_result_") == std::string::npos;
        if (!(final_dump || stage_dump || dbg_enabled))
            return;
        const char* dump_filter = std::getenv("BLB_CKKS_DEBUG_DUMP_TAG");
        if (!final_dump && !stage_dump && dump_filter && dump_filter[0] &&
            tag.find(dump_filter) == std::string::npos) {
            return;
        }
        Plaintext pt_dbg;
        std::vector<double> dec(slot_count, 0.0);
        he->decryptor->decrypt(ct, pt_dbg);
        he->encoder->decode(pt_dbg, dec);
        double absmx = 0.0, sm = 0.0;
        for (double v : dec) {
            if (std::abs(v) > absmx) absmx = std::abs(v);
            sm += v;
        }
        cout << "[DBG-HE block4 MHP] " << tag
             << " lvl=" << ct.coeff_modulus_size()
             << " scale=2^" << log2(ct.scale())
             << " abs-max=" << absmx
             << " mean=" << (sm / dec.size())
             << " slots[0..7]=";
        for (int j = 0; j < 8; j++) {
            cout << (j ? "," : "") << dec[j];
        }
        cout << endl;
        const char* dump_dir = final_dump
            ? final_dump_dir
            : (stage_dump ? stage_dump_dir
                          : std::getenv("BLB_CKKS_DEBUG_DUMP_DIR"));
        bool dump_full = dump_dir && dump_dir[0];
        if (!final_dump && !stage_dump && dump_full &&
            dump_filter && dump_filter[0]) {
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
            std::string path = std::string(dump_dir) + "/" + safe + ".txt";
            std::ofstream out(path, std::ios::trunc);
            out.precision(17);
            out << "# tag=" << tag << " size=" << dec.size()
                << " scale_log=" << log2(ct.scale()) << "\n";
            for (double v : dec) out << v << "\n";
            out.close();
            cout << "[DBG-HE block4 MHP] dumped " << tag
                 << " to " << path << endl;
        }
	    };

	    auto dump_t_selected = [&](int t) {
	        const char *env = std::getenv("BLB_BLOCK4_DUMP_T_LIST");
	        if (!(env && env[0])) return false;
	        std::string list(env);
	        size_t pos = 0;
	        while (pos <= list.size()) {
	            size_t next = list.find(',', pos);
	            std::string tok = list.substr(
	                pos, next == std::string::npos ? std::string::npos
	                                               : next - pos);
	            size_t first = tok.find_first_not_of(" \t\r\n");
	            size_t last = tok.find_last_not_of(" \t\r\n");
	            if (first != std::string::npos) {
	                tok = tok.substr(first, last - first + 1);
	                try {
	                    if (std::stoi(tok) == t) return true;
	                } catch (...) {
	                }
	            }
	            if (next == std::string::npos) break;
	            pos = next + 1;
	        }
	        return false;
	    };

		    int num_rot = 0;
	    int num_coeff_masks = 0;
	    int num_cmul_rescale = 0;
	    int num_ct_ct = 0;
	    const bool dump_all_ci =
	        std::getenv("BLB_BLOCK4_DUMP_ALL_CI") &&
	        std::getenv("BLB_BLOCK4_DUMP_ALL_CI")[0] &&
	        std::getenv("BLB_BLOCK4_DUMP_ALL_CI")[0] != '0';
	    const bool dump_product_ci =
	        std::getenv("BLB_BLOCK4_DUMP_PRODUCT_CI") &&
	        std::getenv("BLB_BLOCK4_DUMP_PRODUCT_CI")[0] &&
	        std::getenv("BLB_BLOCK4_DUMP_PRODUCT_CI")[0] != '0';

    std::vector<std::vector<Ciphertext>> S_giant(
        pack_count, std::vector<Ciphertext>(giant));
    const int block4_pre_threads =
        blb_he_core_threads_for("BLB_BLOCK4_PREP_THREADS", pack_count);
    cout << "[BLB HE THREADS] block4_softmax_v_mhp_all prep_threads="
         << block4_pre_threads
         << " product_threads="
         << blb_he_core_threads_for("BLB_BLOCK4_PRODUCT_THREADS", L)
         << " omp_max=" << blb_omp_max_threads_local()
         << " pack_count=" << pack_count
         << " L=" << L << endl;
#pragma omp parallel for num_threads(block4_pre_threads) schedule(static) \
    reduction(+:num_rot,num_coeff_masks,num_cmul_rescale)
	    for (int ci = 0; ci < pack_count; ++ci) {
            int local_num_rot = 0;
            int local_num_coeff_masks = 0;
            int local_num_cmul_rescale = 0;
            const char *dbg_stage = "S begin";
            int dbg_g = -1;
            try {
	        Ciphertext s_raw = softmax_q[ci];
            Ciphertext s_mid;
	        if (strict_graph) {
	            dbg_stage = "S set strict scale";
	            s_raw.scale() = std::pow(2.0, softmax_in_log);
	            if (accurate_inner_masks) {
	                s_mid = s_raw;
	            }
	        } else if (accurate_inner_masks) {
	            dbg_stage = "S set accurate scale";
	            s_raw.scale() = std::pow(2.0, softmax_in_log);
	            s_mid = s_raw;
	        } else if (skip_softmax_first_mask) {
                dbg_stage = "S skip first mask";
                s_mid = s_raw;
	            s_mid.scale() = std::pow(2.0, after_mask_log);
        } else {
            dbg_stage = "S first all-one mask";
            s_mid = s_raw;
            he->evaluator->multiply_plain_inplace(s_mid, softmax_one_mask);
            dbg_stage = "S first all-one rescale";
            rescale_to_next_and_set_scale(he, s_mid, after_mask_log);
            local_num_cmul_rescale += 1;
        }
	        if (strict_graph && !accurate_inner_masks) {
	            dbg_stage = "S project strict";
	            project_real_slots(s_raw, local_num_rot);
            } else {
	            dbg_stage = "S project";
	            project_real_slots(s_mid, local_num_rot);
		            if (apply_extra_softmax_valid_lane) {
		                dbg_stage = "S valid lane mask";
		                he->evaluator->multiply_plain_inplace(
		                    s_mid, softmax_valid_lane_masks[ci]);
	                if (valid_lane_mask_no_rescale) {
	                    dbg_stage = "S valid lane set scale";
	                    s_mid.scale() = std::pow(2.0, softmax_operand_log);
	                    local_num_coeff_masks += 1;
	                } else {
	                    dbg_stage = "S valid lane rescale";
	                    rescale_to_next_and_set_scale(
                            he, s_mid, softmax_operand_log);
	                    local_num_cmul_rescale += 1;
	                }
	            } else if (!accurate_inner_masks &&
	                       s_mid.parms_id() != pid_operand) {
	                dbg_stage = "S mod switch operand";
	                he->evaluator->mod_switch_to_inplace(s_mid, pid_operand);
	                s_mid.scale() = std::pow(2.0, after_mask_log);
	            }
            }
        for (int g = 0; g < giant; ++g) {
            dbg_g = g;
            if (g == 0) {
                if (strict_graph && !accurate_inner_masks) {
                    dbg_stage = "S giant0 assign strict";
                    S_giant[ci][g] = s_raw;
                    if (softmax_source_mask_log != 0) {
                        dbg_stage = "S giant0 source mask";
                        he->evaluator->multiply_plain_inplace(
                            S_giant[ci][g],
                            (merge_valid_lanes_into_graph_source_masks &&
                             clean_softmax_lanes)
                            ? softmax_source_lane_masks[ci]
                            : softmax_one_mask);
                        S_giant[ci][g].scale() =
                            std::pow(2.0, after_mask_log);
                        local_num_coeff_masks += 1;
                    } else {
                        S_giant[ci][g].scale() =
                            std::pow(2.0, after_mask_log);
                    }
                } else {
                    dbg_stage = "S giant0 assign";
                    S_giant[ci][g] = s_mid;
                }
                if (accurate_inner_masks) {
                    dbg_stage = "S giant0 accurate all-one";
                    const Plaintext &s_source_mask =
                        (merge_valid_lanes_into_graph_source_masks &&
                         clean_softmax_lanes)
                        ? softmax_source_lane_masks[ci]
                        : softmax_one_mask;
                    he->evaluator->multiply_plain_inplace(
                        S_giant[ci][g], s_source_mask);
                    dbg_stage = "S giant0 accurate rescale";
                    rescale_to_next_and_set_scale(
                        he, S_giant[ci][g], after_mask_log);
                    local_num_cmul_rescale += 1;
                }
            } else {
                int t_q = (L - g * baby) % L;
                dbg_stage = "S rotate inner";
                rotate_inner_no_rescale(
                    (strict_graph && !accurate_inner_masks) ? s_raw : s_mid,
                    t_q, q_giant_a[g], q_giant_b[g],
                    after_mask_log,
                    S_giant[ci][g], local_num_rot, local_num_coeff_masks,
                    local_num_cmul_rescale);
            }
            dbg_stage = "S set giant scale";
            S_giant[ci][g].scale() = std::pow(2.0, softmax_operand_log);
        }
            num_rot += local_num_rot;
            num_coeff_masks += local_num_coeff_masks;
            num_cmul_rescale += local_num_cmul_rescale;
            } catch (const std::exception &e) {
#pragma omp critical(blb_block4_exception_log)
                {
                    std::cerr << "[BLB block4 softmax_v_mhp_all EXCEPTION]"
                              << " prep=S"
                              << " ci=" << ci
                              << " g=" << dbg_g
                              << " stage=" << dbg_stage
                              << " what=" << e.what()
                              << std::endl;
                    std::cerr.flush();
                    std::cout.flush();
                }
                std::exit(2);
            } catch (...) {
#pragma omp critical(blb_block4_exception_log)
                {
                    std::cerr << "[BLB block4 softmax_v_mhp_all EXCEPTION]"
                              << " prep=S"
                              << " ci=" << ci
                              << " g=" << dbg_g
                              << " stage=" << dbg_stage
                              << " what=<unknown>"
                              << std::endl;
                    std::cerr.flush();
                    std::cout.flush();
                }
                std::exit(2);
            }
	    }
	    if (!S_giant.empty()) dump_ct(S_giant[0][0], "block4_step4_S_giant_0");
	    if (dump_all_ci) {
	        for (int ci = 0; ci < pack_count; ++ci) {
	            dump_ct(S_giant[ci][0], "block4_step4_S_giant_ci" +
	                                     std::to_string(ci));
	        }
	    }

    std::vector<std::vector<Ciphertext>> V_baby(
        pack_count, std::vector<Ciphertext>(baby));
#pragma omp parallel for num_threads(block4_pre_threads) schedule(static) \
    reduction(+:num_rot,num_coeff_masks,num_cmul_rescale)
	    for (int ci = 0; ci < pack_count; ++ci) {
            int local_num_rot = 0;
            int local_num_coeff_masks = 0;
            int local_num_cmul_rescale = 0;
            const char *dbg_stage = "V begin";
            int dbg_i = -1;
            try {
	        Ciphertext v_base = v_t_k[ci];
	        if (!accurate_inner_masks &&
	            v_base.parms_id() != pid_after_softmax_mask) {
	            dbg_stage = "V mod switch after softmax mask";
	            he->evaluator->mod_switch_to_inplace(v_base,
	                                                 pid_after_softmax_mask);
	        }
	        dbg_stage = "V set direct scale";
	        v_base.scale() = std::pow(2.0, v_direct_log);
            Ciphertext v_raw = v_base;
            if (strict_graph && !accurate_inner_masks) {
			    dbg_stage = "V project strict";
			    project_real_slots(v_raw, local_num_rot);
            } else {
	            if (strict_graph && v_source_mask_log != 0 &&
                    !accurate_inner_masks) {
	                dbg_stage = "V source mask";
	                he->evaluator->multiply_plain_inplace(
                        v_base,
                        (merge_valid_lanes_into_graph_source_masks &&
                         clean_v_lanes)
                        ? v_source_lane_masks[ci]
                        : v_source_mask);
	                if (accurate_inner_masks) {
	                    dbg_stage = "V source mask rescale";
	                    rescale_to_next_and_set_scale(
	                        he, v_base, v_after_mask_log);
	                    local_num_cmul_rescale += 1;
	                } else {
	                    v_base.scale() = std::pow(2.0, v_after_mask_log);
	                    local_num_coeff_masks += 1;
	                }
	            }
			    dbg_stage = "V project";
			    project_real_slots(v_base, local_num_rot);
		        if (apply_extra_v_valid_lane) {
		            dbg_stage = "V valid lane mask";
		            he->evaluator->multiply_plain_inplace(
		                v_base, v_valid_lane_masks[ci]);
	                if (valid_lane_mask_no_rescale) {
	                    dbg_stage = "V valid lane set scale";
	                    v_base.scale() = std::pow(2.0, v_operand_log);
	                    local_num_coeff_masks += 1;
	                } else {
	                    dbg_stage = "V valid lane rescale";
	                    rescale_to_next_and_set_scale(
                            he, v_base, v_operand_log);
	                    local_num_cmul_rescale += 1;
	                }
		        } else if (!accurate_inner_masks &&
		                   v_base.parms_id() != pid_operand) {
		            dbg_stage = "V mod switch operand";
		            he->evaluator->mod_switch_to_inplace(v_base, pid_operand);
		            v_base.scale() = std::pow(2.0, v_operand_base_log);
		        }
            }
        for (int i = 0; i < baby; ++i) {
            dbg_i = i;
            if (i == 0) {
                if (strict_graph && !accurate_inner_masks) {
                    dbg_stage = "V baby0 assign strict";
                    V_baby[ci][i] = v_raw;
                    if (v_source_mask_log != 0) {
                        dbg_stage = "V baby0 source mask";
                        he->evaluator->multiply_plain_inplace(
                            V_baby[ci][i],
                            (merge_valid_lanes_into_graph_source_masks &&
                             clean_v_lanes)
                            ? v_source_lane_masks[ci]
                            : v_source_mask);
                        V_baby[ci][i].scale() =
                            std::pow(2.0, v_after_mask_log);
                        local_num_coeff_masks += 1;
                    } else {
                        V_baby[ci][i].scale() =
                            std::pow(2.0, v_after_mask_log);
                    }
                } else {
                    dbg_stage = "V baby0 assign";
                    V_baby[ci][i] = v_base;
                }
                if (accurate_inner_masks) {
                    dbg_stage = "V baby0 accurate mask";
                    const Plaintext &v_source_mask_for_i0 =
                        (merge_valid_lanes_into_graph_source_masks &&
                         clean_v_lanes)
                        ? v_source_lane_masks[ci]
                        : ((strict_graph && v_source_mask_log != 0)
                           ? v_source_mask
                           : softmax_one_mask);
                    he->evaluator->multiply_plain_inplace(
                        V_baby[ci][i], v_source_mask_for_i0);
                    dbg_stage = "V baby0 accurate rescale";
                    rescale_to_next_and_set_scale(
                        he, V_baby[ci][i], v_after_mask_log);
                    local_num_cmul_rescale += 1;
                }
            } else {
                dbg_stage = "V rotate inner";
                rotate_inner_no_rescale(
                    (strict_graph && !accurate_inner_masks) ? v_raw : v_base,
                    i, v_baby_a[i], v_baby_b[i],
                    v_after_mask_log,
                    V_baby[ci][i], local_num_rot, local_num_coeff_masks,
                    local_num_cmul_rescale);
            }
            dbg_stage = "V set baby scale";
            V_baby[ci][i].scale() = std::pow(2.0, v_operand_log);
        }
            num_rot += local_num_rot;
            num_coeff_masks += local_num_coeff_masks;
            num_cmul_rescale += local_num_cmul_rescale;
            } catch (const std::exception &e) {
#pragma omp critical(blb_block4_exception_log)
                {
                    std::cerr << "[BLB block4 softmax_v_mhp_all EXCEPTION]"
                              << " prep=V"
                              << " ci=" << ci
                              << " i=" << dbg_i
                              << " stage=" << dbg_stage
                              << " what=" << e.what()
                              << std::endl;
                    std::cerr.flush();
                    std::cout.flush();
                }
                std::exit(2);
            } catch (...) {
#pragma omp critical(blb_block4_exception_log)
                {
                    std::cerr << "[BLB block4 softmax_v_mhp_all EXCEPTION]"
                              << " prep=V"
                              << " ci=" << ci
                              << " i=" << dbg_i
                              << " stage=" << dbg_stage
                              << " what=<unknown>"
                              << std::endl;
                    std::cerr.flush();
                    std::cout.flush();
                }
                std::exit(2);
            }
	    }
	    if (!V_baby.empty()) dump_ct(V_baby[0][0], "block4_step4_V_baby_0");
	    if (!V_baby.empty() && V_baby[0].size() > 8) {
	        dump_ct(V_baby[0][1], "block4_step4_V_baby_ci0_i1");
	        dump_ct(V_baby[0][8], "block4_step4_V_baby_ci0_i8");
	        dump_ct(V_baby[0][15], "block4_step4_V_baby_ci0_i15");
	    }
	    if (dump_all_ci) {
	        for (int ci = 0; ci < pack_count; ++ci) {
	            dump_ct(V_baby[ci][0], "block4_step4_V_baby_ci" +
	                                    std::to_string(ci));
	        }
	    }

    std::vector<Ciphertext> out_acc(out_cts);
    std::vector<char> out_init(out_cts, 0);

    struct Block4Partial {
        int out_idx;
        Ciphertext ct;
    };
    struct Block4Stats {
        int num_rot = 0;
        int num_cmul_rescale = 0;
        int num_ct_ct = 0;
        int num_coeff_masks = 0;
    };
    auto reduce_partial = [&](Block4Partial &partial) {
        if (!out_init[partial.out_idx]) {
            out_acc[partial.out_idx] = std::move(partial.ct);
            out_init[partial.out_idx] = 1;
        } else {
            he->evaluator->add_inplace(out_acc[partial.out_idx],
                                       partial.ct);
        }
    };
    auto compute_t = [&](int t,
                         std::vector<Block4Partial> &partials,
                         Block4Stats &stats) {
            const int g = t / baby;
            const int i = t % baby;
            const char *dbg_stage = "product begin";
            int dbg_ci = -1;
	            int dbg_si = -1;
	            int dbg_out_idx = -1;
	            Ciphertext prod_acc;
	            bool prod_acc_init = false;
	            const bool dump_this_t = dump_t_selected(t);
	            try {
	            for (int ci = 0; ci < pack_count; ++ci) {
	                if (ci >= active_softmax_pack_count) {
	                    continue;
	                }
	                dbg_ci = ci;
	                if (dump_this_t && dump_product_ci &&
	                    (ci == 0 || ci == 1 || ci == pack_count - 1)) {
	                    dump_ct(S_giant[ci][g],
	                            "block4_step4_S_giant_ci" +
	                            std::to_string(ci) + "_g" +
	                            std::to_string(g) + "_t" +
	                            std::to_string(t));
	                    dump_ct(V_baby[ci][i],
	                            "block4_step4_V_baby_ci" +
	                            std::to_string(ci) + "_i" +
	                            std::to_string(i) + "_t" +
	                            std::to_string(t));
	                }
	                dbg_stage = "ct-ct multiply";
	                Ciphertext prod;
	                he->evaluator->multiply(S_giant[ci][g],
	                                        V_baby[ci][i], prod);
	                dbg_stage = "relinearize product";
	                he->evaluator->relinearize_inplace(prod, *(he->relin_keys));
	                dbg_stage = "set product scale";
	                prod.scale() = std::pow(2.0, product_log);
	                stats.num_ct_ct += 1;
	                if (product_rescale_each_product) {
	                    dbg_stage = "product rescale mask per product";
	                    he->evaluator->multiply_plain_inplace(
	                        prod, product_rescale_one_mask);
	                    dbg_stage = "product rescale per product";
	                    rescale_to_next_and_set_scale(he, prod, kFinalOutLog);
	                    stats.num_cmul_rescale += 1;
	                }
		                if ((g == 0 && i == 0 &&
		                     (dump_all_ci || ci == 0 || ci == 1 ||
		                      ci == pack_count - 1)) ||
		                    (dump_this_t && dump_product_ci)) {
                    dump_ct(prod, "block4_step4_prod_ci" +
                                  std::to_string(ci) + "_t" +
                                  std::to_string(t));
                    if (ci == 0) {
                        if (const char* env_stop =
                                std::getenv("BLB_STOP_AFTER_BLOCK4_PROD")) {
                            if (env_stop[0] && env_stop[0] != '0') {
                                cout << "[BLB block4] stop after first "
                                     << "softmax*V product" << endl;
                                std::exit(0);
                            }
                        }
                    }
                }
                if (!prod_acc_init) {
                    dbg_stage = "init product accumulator";
                    prod_acc = prod;
                    prod_acc_init = true;
	                } else {
	                    dbg_stage = "add product accumulator";
	                    he->evaluator->add_inplace(prod_acc, prod);
	                }
	            }
	            if (product_rescale_before_reduction &&
	                !product_rescale_each_product) {
	                dbg_stage = "product rescale mask";
	                he->evaluator->multiply_plain_inplace(
	                    prod_acc, product_rescale_one_mask);
	                dbg_stage = "product rescale";
	                rescale_to_next_and_set_scale(he, prod_acc, kFinalOutLog);
	                stats.num_cmul_rescale += 1;
	            }

		            Ciphertext head_acc = prod_acc;
		            if (t == 0 || dump_this_t) {
		                dump_ct(prod_acc,
		                        "block4_step4_prod_acc_t0_before_reduce");
		                if (dump_this_t) {
		                    dump_ct(prod_acc,
		                            "block4_step4_prod_acc_t" +
		                            std::to_string(t) + "_before_reduce");
		                }
		            }
		            for (int si = 0; si < (int)sum_steps.size(); ++si) {
	                dbg_stage = "head reduce rotate";
	                dbg_si = si;
	                int step_slots = sum_steps[si];
	                Ciphertext rot_pj;
	                he->evaluator->rotate_vector(head_acc, step_slots,
	                                             *(he->gal_keys), rot_pj);
		                if (t == 0 || dump_this_t) {
		                    dump_ct(rot_pj, "block4_step4_rot_t0_step" +
		                                    std::to_string(si));
		                    if (dump_this_t) {
		                        dump_ct(rot_pj, "block4_step4_rot_t" +
		                                        std::to_string(t) + "_step" +
		                                        std::to_string(si));
		                    }
		                }
		                dbg_stage = "head reduce add";
		                he->evaluator->add_inplace(head_acc, rot_pj);
		                head_acc.scale() = std::pow(2.0, reduction_log);
		                if (t == 0 || dump_this_t) {
		                    dump_ct(head_acc, "block4_step4_head_acc_t0_step" +
		                                      std::to_string(si));
		                    if (dump_this_t) {
		                        dump_ct(head_acc, "block4_step4_head_acc_t" +
		                                          std::to_string(t) + "_step" +
		                                          std::to_string(si));
		                    }
		                }
	                stats.num_rot += 1;
	            }
		            if (t == 0) dump_ct(head_acc, "block4_step4_head_acc_t0");
		            if (dump_this_t) {
		                dump_ct(head_acc, "block4_step4_head_acc_t" +
		                                  std::to_string(t));
		            }
		            if (t == 8) dump_ct(head_acc, "block4_step4_head_acc_t8");
	            if (t == 16) dump_ct(head_acc, "block4_step4_head_acc_t16");
	            if (t == 64) dump_ct(head_acc, "block4_step4_head_acc_t64");
	            if (t == 0) {
	                if (const char* env_stop =
	                        std::getenv("BLB_STOP_AFTER_BLOCK4_HEAD_ACC")) {
	                    if (env_stop[0] && env_stop[0] != '0') {
	                        cout << "[BLB block4] stop after t=0 head_acc"
	                             << endl;
	                        std::exit(0);
	                    }
	                }
	            }

            for (const BsgsStep4Op &op : step4_ops[t]) {
                dbg_out_idx = op.out_idx;
                Ciphertext branch_acc;
                bool branch_init = false;
		        auto add_final_branch =
		                    [&](int rotate_slots, const Plaintext &mask) {
                        dbg_stage = "final branch copy";
                        Ciphertext branch = head_acc;
		                        if (rotate_slots != 0) {
                            dbg_stage = "final branch rotate";
                            Ciphertext rotated;
                            he->evaluator->rotate_vector(
                                branch, rotate_slots, *(he->gal_keys),
                                rotated);
		                            branch = rotated;
		                            stats.num_rot += 1;
		                        }
		                        if (dump_this_t) {
		                            dump_ct(branch,
		                                    "block4_step4_branch_t" +
		                                    std::to_string(t) +
		                                    "_out" +
		                                    std::to_string(op.out_idx) +
		                                    "_rot" +
		                                    std::to_string(rotate_slots) +
		                                    "_pre_mask");
		                        }
		                        dbg_stage = "final branch mask";
		                        he->evaluator->multiply_plain_inplace(branch, mask);
	                            if (final_placement_no_rescale) {
                                dbg_stage = "final branch set scale";
                                branch.scale() =
                                    std::pow(2.0, placement_output_log);
                                stats.num_coeff_masks += 1;
		                        }
		                        if (dump_this_t) {
		                            dump_ct(branch,
		                                    "block4_step4_branch_t" +
		                                    std::to_string(t) +
		                                    "_out" +
		                                    std::to_string(op.out_idx) +
		                                    "_rot" +
		                                    std::to_string(rotate_slots) +
		                                    "_post_mask");
		                        }
	                        if (!branch_init) {
	                            dbg_stage = "init branch accumulator";
	                            branch_acc = branch;
	                            branch_init = true;
                        } else {
                            dbg_stage = "add branch accumulator";
                            he->evaluator->add_inplace(branch_acc, branch);
                        }
                    };
		                if (op.has_no_wrap) {
                            add_final_branch(op.rotate_no_wrap,
                                             op.mask_no_wrap);
                        }
		                if (op.has_wrap) {
                            add_final_branch(op.rotate_wrap, op.mask_wrap);
                        }
                        if (!branch_init) continue;
                    if (final_placement_no_rescale) {
                        branch_acc.scale() =
                            std::pow(2.0, placement_output_log);
                    } else {
	                    dbg_stage = "final branch rescale";
	                    rescale_to_next_and_set_scale(
                            he, branch_acc, kFinalOutLog);
	                    stats.num_cmul_rescale += 1;
                    }
	                partials.push_back(
                        Block4Partial{op.out_idx, std::move(branch_acc)});
            }
            } catch (const std::exception &e) {
#pragma omp critical(blb_block4_exception_log)
                {
                    std::cerr << "[BLB block4 softmax_v_mhp_all EXCEPTION]"
                              << " product"
                              << " t=" << t
                              << " g=" << g
                              << " i=" << i
                              << " ci=" << dbg_ci
                              << " si=" << dbg_si
                              << " out_idx=" << dbg_out_idx
                              << " stage=" << dbg_stage
                              << " what=" << e.what()
                              << std::endl;
                    std::cerr.flush();
                    std::cout.flush();
                }
                std::exit(2);
            } catch (...) {
#pragma omp critical(blb_block4_exception_log)
                {
                    std::cerr << "[BLB block4 softmax_v_mhp_all EXCEPTION]"
                              << " product"
                              << " t=" << t
                              << " g=" << g
                              << " i=" << i
                              << " ci=" << dbg_ci
                              << " si=" << dbg_si
                              << " out_idx=" << dbg_out_idx
                              << " stage=" << dbg_stage
                              << " what=<unknown>"
                              << std::endl;
                    std::cerr.flush();
                    std::cout.flush();
                }
                std::exit(2);
            }
    };

    const int block4_product_threads =
        blb_he_core_threads_for("BLB_BLOCK4_PRODUCT_THREADS", L);
    const bool global_he_debug = blb_he_internal_debug_dump_enabled();
    const char *global_dbg_filter =
        std::getenv("BLB_HE_INTERNAL_DEBUG_DUMP_TAG");
    if (!(global_dbg_filter && global_dbg_filter[0])) {
        global_dbg_filter = std::getenv("BLB_CKKS_HE_INTERNAL_DEBUG_TAG");
    }
    const bool block4_internal_global_debug =
        global_he_debug &&
        (!(global_dbg_filter && global_dbg_filter[0]) ||
         std::string("block4_step4_").find(global_dbg_filter) !=
             std::string::npos ||
         std::string("block4_mpc2ckks_").find(global_dbg_filter) !=
             std::string::npos);
    const bool debug_or_stop =
        dump_all_ci ||
        block4_internal_global_debug ||
        (std::getenv("BLB_BLOCK4_RESULT_DUMP_DIR") &&
         std::getenv("BLB_BLOCK4_RESULT_DUMP_DIR")[0]) ||
        (std::getenv("BLB_STOP_AFTER_BLOCK4_PROD") &&
         std::getenv("BLB_STOP_AFTER_BLOCK4_PROD")[0] &&
         std::getenv("BLB_STOP_AFTER_BLOCK4_PROD")[0] != '0') ||
        (std::getenv("BLB_STOP_AFTER_BLOCK4_HEAD_ACC") &&
         std::getenv("BLB_STOP_AFTER_BLOCK4_HEAD_ACC")[0] &&
         std::getenv("BLB_STOP_AFTER_BLOCK4_HEAD_ACC")[0] != '0');
    const bool enable_parallel_t =
        blb_env_int_local("BLB_BLOCK4_PARALLEL_T", 1) != 0 &&
        block4_product_threads > 1 && !debug_or_stop;
    cout << "[BLB HE THREADS] block4_softmax_v_mhp_all t_parallel="
         << (enable_parallel_t ? 1 : 0)
         << " threads=" << (enable_parallel_t ? block4_product_threads : 1)
         << " debug_or_stop=" << (debug_or_stop ? 1 : 0) << endl;
    if (enable_parallel_t) {
        std::vector<std::vector<Block4Partial>> partials_by_t(L);
        std::vector<Block4Stats> stats_by_thread(block4_product_threads);
#pragma omp parallel for num_threads(block4_product_threads) schedule(dynamic)
        for (int t = 0; t < L; ++t) {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            compute_t(t, partials_by_t[t], stats_by_thread[tid]);
        }
        for (const auto &st : stats_by_thread) {
            num_rot += st.num_rot;
            num_cmul_rescale += st.num_cmul_rescale;
            num_ct_ct += st.num_ct_ct;
            num_coeff_masks += st.num_coeff_masks;
        }
        for (int t = 0; t < L; ++t) {
            for (auto &partial : partials_by_t[t])
                reduce_partial(partial);
        }
    } else {
        std::vector<Block4Partial> partials;
        Block4Stats stats;
        for (int t = 0; t < L; ++t) {
            compute_t(t, partials, stats);
        }
        num_rot += stats.num_rot;
        num_cmul_rescale += stats.num_cmul_rescale;
        num_ct_ct += stats.num_ct_ct;
        num_coeff_masks += stats.num_coeff_masks;
        for (auto &partial : partials)
            reduce_partial(partial);
    }

    for (int i = 0; i < out_cts; ++i) {
        if (!out_init[i]) {
            cerr << "[BLB block4 softmax_v_mhp_all] output ct " << i
                 << " was not initialized" << endl;
            std::exit(1);
        }
        result[i] = out_acc[i];
    }
    if (!result.empty()) dump_ct(result[0], "block4_step4_result_0");
    if (dump_all_ci) {
        for (int i = 0; i < (int)result.size(); ++i) {
            dump_ct(result[i], "block4_step4_result_" + std::to_string(i));
        }
    }
    if (const char *env_stop = std::getenv("BLB_STOP_AFTER_BLOCK4_SV_RESULT")) {
        if (env_stop[0] && env_stop[0] != '0') {
            cout << "[BLB block4] stop after softmax*V result" << endl;
            std::exit(0);
        }
    }

	    cout << "[BLB block4 softmax_v_mhp_all] num_rot=" << num_rot
         << " num_cmul_rescale_chain=" << num_cmul_rescale
         << " num_coeff_masks_no_rescale=" << num_coeff_masks
         << " num_ct_ct=" << num_ct_ct
         << " offline_plain_encode=" << blb_plain_encode_s
         << " time=" << ((chrono::high_resolution_clock::now()
                          - t_start)).count()/1e+9
         << "s" << endl;
    cout << "[BLB BLOCK4 OFFLINE] phase=softmax_v_mhp_all_plain_encode_offline_reusable"
         << " seconds=" << blb_plain_encode_s << endl;
#undef BLB_BLOCK4_SV_TIME_ENCODE
}

void Linear_ckks::block4_mhp_sv_to_linear2_input(
    HE_CKKS* he,
    const FCMetadata &data_sv,
    const vector<Ciphertext> &sv_mhp,
    vector<Ciphertext> &linear2_input) {

    const int L             = data_sv.image_size;
    const int D_pad         = data_sv.filter_w;
    const int slot_count    = data_sv.slot_count;
    const int heads         = PACKING_NUM;
    const int value_dim     = OUTPUT_DIM;
    const int blocks_per_ct = slot_count / L;
    const int expected_in   = heads * L / blocks_per_ct;
    const int expected_out  = heads * value_dim * L / slot_count;
    const bool slot_supported =
        slot_count == 16384 ||
        (blb_opt_he12_enabled() && slot_count == 8192);

    if (L != 128 || D_pad != 128 || !slot_supported ||
        (heads != 12 && heads != 16) ||
        (int)sv_mhp.size() != expected_in) {
        cerr << "[BLB block4 sv->Wo] unsupported layout: "
             << "L=" << L << " D_pad=" << D_pad
             << " slot=" << slot_count
             << " heads=" << heads
             << " sv_cts=" << sv_mhp.size()
             << " expected_in=" << expected_in
             << " expected_out=" << expected_out << endl;
        std::exit(1);
    }

    if (expected_out <= 0) {
        cerr << "[BLB block4 sv->Wo] invalid output ct count" << endl;
        std::exit(1);
    }

	    const seal::parms_id_type pid = sv_mhp[0].parms_id();
	    const double old_scale = sv_mhp[0].scale();
    for (int i = 1; i < (int)sv_mhp.size(); ++i) {
        if (sv_mhp[i].parms_id() != pid) {
            cerr << "[BLB block4 sv->Wo] sv_mhp ciphertext levels differ"
                 << endl;
            std::exit(1);
        }
    }

	    auto env_int = [](const char *name, int default_value) {
	        const char *env = std::getenv(name);
	        if (!(env && env[0])) return default_value;
	        try { return std::stoi(env); } catch (...) { return default_value; }
	    };
	        const bool strict_graph =
	            env_int("BLB_BLOCK4_STRICT_GRAPH", 0) != 0;
        const bool wo_colhead_input =
            env_int("BLB_BLOCK4_WO_COLHEAD_INPUT", 1) != 0;
        const int colhead_out = expected_out;
		    const int mask_log = blb_bsgs_helpers::kCoeffMaskScaleLog;
        const bool pure_reorder_masks_scale0 =
            env_int("BLB_BLOCK4_REORDER_MASK_SCALE0",
                    0) != 0;
        auto forbid_scale_preserving_selector =
            [&](const char *path_name) {
                if (!strict_graph) return;
                cerr << "[BLB mask audit] " << path_name
                     << " would use an extra no-rescale selector mask. In "
                     << "strict graph mode masks must have logical values "
                     << "0/1, use the graph-assigned encode scale, and either "
                     << "consume the graph-planned rescale or be avoided by "
                     << "the direct Rot Ct*Wo path." << endl;
                std::exit(1);
            };
	    double blb_reorder_plain_encode_s = 0.0;
#define BLB_BLOCK4_REORDER_TIME_ENCODE(...)                                  \
    do {                                                                     \
        auto blb_encode_start = chrono::high_resolution_clock::now();        \
        __VA_ARGS__;                                                         \
        blb_reorder_plain_encode_s +=                                        \
            ((chrono::high_resolution_clock::now() - blb_encode_start)       \
             .count() / 1e+9);                                               \
    } while (0)

    auto dump_linear2_input = [&](const vector<Ciphertext> &cts) {
        if (const char *dump_dir = std::getenv("BLB_BLOCK4_REORDER_DUMP_DIR")) {
            if (dump_dir[0]) {
                for (int i = 0; i < (int)cts.size(); ++i) {
                    Plaintext pt_dbg;
                    vector<double> dec(slot_count, 0.0);
                    he->decryptor->decrypt(cts[i], pt_dbg);
                    he->encoder->decode(pt_dbg, dec);
                    std::string path = std::string(dump_dir)
                        + "/block4_linear2_input_" + std::to_string(i)
                        + ".txt";
                    std::ofstream out_file(path, std::ios::trunc);
                    out_file.precision(17);
                    out_file << "# tag=block4_linear2_input_" << i
                             << " size=" << dec.size()
                             << " scale_log=" << log2(cts[i].scale())
                             << "\n";
                    for (double v : dec) out_file << v << "\n";
                }
                cout << "[BLB block4 sv->Wo] dumped reordered Wo input to "
                     << dump_dir << endl;
            }
        }
    };
    auto dump_block4_reorder_stage =
        [&](const char *env_name, const char *prefix,
            const vector<Ciphertext> &cts) {
            if (const char *dump_dir = std::getenv(env_name)) {
                if (dump_dir[0]) {
                    for (int i = 0; i < (int)cts.size(); ++i) {
                        Plaintext pt_dbg;
                        vector<double> dec(slot_count, 0.0);
                        he->decryptor->decrypt(cts[i], pt_dbg);
                        he->encoder->decode(pt_dbg, dec);
                        std::string path = std::string(dump_dir)
                            + "/" + prefix + "_" + std::to_string(i)
                            + ".txt";
                        std::ofstream out_file(path, std::ios::trunc);
                        out_file.precision(17);
                        out_file << "# tag=" << prefix << "_" << i
                                 << " size=" << dec.size()
                                 << " scale_log=" << log2(cts[i].scale())
                                 << "\n";
                        for (double v : dec) out_file << v << "\n";
                    }
                    cout << "[BLB block4 sv->Wo] dumped " << prefix
                         << " to " << dump_dir << endl;
                }
            }
        };

    const bool direct_diag_to_hidden =
        env_int("BLB_BLOCK4_DIRECT_DIAG_REORDER", 0) != 0;
	    if (direct_diag_to_hidden) {
            forbid_scale_preserving_selector("Block4 direct diag->Wo reorder");
	        const int direct_mask_extra_log =
	            env_int("BLB_BLOCK4_DIRECT_REORDER_MASK_EXTRA_SCALE",
                        strict_graph ? 0 : 8);
	        const double direct_mask_scale =
                pure_reorder_masks_scale0
                ? 1.0
                : std::pow(2.0, mask_log + direct_mask_extra_log);
	        const double direct_effective_one =
                pure_reorder_masks_scale0
                ? 1.0
                : 1.0 / std::pow(2.0, mask_log);
	        const double direct_out_scale =
                pure_reorder_masks_scale0
                ? old_scale
                : old_scale * std::pow(2.0, direct_mask_extra_log);

        using GroupKey = std::tuple<int, int, int>; // src_ct, dst_ct, rot_slots
        std::map<GroupKey, std::vector<int>> groups;
        for (int h = 0; h < heads; ++h) {
            for (int col = 0; col < value_dim; ++col) {
                const int dst_global = h * value_dim + col;
                const int dst_ct     = dst_global / blocks_per_ct;
                const int dst_block  = dst_global % blocks_per_ct;
                for (int row = 0; row < L; ++row) {
                    const int t = (col - row + L) % L;
                    const int src_global = t * heads + h;
                    const int src_ct     = src_global / blocks_per_ct;
                    const int src_block  = src_global % blocks_per_ct;
                    const int rot_slots  = (dst_block - src_block) * L;
                    groups[GroupKey(src_ct, dst_ct, rot_slots)].push_back(
                        src_block * L + row);
                }
            }
        }

        vector<Ciphertext> out(expected_out);
        vector<char> out_init(expected_out, 0);
        int num_rot = 0;
        int num_masks = 0;
        auto t_start = chrono::high_resolution_clock::now();

        for (const auto &kv : groups) {
            const int src_ct = std::get<0>(kv.first);
            const int dst_ct = std::get<1>(kv.first);
            const int rot_slots = std::get<2>(kv.first);
            vector<double> mask(slot_count, 0.0);
            for (int slot_idx : kv.second) {
                mask[slot_idx] = direct_effective_one;
            }
            Plaintext mask_pt;
            BLB_BLOCK4_REORDER_TIME_ENCODE(
                he->encoder->encode(mask, pid, direct_mask_scale, mask_pt));

            Ciphertext branch = sv_mhp[src_ct];
            he->evaluator->multiply_plain_inplace(branch, mask_pt);
            branch.scale() = direct_out_scale;
            num_masks += 1;

            if (rot_slots != 0) {
                Ciphertext rotated;
                he->evaluator->rotate_vector(
                    branch, rot_slots, *(he->gal_keys), rotated);
                branch = rotated;
                branch.scale() = direct_out_scale;
                num_rot += 1;
            }

            if (!out_init[dst_ct]) {
                out[dst_ct] = branch;
                out_init[dst_ct] = 1;
            } else {
                he->evaluator->add_inplace(out[dst_ct], branch);
                out[dst_ct].scale() = direct_out_scale;
            }
        }

        for (int i = 0; i < expected_out; ++i) {
            if (!out_init[i]) {
                cerr << "[BLB block4 direct diag->Wo] output ct " << i
                     << " was not initialized" << endl;
                std::exit(1);
            }
            out[i].scale() = direct_out_scale;
        }

        linear2_input = std::move(out);
        dump_linear2_input(linear2_input);
        cout << "[BLB block4 sv->Wo] direct diagonal MHP output reordered "
             << "for Wo: source block=t*heads+h, target block=h*value_dim+col, "
             << "groups=" << groups.size()
             << " in_cts=" << sv_mhp.size()
             << " out_cts=" << linear2_input.size()
             << " lvl=" << linear2_input[0].coeff_modulus_size()
             << " scale=2^" << log2(linear2_input[0].scale())
	             << " mask_value="
                 << (pure_reorder_masks_scale0 ? "0/1" :
                     ("2^-" + std::to_string(mask_log)))
	             << " mask_encode=2^"
                 << (pure_reorder_masks_scale0 ? 0 :
                     (mask_log + direct_mask_extra_log))
             << " num_rot=" << num_rot
             << " num_coeff_masks_no_rescale=" << num_masks
             << " offline_plain_encode=" << blb_reorder_plain_encode_s
             << " time=" << ((chrono::high_resolution_clock::now()
                              - t_start)).count()/1e+9
             << "s" << endl;
        cout << "[BLB BLOCK4 OFFLINE] phase=sv_to_wo_reorder_plain_encode_offline_reusable"
             << " seconds=" << blb_reorder_plain_encode_s << endl;
        return;
    }

    vector<Ciphertext> col_major;
    const vector<Ciphertext> *reorder_src = &sv_mhp;
    double reorder_in_scale = old_scale;
    const bool diag_to_col_reorder =
        env_int("BLB_BLOCK4_DIAG_TO_COL_REORDER", 1) != 0;

    int diag_num_rot = 0;
    int diag_num_masks = 0;
    if (diag_to_col_reorder) {
        // softmax_v_mhp_all naturally emits the BLB diagonal layout:
        //   source block = t * heads + h, slot row = r,
        //   value        = (softmax * V)_h[r, (t + r) mod L].
        // Before feeding Wo we first restore the column-major block order
        //   target block = col * heads + h
        // by rotating each row r by r*heads blocks.  This is a pure
        // permutation/masking step.  In the strict graph it keeps the 2^45
        // softmax*V handoff before Wo(2^22), yielding AttnOut at 2^67.
	        const int diag_mask_extra_log =
	            env_int("BLB_BLOCK4_DIAG_REORDER_MASK_EXTRA_SCALE",
	                        strict_graph ? 0 : 8);
	        const bool diag_reorder_rescale =
	            env_int("BLB_BLOCK4_DIAG_REORDER_RESCALE", 0) != 0;
	        const bool diag_reorder_rescale_after_accum =
	            (!diag_reorder_rescale) &&
	            (env_int("BLB_BLOCK4_DIAG_REORDER_RESCALE_AFTER_ACCUM",
                         strict_graph ? 0 : 1) != 0);
        const int diag_rescale_drop_log = blb_rescale_drop_bits(he, pid);
        const int diag_rescale_mask_log =
            env_int("BLB_BLOCK4_DIAG_REORDER_RESCALE_MASK_SCALE",
                    diag_rescale_drop_log);
        const int diag_rescale_delta_log =
            diag_rescale_mask_log - diag_rescale_drop_log;
        const bool diag_pure_norescale_mask =
            pure_reorder_masks_scale0 &&
            !diag_reorder_rescale &&
            !diag_reorder_rescale_after_accum;
        if (!diag_reorder_rescale && !diag_reorder_rescale_after_accum) {
            forbid_scale_preserving_selector("Block4 diag->col reorder");
        }
	        const double diag_mask_scale = diag_reorder_rescale
	            ? std::pow(2.0, diag_rescale_mask_log)
	            : (diag_reorder_rescale_after_accum
	               ? std::pow(2.0, diag_rescale_mask_log)
                   : (diag_pure_norescale_mask
                      ? 1.0
                      : std::pow(2.0, mask_log + diag_mask_extra_log)));
	        const double diag_effective_one = diag_reorder_rescale
	            ? 1.0
	            : (diag_reorder_rescale_after_accum
	               ? 1.0
                   : (diag_pure_norescale_mask
                      ? 1.0
                      : (1.0 / std::pow(2.0, mask_log))));
	        const double diag_branch_scale = diag_reorder_rescale
	            ? old_scale * std::pow(2.0, diag_rescale_delta_log)
	            : (old_scale * (diag_reorder_rescale_after_accum
	                            ? std::pow(2.0, diag_rescale_mask_log)
                                : (diag_pure_norescale_mask
                                   ? 1.0
                                   : std::pow(2.0, diag_mask_extra_log))));
        const double diag_final_scale = diag_reorder_rescale_after_accum
            ? old_scale * std::pow(2.0, diag_rescale_delta_log)
            : diag_branch_scale;
        const int diag_out_scale_log =
            (int)std::llround(std::log2(diag_final_scale));
        const int diag_branch_scale_log =
            (int)std::llround(std::log2(diag_branch_scale));
        const int col_major_out = wo_colhead_input ? colhead_out : expected_in;
        col_major.resize(col_major_out);
        vector<char> col_major_init(col_major_out, 0);

        int diag_num_rescale = 0;

        const bool want_diag_tls_parallel =
            env_int("BLB_BLOCK4_DIAG_TO_COL_TLS_PARALLEL", 0) != 0;
        const int diag_work_items =
            want_diag_tls_parallel ? (L * expected_in) : col_major_out;
        const int diag_threads =
            blb_he_core_threads_for("BLB_BLOCK4_DIAG_TO_COL_THREADS",
                                    diag_work_items);
        const bool diag_parallel =
            diag_threads > 1 &&
            env_int("BLB_BLOCK4_DIAG_TO_COL_PARALLEL", 1) != 0;
        const bool diag_tls_parallel =
            diag_parallel && want_diag_tls_parallel;
        cout << "[BLB HE THREADS] block4_diag_to_col"
             << " threads=" << (diag_parallel ? diag_threads : 1)
             << " out_cts=" << col_major_out
             << " input_cts=" << expected_in
             << " rescale_after_accum="
             << (diag_reorder_rescale_after_accum ? 1 : 0)
             << " tls_parallel=" << (diag_tls_parallel ? 1 : 0)
             << endl;

        if (diag_tls_parallel) {
            vector<vector<Ciphertext>> tls_acc(
                diag_threads, vector<Ciphertext>(col_major_out));
            vector<vector<char>> tls_init(
                diag_threads, vector<char>(col_major_out, 0));

#pragma omp parallel num_threads(diag_threads) \
    reduction(+:diag_num_rot, diag_num_masks, diag_num_rescale, blb_reorder_plain_encode_s)
            {
                const int tid = omp_get_thread_num();
#pragma omp for collapse(2) schedule(dynamic)
                for (int row = 0; row < L; ++row) {
                    for (int src_ct = 0; src_ct < expected_in; ++src_ct) {
                        const int shift_blocks = row * heads;
                        const int q = shift_blocks / blocks_per_ct;
                        const int rem = shift_blocks % blocks_per_ct;
                        const int rot_slots = -rem * L;
                        const int num_branches = (rem == 0) ? 1 : 2;
                        for (int wrap = 0; wrap < num_branches; ++wrap) {
	                            const int target_ct =
	                                (src_ct + q + wrap) % expected_in;
                            if (target_ct >= col_major_out) continue;
	                            vector<double> mask(slot_count, 0.0);
                            int nonzero = 0;
                            for (int block = 0; block < blocks_per_ct; ++block) {
                                const int shifted = block + rem;
                                const bool block_wrap =
                                    shifted >= blocks_per_ct;
                                if ((wrap != 0) != block_wrap) continue;
                                const int target_block =
                                    shifted % blocks_per_ct;
                                const int global_target =
                                    target_ct * blocks_per_ct + target_block;
                                const int col = global_target / heads;
                                if (col >= value_dim) continue;
                                mask[block * L + row] = diag_effective_one;
                                nonzero++;
                            }
                            if (nonzero == 0) continue;

                            Plaintext mask_pt;
                            auto encode_start =
                                chrono::high_resolution_clock::now();
                            he->encoder->encode(
                                mask, pid, diag_mask_scale, mask_pt);
                            blb_reorder_plain_encode_s +=
                                ((chrono::high_resolution_clock::now()
                                  - encode_start).count() / 1e+9);

                            Ciphertext branch = sv_mhp[src_ct];
                            he->evaluator->multiply_plain_inplace(
                                branch, mask_pt);
                            if (diag_reorder_rescale) {
                                rescale_to_next_and_set_scale(
                                    he, branch, diag_out_scale_log);
                                diag_num_rescale += 1;
                            } else {
                                branch.scale() = diag_branch_scale;
                            }
                            diag_num_masks += 1;

                            if (rot_slots != 0) {
                                Ciphertext rotated;
                                he->evaluator->rotate_vector(
                                    branch, rot_slots, *(he->gal_keys),
                                    rotated);
                                branch = rotated;
                                branch.scale() = diag_branch_scale;
                                diag_num_rot += 1;
                            }

                            if (!tls_init[tid][target_ct]) {
                                tls_acc[tid][target_ct] = branch;
                                tls_init[tid][target_ct] = 1;
                            } else {
                                he->evaluator->add_inplace(
                                    tls_acc[tid][target_ct], branch);
                                tls_acc[tid][target_ct].scale() =
                                    diag_branch_scale;
                            }
                        }
                    }
                }
            }

            for (int target = 0; target < col_major_out; ++target) {
                for (int tid = 0; tid < diag_threads; ++tid) {
                    if (!tls_init[tid][target]) continue;
                    if (!col_major_init[target]) {
                        col_major[target] = std::move(tls_acc[tid][target]);
                        col_major_init[target] = 1;
                    } else {
                        he->evaluator->add_inplace(
                            col_major[target], tls_acc[tid][target]);
                        col_major[target].scale() = diag_branch_scale;
                    }
                }
                if (col_major_init[target] &&
                    diag_reorder_rescale_after_accum) {
                    rescale_to_next_and_set_scale(
                        he, col_major[target], diag_out_scale_log);
                    diag_num_rescale += 1;
                }
            }
        } else if (diag_parallel) {
#pragma omp parallel for num_threads(diag_threads) schedule(dynamic) \
    reduction(+:diag_num_rot, diag_num_masks, diag_num_rescale, blb_reorder_plain_encode_s)
            for (int target = 0; target < col_major_out; ++target) {
                Ciphertext acc;
                bool acc_init = false;
                for (int row = 0; row < L; ++row) {
                    const int shift_blocks = row * heads;
                    const int q = shift_blocks / blocks_per_ct;
                    const int rem = shift_blocks % blocks_per_ct;
                    const int rot_slots = -rem * L;
                    for (int src_ct = 0; src_ct < expected_in; ++src_ct) {
                        const int num_branches = (rem == 0) ? 1 : 2;
                        for (int wrap = 0; wrap < num_branches; ++wrap) {
                            const int target_ct =
                                (src_ct + q + wrap) % expected_in;
                            if (target_ct >= col_major_out) continue;
                            if (target_ct != target) continue;

                            vector<double> mask(slot_count, 0.0);
                            int nonzero = 0;
                            for (int block = 0; block < blocks_per_ct; ++block) {
                                const int shifted = block + rem;
                                const bool block_wrap = shifted >= blocks_per_ct;
                                if ((wrap != 0) != block_wrap) continue;
                                const int target_block =
                                    shifted % blocks_per_ct;
                                const int global_target =
                                    target_ct * blocks_per_ct + target_block;
                                const int col = global_target / heads;
                                if (col >= value_dim) continue;
                                mask[block * L + row] = diag_effective_one;
                                nonzero++;
                            }
                            if (nonzero == 0) continue;

                            Plaintext mask_pt;
                            auto encode_start =
                                chrono::high_resolution_clock::now();
                            he->encoder->encode(
                                mask, pid, diag_mask_scale, mask_pt);
                            blb_reorder_plain_encode_s +=
                                ((chrono::high_resolution_clock::now()
                                  - encode_start).count() / 1e+9);

                            Ciphertext branch = sv_mhp[src_ct];
                            he->evaluator->multiply_plain_inplace(
                                branch, mask_pt);
                            if (diag_reorder_rescale) {
                                rescale_to_next_and_set_scale(
                                    he, branch, diag_out_scale_log);
                                diag_num_rescale += 1;
                            } else {
                                branch.scale() = diag_branch_scale;
                            }
                            diag_num_masks += 1;

                            if (rot_slots != 0) {
                                Ciphertext rotated;
                                he->evaluator->rotate_vector(
                                    branch, rot_slots, *(he->gal_keys),
                                    rotated);
                                branch = rotated;
                                branch.scale() = diag_branch_scale;
                                diag_num_rot += 1;
                            }

                            if (!acc_init) {
                                acc = branch;
                                acc_init = true;
                            } else {
                                he->evaluator->add_inplace(acc, branch);
                                acc.scale() = diag_branch_scale;
                            }
                        }
                    }
                }
                if (acc_init) {
                    if (diag_reorder_rescale_after_accum) {
                        rescale_to_next_and_set_scale(
                            he, acc, diag_out_scale_log);
                        diag_num_rescale += 1;
                    }
                    col_major[target] = acc;
                    col_major[target].scale() = diag_final_scale;
                    col_major_init[target] = 1;
                }
            }
        } else {
            for (int row = 0; row < L; ++row) {
                const int shift_blocks = row * heads;
                const int q = shift_blocks / blocks_per_ct;
                const int rem = shift_blocks % blocks_per_ct;
                for (int src_ct = 0; src_ct < expected_in; ++src_ct) {
                    const int num_branches = (rem == 0) ? 1 : 2;
                    for (int wrap = 0; wrap < num_branches; ++wrap) {
                        const int target_ct =
                            (src_ct + q + wrap) % expected_in;
                        if (target_ct >= col_major_out) continue;
                        vector<double> mask(slot_count, 0.0);
                        int nonzero = 0;
                        for (int block = 0; block < blocks_per_ct; ++block) {
                            const int shifted = block + rem;
                            const bool block_wrap = shifted >= blocks_per_ct;
                            if ((wrap != 0) != block_wrap) continue;
                            const int target_block =
                                shifted % blocks_per_ct;
                            const int global_target =
                                target_ct * blocks_per_ct + target_block;
                            const int col = global_target / heads;
                            if (col >= value_dim) continue;
                            mask[block * L + row] = diag_effective_one;
                            nonzero++;
                        }
                        if (nonzero == 0) continue;

                        Plaintext mask_pt;
                        BLB_BLOCK4_REORDER_TIME_ENCODE(
                            he->encoder->encode(
                                mask, pid, diag_mask_scale, mask_pt));

                        Ciphertext branch = sv_mhp[src_ct];
                        he->evaluator->multiply_plain_inplace(branch, mask_pt);
                        if (diag_reorder_rescale) {
                            rescale_to_next_and_set_scale(
                                he, branch, diag_out_scale_log);
                            diag_num_rescale += 1;
                        } else {
                            branch.scale() = diag_branch_scale;
                        }
                        diag_num_masks += 1;

                        const int rot_slots = -rem * L;
                        if (rot_slots != 0) {
                            Ciphertext rotated;
                            he->evaluator->rotate_vector(
                                branch, rot_slots, *(he->gal_keys), rotated);
                            branch = rotated;
                            branch.scale() = diag_branch_scale;
                            diag_num_rot += 1;
                        }

                        if (!col_major_init[target_ct]) {
                            col_major[target_ct] = branch;
                            col_major_init[target_ct] = 1;
                        } else {
                            he->evaluator->add_inplace(
                                col_major[target_ct], branch);
                            col_major[target_ct].scale() = diag_branch_scale;
                        }
                    }
                }
            }

            if (diag_reorder_rescale_after_accum) {
                for (int i = 0; i < col_major_out; ++i) {
                    if (!col_major_init[i]) continue;
                    rescale_to_next_and_set_scale(he, col_major[i],
                                                  diag_out_scale_log);
                    diag_num_rescale += 1;
                }
            }
        }

        for (int i = 0; i < col_major_out; ++i) {
            if (!col_major_init[i]) {
                cerr << "[BLB block4 diag->col] output ct " << i
                     << " was not initialized" << endl;
                std::exit(1);
            }
            col_major[i].scale() = diag_final_scale;
        }

        reorder_src = &col_major;
        reorder_in_scale = diag_final_scale;
        dump_block4_reorder_stage("BLB_BLOCK4_COL_MAJOR_DUMP_DIR",
                                  "block4_col_major", col_major);
        cout << "[BLB block4 diag->col] diagonal MHP output restored to "
             << "column-major blocks: in_cts=" << sv_mhp.size()
             << " out_cts=" << col_major.size()
             << " scale=2^" << log2(col_major[0].scale())
             << " mask_effective="
	             << ((diag_reorder_rescale || diag_reorder_rescale_after_accum)
	                 ? "1"
                     : (diag_pure_norescale_mask
                        ? "0/1"
                        : ("2^-" + std::to_string(mask_log))))
	             << " mask_encode=2^"
	             << ((diag_reorder_rescale || diag_reorder_rescale_after_accum)
	                 ? diag_rescale_mask_log
                     : (diag_pure_norescale_mask
                        ? 0
                        : (mask_log + diag_mask_extra_log)))
             << " drop=2^"
             << ((diag_reorder_rescale || diag_reorder_rescale_after_accum)
                 ? diag_rescale_drop_log : 0)
             << " delta="
             << ((diag_reorder_rescale || diag_reorder_rescale_after_accum)
                 ? diag_rescale_delta_log : 0)
             << " branch_scale=2^" << diag_branch_scale_log
             << " rescale_after_accum="
             << (diag_reorder_rescale_after_accum ? "on" : "off")
             << " num_rot=" << diag_num_rot
             << " num_coeff_masks_no_rescale=" << diag_num_masks
             << " num_cmul_rescale_chain=" << diag_num_rescale
             << " offline_plain_encode=" << blb_reorder_plain_encode_s
             << endl;

        if (wo_colhead_input) {
            if (colhead_out <= 0 || colhead_out > (int)col_major.size()) {
                cerr << "[BLB block4 sv->Wo] invalid col*head output count: "
                     << colhead_out << endl;
                std::exit(1);
            }
            // The ct-pt BSGS2 path consumes the same feature-major sequence
            // that ss_to_he_server produced in the original BOLT pipeline:
            // ct0 contains feature blocks [0, 128), ct1 [128, 256), ...
            // The BSGS2 output itself is half-packed, but its input is not.
            linear2_input.assign(col_major.begin(),
                                 col_major.begin() + colhead_out);
            for (int i = 0; i < colhead_out; ++i) {
                linear2_input[i].scale() = diag_final_scale;
            }
            dump_linear2_input(linear2_input);
            cout << "[BLB block4 sv->Wo] using col*head+h Wo input layout: "
                 << "source block=t*heads+h -> target block=col*heads+h, "
                 << "then contiguous feature-major input for BSGS2, "
                 << "out_cts=" << linear2_input.size()
                 << " lvl=" << linear2_input[0].coeff_modulus_size()
                 << " scale=2^" << log2(linear2_input[0].scale())
                 << " (Wo rows were pre-permuted for this feature order)"
                 << endl;
            cout << "[BLB BLOCK4 OFFLINE] phase=sv_to_wo_reorder_plain_encode_offline_reusable"
                 << " seconds=" << blb_reorder_plain_encode_s << endl;
            return;
        }
    }

	    const int mask_extra_log =
	        env_int("BLB_BLOCK4_REORDER_MASK_EXTRA_SCALE",
	                strict_graph ? 0 : 8);
        forbid_scale_preserving_selector("Block4 colhead->Wo reorder");
	    const double mask_scale =
            pure_reorder_masks_scale0
            ? 1.0
            : std::pow(2.0, mask_log + mask_extra_log);
	    const double reorder_effective_one =
            pure_reorder_masks_scale0
            ? 1.0
            : 1.0 / std::pow(2.0, mask_log);
	    const double out_scale =
            pure_reorder_masks_scale0
            ? reorder_in_scale
            : reorder_in_scale * std::pow(2.0, mask_extra_log);

    vector<Ciphertext> out(expected_out);
    vector<char> out_init(expected_out, 0);

    int num_rot = 0;
    int num_masks = 0;
    auto t_start = chrono::high_resolution_clock::now();

    for (int h = 0; h < heads; ++h) {
        for (int t = 0; t < value_dim; ++t) {
            const int src_global = t * heads + h;
            const int src_ct     = src_global / blocks_per_ct;
            const int src_block  = src_global % blocks_per_ct;

            const int dst_global = h * value_dim + t;
            const int dst_ct     = dst_global / blocks_per_ct;
            const int dst_block  = dst_global % blocks_per_ct;

            vector<double> mask(slot_count, 0.0);
            const int src_base = src_block * L;
            for (int row = 0; row < L; ++row) {
                mask[src_base + row] = reorder_effective_one;
            }
            Plaintext mask_pt;
            BLB_BLOCK4_REORDER_TIME_ENCODE(
                he->encoder->encode(mask, pid, mask_scale, mask_pt));

            Ciphertext branch = (*reorder_src)[src_ct];
            he->evaluator->multiply_plain_inplace(branch, mask_pt);
            branch.scale() = out_scale;
            num_masks += 1;

            const int rot_slots = (dst_block - src_block) * L;
            if (rot_slots != 0) {
                Ciphertext rotated;
                he->evaluator->rotate_vector(branch, rot_slots,
                                             *(he->gal_keys), rotated);
                branch = rotated;
                branch.scale() = out_scale;
                num_rot += 1;
            }

            if (!out_init[dst_ct]) {
                out[dst_ct] = branch;
                out_init[dst_ct] = 1;
            } else {
                he->evaluator->add_inplace(out[dst_ct], branch);
                out[dst_ct].scale() = out_scale;
            }
        }
    }

    for (int i = 0; i < expected_out; ++i) {
        if (!out_init[i]) {
            cerr << "[BLB block4 sv->Wo] output ct " << i
                 << " was not initialized" << endl;
            std::exit(1);
        }
        out[i].scale() = out_scale;
    }

    linear2_input = std::move(out);

    if (const char *dump_dir = std::getenv("BLB_BLOCK4_REORDER_DUMP_DIR")) {
        if (dump_dir[0]) {
            for (int i = 0; i < (int)linear2_input.size(); ++i) {
                Plaintext pt_dbg;
                vector<double> dec(slot_count, 0.0);
                he->decryptor->decrypt(linear2_input[i], pt_dbg);
                he->encoder->decode(pt_dbg, dec);
                std::string path = std::string(dump_dir)
                    + "/block4_linear2_input_" + std::to_string(i) + ".txt";
                std::ofstream out_file(path, std::ios::trunc);
                out_file.precision(17);
                out_file << "# tag=block4_linear2_input_" << i
                         << " size=" << dec.size()
                         << " scale_log=" << log2(linear2_input[i].scale())
                         << "\n";
                for (double v : dec) out_file << v << "\n";
            }
            cout << "[BLB block4 sv->Wo] dumped reordered Wo input to "
                 << dump_dir << endl;
        }
    }

    cout << "[BLB block4 sv->Wo] MHP output reordered for Wo: "
         << "source block="
         << (diag_to_col_reorder ? "col*heads+h" : "t*heads+h")
         << ", target block=h*value_dim+col, "
         << "in_cts=" << reorder_src->size()
         << " out_cts=" << linear2_input.size()
         << " lvl=" << linear2_input[0].coeff_modulus_size()
         << " scale=2^" << log2(linear2_input[0].scale())
	         << " mask_value="
             << (pure_reorder_masks_scale0 ? "0/1" :
                 ("2^-" + std::to_string(mask_log)))
	         << " mask_encode=2^"
             << (pure_reorder_masks_scale0 ? 0 : (mask_log + mask_extra_log))
         << " num_rot=" << num_rot
         << " num_coeff_masks_no_rescale=" << num_masks
         << " offline_plain_encode=" << blb_reorder_plain_encode_s
         << " time=" << ((chrono::high_resolution_clock::now()
                          - t_start)).count()/1e+9
         << "s" << endl;
    cout << "[BLB BLOCK4 OFFLINE] phase=sv_to_wo_reorder_plain_encode_offline_reusable"
         << " seconds=" << blb_reorder_plain_encode_s << endl;
#undef BLB_BLOCK4_REORDER_TIME_ENCODE

    if (blb_he_internal_debug_dump_enabled()) {
        Plaintext pt_dbg;
        vector<double> dec(slot_count, 0.0);
        he->decryptor->decrypt(linear2_input[0], pt_dbg);
        he->encoder->decode(pt_dbg, dec);
        double absmx = 0.0, sm = 0.0;
        for (double v : dec) {
            if (std::abs(v) > absmx) absmx = std::abs(v);
            sm += v;
        }
        cout << "[DBG-HE block4 sv->Wo] linear2_input ct0"
             << " lvl=" << linear2_input[0].coeff_modulus_size()
             << " scale=2^" << log2(linear2_input[0].scale())
             << " abs-max=" << absmx
             << " mean=" << (sm / dec.size())
             << " slots[0..7]=";
        for (int j = 0; j < 8; j++) {
            cout << (j ? "," : "") << dec[j];
        }
        cout << endl;
    }
}

vector<Ciphertext> Linear_ckks::block4_mhp_sv_fused_wo(
    HE_CKKS* he,
    const FCMetadata &data_sv,
    const vector<Ciphertext> &sv_mhp,
    PreprocessParams_2 &pp,
    const FCMetadata &data_wo,
    int layer_id) {

    const int L             = data_sv.image_size;
    const int D_pad         = data_sv.filter_w;
    const int slot_count    = data_sv.slot_count;
    const int heads         = PACKING_NUM;
    const int value_dim     = OUTPUT_DIM;
    const int blocks_per_ct = slot_count / L;
    const int expected_in   = heads * L / blocks_per_ct;
    const int out_cts       = data_wo.image_size * data_wo.filter_w / slot_count;
    const bool slot_supported =
        slot_count == 16384 ||
        (blb_opt_he12_enabled() && slot_count == 8192);

    if (L != 128 || D_pad != 128 || !slot_supported ||
        heads != 12 || data_wo.filter_h != COMMON_DIM ||
        data_wo.filter_w != COMMON_DIM ||
        data_wo.image_size != INPUT_DIM ||
        (int)sv_mhp.size() != expected_in ||
        out_cts <= 0) {
        cerr << "[BLB block4 fused Wo] unsupported layout: "
             << "L=" << L << " D_pad=" << D_pad
             << " slot=" << slot_count
             << " heads=" << heads
             << " sv_cts=" << sv_mhp.size()
             << " expected_in=" << expected_in
             << " out_cts=" << out_cts << endl;
        std::exit(1);
    }
    if ((int)pp.raw_w.size() != data_wo.filter_h ||
        pp.raw_w.empty() ||
        (int)pp.raw_w[0].size() != data_wo.filter_w ||
        (int)pp.raw_b.size() != data_wo.filter_w) {
        cerr << "[BLB block4 fused Wo] raw Wo weights unavailable or "
             << "dimension mismatch" << endl;
        std::exit(1);
    }

    auto env_int = [](const char *name, int default_value) {
        const char *env = std::getenv(name);
        if (!(env && env[0])) return default_value;
        try { return std::stoi(env); } catch (...) { return default_value; }
    };
    const bool strict_graph =
        env_int("BLB_BLOCK4_STRICT_GRAPH", 0) != 0;
    const bool block4_fused_stage = blb_fused_block4_enabled(layer_id);
	    const int weight_pt_scale_log =
	        env_int("BLB_BLOCK4_WO_WEIGHT_SCALE",
                    block4_fused_stage ? 15 : (strict_graph ? 24 : he->he_scale));
    const int fused_rot_sign =
        (env_int("BLB_BLOCK4_FUSED_WO_ROT_SIGN", 1) < 0) ? -1 : 1;
    const double weight_pt_scale = std::pow(2.0, weight_pt_scale_log);
    const seal::parms_id_type pid = sv_mhp[0].parms_id();
    const double in_scale = sv_mhp[0].scale();
    const double out_scale = in_scale * weight_pt_scale;

    for (int i = 1; i < (int)sv_mhp.size(); ++i) {
        if (sv_mhp[i].parms_id() != pid) {
            cerr << "[BLB block4 fused Wo] sv_mhp ciphertext levels differ"
                 << endl;
            std::exit(1);
        }
    }

    vector<Ciphertext> out(out_cts);
    vector<char> out_init(out_cts, 0);
    int num_rot = 0;
    int num_ct_pt = 0;
    double plain_encode_s = 0.0;
    auto t_start = chrono::high_resolution_clock::now();
    const bool prerotate_inputs =
        env_int("BLB_BLOCK4_FUSED_WO_PREROTATE", strict_graph ? 1 : 0) != 0;
    const int post_mask_convention =
        env_int("BLB_BLOCK4_FUSED_WO_POST_MASK_CONVENTION", 0);
    auto rotated_slot_for_plain_mask =
        [&](int old_slot, int steps) {
            int shift = steps % slot_count;
            if (shift < 0) shift += slot_count;
            if (post_mask_convention == 0) {
                int dst = old_slot - shift;
                if (dst < 0) dst += slot_count;
                return dst;
            }
            int dst = old_slot + shift;
            if (dst >= slot_count) dst -= slot_count;
            return dst;
        };

    cout << "[BLB block4 fused Wo] diagonal softmax*V -> Wo direct path: "
         << "in_scale=2^" << log2(in_scale)
         << " weight_pt=2^" << weight_pt_scale_log
         << " out_scale=2^" << log2(out_scale)
         << " rot_sign=" << fused_rot_sign
         << " prerotate=" << (prerotate_inputs ? 1 : 0)
         << " post_mask_convention=" << post_mask_convention
         << " in_cts=" << sv_mhp.size()
         << " out_cts=" << out_cts
         << " blocks/ct=" << blocks_per_ct
         << endl;

    if (prerotate_inputs) {
        const bool fused_wo_bsgs =
            env_int("BLB_BLOCK4_FUSED_WO_BSGS", strict_graph ? 1 : 0) != 0;
        if (fused_wo_bsgs) {
            int baby_steps =
                env_int("BLB_BLOCK4_FUSED_WO_BSGS_BABY", 16);
            if (baby_steps <= 0 || baby_steps > blocks_per_ct) {
                cerr << "[BLB block4 fused Wo BSGS] invalid baby step count: "
                     << baby_steps << endl;
                std::exit(1);
            }
            const int giant_steps =
                (blocks_per_ct + baby_steps - 1) / baby_steps;
            const int in_cts = (int)sv_mhp.size();
            vector<vector<Ciphertext>> baby_all(
                in_cts, vector<Ciphertext>(baby_steps));
            vector<vector<Ciphertext>> giant_acc(
                out_cts, vector<Ciphertext>(giant_steps));
            vector<vector<char>> giant_init(
                out_cts, vector<char>(giant_steps, 0));
            int num_baby_rot = 0;
            int num_giant_rot = 0;

            const int baby_threads =
                blb_he_core_threads_for("BLB_BLOCK4_FUSED_WO_BABY_THREADS",
                                        in_cts * baby_steps);
            const int product_segments =
                std::max(1,
                         env_int("BLB_BLOCK4_FUSED_WO_PRODUCT_SEGMENTS",
                                 env_int("BLB_BLOCK4_WO_PRODUCT_SEGMENTS",
                                         env_int("BLB_COL_BSGS_PRODUCT_SEGMENTS",
                                                 1))));
            const int product_threads =
                blb_he_core_threads_for("BLB_BLOCK4_FUSED_WO_PRODUCT_THREADS",
                                        out_cts * giant_steps *
                                            product_segments);
            const int product_reduce_threads =
                blb_he_core_threads_for(
                    "BLB_BLOCK4_FUSED_WO_PRODUCT_REDUCE_THREADS",
                    out_cts * giant_steps);
            const int final_chunks =
                blb_he_core_final_chunks_for(
                    "BLB_BLOCK4_FUSED_WO_FINAL_CHUNKS",
                    "BLB_COL_BSGS_FINAL_CHUNKS",
                    out_cts, giant_steps);
            const int final_threads =
                blb_he_core_threads_for("BLB_BLOCK4_FUSED_WO_FINAL_THREADS",
                                        out_cts * final_chunks);
            const int final_reduce_threads =
                blb_he_core_threads_for(
                    "BLB_BLOCK4_FUSED_WO_FINAL_REDUCE_THREADS", out_cts);
            cout << "[BLB HE THREADS] block4_fused_diag_wo_bsgs"
                 << " baby_threads=" << baby_threads
                 << " product_threads=" << product_threads
                 << " product_reduce_threads=" << product_reduce_threads
                 << " final_threads=" << final_threads
                 << " final_reduce_threads=" << final_reduce_threads
                 << " baby=" << baby_steps
                 << " giant=" << giant_steps
                 << " product_segments=" << product_segments
                 << " final_chunks=" << final_chunks << endl;

#pragma omp parallel for num_threads(baby_threads) schedule(static) reduction(+:num_baby_rot)
            for (int idx = 0; idx < in_cts * baby_steps; ++idx) {
                const int src_ct = idx / baby_steps;
                const int baby = idx % baby_steps;
                if (baby == 0) {
                    baby_all[src_ct][baby] = sv_mhp[src_ct];
                    baby_all[src_ct][baby].scale() = in_scale;
                    continue;
                }
                he->evaluator->rotate_vector(
                    sv_mhp[src_ct], -baby * L, *(he->gal_keys),
                    baby_all[src_ct][baby]);
                baby_all[src_ct][baby].scale() = in_scale;
                num_baby_rot++;
            }

            vector<vector<vector<Ciphertext>>> giant_partials(
                out_cts,
                vector<vector<Ciphertext>>(
                    giant_steps, vector<Ciphertext>(product_segments)));
            vector<vector<vector<char>>> giant_partial_init(
                out_cts,
                vector<vector<char>>(
                    giant_steps, vector<char>(product_segments, 0)));

#pragma omp parallel for collapse(3) num_threads(product_threads) schedule(dynamic) reduction(+:num_ct_pt, plain_encode_s)
            for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
                for (int giant = 0; giant < giant_steps; ++giant) {
                    for (int seg = 0; seg < product_segments; ++seg) {
                    const int giant_shift_blocks = giant * baby_steps;
                    const int src_begin =
                        (seg * in_cts) / product_segments;
                    const int src_end =
                        ((seg + 1) * in_cts) / product_segments;
                    Ciphertext local_acc;
                    bool local_init = false;
                    vector<double> mask(slot_count, 0.0);
                    Plaintext mask_pt;
                        for (int src_ct = src_begin; src_ct < src_end; ++src_ct) {
                            for (int baby = 0; baby < baby_steps; ++baby) {
                                const int rot_blocks =
                                    giant_shift_blocks + baby;
                                if (rot_blocks >= blocks_per_ct) continue;
                            std::fill(mask.begin(), mask.end(), 0.0);
                            int nonzero = 0;
                            for (int interm_block = 0;
                                 interm_block < blocks_per_ct;
                                 ++interm_block) {
                                const int dst_block =
                                    (interm_block + giant_shift_blocks)
                                    % blocks_per_ct;
                                const int out_feature =
                                    dst_ct * blocks_per_ct + dst_block;
                                if (out_feature < 0 ||
                                    out_feature >= data_wo.filter_w)
                                    continue;

                                int src_block = interm_block - baby;
                                if (src_block < 0)
                                    src_block += blocks_per_ct;
                                const int global_src =
                                    src_ct * blocks_per_ct + src_block;
                                const int t = global_src / heads;
                                const int h = global_src % heads;
                                if (t < 0 || t >= L || h < 0 || h >= heads)
                                    continue;

                                const int base = interm_block * L;
                                for (int row = 0; row < L; ++row) {
                                    const int col = (t + row) % L;
                                    if (col >= value_dim) continue;
                                    const int in_feature = col * heads + h;
                                    const double wv = w_uint_to_double(
                                        pp.raw_w[in_feature][out_feature],
                                        pp.raw_weight_scale);
                                    if (wv == 0.0) continue;
                                    mask[base + row] = wv;
                                    nonzero++;
                                }
                            }
                            if (nonzero == 0) continue;

                            auto encode_start =
                                chrono::high_resolution_clock::now();
                            he->encoder->encode(
                                mask, pid, weight_pt_scale, mask_pt);
                            plain_encode_s +=
                                ((chrono::high_resolution_clock::now()
                                  - encode_start).count() / 1e+9);

                            Ciphertext branch = baby_all[src_ct][baby];
                            he->evaluator->multiply_plain_inplace(
                                branch, mask_pt);
                            branch.scale() = out_scale;
                            num_ct_pt++;

                            if (!local_init) {
                                local_acc = branch;
                                local_init = true;
                            } else {
                                he->evaluator->add_inplace(
                                    local_acc, branch);
                                local_acc.scale() = out_scale;
                            }
                        }
                    }
                    if (local_init) {
                        giant_partials[dst_ct][giant][seg] = local_acc;
                        giant_partial_init[dst_ct][giant][seg] = 1;
                    }
                    }
                }
            }

#pragma omp parallel for collapse(2) num_threads(product_reduce_threads) schedule(dynamic)
            for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
                for (int giant = 0; giant < giant_steps; ++giant) {
                    Ciphertext local_acc;
                    bool local_init = false;
                    for (int seg = 0; seg < product_segments; ++seg) {
                        if (!giant_partial_init[dst_ct][giant][seg])
                            continue;
                        if (!local_init) {
                            local_acc =
                                giant_partials[dst_ct][giant][seg];
                            local_init = true;
                        } else {
                            he->evaluator->add_inplace(
                                local_acc,
                                giant_partials[dst_ct][giant][seg]);
                            local_acc.scale() = out_scale;
                        }
                    }
                    if (local_init) {
                        giant_acc[dst_ct][giant] = local_acc;
                        giant_init[dst_ct][giant] = 1;
                    }
                }
            }

            vector<Ciphertext> out_local(out_cts);
            vector<char> out_local_init(out_cts, 0);
            vector<vector<Ciphertext>> final_partials(
                out_cts, vector<Ciphertext>(final_chunks));
            vector<vector<char>> final_partial_init(
                out_cts, vector<char>(final_chunks, 0));
#pragma omp parallel for collapse(2) num_threads(final_threads) schedule(dynamic) reduction(+:num_giant_rot)
            for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
                for (int chunk = 0; chunk < final_chunks; ++chunk) {
                Ciphertext dst_acc;
                bool dst_init = false;
                const int giant_begin = (chunk * giant_steps) / final_chunks;
                const int giant_end =
                    ((chunk + 1) * giant_steps) / final_chunks;
                for (int giant = giant_begin; giant < giant_end; ++giant) {
                    if (!giant_init[dst_ct][giant]) continue;
                    Ciphertext term;
                    if (giant == 0) {
                        term = giant_acc[dst_ct][giant];
                    } else {
                        he->evaluator->rotate_vector(
                            giant_acc[dst_ct][giant],
                            -giant * baby_steps * L,
                            *(he->gal_keys), term);
                        term.scale() = out_scale;
                        num_giant_rot++;
                    }
                    if (!dst_init) {
                        dst_acc = term;
                        dst_init = true;
                    } else {
                        he->evaluator->add_inplace(dst_acc, term);
                        dst_acc.scale() = out_scale;
                    }
                }
                if (dst_init) {
                    final_partials[dst_ct][chunk] = dst_acc;
                    final_partial_init[dst_ct][chunk] = 1;
                }
                }
            }

#pragma omp parallel for num_threads(final_reduce_threads) schedule(dynamic)
            for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
                Ciphertext dst_acc;
                bool dst_init = false;
                for (int chunk = 0; chunk < final_chunks; ++chunk) {
                    if (!final_partial_init[dst_ct][chunk]) continue;
                    if (!dst_init) {
                        dst_acc = final_partials[dst_ct][chunk];
                        dst_init = true;
                    } else {
                        he->evaluator->add_inplace(
                            dst_acc, final_partials[dst_ct][chunk]);
                        dst_acc.scale() = out_scale;
                    }
                }
                if (!dst_init) {
                    cerr << "[BLB block4 fused Wo BSGS] output ct "
                         << dst_ct << " was not initialized" << endl;
                    std::exit(1);
                }
                out_local[dst_ct] = dst_acc;
                out_local[dst_ct].scale() = out_scale;
                out_local_init[dst_ct] = 1;
            }

            for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
                if (!out_local_init[dst_ct]) {
                    cerr << "[BLB block4 fused Wo BSGS] output ct "
                         << dst_ct << " missing after final combine" << endl;
                    std::exit(1);
                }
                out[dst_ct] = out_local[dst_ct];
                out[dst_ct].scale() = out_scale;
                out_init[dst_ct] = 1;
            }
            num_rot += num_baby_rot + num_giant_rot;
            cout << "[BLB block4 fused Wo BSGS] num_baby_rot="
                 << num_baby_rot
                 << " num_giant_rot=" << num_giant_rot
                 << " num_rot=" << (num_baby_rot + num_giant_rot)
                 << " num_ct_pt=" << num_ct_pt
                 << " offline_plain_encode=" << plain_encode_s
                 << " baby=" << baby_steps
                 << " giant=" << giant_steps << endl;
        } else {
            for (int src_ct = 0; src_ct < (int)sv_mhp.size(); ++src_ct) {
                for (int rot_blocks = 0; rot_blocks < blocks_per_ct;
                     ++rot_blocks) {
                    const int rot_slots = fused_rot_sign * rot_blocks * L;
                    Ciphertext rotated_src = sv_mhp[src_ct];
                    if (rot_slots != 0) {
                        Ciphertext tmp;
                        he->evaluator->rotate_vector(
                            rotated_src, rot_slots, *(he->gal_keys), tmp);
                        rotated_src = tmp;
                        rotated_src.scale() = in_scale;
                        num_rot++;
                    }

                    for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
                        vector<double> mask(slot_count, 0.0);
                        int nonzero = 0;
                        for (int src_block = 0; src_block < blocks_per_ct;
                             ++src_block) {
                            const int dst_block =
                                (src_block + rot_blocks) % blocks_per_ct;
                            const int out_feature =
                                dst_ct * blocks_per_ct + dst_block;
                            if (out_feature < 0 ||
                                out_feature >= data_wo.filter_w)
                                continue;

                            const int global_src =
                                src_ct * blocks_per_ct + src_block;
                            const int t = global_src / heads;
                            const int h = global_src % heads;
                            if (t < 0 || t >= L || h < 0 || h >= heads)
                                continue;

                            const int base = src_block * L;
                            for (int row = 0; row < L; ++row) {
                                const int col = (t + row) % L;
                                if (col >= value_dim) continue;
                                const int in_feature = col * heads + h;
                                const double wv = w_uint_to_double(
                                    pp.raw_w[in_feature][out_feature],
                                    pp.raw_weight_scale);
                                if (wv == 0.0) continue;
                                const int src_slot = base + row;
                                const int dst_slot =
                                    rotated_slot_for_plain_mask(src_slot,
                                                                rot_slots);
                                mask[dst_slot] = wv;
                                nonzero++;
                            }
                        }
                        if (nonzero == 0) continue;

                        Plaintext mask_pt;
                        auto encode_start =
                            chrono::high_resolution_clock::now();
                        he->encoder->encode(
                            mask, pid, weight_pt_scale, mask_pt);
                        plain_encode_s +=
                            ((chrono::high_resolution_clock::now()
                              - encode_start).count() / 1e+9);

                        Ciphertext branch = rotated_src;
                        he->evaluator->multiply_plain_inplace(
                            branch, mask_pt);
                        branch.scale() = out_scale;
                        num_ct_pt++;

                        if (!out_init[dst_ct]) {
                            out[dst_ct] = branch;
                            out_init[dst_ct] = 1;
                        } else {
                            he->evaluator->add_inplace(out[dst_ct], branch);
                            out[dst_ct].scale() = out_scale;
                        }
                    }
                }
            }
        }
    } else {
        for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
            Ciphertext dst_acc;
            bool dst_init = false;
            for (int src_ct = 0; src_ct < (int)sv_mhp.size(); ++src_ct) {
                for (int rot_blocks = 0; rot_blocks < blocks_per_ct;
                     ++rot_blocks) {
                    vector<double> mask(slot_count, 0.0);
                    int nonzero = 0;
                    for (int src_block = 0; src_block < blocks_per_ct;
                         ++src_block) {
                        const int dst_block =
                            (src_block + rot_blocks) % blocks_per_ct;
                        const int out_feature =
                            dst_ct * blocks_per_ct + dst_block;
                        if (out_feature < 0 ||
                            out_feature >= data_wo.filter_w)
                            continue;

                        const int global_src =
                            src_ct * blocks_per_ct + src_block;
                        const int t = global_src / heads;
                        const int h = global_src % heads;
                        if (t < 0 || t >= L || h < 0 || h >= heads)
                            continue;

                        const int base = src_block * L;
                        for (int row = 0; row < L; ++row) {
                            const int col = (t + row) % L;
                            if (col >= value_dim) continue;
                            const int in_feature = col * heads + h;
                            const double wv = w_uint_to_double(
                                pp.raw_w[in_feature][out_feature],
                                pp.raw_weight_scale);
                            if (wv == 0.0) continue;
                            mask[base + row] = wv;
                            nonzero++;
                        }
                    }
                    if (nonzero == 0) continue;

                    Plaintext mask_pt;
                    auto encode_start = chrono::high_resolution_clock::now();
                    he->encoder->encode(mask, pid, weight_pt_scale, mask_pt);
                    plain_encode_s +=
                        ((chrono::high_resolution_clock::now() - encode_start)
                         .count() / 1e+9);

                    Ciphertext branch = sv_mhp[src_ct];
                    he->evaluator->multiply_plain_inplace(branch, mask_pt);
                    branch.scale() = out_scale;
                    num_ct_pt++;

                    const int rot_slots = fused_rot_sign * rot_blocks * L;
                    if (rot_slots != 0) {
                        Ciphertext rotated;
                        he->evaluator->rotate_vector(
                            branch, rot_slots, *(he->gal_keys), rotated);
                        branch = rotated;
                        branch.scale() = out_scale;
                        num_rot++;
                    }

                    if (!dst_init) {
                        dst_acc = branch;
                        dst_init = true;
                    } else {
                        he->evaluator->add_inplace(dst_acc, branch);
                        dst_acc.scale() = out_scale;
                    }
                }
            }

            if (!dst_init) {
                cerr << "[BLB block4 fused Wo] output ct " << dst_ct
                     << " was not initialized" << endl;
                std::exit(1);
            }
            out[dst_ct] = dst_acc;
            out_init[dst_ct] = 1;
        }
    }

    for (int dst_ct = 0; dst_ct < out_cts; ++dst_ct) {
        if (!out_init[dst_ct]) {
            cerr << "[BLB block4 fused Wo] output ct " << dst_ct
                 << " was not initialized" << endl;
            std::exit(1);
        }
        vector<double> bias_slots(slot_count, 0.0);
        for (int dst_block = 0; dst_block < blocks_per_ct; ++dst_block) {
            const int out_feature = dst_ct * blocks_per_ct + dst_block;
            if (out_feature < 0 || out_feature >= data_wo.filter_w)
                continue;
            const double bv =
                w_uint_to_double(pp.raw_b[out_feature], pp.raw_bias_scale);
            const int base = dst_block * L;
            for (int row = 0; row < L; ++row) bias_slots[base + row] = bv;
        }
        Plaintext bias_pt;
        auto encode_start = chrono::high_resolution_clock::now();
        he->encoder->encode(bias_slots, pid, out_scale, bias_pt);
        plain_encode_s +=
            ((chrono::high_resolution_clock::now() - encode_start)
             .count() / 1e+9);
        he->evaluator->add_plain_inplace(out[dst_ct], bias_pt);
        out[dst_ct].scale() = out_scale;
    }

    cout << "[BLB block4 fused Wo] num_rot=" << num_rot
         << " num_ct_pt=" << num_ct_pt
         << " offline_plain_encode=" << plain_encode_s
         << " time="
         << ((chrono::high_resolution_clock::now() - t_start).count()
             / 1e+9)
         << "s" << endl;
    cout << "[BLB BLOCK4 OFFLINE] phase=fused_diag_wo_plain_encode_offline_reusable"
         << " seconds=" << plain_encode_s << endl;
    return out;
}

// column-wise packing
vector<Ciphertext> Linear_ckks::bert_efficient_preprocess_vec(
	HE_CKKS* he,
	vector<int64_t> &input, 
	const FCMetadata &data) {

    vector<Ciphertext> cts((data.image_size * data.filter_h) / data.slot_count);

    #pragma omp parallel for num_threads((data.image_size * data.filter_h) / data.slot_count)
    for (int i = 0; i < (data.image_size * data.filter_h) / data.slot_count; i++)
    {
        vector<double> pod_matrix(data.slot_count, 0);
        pod_matrix = vector<double>(input.begin() + i * data.slot_count, input.begin() + (i+1) * data.slot_count);
        Ciphertext ct;
        Plaintext pt;
        he->encoder->encode(pod_matrix,pow(2, he->he_scale), pt);
        he->encryptor->encrypt(pt, ct);
        cts[i] = ct;
    }
    return cts;
}

uint64_t* Linear_ckks::bert_cross_packing_postprocess(
    HE_CKKS* he,
    vector<Ciphertext> &cts, 
    const FCMetadata &data) {
    uint64_t *result = new uint64_t[data.image_size*data.image_size*PACKING_NUM];
    int num_cts_per_mat = data.image_size * data.image_size / data.slot_count;
    for (int packing_num = 0; packing_num < PACKING_NUM; packing_num++) {
        for (int i = 0; i < num_cts_per_mat; i++) {
            vector<double> plain(data.slot_count, 0);
            Plaintext tmp;
            he->decryptor->decrypt(cts[i + packing_num * num_cts_per_mat], tmp);
            he->encoder->decode(tmp, plain);

            #pragma omp parallel for num_threads(128)
            for (int row = 0; row < data.slot_count; row++) {
                int j = row / data.image_size;
                int k = row % data.image_size;
                if (j < 32) { // k, (k + j) % 128
                    result[k + ((k + j + i * 32) % data.image_size) * data.image_size + packing_num * data.image_size * data.image_size] = plain[row];
                }
                else if (j == 32 && i == 0) { // (64 + k) % 128, k
                    result[((k + 64) % data.image_size) + k * data.image_size + packing_num * data.image_size * data.image_size] = plain[row];
                }
                else { // (k - 32 + j) % 128, k
                    result[k * data.image_size + (k + j - 32 + i * 32) % 128 + packing_num * data.image_size * data.image_size] = plain[row];
                }
            }
        }
    }
    return result;
}


void Linear_ckks::plain_cross_packing_postprocess(
    uint64_t* input, 
    uint64_t * output,
    bool col_packing,
    const FCMetadata &data) {

    int cts_size = PACKING_NUM*data.image_size*data.image_size / data.slot_count;

    if (blb_use_mhp_all_qk_layout(data)) {
        const int blocks_per_ct = blb_mhp_all_blocks_per_ct(data);

        #pragma omp parallel for num_threads(cts_size)
        for (int ct_ind = 0; ct_ind < cts_size; ct_ind++) {
            vector<uint64_t> plain(&input[ct_ind * data.slot_count],
                                   &input[(ct_ind + 1) * data.slot_count]);

            for (int slot = 0; slot < data.slot_count; slot++) {
                const int block = slot / data.image_size;
                const int row = slot % data.image_size;
                const int global_block = ct_ind * blocks_per_ct + block;
                if (global_block >= PACKING_NUM * data.image_size) continue;
                const int diag = global_block / PACKING_NUM;
                const int head = global_block % PACKING_NUM;
                const int col = (row + diag) % data.image_size;
                const int head_off = head * data.image_size * data.image_size;
                if (col_packing) {
                    output[head_off + row + col * data.image_size] =
                        plain[slot];
                } else {
                    output[head_off + row * data.image_size + col] =
                        plain[slot];
                }
            }
        }
        return;
    }

    int num_cts_per_res = data.image_size * data.image_size * 2 / data.slot_count; // 1 or 4
    int num_col_per_ct = data.slot_count / 2 / data.image_size; // 64 or 32

    // omp_set_nested(1);
    #pragma omp parallel for num_threads(cts_size)
    for (int ct_ind = 0; ct_ind < cts_size; ct_ind++) {
        // cout << "ct_ind: " << ct_ind << endl;
        vector<uint64_t> plain(&input[ct_ind* data.slot_count], &input[(ct_ind + 1) * data.slot_count]);

        int current_col = ct_ind % num_cts_per_res;
        int current_packing = ct_ind / num_cts_per_res;
        
        if (col_packing) {
            #pragma omp parallel for num_threads(64)
            for (int row = 0; row < data.slot_count; row++) {
                int j = row / data.image_size + current_col * num_col_per_ct;
                int k = row % data.image_size;
                int next_flag = 0;
                if (row >= data.slot_count / 2) {
                    next_flag = data.image_size * data.image_size;
                    j -= data.slot_count / 2 / data.image_size;
                }
                output[k + (k + j) % data.image_size * data.image_size + current_packing * data.image_size * data.image_size * 2 + next_flag] = plain[row];
            }
        }
        else {
            #pragma omp parallel for num_threads(64)
            for (int row = 0; row < data.slot_count; row++) {
                int j = row / data.image_size + current_col * num_col_per_ct;
                int k = row % data.image_size;
                int next_flag = 0;
                if (row >= data.slot_count / 2) {
                    next_flag = data.image_size * data.image_size;
                    j -= data.slot_count / 2 / data.image_size;
                }
                output[k * data.image_size + (k + j) % data.image_size + current_packing * data.image_size * data.image_size * 2 + next_flag] = plain[row];
            }
        }
    }
}

void Linear_ckks::plain_cross_packing_postprocess_v(
    uint64_t* input, 
    uint64_t * output,
    bool col_packing,
    const FCMetadata &data) {
    int cts_size = PACKING_NUM*data.image_size*OUTPUT_DIM / data.slot_count; 
    int num_V_per_cts = data.slot_count / (data.image_size * data.filter_w);

    omp_set_nested(1);
    #pragma omp parallel for num_threads(cts_size)
    for (int ct_ind = 0; ct_ind < cts_size; ct_ind++) {
        vector<uint64_t> plain(&input[ct_ind* data.slot_count], &input[(ct_ind + 1) * data.slot_count]);

        if (col_packing) {
            #pragma omp parallel for num_threads(128)
            for (int row = 0; row < data.slot_count; row++) {
                int j = row / data.image_size;
                int k = row % data.image_size;
                if (row >= data.slot_count / 2) {
                    j -= data.slot_count / data.image_size / 2;
                    j += data.filter_w;
                }
                if (num_V_per_cts == 1) {
                    output[k + j * data.image_size + (ct_ind / 2) * data.image_size * data.filter_w * 2 + (ct_ind % 2) * data.image_size * data.filter_w / 2] = plain[row];
                }
                else if (num_V_per_cts == 2) {
                    output[k + j * data.image_size + ct_ind * data.image_size * data.filter_w * 2] = plain[row];
                }
            }
        }
        else {
            #pragma omp parallel for num_threads(128)
            for (int row = 0; row < data.slot_count; row++) {
                int j = row / data.image_size;
                int k = row % data.image_size;
                int next_flag = 0;
                if (row >= data.slot_count / 2) {
                    j -= data.slot_count / data.image_size / 2;
                    next_flag = data.filter_w * data.image_size;
                }
                if (num_V_per_cts == 1) {
                    output[k * data.filter_w + j + next_flag + (ct_ind / 2) * data.image_size * data.filter_w * 2 + (ct_ind % 2) * data.filter_w / 2] = plain[row];
                }
                else if (num_V_per_cts == 2) {
                    output[k * data.filter_w + j + next_flag + ct_ind * data.image_size * data.filter_w * 2] = plain[row];
                }
            }
        }
    }
}

void Linear_ckks::plain_col_packing_preprocess(
    uint64_t* input, 
    uint64_t * output,
    uint64_t plain_mod,
    int input_dim,
    int common_dim){
    #pragma omp parallel for num_threads(128)
    for (int j = 0; j < common_dim; j++)
            for (int i = 0; i < input_dim; i++)
                output[j*input_dim + i] = input[i*common_dim +j];
}

void Linear_ckks::plain_col_packing_preprocess_vec(
    vector<vector<uint64_t>> input, 
    uint64_t * output,
    uint64_t plain_mod,
    int input_dim,
    int common_dim){
    for (int j = 0; j < common_dim; j++)
            for (int i = 0; i < input_dim; i++)
                output[j*input_dim + i] = input[i][j];
}

void Linear_ckks::plain_col_packing_postprocess(
    uint64_t* input, 
    uint64_t * output,
    bool col_packing,
    const FCMetadata &data){
    for (int i = 0; i < data.image_size * data.filter_w / data.slot_count; i++) {
        vector<uint64_t> plain(&input[i* data.slot_count], &input[(i+1)* data.slot_count]);
        if (col_packing) {
            #pragma omp parallel for num_threads(128)
            for (int row = 0; row < data.slot_count; row++) {
                int j = row / data.image_size;
                int k = row % data.image_size;
                if (row >= data.slot_count / 2) {
                    j -= data.slot_count / data.image_size / 2;
                    j += data.filter_w / 2;
                }
                output[k + j * data.image_size + i * data.slot_count / 2] = plain[row];
            }
        }
        else {
            #pragma omp parallel for num_threads(128)
            for (int row = 0; row < data.slot_count; row++) {
                int j = row / data.image_size;
                int k = row % data.image_size;
                if (row >= data.slot_count / 2) {
                    j -= data.slot_count / data.image_size / 2;
                    j += data.filter_w / 2;
                }
                j += i * data.slot_count / data.image_size / 2;
                output[k * data.filter_w + j] = plain[row];
            }
        }
    }
}

vector<vector<uint64_t>> Linear_ckks::concat_vec(
    uint64_t* att,
    int n,
    int dim1,
    int dim2){
    
    vector<vector<uint64_t>> res;
    for(int j = 0; j < dim1; j++){
        vector<uint64_t> row;
        for(int i = 0; i < n; i++){
            row.insert(row.end(), &att[i*dim1*dim2 + j*dim2], &att[i*dim1*dim2 + j*dim2 + dim2]);
        }
        res.push_back(row);
    }
    return res;
}

void Linear_ckks::concat( 
    uint64_t* input,
    uint64_t* output,
    int n,
    int dim1,
    int dim2){

    for(int j = 0; j < dim1; j++){
        for(int i = 0; i < n; i++){
            memcpy(&output[j*n*dim2 + i*dim2], &input[i*dim1*dim2 + j*dim2], dim2*sizeof(uint64_t));
        }
    }
}

// matrix is row-packed with 12 * 128 rows and 128 cols
vector<Ciphertext> Linear_ckks::preprocess_softmax_s1(HE_CKKS* he, uint64_t* matrix, const FCMetadata &data) {
    int num_cts_per_res = data.image_size * data.image_size * 2 / data.slot_count; // 1 or 4
    int num_col_per_ct = data.slot_count / 2 / data.image_size; // 64 or 32

    int total_cts = PACKING_NUM * data.image_size * data.image_size / data.slot_count;
    vector<Ciphertext> enc_softmax(total_cts);

    #pragma omp parallel for num_threads(total_cts)
    for (int ct_ind = 0; ct_ind < total_cts; ct_ind++) {
        int current_col = ct_ind % num_cts_per_res;
        int current_packing = ct_ind / num_cts_per_res;
        vector<double> pod_matrix(data.slot_count);

        for (int row = 0; row < data.slot_count; row++) {
            int j = row / data.image_size + current_col * num_col_per_ct;
            int k = row % data.image_size;
            int next_flag = 0;
            if (row >= data.slot_count / 2) {
                next_flag = data.image_size * data.image_size;
                j -= data.slot_count / 2 / data.image_size;
            }
            pod_matrix[row] = (int64_t)matrix[k * data.image_size + j + current_packing * data.image_size * data.image_size * 2 + next_flag];
        }
        Ciphertext ct;
        Plaintext pt;
        he->encoder->encode(pod_matrix,pow(2, he->he_scale), pt);
        he->encryptor->encrypt(pt, ct);
        enc_softmax[ct_ind] = ct;
    }
    return enc_softmax;
}

void Linear_ckks::client_S1_V_R(HE_CKKS* he, const uint64_t *softmax_s1, uint64_t* V, uint64_t* result, const FCMetadata &data){
    int total_packing = PACKING_NUM;
    for (int packing_num = 0; packing_num < total_packing; packing_num++) {
        #pragma omp parallel for num_threads(64)
        for(int i = 0; i < data.image_size; i++) {
            for(int j = 0; j < data.filter_w; j++) {
                result[packing_num * data.image_size * data.filter_w + i + j * data.image_size] = 0;
                for(int k = 0; k < data.image_size; k++) {
                    result[packing_num * data.image_size * data.filter_w + i + j * data.image_size] += softmax_s1[packing_num * data.image_size * data.image_size + i * data.image_size + k] * V[k + j * data.image_size + data.image_size * data.filter_w * packing_num];
                    result[packing_num * data.image_size * data.filter_w + i + j * data.image_size] = result[packing_num * data.image_size * data.filter_w + i + j * data.image_size];
                }
            }
        }
    }
}

void Linear_ckks::bert_postprocess_V(HE_CKKS* he, uint64_t* input, uint64_t* result, const FCMetadata &data, const bool &col_packing){
    // int total_packing = cts.size() * data.slot_count / (data.image_size * data.filter_w);
    int num_cts_per_mat_V = data.image_size * data.filter_w / data.slot_count;
    for (int packing_num = 0; packing_num < PACKING_NUM; packing_num++) {
        for (int i = 0; i < num_cts_per_mat_V; i++) {
            // vector<uint64_t> plain(data.slot_count, 0ULL);
            // Plaintext pt;
            // he->decryptor->decrypt(cts[i + packing_num * num_cts_per_mat_V], pt);
            // he->encoder->decode(pt, plain);

            int offset = i + packing_num * num_cts_per_mat_V;
            vector<uint64_t> plain(&input[offset* data.slot_count], &input[offset* data.slot_count + data.slot_count]);

            if (col_packing) {
                #pragma omp parallel for num_threads(128)
                for (int row = 0; row < data.slot_count; row++) {
                    int j = row / data.image_size;
                    int k = row % data.image_size;
                    if (row >= data.slot_count / 2) {
                        j -= data.slot_count / data.image_size / 2;
                        j += data.filter_w / 2;
                    }
                    result[k + j * data.image_size + i * data.slot_count / 2 + packing_num * data.image_size * data.filter_w] = plain[row];
                }
            }
            else {
                #pragma omp parallel for num_threads(128)
                for (int row = 0; row < data.slot_count; row++) {
                    int j = row / data.image_size;
                    int k = row % data.image_size;
                    if (row >= data.slot_count / 2) {
                        j -= data.slot_count / data.image_size / 2;
                        j += data.filter_w / 2;
                    }
                    j += i * data.slot_count / data.image_size / 2;
                    result[k * data.filter_w + j + packing_num * data.image_size * data.filter_w] = plain[row];
                }
            }
        }
    }
}

void Linear_ckks::bert_postprocess_V_enc(HE_CKKS* he, vector<Ciphertext> cts, uint64_t* result, const FCMetadata &data, const bool &col_packing){
    // int total_packing = cts.size() * data.slot_count / (data.image_size * data.filter_w);
    int num_cts_per_mat_V = data.image_size * data.filter_w / data.slot_count;
    for (int packing_num = 0; packing_num < PACKING_NUM; packing_num++) {
        for (int i = 0; i < num_cts_per_mat_V; i++) {
            vector<double> plain(data.slot_count, 0);
            Plaintext pt;
            he->decryptor->decrypt(cts[i + packing_num * num_cts_per_mat_V], pt);
            he->encoder->decode(pt, plain);

            if (col_packing) {
                #pragma omp parallel for num_threads(128)
                for (int row = 0; row < data.slot_count; row++) {
                    int j = row / data.image_size;
                    int k = row % data.image_size;
                    if (row >= data.slot_count / 2) {
                        j -= data.slot_count / data.image_size / 2;
                        j += data.filter_w / 2;
                    }
                    result[k + j * data.image_size + i * data.slot_count / 2 + packing_num * data.image_size * data.filter_w] = plain[row];
                }
            }
            else {
                #pragma omp parallel for num_threads(128)
                for (int row = 0; row < data.slot_count; row++) {
                    int j = row / data.image_size;
                    int k = row % data.image_size;
                    if (row >= data.slot_count / 2) {
                        j -= data.slot_count / data.image_size / 2;
                        j += data.filter_w / 2;
                    }
                    j += i * data.slot_count / data.image_size / 2;
                    result[k * data.filter_w + j + packing_num * data.image_size * data.filter_w] = plain[row];
                }
            }
        }
    }
}

vector<vector<vector<uint64_t>>> softmax_mask_ckks(const FCMetadata &data) {
    vector<vector<vector<uint64_t>>> mask(2, vector<vector<uint64_t>>(data.image_size, vector<uint64_t>(data.image_size)));
    #pragma omp parallel for num_threads(64)
    for (int i = 0; i < data.image_size; i++) {
        vector<uint64_t> mask1(data.image_size, 0ULL);
        vector<uint64_t> mask2(data.image_size, 0ULL);
        for (int j = 0; j < data.image_size - i; j++) {
            mask1[j] = 1;
        }
        for (int j = data.image_size - i; j < data.image_size; j++) {
            mask2[j] = 1;
        }
        mask[0][i] = mask1;
        mask[1][i] = mask2;
    }
    return mask;
}

vector<vector<vector<Plaintext>>> 
Linear_ckks::preprocess_softmax_s2(HE_CKKS* he, const uint64_t *matrix, const FCMetadata &data){
    
    auto mask = softmax_mask_ckks(data);

    int num_diag = data.image_size;
    int num_diag_per_ct = data.slot_count / data.image_size / 2;
    vector<vector<vector<Plaintext>>> s2_pack(PACKING_NUM/2);

	    // Serial while validating the ct*ct Softmax x V path: the reduction
	    // below mutates one ciphertext accumulator and must not be parallelized
	    // without a tree reduction.
	    for (int packing_ind = 0; packing_ind < PACKING_NUM/2; packing_ind++) {
        vector<vector<Plaintext>> weightMatrix1(2, vector<Plaintext>(num_diag));
        #pragma omp parallel for
        for (int diag_ind = 0; diag_ind < num_diag; diag_ind++) {
            vector<int64_t> temp2, temp3;
            vector<double> r1(data.image_size), r2(data.image_size), r3(data.image_size), r4(data.image_size);
            for (int j = 0; j < num_diag; j++) {
                temp2.push_back(matrix[((j + diag_ind) % num_diag) + j * data.image_size + packing_ind * 2 * data.image_size * data.image_size]);
                temp3.push_back(matrix[((j + diag_ind) % num_diag) + j * data.image_size + (packing_ind * 2 + 1) * data.image_size * data.image_size]);
            }
            // std::rotate(temp2.begin(), temp2.begin() + temp2.size() - diag_ind, temp2.end());
            std::transform(temp2.begin(), temp2.end(), mask[0][diag_ind].begin(), r1.begin(), std::multiplies<uint64_t>());
            std::transform(temp2.begin(), temp2.end(), mask[1][diag_ind].begin(), r2.begin(), std::multiplies<uint64_t>());
            std::transform(temp3.begin(), temp3.end(), mask[0][diag_ind].begin(), r3.begin(), std::multiplies<uint64_t>());
            std::transform(temp3.begin(), temp3.end(), mask[1][diag_ind].begin(), r4.begin(), std::multiplies<uint64_t>());
            for (int j = 0; j < std::log2(num_diag_per_ct); j++) {
                r1.reserve(r1.size() + distance(r1.begin(), r1.end()));
                r1.insert(r1.end(), r1.begin(), r1.end());
                r2.reserve(r2.size() + distance(r2.begin(), r2.end()));
                r2.insert(r2.end(), r2.begin(), r2.end());
                r3.reserve(r3.size() + distance(r3.begin(), r3.end()));
                r3.insert(r3.end(), r3.begin(), r3.end());
                r4.reserve(r4.size() + distance(r4.begin(), r4.end()));
                r4.insert(r4.end(), r4.begin(), r4.end());
            }
            r1.insert(r1.end(), r3.begin(), r3.end());
            r2.insert(r2.end(), r4.begin(), r4.end());

            Plaintext pt;
            he->encoder->encode(r1, pow(2, he->he_scale), pt);
            weightMatrix1[0][diag_ind] = pt;
            he->encoder->encode(r2, pow(2, he->he_scale), pt);
            weightMatrix1[1][diag_ind] = pt;
        }
        s2_pack[packing_ind] = weightMatrix1;
    }
    return s2_pack;
}

vector<vector<vector<Plaintext>>> Linear_ckks::bert_softmax_v_packing_single_matrix(
    HE_CKKS* he,
    const vector<vector<vector<uint64_t>>> &weights, 
    const FCMetadata &data) 
    {
    vector<vector<vector<Plaintext>>> result(PACKING_NUM/2);
    int num_diag = data.slot_count / data.image_size / 2;

    int n1 = 4;
    int n2 = 8;
    if (data.image_size == 64) {
        n1 = 8;
        n2 = 8;
    }

    int weight_height = data.image_size;
    int num_matrix_per_row = weight_height / num_diag; // 1 or 4
    int num_matrix_per_col = data.filter_w / num_diag; // 1 or 2

    omp_set_nested(1);
    #pragma omp parallel for num_threads(PACKING_NUM/2)
    for (int packing_ind = 0; packing_ind < PACKING_NUM/2; packing_ind++) {
        vector<vector<Plaintext>> weightMatrix1(num_matrix_per_col * num_diag);
        for (int col_ind = 0; col_ind < num_matrix_per_col; col_ind++) {
            #pragma omp parallel for num_threads(num_diag/2)
            for (int l = 0; l < num_diag; l++) {
                vector<double> temp2, temp3;
                vector<Plaintext> temp_matrix_diag(num_matrix_per_row);
                int matrix_diag_index = 0;
                for (int i = 0; i < num_matrix_per_row; i++) {
                    for (int j = 0; j < num_diag; j++) {
                        for (int k = 0; k < data.image_size; k++) {
                                temp2.push_back((int64_t)weights[packing_ind * 2][i * num_diag + j][(j + l) % num_diag + col_ind * num_diag]);
                                temp3.push_back((int64_t)weights[packing_ind * 2 + 1][i * num_diag + j][(j + l) % num_diag + col_ind * num_diag]);
                        }
                    }
                    std::rotate(temp2.begin(), temp2.begin() + temp2.size() - (l % n1) * data.image_size, temp2.end());
                    std::rotate(temp3.begin(), temp3.begin() + temp3.size() - (l % n1) * data.image_size, temp3.end());
                    temp2.insert(temp2.end(), temp3.begin(), temp3.end());
                    Plaintext pt;
                    he->encoder->encode(temp2, pow(2, he->he_scale), pt);
                    temp_matrix_diag[matrix_diag_index] = pt;
                    matrix_diag_index++;
                    temp2.clear();
                    temp3.clear();
                }
                weightMatrix1[col_ind * num_diag + l] = temp_matrix_diag;
            }
        }
        result[packing_ind] = weightMatrix1;
    }
    return result;
}

vector<vector<vector<Plaintext>>>
Linear_ckks::preprocess_softmax_v_r(HE_CKKS* he, const uint64_t *matrix, const FCMetadata &data) {
    vector<vector<vector<uint64_t>>> weights_r(PACKING_NUM, vector<vector<uint64_t>>(data.image_size, vector<uint64_t>(data.filter_w)));

    for (int packing_ind = 0; packing_ind < PACKING_NUM; packing_ind++) {
        #pragma omp parallel for num_threads(64)
        for (int i = 0; i < data.image_size; i++) {
            for (int j = 0; j < data.filter_w; j++) {
                weights_r[packing_ind][i][j] = matrix[i + j * data.image_size + packing_ind * data.image_size * data.filter_w];
            }
        }
    }
    vector<vector<vector<Plaintext>>> R_pack = bert_softmax_v_packing_single_matrix(he, weights_r, data);
    return R_pack;
}

void Linear_ckks::bert_softmax_V(HE_CKKS* he, vector<Ciphertext> &softmax_s1, vector<Ciphertext> &V, const FCMetadata &data, vector<Ciphertext> &result) {
    // FIXME: pack R according to ours ctxpt
    // FIXME: compute softmax_s1 x R

    // #pragma omp parallel for
    // for (int i = 0; i < V.size(); i++) {
    //     he->evaluator->mod_switch_to_next_inplace(V[i]);
    // }
    int n1 = 4;
    int n2 = 8;
    if (data.image_size == 64) {
        n1 = 8;
        n2 = 8;
    }
    vector<double> vec_w(he->num_slots,0.5);
    Plaintext w;
    he->encoder->encode(vec_w, pow(2, he->he_scale), w);
    #pragma omp parallel for num_threads(PACKING_NUM/2)
    for (int packing_ind = 0; packing_ind < PACKING_NUM/2; packing_ind++) {
        int num_diag = data.slot_count / data.image_size / 2;
        int num_matrix_per_row = data.image_size / num_diag; // 1 or 4
        int num_matrix_per_col = data.filter_w / num_diag; // 1 or 2

        vector<vector<Ciphertext>> rotatedIR(num_matrix_per_row);

        #pragma omp parallel for
        for (int i = 0; i < num_matrix_per_row; i++) {
            vector<Ciphertext> tmp;
            tmp.push_back(softmax_s1[packing_ind * num_matrix_per_row + i]);

            for (int j = 1; j < n1; j++) {
                Ciphertext temp_rot;
                he->evaluator->rotate_rows(softmax_s1[packing_ind * num_matrix_per_row + i], (num_diag - j) * data.image_size, *(he->gal_keys), temp_rot);
                tmp.push_back(temp_rot);
            }

            rotatedIR[i] = tmp;
            tmp.clear();
        }

        //compute matrix multiplication
        vector<vector<Ciphertext>> temp_results(num_matrix_per_col, vector<Ciphertext>(n2));
        vector<vector<Ciphertext>> temp_results1(num_matrix_per_col, vector<Ciphertext>(n2 * num_matrix_per_row));

        #pragma omp parallel for
        for (int k = 0; k < num_matrix_per_row * n2; k++) {
            int j = k / num_matrix_per_row;
            int ct_i = k % num_matrix_per_row;
            for (int l = 0; l < num_matrix_per_col; l++) {
                for (int i = 0; i < n1; i++) {
                    Ciphertext ct1_l;
                    he->evaluator->multiply_plain(rotatedIR[ct_i][i], w, ct1_l);
                    if (i == 0)
                        temp_results1[l][k] = ct1_l;
                    else {
                        he->evaluator->add_inplace(temp_results1[l][k], ct1_l);
                    }
                }
            }
        }

        #pragma omp parallel for
        for (int j = 0; j < n2; j++) {
            for (int ct_i = 0; ct_i < num_matrix_per_row; ct_i++) {
                for (int l = 0; l < num_matrix_per_col; l++) {
                    if (ct_i == 0)
                        temp_results[l][j] = temp_results1[l][j * num_matrix_per_row + ct_i];
                    else
                        he->evaluator->add_inplace(temp_results[l][j], temp_results1[l][j * num_matrix_per_row + ct_i]);
                }
            }
        }

        #pragma omp parallel for
        for (int l = 0; l < num_matrix_per_col; l++) {
            Ciphertext ct;
            for (int k = 0; k < n2; k++) {
                if (k == 0)
                    ct = temp_results[l][0];
                else {
                    Ciphertext temp_rot_ct;
                    he->evaluator->rotate_rows(temp_results[l][k], -n1 * k * data.image_size, *(he->gal_keys), temp_rot_ct);
                    he->evaluator->add_inplace(ct, temp_rot_ct);
                }
            }
            result[packing_ind * data.image_size * data.filter_w * 2 / data.slot_count + l] = ct;
        }

        // FIXME: pack softmax_s2 according to gazelle
        // FIXME: compute softmax_s2 x V

        num_diag = data.image_size;
        for (int ct_ind = 0; ct_ind < num_matrix_per_col; ct_ind++) {
            vector<Ciphertext> rotation_results(num_diag);

            #pragma omp parallel for
            for (int i = 0; i < num_diag; i++) {
                Ciphertext temp1;
                Ciphertext temp2;
                vector<Ciphertext> temp_mult = rotation_by_one_depth3(he, data, V[packing_ind * num_matrix_per_col + ct_ind], i);
                he->evaluator->multiply_plain(temp_mult[0], w, temp1);
                he->evaluator->multiply_plain(temp_mult[1], w, temp2);
                he->evaluator->add(temp1, temp2, rotation_results[i]);
            }
            for (int i = 0; i < num_diag; i++) {
                he->evaluator->add_inplace(result[packing_ind * data.image_size * data.filter_w * 2 / data.slot_count + ct_ind], rotation_results[i]);
            }
            rotation_results.clear();
        }
    }

    parms_id_type parms_id = result[0].parms_id();
    shared_ptr<const SEALContext::ContextData> context_data = he->context->get_context_data(parms_id);

    #pragma omp parallel for
    for (int i = 0; i < result.size(); i++) {
        flood_ciphertext(result[i], context_data, SMUDGING_BITLEN_bert1);
        he->evaluator->mod_switch_to_next_inplace(result[i]);
        he->evaluator->mod_switch_to_next_inplace(result[i]);
    }
}

vector<Ciphertext> Linear_ckks::w_ln(HE_CKKS* he, vector<Ciphertext> ln){
    int cts_size = ln.size();
    vector<Ciphertext> result(cts_size);
    vector<double> vec_w(he->num_slots,0.5);
    Plaintext w1;
    he->encoder->encode(vec_w, pow(2, he->he_scale), w1);
    #pragma omp parallel for
    for (int i = 0; i < cts_size; i++) {
        he->evaluator->multiply_plain(ln[i], w1, result[i]);
    }

    parms_id_type parms_id = result[0].parms_id();
    shared_ptr<const SEALContext::ContextData> context_data = he->context->get_context_data(parms_id);

    #pragma omp parallel for
    for (int i = 0; i < cts_size; i++) {
        flood_ciphertext(result[i], context_data, SMUDGING_BITLEN_bert3);
        he->evaluator->mod_switch_to_next_inplace(result[i]);
        he->evaluator->mod_switch_to_next_inplace(result[i]);
    }

    return result;
}


void Linear_ckks::softmax_v(
    HE_CKKS* he,
    vector<vector<vector<Ciphertext>>> &softmax_s2, 
    vector<Ciphertext> &V, 
    const FCMetadata &data, 
    vector<Ciphertext> &result){
    const bool dbg_enabled_initial = blb_he_internal_debug_dump_enabled();
    auto debug_dump_ct = [&](const Ciphertext &ct, const std::string &tag) {
        if (!dbg_enabled_initial) return;
        Plaintext pt_dbg;
        std::vector<double> dec(data.slot_count, 0.0);
        he->decryptor->decrypt(ct, pt_dbg);
        he->encoder->decode(pt_dbg, dec);
        double absmx = 0.0, sm = 0.0;
        for (double v : dec) {
            if (std::abs(v) > absmx) absmx = std::abs(v);
            sm += v;
        }
        cout << "[DBG-HE softmax_v] " << tag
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

    if (!V.empty() && !softmax_s2.empty() && !softmax_s2[0].empty() &&
        !softmax_s2[0][0].empty()) {
        debug_dump_ct(V[0], "input V[0]");
        debug_dump_ct(softmax_s2[0][0][0], "input softmax_s2[0][0][0]");
        if (softmax_s2[0].size() > 1 && !softmax_s2[0][1].empty()) {
            debug_dump_ct(softmax_s2[0][1][0],
                          "input softmax_s2[0][1][0]");
        }
    }

    const bool use_block4_sv_scale_plan = []{
        const char *env = std::getenv("BLB_BLOCK4_SV_SCALE_PLAN");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    // Experimental Block4 BLB scale chain:
    //   softmax: 2^43 --mask/rescale--> 2^26
    //   V:       directly encoded at 2^26 when switching from MPC to he2
    //   ct*ct:   2^26 * 2^26 = 2^52
    //   final all-1 mask: 2^52 * 2^43 = 2^95 -> rescale -> 2^35
    //
    // Default uses the BLB softmax-V scale chain; set
    // BLB_BLOCK4_SV_SCALE_PLAN=0 to exercise the legacy 2^58 output scale.
    constexpr int kBlock4VDirectScaleLog = 26;
    constexpr int kBlock4ProductMaskScaleLog = 43;
    constexpr int kBlock4AfterProductMaskLog = 35;
    Plaintext mask;
    vector<double> vec_mask(data.slot_count,1.0);
    int mask_scale_log = use_block4_sv_scale_plan
        ? kBlock4ProductMaskScaleLog
        : 32;
    if (const char* env = std::getenv("BLB_SOFTMAX_V_MASK_SCALE")) {
        if (env[0]) {
            try { mask_scale_log = std::stoi(env); } catch (...) {}
        }
    }
    seal::parms_id_type product_pid = V[0].parms_id();
    if (use_block4_sv_scale_plan &&
        !softmax_s2.empty() && !softmax_s2[0].empty() &&
        !softmax_s2[0][0].empty()) {
        product_pid = softmax_s2[0][0][0].parms_id();
    }
    he->encoder->encode(vec_mask, product_pid,
                        std::pow(2.0, mask_scale_log), mask);
    if (use_block4_sv_scale_plan) {
        cout << "[softmax_v] BLB scale chain: softmax mask ->2^26, "
             << "V direct=2^" << kBlock4VDirectScaleLog
             << ", ct*ct=2^52, final mask=2^" << mask_scale_log
             << " -> rescale target 2^" << kBlock4AfterProductMaskLog
             << endl;
    } else {
        cout << "[softmax_v] legacy scale chain: final mask scale=2^"
             << mask_scale_log << " -> output around 2^58" << endl;
    }

    // start computation
    int num_diag = data.slot_count / data.image_size / 2;
    int num_matrix_per_col = data.filter_w / num_diag; // 1 or 2
    cout << "num_diag, num_matrix_per_col: " << num_diag << " " << num_matrix_per_col << endl;
    auto start = chrono::high_resolution_clock::now();

	    // Serial while validating the ct*ct Softmax x V path.  The reduction
	    // into each result ciphertext is stateful; use a tree reduction before
	    // reintroducing parallelism here.
	    for (int packing_ind = 0; packing_ind < PACKING_NUM/2; packing_ind++) {
        int rot_ours;
        if(INPUT_DIM==128){
            rot_ours = 3*24;
        }
        else if (INPUT_DIM==64){
            rot_ours = 3*16;
        }
        else{
            assert(0);
        }
        int rot_count = 0;
        cout << "packing_ind: " << packing_ind << endl;
        // FIXME: pack softmax_s2 according to gazelle
        // FIXME: compute softmax_s2 x V

        num_diag = data.image_size;
        for (int ct_ind = 0; ct_ind < num_matrix_per_col; ct_ind++) {
            vector<Ciphertext> rotation_results(num_diag);
            Ciphertext v_base = V[packing_ind * num_matrix_per_col + ct_ind];
            if (use_block4_sv_scale_plan && v_base.parms_id() != product_pid)
                he->evaluator->mod_switch_to_inplace(v_base, product_pid);
            if (use_block4_sv_scale_plan)
                v_base.scale() = std::pow(2.0, kBlock4VDirectScaleLog);
	            for (int i = 0; i < num_diag; i++) {
                // one rotation_by_one_depth3 contains 2 rotations
                vector<Ciphertext> temp_mult(2);
                if (use_block4_sv_scale_plan || rot_count < rot_ours) {
                    temp_mult = rotation_by_one_depth3(he, data, v_base, i);
                    rot_count++;
                } else {
                    temp_mult[0] = v_base;
                    temp_mult[1] = v_base;
                }
	                temp_mult[0].reserve(3); temp_mult[1].reserve(3);
	                he->evaluator->multiply_inplace(temp_mult[0], softmax_s2[packing_ind][0][i]);
	                he->evaluator->multiply_inplace(temp_mult[1], softmax_s2[packing_ind][1][i]);
	                he->evaluator->relinearize_inplace(temp_mult[0], *(he->relin_keys));
	                he->evaluator->relinearize_inplace(temp_mult[1], *(he->relin_keys));
	                he->evaluator->multiply_plain_inplace(temp_mult[0], mask);
	                he->evaluator->multiply_plain_inplace(temp_mult[1], mask);
	                he->evaluator->rescale_to_next_inplace(temp_mult[0]);
	                he->evaluator->rescale_to_next_inplace(temp_mult[1]);
	                if (use_block4_sv_scale_plan) {
	                    temp_mult[0].scale() = std::pow(2.0, kBlock4AfterProductMaskLog);
	                    temp_mult[1].scale() = std::pow(2.0, kBlock4AfterProductMaskLog);
	                }
	                if (packing_ind == 0 && ct_ind == 0 &&
	                    (i == 0 || i == 1 || i == 2 || i == 64 ||
	                     i == 71 || i == 72 || i == 127)) {
	                    std::string prefix =
	                        "i=" + std::to_string(i) + " ";
	                    debug_dump_ct(temp_mult[0],
	                                  prefix +
	                                      "first branch product after rescale");
	                    debug_dump_ct(temp_mult[1],
	                                  prefix +
	                                      "second branch product after rescale");
	                }
	                he->evaluator->add(temp_mult[0], temp_mult[1], rotation_results[i]);
	            }
            result[packing_ind * data.image_size * data.filter_w * 2 / data.slot_count + ct_ind] = rotation_results[0];
	            for (int i = 1; i < num_diag; i++) {
	                he->evaluator->add_inplace(result[packing_ind * data.image_size * data.filter_w * 2 / data.slot_count + ct_ind], rotation_results[i]);
	            }
            rotation_results.clear();
        }
	    }
	    cout << "result.size(): " << result.size() << endl;
	    if (!result.empty()) {
	        debug_dump_ct(result[0], "accum result[0] after product rescale");
	    }
	    const bool dbg_enabled = blb_he_internal_debug_dump_enabled();
	    auto finish_result = [&](int i) {
	        if (result[i].size() > 2) {
	            he->evaluator->relinearize_inplace(result[i], *(he->relin_keys));
	        }
	        if (i == 0) {
	            debug_dump_ct(result[i], "result[0] final accumulated");
	        }
	    };
	    if (dbg_enabled) {
	        for (int i = 0; i < result.size(); i++) {
	            finish_result(i);
	        }
	    } else {
	        #pragma omp parallel for num_threads(result.size())
	        for (int i = 0; i < result.size(); i++) {
	            finish_result(i);
	        }
	    }
	    cout << "softmax_v total time:" << ((high_resolution_clock::now() - start)).count()/1e+9 << endl;
    // exit(0);
}

void Linear_ckks::preprocess_softmax(const uint64_t *input, uint64_t *output, const FCMetadata &data){
    int num_diag = data.image_size;
    int num_diag_per_ct = data.slot_count / data.image_size / 2;
    // vector<vector<uint64_t>> result_uint(data.image_size * data.image_size * 12 / data.slot_count, vector<uint64_t>(data.slot_count));
    #pragma omp parallel for num_threads(PACKING_NUM/2)
    for (int packing_ind = 0; packing_ind < PACKING_NUM/2; packing_ind++) {
        vector<uint64_t> temp2, temp3;
        // #pragma omp parallel for num_threads(32)
        for (int diag_ind = 0; diag_ind < num_diag; diag_ind++) {
            for (int j = 0; j < num_diag; j++) {
                temp2.push_back(input[((j + diag_ind) % num_diag) + j * data.image_size + packing_ind * 2 * data.image_size * data.image_size]);
                temp3.push_back(input[((j + diag_ind) % num_diag) + j * data.image_size + (packing_ind * 2 + 1) * data.image_size * data.image_size]);
            }
            if (temp2.size() == data.slot_count / 2) {
                temp2.insert(temp2.end(), temp3.begin(), temp3.end());
                // result_uint[packing_ind * data.image_size * data.image_size * 2 / data.slot_count + diag_ind / num_diag_per_ct] = temp2;

                int offset = packing_ind * data.image_size * data.image_size * 2 / data.slot_count + diag_ind / num_diag_per_ct;
                memcpy(&output[offset*data.slot_count], temp2.data(), data.slot_count*sizeof(uint64_t));
                temp2.clear();
                temp3.clear();
            }
        }
    }
}

vector<vector<Plaintext>> Linear_ckks::softmax_mask_ct_ct(HE_CKKS* he, const FCMetadata &data){
    vector<vector<Plaintext>> mask(2, vector<Plaintext>(data.image_size));
    int num_diag = data.image_size;
    int num_diag_per_ct = data.slot_count / data.image_size / 2;

    #pragma omp parallel for num_threads(64)
    for (int i = 0; i < data.image_size; i++) {
        vector<int64_t> mask1(data.image_size, 0);
        vector<int64_t> mask2(data.image_size, 0);
        for (int j = 0; j < data.image_size - i; j++) {
            mask1[j] = 1;
        }
        for (int j = data.image_size - i; j < data.image_size; j++) {
            mask2[j] = 1;
        }
        vector<double> m1(data.slot_count, 0), m2(data.slot_count, 0);
        int start_ind = (i % num_diag_per_ct) * num_diag;
        for (int j = start_ind; j < num_diag + start_ind; j++) {
            m1[j] = mask1[j - start_ind];
            m1[j + data.slot_count / 2] = mask1[j - start_ind];
            m2[j] = mask2[j - start_ind];
            m2[j + data.slot_count / 2] = mask2[j - start_ind];
        }
        he->encoder->encode(m1, pow(2,he->he_scale), mask[0][i]);
        he->encoder->encode(m2, pow(2,he->he_scale), mask[1][i]);
    }
    return mask;
}

vector<vector<vector<Ciphertext>>> Linear_ckks::preprocess_softmax_s1_ct_ct(HE_CKKS* he, const vector<Ciphertext> &matrix, const FCMetadata &data) {

    int num_diag = data.image_size;
    int num_diag_per_ct = data.slot_count / data.image_size / 2;
    vector<vector<vector<Ciphertext>>> s2_pack(PACKING_NUM/2);
    const bool use_block4_sv_scale_plan = []{
        const char *env = std::getenv("BLB_BLOCK4_SV_SCALE_PLAN");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    const bool use_diag_broadcast = use_block4_sv_scale_plan && []{
        const char *env = std::getenv("BLB_SOFTMAX_V_BROADCAST_DIAG");
        return env && env[0] && env[0] != '0';
    }();
    constexpr int kBlock4SoftmaxMaskScaleLog = 43;
    constexpr int kBlock4AfterFirstMaskLog = 26;
    vector<vector<Plaintext>> softmax_masks;
    if (use_block4_sv_scale_plan) {
        softmax_masks = softmax_mask_ct_ct(he, data);
    }
    std::vector<int> broadcast_keff;
    std::vector<Plaintext> broadcast_no_wrap;
    std::vector<Plaintext> broadcast_wrap;
    if (use_diag_broadcast && !matrix.empty()) {
        const auto pid_after_softmax_mask =
            next_parms_id_or_same(he, matrix[0].parms_id());
        const int half_slot = data.slot_count / 2;
        for (int step = 1; step < num_diag_per_ct; step <<= 1) {
            const int rot_slots = step * data.image_size;
            const int k_eff =
                ((rot_slots % half_slot) + half_slot) % half_slot;
            Plaintext pt_no_wrap, pt_wrap;
            blb_bsgs_helpers::build_per_half_masks(
                he, pid_after_softmax_mask, k_eff, pt_no_wrap, pt_wrap);
            broadcast_keff.push_back(k_eff);
            broadcast_no_wrap.push_back(std::move(pt_no_wrap));
            broadcast_wrap.push_back(std::move(pt_wrap));
        }
    }
    #pragma omp parallel for num_threads(PACKING_NUM/2) if(!use_block4_sv_scale_plan)
    for (int packing_ind = 0; packing_ind < PACKING_NUM/2; packing_ind++) {
        // cout << "packing_ind: " << packing_ind << endl;
        vector<vector<Ciphertext>> weightMatrix1(2, vector<Ciphertext>(num_diag));
        // cout << "OK0" << endl;
        #pragma omp parallel for if(!use_block4_sv_scale_plan)
        for (int diag_ind = 0; diag_ind < num_diag; diag_ind++) {
            // int cur_diag = (packing_ind * num_diag_per_ct + diag_ind) % num_diag;
            int cts_ind = packing_ind * data.image_size * data.image_size * 2 / data.slot_count + diag_ind / num_diag_per_ct;
            Ciphertext cur_ct = matrix[cts_ind];
            Ciphertext cur_ct_l, cur_ct_r;
            if (use_block4_sv_scale_plan) {
                Plaintext mask1 = softmax_masks[0][diag_ind];
                Plaintext mask2 = softmax_masks[1][diag_ind];
                if (mask1.parms_id() != cur_ct.parms_id())
                    he->evaluator->mod_switch_to_inplace(mask1, cur_ct.parms_id());
                if (mask2.parms_id() != cur_ct.parms_id())
                    he->evaluator->mod_switch_to_inplace(mask2, cur_ct.parms_id());
                // BLB block4 step2: softmax enters at 2^43, split the
                // no-wrap and wrap branches with 2^43 plaintext masks, then
                // rescale to 2^26. V is encoded directly at 2^26, so the
                // following ct*ct product has scale 2^52.
                he->evaluator->multiply_plain(cur_ct, mask1, cur_ct_l);
                he->evaluator->multiply_plain(cur_ct, mask2, cur_ct_r);
                he->evaluator->rescale_to_next_inplace(cur_ct_l);
                he->evaluator->rescale_to_next_inplace(cur_ct_r);
                cur_ct_l.scale() = std::pow(2.0, kBlock4AfterFirstMaskLog);
                cur_ct_r.scale() = std::pow(2.0, kBlock4AfterFirstMaskLog);
            } else {
                cur_ct_l = Ciphertext(cur_ct);
                cur_ct_r = Ciphertext(cur_ct);
            }
            if (use_block4_sv_scale_plan) {
                // Each encrypted softmax ct stores 64 diagonal blocks per
                // half.  For Softmax*V, a fixed diagonal must multiply every
                // V output-column block, not just the block where that
                // diagonal originally lives.  BFV-BOLT used row rotations
                // here; CKKS only has rotate_vector, so emulate per-half
                // block broadcasts with mask+rotate_vector and no rescale.
                for (size_t step_idx = 0;
                     step_idx < broadcast_keff.size(); step_idx++) {
                    Ciphertext tmp_l = cur_ct_l;
                    Ciphertext tmp_r = cur_ct_r;
                    blb_bsgs_helpers::rotate_within_each_half_inplace_precomputed(
                        he, tmp_l, broadcast_keff[step_idx],
                        broadcast_no_wrap[step_idx],
                        broadcast_wrap[step_idx]);
                    blb_bsgs_helpers::rotate_within_each_half_inplace_precomputed(
                        he, tmp_r, broadcast_keff[step_idx],
                        broadcast_no_wrap[step_idx],
                        broadcast_wrap[step_idx]);
                    he->evaluator->add_inplace(cur_ct_l, tmp_l);
                    he->evaluator->add_inplace(cur_ct_r, tmp_r);
                    cur_ct_l.scale() = std::pow(2.0, kBlock4AfterFirstMaskLog);
                    cur_ct_r.scale() = std::pow(2.0, kBlock4AfterFirstMaskLog);
                }
            }
            // cout << "OK2" << endl;
            weightMatrix1[0][diag_ind] = cur_ct_l;
            weightMatrix1[1][diag_ind] = cur_ct_r;
        }
        s2_pack[packing_ind] = weightMatrix1;
    }
    if (use_block4_sv_scale_plan) {
        cout << "[BLB block4 softmax preprocess] mask scale=2^"
             << kBlock4SoftmaxMaskScaleLog
             << " -> rescale output scale=2^"
             << kBlock4AfterFirstMaskLog;
        if (use_diag_broadcast) {
            cout << ", per-half broadcast over " << num_diag_per_ct
                 << " V-column blocks";
        } else {
            cout << ", diagonal broadcast DISABLED"
                 << " (set BLB_SOFTMAX_V_BROADCAST_DIAG=1 for slow"
                 << " correctness check; production needs BLB C.2 BSGS)";
        }
        cout << endl;
    } else {
        cout << "[BLB block4 softmax preprocess] legacy duplicate branches; "
             << "no pre-mask rescale" << endl;
    }
    return s2_pack;
}

Linear_ckks::Linear_ckks(){
    he1 = he2 = he3 = he3_gelu1 = he4 = he_softmax = he_onetime = he_qk = nullptr;
    he_bfv = nullptr;
}

Linear_ckks::Linear_ckks(int party, sci::NetIO *io) {
	this->party = party;
	this->io = io;
    he1 = he2 = he3 = he3_gelu1 = he4 = he_softmax = he_onetime = he_qk = nullptr;
    he_bfv = nullptr;
    set_HE();
    pp_1.resize(ATTENTION_LAYERS);
    pp_2.resize(ATTENTION_LAYERS);
    pp_3.resize(ATTENTION_LAYERS);
    pp_4.resize(ATTENTION_LAYERS);

    w_ln_1_pt.resize(ATTENTION_LAYERS);
    w_ln_2_pt.resize(ATTENTION_LAYERS);

    data_lin1_0.filter_h = COMMON_DIM;
    data_lin1_0.filter_w = OUTPUT_DIM;
    data_lin1_0.image_size = INPUT_DIM;
    data_lin1_0.slot_count = he1->num_slots;

    int input_dim = INPUT_DIM;

    data_lin1_1.filter_h = COMMON_DIM;
    data_lin1_1.filter_w = OUTPUT_DIM;
    data_lin1_1.image_size = input_dim;
    data_lin1_1.slot_count = he1->num_slots;

    data_lin2.filter_h = COMMON_DIM;
    data_lin2.filter_w = COMMON_DIM;
    data_lin2.image_size = input_dim;
    data_lin2.slot_count = he2->num_slots;

    data_lin3.filter_h = COMMON_DIM;
    data_lin3.filter_w = INTER_DIM;
    data_lin3.image_size = input_dim;
    data_lin3.slot_count = he3->num_slots;

    data_lin4.filter_h = INTER_DIM;
    data_lin4.filter_w = COMMON_DIM;
    data_lin4.image_size = input_dim;
    data_lin4.slot_count = he4->num_slots;
    
    // exit(0);
}

// initialize scale manager
void Linear_ckks::init_scale_manager(int num_layers){
    this->scale_mgr = CKKSScaleManager::create_bert_base_default(num_layers);
    this->scale_mgr.print_all();
}

void Linear_ckks::init_scale_manager(const CKKSScaleManager &mgr){
    this->scale_mgr = mgr;
    this->scale_mgr.print_all();
}

void Linear_ckks::set_HE(){

    if (scale_mgr.num_layers == 0) {
        cout << "Warning: scale_mgr not initialized, using default for "
             << ATTENTION_LAYERS << " layers" << endl;
        init_scale_manager(ATTENTION_LAYERS);
    }

    // Use layer 0 config for HE instance creation (instances are shared across layers;
    // per-layer scale differences are applied at encode time via scale_mgr).
    const auto &cfg = scale_mgr.layer_configs[0];

    auto make_he = [&](BlockType bt) -> HE_CKKS* {
        const auto &hp = cfg.get_he_params(bt);
        const auto &sc = cfg.get_scale(bt);
        return new HE_CKKS(party, io,
            hp.poly_modulus_degree,
            hp.coeff_modulus_bits,
            sc.fft_scale,
            sc.input_scale);
    };

    this->he4 = make_he(BlockType::BLOCK_1_ATTENTION);
    cout << "he4 (block 1) ok" << endl;

    this->he1 = make_he(BlockType::BLOCK_2_BMM2_LN);
    cout << "he1 (block 2) ok" << endl;

    this->he_softmax = make_he(BlockType::BLOCK_3_SOFTMAX);
    cout << "he_softmax (block 3) ok" << endl;

    this->he2 = make_he(BlockType::BLOCK_4_LINEAR2_LN);
    cout << "he2 (block 4) ok" << endl;

    this->he3 = make_he(BlockType::BLOCK_5_LINEAR_GELU);
    cout << "he3 (block 5) ok" << endl;
    this->he3_gelu1 = nullptr;
    if (blb_layerwise_gelu_enabled_local()) {
        const int gelu1_poly = blb_env_int_local("BLB_BLOCK5_GELU1_POLY",
                                                16384);
        const vector<int> gelu1_modulus_bits{60, 42, 50, 60};
        this->he3_gelu1 = new HE_CKKS(
            party, io,
            gelu1_poly,
            gelu1_modulus_bits,
            25,
            30);
        cout << "he3_gelu1 (block 5 degree-1 exact graph) ok"
             << " poly=" << gelu1_poly
             << " coeff_mod=";
        for (int b : gelu1_modulus_bits) cout << b << " ";
        cout << endl;
    }

    this->he_onetime = make_he(BlockType::BLOCK_ONETIME);
    cout << "he_onetime ok" << endl;

    this->he_qk = make_he(BlockType::BLOCK_QK);
    cout << "he_qk ok" << endl;

    cout << "he initial ok" << endl;
}

// plain_mod_bitwidth is the bitwidth of plain_mod
void Linear_ckks::set_HE_bfv(size_t poly_modulus_degree,vector<int> coeff_bit_sizes, uint64_t plain_mod_bitwidth){
    this->he_bfv = new HE(party, io, poly_modulus_degree, coeff_bit_sizes, plain_mod_bitwidth, true);
}
