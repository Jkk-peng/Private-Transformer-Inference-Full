#define LINEAR_H__

#include "he.h"
#include "ckks_scale_config.h"
#include "FloatingPoint/fp-math.h"
#include "FloatingPoint/fixed-point.h"
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <thread>
#include <math.h>
#include "bert_utils.h"
// #include "complex.h"
// PACKING_NUM is the number of heads, OUTPUT_DIM = COMMON_DIM / PACKING_NUM
//Bert-base
#define PACKING_NUM 12
#define INPUT_DIM 128
#define COMMON_DIM 768
#define OUTPUT_DIM 64
#define INTER_DIM 3072
// //gpt2
// #define PACKING_NUM 12
// #define INPUT_DIM 64
// #define COMMON_DIM 768
// #define OUTPUT_DIM 64
// #define INTER_DIM 3072
// //bert-large
// #define PACKING_NUM 16
// #define INPUT_DIM 128
// #define COMMON_DIM 1024
// #define OUTPUT_DIM 64
// #define INTER_DIM 4096

// BERT-base has 12 transformer blocks. The streaming preprocess design
// (per-pp MemoryPoolHandle::New, lazy preprocess_pp_X / release_pp_X
// inside each block forward) keeps peak RSS at max(pp_i) regardless of
// this count, so we always size pp_* vectors to the full layer count
// even when a benchmark only exercises layer 0.
#define ATTENTION_LAYERS 12

using namespace sci;
using namespace std;
using namespace seal;

#define MAX_THREADS 1
struct FCMetadata
{
	int slot_count;
	int32_t pack_num;
	int32_t inp_ct;
	// Filter is a matrix
	int32_t filter_h;
	int32_t filter_w;
	int32_t filter_size;
	// Image is a matrix
	int32_t image_size;
};

struct PreprocessParams_1{
   	vector<pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>> wq_pack;
	vector<pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>> wk_pack;
	vector<pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>> wv_pack;

	vector<vector<Plaintext>> bq_pack;
	vector<vector<Plaintext>> bk_pack;
	vector<vector<Plaintext>> bv_pack;

	vector<Plaintext> cross_masks;

	// Per-pp memory pool. SEAL Plaintext stores its raw coefficient buffer
	// inside a MemoryPool slot; the *global* SEAL pool keeps freed slots
	// indefinitely (only releasing back to the OS at process exit and only
	// reusing slots of the same size). When pp_X are encoded with different
	// HE_CKKS instances (pp_1=he1 7-prime 1.83MB, pp_3=he3 8-prime 2.10MB,
	// pp_4=he4 6-prime 0.79MB at 16384), the global pool fragments and
	// peak RSS = sum(pp_i) instead of max(pp_i). To make release_pp_X
	// actually return memory to the OS, each pp_X uses its own
	// MemoryPoolHandle::New(true) (clear_on_destruction=true) which is
	// kept alive by this member; resetting pp_X drops the pool ref count
	// to zero and frees its arena.
	seal::MemoryPoolHandle pool;
};

struct PreprocessParams_2{
    pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>> cross_mat_single;
    vector<Plaintext> cross_bias_single;
    vector<vector<uint64_t>> raw_w;
    vector<uint64_t> raw_b;
    int raw_weight_scale = 12;
    int raw_bias_scale = 12;
    // See PreprocessParams_1::pool.
    seal::MemoryPoolHandle pool;
};


class Linear_ckks
{
public:
	int party;
	sci::NetIO *io;
	/*
	1# LN+Attention, [60, 55, 60, 60, 60], 1.6*e-12
	2# BMM2+LN, 8.3*e-18 [60, 20, 60, 60, 60, 60]
	3# LN+Linear+GeLU, [60, 32, 60, 60, 60, 60, 60, 60], 6.9*e-14, scale: 46
	4# Linear2+ '+' + LN, [60, 20, 60, 60, 60, 60], 8.22*e-18
	scale: 41 (#3 is 46), output range: 30 
	*/
	HE_CKKS *he1;
		HE_CKKS *he2;
		HE_CKKS *he3;
		HE_CKKS *he3_gelu1;
		HE_CKKS *he4;
	HE_CKKS *he_softmax;
	HE_CKKS *he_onetime;

	HE_CKKS *he_qk;
	HE *he_bfv;

	// assign scale factors for different blocks and layers
	CKKSScaleManager scale_mgr;

	FCMetadata data_lin1_0;
	FCMetadata data_lin1_1;

    FCMetadata data_lin2;
    FCMetadata data_lin3;
    FCMetadata data_lin4;

	FCMetadata data_lin_softmax;

	// Attention
	vector<PreprocessParams_1> pp_1;
	vector<PreprocessParams_2> pp_2;
	vector<PreprocessParams_2> pp_3;
	vector<PreprocessParams_2> pp_4;

	// Layer Norm
    vector<vector<uint64_t>> w_ln_1;
    vector<vector<uint64_t>> b_ln_1;

    vector<vector<uint64_t>> w_ln_2;
    vector<vector<uint64_t>> b_ln_2;

	vector<vector<Plaintext>> w_ln_1_pt;
	vector<vector<Plaintext>> w_ln_2_pt;

	// Pooling
    vector<vector<uint64_t>> w_p;
    vector<uint64_t> b_p;

    // Classification
    vector<vector<uint64_t>> w_c;
    vector<uint64_t> b_c;

	Linear_ckks();
	Linear_ckks(int party, sci::NetIO *io);

	PreprocessParams_1 params_preprocessing_ct_ct(
		HE_CKKS* he,
		vector<vector<vector<uint64_t>>> w_q,
		vector<vector<vector<uint64_t>>> w_k,
		vector<vector<vector<uint64_t>>> w_v,
		vector<vector<uint64_t>> b_q,
		vector<vector<uint64_t>> b_k,
		vector<vector<uint64_t>> b_v,
		const FCMetadata &data,
		int weight_scale = 12,
		int bias_scale = 12,
		int layer_id = 0
	);

	PreprocessParams_2 params_preprocessing_ct_pt(
		HE_CKKS* he,
		int32_t input_dim, 
		int32_t common_dim, 
		int32_t output_dim,
		vector<vector<uint64_t>> w,
		vector<uint64_t> b,
		const FCMetadata &data,
		int weight_scale = 12,
		int bias_scale = 12
	);
	void weights_preprocess(BertModel &bm);

	// =====================================================================
	// Streaming preprocessing API (added for memory-budget control).
	//
	// Why: in BLB the per-layer pp_* plaintext caches (CKKS plaintexts
	// at poly_modulus_degree=32768 with up to 9 RNS primes) are very
	// large (~30-40 GB per pp_3/pp_4, layer 0 alone reaches >100 GB if
	// all four pp_* are kept alive simultaneously). Eagerly preprocessing
	// every layer at construction time exceeds 100 GB peak even for a
	// single transformer block. The streaming API below lets the caller
	// (e.g. transformer_block_test or the end-to-end driver) preprocess
	// just the (layer, pp_index) it is about to consume, then release it
	// before moving on, so peak resident memory stays at ~38 GB.
	//
	// The eager wrapper ``weights_preprocess(bm)`` simply calls these
	// helpers in sequence and is preserved for backward compatibility.
	// =====================================================================
	void preprocess_pp_1(BertModel &bm, int layer_id);
	void preprocess_pp_2(BertModel &bm, int layer_id);
	void preprocess_pp_3(BertModel &bm, int layer_id);
	void preprocess_pp_4(BertModel &bm, int layer_id);
	void preprocess_w_ln_pt(BertModel &bm, int layer_id);
	// One-shot: copies pooler/classifier/LN scalar tensors to lin members.
	void preprocess_layer_misc(BertModel &bm);

	void release_pp_1(int layer_id);
	void release_pp_2(int layer_id);
	void release_pp_3(int layer_id);
	void release_pp_4(int layer_id);
	void release_w_ln_pt(int layer_id);

	vector<Ciphertext> linear_1(
		HE_CKKS* he,
		vector<Ciphertext> input_cts, 
		PreprocessParams_1 &pp,
		const FCMetadata &data,
		int layer_id = 0
		);
	
	vector<Ciphertext> linear_2(
		HE_CKKS* he,
		vector<Ciphertext> input_cts, 
		PreprocessParams_2 &pp,
		const FCMetadata &data
		);

	// concat on dim1
	// output: dim2 x (dim1xdim3)
	vector<vector<uint64_t>> concat_vec(
		uint64_t* att,
		int n,
		int dim1,
		int dim2);

	// concat on dim1
	// output: dim2 x (dim1xdim3)
	void concat(
		uint64_t* input,
		uint64_t* output,
		int n,
		int dim1,
		int dim2);

 	vector<Plaintext> generate_cross_packing_masks(HE_CKKS* he, const FCMetadata &data);

	vector<Ciphertext> rotation_by_one_depth3(
	HE_CKKS* he,
	const FCMetadata &data, 
	const Ciphertext &ct, 
	int k);

	vector<Ciphertext>
	bert_efficient_preprocess_vec(
		HE_CKKS* he,
		vector<int64_t> &input,
		const FCMetadata &data);
	
	
	uint64_t* bert_cross_packing_postprocess(
		HE_CKKS* he,
		vector<Ciphertext> &cts, 
		const FCMetadata &data);
	
	void plain_cross_packing_postprocess(
		uint64_t* input, 
		uint64_t * output,
		bool col_packing,
		const FCMetadata &data);
	
	void plain_cross_packing_postprocess_v(
		uint64_t* input, 
		uint64_t * output,
		bool col_packing,
		const FCMetadata &data);
	
	void plain_col_packing_preprocess(
		uint64_t* input, 
		uint64_t * output,
		uint64_t plain_mod,
		int common_dim,
		int input_dim);
	
	void plain_col_packing_preprocess_vec(
		vector<vector<uint64_t>> input, 
		uint64_t * output,
		uint64_t plain_mod,
		int common_dim,
		int input_dim);
	
	void plain_col_packing_postprocess(
		uint64_t* input, 
		uint64_t * output,
		bool col_packing,
		const FCMetadata &data);

	pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>
	bert_cross_packing_matrix(
		HE_CKKS* he,
		const uint64_t *const *matrix1,
		const uint64_t *const *matrix2,
		const FCMetadata &data);

	vector<pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>>
	bert_cross_packing_single_matrix(
		HE_CKKS* he,
		const vector<vector<vector<uint64_t>>> &weights,
		const FCMetadata &data,
		int weight_scale = 12,
		int layer_id = 0);

	vector<pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>>
	bert_cross_packing_single_matrix_mhp_all(
		HE_CKKS* he,
		const vector<vector<vector<uint64_t>>> &weights,
		const FCMetadata &data,
		int weight_scale = 12,
		int layer_id = 0);
	
	pair<vector<vector<Plaintext>>, vector<vector<Plaintext>>>
	bert_cross_packing_single_matrix_2(
		HE_CKKS* he,
		const uint64_t *const *matrix1,
		const uint64_t *const *matrix2,
		const FCMetadata &data,
		int weight_scale = 12);

	vector<vector<Plaintext>> bert_cross_packing_bias(
		HE_CKKS* he,
		const vector<vector<uint64_t>> &bias,
		const FCMetadata &data,
		int bias_scale = 12,
		int layer_id = 0);

	vector<vector<Plaintext>> bert_cross_packing_bias_mhp_all(
		HE_CKKS* he,
		const vector<vector<uint64_t>> &bias,
		const FCMetadata &data,
		int bias_scale = 12,
		int layer_id = 0);

	
	vector<Plaintext> bert_cross_packing_bias_2(
		HE_CKKS* he,
		const uint64_t *matrix, 
		const FCMetadata &data,
		int bias_scale = 12);

	// Cipher * Plain with BSGS for the first layer (Q,K,V)
	// Real-weight version: consumes preprocessed pp.wq/wk/wv_pack and pp.bq/bk/bv_pack.
	// pp.* args are non-const because we lazily mod_switch_inplace plaintexts to
	// the input ct level on the first call (CKKS level alignment for multiply_plain).
	void bert_cipher_plain_bsgs(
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
		int layer_id = 0);

	// Cipher * Plain with BSGS for other linear layers
	// Real-weight version: consumes preprocessed pp.cross_mat_single (.first/.second)
	// and pp.cross_bias_single. Non-const for the same lazy mod_switch reason.
	void bert_cipher_plain_bsgs_2(
		HE_CKKS* he,
		const vector<Ciphertext> &cts,
		vector<vector<Plaintext>> &enc_mat1,
		vector<vector<Plaintext>> &enc_mat2,
		vector<Plaintext> &enc_bias,
		const FCMetadata &data,
		vector<Ciphertext> &result);

	// Cipher * Cipher in the attention mechanism
	void bert_cipher_cipher_cross_packing(
		HE_CKKS* he,
		const FCMetadata &data,
		vector<Ciphertext> Cipher_plain_result,
		vector<Ciphertext> &results);

	// BLB §5.1 Multi-Head-Packing ct-ct MatMul for QK^T.
	//
	// For BERT-base/large block2 this path uses all-head MHP:
	//   Q/K ct block = d * virtual_heads + head.
	//   QK ct block  = diagonal * num_heads + head.
	// BERT-base uses virtual_heads=16 and leaves four lanes empty, then
	// compresses the final QK output back to the real 12-head layout.
	// The output is converted back to head-major row-major by
	// plain_cross_packing_postprocess before softmax.
	//
	// See `scripts/mhp_all_matmulcc.py` for the slot-level simulator that
	// proves the H=12 and H=16 layouts for delta + random Q/K.
	void bert_cipher_cipher_cross_packing_blb(
		HE_CKKS* he,
		const FCMetadata &data,
		vector<Ciphertext> Cipher_plain_result,
		vector<Ciphertext> &results,
		int layer_id = 0);

	// Softmax * V

	// Pack the sharing of softmax result on the client and encrypt
	vector<Ciphertext> preprocess_softmax_s1(
		HE_CKKS* he,
		uint64_t* matrix, 
		const FCMetadata &data);
	
	// Pack the sharing of softmax result on the server and encode to plaintext polynomials
	vector<vector<vector<Plaintext>>> 
	preprocess_softmax_s2(HE_CKKS* he, const uint64_t *matrix, const FCMetadata &data);

	void client_S1_V_R(HE_CKKS* he, const uint64_t *softmax_s1,uint64_t* V, uint64_t* result, const FCMetadata &data);

	void bert_postprocess_V(HE_CKKS* he,  uint64_t* input, uint64_t* result, const FCMetadata &data, const bool &col_packing);
	void bert_postprocess_V_enc(HE_CKKS* he, vector<Ciphertext> cts, uint64_t* result, const FCMetadata &data, const bool &col_packing);

	vector<vector<vector<Plaintext>>>
	preprocess_softmax_v_r(HE_CKKS* he, const uint64_t *matrix, const FCMetadata &data);

	vector<vector<vector<Plaintext>>> bert_softmax_v_packing_single_matrix(
		HE_CKKS* he,
		const vector<vector<vector<uint64_t>>> &weights, 
		const FCMetadata &data);

	void bert_softmax_V(
		HE_CKKS* he, vector<Ciphertext> &softmax_s1, 
		vector<Ciphertext> &V, 
		const FCMetadata &data, 
		vector<Ciphertext> &result);

	vector<Ciphertext> w_ln(HE_CKKS* he, vector<Ciphertext> ln);

	void preprocess_softmax(const uint64_t *input, uint64_t *output, const FCMetadata &data);

	void softmax_v(
		HE_CKKS* he,
		vector<vector<vector<Ciphertext>>> &softmax_s2, 
		vector<Ciphertext> &V, 
		const FCMetadata &data, 
		vector<Ciphertext> &result);

	// BLB §5.2 / App. C.2 Softmax*V under MHP.
	// Inputs are already MPC->CKKS repacked as:
	//   softmax_q: S_h in Q-like all-head MHP, scale 2^43
	//   v_t_k:     V_h^T padded to 128 columns in K-like all-head MHP,
	//              directly encoded at scale 2^26 so the K-role first
	//              mask/rescale is omitted.
	void softmax_v_mhp_all(
		HE_CKKS* he,
		const FCMetadata &data,
		vector<Ciphertext> &softmax_q,
		vector<Ciphertext> &v_t_k,
		vector<Ciphertext> &result,
        int layer_id);

	// Convert BLB §5.2 Softmax*V MHP output from block order
	//   global_block = value_dim * heads + head
	// to the feature-major order consumed by linear_2/Wo:
	//   global_block = value_index * heads + head.
	// The Wo rows are pre-permuted to match this col*head+h input order.
	void block4_mhp_sv_to_linear2_input(
		HE_CKKS* he,
		const FCMetadata &data_sv,
		const vector<Ciphertext> &sv_mhp,
		vector<Ciphertext> &linear2_input);

	vector<Ciphertext> block4_mhp_sv_fused_wo(
		HE_CKKS* he,
		const FCMetadata &data_sv,
		const vector<Ciphertext> &sv_mhp,
		PreprocessParams_2 &pp,
		const FCMetadata &data_wo,
        int layer_id);

	vector<vector<Plaintext>> softmax_mask_ct_ct(HE_CKKS* he, const FCMetadata &data);

	vector<vector<vector<Ciphertext>>> preprocess_softmax_s1_ct_ct(HE_CKKS* he, const vector<Ciphertext> &matrix, const FCMetadata &data);

	void init_scale_manager(int num_layers);
	void init_scale_manager(const CKKSScaleManager &mgr);

	// for different applications, we need to set different HE parameters
	void set_HE();
	void set_HE_bfv(size_t poly_modulus_degree, 
        vector<int> coeff_bit_sizes, uint64_t plain_mod_bitwidth);
	// void element_wise_mult(int32_t dim, FixArray input, FixArray weight, FixArray output);

	// void ckks_to_mpc(Plaintext pt, uint64_t* output, int length, uint64_t Q);


};
