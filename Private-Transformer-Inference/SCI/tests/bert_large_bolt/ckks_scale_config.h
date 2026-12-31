#ifndef CKKS_SCALE_CONFIG_H__
#define CKKS_SCALE_CONFIG_H__

#include <vector>
#include <string>
#include <map>
#include <iostream>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include "blb_fused_stage_config.h"

// HE block type
enum class BlockType {
    BLOCK_1_ATTENTION,     // he4:  Q,K,V linear (ct*pt)
    BLOCK_2_BMM2_LN,       // he1:  BMM2 + LayerNorm
    BLOCK_3_SOFTMAX,       // he_softmax: softmax computation
    BLOCK_4_LINEAR2_LN,    // he2:  Linear2 + residual + LayerNorm
    BLOCK_5_LINEAR_GELU,   // he3:  LN + Linear + GeLU
    BLOCK_QK,              // he_qk: Q*K attention
    BLOCK_ONETIME,         // he_onetime: one-time operations
    NUM_BLOCKS
};

struct BlockHEParams {
    size_t poly_modulus_degree;
    std::vector<int> coeff_modulus_bits;
    int depth;

    BlockHEParams()
        : poly_modulus_degree(0), depth(0) {}

    BlockHEParams(size_t poly_mod, std::vector<int> coeff_bits, int d)
        : poly_modulus_degree(poly_mod), coeff_modulus_bits(std::move(coeff_bits)), depth(d) {}
};

// every block has different scale factors for input, weight, mask, bias and fft
// block-wise scale factor configuration
struct BlockScaleConfig {
    int input_scale;
    int weight_scale;
    int mask_scale;
    int bias_scale;
    int fft_scale;

    BlockScaleConfig()
        : input_scale(0), weight_scale(0), mask_scale(0), bias_scale(0), fft_scale(0) {}

    BlockScaleConfig(int input_s, int weight_s, int mask_s, int bias_s, int fft_s)
        : input_scale(input_s), weight_scale(weight_s), mask_scale(mask_s),
          bias_scale(bias_s), fft_scale(fft_s) {}

    double input_scale_factor() const { return std::pow(2.0, input_scale); }
    double weight_scale_factor() const { return std::pow(2.0, weight_scale); }
    double mask_scale_factor() const { return std::pow(2.0, mask_scale); }
    double bias_scale_factor() const { return std::pow(2.0, bias_scale); }

    void print(const std::string &block_name) const {
        std::cout << "  [" << block_name << "] "
                  << "input=" << input_scale
                  << ", weight=" << weight_scale
                  << ", mask=" << mask_scale
                  << ", bias=" << bias_scale
                  << ", fft=" << fft_scale << std::endl;
    }
};

// every layer has different scale factors for different blocks
// layer-wise scale factor configuration
struct LayerScaleConfig {
    std::map<BlockType, BlockScaleConfig> block_scales;
    std::map<BlockType, BlockHEParams> block_he_params;

    void set_block(BlockType block, const BlockScaleConfig &scale, const BlockHEParams &he_params) {
        block_scales[block] = scale;
        block_he_params[block] = he_params;
    }

    const BlockScaleConfig& get_scale(BlockType block) const {
        auto it = block_scales.find(block);
        assert(it != block_scales.end() && "BlockType not configured in this layer");
        return it->second;
    }

    const BlockHEParams& get_he_params(BlockType block) const {
        auto it = block_he_params.find(block);
        assert(it != block_he_params.end() && "BlockType HE params not configured in this layer");
        return it->second;
    }

    void print(int layer_id) const {
        std::cout << "=== Layer " << layer_id << " Scale Config ===" << std::endl;
        static const char* block_names[] = {
            "BLOCK_1_ATTENTION", "BLOCK_2_BMM2_LN", "BLOCK_3_SOFTMAX",
            "BLOCK_4_LINEAR2_LN", "BLOCK_5_LINEAR_GELU", "BLOCK_QK", "BLOCK_ONETIME"
        };
        for (auto &[bt, sc] : block_scales) {
            sc.print(block_names[static_cast<int>(bt)]);
        }
    }
};

class CKKSScaleManager {
public:
    std::vector<LayerScaleConfig> layer_configs;
    int num_layers;

    CKKSScaleManager() : num_layers(0) {}

    explicit CKKSScaleManager(int n_layers) : num_layers(n_layers) {
        layer_configs.resize(n_layers);
    }

    void set_num_layers(int n) {
        num_layers = n;
        layer_configs.resize(n);
    }

    void set_block_config(int layer_id, BlockType block,
                          const BlockScaleConfig &scale,
                          const BlockHEParams &he_params) {
        assert(layer_id >= 0 && layer_id < num_layers);
        layer_configs[layer_id].set_block(block, scale, he_params);
    }

    const BlockScaleConfig& get_scale(int layer_id, BlockType block) const {
        assert(layer_id >= 0 && layer_id < num_layers);
        return layer_configs[layer_id].get_scale(block);
    }

    const BlockHEParams& get_he_params(int layer_id, BlockType block) const {
        assert(layer_id >= 0 && layer_id < num_layers);
        return layer_configs[layer_id].get_he_params(block);
    }

    int get_input_scale(int layer_id, BlockType block) const {
        return get_scale(layer_id, block).input_scale;
    }

    int get_weight_scale(int layer_id, BlockType block) const {
        return get_scale(layer_id, block).weight_scale;
    }

    int get_mask_scale(int layer_id, BlockType block) const {
        return get_scale(layer_id, block).mask_scale;
    }

    int get_bias_scale(int layer_id, BlockType block) const {
        return get_scale(layer_id, block).bias_scale;
    }

    void print_all() const {
        std::cout << "========== CKKS Scale Configuration ==========" << std::endl;
        std::cout << "Total layers: " << num_layers << std::endl;
        for (int i = 0; i < num_layers; i++) {
            layer_configs[i].print(i);
        }
        std::cout << "===============================================" << std::endl;
    }

    // ---------------------------------------------------------------
    //  Pre-built default configurations
    //  Modify the values below to tune scales per block & layer.
    // ---------------------------------------------------------------

    static bool env_flag_enabled(const char *name) {
        const char *env = std::getenv(name);
        return env && env[0] && env[0] != '0';
    }

    static int env_int_value(const char *name, int fallback) {
        const char *env = std::getenv(name);
        if (!env || !env[0]) return fallback;
        return std::atoi(env);
    }

    static CKKSScaleManager create_bert_base_default(int num_layers) {
        CKKSScaleManager mgr(num_layers);
        const bool opt_he12 =
            env_flag_enabled("BLB_OPT_HE12") ||
            env_flag_enabled("BLB_OPT_HE_BLOCK12");
        const bool opt_half_all = env_flag_enabled("BLB_OPT_HE_HALF_SLOTS");
        const bool opt_half_mhp =
            env_flag_enabled("BLB_OPT_HE_MHP_HALF") ||
            env_flag_enabled("BLB_OPT_HE_MHP_HALF_SLOTS");
        const bool opt_half2 =
            opt_he12 &&
            (opt_half_all || opt_half_mhp ||
             env_flag_enabled("BLB_OPT_HE_HALF2") ||
             env_flag_enabled("BLB_OPT_HE2_HALF"));
        const bool opt_half3 =
            opt_half_all ||
            env_flag_enabled("BLB_OPT_HE_HALF34") ||
            env_flag_enabled("BLB_OPT_HE34_HALF") ||
            env_flag_enabled("BLB_OPT_HE_HALF3");
        const bool opt_half4 =
            opt_half_all || opt_half_mhp ||
            env_flag_enabled("BLB_OPT_HE_HALF34") ||
            env_flag_enabled("BLB_OPT_HE34_HALF") ||
            env_flag_enabled("BLB_OPT_HE_HALF4");
        const bool opt_block5 =
            env_flag_enabled("BLB_BLOCK5_STRICT_GRAPH") ||
            env_flag_enabled("BLB_OPT_HE_BLOCK5");
        const bool opt_block1_safe =
            env_flag_enabled("BLB_OPT_HE_BLOCK1_SAFE") ||
            env_flag_enabled("BLB_BLOCK1_SAFE_CHAIN");
        const bool opt_block1_chain40 =
            env_flag_enabled("BLB_OPT_HE_BLOCK1_CHAIN40") ||
            env_flag_enabled("BLB_BLOCK1_CHAIN40");
        const bool legacy_softmax_scale38 =
            env_flag_enabled("BLB_LEGACY_SOFTMAX_SCALE38") ||
            env_flag_enabled("BLB_BLOCK3_LEGACY_SCALE38") ||
            env_flag_enabled("BLB_LEGACY_SOFTMAX_SAFE_CHAIN") ||
            env_flag_enabled("BLB_BLOCK3_LEGACY_SAFE_CHAIN");

        for (int layer = 0; layer < num_layers; layer++) {
            const bool fused_block2 = blb_fused_block2_enabled(layer);
            const bool fused_block4 = blb_fused_block4_enabled(layer);
            const bool fused_block5 = blb_fused_block5_enabled(layer);
            // ------ Block 1: FFN2 bridge + next LN part1 (he4) ------
            //   This context is also used by linear4_add_layernorm_part1.
            //   It follows the legacy BLB Block1 graph supplied by the
            //   paper diagram: GeLU out 2^38, FFN2 weights 2^38, then
            //   LN-part1 reductions over a five-prime 60-bit chain.
            mgr.set_block_config(layer, BlockType::BLOCK_1_ATTENTION,
                BlockScaleConfig(
                    /*input_scale=*/  38,
                    /*weight_scale=*/ 38,
                    /*mask_scale=*/   38,
                    /*bias_scale=*/   38,
                    /*fft_scale=*/    25
                ),
                BlockHEParams(16384, {60, 60, 60, 60, 60}, 4)
            );

            // ------ Block 2: BMM2 + LN (he1) ------
            //   poly_mod=32768, 6 rescale nodes in the BLB QK^T chain.
            //   Q/K/V BSGS handles CKKS global-rotation boundary effects in
            //   plaintext packing, so it keeps the BOLT runtime depth:
            //   one ct-pt multiply followed by one rescale.
            //   SEAL exposes one fewer data level than coeff_modulus_bits
            //   entries here, so keep 8 primes to leave 7 data levels:
            //   LN -> Q/K -> Q/K mask1 -> K mask2/Q align -> QK -> final mask.
            mgr.set_block_config(layer, BlockType::BLOCK_2_BMM2_LN,
                BlockScaleConfig(
                    /*input_scale=*/  44,
                    /*weight_scale=*/ 44,
                    /*mask_scale=*/   54,
                    /*bias_scale=*/   44,
                    /*fft_scale=*/    25
                ),
                BlockHEParams(32768, {60, 35, 60, 60, 60, 60, 60, 60}, 7)
            );

            if (opt_he12) {
                // Experimental optimized HE schedule for the user's new
                // MRPC Block1/Block2 diagrams.  Keep Block2's slot count
                // unchanged by default; half-slot MHP experiments are
                // controlled by BLB_OPT_HE_HALF2 or BLB_OPT_HE_MHP_HALF.
                const size_t block2_poly = opt_half2 ? 16384 : 32768;
                if (opt_block1_chain40) {
                    mgr.set_block_config(layer, BlockType::BLOCK_1_ATTENTION,
                        BlockScaleConfig(
                            /*input_scale=*/  40,
                            /*weight_scale=*/ 20,
                            /*mask_scale=*/   20,
                            /*bias_scale=*/   35,
                            /*fft_scale=*/    25
                        ),
                        // Optimized Block1 standard graph:
                        //   GeLU out 40, FFN2 weight 20 -> FFN2 out 60;
                        //   mean: 60 + 20 = 80 -> rescale/drop45 -> 35;
                        //   centered square: 35 * 35 = 70, no rescale;
                        //   variance: 70 + 20 = 90 -> rescale/drop55 -> 35.
                        // The final 60-bit prime is the special prime.
                        BlockHEParams(16384, {60, 60, 55, 45, 60}, 4)
                    );
                } else if (opt_block1_safe) {
                    int block1_safe_extra_primes =
                        env_int_value("BLB_BLOCK1_SAFE_EXTRA_PRIMES", -1);
                    if (block1_safe_extra_primes < 0) {
                        block1_safe_extra_primes =
                            (env_flag_enabled("BLB_BLOCK1_SAFE_EXTRA_PRIME") ||
                             env_flag_enabled("BLB_OPT_HE_BLOCK1_SAFE_EXTRA_PRIME"))
                                ? 1
                                : 0;
                    }
                    if (block1_safe_extra_primes < 0) {
                        block1_safe_extra_primes = 0;
                    }
                    if (block1_safe_extra_primes > 2) {
                        block1_safe_extra_primes = 2;
                    }
                    std::vector<int> block1_safe_chain{60, 60, 60, 60, 60};
                    for (int i = 0; i < block1_safe_extra_primes; ++i) {
                        block1_safe_chain.push_back(60);
                    }
                    mgr.set_block_config(layer, BlockType::BLOCK_1_ATTENTION,
                        BlockScaleConfig(
                            /*input_scale=*/  38,
                            /*weight_scale=*/ 38,
                            /*mask_scale=*/   38,
                            /*bias_scale=*/   38,
                            /*fft_scale=*/    25
                        ),
                        // Safety ablation for all-degree4 runs: keep the
                        // N=16384 full-slot Block1 packing, but use the
                        // legacy five-prime margin to separate packing bugs
                        // from short-chain numerical/noise instability.
                        BlockHEParams(
                            16384,
                            block1_safe_chain,
                            4 + block1_safe_extra_primes)
                    );
                } else {
                    mgr.set_block_config(layer, BlockType::BLOCK_1_ATTENTION,
                        BlockScaleConfig(
                            /*input_scale=*/  30,
                            /*weight_scale=*/ 20,
                            /*mask_scale=*/   20,
                            /*bias_scale=*/   34,
                            /*fft_scale=*/    25
                        ),
                        // Diagram drop order: 60,36,54,60.  SEAL stores
                        // primes in seal_order so rescale drops them in
                        // reverse.  Keep Block1 at N=16384 for all secure
                        // variants; this bridge packs FFN2/LN slots
                        // independently of the MHP half-slot experiments
                        // used by Blocks 2/4.
                        BlockHEParams(16384, {60, 54, 36, 60}, 3)
                    );
                }
                mgr.set_block_config(layer, BlockType::BLOCK_2_BMM2_LN,
                    BlockScaleConfig(
                        /*input_scale=*/  31,
                        /*weight_scale=*/ 22,
                        /*mask_scale=*/   15,
                        /*bias_scale=*/   31,
                        /*fft_scale=*/    25
                    ),
                    // Diagram seal_order: 60,49,52,51,60.
                    BlockHEParams(block2_poly, {60, 49, 52, 51, 60}, 4)
                );
                if (fused_block2) {
                    mgr.set_block_config(layer, BlockType::BLOCK_2_BMM2_LN,
                        BlockScaleConfig(
                            /*input_scale=*/  22,
                            /*weight_scale=*/ 16,
                            /*mask_scale=*/   15,
                            /*bias_scale=*/   59,
                            /*fft_scale=*/    25
                        ),
                        BlockHEParams(block2_poly, {60, 60, 60, 60}, 3)
                    );
                }
            }

            // ------ Block 3: Softmax (he_softmax) ------
            //   poly_mod=32768, depth=7
            const int legacy_softmax_scale = legacy_softmax_scale38 ? 38 : 40;
            mgr.set_block_config(layer, BlockType::BLOCK_3_SOFTMAX,
                BlockScaleConfig(
                    /*input_scale=*/  legacy_softmax_scale,
                    /*weight_scale=*/ legacy_softmax_scale,
                    /*mask_scale=*/   legacy_softmax_scale,
                    /*bias_scale=*/   legacy_softmax_scale,
                    /*fft_scale=*/    25
                ),
                // The legacy softmax path must finish with a single CRT
                // prime before CKKS->MPC. The scale38 safety mode keeps the
                // same depth and final single 60-bit prime, but lowers each
                // intermediate rescale prime from 40 to 38 bits so the final
                // CKKS value has two more bits of decryption headroom.
                BlockHEParams(
                    32768,
                    legacy_softmax_scale38
                        ? std::vector<int>{60, 38, 38, 38, 38, 38, 38, 38, 60}
                        : std::vector<int>{60, 40, 40, 40, 40, 40, 40, 40, 60},
                    7)
            );

            // ------ Block 4: Linear2 + residual + LN (he2) ------
            //   poly_mod=32768, depth=7
            mgr.set_block_config(layer, BlockType::BLOCK_4_LINEAR2_LN,
                BlockScaleConfig(
                    /*input_scale=*/  43,
                    /*weight_scale=*/ 43,
                    /*mask_scale=*/   43,
                    /*bias_scale=*/   43,
                    /*fft_scale=*/    25
                ),
                BlockHEParams(32768, {60, 60, 60, 60, 60, 60, 60}, 7)
            );

            if (opt_he12) {
                const size_t he3_poly = opt_half3 ? 16384 : 32768;
                const size_t he4_poly = opt_half4 ? 16384 : 32768;
                const bool block4_high_v =
                    env_flag_enabled("BLB_BLOCK4_HIGH_V_GRAPH");
                // Optimized Block3/4 schedules from the new diagrams:
                // Block3 exp6 keeps x/2^n at 2^43, then performs six
                // square/rescale steps to 2^31.  Block4 keeps the BSGS
                // layout but follows the pre-fuse Block4 scale graph:
                //   softmax 2^35 --mask 2^14--> 2^49,
                //   V 2^24 --mask 2^15--> 2^39,
                //   softmax*V 88 -> rescale by 57 -> 31,
                //   placement mask 2^14 -> 45, Wo(2^22) -> AttnOut 67,
                //   LN mean 87 -> 31, square 62, variance 82 -> 28.
                //
                // A strict non-fused diag->col reorder with logical 0/1
                // selector masks needs one real mask multiply followed by a
                // rescale after accumulation.  Reserve one extra 56-bit data
                // prime for that reorder rescale; without it the subsequent
                // LN square reaches level 1 with scale 2^62 and SEAL rejects
                // the multiply.
                const bool block4_diag_rescale_after_accum =
                    env_flag_enabled("BLB_BLOCK4_DIAG_REORDER_RESCALE_AFTER_ACCUM");
                mgr.set_block_config(layer, BlockType::BLOCK_3_SOFTMAX,
                    BlockScaleConfig(
                        /*input_scale=*/  28,
                        /*weight_scale=*/ 28,
                        /*mask_scale=*/   28,
                        /*bias_scale=*/   28,
                        /*fft_scale=*/    25
                    ),
                    BlockHEParams(
                        he3_poly,
                        {60, 31, 31, 31, 31, 31, 55, 60},
                        6)
                );
                mgr.set_block_config(layer, BlockType::BLOCK_4_LINEAR2_LN,
                    BlockScaleConfig(
                        /*input_scale=*/  35,
                        /*weight_scale=*/ block4_high_v ? 24 : 22,
                        /*mask_scale=*/   14,
                        /*bias_scale=*/   block4_high_v ? 77 : 67,
                        /*fft_scale=*/    25
                    ),
                    BlockHEParams(
                        he4_poly,
                        block4_high_v
                            ? (block4_diag_rescale_after_accum
                                ? std::vector<int>{60, 60, 60, 60, 60, 60}
                                : std::vector<int>{60, 60, 60, 60, 60})
                            : (block4_diag_rescale_after_accum
                                ? std::vector<int>{60, 54, 56, 56, 57, 60}
                                : std::vector<int>{60, 54, 56, 57, 60}),
                        block4_diag_rescale_after_accum ? 5 : 4)
                );
                if (fused_block4) {
                    mgr.set_block_config(layer, BlockType::BLOCK_4_LINEAR2_LN,
                        BlockScaleConfig(
                            /*input_scale=*/  21,
                            /*weight_scale=*/ 15,
                            /*mask_scale=*/   14,
                            /*bias_scale=*/   95,
                            /*fft_scale=*/    25
                        ),
                        // User fused Block4 graph:
                        //   softmax 21 + mask13 -> 34
                        //   V 19 + mask13 -> 32
                        //   S*V 66 + mask14 -> 80
                        //   Wo 15 -> AttnOut 95
                        //   LN mean 109 ->49, square 98 ->38, var 53.
                        BlockHEParams(he4_poly, {60, 60, 60, 60}, 3)
                    );
                }
            }

            // ------ Block 5: LN + Linear + GeLU (he3) ------
            //   poly_mod=32768, depth=6
            //   SEAL drops coefficient primes from the tail during rescale,
            //   so the middle primes are listed in reverse drop order:
            //   normalize 40, gamma 38, FFN1 56, GeLU powers 60/60,
            //   coefficient multiply 60.
            mgr.set_block_config(layer, BlockType::BLOCK_5_LINEAR_GELU,
                BlockScaleConfig(
                    /*input_scale=*/  46,
                    /*weight_scale=*/ 46,
                    /*mask_scale=*/   46,
                    /*bias_scale=*/   46,
                    /*fft_scale=*/    25
                ),
                BlockHEParams(32768, {60, 60, 60, 60, 56, 38, 40, 60}, 6)
            );

            if (opt_block5) {
                // Optimized Block5 schedule from the new diagram:
                //   LN part2:       31 + 31 -> rescale by 31 -> 31,
                //                   gamma at 20 -> 51 without rescale.
                //   FFN1:           51 + 22 -> rescale by 42 -> 31.
                //   GeLU powers:    x^2 62 -> rescale by 31 -> 31,
                //                   x^3/x^4 at 62, coeffs at 20,
                //                   final 82 -> rescale by 51 -> 31.
                // The middle primes are in SEAL order, i.e. reverse drop
                // order between the 60-bit head and special tail prime.
                mgr.set_block_config(layer, BlockType::BLOCK_5_LINEAR_GELU,
                    BlockScaleConfig(
                        /*input_scale=*/  31,
                        /*weight_scale=*/ 22,
                        /*mask_scale=*/   20,
                        /*bias_scale=*/   31,
                        /*fft_scale=*/    25
                    ),
                    BlockHEParams(32768, {60, 51, 31, 42, 31, 60}, 5)
                );
                if (fused_block5) {
                    mgr.set_block_config(layer, BlockType::BLOCK_5_LINEAR_GELU,
                        BlockScaleConfig(
                            /*input_scale=*/  33,
                            /*weight_scale=*/ 22,
                            /*mask_scale=*/   25,
                            /*bias_scale=*/   43,
                            /*fft_scale=*/    25
                        ),
                        // Fused Block5 graph:
                        //   FFN1 109 -> rescale/drop60 -> 49
                        //   x^2  98 -> rescale/drop59 -> 39
                        //   GeLU 103 -> rescale/drop60 -> 43.
                        // The final 60-bit prime is the special prime, so the
                        // active chain before FFN1 is the first four entries;
                        // keep its tail at 60 and the next tail at 59.
                        BlockHEParams(32768, {60, 60, 59, 60, 60}, 4)
                    );
                }
            }

            // ------ Block QK: Q*K attention (he_qk) ------
            //   poly_mod=32768, depth=4
            mgr.set_block_config(layer, BlockType::BLOCK_QK,
                BlockScaleConfig(
                    /*input_scale=*/  44,
                    /*weight_scale=*/ 44,
                    /*mask_scale=*/   44,
                    /*bias_scale=*/   44,
                    /*fft_scale=*/    25
                ),
                BlockHEParams(32768, {60, 60, 60, 60, 60}, 4)
            );

            // ------ Block Onetime (he_onetime) ------
            //   poly_mod=8192, depth=2.  This helper is only for isolated
            //   one-shot ct*ct diagnostics.  The production BLB softmax
            //   power-exp chain uses BLOCK_3_SOFTMAX above, with seven
            //   consecutive HE rescale levels and no intermediate MPC
            //   round-trip between squarings.
            mgr.set_block_config(layer, BlockType::BLOCK_ONETIME,
                BlockScaleConfig(
                    /*input_scale=*/  40,
                    /*weight_scale=*/ 40,
                    /*mask_scale=*/   40,
                    /*bias_scale=*/   40,
                    /*fft_scale=*/    20
                ),
                BlockHEParams(8192, {60, 40, 60}, 2)
            );
        }

        return mgr;
    }

    // Example: per-layer customization for deeper models
    static CKKSScaleManager create_bert_large_default(int num_layers) {
        CKKSScaleManager mgr = create_bert_base_default(num_layers);

        // Override specific layers as needed.
        // For example, later layers may tolerate smaller scales:
        //
        //   for (int layer = num_layers / 2; layer < num_layers; layer++) {
        //       auto sc = mgr.get_scale(layer, BlockType::BLOCK_5_LINEAR_GELU);
        //       sc.weight_scale -= 2;
        //       mgr.set_block_config(layer, BlockType::BLOCK_5_LINEAR_GELU, sc,
        //           mgr.get_he_params(layer, BlockType::BLOCK_5_LINEAR_GELU));
        //   }

        return mgr;
    }
};

#endif // CKKS_SCALE_CONFIG_H__
