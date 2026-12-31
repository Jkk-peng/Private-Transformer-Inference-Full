

#ifndef DLDB_DIFINES_H__
#define DLDB_DIFINES_H__


#include <unordered_map>
#include <vector>


// granularity types
#define DEFAULT_GRANULARITY 0  // for all layers, the approximation is same
#define LAYER_WISE 1 // different approximation per layer
#define HEAD_WISE 2 // different approximation per head
#define CHANNEL_WISE 3 // different approximation per channel

// model
#define BERT_BASE 0
#define BERT_LARGE 1
#define GPT2 2
#define VIT 3
#define LLAMA 4


inline constexpr std::size_t BertBaseLayers = 12;
inline constexpr std::size_t BertLargeLayers = 24;
inline constexpr std::size_t Gpt2Layers = 12;
inline constexpr std::size_t VitLayers = 12;
inline constexpr std::size_t LlamaLayers = 12;

inline constexpr std::size_t BertBaseHeads = 12;
inline constexpr std::size_t BertLargeHeads = 16;
inline constexpr std::size_t Gpt2Heads = 12;
inline constexpr std::size_t VitHeads = 12;
inline constexpr std::size_t LlamaHeads = 8;

using namespace std;

struct GeluCoeffPair {
  vector<double> pos; // x>=0
  vector<double> neg; // x<0
};

// constant term first
inline const std::unordered_map<int, GeluCoeffPair> GeluCoeff = {
  {1, GeluCoeffPair{
        /*pos*/ {-0.20266642, 1.07484643},
        /*neg*/ {-0.20266642, -0.57484643 + 0.5}   // 这里可以直接写表达式
  }},
  {2, GeluCoeffPair{
        /*pos*/ {-0.12136484, 0.94386247, 0.04261206},
        /*neg*/ {-0.12136484, -0.44386247 + 0.5, 0.04261206}
  }},
  {3, GeluCoeffPair{
        /*pos*/ {-0.01524885, 0.57426473, 0.35500657, -0.07415983},
        /*neg*/ {-0.01524885, -0.07426473 + 0.5, 0.35500657, 0.07415983}
  }},
  {4, GeluCoeffPair{
        /*pos*/ {0.00746413, -0.07087454 + 0.5, 0.58960402, -0.20949432, 0.02540485},
        /*neg*/ {0.00746413,  0.07087454 + 0.5, 0.58960402,  0.20949432, 0.02540485}
  }},
};

// horner's method coefficients, highest degree first
inline const std::unordered_map<int, vector<double>> GeluCoeffHorner = {
  {1, {0.57484643, -0.20266642}},
  {2, {0.04261206, 0.44386247, -0.12136484}},
  {3, {-0.07415983, 0.35500657, 0.07426473, -0.01524885}}
};

#include <cstdint>

// layer_idx -> coeff_set_id (1..4)
// BertBase
inline constexpr std::array<std::uint8_t, BertBaseLayers> LayerWiseGeluBertBase = {
    /*0*/ 4,
    /*1*/ 4,
    /*2*/ 4,
    /*3*/ 4,
    /*4*/ 4,
    /*5*/ 4,
    /*6*/ 4,
    /*7*/ 4,
    /*8*/ 4,
    /*9*/ 4,
    /*10*/ 4,
    /*11*/ 4
};

// layer_idx -> coeff_set_id (1..4)
// BertLarge
inline constexpr std::array<std::uint8_t, BertLargeLayers> LayerWiseGeluBertLarge = {
    /*0*/ 4,
    /*1*/ 4,
    /*2*/ 4,
    /*3*/ 4,
    /*4*/ 4,
    /*5*/ 4,
    /*6*/ 4,
    /*7*/ 4,
    /*8*/ 4,
    /*9*/ 4,
    /*10*/ 4,
    /*11*/ 4
};

// layer_idx -> coeff_set_id (1..4)
// GPT2
inline constexpr std::array<std::uint8_t, Gpt2Layers> LayerWiseGeluGpt2 = {
    /*0*/ 4,
    /*1*/ 4,
    /*2*/ 4,
    /*3*/ 4,
    /*4*/ 4,
    /*5*/ 4,
    /*6*/ 4,
    /*7*/ 4,
    /*8*/ 4,
    /*9*/ 4,
    /*10*/ 4,
    /*11*/ 4
};


// layer_idx -> coeff_set_id (1..4)
// VIT
inline constexpr std::array<std::uint8_t, VitLayers> LayerWiseGeluVit = {
    /*0*/ 4,
    /*1*/ 4,
    /*2*/ 4,
    /*3*/ 4,
    /*4*/ 4,
    /*5*/ 4,
    /*6*/ 4,
    /*7*/ 4,
    /*8*/ 4,
    /*9*/ 4,
    /*10*/ 4,
    /*11*/ 4
};

// layer_idx -> coeff_set_id (1..4)
// LLAMA
inline constexpr std::array<std::uint8_t, LlamaLayers> LayerWiseGeluLlama = {
    /*0*/ 4,
    /*1*/ 4,
    /*2*/ 4,
    /*3*/ 4,
    /*4*/ 4,
    /*5*/ 4,
    /*6*/ 4,
    /*7*/ 4,
    /*8*/ 4,
    /*9*/ 4,
    /*10*/ 4,
    /*11*/ 4
};

// layer_idx, head_idx -> coeff_set_id (1..4)
// BertBase
inline constexpr std::array<std::array<std::uint8_t, BertBaseHeads>, BertBaseLayers> HeadWiseGeluBertBase = {{
    // layer 0
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 1
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 2
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 3
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 4
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 5
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 6
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 7
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 8
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 9
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 10
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 11
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
}};

// layer_idx, head_idx -> coeff_set_id (1..4)
// BertLarge
inline constexpr std::array<std::array<std::uint8_t, BertLargeHeads>, BertLargeLayers> HeadWiseGeluBertLarge = {{
    // layer 0
    {{4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 1
    {{4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 2
    {{4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 3
    {{4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 4
    {{4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 5
    {{4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 6
    {{4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 7
    {{4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 8
    {{4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 9
    {{4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 10
    {{4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 11
    {{4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4}},
}};;

// layer_idx, head_idx -> coeff_set_id (1..4)
// GPT2
inline constexpr std::array<std::array<std::uint8_t, Gpt2Heads>, Gpt2Layers> HeadWiseGeluGpt2 = {{
    // layer 0
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 1
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 2
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 3
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 4
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 5
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 6
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 7
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 8
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 9
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 10
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 11
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
}};;


// layer_idx, head_idx -> coeff_set_id (1..4)
// VIT
inline constexpr std::array<std::array<std::uint8_t, VitHeads>, VitLayers> HeadWiseGeluVit = {{
    // layer 0
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 1
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 2
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 3
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 4
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 5
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 6
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 7
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 8
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 9
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 10
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
    // layer 11
    {{4,4,4,4,4,4,4,4,4,4,4,4}},
}};;

// layer_idx, head_idx -> coeff_set_id (1..4)
// LLAMA
inline constexpr std::array<std::array<std::uint8_t, LlamaHeads>, LlamaLayers> HeadWiseGeluLlama = {{
    // layer 0
    {{4,4,4,4,4,4,4,4}},
    // layer 1
    {{4,4,4,4,4,4,4,4}},
    // layer 2
    {{4,4,4,4,4,4,4,4}},
    // layer 3
    {{4,4,4,4,4,4,4,4}},
    // layer 4
    {{4,4,4,4,4,4,4,4}},
    // layer 5
    {{4,4,4,4,4,4,4,4}},
    // layer 6
    {{4,4,4,4,4,4,4,4}},
    // layer 7
    {{4,4,4,4,4,4,4,4}},
    // layer 8
    {{4,4,4,4,4,4,4,4}},
    // layer 9
    {{4,4,4,4,4,4,4,4}},
    // layer 10
    {{4,4,4,4,4,4,4,4}},
    // layer 11
    {{4,4,4,4,4,4,4,4}},
}};;


// set layer_idx and head_idx
inline std::uint8_t GetGeluCoeffSetId(int layer_idx, int model) {
      switch (model)
      {
      case BERT_BASE:
            return LayerWiseGeluBertBase[static_cast<std::size_t>(layer_idx)];
      case BERT_LARGE:
            return LayerWiseGeluBertLarge[static_cast<std::size_t>(layer_idx)];
      case GPT2:
            return LayerWiseGeluGpt2[static_cast<std::size_t>(layer_idx)];
      case VIT:
            // TODO
            return LayerWiseGeluVit[static_cast<std::size_t>(layer_idx)];
      case LLAMA:
            // TODO
            return LayerWiseGeluLlama[static_cast<std::size_t>(layer_idx)];
      default:
            break;
      }
}

// set layer_idx and head_idx
inline std::uint8_t GetGeluCoeffSetId(int layer_idx, int head_index, int model) {
      switch (model)
      {
      case BERT_BASE:
            return HeadWiseGeluBertBase[static_cast<std::size_t>(layer_idx)][static_cast<std::size_t>(head_index)];
      case BERT_LARGE:
            return HeadWiseGeluBertLarge[static_cast<std::size_t>(layer_idx)][static_cast<std::size_t>(head_index)];
      case GPT2:
            return HeadWiseGeluGpt2[static_cast<std::size_t>(layer_idx)][static_cast<std::size_t>(head_index)];
      case VIT:
            // TODO
            return HeadWiseGeluVit[static_cast<std::size_t>(layer_idx)][static_cast<std::size_t>(head_index)];
      case LLAMA:
            // TODO
            return HeadWiseGeluLlama[static_cast<std::size_t>(layer_idx)][static_cast<std::size_t>(head_index)];
      default:
            break;
      }
}


#endif