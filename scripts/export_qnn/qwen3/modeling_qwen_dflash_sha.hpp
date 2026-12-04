// Copyright (c) MLLM Team / DFlash-on-mllm port.
// Licensed under the MIT License.
//
// DFlash target model definition (SHA optimized) for QNN AOT.
//
// Differences from the stock modeling_qwen_qnn_aot_sha.hpp:
//   * Adds Qwen3TextDFlashSHA which exposes K extra hidden taps
//     (selected by `target_layer_ids`) needed by the DFlash draft model.
//   * Adds Qwen3ForCausalLMDFlash_SHA which mirrors the stock
//     Qwen3ForCausalLM_SHA but uses the multi-tap text model and
//     plumbs the extra outputs through to the IR.
//
// All other components (ptq utilities, Qwen3MLP, Qwen3AttentionSHA,
// Qwen3DecoderSHA, prepareParametersForSHA) are reused verbatim from
// the original header.

#pragma once

#include <array>
#include <algorithm>
#include <vector>

#include "modeling_qwen_qnn_aot_sha.hpp"  // Reuse all stock SHA components.

namespace mllm::models::qwen3::sha::dflash {

// ---------------------------------------------------------------------------
// DFlash configuration constants (must match the draft checkpoint!).
//
// Source: DFlash draft config.
//   block_size       = 16
//   target_layer_ids = [1, 9, 17, 25, 33] for Qwen3-4B-DFlash-b16
//                    = [1, 7, 13, 19, 25] for Qwen3-0.6B-DFlash-b16
// Override DFLASH_TARGET_TAP_IDS at compile time for non-4B targets.
// ---------------------------------------------------------------------------

inline constexpr int kBlockSize = 16;
#ifndef DFLASH_TARGET_TAP_IDS
#define DFLASH_TARGET_TAP_IDS 1, 9, 17, 25, 33
#endif
inline constexpr std::array<int, 5> kDFlashTargetLayerIds = {DFLASH_TARGET_TAP_IDS};
inline constexpr std::array<int, 8> kQkSentinelLayerIds = {0, 4, 8, 12, 16, 20, 24, 27};
inline constexpr int kQkSentinelTapsPerLayer = 23;

// ---------------------------------------------------------------------------
// Qwen3TextDFlashSHA
//
// Same architecture as Qwen3TextSHA, but exports additional "hidden tap"
// outputs picked from layers indexed by kDFlashTargetLayerIds.
//
// Output ordering (must stay stable for downstream IR consumers):
//   [0]                                   : final hidden_states (post norm)
//   [1               .. 1 + L_target)     : new keys for every layer
//   [1 + L_target    .. 1 + 2*L_target)   : new values for every layer
//   [1 + 2*L_target  .. 1 + 2*L_target + K_taps) : DFlash hidden taps
//
// where L_target = cfg.num_hidden_layers (36 for Qwen3-4B) and K_taps = 5.
// ---------------------------------------------------------------------------

class Qwen3TextDFlashSHA final : public nn::Module {
  nn::ModuleListWithIdx<Qwen3DecoderSHA> decode_blocks_;
  nn::RMSNorm norm_;
  nn::Embedding embedding_;
  nn::Param rope_sin_;
  nn::Param rope_cos_;
  int32_t num_hidden_layers_;
  int32_t hidden_size_;
  bool packed_hidden_output_ = false;
  bool packed_hidden_no_view_ = false;
  bool packed_hidden_raw_ = false;
  bool packed_hidden_fp16_ = false;
  bool layer0_output_tap_ = false;
  bool layer0_fine_taps_ = false;
  bool multi_layer_qk_taps_ = false;
  bool kv_uint16_cache_ = false;
  bool delta_journal_inputs_ = false;
  int32_t packed_hidden_tap_limit_ = static_cast<int32_t>(kDFlashTargetLayerIds.size());

 public:
  Qwen3TextDFlashSHA() = default;

  Qwen3TextDFlashSHA(const std::string& name, const Qwen3Config& cfg, bool packed_hidden_output = false,
                     bool packed_hidden_no_view = false,
                     bool packed_hidden_raw = false,
                     bool packed_hidden_fp16 = false,
                     int32_t packed_hidden_tap_limit = static_cast<int32_t>(kDFlashTargetLayerIds.size()),
                     bool layer0_output_tap = false,
                     bool layer0_fine_taps = false,
                     bool multi_layer_qk_taps = false,
                     bool kv_uint16_cache = false,
                     bool delta_journal_inputs = false)
      : nn::Module(name) {
    num_hidden_layers_ = cfg.num_hidden_layers;
    hidden_size_ = cfg.hidden_size;
    packed_hidden_output_ = packed_hidden_output;
    packed_hidden_no_view_ = packed_hidden_no_view;
    packed_hidden_raw_ = packed_hidden_raw;
    packed_hidden_fp16_ = packed_hidden_fp16;
    layer0_output_tap_ = layer0_output_tap;
    kv_uint16_cache_ = kv_uint16_cache;
    delta_journal_inputs_ = delta_journal_inputs;
    packed_hidden_tap_limit_ =
        std::clamp(packed_hidden_tap_limit, int32_t{1}, static_cast<int32_t>(kDFlashTargetLayerIds.size()));
    layer0_fine_taps_ = layer0_fine_taps;
    multi_layer_qk_taps_ = multi_layer_qk_taps;
    decode_blocks_ = reg<nn::ModuleListWithIdx<Qwen3DecoderSHA>>("layers", cfg.num_hidden_layers, cfg);
    for (auto [idx, b] : enumerate(decode_blocks_.list())) {
      b.self_attn_.layer_idx_ = idx;
      if (layer0_fine_taps_ && idx == 0) {
        b.dump_layer0_fine_taps_ = true;
      }
      if (multi_layer_qk_taps_ && isQkSentinelLayer(static_cast<int>(idx), cfg.num_hidden_layers)) {
        b.dump_qk_sentinel_taps_ = true;
      }
      b.kv_uint16_cache_ = kv_uint16_cache_;
    }
    norm_ = reg<nn::RMSNorm>("norm", cfg.rms_norm_eps);
    embedding_ = reg<nn::Embedding>("embed_tokens", cfg.vocab_size, cfg.hidden_size);
    rope_sin_ = reg<nn::Param>("mllm_max_sin_embedding", "model.mllm_max_sin_embedding");
    rope_cos_ = reg<nn::Param>("mllm_max_cos_embedding", "model.mllm_max_cos_embedding");
  }

  // Helper: O(1) check whether a layer index is one of the DFlash taps.
  static bool isTapLayer(int layer_idx) {
    for (int t : kDFlashTargetLayerIds) {
      if (t == layer_idx) return true;
    }
    return false;
  }

  static bool isQkSentinelLayer(int layer_idx, int num_layers) {
    for (int t : kQkSentinelLayerIds) {
      if (t == layer_idx && t < num_layers) return true;
    }
    return false;
  }

  std::vector<Tensor> forward(const std::vector<Tensor>& inputs, const std::vector<AnyValue>& args) override {
    auto& blocks = decode_blocks_.list();

    // Embedding lookup.
    auto x = embedding_(inputs[0]);
    const auto& position_ids = inputs[1];
    auto causal_mask = inputs[2];

    // RoPE (gather sin/cos for the requested positions).
    // clang-format off
    auto llm_embedding_sin = nn::functional::gather(
        ptq::QDQ_ROPE(this, rope_sin_(), "sin_embedding_input_qdq"), 1, position_ids);
    auto llm_embedding_cos = nn::functional::gather(
        ptq::QDQ_ROPE(this, rope_cos_(), "cos_embedding_input_qdq"), 1, position_ids);
    // clang-format on

    std::vector<Tensor> keys;
    std::vector<Tensor> values;
    std::vector<Tensor> dflash_taps;
    std::vector<Tensor> layer0_fine_taps;
    std::vector<Tensor> qk_sentinel_taps;
    Tensor layer0_tap = Tensor::nil();
    keys.reserve(num_hidden_layers_);
    values.reserve(num_hidden_layers_);
    dflash_taps.reserve(kDFlashTargetLayerIds.size());
    layer0_fine_taps.reserve(25);
    qk_sentinel_taps.reserve(kQkSentinelLayerIds.size() * kQkSentinelTapsPerLayer);

    for (auto [index, block] : enumerate(blocks)) {
      auto past_key = inputs[3 + index];
      auto past_value = inputs[3 + index + num_hidden_layers_];
      if (delta_journal_inputs_) {
        auto delta_key = inputs[3 + 2 * num_hidden_layers_ + index];
        auto delta_value = inputs[3 + 3 * num_hidden_layers_ + index];
        past_key = nn::functional::concat({past_key, delta_key}, -1);
        past_value = nn::functional::concat({past_value, delta_value}, 2);
      }
      auto out = block(x, llm_embedding_sin, llm_embedding_cos, causal_mask, past_key, past_value);
      x = out[0];
      keys.push_back(out[1]);
      values.push_back(out[2]);
      if (layer0_fine_taps_ && static_cast<int>(index) == 0 && out.size() > 3) {
        for (size_t i = 3; i < out.size(); ++i) {
          layer0_fine_taps.push_back(out[i]);
        }
      }
      if (multi_layer_qk_taps_ && isQkSentinelLayer(static_cast<int>(index), num_hidden_layers_) && out.size() > 3) {
        for (size_t i = 3; i < out.size(); ++i) {
          qk_sentinel_taps.push_back(out[i]);
        }
      }
      if (layer0_output_tap_ && static_cast<int>(index) == 0) {
        layer0_tap = x;
      }

      // DFlash hidden tap.
      // We tap the *output* of the decoder block (post residual + MLP),
      // matching the PyTorch reference where extract_context_feature uses
      // hidden_states[layer_id + offset] and offset == 1 (i.e. each layer's
      // output is collected as the "context" representation).
      if (isTapLayer(static_cast<int>(index))) {
        // Note: x at this point is the layer's full residual output, in
        // kUInt16PerTensorAsy. Down-stream host code is expected to pull
        // scale/zero_point from the QDQ params bound to that layer's
        // post add_0_output_qdq.
        dflash_taps.push_back(x);
      }
    }

    // Final norm (also produces the conventional last hidden state).
    auto last_hidden = norm_(ptq::QDQ(this, x, "norm_input_qdq"));
    last_hidden = last_hidden.view({1, 1, -1, hidden_size_}, true);

    std::vector<Tensor> ret;
    ret.reserve(1 + 2 * num_hidden_layers_ + (packed_hidden_output_ ? 1 : dflash_taps.size()) +
                (layer0_output_tap_ ? 1 : 0) + (layer0_fine_taps_ ? layer0_fine_taps.size() : 0) +
                (multi_layer_qk_taps_ ? qk_sentinel_taps.size() + 1 : 0));
    ret.push_back(last_hidden);
    for (const auto& k : keys) ret.push_back(k);
    for (const auto& v : values) ret.push_back(v);
    if (packed_hidden_output_) {
      std::vector<Tensor> packed_inputs;
      const auto pack_count =
          std::min<int32_t>(packed_hidden_tap_limit_, static_cast<int32_t>(dflash_taps.size()));
      packed_inputs.reserve(pack_count);
      for (int32_t i = 0; i < pack_count; ++i) {
        const auto& h = dflash_taps[static_cast<size_t>(i)];
        if (packed_hidden_fp16_) {
          auto h_fp16 = h;
          packed_inputs.push_back(h_fp16.to(kFloat16));
        } else {
          packed_inputs.push_back(packed_hidden_raw_ ? h : ptq::QDQ(this, h, "packed_hidden_input_qdq"));
        }
      }
      auto packed_hidden =
          (pack_count == 1) ? packed_inputs.front() : nn::functional::concat(packed_inputs, -1);
      if (!packed_hidden_no_view_) {
        packed_hidden = packed_hidden.view({1, -1, hidden_size_ * static_cast<int>(pack_count)}, true);
      }
      ret.push_back(packed_hidden);
    } else {
      for (const auto& h : dflash_taps) ret.push_back(h);
    }
    if (layer0_output_tap_) {
      ret.push_back(layer0_tap);
    }
    if (layer0_fine_taps_) {
      for (const auto& h : layer0_fine_taps) {
        ret.push_back(h);
      }
    }
    if (multi_layer_qk_taps_) {
      for (const auto& h : qk_sentinel_taps) {
        ret.push_back(h);
      }
      ret.push_back(x);
    }

    return ret;
  }
};

// ---------------------------------------------------------------------------
// Qwen3ForCausalLMDFlash_SHA
//
// Wraps Qwen3TextDFlashSHA + lm_head, identical in spirit to
// Qwen3ForCausalLM_SHA but with the IR carrying the DFlash hidden taps.
// The taps are passed straight through (no further QDQ/cast); they appear
// as additional outputs of the "model" graph.
// ---------------------------------------------------------------------------

class Qwen3ForCausalLMDFlash_SHA : public ARGeneration, public nn::Module {
 public:
  explicit Qwen3ForCausalLMDFlash_SHA(const Qwen3Config& cfg, bool argmax_output = false, bool packed_hidden_output = false,
                                      bool packed_hidden_no_view = false,
                                      bool packed_hidden_raw = false,
                                      bool packed_hidden_fp16 = false,
                                      int32_t packed_hidden_tap_limit = static_cast<int32_t>(kDFlashTargetLayerIds.size()),
                                      bool layer0_output_tap = false,
                                      bool layer0_fine_taps = false,
                                      bool no_lm_head = false,
                                      bool kv_uint16_cache = false,
                     bool multi_layer_qk_taps = false,
                     bool delta_journal_inputs = false)
      : cfg(cfg), argmax_output_(argmax_output), packed_hidden_output_(packed_hidden_output),
        packed_hidden_no_view_(packed_hidden_no_view), packed_hidden_raw_(packed_hidden_raw),
        packed_hidden_fp16_(packed_hidden_fp16),
        packed_hidden_tap_limit_(packed_hidden_tap_limit), layer0_output_tap_(layer0_output_tap),
        layer0_fine_taps_(layer0_fine_taps),
        no_lm_head_(no_lm_head), kv_uint16_cache_(kv_uint16_cache),
        multi_layer_qk_taps_(multi_layer_qk_taps), delta_journal_inputs_(delta_journal_inputs) {
    eos_token_id_ = cfg.end_of_text_token_id;
    max_length_ = cfg.max_cache_length;
    tie_word_embeddings_ = cfg.tie_word_embeddings;

    llm = reg<Qwen3TextDFlashSHA>("model", cfg, packed_hidden_output_, packed_hidden_no_view_, packed_hidden_raw_,
                                  packed_hidden_fp16_, packed_hidden_tap_limit_, layer0_output_tap_,
                                  layer0_fine_taps_, multi_layer_qk_taps_, kv_uint16_cache_, delta_journal_inputs_);

    if (!no_lm_head_ && cfg.tie_word_embeddings) {
      lm_head_ = reg<nn::Conv2D>("lm_head", cfg.hidden_size, cfg.vocab_size, CONV2D_PROPERTY);
    }
  }

  IROutput trace(const ARGenerationOutputPast& input, const ARGenerationArgs& args) override {
    ir::IRContext::ptr_t llm_ir = nullptr;

    auto sequence = input.at("sequence");
    auto causal_mask = input.at("causal_mask");

    std::vector<Tensor> kv_caches;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
      auto name = "past_key_" + std::to_string(i);
      if (!input.count(name)) throw std::runtime_error("Missing KV cache for layer " + std::to_string(i));
      kv_caches.push_back(input.at(name));
    }
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
      auto name = "past_value_" + std::to_string(i);
      if (!input.count(name)) throw std::runtime_error("Missing KV cache for layer " + std::to_string(i));
      kv_caches.push_back(input.at(name));
    }
    if (delta_journal_inputs_) {
      for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        auto name = "delta_key_" + std::to_string(i);
        if (!input.count(name)) throw std::runtime_error("Missing delta key for layer " + std::to_string(i));
        kv_caches.push_back(input.at(name));
      }
      for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        auto name = "delta_value_" + std::to_string(i);
        if (!input.count(name)) throw std::runtime_error("Missing delta value for layer " + std::to_string(i));
        kv_caches.push_back(input.at(name));
      }
    }

    auto seq_len = sequence.shape()[1];
    Tensor position_ids = Tensor::nil();
    if (input.count("position_ids")) {
      position_ids = input.at("position_ids");
      // Decode-style single-step convenience left in for parity with stock
      // Qwen3ForCausalLM_SHA::trace; verify graph (seq_len > 1) does not
      // hit this branch.
      if (seq_len == 1) {
        auto last_pos = *position_ids.offsettedPtr<int32_t>({position_ids.shape()[1] - 1});
        position_ids = Tensor::empty({1}, kInt32, kCPU).alloc();
        *position_ids.offsettedPtr<int32_t>({0}) = last_pos + 1;
      }
    } else {
      position_ids = Tensor::empty({seq_len}, kInt32, kCPU).alloc();
      auto position_ids_ptr = position_ids.ptr<int32_t>();
      for (int s = 0; s < seq_len; ++s) { position_ids_ptr[s] = s; }
    }

    ir::lowlevel::traceStart();

    std::vector<Tensor> llm_inputs = {sequence, position_ids, causal_mask};
    llm_inputs.insert(llm_inputs.end(), kv_caches.begin(), kv_caches.end());

    auto llm_outputs = llm(llm_inputs);

    // llm_outputs[0] is the final hidden-states (post norm); the next
    // 2 * L are KVs; the trailing output is either five separate DFlash taps
    // or one packed fp16 [1, seq, 12800] hidden tensor.
    auto pre_lm_head_hidden = llm_outputs[0];

    std::vector<Tensor> graph_outputs;
    if (no_lm_head_) {
      auto hidden_out = ptq::QDQ(this, pre_lm_head_hidden, "lm_head_input_qdq");
      graph_outputs.reserve(llm_outputs.size());
      graph_outputs.push_back(hidden_out);
      for (size_t i = 1; i < llm_outputs.size(); ++i) { graph_outputs.push_back(llm_outputs[i]); }
    } else {
      auto seq_out = lm_head_(ptq::QDQ(this, pre_lm_head_hidden, "lm_head_input_qdq"));
      seq_out = ptq::QDQ(this, seq_out, "lm_head_output_qdq");
      if (argmax_output_) {
        auto top1 = nn::functional::topk(seq_out, 1, -1, true, true);
        seq_out = top1[1].view({-1}, true);
      }
      graph_outputs.reserve(llm_outputs.size());
      graph_outputs.push_back(seq_out);
      for (size_t i = 1; i < llm_outputs.size(); ++i) { graph_outputs.push_back(llm_outputs[i]); }
    }
    for (auto& output : graph_outputs) { (void)output; }

    // Every llm_output beyond [0] (KVs + DFlash taps) is already a graph
    // value, so we don't have to do anything additional - the IR will
    // discover them as live outputs because they're consumed by the
    // returned tuple. To keep them alive we touch them via traceComment
    // markers (cheap & no-op at runtime).
    ir::lowlevel::traceComment("DFlash target with multi-layer hidden taps");
    llm_ir = ir::lowlevel::traceStop();

    return {{"model", llm_ir}};
  }

  ARGenerationOutputPast forward(const ARGenerationOutputPast& input, const ARGenerationArgs& args) override { return {}; }

 private:
  const Qwen3Config& cfg;
  Qwen3TextDFlashSHA llm;
  nn::Conv2D lm_head_;
  bool tie_word_embeddings_;
  bool argmax_output_ = false;
  bool packed_hidden_output_ = false;
  bool packed_hidden_no_view_ = false;
  bool packed_hidden_raw_ = false;
  bool packed_hidden_fp16_ = false;
  int32_t packed_hidden_tap_limit_ = static_cast<int32_t>(kDFlashTargetLayerIds.size());
  bool layer0_output_tap_ = false;
  bool layer0_fine_taps_ = false;
  bool no_lm_head_ = false;
  bool kv_uint16_cache_ = false;
  bool multi_layer_qk_taps_ = false;
  bool delta_journal_inputs_ = false;
};

}  // namespace mllm::models::qwen3::sha::dflash
