// Raw-fp16 DFlash full draft compiler.
//
// Fixed-shape draft graph:
//   noise[16,2560], target_hidden[128,12800], sin/cos[144,128],
//   sin_q/cos_q[16,128], mask[16,144], attn_scale[16,144]
//     -> fc -> hidden_norm -> 5 decoder layers -> norm -> lm_head
//     -> logits[16,151936]

#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <mllm/backends/qnn/QNNTypeMacros.hpp>
#include <mllm/backends/qnn/aot/QnnTargetMachineParser.hpp>
#include <mllm/backends/qnn/aot/QnnWrappersAPI.hpp>
#include <mllm/backends/qnn/aot/passes/AOTPipeline.hpp>
#include <mllm/compile/ir/Trace.hpp>
#include <mllm/compile/PassManager.hpp>
#include <mllm/core/aops/Conv2DOp.hpp>
#include <mllm/models/ARGeneration.hpp>
#include <mllm/mllm.hpp>
#include <mllm/backends/qnn/SegmentedAttentionLayers.hpp>

using mllm::Argparse;

namespace {

constexpr int kBlock = DFLASH_BLOCK;
constexpr int kContext = 128;
constexpr int kFullContext = kContext + kBlock;
constexpr int kCacheDelta = DFLASH_BLOCK;
constexpr int kCacheArLen = kCacheDelta + kBlock;
constexpr int kDefaultDraftCacheContext = 128;
constexpr int kLayers = 5;
#ifndef DFLASH_DRAFT_HIDDEN
#define DFLASH_DRAFT_HIDDEN 2560
#endif
#ifndef DFLASH_TARGET_HIDDEN
#define DFLASH_TARGET_HIDDEN (DFLASH_DRAFT_HIDDEN * 5)
#endif
#ifndef DFLASH_DRAFT_INTERMEDIATE
#define DFLASH_DRAFT_INTERMEDIATE 9728
#endif
#ifndef DFLASH_VOCAB
#define DFLASH_VOCAB 151936
#endif
#ifndef DFLASH_DRAFT_NUM_HEADS
#define DFLASH_DRAFT_NUM_HEADS 32
#endif
#ifndef DFLASH_DRAFT_NUM_KV_HEADS
#define DFLASH_DRAFT_NUM_KV_HEADS 8
#endif

constexpr int kHidden = DFLASH_DRAFT_HIDDEN;
constexpr int kTargetHidden = DFLASH_TARGET_HIDDEN;
constexpr int kIntermediate = DFLASH_DRAFT_INTERMEDIATE;
constexpr int kVocab = DFLASH_VOCAB;
constexpr int kNumHeads = DFLASH_DRAFT_NUM_HEADS;
constexpr int kNumKvHeads = DFLASH_DRAFT_NUM_KV_HEADS;
constexpr int kKvGroups = kNumHeads / kNumKvHeads;
constexpr int kHeadDim = 128;
constexpr float kRmsNormEps = 1e-6f;
constexpr bool kVerboseParams = false;
using vi32 = std::vector<int32_t>;
#define CONV2D_PROPERTY vi32{1, 1}, vi32{1, 1}, vi32{0, 0}, vi32{1, 1}, false, \
                        mllm::aops::Conv2DOpImplType::kQNN_RAW_FP16_NHWC
#define CONV2D_LPBQ_PROPERTY vi32{1, 1}, vi32{1, 1}, vi32{0, 0}, vi32{1, 1}, false, \
                             mllm::aops::Conv2DOpImplType::kQNN_LPBQ_w4a16o16_G16

bool hasParam(const mllm::ParameterFile::ptr_t& params, const std::string& name) {
  return params->dict().count(name) != 0;
}

std::string findParamName(const mllm::ParameterFile::ptr_t& params, const std::string& name) {
  if (hasParam(params, name)) { return name; }
  const auto model_name = "model." + name;
  if (hasParam(params, model_name)) { return model_name; }
  MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError, "Missing parameter: {}", name);
}

mllm::Tensor outputAdapter(mllm::Tensor x) {
  // Materialize graph-output boundaries without changing values. This mirrors
  // the int4 draft path's neg(neg()) output adapter that avoids fragile tail IO.
  return -(-x);
}

mllm::Tensor lmHeadQdq(mllm::nn::Module* module, mllm::Tensor x, const std::string& name) {
  if (x.dtype() != mllm::kUInt16PerTensorAsy) { x = x.to(mllm::kUInt16PerTensorAsy); }
  auto scale_name = module->getModuleName().empty()
                        ? name + ".fake_quant.scale"
                        : module->getModuleName() + "." + name + ".fake_quant.scale";
  auto zp_name = module->getModuleName().empty()
                     ? name + ".fake_quant.zero_point"
                     : module->getModuleName() + "." + name + ".fake_quant.zero_point";
  auto scale = module->getTopParameterFile()->pull(scale_name);
  auto zp = module->getTopParameterFile()->pull(zp_name);
  x.attach("scale", scale.impl(), true);
  x.attach("zero_point", zp.impl(), true);
  return x;
}

void pushOrReplace(const mllm::ParameterFile::ptr_t& params, const std::string& name, const mllm::Tensor& tensor) {
  if (hasParam(params, name)) { params->dict().erase(name); }
  params->push(name, tensor);
}

void pushDraftLmHeadRuntimeQdq(const mllm::ParameterFile::ptr_t& params) {
  constexpr float kLmHeadInputScale = 256.0f / 65535.f;
  constexpr int32_t kLmHeadInputZeroPoint = 32768;
  constexpr float kLmHeadOutputScale = 64.0f / 65535.f;
  constexpr int32_t kLmHeadOutputZeroPoint = 32768;

  pushOrReplace(params, "lm_head_input_qdq.fake_quant.scale", mllm::Tensor::constant(kLmHeadInputScale, mllm::kFloat32));
  pushOrReplace(params, "lm_head_input_qdq.fake_quant.zero_point", mllm::Tensor::constant(kLmHeadInputZeroPoint, mllm::kInt32));
  pushOrReplace(params, "lm_head_output_qdq.fake_quant.scale", mllm::Tensor::constant(kLmHeadOutputScale, mllm::kFloat32));
  pushOrReplace(params, "lm_head_output_qdq.fake_quant.zero_point", mllm::Tensor::constant(kLmHeadOutputZeroPoint, mllm::kInt32));
  pushOrReplace(params, "model.lm_head_input_qdq.fake_quant.scale", mllm::Tensor::constant(kLmHeadInputScale, mllm::kFloat32));
  pushOrReplace(params, "model.lm_head_input_qdq.fake_quant.zero_point", mllm::Tensor::constant(kLmHeadInputZeroPoint, mllm::kInt32));
  pushOrReplace(params, "model.lm_head_output_qdq.fake_quant.scale", mllm::Tensor::constant(kLmHeadOutputScale, mllm::kFloat32));
  pushOrReplace(params, "model.lm_head_output_qdq.fake_quant.zero_point", mllm::Tensor::constant(kLmHeadOutputZeroPoint, mllm::kInt32));
}

class DFlashDecoderLayerFp16 final : public mllm::nn::Module {
  mllm::nn::RMSNorm input_layernorm_;
  mllm::nn::RMSNorm post_attention_layernorm_;
  std::vector<mllm::nn::Conv2D> q_projs_;
  std::vector<mllm::nn::Conv2D> k_ctx_projs_;
  std::vector<mllm::nn::Conv2D> k_noise_projs_;
  std::vector<mllm::nn::Conv2D> v_ctx_projs_;
  std::vector<mllm::nn::Conv2D> v_noise_projs_;
  std::vector<mllm::nn::RMSNorm> q_norms_;
  std::vector<mllm::nn::RMSNorm> k_norms_;
  mllm::nn::Conv2D o_proj_;
  mllm::nn::Conv2D gate_proj_;
  mllm::nn::Conv2D up_proj_;
  mllm::nn::Conv2D down_proj_;

 public:
  DFlashDecoderLayerFp16() = default;

  explicit DFlashDecoderLayerFp16(const std::string& name) : mllm::nn::Module(name) {
    input_layernorm_ = reg<mllm::nn::RMSNorm>("input_layernorm", kRmsNormEps);
    post_attention_layernorm_ = reg<mllm::nn::RMSNorm>("post_attention_layernorm", kRmsNormEps);

    for (int h = 0; h < kNumHeads; ++h) {
      q_projs_.emplace_back(reg<mllm::nn::Conv2D>("self_attn.q_proj." + std::to_string(h), kHidden, kHeadDim, CONV2D_PROPERTY));
      q_norms_.emplace_back(reg<mllm::nn::RMSNorm>("self_attn.q_norm." + std::to_string(h), kRmsNormEps));
    }
    for (int h = 0; h < kNumKvHeads; ++h) {
      k_ctx_projs_.emplace_back(reg<mllm::nn::Conv2D>("self_attn.k_proj_ctx." + std::to_string(h), kHidden, kHeadDim, CONV2D_PROPERTY));
      k_noise_projs_.emplace_back(reg<mllm::nn::Conv2D>("self_attn.k_proj_noise." + std::to_string(h), kHidden, kHeadDim, CONV2D_PROPERTY));
      v_ctx_projs_.emplace_back(reg<mllm::nn::Conv2D>("self_attn.v_proj_ctx." + std::to_string(h), kHidden, kHeadDim, CONV2D_PROPERTY));
      v_noise_projs_.emplace_back(reg<mllm::nn::Conv2D>("self_attn.v_proj_noise." + std::to_string(h), kHidden, kHeadDim, CONV2D_PROPERTY));
      k_norms_.emplace_back(reg<mllm::nn::RMSNorm>("self_attn.k_norm." + std::to_string(h), kRmsNormEps));
    }
    o_proj_ = reg<mllm::nn::Conv2D>("self_attn.o_proj", kNumHeads * kHeadDim, kHidden, CONV2D_PROPERTY);
    gate_proj_ = reg<mllm::nn::Conv2D>("mlp.gate_proj", kHidden, kIntermediate, CONV2D_PROPERTY);
    up_proj_ = reg<mllm::nn::Conv2D>("mlp.up_proj", kHidden, kIntermediate, CONV2D_PROPERTY);
    down_proj_ = reg<mllm::nn::Conv2D>("mlp.down_proj", kIntermediate, kHidden, CONV2D_PROPERTY);
  }

  mllm::Tensor convProject(mllm::nn::Conv2D& proj, mllm::Tensor x, int in_dim, int out_dim) {
    return proj(x.view({1, 1, -1, in_dim}, true)).view({-1, out_dim}, true);
  }

  mllm::Tensor rotateHalf(mllm::Tensor x) {
    auto x1 = x.slice({mllm::kAll, {mllm::kAll, kHeadDim / 2}}, true);
    auto x2 = x.slice({mllm::kAll, {kHeadDim / 2, mllm::kAll}}, true);
    return mllm::nn::functional::concat({-x2, x1}, -1);
  }

  mllm::Tensor applyRope(mllm::Tensor x, mllm::Tensor cos, mllm::Tensor sin) {
    return x * cos + rotateHalf(x) * sin;
  }

  std::vector<mllm::Tensor> forward(const std::vector<mllm::Tensor>& inputs,
                                    const std::vector<mllm::AnyValue>&) override {
    auto noise = inputs[0];         // [16,2560]
    auto target = inputs[1];        // [128,2560], already fc+hidden_norm
    auto sin_full = inputs[2];      // [144,128]
    auto cos_full = inputs[3];      // [144,128]
    auto sin_q = inputs[4];         // [16,128]
    auto cos_q = inputs[5];         // [16,128]
    auto mask = inputs[6];          // [16,144]
    auto attn_scale = inputs[7];    // [16,144], filled with 1 / sqrt(head_dim)

    auto residual = noise;
    auto x = input_layernorm_(noise);

    std::vector<mllm::Tensor> keys;
    std::vector<mllm::Tensor> values;
    keys.reserve(kNumKvHeads);
    values.reserve(kNumKvHeads);
    for (int h = 0; h < kNumKvHeads; ++h) {
      auto k_ctx = convProject(k_ctx_projs_[h], target, kHidden, kHeadDim);
      auto k_noise = convProject(k_noise_projs_[h], x, kHidden, kHeadDim);
      auto v_ctx = convProject(v_ctx_projs_[h], target, kHidden, kHeadDim);
      auto v_noise = convProject(v_noise_projs_[h], x, kHidden, kHeadDim);
      auto k = mllm::nn::functional::concat({k_ctx, k_noise}, 0);
      k = k_norms_[h](k);
      k = applyRope(k, cos_full, sin_full);
      keys.push_back(k);
      values.push_back(mllm::nn::functional::concat({v_ctx, v_noise}, 0));
    }

    std::vector<mllm::Tensor> per_head;
    per_head.reserve(kNumHeads);
    for (int h = 0; h < kNumHeads; ++h) {
      auto q = convProject(q_projs_[h], x, kHidden, kHeadDim);
      q = q_norms_[h](q);
      q = applyRope(q, cos_q, sin_q);
      auto k_t = keys[h / kKvGroups].transpose(0, 1);
      auto attn = mllm::nn::functional::matmul(q, k_t);
      attn = attn * attn_scale;
      attn = attn + mask;
      attn = mllm::nn::functional::softmax(attn, -1);
      per_head.push_back(mllm::nn::functional::matmul(attn, values[h / kKvGroups]));
    }

    auto attn_concat = mllm::nn::functional::concat(per_head, -1);
    auto attn_out = convProject(o_proj_, attn_concat, kNumHeads * kHeadDim, kHidden);
    x = residual + attn_out;

    residual = x;
    x = post_attention_layernorm_(x);
    auto gate = convProject(gate_proj_, x, kHidden, kIntermediate);
    auto up = convProject(up_proj_, x, kHidden, kIntermediate);
    auto silu = gate * mllm::nn::functional::sigmoid(gate);
    auto down_input = silu * up;
    auto mlp_out = convProject(down_proj_, down_input, kIntermediate, kHidden);
    x = residual + mlp_out;
    return {x};
  }
};

class DFlashFullFp16Graph final : public mllm::nn::Module {
  mllm::nn::Conv2D fc_;
  mllm::nn::RMSNorm hidden_norm_;
  std::vector<DFlashDecoderLayerFp16> layers_;
  mllm::nn::RMSNorm norm_;
  mllm::nn::Conv2D lm_head_;
  std::vector<mllm::nn::Conv2D> lm_head_shards_;
  int layer_count_ = kLayers;
  bool with_lm_head_ = true;
  bool with_final_norm_ = true;
  bool debug_taps_ = false;
  bool logits_first_debug_taps_ = false;
  bool lm_head_lpbq_ = false;
  bool argmax_output_ = false;
  int lm_head_shard_size_ = 0;

 public:
  DFlashFullFp16Graph() = default;

  explicit DFlashFullFp16Graph(const std::string& name,
                               int layer_count,
                               bool with_lm_head,
                               bool with_final_norm,
                               bool debug_taps,
                               bool logits_first_debug_taps,
                               bool lm_head_lpbq,
                               bool argmax_output,
                               int lm_head_shard_size)
      : mllm::nn::Module(name),
        layer_count_(layer_count),
        with_lm_head_(with_lm_head),
        with_final_norm_(with_final_norm),
        debug_taps_(debug_taps),
        logits_first_debug_taps_(logits_first_debug_taps),
        lm_head_lpbq_(lm_head_lpbq),
        argmax_output_(argmax_output),
        lm_head_shard_size_(lm_head_shard_size) {
    fc_ = reg<mllm::nn::Conv2D>("fc", kTargetHidden, kHidden, CONV2D_PROPERTY);
    hidden_norm_ = reg<mllm::nn::RMSNorm>("hidden_norm", kRmsNormEps);
    for (int i = 0; i < layer_count_; ++i) {
      layers_.emplace_back(reg<DFlashDecoderLayerFp16>("layers." + std::to_string(i)));
    }
    if (with_final_norm_) { norm_ = reg<mllm::nn::RMSNorm>("norm", kRmsNormEps); }
    if (with_lm_head_) {
      if (lm_head_shard_size_ > 0) {
        int offset = 0;
        int shard = 0;
        while (offset < kVocab) {
          const int shard_out = std::min(lm_head_shard_size_, kVocab - offset);
          lm_head_shards_.emplace_back(reg<mllm::nn::Conv2D>("lm_head_shard." + std::to_string(shard),
                                                             kHidden, shard_out, CONV2D_PROPERTY));
          offset += shard_out;
          ++shard;
        }
      } else if (lm_head_lpbq_) {
        lm_head_ = reg<mllm::nn::Conv2D>("lm_head", kHidden, kVocab, CONV2D_LPBQ_PROPERTY);
      } else {
        lm_head_ = reg<mllm::nn::Conv2D>("lm_head", kHidden, kVocab, CONV2D_PROPERTY);
      }
    }
  }

  mllm::Tensor convProject(mllm::nn::Conv2D& proj, mllm::Tensor x, int in_dim, int out_dim) {
    return proj(x.view({1, 1, -1, in_dim}, true)).view({-1, out_dim}, true);
  }

  std::vector<mllm::Tensor> forward(const std::vector<mllm::Tensor>& inputs,
                                    const std::vector<mllm::AnyValue>&) override {
    auto noise = inputs[0];          // [16,2560]
    auto target_raw = inputs[1];     // [128,12800]
    auto sin_full = inputs[2];
    auto cos_full = inputs[3];
    auto sin_q = inputs[4];
    auto cos_q = inputs[5];
    auto mask = inputs[6];
    auto attn_scale = inputs[7];

    auto target_fc = convProject(fc_, target_raw, kTargetHidden, kHidden);
    auto target = hidden_norm_(target_fc);
    auto x = noise;
    std::vector<mllm::Tensor> taps;
    if (debug_taps_) {
      taps.reserve(5 + layer_count_ + 2);
      taps.push_back(outputAdapter(noise));
      taps.push_back(outputAdapter(target_raw));
      taps.push_back(outputAdapter(target_fc));
      taps.push_back(outputAdapter(target));
    }
    for (int i = 0; i < layer_count_; ++i) {
      x = layers_[i](x, target, sin_full, cos_full, sin_q, cos_q, mask, attn_scale)[0];
      if (debug_taps_) { taps.push_back(outputAdapter(x)); }
    }
    if (with_final_norm_) { x = norm_(x); }
    x = outputAdapter(x);
    if (debug_taps_) { taps.push_back(x); }
    if (with_lm_head_) {
      mllm::Tensor logits;
      if (lm_head_shard_size_ > 0) {
        std::vector<mllm::Tensor> shard_logits;
        shard_logits.reserve(lm_head_shards_.size());
        int offset = 0;
        for (auto& shard : lm_head_shards_) {
          const int shard_out = std::min(lm_head_shard_size_, kVocab - offset);
          shard_logits.push_back(convProject(shard, x, kHidden, shard_out));
          offset += shard_out;
        }
        logits = mllm::nn::functional::concat(shard_logits, -1);
      } else {
        auto logits_input = x.view({1, 1, -1, kHidden}, true);
        if (lm_head_lpbq_) {
          logits_input = lmHeadQdq(this, logits_input, "lm_head_input_qdq");
          if (debug_taps_) { taps.push_back(logits_input.view({-1, kHidden}, true)); }
        }
        logits = lm_head_(logits_input).view({-1, kVocab}, true);
        if (lm_head_lpbq_) { logits = lmHeadQdq(this, logits, "lm_head_output_qdq"); }
      }
      if (!lm_head_lpbq_) { logits = outputAdapter(logits); }
      if (argmax_output_) {
        // QNN TopK executes correctly on fp16 tensors in the tiny/topk probes.
        // On LPBQ lm_head logits the tensor is UFIX16; feeding that directly
        // can produce garbage indices on HTP, so dequantize before TopK.
        auto top1 = mllm::nn::functional::topk(logits.to(mllm::kFloat16), 1, -1, true, true);
        return {top1[1]};
      }
      if (debug_taps_) {
        if (logits_first_debug_taps_) {
          std::vector<mllm::Tensor> outputs;
          outputs.reserve(taps.size() + 1);
          outputs.push_back(logits);
          outputs.insert(outputs.end(), taps.begin(), taps.end());
          return outputs;
        }
        taps.push_back(logits);
        return taps;
      }
      return {logits};
    }
    if (debug_taps_) { return taps; }
    return {x};
  }
};

class DFlashFullFp16 final : public mllm::models::ARGeneration, public mllm::nn::Module {
 public:
  DFlashFullFp16(int layer_count,
                 bool with_lm_head,
                 bool with_final_norm,
                 bool debug_taps,
                 bool logits_first_debug_taps,
                 bool lm_head_lpbq,
                 bool argmax_output,
                 int lm_head_shard_size) {
    model_ = reg<DFlashFullFp16Graph>("model", layer_count, with_lm_head, with_final_norm,
                                      debug_taps, logits_first_debug_taps,
                                      lm_head_lpbq, argmax_output, lm_head_shard_size);
  }

  mllm::models::IROutput trace(const mllm::models::ARGenerationOutputPast& input,
                               const mllm::models::ARGenerationArgs&) override {
    auto noise = input.at("noise");
    auto target_hidden = input.at("target_hidden");
    auto sin_full = input.at("sin_full");
    auto cos_full = input.at("cos_full");
    auto sin_q = input.at("sin_q");
    auto cos_q = input.at("cos_q");
    auto mask = input.at("mask");
    auto attn_scale = input.at("attn_scale");
    mllm::ir::lowlevel::traceStart();
    auto outputs = model_(noise, target_hidden, sin_full, cos_full, sin_q, cos_q, mask, attn_scale);
    for (auto& output : outputs) { (void)output; }
    auto graph_ir = mllm::ir::lowlevel::traceStop();
    return {{"model", graph_ir}};
  }

  mllm::models::ARGenerationOutputPast forward(const mllm::models::ARGenerationOutputPast&,
                                               const mllm::models::ARGenerationArgs&) override {
    return {};
  }

 private:
  DFlashFullFp16Graph model_;
};

class DFlashCachedDecoderLayerFp16 final : public mllm::nn::Module {
  mllm::nn::RMSNorm input_layernorm_;
  mllm::nn::RMSNorm post_attention_layernorm_;
  std::vector<mllm::nn::Conv2D> q_projs_;
  std::vector<mllm::nn::Conv2D> k_ctx_projs_;
  std::vector<mllm::nn::Conv2D> k_noise_projs_;
  std::vector<mllm::nn::Conv2D> v_ctx_projs_;
  std::vector<mllm::nn::Conv2D> v_noise_projs_;
  std::vector<mllm::nn::RMSNorm> q_norms_;
  std::vector<mllm::nn::RMSNorm> k_norms_;
  mllm::nn::Conv2D o_proj_;
  mllm::nn::Conv2D gate_proj_;
  mllm::nn::Conv2D up_proj_;
  mllm::nn::Conv2D down_proj_;

 public:
  DFlashCachedDecoderLayerFp16() = default;

  explicit DFlashCachedDecoderLayerFp16(const std::string& name) : mllm::nn::Module(name) {
    input_layernorm_ = reg<mllm::nn::RMSNorm>("input_layernorm", kRmsNormEps);
    post_attention_layernorm_ = reg<mllm::nn::RMSNorm>("post_attention_layernorm", kRmsNormEps);
    for (int h = 0; h < kNumHeads; ++h) {
      q_projs_.emplace_back(reg<mllm::nn::Conv2D>("self_attn.q_proj." + std::to_string(h), kHidden, kHeadDim, CONV2D_PROPERTY));
      q_norms_.emplace_back(reg<mllm::nn::RMSNorm>("self_attn.q_norm." + std::to_string(h), kRmsNormEps));
    }
    for (int h = 0; h < kNumKvHeads; ++h) {
      k_ctx_projs_.emplace_back(reg<mllm::nn::Conv2D>("self_attn.k_proj_ctx." + std::to_string(h), kHidden, kHeadDim, CONV2D_PROPERTY));
      k_noise_projs_.emplace_back(reg<mllm::nn::Conv2D>("self_attn.k_proj_noise." + std::to_string(h), kHidden, kHeadDim, CONV2D_PROPERTY));
      v_ctx_projs_.emplace_back(reg<mllm::nn::Conv2D>("self_attn.v_proj_ctx." + std::to_string(h), kHidden, kHeadDim, CONV2D_PROPERTY));
      v_noise_projs_.emplace_back(reg<mllm::nn::Conv2D>("self_attn.v_proj_noise." + std::to_string(h), kHidden, kHeadDim, CONV2D_PROPERTY));
      k_norms_.emplace_back(reg<mllm::nn::RMSNorm>("self_attn.k_norm." + std::to_string(h), kRmsNormEps));
    }
    o_proj_ = reg<mllm::nn::Conv2D>("self_attn.o_proj", kNumHeads * kHeadDim, kHidden, CONV2D_PROPERTY);
    gate_proj_ = reg<mllm::nn::Conv2D>("mlp.gate_proj", kHidden, kIntermediate, CONV2D_PROPERTY);
    up_proj_ = reg<mllm::nn::Conv2D>("mlp.up_proj", kHidden, kIntermediate, CONV2D_PROPERTY);
    down_proj_ = reg<mllm::nn::Conv2D>("mlp.down_proj", kIntermediate, kHidden, CONV2D_PROPERTY);
  }

  mllm::Tensor convProject(mllm::nn::Conv2D& proj, mllm::Tensor x, int in_dim, int out_dim) {
    return proj(x.view({1, 1, -1, in_dim}, true)).view({-1, out_dim}, true);
  }

  mllm::Tensor rotateHalf(mllm::Tensor x) {
    auto x1 = x.slice({mllm::kAll, {mllm::kAll, kHeadDim / 2}}, true);
    auto x2 = x.slice({mllm::kAll, {kHeadDim / 2, mllm::kAll}}, true);
    return mllm::nn::functional::concat({-x2, x1}, -1);
  }

  mllm::Tensor applyRope(mllm::Tensor x, mllm::Tensor cos, mllm::Tensor sin) {
    return x * cos + rotateHalf(x) * sin;
  }

  std::vector<mllm::Tensor> forward(const std::vector<mllm::Tensor>& inputs,
                                    const std::vector<mllm::AnyValue>&) override {
    auto noise = inputs[0];       // [16,H]
    auto target = inputs[1];      // [16,H], accepted target-hidden delta after fc+norm
    auto sin_cur = inputs[2];     // [32,128], target_delta then noise positions
    auto cos_cur = inputs[3];     // [32,128]
    auto sin_q = inputs[4];       // [16,128], noise positions
    auto cos_q = inputs[5];       // [16,128]
    auto mask = inputs[6];        // [16,cache+32]
    auto attn_scale = inputs[7];  // [16,cache+32]
    const int cache_context = static_cast<int>(inputs[8].shape()[0]);

    auto residual = noise;
    auto x = input_layernorm_(noise);

    std::vector<mllm::Tensor> full_keys;
    std::vector<mllm::Tensor> full_values;
    std::vector<mllm::Tensor> present_keys;
    std::vector<mllm::Tensor> present_values;
    full_keys.reserve(kNumKvHeads);
    full_values.reserve(kNumKvHeads);
    present_keys.reserve(kNumKvHeads);
    present_values.reserve(kNumKvHeads);

    for (int h = 0; h < kNumKvHeads; ++h) {
      auto past_k = inputs[8 + h];
      auto past_v = inputs[8 + kNumKvHeads + h];
      auto k_ctx = convProject(k_ctx_projs_[h], target, kHidden, kHeadDim);
      auto k_noise = convProject(k_noise_projs_[h], x, kHidden, kHeadDim);
      auto v_ctx = convProject(v_ctx_projs_[h], target, kHidden, kHeadDim);
      auto v_noise = convProject(v_noise_projs_[h], x, kHidden, kHeadDim);
      auto k_cur = mllm::nn::functional::concat({k_ctx, k_noise}, 0);
      k_cur = k_norms_[h](k_cur);
      k_cur = applyRope(k_cur, cos_cur, sin_cur);
      auto v_cur = mllm::nn::functional::concat({v_ctx, v_noise}, 0);
      present_keys.push_back(outputAdapter(k_cur));
      present_values.push_back(outputAdapter(v_cur));
      full_keys.push_back(mllm::nn::functional::concat({past_k, k_cur}, 0).view({cache_context + kCacheArLen, kHeadDim}, true));
      full_values.push_back(mllm::nn::functional::concat({past_v, v_cur}, 0).view({cache_context + kCacheArLen, kHeadDim}, true));
    }

    std::vector<mllm::Tensor> per_head;
    per_head.reserve(kNumHeads);
    for (int h = 0; h < kNumHeads; ++h) {
      auto q = convProject(q_projs_[h], x, kHidden, kHeadDim);
      q = q_norms_[h](q);
      q = applyRope(q, cos_q, sin_q);
      auto k_t = full_keys[h / kKvGroups].transpose(0, 1);
      auto attn = mllm::nn::functional::matmul(q, k_t);
      attn = attn * attn_scale;
      attn = attn + mask;
      attn = mllm::nn::functional::softmax(attn, -1);
      per_head.push_back(mllm::nn::functional::matmul(attn, full_values[h / kKvGroups]));
    }

    auto attn_concat = mllm::nn::functional::concat(per_head, -1);
    auto attn_out = convProject(o_proj_, attn_concat, kNumHeads * kHeadDim, kHidden);
    x = residual + attn_out;

    residual = x;
    x = post_attention_layernorm_(x);
    auto gate = convProject(gate_proj_, x, kHidden, kIntermediate);
    auto up = convProject(up_proj_, x, kHidden, kIntermediate);
    auto silu = gate * mllm::nn::functional::sigmoid(gate);
    auto down_input = silu * up;
    auto mlp_out = convProject(down_proj_, down_input, kIntermediate, kHidden);
    x = residual + mlp_out;

    std::vector<mllm::Tensor> outputs;
    outputs.reserve(1 + present_keys.size() + present_values.size());
    outputs.push_back(x);
    outputs.insert(outputs.end(), present_keys.begin(), present_keys.end());
    outputs.insert(outputs.end(), present_values.begin(), present_values.end());
    return outputs;
  }
};

class DFlashCachedFp16Graph final : public mllm::nn::Module {
  mllm::nn::Conv2D fc_;
  mllm::nn::RMSNorm hidden_norm_;
  std::vector<DFlashCachedDecoderLayerFp16> layers_;
  mllm::nn::RMSNorm norm_;
  mllm::nn::Conv2D lm_head_;
  int layer_count_ = kLayers;
  bool with_lm_head_ = true;
  int graph_topk_ = 0;

 public:
  DFlashCachedFp16Graph() = default;
  explicit DFlashCachedFp16Graph(const std::string& name, int layer_count, bool with_lm_head, int graph_topk = 0)
      : mllm::nn::Module(name), layer_count_(layer_count), with_lm_head_(with_lm_head), graph_topk_(graph_topk) {
    fc_ = reg<mllm::nn::Conv2D>("fc", kTargetHidden, kHidden, CONV2D_PROPERTY);
    hidden_norm_ = reg<mllm::nn::RMSNorm>("hidden_norm", kRmsNormEps);
    for (int i = 0; i < layer_count_; ++i) {
      layers_.emplace_back(reg<DFlashCachedDecoderLayerFp16>("layers." + std::to_string(i)));
    }
    norm_ = reg<mllm::nn::RMSNorm>("norm", kRmsNormEps);
    if (with_lm_head_) {
      lm_head_ = reg<mllm::nn::Conv2D>("lm_head", kHidden, kVocab, CONV2D_LPBQ_PROPERTY);
    }
  }

  mllm::Tensor convProject(mllm::nn::Conv2D& proj, mllm::Tensor x, int in_dim, int out_dim) {
    return proj(x.view({1, 1, -1, in_dim}, true)).view({-1, out_dim}, true);
  }

  std::vector<mllm::Tensor> forward(const std::vector<mllm::Tensor>& inputs,
                                    const std::vector<mllm::AnyValue>&) override {
    auto noise = inputs[0];
    auto target_delta_raw = inputs[1];
    auto sin_cur = inputs[2];
    auto cos_cur = inputs[3];
    auto sin_q = inputs[4];
    auto cos_q = inputs[5];
    auto mask = inputs[6];
    auto attn_scale = inputs[7];

    auto target_fc = convProject(fc_, target_delta_raw, kTargetHidden, kHidden);
    auto target_delta = hidden_norm_(target_fc);
    auto x = noise;
    std::vector<mllm::Tensor> all_present;
    all_present.reserve(layer_count_ * kNumKvHeads * 2);
    int kv_base = 8;
    for (int layer = 0; layer < layer_count_; ++layer) {
      std::vector<mllm::Tensor> layer_inputs;
      layer_inputs.reserve(8 + kNumKvHeads * 2);
      layer_inputs = {x, target_delta, sin_cur, cos_cur, sin_q, cos_q, mask, attn_scale};
      for (int h = 0; h < kNumKvHeads; ++h) { layer_inputs.push_back(inputs[kv_base + layer * kNumKvHeads * 2 + h]); }
      for (int h = 0; h < kNumKvHeads; ++h) { layer_inputs.push_back(inputs[kv_base + layer * kNumKvHeads * 2 + kNumKvHeads + h]); }
      auto layer_outputs = layers_[layer](layer_inputs);
      x = layer_outputs[0];
      for (int i = 1; i < static_cast<int>(layer_outputs.size()); ++i) {
        all_present.push_back(layer_outputs[i]);
      }
    }
    x = outputAdapter(norm_(x));
    mllm::Tensor output0 = x;
    if (with_lm_head_) {
      auto logits_input = lmHeadQdq(this, x.view({1, 1, -1, kHidden}, true), "lm_head_input_qdq");
      output0 = lm_head_(logits_input).view({-1, kVocab}, true);
      output0 = lmHeadQdq(this, output0, "lm_head_output_qdq");
      if (graph_topk_ > 0) {
        // Keep the deploy output compact, but run TopK on fp16 values rather
        // than the UFIX16 LPBQ output encoding.
        auto topk = mllm::nn::functional::topk(output0.to(mllm::kFloat16), graph_topk_, -1, true, true);
        output0 = topk[1];
      }
    }
    std::vector<mllm::Tensor> outputs;
    outputs.reserve(1 + all_present.size());
    outputs.push_back(output0);
    outputs.insert(outputs.end(), all_present.begin(), all_present.end());
    return outputs;
  }
};

class DFlashCachedFp16 final : public mllm::models::ARGeneration, public mllm::nn::Module {
 public:
  DFlashCachedFp16(int layer_count, bool with_lm_head, int graph_topk = 0) {
    model_ = reg<DFlashCachedFp16Graph>("model", layer_count, with_lm_head, graph_topk);
  }

  mllm::models::IROutput trace(const mllm::models::ARGenerationOutputPast& input,
                               const mllm::models::ARGenerationArgs&) override {
    std::vector<mllm::Tensor> ordered;
    ordered.reserve(input.size());
    ordered.push_back(input.at("noise"));
    ordered.push_back(input.at("target_delta"));
    ordered.push_back(input.at("sin_cur"));
    ordered.push_back(input.at("cos_cur"));
    ordered.push_back(input.at("sin_q"));
    ordered.push_back(input.at("cos_q"));
    ordered.push_back(input.at("mask"));
    ordered.push_back(input.at("attn_scale"));
    for (int layer = 0; layer < kLayers; ++layer) {
      for (int h = 0; h < kNumKvHeads; ++h) {
        ordered.push_back(input.at("past_key_" + std::to_string(layer) + "_" + std::to_string(h)));
      }
      for (int h = 0; h < kNumKvHeads; ++h) {
        ordered.push_back(input.at("past_value_" + std::to_string(layer) + "_" + std::to_string(h)));
      }
    }
    mllm::ir::lowlevel::traceStart();
    auto outputs = model_(ordered);
    for (auto& output : outputs) { (void)output; }
    auto graph_ir = mllm::ir::lowlevel::traceStop();
    return {{"model", graph_ir}};
  }

  mllm::models::ARGenerationOutputPast forward(const mllm::models::ARGenerationOutputPast&,
                                               const mllm::models::ARGenerationArgs&) override {
    return {};
  }

 private:
  DFlashCachedFp16Graph model_;
};

mllm::Tensor asFp16Param(mllm::Tensor tensor, const std::string& name) {
  if (tensor.dtype() == mllm::kFloat32) {
    auto converted = mllm::Tensor::empty(tensor.shape(), mllm::kFloat16, mllm::kCPU).alloc();
    const auto* src = tensor.ptr<float>();
    auto* dst = converted.ptr<mllm::mllm_fp16_t>();
    for (int64_t i = 0; i < tensor.numel(); ++i) {
      dst[i] = static_cast<mllm::mllm_fp16_t>(src[i]);
    }
    tensor = converted;
  } else if (tensor.dtype() != mllm::kFloat16) {
    tensor = tensor.to(mllm::kFloat16);
  }
  tensor.setName(name);
  tensor.setMemType(mllm::kParamsNormal);
  return tensor;
}

void pushTensorParam(const mllm::ParameterFile::ptr_t& dst, mllm::Tensor tensor, const std::string& dst_name) {
  dst->push("model." + dst_name, asFp16Param(tensor, "model." + dst_name));
}

mllm::Tensor linearToConvHwio(mllm::Tensor tensor) {
  if (tensor.rank() == 2) {
    // Linear weights are [out, in]. QNN LLM Conv2D weights are [1, 1, in, out].
    return tensor.transpose(0, 1).contiguous().view({1, 1, tensor.size(1), tensor.size(0)});
  }
  if (tensor.rank() == 4) {
    return tensor;
  }
  MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError, "Unsupported projection weight rank: {}", tensor.rank());
}

mllm::Tensor loadFp16EmbeddingAsLmHead(const std::string& path) {
  const int64_t elems = static_cast<int64_t>(kVocab) * kHidden;
  const int64_t bytes = elems * static_cast<int64_t>(sizeof(mllm::mllm_fp16_t));

  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError, "Failed to open fp16 embedding/lm_head file: {}", path);
  }
  const auto file_size = static_cast<int64_t>(in.tellg());
  if (file_size != bytes) {
    MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError,
                    "Unexpected fp16 embedding/lm_head file size: {} bytes, expected {} bytes for [{} x {}]",
                    file_size, bytes, kVocab, kHidden);
  }
  in.seekg(0, std::ios::beg);

  auto tensor = mllm::Tensor::empty({kVocab, kHidden}, mllm::kFloat16).alloc();
  in.read(reinterpret_cast<char*>(tensor.ptr<mllm::mllm_fp16_t>()), static_cast<std::streamsize>(bytes));
  if (!in) {
    MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError, "Failed to read fp16 embedding/lm_head file: {}", path);
  }
  tensor = linearToConvHwio(tensor);
  tensor.setName("model.lm_head.weight");
  tensor.setMemType(mllm::kParamsNormal);
  mllm::print("[dflash-full-fp16] lm_head source=fp16_embedding_bin path=", path,
              " shape=", tensor.shape(), " dtype=", tensor.dtype());
  return tensor;
}

void pushLmHeadShardParams(const mllm::ParameterFile::ptr_t& dst,
                           mllm::Tensor lm_head_hwio,
                           int shard_size) {
  if (shard_size <= 0) {
    pushTensorParam(dst, lm_head_hwio.contiguous(), "lm_head.weight");
    return;
  }
  int offset = 0;
  int shard = 0;
  while (offset < kVocab) {
    const int shard_out = std::min(shard_size, kVocab - offset);
    auto slice = lm_head_hwio.slice({mllm::kAll, mllm::kAll, mllm::kAll, {offset, offset + shard_out}}, false);
    const auto name = "lm_head_shard." + std::to_string(shard) + ".weight";
    pushTensorParam(dst, slice.contiguous(), name);
    offset += shard_out;
    ++shard;
  }
  mllm::print("[dflash-full-fp16] lm_head sharded shard_size=", shard_size, " shards=", shard);
}

void pushParam(const mllm::ParameterFile::ptr_t& dst,
               const mllm::ParameterFile::ptr_t& src,
               const std::string& src_name,
               const std::string& dst_name) {
  auto actual_src = findParamName(src, src_name);
  auto tensor = src->pull(actual_src);
  if constexpr (kVerboseParams) {
    mllm::print("[dflash-full-fp16] param ", actual_src, " -> ", dst_name, " shape=", tensor.shape(), " dtype=", tensor.dtype());
  }
  pushTensorParam(dst, tensor, dst_name);
}

void pushRawParam(const mllm::ParameterFile::ptr_t& dst,
                  const mllm::ParameterFile::ptr_t& src,
                  const std::string& src_name,
                  const std::string& dst_name) {
  auto actual_src = findParamName(src, src_name);
  auto tensor = src->dict().at(actual_src);
  tensor = tensor.contiguous().setMemType(mllm::kParamsNormal).setName("model." + dst_name);
  if constexpr (kVerboseParams) {
    mllm::print("[dflash-full-fp16] raw param ", actual_src, " -> ", dst_name, " shape=", tensor.shape(), " dtype=", tensor.dtype());
  }
  dst->push("model." + dst_name, tensor);
}

void aliasRawParam(const mllm::ParameterFile::ptr_t& dst,
                   const mllm::ParameterFile::ptr_t& src,
                   const std::string& src_name,
                   const std::string& dst_name) {
  const auto actual_src = findParamName(src, src_name);
  const auto actual_dst = "model." + dst_name;
  if (hasParam(dst, actual_dst)) { dst->dict().erase(actual_dst); }
  auto tensor = src->pull(actual_src).clone();
  tensor.setMemType(mllm::kParamsNormal);
  if (tensor.name() != actual_dst) {
    tensor.setName(actual_dst);
  }
  dst->dict().emplace(actual_dst, tensor);
  if constexpr (kVerboseParams) {
    mllm::print("[dflash-full-fp16] alias raw param ", actual_src, " -> ", actual_dst);
  }
}

void pushConvParam(const mllm::ParameterFile::ptr_t& dst,
                   const mllm::ParameterFile::ptr_t& src,
                   const std::string& src_name,
                   const std::string& dst_name) {
  auto actual_src = findParamName(src, src_name);
  auto tensor = linearToConvHwio(src->pull(actual_src));
  if constexpr (kVerboseParams) {
    mllm::print("[dflash-full-fp16] conv param ", actual_src, " -> ", dst_name, " shape=", tensor.shape(), " dtype=", tensor.dtype());
  }
  pushTensorParam(dst, tensor.contiguous(), dst_name);
}

void divideWeightInPlace(mllm::Tensor& tensor, float scale) {
  if (scale == 1.0f) { return; }
  if (tensor.dtype() == mllm::kFloat32) {
    auto* data = tensor.ptr<float>();
    for (int64_t i = 0; i < tensor.numel(); ++i) { data[i] /= scale; }
    return;
  }
  if (tensor.dtype() == mllm::kFloat16) {
    auto* data = tensor.ptr<mllm::mllm_fp16_t>();
    for (int64_t i = 0; i < tensor.numel(); ++i) {
      data[i] = static_cast<mllm::mllm_fp16_t>(static_cast<float>(data[i]) / scale);
    }
    return;
  }
  MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError, "Unsupported conv weight dtype for scaling: {}", tensor.dtype());
}

void pushScaledConvParam(const mllm::ParameterFile::ptr_t& dst,
                         const mllm::ParameterFile::ptr_t& src,
                         const std::string& src_name,
                         const std::string& dst_name,
                         float scale) {
  auto actual_src = findParamName(src, src_name);
  auto tensor = linearToConvHwio(src->pull(actual_src)).contiguous();
  divideWeightInPlace(tensor, scale);
  if constexpr (kVerboseParams) {
    mllm::print("[dflash-full-fp16] scaled conv param ", actual_src, " -> ", dst_name,
                " scale=", scale, " shape=", tensor.shape(), " dtype=", tensor.dtype());
  }
  pushTensorParam(dst, tensor, dst_name);
}

void pushLmHeadParam(const mllm::ParameterFile::ptr_t& dst,
                     const mllm::ParameterFile::ptr_t& draft_src,
                     const std::string& lm_head_model_path,
                     const std::string& lm_head_embedding_fp16_path,
                     bool lm_head_lpbq,
                     int lm_head_shard_size) {
  if (lm_head_lpbq) {
    mllm::ParameterFile::ptr_t lm_src = draft_src;
    if (!lm_head_model_path.empty()) { lm_src = mllm::load(lm_head_model_path, mllm::ModelFileVersion::kV2); }
    mllm::print("[dflash-full-fp16] lm_head source=LPBQ model=",
                lm_head_model_path.empty() ? "<draft>" : lm_head_model_path);
    // LPBQ tensors are already in QNN's packed parameter format. Keep them
    // byte-for-byte as the original int4 draft compiler does; converting or
    // materializing them as contiguous normal tensors can corrupt the package.
    aliasRawParam(dst, lm_src, "model.lm_head.weight", "lm_head.weight");
    aliasRawParam(dst, lm_src, "model.lm_head.scale1", "lm_head.scale1");
    aliasRawParam(dst, lm_src, "model.lm_head.scale2", "lm_head.scale2");
    return;
  }

  if (!lm_head_embedding_fp16_path.empty()) {
    auto weight = loadFp16EmbeddingAsLmHead(lm_head_embedding_fp16_path);
    pushLmHeadShardParams(dst, weight, lm_head_shard_size);
    return;
  }

  std::vector<std::pair<mllm::ParameterFile::ptr_t, std::string>> candidates;
  candidates.emplace_back(draft_src, "lm_head.weight");
  candidates.emplace_back(draft_src, "model.lm_head.weight");
  candidates.emplace_back(draft_src, "model.embed_tokens.weight");

  mllm::ParameterFile::ptr_t lm_src = nullptr;
  if (!lm_head_model_path.empty()) {
    lm_src = mllm::load(lm_head_model_path, mllm::ModelFileVersion::kV2);
    candidates.emplace_back(lm_src, "lm_head.weight");
    candidates.emplace_back(lm_src, "model.lm_head.weight");
    candidates.emplace_back(lm_src, "model.embed_tokens.weight");
  }

  for (auto& [src, name] : candidates) {
    if (src != nullptr && hasParam(src, name)) {
      auto tensor = src->pull(name);
      tensor = linearToConvHwio(tensor);
      mllm::print("[dflash-full-fp16] lm_head source=", name, " model=", lm_head_model_path.empty() ? "<draft>" : lm_head_model_path,
                  " shape=", tensor.shape(), " dtype=", tensor.dtype());
      pushLmHeadShardParams(dst, tensor, lm_head_shard_size);
      return;
    }
  }

  MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError,
                  "Missing lm_head weight. Provide --lm_head_model containing lm_head.weight, model.lm_head.weight, "
                  "or model.embed_tokens.weight");
}

void pushSlicedLinear(const mllm::ParameterFile::ptr_t& dst,
                      const mllm::ParameterFile::ptr_t& src,
                      const std::string& src_name,
                      const std::string& dst_prefix,
                      int count) {
  auto actual_src = findParamName(src, src_name);
  auto weight = linearToConvHwio(src->pull(actual_src));
  if constexpr (kVerboseParams) {
    mllm::print("[dflash-full-fp16] slicing ", actual_src, " -> ", dst_prefix, " shape=", weight.shape(), " dtype=", weight.dtype());
  }
  for (int h = 0; h < count; ++h) {
    auto slice = weight.slice({mllm::kAll, mllm::kAll, mllm::kAll, {h * kHeadDim, (h + 1) * kHeadDim}}, false);
    auto name = dst_prefix + "." + std::to_string(h) + ".weight";
    dst->push("model." + name, asFp16Param(slice.contiguous(), "model." + name));
  }
}

void pushRepeatedSlicedLinear(const mllm::ParameterFile::ptr_t& dst,
                              const mllm::ParameterFile::ptr_t& src,
                              const std::string& src_name,
                              const std::string& dst_prefix_a,
                              const std::string& dst_prefix_b,
                              int count) {
  auto actual_src = findParamName(src, src_name);
  auto weight = linearToConvHwio(src->pull(actual_src));
  if constexpr (kVerboseParams) {
    mllm::print("[dflash-full-fp16] slicing shared ", actual_src, " shape=", weight.shape(), " dtype=", weight.dtype());
  }
  for (int h = 0; h < count; ++h) {
    auto slice = weight.slice({mllm::kAll, mllm::kAll, mllm::kAll, {h * kHeadDim, (h + 1) * kHeadDim}}, false);
    auto name_a = dst_prefix_a + "." + std::to_string(h) + ".weight";
    auto name_b = dst_prefix_b + "." + std::to_string(h) + ".weight";
    dst->push("model." + name_a, asFp16Param(slice.contiguous(), "model." + name_a));
    dst->push("model." + name_b, asFp16Param(slice.contiguous(), "model." + name_b));
  }
}

void pushLayerParams(const mllm::ParameterFile::ptr_t& dst,
                     const mllm::ParameterFile::ptr_t& src,
                     int layer) {
  const auto src_prefix = "layers." + std::to_string(layer);
  const auto dst_prefix = "layers." + std::to_string(layer);
  mllm::print("[dflash-full-fp16] loading layer ", layer);
  pushParam(dst, src, src_prefix + ".input_layernorm.weight", dst_prefix + ".input_layernorm.weight");
  pushParam(dst, src, src_prefix + ".post_attention_layernorm.weight", dst_prefix + ".post_attention_layernorm.weight");
  pushSlicedLinear(dst, src, src_prefix + ".self_attn.q_proj.weight", dst_prefix + ".self_attn.q_proj", kNumHeads);
  pushRepeatedSlicedLinear(dst, src, src_prefix + ".self_attn.k_proj.weight",
                           dst_prefix + ".self_attn.k_proj_ctx",
                           dst_prefix + ".self_attn.k_proj_noise",
                           kNumKvHeads);
  pushRepeatedSlicedLinear(dst, src, src_prefix + ".self_attn.v_proj.weight",
                           dst_prefix + ".self_attn.v_proj_ctx",
                           dst_prefix + ".self_attn.v_proj_noise",
                           kNumKvHeads);
  for (int h = 0; h < kNumHeads; ++h) {
    pushParam(dst, src, src_prefix + ".self_attn.q_norm.weight",
              dst_prefix + ".self_attn.q_norm." + std::to_string(h) + ".weight");
  }
  for (int h = 0; h < kNumKvHeads; ++h) {
    pushParam(dst, src, src_prefix + ".self_attn.k_norm.weight",
              dst_prefix + ".self_attn.k_norm." + std::to_string(h) + ".weight");
  }
  pushConvParam(dst, src, src_prefix + ".self_attn.o_proj.weight", dst_prefix + ".self_attn.o_proj.weight");
  pushConvParam(dst, src, src_prefix + ".mlp.gate_proj.weight", dst_prefix + ".mlp.gate_proj.weight");
  pushConvParam(dst, src, src_prefix + ".mlp.up_proj.weight", dst_prefix + ".mlp.up_proj.weight");
  pushConvParam(dst, src, src_prefix + ".mlp.down_proj.weight", dst_prefix + ".mlp.down_proj.weight");
}

mllm::ParameterFile::ptr_t buildParams(const std::string& model_path,
                                       const std::string& lm_head_model_path,
                                       const std::string& lm_head_embedding_fp16_path,
                                       int layer_count,
                                       bool with_lm_head,
                                       bool with_final_norm,
                                       float fc_input_scale,
                                       bool lm_head_lpbq,
                                       int lm_head_shard_size) {
  std::cerr << "[dflash-full-fp16][stage] load source params: " << model_path << std::endl;
  auto src = mllm::load(model_path, mllm::ModelFileVersion::kV2);
  std::cerr << "[dflash-full-fp16][stage] create output params" << std::endl;
  auto params = mllm::ParameterFile::create(mllm::ModelFileVersion::kV2);

  // The target-hidden projection can overflow fp16 on some rows before RMSNorm.
  // Scaling only fc.weight is value-preserving for the following RMSNorm while
  // giving the raw fp16 Conv2D path enough headroom.
  std::cerr << "[dflash-full-fp16][stage] push fc" << std::endl;
  pushScaledConvParam(params, src, "fc.weight", "fc.weight", fc_input_scale);
  std::cerr << "[dflash-full-fp16][stage] push hidden_norm" << std::endl;
  pushParam(params, src, "hidden_norm.weight", "hidden_norm.weight");
  for (int layer = 0; layer < layer_count; ++layer) {
    std::cerr << "[dflash-full-fp16][stage] push layer " << layer << std::endl;
    pushLayerParams(params, src, layer);
  }
  if (with_final_norm) {
    std::cerr << "[dflash-full-fp16][stage] push final norm" << std::endl;
    pushParam(params, src, "norm.weight", "norm.weight");
  }
  if (with_lm_head) {
    std::cerr << "[dflash-full-fp16][stage] push lm_head" << std::endl;
    pushLmHeadParam(params, src, lm_head_model_path, lm_head_embedding_fp16_path,
                    lm_head_lpbq, lm_head_shard_size);
    if (lm_head_lpbq) { pushDraftLmHeadRuntimeQdq(params); }
  }
  std::cerr << "[dflash-full-fp16][stage] build params done" << std::endl;
  return params;
}

std::unordered_map<std::string, mllm::Tensor> buildTraceInputs() {
  std::unordered_map<std::string, mllm::Tensor> inputs;
  inputs["noise"] = mllm::Tensor::zeros({kBlock, kHidden}, mllm::kFloat16);
  inputs["target_hidden"] = mllm::Tensor::zeros({kContext, kTargetHidden}, mllm::kFloat16);
  inputs["sin_full"] = mllm::Tensor::zeros({kFullContext, kHeadDim}, mllm::kFloat16);
  inputs["cos_full"] = mllm::Tensor::zeros({kFullContext, kHeadDim}, mllm::kFloat16);
  inputs["sin_q"] = mllm::Tensor::zeros({kBlock, kHeadDim}, mllm::kFloat16);
  inputs["cos_q"] = mllm::Tensor::zeros({kBlock, kHeadDim}, mllm::kFloat16);
  inputs["mask"] = mllm::Tensor::zeros({kBlock, kFullContext}, mllm::kFloat16);
  inputs["attn_scale"] = mllm::Tensor::zeros({kBlock, kFullContext}, mllm::kFloat16);
  return inputs;
}

std::unordered_map<std::string, mllm::Tensor> buildCacheTraceInputs(int cache_context) {
  std::unordered_map<std::string, mllm::Tensor> inputs;
  inputs["noise"] = mllm::Tensor::zeros({kBlock, kHidden}, mllm::kFloat16);
  inputs["target_delta"] = mllm::Tensor::zeros({kCacheDelta, kTargetHidden}, mllm::kFloat16);
  inputs["sin_cur"] = mllm::Tensor::zeros({kCacheArLen, kHeadDim}, mllm::kFloat16);
  inputs["cos_cur"] = mllm::Tensor::zeros({kCacheArLen, kHeadDim}, mllm::kFloat16);
  inputs["sin_q"] = mllm::Tensor::zeros({kBlock, kHeadDim}, mllm::kFloat16);
  inputs["cos_q"] = mllm::Tensor::zeros({kBlock, kHeadDim}, mllm::kFloat16);
  inputs["mask"] = mllm::Tensor::zeros({kBlock, cache_context + kCacheArLen}, mllm::kFloat16);
  inputs["attn_scale"] = mllm::Tensor::zeros({kBlock, cache_context + kCacheArLen}, mllm::kFloat16);
  for (int layer = 0; layer < kLayers; ++layer) {
    for (int h = 0; h < kNumKvHeads; ++h) {
      inputs["past_key_" + std::to_string(layer) + "_" + std::to_string(h)] =
          mllm::Tensor::zeros({cache_context, kHeadDim}, mllm::kFloat16);
    }
    for (int h = 0; h < kNumKvHeads; ++h) {
      inputs["past_value_" + std::to_string(layer) + "_" + std::to_string(h)] =
          mllm::Tensor::zeros({cache_context, kHeadDim}, mllm::kFloat16);
    }
  }
  return inputs;
}

bool startsWith(const std::string& value, const std::string& prefix) {
  return value.rfind(prefix, 0) == 0;
}

void auditParams(const mllm::ParameterFile::ptr_t& params) {
  struct Bucket {
    std::string name;
    size_t count = 0;
    size_t bytes = 0;
  };

  std::vector<Bucket> buckets = {
      {"model.fc", 0, 0},
      {"model.hidden_norm", 0, 0},
      {"model.layers", 0, 0},
      {"model.norm", 0, 0},
      {"model.lm_head", 0, 0},
      {"other", 0, 0},
  };

  size_t total_count = 0;
  size_t total_bytes = 0;
  for (const auto& [name, tensor] : params->dict()) {
    const auto bytes = tensor.bytes();
    total_count += 1;
    total_bytes += bytes;
    bool matched = false;
    for (size_t i = 0; i + 1 < buckets.size(); ++i) {
      if (startsWith(name, buckets[i].name)) {
        buckets[i].count += 1;
        buckets[i].bytes += bytes;
        matched = true;
        break;
      }
    }
    if (!matched) {
      buckets.back().count += 1;
      buckets.back().bytes += bytes;
    }
  }

  mllm::print("[dflash-full-fp16][audit] total_params=", total_count,
              " total_bytes=", total_bytes,
              " total_mib=", static_cast<double>(total_bytes) / (1024.0 * 1024.0));
  for (const auto& bucket : buckets) {
    mllm::print("[dflash-full-fp16][audit] bucket=", bucket.name,
                " count=", bucket.count,
                " bytes=", bucket.bytes,
                " mib=", static_cast<double>(bucket.bytes) / (1024.0 * 1024.0));
  }

  const std::vector<std::string> critical = {
      "model.fc.weight",
      "model.hidden_norm.weight",
      "model.layers.0.self_attn.q_proj.0.weight",
      "model.layers.0.self_attn.k_proj_ctx.0.weight",
      "model.layers.0.self_attn.v_proj_noise.0.weight",
      "model.layers.0.self_attn.o_proj.weight",
      "model.layers.0.mlp.gate_proj.weight",
      "model.layers.0.mlp.up_proj.weight",
      "model.layers.0.mlp.down_proj.weight",
      "model.layers.4.self_attn.q_proj.31.weight",
      "model.layers.4.mlp.down_proj.weight",
      "model.norm.weight",
      "model.lm_head.weight",
  };
  for (const auto& name : critical) {
    if (!params->has(name)) {
      mllm::print("[dflash-full-fp16][audit] missing ", name);
      continue;
    }
    auto tensor = params->pull(name);
    mllm::print("[dflash-full-fp16][audit] param=", name,
                " shape=", tensor.shape(),
                " dtype=", tensor.dtype(),
                " bytes=", tensor.bytes());
  }
}

std::string qnnTensorTypeName(Qnn_TensorType_t type) {
  switch (type) {
    case QNN_TENSOR_TYPE_APP_WRITE: return "APP_WRITE";
    case QNN_TENSOR_TYPE_APP_READ: return "APP_READ";
    case QNN_TENSOR_TYPE_STATIC: return "STATIC";
    case QNN_TENSOR_TYPE_NATIVE: return "NATIVE";
    case QNN_TENSOR_TYPE_NULL: return "NULL";
    default: return std::to_string(static_cast<int>(type));
  }
}

std::string qnnDataTypeName(Qnn_DataType_t dtype) {
  switch (dtype) {
    case QNN_DATATYPE_FLOAT_16: return "FLOAT_16";
    case QNN_DATATYPE_FLOAT_32: return "FLOAT_32";
    case QNN_DATATYPE_UFIXED_POINT_16: return "UFIXED_POINT_16";
    case QNN_DATATYPE_SFIXED_POINT_16: return "SFIXED_POINT_16";
    case QNN_DATATYPE_UFIXED_POINT_8: return "UFIXED_POINT_8";
    case QNN_DATATYPE_SFIXED_POINT_8: return "SFIXED_POINT_8";
    case QNN_DATATYPE_INT_32: return "INT_32";
    case QNN_DATATYPE_UINT_32: return "UINT_32";
    default: return std::to_string(static_cast<int>(dtype));
  }
}

std::string qnnShapeString(const Qnn_Tensor_t* tensor) {
  std::string out = "[";
  const auto rank = getQnnTensorRank(tensor);
  auto dims = getQnnTensorDimensions(tensor);
  for (uint32_t i = 0; i < rank; ++i) {
    if (i != 0) { out += ","; }
    out += std::to_string(dims[i]);
  }
  out += "]";
  return out;
}

size_t qnnClientBufferBytes(const Qnn_Tensor_t* tensor) {
  const auto client = getQnnTensorClientBuf(tensor);
  return static_cast<size_t>(client.dataSize);
}

void auditQnnContext(mllm::qnn::aot::QnnAOTEnv& env, const std::string& ctx_name) {
  auto ctx = env.getContext(ctx_name);
  if (ctx == nullptr) {
    mllm::print("[dflash-full-fp16][qnn-audit] missing context=", ctx_name);
    return;
  }

  struct Bucket {
    std::string name;
    size_t count = 0;
    size_t bytes = 0;
  };
  std::vector<Bucket> static_buckets = {
      {"model.fc", 0, 0},
      {"model.hidden_norm", 0, 0},
      {"model.layers", 0, 0},
      {"model.norm", 0, 0},
      {"model.lm_head", 0, 0},
      {"other", 0, 0},
  };

  size_t static_total_bytes = 0;
  std::vector<std::pair<std::string, size_t>> largest_static;
  for (const auto& [name, node_tensor] : ctx->static_tensor_) {
    const auto* native = node_tensor->getWrapper()->getNativeTensor();
    const auto bytes = qnnClientBufferBytes(native);
    static_total_bytes += bytes;
    largest_static.emplace_back(name, bytes);
    bool matched = false;
    for (size_t i = 0; i + 1 < static_buckets.size(); ++i) {
      if (startsWith(name, static_buckets[i].name)) {
        static_buckets[i].count += 1;
        static_buckets[i].bytes += bytes;
        matched = true;
        break;
      }
    }
    if (!matched) {
      static_buckets.back().count += 1;
      static_buckets.back().bytes += bytes;
    }
  }

  mllm::print("[dflash-full-fp16][qnn-audit] context=", ctx_name,
              " graphs=", ctx->graphs_.size(),
              " static_tensors=", ctx->static_tensor_.size(),
              " static_bytes=", static_total_bytes,
              " static_mib=", static_cast<double>(static_total_bytes) / (1024.0 * 1024.0));
  for (const auto& bucket : static_buckets) {
    mllm::print("[dflash-full-fp16][qnn-audit] static_bucket=", bucket.name,
                " count=", bucket.count,
                " bytes=", bucket.bytes,
                " mib=", static_cast<double>(bucket.bytes) / (1024.0 * 1024.0));
  }
  std::sort(largest_static.begin(), largest_static.end(),
            [](const auto& a, const auto& b) { return a.second > b.second; });
  const auto sample_count = std::min<size_t>(20, largest_static.size());
  for (size_t i = 0; i < sample_count; ++i) {
    const auto& name = largest_static[i].first;
    const auto* native = ctx->static_tensor_.at(name)->getWrapper()->getNativeTensor();
    mllm::print("[dflash-full-fp16][qnn-audit] static_top", i,
                " name=", name,
                " type=", qnnTensorTypeName(getQnnTensorType(native)),
                " dtype=", qnnDataTypeName(getQnnTensorDataType(native)),
                " shape=", qnnShapeString(native),
                " client_bytes=", qnnClientBufferBytes(native),
                " client_ptr=", getQnnTensorClientBuf(native).data);
  }

  const std::vector<std::string> critical = {
      "model.fc.weight",
      "model.hidden_norm.weight",
      "model.layers.0.self_attn.q_proj.0.weight",
      "model.layers.0.self_attn.o_proj.weight",
      "model.layers.0.mlp.gate_proj.weight",
      "model.layers.0.mlp.up_proj.weight",
      "model.layers.0.mlp.down_proj.weight",
      "model.layers.4.self_attn.q_proj.31.weight",
      "model.layers.4.mlp.down_proj.weight",
      "model.norm.weight",
      "model.lm_head.weight",
  };
  for (const auto& needle : critical) {
    bool found = false;
    for (const auto& [name, node_tensor] : ctx->static_tensor_) {
      if (name.find(needle) == std::string::npos) { continue; }
      const auto* native = node_tensor->getWrapper()->getNativeTensor();
      mllm::print("[dflash-full-fp16][qnn-audit] static=", name,
                  " type=", qnnTensorTypeName(getQnnTensorType(native)),
                  " dtype=", qnnDataTypeName(getQnnTensorDataType(native)),
                  " shape=", qnnShapeString(native),
                  " client_bytes=", qnnClientBufferBytes(native),
                  " client_ptr=", getQnnTensorClientBuf(native).data);
      found = true;
    }
    if (!found) { mllm::print("[dflash-full-fp16][qnn-audit] static_missing_like=", needle); }
  }

  for (const auto& [graph_name, graph] : ctx->graphs_) {
    std::unordered_map<std::string, size_t> type_counts;
    size_t graph_static_bytes = 0;
    for (const auto& [tensor_name, node_tensor] : graph->all_tensors_) {
      const auto* native = node_tensor->getWrapper()->getNativeTensor();
      const auto type_name = qnnTensorTypeName(getQnnTensorType(native));
      type_counts[type_name] += 1;
      if (getQnnTensorType(native) == QNN_TENSOR_TYPE_STATIC) {
        graph_static_bytes += qnnClientBufferBytes(native);
      }
    }
    mllm::print("[dflash-full-fp16][qnn-audit] graph=", graph_name,
                " ops=", graph->op_node_.size(),
                " tensors=", graph->all_tensors_.size(),
                " graph_static_mib=", static_cast<double>(graph_static_bytes) / (1024.0 * 1024.0));
    for (const auto& [type, count] : type_counts) {
      mllm::print("[dflash-full-fp16][qnn-audit] graph=", graph_name,
                  " tensor_type=", type,
                  " count=", count);
    }
  }
}

}  // namespace

MLLM_MAIN({
  auto trace_backend = std::make_shared<mllm::Backend>(mllm::kQNN, nullptr);
  mllm::Context::instance().registerBackend(trace_backend);
  mllm::qnn::registerSegmentedAttentionOps();
  auto& help = Argparse::add<bool>("-h|--help").help("Show help message");
  auto& model_path = Argparse::add<std::string>("-m|--model_path").help("Raw DFlash draft .mllm path");
  auto& qnn_aot_cfg =
      Argparse::add<std::string>("-aot_cfg|--aot_config").help("Raw fp16 QNN AOT config");
  auto& qnn_env_path = Argparse::add<std::string>("-qnn_env|--qnn_env_path")
                           .def("/opt/qcom/aistack/qairt/2.41.0.251128/lib/x86_64-linux-clang/")
                           .help("QNN AOT environment path");
  auto& bin_name = Argparse::add<std::string>("--bin_name")
                       .def("qwen3-4B-dflash-full-fp16.bin")
                       .help("Output QNN context file");
  auto& dump_mir = Argparse::add<bool>("--dump_mir").help("Dump post-lowering MIR");
  auto& dump_trace_mir = Argparse::add<bool>("--dump_trace_mir").help("Dump traced MIR before QNN lowering");
  auto& layers = Argparse::add<int>("--layers").def(kLayers).help("Number of draft decoder layers to compile");
  auto& with_lm_head = Argparse::add<bool>("--with_lm_head").help("Append lm_head and output logits");
  auto& lm_head_model = Argparse::add<std::string>("--lm_head_model")
                            .def("")
                            .help("Optional fp16/bf16 model containing lm_head.weight or tied model.embed_tokens.weight");
  auto& lm_head_embedding_fp16 = Argparse::add<std::string>("--lm_head_embedding_fp16")
                                     .def("")
                                     .help("Optional raw fp16 tied embedding table [vocab, hidden] used as lm_head.weight");
  auto& fc_input_scale = Argparse::add<std::string>("--fc_input_scale")
                             .def("2048")
                             .help("Positive scale divisor applied to fc.weight before hidden_norm");
  auto& no_final_norm = Argparse::add<bool>("--no_final_norm").help("Skip final norm for narrowing AOT failures");
  auto& debug_taps = Argparse::add<bool>("--debug_taps").help("Expose coarse debug taps as graph outputs");
  auto& logits_first_debug_taps = Argparse::add<bool>("--logits_first_debug_taps")
                                      .help("When --debug_taps and --with_lm_head are set, keep logits as output0");
  auto& lm_head_lpbq = Argparse::add<bool>("--lm_head_lpbq")
                           .help("Use the original LPBQ/int4 lm_head weights and Conv2D path with a raw-fp16 draft backbone");
  auto& lm_head_shard_size = Argparse::add<int>("--lm_head_shard_size")
                                 .def(0)
                                 .help("Split raw-fp16 lm_head vocab output into shards of this size; 0 keeps one Conv2D");
  auto& argmax_output =
      Argparse::add<bool>("--argmax_output")
          .help("Append TopK(k=1) after logits and expose greedy token ids instead of full logits");
  auto& graph_topk =
      Argparse::add<int>("--graph_topk")
          .def(0)
          .help("Append TopK(k) after logits and expose token id output. 0 keeps full logits. "
                "For cache-aware draft this keeps present-KV outputs after output0.");
  auto& cache_aware =
      Argparse::add<bool>("--cache_aware")
          .help("Compile draft with explicit fp16 past/present KV cache inputs and outputs");
  auto& draft_cache_context =
      Argparse::add<int>("--draft_cache_context")
          .def(kDefaultDraftCacheContext)
          .help("Rows in the draft KV past-cache tensors for --cache_aware");
  auto& audit_params = Argparse::add<bool>("--audit_params").help("Print packed parameter statistics and exit before AOT");
  auto& audit_qnn_context =
      Argparse::add<bool>("--audit_qnn_context").help("Print QNN static tensor statistics after lowering and exit before saving");

  Argparse::parse(argc, argv);
  if (help.isSet()) {
    Argparse::printHelp();
    return 0;
  }
  if (!model_path.isSet() || !qnn_aot_cfg.isSet()) {
    Argparse::printHelp();
    return -1;
  }

  if (layers.get() < 1 || layers.get() > kLayers) {
    mllm::print("[dflash-full-fp16] invalid --layers=", layers.get(), ", expected 1..", kLayers);
    return -1;
  }
  const float fc_scale = std::stof(fc_input_scale.get());
  if (!(fc_scale > 0.0f) || !std::isfinite(fc_scale)) {
    mllm::print("[dflash-full-fp16] invalid --fc_input_scale=", fc_input_scale.get());
    return -1;
  }
  if (lm_head_shard_size.get() < 0) {
    mllm::print("[dflash-full-fp16] invalid --lm_head_shard_size=", lm_head_shard_size.get());
    return -1;
  }
  if (lm_head_lpbq.isSet() && lm_head_shard_size.get() > 0) {
    mllm::print("[dflash-full-fp16] --lm_head_shard_size only supports raw-fp16 lm_head, not --lm_head_lpbq");
    return -1;
  }
  if (argmax_output.isSet() && !with_lm_head.isSet()) {
    mllm::print("[dflash-full-fp16] --argmax_output requires --with_lm_head");
    return -1;
  }
  int graph_topk_value = graph_topk.get();
  if (argmax_output.isSet()) { graph_topk_value = 1; }
  if (graph_topk_value < 0 || graph_topk_value > kVocab) {
    mllm::print("[dflash-full-fp16] invalid --graph_topk=", graph_topk_value);
    return -1;
  }
  if (graph_topk_value > 0 && !with_lm_head.isSet()) {
    mllm::print("[dflash-full-fp16] --graph_topk requires --with_lm_head");
    return -1;
  }
  if (cache_aware.isSet() && draft_cache_context.get() < 1) {
    mllm::print("[dflash-full-fp16] invalid --draft_cache_context=", draft_cache_context.get());
    return -1;
  }
  mllm::print("[dflash-full-fp16] compile layers=", layers.get(), " with_lm_head=", with_lm_head.isSet(),
              " final_norm=", !no_final_norm.isSet(), " debug_taps=", debug_taps.isSet(),
              " logits_first_debug_taps=", logits_first_debug_taps.isSet(),
              " fc_input_scale=", fc_scale, " lm_head_lpbq=", lm_head_lpbq.isSet(),
              " lm_head_shard_size=", lm_head_shard_size.get(),
              " argmax_output=", argmax_output.isSet(),
              " graph_topk=", graph_topk_value,
              " cache_aware=", cache_aware.isSet(),
              " draft_cache_context=", draft_cache_context.get());

  auto params = buildParams(model_path.get(), lm_head_model.get(), lm_head_embedding_fp16.get(),
                            layers.get(), with_lm_head.isSet(), !no_final_norm.isSet(), fc_scale,
                            lm_head_lpbq.isSet(), lm_head_shard_size.get());
  if (audit_params.isSet()) {
    auditParams(params);
    return 0;
  }
  DFlashFullFp16 standard_model(layers.get(), with_lm_head.isSet(), !no_final_norm.isSet(),
                                debug_taps.isSet(), logits_first_debug_taps.isSet(),
                                lm_head_lpbq.isSet(), graph_topk_value == 1, lm_head_shard_size.get());
  DFlashCachedFp16 cached_model(layers.get(), with_lm_head.isSet(), graph_topk_value);
  if (cache_aware.isSet()) {
    cached_model.load(params);
  } else {
    standard_model.load(params);
  }

  auto qnn_aot_env = mllm::qnn::aot::QnnAOTEnv(
      qnn_env_path.get(),
      mllm::qnn::aot::parseQcomTargetMachineFromJSONFile(qnn_aot_cfg.get()));

  auto ir = cache_aware.isSet()
                ? cached_model.trace(buildCacheTraceInputs(draft_cache_context.get()), {})
                : standard_model.trace(buildTraceInputs(), {});
  if (dump_trace_mir.isSet()) {
    mllm::redirect("qwen3_4B_dflash_full_fp16_trace_ctx128.mir", [&]() { mllm::print(ir["model"]); });
  }
  mllm::ir::PassManager pm(ir["model"]);
  pm.reg(mllm::qnn::aot::createQnnAOTLoweringPipeline(&qnn_aot_env, qnn_aot_cfg.get(), params));
  pm.run();

  if (audit_qnn_context.isSet()) {
    auditQnnContext(qnn_aot_env, "context.0");
    return 0;
  }

  if (dump_mir.isSet()) {
    mllm::redirect("qwen3_4B_dflash_full_fp16_ctx128.mir", [&]() { mllm::print(ir["model"]); });
  }
  qnn_aot_env.saveContext("context.0", bin_name.get());
  mllm::print("[dflash-full-fp16] compiled ", bin_name.get());
  return 0;
});
