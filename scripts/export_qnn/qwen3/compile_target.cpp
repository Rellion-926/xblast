// Copyright (c) MLLM Team / DFlash-on-mllm port.
// Licensed under the MIT License.
//
// AOT compile entry for the **DFlash target model** (Qwen3-4B).
//
// Compared with examples/qwen3_qnn_aot/compile_sha.cpp this version:
//   * traces TWO graphs:  prefill chunk (seq=32)  +  verify (seq=16)
//   * traces prefill and verify with Qwen3ForCausalLMDFlash_SHA so both
//     graphs expose 5 additional hidden-tap outputs at layer indices
//     [1, 9, 17, 25, 33]
//   * keeps KV cache & causal_mask shape conventions identical to stock
//     compile_sha.cpp (so the existing KVCacheManager works as-is).
//
// Usage:
//   ./mllm-qwen3-dflash-aot-c \
//       -m   /path/to/Qwen3-4B-mllm/qwen3_4b.mllm \
//       -c   examples/qwen3_qnn_aot/config_4B_dflash.json \
//       --aot_config examples/qwen3_qnn_aot/qnn_aot_cfg_4B_dflash.json
//
// Output:
//   qwen3_4B_dflash_target_seq32.mir
//   qwen3_4B_dflash_target_seq16.mir
//   qwen3-4B-dflash-target.bin

#include <memory>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <unordered_map>
#include <vector>
#include <mllm/mllm.hpp>
#include <mllm/backends/qnn/SegmentedAttentionLayers.hpp>
#include <mllm/compile/PassManager.hpp>
#include <mllm/backends/qnn/aot/QnnWrappersAPI.hpp>
#include <mllm/backends/qnn/aot/passes/AOTPipeline.hpp>
#include <mllm/backends/qnn/aot/QnnTargetMachineParser.hpp>

#include "modeling_qwen_dflash_sha.hpp"
#include "extend_rope.hpp"

using mllm::Argparse;
namespace dflash = mllm::models::qwen3::sha::dflash;

namespace {

// CL: maximum context length the compiled context will support.
// Keep aligned with stock compile_sha.cpp (1024) so existing KVCacheManager
// allocations don't need to change.
constexpr int kContextLen = 1024;
constexpr int kPrefillChunk = 32;
constexpr int kDefaultVerifyChunk = dflash::kBlockSize;  // 16
constexpr int kJournalDeltaLen = kDefaultVerifyChunk;
constexpr float kPackedHiddenScale = 0.315440834f;
constexpr int32_t kPackedHiddenZeroPoint = 14341;

// Helper: build trace_inputs (sequence + causal_mask + per-layer past_k/past_v)
// for a given seq_len `N`.  Mirrors the bookkeeping in stock compile_sha.cpp.
std::unordered_map<std::string, mllm::Tensor> buildTraceInputs(int N, const mllm::models::qwen3::Qwen3Config& cfg,
                                                               const mllm::ParameterFile::ptr_t& params,
                                                               bool kv_uint16_cache,
                                                               bool delta_journal_inputs = false) {
  std::unordered_map<std::string, mllm::Tensor> trace_inputs;

  auto sequence = mllm::Tensor::zeros({1, N}, mllm::kInt32);
  auto causal_mask = mllm::Tensor::zeros({1, 1, N, kContextLen}, mllm::kUInt16);

  // Force-tag causal_mask as kUInt16PerTensorAsy and bind its scale/zp.
  causal_mask = causal_mask.__unsafeSetDType(mllm::kUInt16PerTensorAsy);
  causal_mask.attach("scale", params->pull("causal_mask.scale").impl(), true);
  causal_mask.attach("zero_point", params->pull("causal_mask.zero_point").impl(), true);

  trace_inputs["sequence"] = sequence;
  trace_inputs["causal_mask"] = causal_mask;

  const auto kv_dtype = kv_uint16_cache ? mllm::kUInt16PerTensorAsy : mllm::kUInt8PerTensorSym;
  const int main_cache_len = kContextLen - N - (delta_journal_inputs ? kJournalDeltaLen : 0);
  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    auto past_key_name = "past_key_" + std::to_string(i);
    auto past_value_name = "past_value_" + std::to_string(i);

    // KV cache shapes:
    //   key   : [1, num_kv_heads, head_dim, CL - N] by default
    //           [1, num_kv_heads, CL - N, head_dim] in row-major K mode
    //   value : [1, num_kv_heads, CL - N, head_dim]
#ifdef DFLASH_TARGET_ROW_MAJOR_K
    trace_inputs[past_key_name] = mllm::Tensor::empty(
        {1, cfg.num_key_value_heads, main_cache_len, cfg.head_dim},
        kv_dtype);
#else
    trace_inputs[past_key_name] = mllm::Tensor::empty(
        {1, cfg.num_key_value_heads, cfg.head_dim, main_cache_len},
        kv_dtype);
#endif
    trace_inputs[past_value_name] = mllm::Tensor::empty(
        {1, cfg.num_key_value_heads, main_cache_len, cfg.head_dim},
        kv_dtype);

    const auto k_qdq_name = kv_uint16_cache ? "k_rope_add_0_output_qdq" : "k_cast_to_int8_qdq";
    const auto v_qdq_name = kv_uint16_cache ? "v_cast_to_int16_qdq" : "v_cast_to_int8_qdq";
    auto k_scale_name = "model.layers." + std::to_string(i) + ".self_attn." + k_qdq_name + ".fake_quant.scale";
    auto k_zp_name = "model.layers." + std::to_string(i) + ".self_attn." + k_qdq_name + ".fake_quant.zero_point";
    auto v_scale_name = "model.layers." + std::to_string(i) + ".self_attn." + v_qdq_name + ".fake_quant.scale";
    auto v_zp_name = "model.layers." + std::to_string(i) + ".self_attn." + v_qdq_name + ".fake_quant.zero_point";

    trace_inputs[past_key_name].attach("scale", params->pull(k_scale_name).impl(), true);
    if (params->has(k_zp_name)) {
      trace_inputs[past_key_name].attach("zero_point", params->pull(k_zp_name).impl(), true);
    }
    trace_inputs[past_value_name].attach("scale", params->pull(v_scale_name).impl(), true);
    if (params->has(v_zp_name)) {
      trace_inputs[past_value_name].attach("zero_point", params->pull(v_zp_name).impl(), true);
    }

  }

  if (delta_journal_inputs) {
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
      auto delta_key_name = "delta_key_" + std::to_string(i);
      auto delta_value_name = "delta_value_" + std::to_string(i);
      auto k_qdq_name = kv_uint16_cache ? "k_rope_add_0_output_qdq" : "k_cast_to_int8_qdq";
      auto v_qdq_name = kv_uint16_cache ? "v_cast_to_int16_qdq" : "v_cast_to_int8_qdq";
      auto k_scale_name = "model.layers." + std::to_string(i) + ".self_attn." + k_qdq_name + ".fake_quant.scale";
      auto k_zp_name = "model.layers." + std::to_string(i) + ".self_attn." + k_qdq_name + ".fake_quant.zero_point";
      auto v_scale_name = "model.layers." + std::to_string(i) + ".self_attn." + v_qdq_name + ".fake_quant.scale";
      auto v_zp_name = "model.layers." + std::to_string(i) + ".self_attn." + v_qdq_name + ".fake_quant.zero_point";
      trace_inputs[delta_key_name] = mllm::Tensor::zeros(
          {1, cfg.num_key_value_heads, cfg.head_dim, kJournalDeltaLen}, kv_dtype);
      trace_inputs[delta_value_name] = mllm::Tensor::zeros(
          {1, cfg.num_key_value_heads, kJournalDeltaLen, cfg.head_dim}, kv_dtype);
      trace_inputs[delta_key_name].attach("scale", params->pull(k_scale_name).impl(), true);
      if (params->has(k_zp_name)) trace_inputs[delta_key_name].attach("zero_point", params->pull(k_zp_name).impl(), true);
      trace_inputs[delta_value_name].attach("scale", params->pull(v_scale_name).impl(), true);
      if (params->has(v_zp_name)) trace_inputs[delta_value_name].attach("zero_point", params->pull(v_zp_name).impl(), true);
    }
  }

  return trace_inputs;
}

bool hasParam(const mllm::ParameterFile::ptr_t& params, const std::string& name) {
  return params->dict().count(name) != 0;
}

void pushOrReplace(const mllm::ParameterFile::ptr_t& params, const std::string& name, const mllm::Tensor& tensor) {
  if (hasParam(params, name)) { params->dict().erase(name); }
  params->push(name, tensor);
}

float scalarFloat(const mllm::Tensor& tensor, float fallback = 1.0f) {
  if (tensor.isNil() || tensor.numel() < 1) { return fallback; }
  if (tensor.dtype() == mllm::kFloat32) { return tensor.ptr<float>()[0]; }
  if (tensor.dtype() == mllm::kFloat16 || tensor.dtype() == mllm::kUInt16) {
    // The target qparam tensors are expected to be Float32. Return fallback for
    // unexpected dtypes instead of guessing fp16/uint16 semantics in a compiler
    // diagnostic path.
    return fallback;
  }
  return fallback;
}

int32_t scalarI32(const mllm::Tensor& tensor, int32_t fallback = 0) {
  if (tensor.isNil() || tensor.numel() < 1) { return fallback; }
  if (tensor.dtype() == mllm::kInt32) { return tensor.ptr<int32_t>()[0]; }
  if (tensor.dtype() == mllm::kUInt32) { return static_cast<int32_t>(tensor.ptr<uint32_t>()[0]); }
  return fallback;
}

void widenLayerQkQDQ(const mllm::ParameterFile::ptr_t& params,
                     int layer_id,
                     int num_heads,
                     float factor) {
  if (!(factor > 0.0f) || std::abs(factor - 1.0f) < 1e-6f) { return; }
  const std::string layer_prefix = "model.layers." + std::to_string(layer_id) + ".self_attn.";
  const std::string base_scale_name = layer_prefix + "qk_matmul_output_qdq.fake_quant.scale";
  const std::string base_zp_name = layer_prefix + "qk_matmul_output_qdq.fake_quant.zero_point";
  if (!params->has(base_scale_name) || !params->has(base_zp_name)) {
    mllm::print("[DFlash] qk_qdq_widen: missing base qk qdq for layer ", layer_id);
    return;
  }

  const float base_scale = scalarFloat(params->pull(base_scale_name), 1.0f);
  const int32_t base_zp = scalarI32(params->pull(base_zp_name), 0);
  const float widened_scale = base_scale * factor;
  pushOrReplace(params, base_scale_name, mllm::Tensor::constant(widened_scale, mllm::kFloat32));
  pushOrReplace(params, base_zp_name, mllm::Tensor::constant(base_zp, mllm::kInt32));

  for (int h = 0; h < num_heads; ++h) {
    const std::string h_scale_name = layer_prefix + "qk_matmul_output_qdq_h" + std::to_string(h) + ".fake_quant.scale";
    const std::string h_zp_name = layer_prefix + "qk_matmul_output_qdq_h" + std::to_string(h) + ".fake_quant.zero_point";
    pushOrReplace(params, h_scale_name, mllm::Tensor::constant(widened_scale, mllm::kFloat32));
    pushOrReplace(params, h_zp_name, mllm::Tensor::constant(base_zp, mllm::kInt32));
  }

  mllm::print("[DFlash] qk_qdq_widen layer=", layer_id,
              " factor=", factor,
              " scale ", base_scale, " -> ", widened_scale,
              " zero_point=", base_zp,
              " heads=", num_heads);
}

void widenQkQDQ(const mllm::ParameterFile::ptr_t& params,
                const mllm::models::qwen3::Qwen3Config& cfg,
                float factor) {
  if (!(factor > 0.0f) || std::abs(factor - 1.0f) < 1e-6f) { return; }
  for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
    widenLayerQkQDQ(params, layer, cfg.num_attention_heads, factor);
  }
}

void scaleKvCacheQDQ(const mllm::ParameterFile::ptr_t& params,
                     const mllm::models::qwen3::Qwen3Config& cfg,
                     float k_factor,
                     float v_factor) {
  if (k_factor <= 0.0f || v_factor <= 0.0f) {
    MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError,
                    "KV cache scale factors must be > 0, got k={} v={}",
                    k_factor,
                    v_factor);
  }
  const bool scale_k = std::abs(k_factor - 1.0f) >= 1e-6f;
  const bool scale_v = std::abs(v_factor - 1.0f) >= 1e-6f;
  if (!scale_k && !scale_v) { return; }

  for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
    const std::string layer_prefix = "model.layers." + std::to_string(layer) + ".self_attn.";
    for (const auto& item : {std::pair<const char*, float>{"k_cast_to_int8_qdq", k_factor},
                             std::pair<const char*, float>{"v_cast_to_int8_qdq", v_factor}}) {
      const std::string base = item.first;
      const float factor = item.second;
      if (std::abs(factor - 1.0f) < 1e-6f) { continue; }

      const std::string scale_name = layer_prefix + base + ".fake_quant.scale";
      if (!params->has(scale_name)) {
        mllm::print("[DFlash] kv_cache_scale: missing ", scale_name);
        continue;
      }
      const float old_scale = scalarFloat(params->pull(scale_name), 1.0f);
      const float new_scale = old_scale * factor;
      pushOrReplace(params, scale_name, mllm::Tensor::constant(new_scale, mllm::kFloat32));

      for (int h = 0; h < cfg.num_key_value_heads; ++h) {
        const std::string h_scale_name = layer_prefix + base + "_h" + std::to_string(h) + ".fake_quant.scale";
        if (params->has(h_scale_name)) {
          const float h_old_scale = scalarFloat(params->pull(h_scale_name), old_scale);
          pushOrReplace(params, h_scale_name, mllm::Tensor::constant(h_old_scale * factor, mllm::kFloat32));
        } else {
          pushOrReplace(params, h_scale_name, mllm::Tensor::constant(new_scale, mllm::kFloat32));
        }
      }

      mllm::print("[DFlash] kv_cache_scale layer=", layer,
                  " qdq=", base,
                  " factor=", factor,
                  " base_scale ", old_scale, " -> ", new_scale,
                  " kv_heads=", cfg.num_key_value_heads);
    }
  }
}

std::vector<int> parseVerifySeqs(const std::string& value, int fallback) {
  std::vector<int> seqs;
  if (value.empty()) {
    seqs.push_back(fallback);
    return seqs;
  }

  std::stringstream ss(value);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) {
      continue;
    }
    int seq = 0;
    try {
      seq = std::stoi(item);
    } catch (...) {
      MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError, "Invalid --verify_seqs item: {}", item);
    }
    if (std::find(seqs.begin(), seqs.end(), seq) == seqs.end()) {
      seqs.push_back(seq);
    }
  }
  if (seqs.empty()) {
    seqs.push_back(fallback);
  }
  return seqs;
}

class TinySeedGraph final : public mllm::nn::Module {
 public:
  TinySeedGraph() = default;
  explicit TinySeedGraph(const std::string& name) : mllm::nn::Module(name) {}

  std::vector<mllm::Tensor> forward(const std::vector<mllm::Tensor>& inputs,
                                    const std::vector<mllm::AnyValue>&) override {
    auto x = inputs[0];
    return {x + x};
  }
};

class TinySeedModel final : public mllm::models::ARGeneration, public mllm::nn::Module {
 public:
  TinySeedModel() {
    model_ = reg<TinySeedGraph>("model");
  }

  mllm::models::IROutput trace(const mllm::models::ARGenerationOutputPast& input,
                               const mllm::models::ARGenerationArgs&) override {
    auto x = input.at("input");
    mllm::ir::lowlevel::traceStart();
    auto outputs = model_(x);
    for (auto& output : outputs) { (void)output; }
    auto graph_ir = mllm::ir::lowlevel::traceStop();
    return {{"model", graph_ir}};
  }

  mllm::models::ARGenerationOutputPast forward(
      const mllm::models::ARGenerationOutputPast&,
      const mllm::models::ARGenerationArgs&) override {
    return {};
  }

 private:
  TinySeedGraph model_;
};

std::unordered_map<std::string, mllm::Tensor> buildTinySeedInputs() {
  std::unordered_map<std::string, mllm::Tensor> inputs;
  inputs["input"] = mllm::Tensor::zeros({1, 1}, mllm::kFloat16);
  return inputs;
}

}  // namespace

MLLM_MAIN({
  auto trace_backend = std::make_shared<mllm::Backend>(mllm::kQNN, nullptr);
  mllm::Context::instance().registerBackend(trace_backend);
  mllm::qnn::registerSegmentedAttentionOps();
  auto& help = Argparse::add<bool>("-h|--help").help("Show help message");
  auto& model_path = Argparse::add<std::string>("-m|--model_path").help("Model file path (.mllm)");
  auto& model_cfg_path = Argparse::add<std::string>("-c|--config").help("Model config (config_4B_dflash.json)");
  auto& qnn_aot_cfg_files =
      Argparse::add<std::string>("-aot_cfg|--aot_config").help("QNN AOT config (qnn_aot_cfg_4B_dflash.json)");
  auto& qnn_env_path = Argparse::add<std::string>("-qnn_env|--qnn_env_path")
                           .def("/opt/qcom/aistack/qairt/2.41.0.251128/lib/x86_64-linux-clang/")
                           .help("QNN AOT Environment path.");
  auto& output_prefix =
      Argparse::add<std::string>("--output_prefix")
          .def("qwen3_4B_dflash_target")
          .help("Filename prefix for emitted .mir / .bin files");
  auto& bin_name =
      Argparse::add<std::string>("--bin_name").def("qwen3-4B-dflash-target.bin").help("Output QNN context file name");
  auto& prefill_only =
      Argparse::add<bool>("--prefill_only").help("Only trace/save the prefill graph (model.0.s32)");
  auto& verify_only =
      Argparse::add<bool>("--verify_only").help("Only trace/save the verify graph (model.0.s16)");
  auto& seed_tiny_graph =
      Argparse::add<bool>("--seed_tiny_graph")
          .help("Diagnostic only: compile a tiny unused graph before target graphs to seed QNN planning.");
  auto& verify_seq =
      Argparse::add<int>("--verify_seq")
          .def(kDefaultVerifyChunk)
          .help("Sequence length for the verify graph. Defaults to 16; use K+1 for standard speculative timing.");
  auto& verify_seqs =
      Argparse::add<std::string>("--verify_seqs")
          .def("")
          .help("Comma-separated verify sequence lengths, e.g. 2,3,4,5,7,9,17,33. Overrides --verify_seq.");
  auto& argmax_output =
      Argparse::add<bool>("--argmax_output")
          .help("Append TopK(k=1) after logits and expose greedy token ids instead of full logits");
  auto& packed_hidden_output =
      Argparse::add<bool>("--packed_hidden_output")
          .help("Concat the five DFlash hidden taps inside target graph and expose one fp16 packed hidden tensor");
  auto& packed_hidden_verify_only =
      Argparse::add<bool>("--packed_hidden_verify_only")
          .help("Use packed hidden output only for the verify graph; keep prefill hidden taps unchanged.");
  auto& packed_hidden_no_view =
      Argparse::add<bool>("--packed_hidden_no_view")
          .help("Debug only: expose concat hidden tensor without final view/reshape.");
  auto& packed_hidden_raw =
      Argparse::add<bool>("--packed_hidden_raw")
          .help("Debug only: concat raw DFlash hidden taps without packed-hidden QDQ.");
  auto& packed_hidden_fp16 =
      Argparse::add<bool>("--packed_hidden_fp16")
          .help("Debug only: dequantize/cast each DFlash hidden tap to fp16 before concat.");
  auto& packed_hidden_tap_limit =
      Argparse::add<int>("--packed_hidden_tap_limit")
          .def(static_cast<int>(dflash::kDFlashTargetLayerIds.size()))
          .help("Debug only: number of DFlash hidden taps to concat when --packed_hidden_output is enabled.");
  auto& layer0_output_tap =
      Argparse::add<bool>("--layer0_output_tap")
          .help("Debug only: append layer0 decoder output after the standard DFlash hidden taps.");
  auto& layer0_fine_taps =
      Argparse::add<bool>("--layer0_fine_taps")
          .help("Debug only: append layer0 internal fine-grained taps after the standard DFlash hidden taps.");
  auto& multi_layer_qk_taps =
      Argparse::add<bool>("--multi_layer_qk_taps")
          .help("Debug only: append head0 QK/softmax sentinel taps for layers 0,4,8,12,16,20,24,27.");
  auto& no_lm_head =
      Argparse::add<bool>("--no_lm_head")
          .help("Compile target backbone only: output final hidden states for a standalone lm_head graph.");
  auto& qk_qdq_widen_factor =
      Argparse::add<std::string>("--qk_qdq_widen_factor")
          .def("1")
          .help("Diagnostic only: multiply qk_matmul_output_qdq{,_h*}.fake_quant.scale by this factor.");
  auto& k_cache_scale_factor =
      Argparse::add<std::string>("--k_cache_scale_factor")
          .def("1")
          .help("Diagnostic only: multiply k_cast_to_int8_qdq{,_h*}.fake_quant.scale by this factor.");
  auto& v_cache_scale_factor =
      Argparse::add<std::string>("--v_cache_scale_factor")
          .def("1")
          .help("Diagnostic only: multiply v_cast_to_int8_qdq{,_h*}.fake_quant.scale by this factor.");
  auto& kv_uint16_cache =
      Argparse::add<bool>("--kv_uint16_cache")
          .help("Diagnostic only: use UInt16PerTensorAsy target KV cache IO instead of UInt8PerTensorSym.");

  Argparse::parse(argc, argv);

  if (help.isSet()) {
    Argparse::printHelp();
    return 0;
  }
  if (!qnn_aot_cfg_files.isSet()) {
    MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError, "No input aot config file path provided");
    Argparse::printHelp();
    return -1;
  }

  auto model_cfg = mllm::models::qwen3::Qwen3Config(model_cfg_path.get());
  const auto verify_chunks = parseVerifySeqs(verify_seqs.get(), verify_seq.get());
  for (int verify_chunk : verify_chunks) {
    if (verify_chunk < 1 || verify_chunk >= kContextLen) {
      MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError,
                      "verify seq must be in [1, {}), got {}",
                      kContextLen,
                      verify_chunk);
    }
  }
  const int packed_tap_limit =
      std::clamp(packed_hidden_tap_limit.get(), 1, static_cast<int>(dflash::kDFlashTargetLayerIds.size()));

  // 1) Load original parameters (V2 mllm format).
  auto params = mllm::load(model_path.get(), mllm::ModelFileVersion::kV2);
  extendEagleRope(params, model_cfg);

  // 2) Slice MHA -> SHA weights & duplicate per-head QDQ params (reused
  //    verbatim from the stock SHA pipeline).
  mllm::print("Preparing SHA parameters (slicing MHA weights)...");
  mllm::models::qwen3::sha::prepareParametersForSHA(params, model_cfg);
  mllm::print("SHA parameters prepared.");

  float qk_widen_factor = 1.0f;
  try {
    qk_widen_factor = std::stof(qk_qdq_widen_factor.get());
  } catch (...) {
    MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError, "Invalid --qk_qdq_widen_factor={}", qk_qdq_widen_factor.get());
  }
  if (qk_widen_factor <= 0.0f) {
    MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError, "--qk_qdq_widen_factor must be > 0, got {}", qk_widen_factor);
  }
  widenQkQDQ(params, model_cfg, qk_widen_factor);

  float k_cache_factor = 1.0f;
  float v_cache_factor = 1.0f;
  try {
    k_cache_factor = std::stof(k_cache_scale_factor.get());
    v_cache_factor = std::stof(v_cache_scale_factor.get());
  } catch (...) {
    MLLM_ERROR_EXIT(mllm::ExitCode::kCoreError,
                    "Invalid KV cache scale factor k={} v={}",
                    k_cache_scale_factor.get(),
                    v_cache_scale_factor.get());
  }
  scaleKvCacheQDQ(params, model_cfg, k_cache_factor, v_cache_factor);

  // 3) Build DFlash target models. Prefill also uses the DFlash variant now
  // so model.0.s32 can expose initial prompt hidden taps for the draft.
  const bool pack_prefill_hidden = packed_hidden_output.isSet() && !packed_hidden_verify_only.isSet();
  const bool pack_verify_hidden = packed_hidden_output.isSet();
  std::unique_ptr<dflash::Qwen3ForCausalLMDFlash_SHA> prefill_model;
  if (!verify_only.isSet()) {
    prefill_model = std::make_unique<dflash::Qwen3ForCausalLMDFlash_SHA>(model_cfg, argmax_output.isSet(), pack_prefill_hidden,
                                                                          packed_hidden_no_view.isSet(), packed_hidden_raw.isSet(),
	                                                                          packed_hidden_fp16.isSet(),
	                                                                          packed_tap_limit,
	                                                                          layer0_output_tap.isSet(),
	                                                                          layer0_fine_taps.isSet(),
	                                                                          no_lm_head.isSet(),
	                                                                          kv_uint16_cache.isSet(),
                                                                          multi_layer_qk_taps.isSet(), false);
  }

  // Inject causal_mask & constant_zero scales (same as stock pipeline).
  {
    params->push("causal_mask.scale", mllm::Tensor::constant(0.001 / 65535.f, mllm::kFloat32));
    params->push("causal_mask.zero_point", mllm::Tensor::constant(65535, mllm::kInt32));
    params->push("constant_zero.scale", mllm::Tensor::constant(0.001 / 65535.f, mllm::kFloat32));
    params->push("constant_zero.zero_point", mllm::Tensor::constant(65535, mllm::kInt32));
    if (packed_hidden_output.isSet()) {
      pushOrReplace(params, "model.packed_hidden_input_qdq.fake_quant.scale",
                    mllm::Tensor::constant(kPackedHiddenScale, mllm::kFloat32));
      pushOrReplace(params, "model.packed_hidden_input_qdq.fake_quant.zero_point",
                    mllm::Tensor::constant(kPackedHiddenZeroPoint, mllm::kInt32));
      pushOrReplace(params, "packed_hidden_input_qdq.fake_quant.scale",
                    mllm::Tensor::constant(kPackedHiddenScale, mllm::kFloat32));
      pushOrReplace(params, "packed_hidden_input_qdq.fake_quant.zero_point",
                    mllm::Tensor::constant(kPackedHiddenZeroPoint, mllm::kInt32));
    }
  }
  if (prefill_model) {
    prefill_model->load(params);
  }

  // 4) Set up the QNN AOT environment (target machine parsed from JSON).
  auto qnn_aot_env = mllm::qnn::aot::QnnAOTEnv(
      qnn_env_path.get(),
      mllm::qnn::aot::parseQcomTargetMachineFromJSONFile(qnn_aot_cfg_files.get()));

  if (std::getenv("XBLAST_EAGLE_SHARE_WEIGHTS")) {
    qnn_aot_env.createContext("context.0", true);
  }

  if (seed_tiny_graph.isSet()) {
    mllm::print("[DFlash] Tracing tiny seed graph before target graphs...");
    auto seed_params = mllm::ParameterFile::create(mllm::ModelFileVersion::kV2);
    TinySeedModel seed_model;
    auto ir = seed_model.trace(buildTinySeedInputs(), {});

    mllm::ir::PassManager pm(ir["model"]);
    pm.reg(mllm::qnn::aot::createQnnAOTLoweringPipeline(&qnn_aot_env, qnn_aot_cfg_files.get(), seed_params));
    pm.run();

    auto mir_name = output_prefix.get() + "_seed_tiny.mir";
    mllm::redirect(mir_name, [&]() { mllm::print(ir["model"]); });
    mllm::print("[DFlash] Tiny seed graph emitted -> ", mir_name);
  }

  // -----------------------------------------------------------------------
  // Pass 1: trace stock prefill chunk graph (seq=32).
  // -----------------------------------------------------------------------
  if (!verify_only.isSet()) {
    mllm::print("[DFlash] Tracing prefill chunk graph (seq=", kPrefillChunk, ")...");
    auto trace_inputs = buildTraceInputs(kPrefillChunk, model_cfg, params, kv_uint16_cache.isSet(), false);
    auto ir = prefill_model->trace(trace_inputs, {});

    mllm::ir::PassManager pm(ir["model"]);
    pm.reg(mllm::qnn::aot::createQnnAOTLoweringPipeline(&qnn_aot_env, qnn_aot_cfg_files.get(), params));
    pm.run();

    auto mir_name = output_prefix.get() + "_seq" + std::to_string(kPrefillChunk) + ".mir";
    mllm::redirect(mir_name, [&]() { mllm::print(ir["model"]); });
    mllm::print("[DFlash] Prefill graph emitted -> ", mir_name);
  }

  // -----------------------------------------------------------------------
  // Pass 2: trace VERIFY graph.  Default seq=16 for DFlash, but standard
  // speculative timing uses seq=K+1 to measure the actual verify shape.
  // -----------------------------------------------------------------------
  if (!prefill_only.isSet()) {
    for (int verify_chunk : verify_chunks) {
      auto verify_model = std::make_unique<dflash::Qwen3ForCausalLMDFlash_SHA>(
          model_cfg, argmax_output.isSet(), pack_verify_hidden,
          packed_hidden_no_view.isSet(), packed_hidden_raw.isSet(),
          packed_hidden_fp16.isSet(),
          packed_tap_limit,
          layer0_output_tap.isSet(),
          layer0_fine_taps.isSet(),
          no_lm_head.isSet(),
          kv_uint16_cache.isSet(),
          multi_layer_qk_taps.isSet(),
          false);
      verify_model->load(params);

      mllm::print("[DFlash] Tracing verify graph (seq=", verify_chunk, ")...");
      auto trace_inputs = buildTraceInputs(verify_chunk, model_cfg, params, kv_uint16_cache.isSet(), false);
      auto ir = verify_model->trace(trace_inputs, {});

      mllm::ir::PassManager pm(ir["model"]);
      pm.reg(mllm::qnn::aot::createQnnAOTLoweringPipeline(&qnn_aot_env, qnn_aot_cfg_files.get(), params));
      pm.run();

      auto mir_name = output_prefix.get() + "_seq" + std::to_string(verify_chunk) + ".mir";
      mllm::redirect(mir_name, [&]() { mllm::print(ir["model"]); });
      mllm::print("[DFlash] Verify graph emitted -> ", mir_name);
    }
  } else {
    mllm::print("[DFlash] --prefill_only set: skipping verify graph.");
  }

  // -----------------------------------------------------------------------
  // Save the QNN HTP context binary (contains both graphs above).
  // -----------------------------------------------------------------------
  qnn_aot_env.saveContext("context.0", bin_name.get());

  mllm::print("======================================================");
  mllm::print("DFlash target compilation completed!");
  mllm::print("Outputs:");
  mllm::print("  - ", output_prefix.get(), "_seq", kPrefillChunk, ".mir   (DFlash prefill graph, contains hidden taps)");
  if (!prefill_only.isSet()) {
    for (int verify_chunk : verify_chunks) {
      mllm::print("  - ", output_prefix.get(), "_seq", verify_chunk, ".mir   (DFlash verify graph, contains hidden taps)");
    }
  }
  mllm::print("  - ", bin_name.get(), "                       (QNN HTP context)");
  if (!prefill_only.isSet()) {
    mllm::print("DFlash hidden tap layer ids: [",
                dflash::kDFlashTargetLayerIds[0], ", ",
                dflash::kDFlashTargetLayerIds[1], ", ",
                dflash::kDFlashTargetLayerIds[2], ", ",
                dflash::kDFlashTargetLayerIds[3], ", ",
                dflash::kDFlashTargetLayerIds[4], "]");
    mllm::print("Block size (verify N): ", verify_chunks.front());
    if (verify_chunks.size() > 1) {
      mllm::print("Additional verify seq count: ", static_cast<int>(verify_chunks.size() - 1));
    }
  }
  if (argmax_output.isSet()) {
    mllm::print("Target logits output replaced by greedy argmax token ids.");
  }
  if (no_lm_head.isSet()) {
    mllm::print("Target lm_head removed: output[0] is final hidden for standalone lm_head.");
  }
  if (packed_hidden_output.isSet()) {
    mllm::print("DFlash hidden taps output replaced by one packed hidden tensor",
                packed_hidden_verify_only.isSet() ? " (verify graph only)." : ".");
    mllm::print("Packed hidden tap count: ", packed_tap_limit);
    if (packed_hidden_raw.isSet()) {
      mllm::print("Debug mode: packed hidden uses raw hidden taps without QDQ.");
    }
    if (packed_hidden_fp16.isSet()) {
      mllm::print("Debug mode: packed hidden dequantizes/casts each tap to fp16 before concat.");
    }
    if (packed_hidden_no_view.isSet()) {
      mllm::print("Debug mode: packed hidden final view/reshape is disabled.");
    }
  }
  if (layer0_output_tap.isSet()) {
    mllm::print("Debug mode: layer0 decoder output is appended as an extra graph output.");
  }
  if (layer0_fine_taps.isSet()) {
    mllm::print("Debug mode: layer0 fine-grained internal taps are appended as extra graph outputs.");
  }
  if (multi_layer_qk_taps.isSet()) {
    mllm::print("Debug mode: multi-layer QK sentinel taps are appended as extra graph outputs.");
  }
  if (kv_uint16_cache.isSet()) {
    mllm::print("Debug mode: target KV cache graph IO uses UInt16PerTensorAsy.");
  }
  mllm::print("======================================================");
});
