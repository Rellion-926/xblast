#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

inline void extendEagleRope(const mllm::ParameterFile::ptr_t& parameters,
                            const mllm::models::qwen3::Qwen3Config& config) {
  const char* requested = std::getenv("XBLAST_EAGLE_ROPE_ROWS");
  if (!requested) return;
  const int rows = std::stoi(requested);
  if (rows < 1 || rows > config.max_position_embeddings) {
    throw std::invalid_argument("RoPE rows exceed model position range");
  }
  for (const auto& kind : {"sin", "cos"}) {
    const std::string name = std::string("model.mllm_max_") + kind + "_embedding";
    const std::string encoding = std::string("model.") + kind + "_embedding_input_qdq.fake_quant.";
    auto previous = parameters->pull(name);
    const auto shape = previous.shape();
    if (shape.size() != 3 || shape[0] != 1 || shape[2] != config.head_dim) {
      throw std::runtime_error("Unexpected RoPE tensor shape");
    }
    const int old_rows = shape[1];
    if (rows <= old_rows) continue;
    const float scale = parameters->pull(encoding + "scale").ptr<float>()[0];
    const int32_t zero = parameters->pull(encoding + "zero_point").ptr<int32_t>()[0];
    if (!(scale > 0.f)) throw std::runtime_error("Invalid RoPE quantization scale");
    auto extended = mllm::Tensor::empty({1, rows, config.head_dim}, mllm::kUInt16, mllm::kCPU).alloc();
    auto* output = extended.ptr<uint16_t>();
    std::memcpy(output, previous.ptr<uint16_t>(), size_t(old_rows) * config.head_dim * sizeof(uint16_t));
    for (int position = old_rows; position < rows; ++position) {
      for (int dimension = 0; dimension < config.head_dim; ++dimension) {
        const int frequency = dimension % (config.head_dim / 2);
        const float inverse = 1.f / std::pow(float(config.rope_theta), 2.f * frequency / config.head_dim);
        const float angle = float(position) * inverse;
        const float value = std::string(kind) == "sin" ? std::sin(angle) : std::cos(angle);
        output[size_t(position) * config.head_dim + dimension] =
            uint16_t(std::clamp(std::nearbyint(value / scale + float(zero)), 0.f, 65535.f));
      }
    }
    if (std::memcmp(output, previous.ptr<uint16_t>(), size_t(old_rows) * config.head_dim * sizeof(uint16_t))) {
      throw std::runtime_error("RoPE prefix preservation failed");
    }
    parameters->remove(name);
    parameters->push(name, extended.setMemType(mllm::kParamsNormal).setName(name));
    mllm::print("Extended {} from {} to {} rows, preserving the original quantized prefix", name, old_rows, rows);
  }
}
