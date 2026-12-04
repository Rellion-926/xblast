#include "dflash/sustained_run.hpp"
#include "dflash/ablation_profile.hpp"
#include <set>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dflash/qwen3_tokenizer.hpp"
#include "dflash/request_history.hpp"
#include "dflash/request_resources.hpp"
#include "dflash/decode_resource_adapter.hpp"
#include "dflash/draft_lifecycle.hpp"
#include "dflash/output_boundary.hpp"
#include "dflash/runtime_session.hpp"
#include "dflash/state_workspace.hpp"

namespace {

using dflash::TensorBuffer;
using Clock = std::chrono::steady_clock;
constexpr int kVocab = 151936;
constexpr int kDraftVocab = 32000;
constexpr int kHeads = 8;
constexpr int kDim = 128;
constexpr int kContext = 1024;
constexpr int kPrefill = 32;
constexpr int kLayers = 28;
constexpr int64_t kPad = 151669;

enum class TreeMode { kChain, kSiblings, kBranch };

double milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <typename Value>
std::vector<Value> readArray(const std::string& path, size_t count) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto bytes = static_cast<std::streamsize>(count * sizeof(Value));
  if (!input || input.tellg() != bytes) throw std::runtime_error("Unexpected file size: " + path);
  input.seekg(0);
  std::vector<Value> values(count);
  if (!input.read(reinterpret_cast<char*>(values.data()), bytes)) throw std::runtime_error("Read failed: " + path);
  return values;
}

std::string readText(const std::string& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot open " + path);
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

struct Options {
  std::string prefill, verify, narrow, draft, catchup, embedding, mapping, tokenizer, manifest;
  int hidden = 1024;
  int prefill_width = kPrefill;
  int width = 4;
  int candidates = 3;
  int maximum = 32;
  int prefix = 0;
  bool target_slots = true;
  bool draft_slots = true;
  bool target_ring = false;
  bool release_draft = false;
  bool prefix_token = false;
  bool raw_tokens = false;
  bool session = false;
  TreeMode tree = TreeMode::kChain;
};

Options parse(int count, char** args) {
  Options opts;
  for (int index = 1; index < count; index += 2) {
    if (index + 1 == count) throw std::invalid_argument("Missing option value");
    const std::string flag = args[index], value = args[index + 1];
    if (flag == "--prefill") opts.prefill = value;
    else if (flag == "--verify") opts.verify = value;
    else if (flag == "--narrow") opts.narrow = value;
    else if (flag == "--draft") opts.draft = value;
    else if (flag == "--catchup") opts.catchup = value;
    else if (flag == "--target-ring") opts.target_ring = value == "1";
    else if (flag == "--release-draft") opts.release_draft = value == "1";
    else if (flag == "--prefix-token") opts.prefix_token = value == "1";
    else if (flag == "--raw-tokens") opts.raw_tokens = value == "1";
    else if (flag == "--session") opts.session = value == "1";
    else if (flag == "--tree") {
      if (value == "chain") opts.tree = TreeMode::kChain;
      else if (value == "siblings") opts.tree = TreeMode::kSiblings;
      else if (value == "branch") opts.tree = TreeMode::kBranch;
      else throw std::invalid_argument("--tree expects chain, siblings, or branch");
    }
    else if (flag == "--embedding") opts.embedding = value;
    else if (flag == "--mapping") opts.mapping = value;
    else if (flag == "--tokenizer") opts.tokenizer = value;
    else if (flag == "--manifest") opts.manifest = value;
    else if (flag == "--hidden") opts.hidden = std::stoi(value);
    else if (flag == "--prefill-width") opts.prefill_width = std::stoi(value);
    else if (flag == "--width") opts.width = std::stoi(value);
    else if (flag == "--candidates") opts.candidates = std::stoi(value);
    else if (flag == "--max-new") opts.maximum = std::stoi(value);
    else if (flag == "--prefix") opts.prefix = std::stoi(value);
    else if (flag == "--target-slots") opts.target_slots = value == "1";
    else if (flag == "--draft-slots") opts.draft_slots = value == "1";
    else throw std::invalid_argument("Unknown option: " + flag);
  }
  if (opts.prefill.empty() || opts.verify.empty() || opts.tokenizer.empty() || opts.manifest.empty() ||
      opts.maximum < 1 || (opts.hidden != 1024 && opts.hidden != 2048) ||
      (opts.width < 1 || opts.width > 4) ||
      (opts.prefill_width != 1 && opts.prefill_width != 4 && opts.prefill_width != kPrefill) ||
      opts.candidates < 0 || opts.candidates >= opts.width || opts.prefix < 0 ||
      (opts.session && (opts.prefix || !opts.raw_tokens)) ||
      (!opts.prefix_token && opts.prefix % opts.prefill_width != 0) || opts.prefix >= kContext - opts.prefill_width ||
      (opts.candidates && (opts.draft.empty() || opts.embedding.empty() || opts.mapping.empty()))) {
    throw std::invalid_argument("Invalid Eagle input or model geometry");
  }
  if (opts.tree != TreeMode::kChain && (opts.width != 4 || opts.candidates == 0)) {
    throw std::invalid_argument("Eagle tree requires S4 verify and at least one candidate");
  }
  return opts;
}

std::string onlyGraph(dflash::QnnRuntime& runtime, const std::string& path) {
  if (!runtime.open() || !runtime.loadContextBinary(path)) throw std::runtime_error("Context load failed: " + path);
  const auto graphs = runtime.graphNames();
  if (graphs.size() != 1) throw std::runtime_error("Expected one graph: " + path);
  return graphs.front();
}

class Target {
 public:
  Target(const std::string& path, int width, int hidden, const Target* context_owner = nullptr,
         const dflash::QnnRuntime* backend_owner = nullptr, bool release = false, int context = kContext)
      : runtime_(context_owner ? context_owner->runtime_ : std::make_shared<dflash::QnnRuntime>(release, backend_owner)),
        arena_(context_owner ? context_owner->arena_ : std::make_shared<dflash::PersistentStateArena>(
            *runtime_, dflash::ArenaBackend::kRegisteredSlots)),
        width_(width), hidden_(hidden) {
    if (!context_owner && (!runtime_->open() || !runtime_->loadContextBinary(path))) {
      throw std::runtime_error("Context load failed: " + path);
    }
    const auto graph_name = "model.0.s" + std::to_string(width);
    if (!session.init(*runtime_, *arena_, graph_name, graph_name, kLayers)) {
      throw std::runtime_error("Target session setup failed");
    }
    const auto& bindings = session.binding();
    if (session.inputs().at(bindings.attention_mask).bytes() != size_t(width) * context * sizeof(uint16_t) ||
        dflash::qnnDtypeSize(session.inputs().at(bindings.past_key_inputs.at(0)).desc.dtype) != sizeof(uint16_t)) {
      throw std::runtime_error("Target width or cache dtype mismatch: " + path);
    }
  }

  dflash::PersistentStateArena& arena() { return *arena_; }
  const dflash::QnnRuntime* backendOwnerForSharing() const { return runtime_->backendOwnerForSharing(); }

  std::vector<dflash::TensorDesc> pastDescriptors() {
    std::vector<dflash::TensorDesc> descriptors;
    for (const auto* indices : {&session.binding().past_key_inputs, &session.binding().past_value_inputs}) {
      for (size_t index : *indices) descriptors.push_back(session.inputs().at(index).desc);
    }
    return descriptors;
  }

  void beginRequest() {
    graph_ms = 0;
    mask_past_ = -1;
  }

  void sharePastWith(Target& verify) {
    for (int layer = 0; layer < kLayers; ++layer) {
      const auto& prefill_binding = session.binding();
      const auto& verify_binding = verify.session.binding();
      share(prefill_binding.past_key_inputs.at(layer), verify, verify_binding.past_key_inputs.at(layer));
      share(prefill_binding.past_value_inputs.at(layer), verify, verify_binding.past_value_inputs.at(layer));
    }
  }

  void bind(dflash::KvCacheManager<uint16_t>& cache, bool preserve = false) {
    auto& input = session.inputs();
    auto& output = session.outputs();
    const auto& binding = session.binding();
    auto bind_storage = [](dflash::KvStorage<uint16_t>& storage, TensorBuffer& buffer, bool copy) {
      storage.bindExternal(reinterpret_cast<uint16_t*>(buffer.host.data()), buffer.bytes() / sizeof(uint16_t), copy);
    };
    for (int layer = 0; layer < kLayers; ++layer) {
      auto& storage = cache.layers().at(layer);
      bind_storage(storage.key_in, input.at(binding.past_key_inputs.at(layer)), preserve);
      bind_storage(storage.value_in, input.at(binding.past_value_inputs.at(layer)), preserve);
      bind_storage(storage.key_out, output.at(binding.present_key_outputs.at(layer)), false);
      bind_storage(storage.value_out, output.at(binding.present_value_outputs.at(layer)), false);
    }
  }

  void execute(dflash::KvCacheManager<uint16_t>& cache, std::vector<int64_t> tokens, int position,
               bool prefill, std::vector<int32_t> parents = {}) {
    ablation::Scope input_scope(ablation::Auxiliary);
    tokens.resize(width_, kPad);
    session.fillCacheInputs(cache);
    const int past = prefill ? position : cache.visibleTokens(position);
    if (parents.empty()) {
      session.fillBlock(tokens, position, width_);
      if (ablation::flag("XBLAST_ABLATION_AUX_OFF") || past != mask_past_) {
        if (prefill) session.fillPrefillAttention(width_, past);
        else session.fillVerifyAttention(width_, past);
        mask_past_ = past;
      }
    } else {
      std::vector<int32_t> positions(width_, position);
      for (size_t row = 1; row < parents.size(); ++row) {
        positions[row] = positions[parents[row]] + 1;
      }
      parents.resize(width_, -1);
      const auto& binding = session.binding();
      dflash::fillInt32Buffer(session.inputs().at(binding.input_ids),
                             std::vector<int32_t>(tokens.begin(), tokens.end()));
      dflash::fillInt32Buffer(session.inputs().at(binding.position_ids), positions);
      dflash::fillAttentionMaskBuffer(session.inputs().at(binding.attention_mask), parents, width_, past);
      mask_past_ = -1;
    }
    uint64_t input_digest = 14695981039346656037ULL;
    if (std::getenv("XBLAST_EAGLE_TRACE")) {
      for (const auto& input : session.inputs()) {
        for (uint8_t value : input.host) input_digest = (input_digest ^ value) * 1099511628211ULL;
      }
    }
    const auto start = Clock::now();
    if (!session.execute()) {
      throw std::runtime_error("Target graph failed at position " + std::to_string(position) +
                               ", visible past " + std::to_string(past) +
                               ", width " + std::to_string(width_));
    }
    graph_ms += milliseconds(start);
    session.fillCacheOutputs(cache);
    if (std::getenv("XBLAST_EAGLE_TRACE")) {
      uint64_t digest = 14695981039346656037ULL;
      for (const auto& output : session.outputs()) {
        for (uint8_t value : output.host) digest = (digest ^ value) * 1099511628211ULL;
      }
      std::cout << "[trace] position=" << position << " width=" << width_ << " input_hash=" << input_digest
                << " output_hash=" << digest;
      for (int row = 0; row < width_; ++row) std::cout << " top" << row << "=" << argmax(row);
      std::cout << '\n';
    }
  }

  int64_t argmax(int row) const {
    return dflash::argmaxTensorAtRaw(session.outputs().at(session.binding().logits_output), row, kVocab);
  }

  const uint8_t* feature(int row) const {
    const auto& extras = session.binding().extra_outputs;
    if (extras.size() != 1) throw std::runtime_error("Eagle requires a single packed feature output");
    const auto& source = session.outputs().at(extras.front());
    if (source.desc.dtype != QNN_DATATYPE_FLOAT_16 || source.bytes() != size_t(width_) * hidden_ * 3 * 2) {
      throw std::runtime_error("Eagle Target feature geometry mismatch");
    }
    return source.host.data() + size_t(row) * 3 * hidden_ * sizeof(uint16_t);
  }

  double graph_ms = 0;

 private:
  void share(size_t dest_index, Target& verify, size_t source_index) {
    auto& destination = session.inputs().at(dest_index);
    const auto& source = verify.session.inputs().at(source_index);
    auto view = dflash::sharePastInput(*runtime_, destination, *verify.runtime_, source);
    if (shared_past_indices_.count(dest_index)) runtime_->releaseSharedView(destination);
    destination = std::move(view);
    shared_past_indices_.insert(dest_index);
  }

  std::shared_ptr<dflash::QnnRuntime> runtime_;
  std::shared_ptr<dflash::PersistentStateArena> arena_;
  dflash::TargetGraphSession session;
  int width_;
  int hidden_;
  int mask_past_ = -1;
  std::set<size_t> shared_past_indices_;
};

TensorBuffer& namedBuffer(std::vector<TensorBuffer>& buffers, const char* name) {
  const auto found = std::find_if(buffers.begin(), buffers.end(),
                                 [&](const TensorBuffer& buffer) { return buffer.desc.name == name; });
  if (found == buffers.end()) throw std::runtime_error(std::string("Missing Eagle tensor: ") + name);
  return *found;
}

struct DraftGraph {
  DraftGraph(const std::string& path, bool release, const dflash::QnnRuntime* backend_owner)
      : resources(release, dflash::ArenaBackend::kRegisteredSlots, backend_owner), graph(onlyGraph(resources.runtime, path)),
        buffers(resources.arena.acquire(graph, graph)) {}

  dflash::GraphResources resources;
  std::string graph;
  std::shared_ptr<dflash::GraphBufferSet> buffers;
};

class EagleDraft {
 public:
  struct History {
    std::vector<uint8_t> keys, values;
  };

  struct State {
    std::vector<uint8_t> keys, values;
    dflash::KvWindowState window;
  };

  explicit EagleDraft(const Options& opts)
      : opts_(opts), embedding_(readArray<uint16_t>(opts.embedding, size_t(kVocab) * opts.hidden)),
        mapping_(readArray<int32_t>(opts.mapping, kDraftVocab)), feature_bytes_(3 * opts.hidden * sizeof(uint16_t)) {
    for (int token : mapping_) {
      if (token < 0 || token >= kVocab) throw std::invalid_argument("Invalid Eagle vocabulary mapping");
    }
    workspace_.reuse_requests = !ablation::flag("XBLAST_ABLATION_AUX_OFF");
    rope_geometry_.head_dim = kDim;
    rope_geometry_.rope_theta = 1000000.f;
  }

  bool loaded() const { return step_ != nullptr; }

  size_t backingBytes() const {
    return (step_ ? step_->resources.arena.stats().backing_bytes : 0) +
           (catchup_ ? catchup_->resources.arena.stats().backing_bytes : 0);
  }

  int64_t position() const { return window_.committedEnd(); }

  void load(const dflash::QnnRuntime* backend_owner, bool releasable) {
    if (step_) return;
    step_ = std::make_unique<DraftGraph>(opts_.draft, releasable, backend_owner);
    if (!opts_.catchup.empty()) {
      catchup_ = std::make_unique<DraftGraph>(opts_.catchup, releasable, backend_owner);
    }
    auto& key = input(*step_, "past_key");
    auto& value = input(*step_, "past_value");
    element_bytes_ = dflash::qnnDtypeSize(key.desc.dtype);
    row_bytes_ = kDim * element_bytes_;
    if (row_bytes_ == 0 || key.bytes() % (kHeads * row_bytes_) != 0) throw std::runtime_error("Bad Draft cache geometry");
    capacity_ = key.bytes() / (kHeads * row_bytes_);
    if (capacity_ <= 3 || value.bytes() != key.bytes() ||
        key.desc.dtype != QNN_DATATYPE_FLOAT_16 || value.desc.dtype != key.desc.dtype ||
        input(*step_, "previous").desc.dtype != QNN_DATATYPE_FLOAT_16 ||
        output(*step_, "next_hidden").desc.dtype != QNN_DATATYPE_FLOAT_16 ||
        input(*step_, "previous").bytes() != output(*step_, "next_hidden").bytes()) {
      throw std::runtime_error("Incompatible Eagle cache buffers");
    }
    validateGraph(*step_, 1);
    if (catchup_) validateGraph(*catchup_, kCatchupWidth);
    window_.configure(capacity_);
    mask_.resize(capacity_ + 1);
    if (!opts_.draft_slots) {
      staged_.keys.resize(key.bytes());
      staged_.values.resize(value.bytes());
    }
  }

  void release() {
    catchup_.reset();
    step_.reset();
  }

  void resetCounts() {
    workspace_.beginRequest();
    mask_valid_ = -1;
    graph_ms = 0;
    graph_calls = 0;
    batch_calls = 0;
    batch_rows = 0;
    copy_bytes = 0;
    catchup_compared_ = false;
  }

  void reset() {
    step_->resources.arena.resetRequest();
    if (catchup_) catchup_->resources.arena.resetRequest();
    window_.reset();
    resetCounts();
    std::memset(keys(), 0, input(*step_, "past_key").bytes());
    std::memset(values(), 0, input(*step_, "past_value").bytes());
  }

  State snapshot() {
    State state;
    state.window = window_;
    const int rows = window_.validTokens();
    state.keys.resize(rows * row_bytes_ * kHeads);
    state.values.resize(state.keys.size());
    for (int row = 0; row < rows; ++row) {
      transferRow(row, state.keys.data() + row * kHeads * row_bytes_,
                  state.values.data() + row * kHeads * row_bytes_, false);
    }
    return state;
  }

  void restore(const State& state) {
    window_ = state.window;
    for (int row = 0; row < window_.validTokens(); ++row) {
      for (int head = 0; head < kHeads; ++head) {
        const size_t source = (row * kHeads + head) * row_bytes_;
        const size_t destination = (head * capacity_ + row) * row_bytes_;
        std::memcpy(keys() + destination, state.keys.data() + source, row_bytes_);
        std::memcpy(values() + destination, state.values.data() + source, row_bytes_);
      }
    }
  }

  void captureHistory(History& history, int end) {
    const size_t bytes = kHeads * row_bytes_;
    const int begin = history.keys.size() / bytes;
    if (begin < window_.origin() || end > window_.committedEnd() || begin > end) {
      throw std::runtime_error("Draft history capture is outside the resident window");
    }
    history.keys.resize(size_t(end) * bytes);
    history.values.resize(history.keys.size());
    for (int row = begin; row < end; ++row) {
      transferRow(row % capacity_, history.keys.data() + size_t(row) * bytes,
                  history.values.data() + size_t(row) * bytes, false);
    }
  }

  size_t restoreHistory(const History& history, int end) {
    const size_t bytes = kHeads * row_bytes_;
    if (end < 0 || size_t(end) * bytes > history.keys.size() || history.values.size() != history.keys.size()) {
      throw std::runtime_error("Draft snapshot does not cover the matched prefix");
    }
    window_.reset();
    for (int position = 0; position < end; position += capacity_) {
      window_.apply(window_.planAppend(std::min(capacity_, end - position)));
    }
    for (int row = std::max(0, end - capacity_); row < end; ++row) {
      for (int head = 0; head < kHeads; ++head) {
        const size_t source = (size_t(row) * kHeads + head) * row_bytes_;
        const size_t destination = (size_t(head) * capacity_ + row % capacity_) * row_bytes_;
        std::memcpy(keys() + destination, history.keys.data() + source, row_bytes_);
        std::memcpy(values() + destination, history.values.data() + source, row_bytes_);
      }
    }
    return size_t(window_.validTokens()) * bytes * 2;
  }

  State checkpoint(int count) {
  ablation::Scope ablation_scope(ablation::KV);
    State state;
    state.window = window_;
    if (window_.planAppend(count).evicted_count == 0) return state;
    state.keys.resize(count * kHeads * row_bytes_);
    state.values.resize(state.keys.size());
    for (int index = 0; index < count; ++index) {
      transferRow(ablation::flag("XBLAST_ABLATION_DRAFT_LINEAR") ? index : (window_.writeCursor() + index) % capacity_, state.keys.data() + index * kHeads * row_bytes_,
                  state.values.data() + index * kHeads * row_bytes_, false);
    }
    return state;
  }

  void rollback(State& checkpoint) {
  ablation::Scope ablation_scope(ablation::KV);
    const int count = checkpoint.keys.size() / (kHeads * row_bytes_);
    if (ablation::flag("XBLAST_ABLATION_DRAFT_LINEAR")) {
      const int dropped = window_.origin() - checkpoint.window.origin();
      if (dropped) for (auto* data : {keys(), values()}) for (int head=0;head<kHeads;++head) {
        const size_t n=(checkpoint.window.validTokens()-dropped)*row_bytes_;
        std::memmove(data+(head*capacity_+dropped)*row_bytes_,data+head*capacity_*row_bytes_,n);
        ablation::copied(ablation::KV,n);
      }
      for(int i=0;i<dropped;++i) transferRow(i,checkpoint.keys.data()+i*kHeads*row_bytes_,checkpoint.values.data()+i*kHeads*row_bytes_,true);
      window_=checkpoint.window;
      return;
    }
    for (int index = 0; index < count; ++index) {
      transferRow((checkpoint.window.writeCursor() + index) % capacity_, checkpoint.keys.data() + index * kHeads * row_bytes_,
                  checkpoint.values.data() + index * kHeads * row_bytes_, true);
    }
    window_ = checkpoint.window;
  }

  int64_t step(int64_t token, const uint8_t* feature, bool predict) {
  ablation::Scope ablation_scope(ablation::Auxiliary);
    fillRow(*step_, 0, window_.committedEnd(), token, feature);
    auto& feature_input = input(*step_, "feature");
    auto& previous = input(*step_, "previous");
    if (feature) {
      std::memset(previous.host.data(), 0, previous.bytes());
    } else {
      std::memset(feature_input.host.data(), 0, feature_input.bytes());
      dflash::copyFeatureRows(output(*step_, "next_hidden").host.data(), previous, 0, previous.bytes());
    }
    const int valid = window_.validTokens();
    if (ablation::flag("XBLAST_ABLATION_AUX_OFF") || valid != mask_valid_) {
      std::fill(mask_.begin(), mask_.end(), -10000.f);
      std::fill_n(mask_.begin(), valid, 0.f);
      mask_.back() = 0.f;
      dflash::fillFloatBuffer(input(*step_, "mask"), mask_);
      mask_valid_ = valid;
    }
    if (!opts_.draft_slots) {
      ablation::Scope staging_scope(ablation::Staging);
      ablation::copied(ablation::Staging, staged_.keys.size()+staged_.values.size());
      std::memcpy(input(*step_, "past_key").host.data(), keys(), staged_.keys.size());
      std::memcpy(input(*step_, "past_value").host.data(), values(), staged_.values.size());
      copy_bytes += staged_.keys.size() + staged_.values.size();
    }
    execute(*step_);
    append(*step_, 1, 1);
    return predict ? mapping_.at(dflash::argmaxTensorAtRaw(output(*step_, "draft_logits"), 0, kDraftVocab)) : -1;
  }

  void appendTopCandidates(std::vector<int64_t>& block, int count) {
    const auto& logits = output(*step_, "draft_logits");
    draft_scores_.resize(kDraftVocab);
    dflash::copyTensorRowToFloat(logits, 0, draft_scores_.data(), kDraftVocab);
    std::array<int, 3> indices{};
    std::array<float, 3> scores;
    scores.fill(-std::numeric_limits<float>::infinity());
    for (int token = 0; token < kDraftVocab; ++token) {
      const float score = draft_scores_[token];
      if (!(score > scores[count - 1])) continue;
      int rank = count - 1;
      while (rank > 0 && score > scores[rank - 1]) {
        scores[rank] = scores[rank - 1];
        indices[rank] = indices[rank - 1];
        --rank;
      }
      scores[rank] = score;
      indices[rank] = token;
    }
    for (int rank = 0; rank < count; ++rank) {
      if (scores[rank] == -std::numeric_limits<float>::infinity()) break;
      block.push_back(mapping_.at(indices[rank]));
    }
  }

  template <typename FeatureAt>
  void fillHistory(const int64_t* tokens, int count, FeatureAt featureAt) {
    if (!catchup_) {
      for (int index = 0; index < count; ++index) step(tokens[index], featureAt(index), false);
      return;
    }
    for (int offset = 0; offset < count; offset += kCatchupWidth) {
      const int rows = std::min(kCatchupWidth, count - offset);
      if (rows < kCatchupWidth) {
        for (auto& buffer : catchup_->buffers->inputs) {
          std::memset(buffer.host.data(), 0, buffer.bytes());
        }
      }
      for (int row = 0; row < rows; ++row) {
        fillRow(*catchup_, row, window_.committedEnd() + row, tokens[offset + row], featureAt(offset + row));
      }
      execute(*catchup_);
      if (std::getenv("XBLAST_EAGLE_COMPARE_CATCHUP") && !catchup_compared_) {
        size_t changed = 0, elements = 0;
        double max_abs = 0;
        for (int row = 0; row < rows; ++row) {
          fillRow(*step_, 0, window_.committedEnd() + row, tokens[offset + row], featureAt(offset + row));
          auto& previous = input(*step_, "previous");
          std::memset(previous.host.data(), 0, previous.bytes());
          std::vector<float> probe_mask(capacity_ + 1, -10000.f);
          probe_mask.back() = 0;
          dflash::fillFloatBuffer(input(*step_, "mask"), probe_mask);
          execute(*step_);
          for (const char* name : {"present_key", "present_value"}) {
            for (int head = 0; head < kHeads; ++head) {
              for (int dimension = 0; dimension < kDim; ++dimension) {
                const float single = dflash::readTensorValueAtRaw(output(*step_, name), head * kDim + dimension);
                const float batch = dflash::readTensorValueAtRaw(
                    output(*catchup_, name), (head * kCatchupWidth + row) * kDim + dimension);
                changed += single != batch;
                ++elements;
                max_abs = std::max(max_abs, std::abs(double(single) - batch));
              }
            }
          }
        }
        mask_valid_ = -1;
        catchup_compared_ = true;
        std::cout << "[catchup-compare] rows=" << rows << " changed=" << changed << " elements=" << elements
                  << " max_abs=" << max_abs << '\n';
      }
      append(*catchup_, kCatchupWidth, rows);
      ++batch_calls;
      batch_rows += rows;
    }
  }

  bool guardsOk() {
    return step_->resources.arena.validateGuards() && (!catchup_ || catchup_->resources.arena.validateGuards());
  }
  double graph_ms = 0;
  size_t graph_calls = 0;
  size_t batch_calls = 0;
  size_t batch_rows = 0;
  size_t copy_bytes = 0;

 private:
  static constexpr int kCatchupWidth = 16;

  static TensorBuffer& input(DraftGraph& graph, const char* name) {
    return namedBuffer(graph.buffers->inputs, name);
  }
  static TensorBuffer& output(DraftGraph& graph, const char* name) {
    return namedBuffer(graph.buffers->outputs, name);
  }
  uint8_t* keys() { return opts_.draft_slots ? input(*step_, "past_key").host.data() : staged_.keys.data(); }
  uint8_t* values() { return opts_.draft_slots ? input(*step_, "past_value").host.data() : staged_.values.data(); }

  void validateGraph(DraftGraph& graph, int width) {
    auto requireFp16 = [width](const TensorBuffer& buffer, size_t row_bytes) {
      if (buffer.desc.dtype != QNN_DATATYPE_FLOAT_16 || buffer.bytes() != width * row_bytes) {
        throw std::runtime_error("Incompatible Eagle tensor: " + buffer.desc.name);
      }
    };
    requireFp16(input(graph, "embedding"), opts_.hidden * sizeof(uint16_t));
    requireFp16(input(graph, "feature"), feature_bytes_);
    requireFp16(input(graph, "sine"), kDim * sizeof(uint16_t));
    requireFp16(input(graph, "cosine"), kDim * sizeof(uint16_t));
    for (const char* name : {"present_key", "present_value"}) {
      const auto& buffer = output(graph, name);
      requireFp16(buffer, kHeads * row_bytes_);
      if (buffer.desc.dims != std::vector<uint32_t>{kHeads, static_cast<uint32_t>(width), kDim}) {
        throw std::runtime_error("Invalid Eagle present-KV layout");
      }
    }
  }

  void fillRow(DraftGraph& graph, int row, int64_t position, int64_t token, const uint8_t* feature) {
  ablation::Scope ablation_scope(ablation::Auxiliary);
    if (token < 0 || token >= kVocab) throw std::out_of_range("Draft embedding token");
    auto& embeddings = input(graph, "embedding");
    const size_t embedding_bytes = opts_.hidden * sizeof(uint16_t);
    std::memcpy(embeddings.host.data() + row * embedding_bytes, embedding_.data() + token * opts_.hidden, embedding_bytes);
    if (feature) dflash::copyFeatureRows(feature, input(graph, "feature"), row * feature_bytes_, feature_bytes_);
    for (const bool sine : {true, false}) {
      std::vector<float> rebuilt;
      if (ablation::flag("XBLAST_ABLATION_AUX_OFF")) rebuilt=dflash::buildRopeForPositions(position,1,kDim,sine,rope_geometry_.rope_theta);
      const auto* values = ablation::flag("XBLAST_ABLATION_AUX_OFF") ? rebuilt.data() : workspace_.ropeRow(position, sine, rope_geometry_);
      dflash::writeFloatBufferRange(input(graph, sine ? "sine" : "cosine"), row * kDim, values, kDim);
    }
  }

  void execute(DraftGraph& graph) {
    const auto start = Clock::now();
    if (!graph.resources.runtime.execute(graph.graph, graph.buffers->inputs, graph.buffers->outputs)) {
      throw std::runtime_error("Eagle Draft execution failed");
    }
    graph_ms += milliseconds(start);
    ++graph_calls;
  }

  void append(DraftGraph& graph, int width, int rows) {
  ablation::Scope ablation_scope(ablation::KV);
    const auto plan = window_.planAppend(rows);
    const auto* present_key = output(graph, "present_key").host.data();
    const auto* present_value = output(graph, "present_value").host.data();
    for (int head = 0; head < kHeads; ++head) {
      const size_t source = head * width * row_bytes_;
      const size_t destination = head * capacity_ * row_bytes_;
      if (ablation::flag("XBLAST_ABLATION_DRAFT_LINEAR")) {
        const size_t retained=window_.validTokens()-plan.evicted_count;
        for(auto* data : {keys(),values()}) if(plan.evicted_count) {
          std::memmove(data+destination,data+destination+plan.evicted_count*row_bytes_,retained*row_bytes_);
          ablation::copied(ablation::KV,retained*row_bytes_);
        }
        std::memcpy(keys()+destination+retained*row_bytes_,present_key+source,rows*row_bytes_);
        std::memcpy(values()+destination+retained*row_bytes_,present_value+source,rows*row_bytes_);
      } else {
        dflash::copyKvRows(keys() + destination, present_key + source, row_bytes_, plan);
        dflash::copyKvRows(values() + destination, present_value + source, row_bytes_, plan);
      }
      ablation::copied(ablation::KV,2*rows*row_bytes_);
    }
    window_.apply(plan);
  }

  void transferRow(int slot, uint8_t* key, uint8_t* value, bool write) {
    for (int head = 0; head < kHeads; ++head) {
      uint8_t* past_key = keys() + (head * capacity_ + slot) * row_bytes_;
      uint8_t* past_value = values() + (head * capacity_ + slot) * row_bytes_;
      uint8_t* row_key = key + head * row_bytes_;
      uint8_t* row_value = value + head * row_bytes_;
      if (write) {
        std::memcpy(past_key, row_key, row_bytes_);
        std::memcpy(past_value, row_value, row_bytes_);
      } else {
        std::memcpy(row_key, past_key, row_bytes_);
        std::memcpy(row_value, past_value, row_bytes_);
      }
    }
  }

  const Options& opts_;
  std::unique_ptr<DraftGraph> step_, catchup_;
  std::vector<uint16_t> embedding_;
  std::vector<int32_t> mapping_;
  size_t feature_bytes_;
  size_t element_bytes_ = 0, row_bytes_ = 0;
  int capacity_ = 0, mask_valid_ = -1;
  std::vector<float> draft_scores_;
  bool catchup_compared_ = false;
  dflash::KvWindowState window_;
  dflash::StateWorkspace workspace_;
  dflash::DraftTensorGeometry rope_geometry_;
  State staged_;
  std::vector<float> mask_;
};

struct Prefix {
  std::vector<int64_t> tokens;
  dflash::KvCacheManager<uint16_t>::Snapshot target;
  EagleDraft::State draft;
  std::vector<uint8_t> feature;
  int64_t next = 0;
  EagleDraft::History draft_history;
  std::vector<uint8_t> features;
  std::vector<int64_t> next_tokens;

  size_t bytes() const {
    return target.bytes + draft.keys.size() + draft.values.size() +
           draft_history.keys.size() + draft_history.values.size() +
           feature.size() + features.size() + (tokens.size() + next_tokens.size()) * sizeof(int64_t);
  }
};

void run(const Options& opts) {
  const auto load_start = Clock::now();
  const bool stop_at_eos = std::getenv("XBLAST_STOP_AT_EOS") != nullptr;
  dflash::RequestResources resources;
  dflash::DecodeResourceAdapter pressure(opts.narrow.empty() ? 3 : 4);
  const bool adaptive = pressure.enabled();
  if (adaptive && (opts.prefill == opts.verify || !opts.target_slots ||
                   resources.enabled() || opts.release_draft || opts.candidates == 0)) {
    throw std::invalid_argument("Decode pressure requires separate Eagle Target graphs and persistent slots");
  }
  const bool releasable = opts.release_draft || resources.enabled() || adaptive;
  if (releasable && opts.candidates) setenv("XBLAST_KEEP_QNN_LIBRARIES", "1", 1);
  auto prefill_owner = std::make_unique<Target>(opts.prefill, opts.prefill_width, opts.hidden, nullptr, nullptr, adaptive);
  auto* prefill = prefill_owner.get();
  const bool same_context = opts.prefill == opts.verify;
  std::unique_ptr<Target> separate_verify;
  if (!same_context || opts.prefill_width != opts.width) {
    separate_verify = std::make_unique<Target>(opts.verify, opts.width, opts.hidden,
                                                same_context ? prefill : nullptr,
                                                adaptive ? nullptr : prefill->backendOwnerForSharing(), adaptive);
  }
  auto* verify = separate_verify ? separate_verify.get() : prefill;
  if (opts.target_slots && separate_verify) prefill->sharePastWith(*verify);
  int physical_width = opts.width;
  const auto wide_past = adaptive ? verify->pastDescriptors() : std::vector<dflash::TensorDesc>{};
  dflash::DraftLifecycle<std::unique_ptr<EagleDraft>> draft_worker;
  dflash::DraftLifecycle<int> cold_worker;
  std::unique_ptr<EagleDraft> draft_owner;
  if (opts.candidates) {
    draft_owner = std::make_unique<EagleDraft>(opts);
    if (!releasable) draft_owner->load(prefill->backendOwnerForSharing(), false);
  }
  dflash::Qwen3Tokenizer tokenizer;
  if (!tokenizer.load(opts.tokenizer)) throw std::runtime_error("Tokenizer setup failed");
  std::ifstream manifest(opts.manifest);
  if (!manifest) throw std::runtime_error("Cannot open request manifest");
  std::cout << "[setup] load_ms=" << milliseconds(load_start) << '\n';
  Prefix prefix;
  std::unique_ptr<dflash::KvCacheManager<uint16_t>> session_target;
  dflash::SessionDraftState<EagleDraft::State> session_draft;
  int session_end = 0;
  int64_t reuse_last_emitted = -1;
  const size_t feature_bytes = 3 * opts.hidden * sizeof(uint16_t);
  std::vector<uint8_t> last_feature(opts.candidates ? feature_bytes : 0);
  dflash::DraftReplayRows<EagleDraft::State> replay(feature_bytes);
  std::string path;
  while (std::getline(manifest, path)) {
    if (path.empty()) continue;
    if (!sustained::instance().next()) break;
    std::vector<int64_t> prompt;
    if (opts.raw_tokens) {
      std::istringstream stream(readText(path));
      int64_t token = 0;
      while (stream >> token) prompt.push_back(token);
      if (!stream.eof()) throw std::runtime_error("Malformed raw token input");
    } else {
      prompt = tokenizer.encodeChatPrompt(readText(path));
    }
    if (opts.session && std::getenv("XBLAST_REUSE_CHAT_SUFFIX") && !prompt.empty() &&
        prompt.front() == 151645 && reuse_last_emitted == prompt.front()) prompt.erase(prompt.begin());
    if (prompt.empty() || prompt.size() >= size_t(kContext - opts.prefill_width)) {
      throw std::runtime_error("Prompt exceeds prefill window");
    }
    if (std::any_of(prompt.begin(), prompt.end(), [](int64_t token) { return token < 0 || token >= kVocab; })) {
      throw std::runtime_error("Input token is outside the vocabulary");
    }
    const auto request_start = Clock::now();
    pressure.setPrefillNeeded(!opts.session && manifest.peek() != std::ifstream::traits_type::eof());
    if (adaptive && cold_worker.finishRelease() && pressure.pending() == dflash::ResourceAction::ReleaseCold) {
      pressure.complete(true, 0, physical_width);
    }
    if (adaptive && draft_worker.finishRelease() && pressure.pending() == dflash::ResourceAction::ReleaseDraft) {
      pressure.complete(true, 0, physical_width);
    }
    if (adaptive && !(opts.session && session_end) && !prefill_owner && !cold_worker.busy() && pressure.level() < 2 && pressure.loadAllowed(true)) {
      prefill_owner = std::make_unique<Target>(opts.prefill, opts.prefill_width, opts.hidden, nullptr, nullptr, true);
      prefill = prefill_owner.get();
      prefill->sharePastWith(*verify);
    }
    const auto decision = resources.begin(opts.session, prefix.bytes());
    const bool allow_initial_draft = !adaptive || (pressure.allowsDraft() && draft_owner && (draft_owner->loaded() || pressure.loadAllowed()));
    if (!decision.keep_prefix || !pressure.allowsCaches() || !allow_initial_draft) prefix = Prefix();
    const bool release_draft = opts.release_draft || decision.release_draft;
    auto* draft = decision.target_only || !allow_initial_draft ? nullptr : draft_owner.get();
    size_t released_arena_bytes = 0, session_snapshot_bytes = 0;
    double draft_release_ms = 0;
    auto releaseDraft = [&] {
      if (!draft_owner || !draft_owner->loaded()) return;
      const auto start = Clock::now();
      released_arena_bytes += draft_owner->backingBytes();
      draft_owner->release();
      draft_release_ms += milliseconds(start);
    };
    if (decision.target_only) releaseDraft();
    int matched_rows = 0;
    if (opts.prefix_token) {
      matched_rows = static_cast<int>(dflash::commonTokenPrefix(prompt, prefix.tokens));
    } else if (!prefix.tokens.empty() && prompt.size() >= prefix.tokens.size() &&
               std::equal(prefix.tokens.begin(), prefix.tokens.end(), prompt.begin())) {
      matched_rows = prefix.tokens.size();
    }
    const bool hit = matched_rows > 0;
    const int snapshot_rows = (!adaptive || (draft && prefill)) && decision.keep_prefix && pressure.allowsCaches()
        ? std::min(opts.prefix, int(prompt.size())) : 0;
    dflash::AotModelConfig config;
    config.num_layers = kLayers;
    config.num_heads = kHeads;
    config.head_dim = kDim;
    config.max_cache_len = kContext - std::min(opts.width, opts.prefill_width);
    config.max_ar_len = std::max(opts.width, opts.prefill_width);
    const int session_rows = opts.session ? session_end : 0;
    const bool wide_session = session_rows && prefill && !adaptive && opts.target_slots &&
        ablation::flag("XBLAST_SESSION_WIDE") && prompt.size() >= 16 &&
        session_rows + prompt.size() <= size_t(kContext - opts.prefill_width) &&
        session_target && session_target->canExportUnwrappedPrefix(session_rows);
    const bool use_prefill = (!session_rows || wide_session) && prefill;
    const int ingest_width = use_prefill ? opts.prefill_width : physical_width;
    if (!use_prefill && adaptive) config.fixed_cache_capacity = kContext - opts.width;
    auto target_owner = std::move(session_target);
    if (!target_owner) {
      target_owner = std::make_unique<dflash::KvCacheManager<uint16_t>>(config);
      if (opts.target_slots) {
        (use_prefill ? prefill : verify)->bind(*target_owner);
        target_owner->initBoundInputs(ingest_width);
      } else target_owner->init(ingest_width);
      if (prefill) prefill->arena().resetRequest();
      if (!prefill || &verify->arena() != &prefill->arena()) verify->arena().resetRequest();
    }
    double session_handoff_ms = 0;
    size_t session_handoff_bytes = 0;
    std::unique_ptr<dflash::KvCacheManager<uint16_t>> wide_target;
    if (wide_session) {
      const auto start = Clock::now();
      wide_target = std::make_unique<dflash::KvCacheManager<uint16_t>>(config);
      prefill->bind(*wide_target);
      session_handoff_bytes += wide_target->importUnwrappedPrefix(*target_owner, session_rows, opts.prefill_width, false);
      session_handoff_ms += milliseconds(start);
    }
    auto& target = wide_session ? *wide_target : *target_owner;
    auto& ingest = *(use_prefill ? prefill : verify);
    if (prefill) prefill->beginRequest();
    verify->beginRequest();
    if (!opts.session || !session_rows) replay.reset();
    double draft_load_ms = 0;
    const bool full_prefix = hit && matched_rows == static_cast<int>(prompt.size());
    const bool defer_draft = draft && !draft->loaded() &&
        (session_rows || full_prefix) && dflash::firstTokenBeforeDraft(resources.enabled());
    auto prepareDraft = [&] {
      const bool reloading = !draft->loaded();
      if (reloading) {
        const auto start = Clock::now();
        draft->load(adaptive ? nullptr : prefill->backendOwnerForSharing(), releasable);
        draft_load_ms = milliseconds(start);
      }
      if (!session_rows) draft->reset();
      else {
        draft->resetCounts();
        if (reloading) {
          draft->restore(session_draft.restoreAt(session_rows));
          session_draft.clear();
        }
      }
    };
    if (draft && !defer_draft) prepareDraft();
    std::vector<uint8_t> deferred_features;
    if (defer_draft) deferred_features.reserve(prompt.size() * feature_bytes);
    int position = session_rows, prefill_calls = 0;
    int64_t current = -1;
    double restore_ms = 0;
    size_t restore_bytes = 0;
    const int target_restore_rows = opts.prefix_token && matched_rows < int(prompt.size())
        ? matched_rows / opts.prefill_width * opts.prefill_width : matched_rows;
    auto restoreDraftPrefix = [&] {
      if (opts.prefix_token) {
        restore_bytes += draft->restoreHistory(prefix.draft_history, matched_rows - 1);
      } else {
        draft->restore(prefix.draft);
        restore_bytes += prefix.draft.keys.size() + prefix.draft.values.size();
      }
    };
    if (hit) {
      const auto restore_start = Clock::now();
      target.restore(prefix.target, opts.prefix_token ? target_restore_rows : -1);
      restore_bytes = size_t(target_restore_rows) * kLayers * kHeads * kDim * sizeof(uint16_t) * 2;
      if (draft && !defer_draft) restoreDraftPrefix();
      if (opts.prefix_token) {
        if (draft) {
          const auto* boundary = prefix.features.data() + size_t(matched_rows - 1) * feature_bytes;
          std::memcpy(last_feature.data(), boundary, feature_bytes);
        }
        current = prefix.next_tokens.at(matched_rows - 1);
      } else {
        last_feature = prefix.feature;
        current = prefix.next;
      }
      position = target_restore_rows;
      restore_ms = milliseconds(restore_start);
    }
    double ready_ms = 0, save_ms = 0;
    const int prompt_end = session_rows + static_cast<int>(prompt.size());
    while (position < prompt_end) {
      const int offset = position - session_rows;
      const int rows = std::min(ingest_width, prompt_end - position);
      ingest.execute(target, {prompt.begin() + offset, prompt.begin() + offset + rows}, position, use_prefill);
      target.update(ingest_width, position, rows);
      current = ingest.argmax(rows - 1);
      if (position + rows == prompt_end) ready_ms = milliseconds(request_start);
      if (defer_draft) {
        for (int row = 0; row < rows; ++row) {
          const auto* feature = ingest.feature(row);
          deferred_features.insert(deferred_features.end(), feature, feature + feature_bytes);
        }
      } else if (draft) {
        const int first = std::max(position == 0 ? 1 : 0, matched_rows - position);
        draft->fillHistory(prompt.data() + offset + first, rows - first, [&](int index) {
          const int row = index + first;
          return row == 0 ? last_feature.data() : ingest.feature(row - 1);
        });
        std::memcpy(last_feature.data(), ingest.feature(rows - 1), feature_bytes);
      } else if (adaptive) {
        for (int row = 0; row < rows; ++row) {
          if (position + row) replay.append(prompt[offset + row], last_feature.data());
          std::memcpy(last_feature.data(), ingest.feature(row), feature_bytes);
        }
      }
      if (opts.prefix_token && snapshot_rows > 0 && prefix.tokens.empty()) {
        const auto capture_start = Clock::now();
        const int end = std::min(position + rows, snapshot_rows);
        for (int token = position; token < end; ++token) {
          prefix.next_tokens.push_back(ingest.argmax(token - position));
          if (draft) {
            const auto* feature = ingest.feature(token - position);
            prefix.features.insert(prefix.features.end(), feature, feature + feature_bytes);
          }
        }
        if (draft) draft->captureHistory(prefix.draft_history, std::max(0, end - 1));
        save_ms += milliseconds(capture_start);
      }
      position += rows;
      if (snapshot_rows > 0 && prefix.tokens.empty() &&
          (opts.prefix_token ? position >= snapshot_rows : position == opts.prefix)) {
        const auto start = Clock::now();
        const int saved_rows = opts.prefix_token ? snapshot_rows : position;
        prefix.tokens.assign(prompt.begin(), prompt.begin() + saved_rows);
        prefix.target = target.snapshot(saved_rows);
        if (draft && !opts.prefix_token) prefix.draft = draft->snapshot();
        prefix.feature = last_feature;
        prefix.next = current;
        save_ms += milliseconds(start);
      }
      ++prefill_calls;
    }
    if (!prefill_calls) ready_ms = milliseconds(request_start);
    if (defer_draft) {
      dflash::publishFirstToken(current, request_start);
      prepareDraft();
      if (full_prefix) {
        const auto start = Clock::now();
        restoreDraftPrefix();
        restore_ms += milliseconds(start);
      } else {
        for (size_t offset = 0; offset < prompt.size(); offset += ingest_width) {
          const int rows = std::min(size_t(ingest_width), prompt.size() - offset);
          draft->fillHistory(prompt.data() + offset, rows, [&](int row) {
            const size_t index = offset + row;
            return index ? deferred_features.data() + (index - 1) * feature_bytes : last_feature.data();
          });
        }
        std::memcpy(last_feature.data(), deferred_features.data() + (prompt.size() - 1) * feature_bytes, feature_bytes);
      }
    }
    const double prefill_graph_ms = ingest.graph_ms;
    verify->graph_ms = 0;
    const auto draft_prefill_calls = draft ? draft->graph_calls : 0;
    const double draft_prefill_ms = draft ? draft->graph_ms : 0;
    const auto prefill_batch_calls = draft ? draft->batch_calls : 0;
    const auto prefill_batch_rows = draft ? draft->batch_rows : 0;
    if (wide_session) {
      const auto start = Clock::now();
      // import back before rebinding the active object; views may alias.
      session_handoff_bytes += target_owner->importUnwrappedPrefix(target, position, physical_width, opts.target_ring);
      target = std::move(*target_owner);
      target_owner = std::move(wide_target);
      session_handoff_ms += milliseconds(start);
    }
    std::cout << "[session-ingest] wide=" << wide_session << " width=" << ingest_width
              << " handoff_ms=" << session_handoff_ms << " handoff_bytes=" << session_handoff_bytes << '\n';
    if (use_prefill && opts.target_slots && adaptive) {
      verify->bind(target, true);
      target.rearrange(opts.width);
      target.switchDecodeWidth(physical_width, kContext - opts.width);
    } else {
      if (!session_rows && opts.target_slots && !adaptive) verify->bind(target);
      if (!session_rows) target.rearrange(physical_width);
    }
    if (opts.target_ring && !target.ringEnabled()) {
      const int valid = target.visibleTokens(position);
      target.enableRing(valid, position - valid);
    }
    ablation::begin();
    const auto decode_start = Clock::now();
    const double preparatory_ms = milliseconds(request_start);
    std::vector<int64_t> generated{current};
    sustained::instance().tokens(generated.size());
    int proposed = 0, accepted = 0, rounds = 0;
    size_t proposal_graph_calls = 0;
    int tree_noncontiguous = 0, tree_depth_two = 0;
    double first_additional_ms = 0;
    double prior_verify_ms = 0, retired_draft_ms = 0;
    size_t retired_draft_calls = 0, retired_batch_calls = 0, retired_copy_bytes = 0;
    auto replaceTarget = [&](int replacement) {
      const auto start = Clock::now();
      dflash::KvCacheManager<uint16_t>::Snapshot before;
      if (std::getenv("XBLAST_VALIDATE_TARGET_SWITCH")) before = target.snapshot();
      const int old_width = physical_width;
      const int capacity = kContext - opts.width;
      for (auto& layer : target.layers()) {
        layer.key_in.own(layer.key_in.size());
        layer.value_in.own(layer.value_in.size());
      }
      prior_verify_ms += verify->graph_ms;
      separate_verify.reset();
      auto open = [&](int width) {
        const std::string& file = width == opts.width ? opts.verify : opts.narrow;
        auto graph = std::make_unique<Target>(file, width, opts.hidden, nullptr, nullptr, true, capacity + width);
        const auto descriptors = graph->pastDescriptors();
        if (descriptors.size() != wide_past.size()) throw std::runtime_error("Eagle Target KV rank mismatch");
        for (size_t index = 0; index < descriptors.size(); ++index) {
          const auto& before = wide_past[index];
          const auto& after = descriptors[index];
          if (before.dims != after.dims || before.dtype != after.dtype ||
              before.quant.quantizationEncoding != after.quant.quantizationEncoding ||
              before.quant.scaleOffsetEncoding.scale != after.quant.scaleOffsetEncoding.scale ||
              before.quant.scaleOffsetEncoding.offset != after.quant.scaleOffsetEncoding.offset) {
            throw std::runtime_error("Eagle Target KV ABI mismatch");
          }
        }
        graph->feature(0);
        graph->bind(target, true);
        target.switchDecodeWidth(width, capacity);
        if (!before.keys.empty()) {
          const auto after = target.snapshot();
          if (after.keys != before.keys || after.values != before.values)
            throw std::runtime_error("Eagle state changed on switch");
        }
        separate_verify = std::move(graph);
        verify = separate_verify.get();
        if (prefill) prefill->sharePastWith(*verify);
        physical_width = width;
      };
      bool success = true;
      try { open(replacement); }
      catch (const std::exception& error) {
        std::cerr << "[target-switch] error=" << error.what() << '\n';
        open(old_width);
        success = false;
      }
      std::cout << "[target-switch] physical_width=" << physical_width << " switch_ms=" << milliseconds(start)
                << " success=" << success << '\n';
      return success;
    };
    if (adaptive) dflash::resourceSnapshot("decode-start");
    while (generated.size() < size_t(opts.maximum) &&
           !(stop_at_eos && dflash::isEndToken(generated.back()))) {
      ablation::Round ablation_round(position);
      if (adaptive) {
        using dflash::ResourceAction;
        auto complete = [&](bool success) { pressure.complete(success, generated.size(), physical_width); };
        if (cold_worker.finishRelease() && pressure.pending() == ResourceAction::ReleaseCold) complete(true);
        if (draft_worker.finishRelease() && pressure.pending() == ResourceAction::ReleaseDraft) complete(true);
        if (pressure.pending() == ResourceAction::RestoreDraft) {
          try {
            if (auto loaded = draft_worker.takeReady()) {
              if (pressure.acceptsLoaded() && replay.usable()) {
                replay.replay([&](const auto& state) { (*loaded)->restore(state); },
                              [&](int64_t token, const uint8_t* feature) {
                  (*loaded)->fillHistory(&token, 1, [&](int) { return feature; });
                });
                dflash::checkDraftBoundary(position, (*loaded)->position(), 1);
                draft_owner = std::move(*loaded);
                draft = draft_owner.get();
                std::cout << "[draft-replay] rows=" << replay.rows() << " target_end=" << position
                          << " draft_end=" << draft->position() << '\n';
                replay.reset();
                complete(true);
              } else {
                draft_worker.release(std::move(*loaded));
                complete(false);
              }
            }
          } catch (const std::exception& error) {
            std::cerr << "[decode-draft] resume_failed=" << error.what() << '\n';
            complete(false);
          }
        }
        const auto action = pressure.next(generated.size(), opts.maximum - generated.size());
        if (action == ResourceAction::EvictCaches) {
          prefix = Prefix();
          complete(true);
        } else if (action == ResourceAction::ReleaseCold) {
          prefill = nullptr;
          if (prefill_owner) cold_worker.release(std::move(prefill_owner));
          else complete(true);
        } else if (action == ResourceAction::ReleaseDraft) {
          if (draft) {
            replay.save(draft->snapshot());
            retired_draft_ms += draft->graph_ms;
            retired_draft_calls += draft->graph_calls;
            retired_batch_calls += draft->batch_calls;
            retired_copy_bytes += draft->copy_bytes;
          }
          draft = nullptr;
          if (draft_owner) draft_worker.release(std::move(draft_owner));
          else complete(true);
        } else if (action == ResourceAction::NarrowTarget) {
          complete(replaceTarget(1));
        } else if (action == ResourceAction::RestoreWide) {
          complete(replaceTarget(opts.width));
        } else if (action == ResourceAction::RestoreDraft) {
          if (!replay.usable() || draft_worker.busy() || !pressure.reserveDraftLoad()) complete(false);
          else {
            try {
              draft_worker.load([&opts] {
                auto loaded = std::make_unique<EagleDraft>(opts);
                loaded->load(nullptr, true);
                loaded->reset();
                return loaded;
              });
            } catch (const std::exception& error) {
              std::cerr << "[decode-draft] launch_failed=" << error.what() << '\n';
              complete(false);
            }
          }
        } else if (action == ResourceAction::ResumeCaching) {
          complete(true);
        }
      }
      const int available = opts.maximum - static_cast<int>(generated.size());
      const bool tree = draft && opts.tree != TreeMode::kChain;
      const int candidates = tree ? opts.candidates : std::min(opts.candidates, available);
      std::vector<int64_t> block{current};
      std::vector<int32_t> parents;
      EagleDraft::State checkpoint;
      const size_t proposal_calls_before = draft ? draft->graph_calls : 0;
      if (tree) {
        const bool expand_branch = opts.tree == TreeMode::kBranch && candidates == 3 && available >= 2;
        draft->step(current, last_feature.data(), false);
        draft->appendTopCandidates(block, candidates - int(expand_branch));
        parents.resize(block.size(), 0);
        parents[0] = -1;
        const bool expand = expand_branch && block.size() == 3;
        checkpoint = draft->checkpoint(expand ? 1 : 0);
        if (expand) {
          block.push_back(draft->step(block[2], nullptr, true));
          parents.push_back(2);
        }
      } else if (draft) {
        block.push_back(draft->step(current, last_feature.data(), true));
        checkpoint = draft->checkpoint(candidates - 1);
        while (block.size() <= static_cast<size_t>(candidates)) {
          block.push_back(draft->step(block.back(), nullptr, true));
        }
      }
      if (draft) proposal_graph_calls += draft->graph_calls - proposal_calls_before;
      verify->execute(target, block, position, false, parents);
      std::array<int, 4> path_rows{0};
      std::array<int64_t, 3> path_tokens{};
      int matched = 0;
      current = verify->argmax(0);
      while (matched < available) {
        const int parent = path_rows[matched];
        int child = parent + 1;
        while (tree && child < static_cast<int>(block.size()) &&
               (parents[child] != parent || block[child] != current)) ++child;
        if (child == static_cast<int>(block.size()) || block[child] != current) break;
        path_tokens[matched] = current;
        path_rows[++matched] = child;
        current = verify->argmax(child);
        if (stop_at_eos && dflash::isEndToken(path_tokens[matched - 1])) break;
      }
      const int last = path_rows[matched];
      std::vector<bool> selected;
      if (last != matched) {
        ++tree_noncontiguous;
        selected.resize(physical_width);
        for (int row = 0; row <= matched; ++row) selected[path_rows[row]] = true;
      }
      tree_depth_two += tree && matched == 2;
      target.update(physical_width, position, matched + 1, selected);
      if (draft) {
        draft->rollback(checkpoint);
        draft->fillHistory(path_tokens.data(), matched, [&](int row) {
          return verify->feature(path_rows[row]);
        });
        std::memcpy(last_feature.data(), verify->feature(last), feature_bytes);
      } else if (adaptive) {
        replay.append(block.front(), last_feature.data());
        std::memcpy(last_feature.data(), verify->feature(0), feature_bytes);
      }
      ablation_round.emitted = std::min(available,matched+1);
      ablation_round.accepted = matched;
      proposed += static_cast<int>(block.size()) - 1;
      accepted += matched;
      ++rounds;
      position += matched + 1;
      generated.insert(generated.end(), path_tokens.begin(), path_tokens.begin() + matched);
      if (generated.size() < size_t(opts.maximum) &&
          !(stop_at_eos && dflash::isEndToken(generated.back()))) generated.push_back(current);
      sustained::instance().tokens(generated.size());
      if (rounds == 1) first_additional_ms = milliseconds(request_start);
    }
    const double decode_ms = milliseconds(decode_start);
    ablation::report();
    const double decode_target_ms = prior_verify_ms + verify->graph_ms;
    const double decode_draft_ms = std::max(0.0, retired_draft_ms + (draft ? draft->graph_ms : 0) - draft_prefill_ms);
    const auto decode_batch_calls = retired_batch_calls + (draft ? draft->batch_calls : 0) - prefill_batch_calls;
    double session_finalize_ms = 0;
    if (opts.session) {
      const auto finalize_start = Clock::now();
      session_end = prompt_end + static_cast<int>(generated.size());
      if (position < session_end) {
        if (position + 1 != session_end) throw std::runtime_error("Invalid Eagle session boundary");
        const int64_t final_token = generated.back();
        verify->execute(target, {final_token}, position, false);
        target.update(physical_width, position, 1);
        if (draft) {
          draft->fillHistory(&final_token, 1, [&](int) { return last_feature.data(); });
        } else if (adaptive) {
          replay.append(final_token, last_feature.data());
        }
        if (opts.candidates) std::memcpy(last_feature.data(), verify->feature(0), feature_bytes);
      }
      if (draft) dflash::checkDraftBoundary(session_end, draft->position(), 1);
      std::cout << "[session-state] end=" << session_end << " draft=" << bool(draft)
                << " replay_rows=" << replay.rows() << " replay_usable=" << replay.usable() << '\n';
      if (draft && release_draft) {
        auto snapshot = draft->snapshot();
        session_snapshot_bytes = snapshot.keys.size() + snapshot.values.size();
        session_draft.save(session_end, draft->position(), 1, std::move(snapshot));
      }
      session_finalize_ms = milliseconds(finalize_start);
    }
    if ((prefill && !prefill->arena().validateGuards()) ||
        ((!prefill || &verify->arena() != &prefill->arena()) && !verify->arena().validateGuards()) ||
        (draft && !draft->guardsOk())) {
      throw std::runtime_error("Eagle arena guard failed");
    }
    const double total_ms = milliseconds(request_start);
    const auto decode_draft_calls = retired_draft_calls + (draft ? draft->graph_calls : 0) - draft_prefill_calls;
    const auto draft_copy_bytes = retired_copy_bytes + (draft ? draft->copy_bytes : 0);
    if (release_draft) releaseDraft();
    resources.end(prefix.bytes(), released_arena_bytes, session_snapshot_bytes);
    if (opts.session) session_target = std::move(target_owner);
    std::cout << "[eagle] sample=" << path << " prompt=" << prompt.size()
              << " session_rows=" << session_rows << " session_finalize_ms=" << session_finalize_ms
              << " prefix_hit=" << hit << " prefix_rows=" << matched_rows
              << " target_reused_rows=" << target_restore_rows
              << " prefill_replay_rows=" << (matched_rows - target_restore_rows)
              << " restore_ms=" << restore_ms << " restore_bytes=" << restore_bytes
              << " snapshot_bytes=" << (prefix.target.bytes + prefix.draft.keys.size() + prefix.draft.values.size() +
                    prefix.draft_history.keys.size() + prefix.draft_history.values.size() +
                    prefix.features.size() + prefix.feature.size() + prefix.next_tokens.size() * sizeof(int64_t))
              << " prefill_calls=" << prefill_calls << " prefill_graph_ms=" << prefill_graph_ms
              << " draft_prefill_calls=" << draft_prefill_calls << " draft_prefill_ms=" << draft_prefill_ms
              << " prefill_batch_calls=" << prefill_batch_calls << " prefill_batch_rows=" << prefill_batch_rows
              << " decode_batch_calls=" << decode_batch_calls
              << " decode_draft_calls=" << decode_draft_calls
              << " proposal_graph_calls=" << proposal_graph_calls
              << " tree_noncontiguous=" << tree_noncontiguous << " tree_depth_two=" << tree_depth_two
              << " target_shift_bytes=" << target.shiftBytes() << " target_ring=" << opts.target_ring
              << " draft_load_ms=" << draft_load_ms << " draft_release_ms=" << draft_release_ms
              << " snapshot_ms=" << save_ms << " ttft_ms=" << ready_ms << " prep_ms=" << preparatory_ms
              << " first_additional_ms=" << first_additional_ms << " decode_ms=" << decode_ms
              << " total_ms=" << total_ms << " target_ms=" << decode_target_ms
              << " draft_ms=" << decode_draft_ms
              << " draft_copy_bytes=" << draft_copy_bytes
              << " rounds=" << rounds << " proposed=" << proposed << " accepted=" << accepted
              << " generated=" << generated.size() << " tokens=";
    for (size_t index = 0; index < generated.size(); ++index) {
      std::cout << (index ? "," : "") << generated[index];
    }
    if (!generated.empty()) reuse_last_emitted = generated.back();
    std::cout << '\n' << std::flush;
  }
  sustained::instance().finish();
}

}

int main(int argc, char** argv) {
  try {
    if (!std::getenv("XBLAST_MMAP_CONTEXT")) setenv("XBLAST_MMAP_CONTEXT", "1", 0);
    run(parse(argc, argv));
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[eagle] " << error.what() << '\n';
    return 1;
  }
}
