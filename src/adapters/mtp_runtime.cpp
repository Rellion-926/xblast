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
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "dflash/persistent_arena.hpp"
#include "dflash/feature_exchange.hpp"
#include "dflash/kv_window.hpp"
#include "dflash/request_history.hpp"
#include "dflash/request_resources.hpp"
#include "dflash/decode_resource_adapter.hpp"
#include "dflash/draft_lifecycle.hpp"
#include "dflash/qwen3_tokenizer.hpp"

namespace {
using dflash::TensorBuffer;
using Clock = std::chrono::steady_clock;
#ifndef XBLAST_MTP_HIDDEN_SIZE
#define XBLAST_MTP_HIDDEN_SIZE 1024
#endif
constexpr size_t kHidden = XBLAST_MTP_HIDDEN_SIZE;
constexpr size_t kVocabulary = 248320;
constexpr size_t kHeads = 2;
constexpr size_t kDim = 256;
constexpr size_t kHalfBytes = 2;
constexpr int kEOS = 248046;
constexpr int kAlternateEOS = 248044;

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

class Embeddings {
 public:
  explicit Embeddings(const std::string& path) {
    const int file = open(path.c_str(), O_RDONLY);
    struct stat metadata {};
    if (file < 0) throw std::runtime_error("Cannot open embedding table: " + path);
    const bool valid = fstat(file, &metadata) == 0 && metadata.st_size == kSize;
    if (valid) data_ = mmap(nullptr, kSize, PROT_READ, MAP_PRIVATE, file, 0);
    close(file);
    if (!valid || data_ == MAP_FAILED) throw std::runtime_error("Invalid embedding table");
  }
  ~Embeddings() { munmap(data_, kSize); }

  const uint8_t* row(int64_t token) const {
    if (token < 0 || static_cast<size_t>(token) >= kVocabulary) {
      throw std::runtime_error("Token is outside the model vocabulary");
    }
    return static_cast<const uint8_t*>(data_) + token * kHidden * kHalfBytes;
  }

 private:
  static constexpr size_t kSize = kVocabulary * kHidden * kHalfBytes;
  void* data_ = MAP_FAILED;
};

class Graph {
 public:
  Graph(const std::string& path, std::string name, bool release = false,
        const dflash::QnnRuntime* backend_owner = nullptr)
      : resources(release, dflash::ArenaBackend::kRegisteredSlots, backend_owner), graph_name(std::move(name)) {
    auto& runtime = resources.runtime;
    if (!runtime.open() || !runtime.loadContextBinary(path) || !runtime.hasGraph(graph_name)) {
      throw std::runtime_error("Cannot load " + graph_name + " from " + path);
    }
    buffers = resources.arena.acquire(graph_name, graph_name);
    if(ablation::flag("XBLAST_ABLATION_STAGING")) {
      auto collect=[](const std::vector<TensorBuffer>& original,std::vector<TensorBuffer>& shadows) {
        for(const auto& b:original) if(b.desc.name.rfind("key_",0)==0 || b.desc.name.rfind("value_",0)==0 || b.desc.name.rfind("conv_",0)==0 || b.desc.name.rfind("state_",0)==0) {
          TensorBuffer shadow; shadow.desc=b.desc; shadow.host.owned.assign(b.bytes(),0); shadows.push_back(std::move(shadow));
        }
      };
      collect(buffers->inputs,state_inputs); collect(buffers->outputs,state_outputs);
    }
  }

  TensorBuffer& input(const std::string& name) { for(auto& b:state_inputs) if(b.desc.name==name)return b; return lookup(buffers->inputs, name); }
  TensorBuffer& output(const std::string& name) { for(auto& b:state_outputs) if(b.desc.name==name)return b; return lookup(buffers->outputs, name); }

  void execute() {
    { ablation::Scope staging_scope(ablation::Staging);
      for(const auto& b:state_inputs) {auto& dst=lookup(buffers->inputs,b.desc.name);std::memcpy(dst.host.data(),b.host.data(),b.bytes());ablation::copied(ablation::Staging,b.bytes());}
    }
    const auto start = Clock::now();
    if (!resources.runtime.execute(graph_name, buffers->inputs, buffers->outputs)) {
      throw std::runtime_error("Execution failed: " + graph_name);
    }
    ms += elapsed(start);
    { ablation::Scope staging_scope(ablation::Staging);
      for(auto& b:state_outputs) {const auto& src=lookup(buffers->outputs,b.desc.name);std::memcpy(b.host.data(),src.host.data(),b.bytes());ablation::copied(ablation::Staging,b.bytes());}
    }
    ++calls;
  }

  void reset() {
    for (auto& tensor : state_inputs) std::fill(tensor.host.begin(),tensor.host.end(),0);
    for (auto& tensor : buffers->inputs) std::fill(tensor.host.begin(), tensor.host.end(), 0);
    ms = 0;
    calls = 0;
  }

  void resetCounts() { ms = 0; calls = 0; }
  TensorBuffer sharedInputView(const TensorBuffer& destination, const Graph& owner,
                               const TensorBuffer& source) {
    if (destination.desc.dims != source.desc.dims || destination.desc.dtype != source.desc.dtype)
      throw std::runtime_error("Incompatible shared input " + destination.desc.name);
    return dflash::sharePastInput(resources.runtime, destination, owner.resources.runtime, source);
  }

  void shareInput(const std::string& name, Graph& owner) {
    auto& destination = input(name);
    if (destination.host.data() == owner.input(name).host.data()) return;
    auto view = sharedInputView(destination, owner, owner.input(name));
    if (shared_inputs_.count(name)) resources.runtime.releaseSharedView(destination);
    destination = std::move(view);
    shared_inputs_.insert(name);
  }
  void releaseView(const TensorBuffer& view) { resources.runtime.releaseSharedView(view); }

  void check() {
    if (!resources.arena.validateGuards()) throw std::runtime_error("Arena guard failed: " + graph_name);
  }

  size_t backingBytes() const { return resources.arena.stats().backing_bytes; }

  double ms = 0;
  int calls = 0;

 private:
  static TensorBuffer& lookup(std::vector<TensorBuffer>& tensors, const std::string& name) {
    const auto found = std::find_if(tensors.begin(), tensors.end(),
                                    [&](const auto& tensor) { return tensor.desc.name == name; });
    if (found == tensors.end()) throw std::runtime_error("Invalid graph tensor: " + name);
    return *found;
  }

  std::vector<TensorBuffer> state_inputs,state_outputs;
  std::set<std::string> shared_inputs_;
  dflash::GraphResources resources;
  std::string graph_name;
  std::shared_ptr<dflash::GraphBufferSet> buffers;
};

void copyState(TensorBuffer& destination, const TensorBuffer& source) {
  if (destination.bytes() != source.bytes()) throw std::runtime_error("Unexpected state shape");
  std::memcpy(destination.host.data(), source.host.data(), source.bytes());
}

void swapBindings(TensorBuffer& first, TensorBuffer& second) {
  std::swap(first.host, second.host);
  std::swap(first.mem_handle, second.mem_handle);
}

class Decoder {
 public:
  struct Snapshot {
    dflash::KvWindowState window{0};
    std::vector<uint8_t> bytes;
    size_t position() const { return window.committedEnd(); }
  };

  struct Rollout {
    dflash::KvWindowState window;
    std::array<std::array<uint8_t, 2 * kHeads * kDim * kHalfBytes>, 2> overwritten{};
    size_t rows = 0;
  };

  Decoder(const std::string& directory, const std::string& part, const Embeddings& embeddings,
          const std::string& variant = "", bool optimize = false, bool release = false, bool ring = false,
          const dflash::QnnRuntime* backend_owner = nullptr)
      : graph(directory + "/mtp_" + part + variant + ".bin", "mtp_" + part, release, backend_owner), embeddings_(embeddings),
        draft_(part == "draft"), width_(graph.input("embedding").desc.dims.at(2)),
        capacity_(graph.input(draft_ ? "key_in0" : "key_in3").desc.dims.at(2)), window_(capacity_),
        optimize_(optimize), ring_(ring) {
    if (optimize_) {
      for (size_t dimension = 0; dimension < rotary_frequencies_.size(); ++dimension)
        rotary_frequencies_[dimension] = std::pow(10000000., -double(dimension) / 32.);
    }
  }

  size_t width() const { return width_; }
  size_t position() const { return window_.committedEnd(); }
  size_t capacity() const { return capacity_; }
  void reset() {
    detachGdnInputs();
    graph.reset();
    window_.reset();
    mask_position_ = std::numeric_limits<size_t>::max();
    resetCounts();
  }
  void resetCounts() {
    graph.resetCounts();
    commit_ms = 0;
    copied_bytes = 0;
    rebound_bytes = 0;
    handoff_bytes = 0;
    handoff_ms = 0;
    gdn_handoff_copied_bytes = 0;
    gdn_handoff_shared_bytes = 0;
  }

  Rollout checkpoint(size_t rows) {
  ablation::Scope ablation_scope(ablation::KV);
    Rollout saved;
    saved.window = window_;
    if (!rows || position() + rows <= capacity_) return saved;
    saved.rows = position() + rows - capacity_;
    saved.rows = std::min(saved.rows, rows);
    if (saved.rows > saved.overwritten.size()) throw std::runtime_error("Draft rollout exceeds undo capacity");
    for (size_t row = 0; row < saved.rows; ++row) {
      const auto slot = ring_ ? (position() + rows - saved.rows + row) % capacity_ : row;
      visitDraftRow(slot, [&](uint8_t* data, size_t offset, size_t size) {
        std::memcpy(saved.overwritten[row].data() + offset, data, size);
      });
    }
    return saved;
  }

  void rewind(const Rollout& saved, size_t rows) {
  ablation::Scope ablation_scope(ablation::KV);
    if (!ring_) {
      const size_t dropped=window_.origin()-saved.window.origin();
      for(const std::string name : {"key_in0","value_in0"}) for(size_t h=0;h<kHeads;++h) if(dropped) {
        auto* p=graph.input(name).host.data()+h*capacity_*kDim*kHalfBytes;
        size_t n=(saved.window.validTokens()-dropped)*kDim*kHalfBytes;
        std::memmove(p+dropped*kDim*kHalfBytes,p,n);ablation::copied(ablation::KV,n);
      }
      for(size_t row=0;row<dropped;++row)visitDraftRow(row,[&](uint8_t* data,size_t offset,size_t size){std::memcpy(data,saved.overwritten[row].data()+offset,size);ablation::copied(ablation::KV,size);});
      window_=saved.window; return;
    }
    for (size_t row = 0; row < saved.rows; ++row) {
      const auto slot = (saved.window.committedEnd() + rows - saved.rows + row) % capacity_;
      visitDraftRow(slot, [&](uint8_t* data, size_t offset, size_t size) {
        std::memcpy(data, saved.overwritten[row].data() + offset, size);
      });
    }
    window_ = saved.window;
  }

  Snapshot snapshot() {
    Snapshot saved;
    saved.window = window_;
    visitState(window_.validTokens(), [&](const std::string& name, size_t offset, size_t size) {
      const auto* data = graph.input(name).host.data() + offset;
      saved.bytes.insert(saved.bytes.end(), data, data + size);
    });
    return saved;
  }

  void restore(const Snapshot& saved) {
    if (saved.window.capacity() != capacity_ || !saved.window.valid())
      throw std::runtime_error("Invalid snapshot window");
    detachGdnInputs();
    size_t cursor = 0;
    visitState(saved.window.validTokens(), [&](const std::string& name, size_t offset, size_t size) {
      if (cursor + size > saved.bytes.size()) throw std::runtime_error("Invalid snapshot length");
      std::memcpy(graph.input(name).host.data() + offset, saved.bytes.data() + cursor, size);
      cursor += size;
    });
    if (cursor != saved.bytes.size()) throw std::runtime_error("Invalid snapshot length");
    window_ = saved.window;
    mask_position_ = std::numeric_limits<size_t>::max();
  }

  void sharePastWith(Decoder& owner) {
    for (size_t layer = 3; layer < 24; layer += 4)
      for (const std::string kind : {"key", "value"})
        graph.shareInput(kind + "_in" + std::to_string(layer), owner.graph);
  }

  void releaseGdnHandoff() {
    if (!gdn_producer_) return;
    size_t preserved = 0;
    for (auto& layer : gdn_bindings_) for (auto& binding : layer) {
      if (!binding.input) continue;
      if (binding.borrowed) {
        copyState(*binding.borrowed, *binding.input);
        preserved += binding.input->bytes();
        binding.detach();
      }
      for (auto& view : binding.views) graph.releaseView(view);
      binding = GdnInputBinding{};
    }
    gdn_producer_ = nullptr;
    std::cout << "[gdn-sharing] detached_preserved_bytes=" << preserved << '\n';
  }

  size_t bindGdnHandoffFrom(Decoder& producer) {
    releaseGdnHandoff();
    size_t registered = 0;
    for (size_t layer = 0; layer < 24; ++layer) {
      if (layer % 4 == 3) continue;
      const auto suffix = std::to_string(layer);
      for (const std::string kind : {"conv", "state"}) {
        const auto name = kind + "_in" + suffix;
        auto& binding = gdn_bindings_[layer][kind == "state"];
        binding.input = &graph.input(name);
        binding.views[0] = graph.sharedInputView(*binding.input, producer.graph, producer.graph.input(name));
        const auto output = kind + "_out" + suffix + "_" + std::to_string(producer.width() - 1);
        binding.views[1] = graph.sharedInputView(*binding.input, producer.graph, producer.graph.output(output));
        registered += binding.views.size();
      }
    }
    gdn_producer_ = &producer;
    return registered;
  }

  void adopt(Decoder& source) {
    if (draft_ || source.draft_ || capacity_ != source.capacity_) {
      throw std::runtime_error("Incompatible Target state handoff");
    }
    const auto start = Clock::now();
    detachGdnInputs();
    for (size_t layer = 0; layer < 24; ++layer) {
      const auto suffix = std::to_string(layer);
      const bool full_attention = layer % 4 == 3;
      const auto kinds = full_attention ? std::array<const char*, 2>{"key", "value"}
                                        : std::array<const char*, 2>{"conv", "state"};
      for (const std::string kind : kinds) {
        const auto name = kind + "_in" + suffix;
        auto& destination = graph.input(name);
        auto& input = source.graph.input(name);
        if (destination.host.data() == input.host.data()) continue;
        if (!full_attention && &source == gdn_producer_) {
          auto& binding = gdn_bindings_[layer][kind == "state"];
          binding.attach(input);
          gdn_handoff_shared_bytes += destination.bytes();
          continue;
        }
        copyState(destination, input);
        handoff_bytes += destination.bytes();
        if (!full_attention) gdn_handoff_copied_bytes += destination.bytes();
      }
    }
    window_ = source.window_;
    const double duration = elapsed(start);
    handoff_ms += duration;
    commit_ms += duration;
  }

  void execute(const int64_t* tokens, size_t count, const uint8_t* previous = nullptr) {
  ablation::Scope ablation_scope(ablation::Auxiliary);
    if (!count || count > width_) {
      throw std::runtime_error("Request exceeds static MTP cache capacity");
    }
    for (size_t row = 0; row < width_; ++row) {
      std::memcpy(graph.input("embedding").host.data() + row * kHidden * kHalfBytes,
                  embeddings_.row(row < count ? tokens[row] : kAlternateEOS), kHidden * kHalfBytes);
    }
    if (draft_) {
      if (!previous) throw std::runtime_error("MTP needs the previous Target hidden row");
      dflash::copyFeatureRows(previous, graph.input("feature"), 0, kHidden * kHalfBytes);
    }
    auto* cosine = reinterpret_cast<_Float16*>(graph.input("cosine").host.data());
    auto* sine = reinterpret_cast<_Float16*>(graph.input("sine").host.data());
    auto* mask = reinterpret_cast<_Float16*>(graph.input("mask").host.data());
    if (!optimize_ || ablation::flag("XBLAST_ABLATION_AUX_OFF") || mask_position_ != position()) for (size_t row = 0; row < width_; ++row) {
      for (size_t dimension = 0; dimension < 64; ++dimension) {
        const auto index = dimension % 32;
        const double frequency = optimize_ && !ablation::flag("XBLAST_ABLATION_AUX_OFF") ? rotary_frequencies_[index] : std::pow(10000000., -double(index) / 32.);
        const double angle = (position() + row + (draft_ ? 1 : 0)) * frequency;
        cosine[row * 64 + dimension] = std::cos(angle);
        sine[row * 64 + dimension] = std::sin(angle);
      }
      auto* row_mask = mask + row * (capacity_ + width_);
      std::fill_n(row_mask, capacity_ + width_, _Float16(-10000));
      std::fill_n(row_mask, window_.validTokens(), _Float16(0));
      std::fill_n(row_mask + capacity_, row + 1, _Float16(0));
    }
    mask_position_ = position();
    graph.execute();
  }

  const uint8_t* feature(size_t row) {
    return graph.output("hidden").host.data() + row * kHidden * kHalfBytes;
  }

  void fillHistory(Graph& batch, const int64_t* tokens, const uint8_t* features, size_t rows,
                   size_t& hidden_copy_bytes) {
  ablation::Scope ablation_scope(ablation::Auxiliary);
    const size_t width = batch.input("embedding").desc.dims.at(2);
    if (!draft_ || !rows || rows > width)
      throw std::runtime_error("Invalid Draft history batch");
    const size_t feature_bytes = kHidden * kHalfBytes;
    auto& feature = batch.input("feature");
    dflash::copyFeatureRows(features, feature, 0, rows * feature_bytes);
    std::fill(feature.host.data() + rows * feature_bytes, feature.host.end(), 0);
    hidden_copy_bytes += rows * feature_bytes;
    auto* cosine = reinterpret_cast<_Float16*>(batch.input("cosine").host.data());
    auto* sine = reinterpret_cast<_Float16*>(batch.input("sine").host.data());
    for (size_t row = 0; row < width; ++row) {
      std::memcpy(batch.input("embedding").host.data() + row * feature_bytes,
                  embeddings_.row(row < rows ? tokens[row] : kAlternateEOS), feature_bytes);
      for (size_t dimension = 0; dimension < 64; ++dimension) {
        const double angle = (position() + row + 1) * std::pow(10000000., -double(dimension % 32) / 32.);
        cosine[row * 64 + dimension] = std::cos(angle);
        sine[row * 64 + dimension] = std::sin(angle);
      }
    }
    batch.execute();
    const auto plan = window_.planAppend(rows);
    for (const std::string kind : {"key", "value"})
      appendKv(graph.input(kind + "_in0"), batch.output(kind + "_out0"), plan, width);
    window_.apply(plan);
  }

  void commit(size_t rows) {
  ablation::Scope ablation_scope(ablation::KV);
    if (rows == 0 || rows > width_) {
      throw std::runtime_error("Invalid commit width");
    }
    const auto start = Clock::now();
    const auto plan = window_.planAppend(rows);
    for (size_t layer = 0; layer < (draft_ ? 1 : 24); ++layer) {
      const auto suffix = std::to_string(layer);
      if (draft_ || layer % 4 == 3) {
        for (const std::string kind : {"key", "value"}) {
          auto& destination = graph.input(kind + "_in" + suffix);
          auto& source = graph.output(kind + "_out" + suffix);
          appendKv(destination, source, plan, width_);
        }
      } else {
        for (const std::string kind : {"conv", "state"}) {
          auto& destination = graph.input(kind + "_in" + suffix);
          auto& source = graph.output(kind + "_out" + suffix + "_" + std::to_string(rows - 1));
          auto& binding = gdn_bindings_[layer][kind == "state"];
          binding.detach();
          if (optimize_ && !ablation::flag("XBLAST_ABLATION_GDN_COPY") && destination.shared_buffer && source.shared_buffer &&
              destination.desc.dims == source.desc.dims && destination.desc.dtype == source.desc.dtype) {
            swapBindings(destination, source);
            rebound_bytes += destination.bytes();
          } else {
            copyState(destination, source);
            copied_bytes += destination.bytes();
            ablation::copied(ablation::KV,destination.bytes());
          }
        }
      }
    }
    window_.apply(plan);
    commit_ms += elapsed(start);
  }

  void traceState() {
    std::array<uint64_t, 3> hash;
    hash.fill(14695981039346656037ULL);
    auto mix = [](uint64_t& digest, const TensorBuffer& tensor) {
      for (uint8_t byte : tensor.host) digest = (digest ^ byte) * 1099511628211ULL;
    };
    for (size_t layer = 0; layer < 24; ++layer) {
      const auto suffix = std::to_string(layer);
      if (layer % 4 == 3) {
        mix(hash[0], graph.input("key_in" + suffix));
        mix(hash[0], graph.input("value_in" + suffix));
      } else {
        mix(hash[1], graph.input("conv_in" + suffix));
        mix(hash[2], graph.input("state_in" + suffix));
      }
    }
    std::cout << "[mtp-state] position=" << position() << " kv=" << hash[0]
              << " conv=" << hash[1] << " recurrent=" << hash[2] << '\n';
  }

  Graph graph;
  double commit_ms = 0;
  size_t copied_bytes = 0, rebound_bytes = 0;
  size_t handoff_bytes = 0;
  double handoff_ms = 0;
  size_t gdn_handoff_copied_bytes = 0, gdn_handoff_shared_bytes = 0;
  size_t evicted() const { return window_.evictedTokens(); }

 private:
  struct GdnInputBinding {
    TensorBuffer* input = nullptr;
    std::array<TensorBuffer, 2> views;
    TensorBuffer* borrowed = nullptr;

    void attach(const TensorBuffer& source) {
      for (auto& view : views) {
        if (view.host.data() != source.host.data()) continue;
        swapBindings(*input, view);
        borrowed = &view;
        return;
      }
      throw std::runtime_error("Missing registered view for " + source.desc.name);
    }

    void detach() {
      if (!borrowed) return;
      swapBindings(*input, *borrowed);
      borrowed = nullptr;
    }
  };

  void detachGdnInputs() {
    if (!gdn_producer_) return;
    for (auto& layer : gdn_bindings_)
      for (auto& binding : layer) binding.detach();
  }

  void appendKv(TensorBuffer& destination, const TensorBuffer& source,
                const dflash::KvCommitPlan& plan, size_t width) {
    const size_t row_bytes = kDim * kHalfBytes;
    if (!ring_) {
      const size_t retained=window_.validTokens()-plan.evicted_count;
      for(size_t head=0;head<kHeads;++head) {
        auto* p=destination.host.data()+head*capacity_*row_bytes;
        if(plan.evicted_count) {std::memmove(p,p+plan.evicted_count*row_bytes,retained*row_bytes);copied_bytes+=retained*row_bytes;ablation::copied(ablation::KV,retained*row_bytes);}
        std::memcpy(p+retained*row_bytes,source.host.data()+head*width*row_bytes,plan.appended_count*row_bytes);
        copied_bytes+=plan.appended_count*row_bytes;ablation::copied(ablation::KV,plan.appended_count*row_bytes);
      }
      return;
    }
    ablation::copied(ablation::KV,kHeads*plan.appended_count*row_bytes);
    for (size_t head = 0; head < kHeads; ++head) {
      copied_bytes += dflash::copyKvRows(destination.host.data() + head * capacity_ * row_bytes,
                                       source.host.data() + head * width * row_bytes, row_bytes, plan);
    }
  }

  template <typename Visit>
  void visitDraftRow(size_t slot, Visit visit) {
    const size_t row_bytes = kDim * kHalfBytes;
    size_t offset = 0;
    for (const std::string kind : {"key_in0", "value_in0"})
      for (size_t head = 0; head < kHeads; ++head) {
        visit(graph.input(kind).host.data() + (head * capacity_ + slot) * row_bytes, offset, row_bytes);
        offset += row_bytes;
      }
  }

  template <typename Visit>
  void visitState(size_t rows, Visit visit) {
    const size_t row_bytes = kDim * kHalfBytes;
    for (size_t layer = 0; layer < (draft_ ? 1 : 24); ++layer) {
      const auto suffix = std::to_string(layer);
      if (draft_ || layer % 4 == 3) {
        for (const std::string kind : {"key", "value"}) {
          for (size_t head = 0; head < kHeads; ++head)
            visit(kind + "_in" + suffix, head * capacity_ * row_bytes, rows * row_bytes);
        }
      } else {
        for (const std::string kind : {"conv", "state"}) {
          const auto name = kind + "_in" + suffix;
          visit(name, 0, graph.input(name).bytes());
        }
      }
    }
  }

  const Embeddings& embeddings_;
  bool draft_;
  size_t width_;
  size_t capacity_;
  dflash::KvWindowState window_;
  bool optimize_;
  bool ring_;
  size_t mask_position_ = std::numeric_limits<size_t>::max();
  std::array<double, 32> rotary_frequencies_{};
  const Decoder* gdn_producer_ = nullptr;
  std::array<std::array<GdnInputBinding, 2>, 24> gdn_bindings_{};
};

int64_t predict(Graph& head, const uint8_t* feature) {
  ablation::Scope ablation_scope(ablation::Selection);
  std::memcpy(head.input("embedding").host.data(), feature, kHidden * kHalfBytes);
  head.execute();
  float maximum = -std::numeric_limits<float>::infinity();
  int64_t token = -1;
  size_t offset = 0;
  for (int index = 0; index < 8; ++index) {
    const auto& result = head.output("logits" + std::to_string(index));
    const auto* logits = reinterpret_cast<const _Float16*>(result.host.data());
    const size_t size = result.bytes() / kHalfBytes;
    for (size_t column = 0; column < size; ++column) {
      const float score = logits[column];
      if (std::isfinite(score) && score > maximum) {
        maximum = score;
        token = offset + column;
      }
    }
    offset += size;
  }
  if (token < 0 || offset != kVocabulary) throw std::runtime_error("Invalid logits");
  return token;
}

bool stopped(int64_t token) { return !ablation::flag("XBLAST_ABLATION_IGNORE_EOS") && (token == kEOS || token == kAlternateEOS); }

struct Options {
  size_t candidates = 1;
  size_t prefix_stride = 0;
  bool optimize = false;
  bool release_draft = false;
  bool prefill32 = false;
  bool prefill2 = false;
  bool catchup = false;
  bool ring = false;
  bool share_kv = false;
  bool share_gdn = false;
  bool token_prefix = false;
  bool session = false;
};

struct PrefixSnapshot {
  Decoder::Snapshot target;
  Decoder::Snapshot draft;
  std::array<uint8_t, kHidden * kHalfBytes> hidden{};
  size_t wide_rows = 0;
};

void run(const std::string& directory, const std::string& manifest, int budget,
         const std::string& mode, const Options& options) {
  dflash::RequestResources resources;
  dflash::DecodeResourceAdapter pressure;
  const bool adaptive = pressure.enabled();
  const bool releasable = options.release_draft || resources.enabled() || adaptive;
  const bool speculative = mode == "mtp" || mode == "fast-mtp";
  const bool fixed_block = mode == "target" || mode == "mtp";
  if (adaptive && (!speculative || fixed_block || resources.enabled() || options.release_draft)) {
    throw std::invalid_argument("Decode pressure requires fast-mtp and a single decode-time controller");
  }
  const bool force_reject = std::getenv("XBLAST_MTP_FORCE_REJECT") != nullptr;
  const bool trace_state = std::getenv("XBLAST_MTP_TRACE_STATE") != nullptr;
  const auto loaded = Clock::now();
  const Embeddings embeddings(directory + "/embedding.fp16");
  const bool s1_decode = mode == "s1" || mode == "s1-prefill2";
  std::string variant;
  if (s1_decode) variant = "-s1";
  else if (options.candidates > 1) variant = "-s" + std::to_string(options.candidates + 1);
  dflash::QnnRuntime shared_backend;
  const auto* backend_owner = shared_backend.backendOwnerForSharing();
  if (releasable) setenv("XBLAST_KEEP_QNN_LIBRARIES", "1", 1);
  if (backend_owner && !shared_backend.open()) throw std::runtime_error("Cannot initialize shared QNN backend");
  std::unique_ptr<Decoder> prefill;
  auto target_owner = std::make_unique<Decoder>(directory, "target", embeddings, variant, options.optimize,
                                                 adaptive, options.ring, backend_owner);
  Graph head(directory + "/mtp_head.bin", "mtp_head", false, backend_owner);
  std::unique_ptr<Decoder> draft;
  std::unique_ptr<Graph> catchup;
  auto loadDraft = [&] {
    return std::make_unique<Decoder>(directory, "draft", embeddings, "", options.optimize,
                                     releasable, options.ring, backend_owner);
  };
  auto loadCatchup = [&] {
    return std::make_unique<Graph>(directory + "/mtp_catchup.bin", "mtp_catchup", releasable, backend_owner);
  };
  struct DraftGraphs {
    std::unique_ptr<Decoder> decoder;
    std::unique_ptr<Graph> catchup;
  };
  dflash::DraftLifecycle<DraftGraphs> draft_worker;
  dflash::DraftLifecycle<int> cold_worker;
  struct ColdGraphs {
    std::unique_ptr<Decoder> prefill;
    std::unique_ptr<Decoder> tail;
  };
  if (speculative && !resources.enabled() && !adaptive) {
    draft = loadDraft();
    if (options.catchup) catchup = loadCatchup();
  }
  if (options.prefill32)
    prefill = std::make_unique<Decoder>(directory, "target", embeddings, "-s32", options.optimize, adaptive, options.ring, backend_owner);
  std::unique_ptr<Decoder> prefill2;
  const bool has_prefill2 = mode == "s1-prefill2" || (options.prefill2 && target_owner->width() != 2);
  if (has_prefill2)
    prefill2 = std::make_unique<Decoder>(directory, "target", embeddings, "", options.optimize, adaptive, options.ring, backend_owner);
  size_t gdn_views = 0;
  double gdn_registration_ms = 0;
  auto connectSharedState = [&] {
    target_owner->releaseGdnHandoff();
    if (options.share_kv) {
      if (prefill) prefill->sharePastWith(*target_owner);
      if (prefill2) prefill2->sharePastWith(*target_owner);
    }
    if (options.share_gdn && prefill && target_owner->width() == 2 && !prefill2) {
      const auto start = Clock::now();
      gdn_views = target_owner->bindGdnHandoffFrom(*prefill);
      gdn_registration_ms += elapsed(start);
    }
  };
  connectSharedState();
  dflash::Qwen3Tokenizer tokenizer;
  if (!tokenizer.load(directory + "/tokenizer.json")) throw std::runtime_error("Cannot load tokenizer");
  std::cout << "[setup] ms=" << elapsed(loaded) << " gdn_views=" << gdn_views
            << " gdn_registration_ms=" << gdn_registration_ms << '\n';
  std::ifstream requests(manifest);
  if (!requests) throw std::runtime_error("Cannot open manifest");
  std::string row;
  int request = 0;
  int64_t reuse_last_emitted = -1;
  std::vector<int64_t> cached_prompt;
  std::vector<PrefixSnapshot> snapshots;
  dflash::SessionDraftState<Decoder::Snapshot> session_draft;
  auto prefixBytes = [&] {
    size_t bytes = cached_prompt.size() * sizeof(int64_t);
    for (const auto& saved : snapshots)
      bytes += saved.target.bytes.size() + saved.draft.bytes.size() + saved.hidden.size();
    return bytes;
  };
  std::array<uint8_t, kHidden * kHalfBytes> session_hidden{};
  dflash::DraftReplayRows<Decoder::Snapshot> replay(kHidden * kHalfBytes);
  while (std::getline(requests, row)) {
    if (!sustained::instance().next()) break;
    std::istringstream input(row);
    std::vector<int64_t> prompt;
    int64_t token;
    while (input >> token) prompt.push_back(token);
    if (options.session && std::getenv("XBLAST_REUSE_CHAT_SUFFIX") && !prompt.empty() &&
        prompt.front() == 248046 && reuse_last_emitted == prompt.front()) prompt.erase(prompt.begin());
    if (prompt.empty() || !input.eof()) throw std::runtime_error("Invalid prompt token row");
    pressure.setPrefillNeeded(!options.session && requests.peek() != std::ifstream::traits_type::eof());
    if (adaptive && cold_worker.finishRelease() && pressure.pending() == dflash::ResourceAction::ReleaseCold)
      pressure.complete(true, 0, target_owner->width());
    if (adaptive && draft_worker.finishRelease() && pressure.pending() == dflash::ResourceAction::ReleaseDraft)
      pressure.complete(true, 0, target_owner->width());
    const bool load_admitted = !adaptive || pressure.loadAllowed();
    if (adaptive && !(options.session && request) && !cold_worker.busy() && pressure.level() < 2 && pressure.loadAllowed(true)) {
      bool changed = false;
      if (options.prefill32 && !prefill) {
        prefill = std::make_unique<Decoder>(directory, "target", embeddings, "-s32", options.optimize, true, options.ring, backend_owner);
        changed = true;
      }
      if (has_prefill2 && !prefill2) {
        prefill2 = std::make_unique<Decoder>(directory, "target", embeddings, "", options.optimize, true, options.ring, backend_owner);
        changed = true;
      }
      if (changed) connectSharedState();
    }
    const bool continuing = options.session && request != 0;
    const size_t session_rows = continuing ? target_owner->position() : 0;
    if (!options.ring && session_rows + prompt.size() > target_owner->capacity())
      throw std::runtime_error("Prompt exceeds the Target context");
    const auto started = Clock::now();
    double draft_load_ms = 0, draft_release_ms = 0, prefix_save_ms = 0, prefix_restore_ms = 0;
    const auto decision = resources.begin(options.session, prefixBytes());
    if (!decision.keep_prefix || !pressure.allowsCaches() || (adaptive && !draft && !load_admitted)) {
      cached_prompt = {};
      std::vector<PrefixSnapshot>().swap(snapshots);
    }
    const bool use_draft = speculative && !decision.target_only &&
        (!adaptive || (pressure.allowsDraft() && !draft_worker.busy() && (draft || load_admitted)));
    const bool release_draft = options.release_draft || decision.release_draft;
    const size_t prefix_stride = decision.keep_prefix && pressure.allowsCaches() && (!adaptive || use_draft)
        ? options.prefix_stride : 0;
    size_t released_arena_bytes = 0, session_snapshot_bytes = 0;
    auto releaseDraft = [&] {
      if (!draft) return;
      const auto start = Clock::now();
      released_arena_bytes += draft->graph.backingBytes() + (catchup ? catchup->backingBytes() : 0);
      catchup.reset();
      draft.reset();
      draft_release_ms += elapsed(start);
    };
    if (decision.target_only) releaseDraft();
    const bool reloading = use_draft && !draft;
    const bool try_defer_draft = reloading && dflash::firstTokenBeforeDraft(resources.enabled());
    bool defer_draft = try_defer_draft && continuing;
    auto reloadDraft = [&] {
      const auto start = Clock::now();
      draft = loadDraft();
      if (options.catchup) catchup = loadCatchup();
      draft_load_ms = elapsed(start);
    };
    if (reloading && !defer_draft && !(try_defer_draft && prefix_stride)) reloadDraft();
    if (continuing) target_owner->resetCounts();
    else target_owner->reset();
    head.resetCounts();
    if (draft) {
      if (continuing && reloading) {
        draft->restore(session_draft.restoreAt(session_rows));
        session_draft.clear();
      } else if (continuing) draft->resetCounts();
      else draft->reset();
    }
    if (catchup) catchup->resetCounts();
    for (auto* decoder : {prefill.get(), prefill2.get()}) {
      if (!decoder) continue;
      if (continuing) decoder->resetCounts();
      else decoder->reset();
    }
    const bool wide_session = continuing && prefill && !adaptive &&
        ablation::flag("XBLAST_SESSION_WIDE") && prompt.size() >= prefill->width();
    double session_handoff_ms = 0;
    if (wide_session) {
      const auto start = Clock::now();
      prefill->adopt(*target_owner);
      session_handoff_ms += elapsed(start);
    }
    Decoder& tail = !continuing && prefill2 ? *prefill2 : *target_owner;
    if (!continuing) replay.reset();
    auto previous = session_hidden;
    size_t hidden_copy_bytes = 0;
    // Existing S32 exports GDN/conv state only at row31: never commit padding.
    const size_t wide_rows = prefill && (!continuing || wide_session)
        ? prompt.size() / prefill->width() * prefill->width() : 0;
    size_t offset = 0, restored_bytes = 0;
    size_t matched_rows = 0;
    const Decoder::Snapshot* deferred_prefix = nullptr;
    if (prefix_stride) {
      matched_rows = dflash::commonTokenPrefix(cached_prompt, prompt);
      snapshots.erase(std::remove_if(snapshots.begin(), snapshots.end(), [&](const auto& saved) {
        const auto end = saved.target.position();
        if (end > matched_rows) return true;
        if (prefill && saved.wide_rows != std::min(end, wide_rows)) return true;
        return end != prompt.size() && end > wide_rows && (end - wide_rows) % tail.width() != 0;
      }), snapshots.end());
      if (try_defer_draft) {
        defer_draft = !snapshots.empty() && snapshots.back().target.position() == prompt.size();
        if (!defer_draft) {
          reloadDraft();
          draft->reset();
        }
      }
      if (!snapshots.empty()) {
        const auto start = Clock::now();
        const auto& saved = snapshots.back();
        offset = saved.target.position();
        Decoder& decoder = prefill && offset && offset <= wide_rows ? *prefill : tail;
        decoder.restore(saved.target);
        if (draft) draft->restore(saved.draft);
        else if (defer_draft) deferred_prefix = &saved.draft;
        previous = saved.hidden;
        restored_bytes = saved.target.bytes.size() + saved.draft.bytes.size() + previous.size();
        prefix_restore_ms = elapsed(start);
      }
      cached_prompt = prompt;
    }
    const size_t checkpoint_rows = offset;
    const size_t replayed_rows = options.token_prefix ? matched_rows - checkpoint_rows : 0;
    auto savePrefix = [&](Decoder& decoder, size_t end) {
      if (!prefix_stride ||
          (end != prompt.size() && end % prefix_stride))
        return;
      const auto start = Clock::now();
      PrefixSnapshot saved{decoder.snapshot(), {}, previous, std::min(end, wide_rows)};
      if (draft) saved.draft = draft->snapshot();
      snapshots.push_back(std::move(saved));
      prefix_save_ms += elapsed(start);
    };
    auto fillDraftHistory = [&](const uint8_t* features, std::array<uint8_t, kHidden * kHalfBytes>& prior,
                                size_t offset, size_t count) {
      if (catchup) {
        size_t index = 1;
        if (session_rows + offset)
          draft->fillHistory(*catchup, prompt.data() + offset, prior.data(), 1, hidden_copy_bytes);
        while (index < count) {
          const size_t rows = std::min(count - index, size_t(16));
          draft->fillHistory(*catchup, prompt.data() + offset + index, features + (index - 1) * previous.size(),
                             rows, hidden_copy_bytes);
          index += rows;
        }
      } else if (draft) {
        for (size_t index = 0; index < count; ++index) {
          if (session_rows + offset + index) {
            const uint8_t* feature = options.optimize && index ? features + (index - 1) * prior.size() : prior.data();
            draft->execute(prompt.data() + offset + index, 1, feature);
            hidden_copy_bytes += previous.size();
            draft->commit(1);
          }
          if (!options.optimize) {
            std::memcpy(prior.data(), features + index * prior.size(), prior.size());
            hidden_copy_bytes += prior.size();
          }
        }
      }
    };
    std::vector<uint8_t> deferred_features;
    if (defer_draft) deferred_features.reserve(prompt.size() * previous.size());
    auto prefill_chunk = [&](Decoder& decoder, size_t offset, size_t count) {
      decoder.execute(prompt.data() + offset, count);
      decoder.commit(count);
      const auto* features = decoder.feature(0);
      if (defer_draft) {
        deferred_features.insert(deferred_features.end(), features, features + count * previous.size());
      } else if (draft) {
        fillDraftHistory(features, previous, offset, count);
      } else if (adaptive) {
        for (size_t index = 0; index < count; ++index) {
          if (session_rows + offset + index) replay.append(prompt[offset + index], previous.data());
          std::memcpy(previous.data(), decoder.feature(index), previous.size());
        }
      }
      if (defer_draft || catchup || options.optimize || offset + count == prompt.size() || prefix_stride) {
        std::memcpy(previous.data(), decoder.feature(count - 1), previous.size());
        hidden_copy_bytes += previous.size();
      }
      savePrefix(decoder, offset + count);
    };
    if (prefill && offset <= wide_rows && wide_rows) {
      for (; offset < wide_rows;) {
        const size_t rows = std::min(prefill->width(), wide_rows - offset);
        prefill_chunk(*prefill, offset, rows);
        offset += rows;
      }
      const auto handoff_start = Clock::now();
      tail.adopt(*prefill);
      if (wide_session) session_handoff_ms += elapsed(handoff_start);
    }
    for (; offset < prompt.size();) {
      const size_t rows = std::min(tail.width(), prompt.size() - offset);
      prefill_chunk(tail, offset, rows);
      offset += rows;
    }
    if (&tail != target_owner.get()) target_owner->adopt(tail);
    const size_t prefix_rows = options.token_prefix ? matched_rows : checkpoint_rows;
    int64_t current = predict(head, previous.data());
    const double ttft = elapsed(started);
    std::cout << "[session-ingest] wide=" << wide_session << " width=" << (wide_session ? prefill->width() : tail.width())
              << " handoff_ms=" << session_handoff_ms << '\n';
    if (defer_draft) {
      dflash::publishFirstToken(current, started);
      reloadDraft();
      if (deferred_prefix) {
        draft->restore(*deferred_prefix);
      } else {
        draft->restore(session_draft.restoreAt(session_rows));
        session_draft.clear();
        auto draft_previous = session_hidden;
        for (size_t offset = 0; offset < prompt.size(); offset += tail.width()) {
          const auto* features = deferred_features.data() + offset * previous.size();
          if (offset) std::memcpy(draft_previous.data(), features - previous.size(), previous.size());
          fillDraftHistory(features, draft_previous, offset, std::min(tail.width(), prompt.size() - offset));
        }
      }
    }
    ablation::begin();
    const auto decode_start = Clock::now();
    const int prefill_calls = target_owner->graph.calls;
    const double target_prefill_ms = target_owner->graph.ms, head_prefill_ms = head.ms;
    const double draft_prefill_ms = draft ? draft->graph.ms : 0;
    const int reuse_draft_prefill_calls = draft ? draft->graph.calls : 0;
    const int reuse_catchup_prefill_calls = catchup ? catchup->calls : 0;
    const double reuse_catchup_prefill_ms = catchup ? catchup->ms : 0;
    const double prefill_commit_ms = target_owner->commit_ms;
    std::vector<int64_t> generated{current};
    sustained::instance().tokens(generated.size());
    int accepted = 0, proposed = 0, speculation_rounds = 0;
    double first_additional_ms = -1.0;
    std::vector<int64_t> pending;
    pending.reserve(target_owner->width());
    std::vector<int64_t> block;
    block.reserve(target_owner->width());
    const size_t prefill_copied = target_owner->copied_bytes;
    const size_t prefill_rebound = target_owner->rebound_bytes;
    const bool separate_tail = &tail != target_owner.get();
    const size_t tail_handoff_bytes = separate_tail ? tail.handoff_bytes : 0;
    const double tail_handoff_ms = separate_tail ? tail.handoff_ms : 0;
    const size_t tail_gdn_bytes = separate_tail ? tail.gdn_handoff_copied_bytes : 0;
    const auto prefill32_calls = prefill ? prefill->graph.calls : 0;
    const auto prefill32_ms = prefill ? prefill->graph.ms : 0;
    const auto prefill2_calls = prefill2 ? prefill2->graph.calls : 0;
    int prior_target_calls = 0, retired_draft_calls = 0, retired_catchup_calls = 0;
    double retired_draft_ms = 0, retired_catchup_ms = 0;
    double prior_target_ms = 0, prior_commit_ms = 0;
    size_t prior_copied = 0, prior_rebound = 0;
    auto replaceTarget = [&](bool narrow) {
      const auto start = Clock::now();
      const auto saved = target_owner->snapshot();
      const size_t old_width = target_owner->width();
      const size_t wide_width = options.candidates + 1;
      prior_target_calls += target_owner->graph.calls;
      prior_target_ms += target_owner->graph.ms;
      prior_commit_ms += target_owner->commit_ms;
      prior_copied += target_owner->copied_bytes;
      prior_rebound += target_owner->rebound_bytes;
      target_owner->releaseGdnHandoff();
      target_owner.reset();
      auto open = [&](bool single) {
        auto replacement = std::make_unique<Decoder>(directory, "target", embeddings, single ? "-s1" : variant,
                                                       options.optimize, true, options.ring, backend_owner);
        if (replacement->width() != (single ? 1 : wide_width)) throw std::runtime_error("MTP graph width mismatch");
        replacement->restore(saved);
        if (std::getenv("XBLAST_VALIDATE_TARGET_SWITCH") &&
            replacement->snapshot().bytes != saved.bytes) throw std::runtime_error("MTP state changed on switch");
        target_owner = std::move(replacement);
        connectSharedState();
      };
      bool success = true;
      try { open(narrow); }
      catch (const std::exception& error) {
        std::cerr << "[target-switch] error=" << error.what() << '\n';
        open(old_width == 1);
        success = false;
      }
      std::cout << "[target-switch] physical_width=" << target_owner->width() << " switch_ms=" << elapsed(start)
                << " saved_state_bytes=" << saved.bytes.size() << " success=" << success << '\n';
      return success;
    };
    if (adaptive) dflash::resourceSnapshot("decode-start");
    if (trace_state) target_owner->traceState();
    while (generated.size() < static_cast<size_t>(budget) && !stopped(current)) {
      ablation::Round ablation_round(target_owner->position());
      if (adaptive) {
        using dflash::ResourceAction;
        auto complete = [&](bool success) { pressure.complete(success, generated.size(), target_owner->width()); };
        if (cold_worker.finishRelease() && pressure.pending() == ResourceAction::ReleaseCold) complete(true);
        if (draft_worker.finishRelease() && pressure.pending() == ResourceAction::ReleaseDraft) complete(true);
        if (pressure.pending() == ResourceAction::RestoreDraft) {
          try {
            if (auto loaded = draft_worker.takeReady()) {
              if (pressure.acceptsLoaded() && replay.usable()) {
                replay.replay([&](const auto& saved) { loaded->decoder->restore(saved); },
                              [&](int64_t token, const uint8_t* feature) {
                  loaded->decoder->execute(&token, 1, feature);
                  loaded->decoder->commit(1);
                });
                dflash::checkDraftBoundary(target_owner->position(), loaded->decoder->position(), 1);
                draft = std::move(loaded->decoder);
                catchup = std::move(loaded->catchup);
                std::cout << "[draft-replay] rows=" << replay.rows() << " target_end=" << target_owner->position()
                          << " draft_end=" << draft->position() << '\n';
                replay.reset();
                complete(true);
              } else {
                draft_worker.release(std::make_unique<DraftGraphs>(std::move(*loaded)));
                complete(false);
              }
            }
          } catch (const std::exception& error) {
            std::cerr << "[decode-draft] resume_failed=" << error.what() << '\n';
            complete(false);
          }
        }
        const auto action = pressure.next(generated.size(), budget - generated.size());
        if (action == ResourceAction::EvictCaches) {
          std::vector<int64_t>().swap(cached_prompt);
          std::vector<PrefixSnapshot>().swap(snapshots);
          complete(true);
        } else if (action == ResourceAction::ReleaseCold) {
          target_owner->releaseGdnHandoff();
          if (prefill || prefill2) {
            cold_worker.release(std::make_unique<ColdGraphs>(ColdGraphs{std::move(prefill), std::move(prefill2)}));
          } else complete(true);
        } else if (action == ResourceAction::ReleaseDraft) {
          if (draft) {
            replay.save(draft->snapshot());
            retired_draft_ms += draft->graph.ms;
            retired_draft_calls += draft->graph.calls;
            if (catchup) { retired_catchup_ms += catchup->ms; retired_catchup_calls += catchup->calls; }
            draft_worker.release(std::make_unique<DraftGraphs>(DraftGraphs{std::move(draft), std::move(catchup)}));
          } else complete(true);
        } else if (action == ResourceAction::NarrowTarget) {
          complete(replaceTarget(true));
        } else if (action == ResourceAction::RestoreWide) {
          complete(replaceTarget(false));
        } else if (action == ResourceAction::RestoreDraft) {
          if (!replay.usable() || draft_worker.busy() || !pressure.reserveDraftLoad()) complete(false);
          else {
            try {
              draft_worker.load([&] {
                DraftGraphs loaded{loadDraft(), options.catchup ? loadCatchup() : nullptr};
                loaded.decoder->reset();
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
      const size_t available = static_cast<size_t>(budget) - generated.size();
      const size_t anchor_row = pending.size();
      block.assign(pending.begin(), pending.end());
      block.push_back(current);
      const size_t count = draft ? std::min({options.candidates, available - 1,
                                            target_owner->width() - block.size()}) : 0;
      speculation_rounds += count > 0;
      const bool advance_draft = draft && (count || available > 1 || options.session);
      Decoder::Rollout draft_boundary;
      const size_t extra_rows = count ? count - 1 : 0;
      if (advance_draft) {
        draft->execute(&current, 1, previous.data());
        hidden_copy_bytes += previous.size();
        draft->commit(1);
        draft_boundary = draft->checkpoint(extra_rows);
      }
      for (size_t index = 0; index < count; ++index) {
        const int64_t token = predict(head, draft->feature(0));
        block.push_back(token);
        ++proposed;
        if (stopped(token) || index + 1 == count) break;
        draft->execute(&block.back(), 1, draft->feature(0));
        hidden_copy_bytes += previous.size();
        draft->commit(1);
      }
      if (advance_draft) draft->rewind(draft_boundary, extra_rows);
      target_owner->execute(block.data(), block.size());
      size_t boundary = anchor_row;
      bool accepted_eos = false;
      while (true) {
        current = predict(head, target_owner->feature(boundary));
        if (boundary + 1 == block.size() || force_reject || current != block[boundary + 1]) break;
        ++accepted;
        generated.push_back(current);
        if (first_additional_ms < 0) first_additional_ms = elapsed(started);
        ++boundary;
        if (stopped(current) && !options.session) {
          accepted_eos = true;
          break;
        }
        if (!catchup) {
          draft->execute(&current, 1, target_owner->feature(boundary - 1));
          hidden_copy_bytes += previous.size();
          draft->commit(1);
        }
        if (stopped(current)) {
          accepted_eos = true;
          break;
        }
      }
      if (catchup && boundary > anchor_row && (!accepted_eos || options.session))
        draft->fillHistory(*catchup, block.data() + anchor_row + 1, target_owner->feature(anchor_row),
                           boundary - anchor_row, hidden_copy_bytes);
      if (!fixed_block || boundary + 1 == target_owner->width()) {
        target_owner->commit(boundary + 1);
        if (trace_state) target_owner->traceState();
        pending.clear();
      } else {
        pending.assign(block.begin(), block.begin() + boundary + 1);
      }
      if (adaptive && !draft) replay.append(block.front(), previous.data());
      std::memcpy(previous.data(), target_owner->feature(boundary), previous.size());
      hidden_copy_bytes += previous.size();
      ablation_round.accepted = boundary-anchor_row;
      ablation_round.emitted = boundary-anchor_row + !accepted_eos;
      if (accepted_eos) {
        sustained::instance().tokens(generated.size());
        break;
      }
      generated.push_back(current);
      sustained::instance().tokens(generated.size());
      if (first_additional_ms < 0) first_additional_ms = elapsed(started);
    }
    const double decode_ms = elapsed(decode_start);
    ablation::report();
    const int verify_calls = prior_target_calls + target_owner->graph.calls - prefill_calls;
    const double decode_target_ms = prior_target_ms + target_owner->graph.ms - target_prefill_ms;
    const double decode_draft_ms = std::max(0.0, retired_draft_ms + (draft ? draft->graph.ms : 0) - draft_prefill_ms);
    const double decode_commit_ms = prior_commit_ms + target_owner->commit_ms - prefill_commit_ms;
    const size_t decode_copy_bytes = prior_copied + target_owner->copied_bytes - prefill_copied;
    const size_t decode_rebound_bytes = prior_rebound + target_owner->rebound_bytes - prefill_rebound;
    const auto finalized = Clock::now();
    if (options.session) {
      const size_t end = session_rows + prompt.size() + generated.size();
      const size_t uncommitted = end - target_owner->position();
      if (uncommitted) {
        const auto* tokens = generated.data() + generated.size() - uncommitted;
        const size_t start = target_owner->position();
        target_owner->execute(tokens, uncommitted);
        if (draft) {
          for (size_t row = 0; row < uncommitted; ++row) {
            if (start + row <= draft->position()) continue;
            draft->execute(tokens + row, 1, row ? target_owner->feature(row - 1) : previous.data());
            draft->commit(1);
          }
        } else if (adaptive) {
          for (size_t row = 0; row < uncommitted; ++row)
            replay.append(tokens[row], row ? target_owner->feature(row - 1) : previous.data());
        }
        std::memcpy(previous.data(), target_owner->feature(uncommitted - 1), previous.size());
        target_owner->commit(uncommitted);
      }
      if (draft) dflash::checkDraftBoundary(end, draft->position(), 1);
      session_hidden = previous;
      std::cout << "[session-state] end=" << end << " draft=" << bool(draft)
                << " replay_rows=" << replay.rows() << " replay_usable=" << replay.usable() << '\n';
      if (draft && release_draft) {
        auto snapshot = draft->snapshot();
        session_snapshot_bytes = snapshot.bytes.size();
        session_draft.save(end, draft->position(), 1, std::move(snapshot));
      }
    }
    const double session_finalize_ms = options.session ? elapsed(finalized) : 0;
    target_owner->graph.check();
    if (prefill) prefill->graph.check();
    if (prefill2) prefill2->graph.check();
    head.check();
    if (draft) draft->graph.check();
    if (catchup) catchup->check();
    const double draft_ms = retired_draft_ms + (draft ? draft->graph.ms : 0);
    const int draft_calls = retired_draft_calls + (draft ? draft->graph.calls : 0);
    const double catchup_ms = retired_catchup_ms + (catchup ? catchup->ms : 0);
    const int catchup_calls = retired_catchup_calls + (catchup ? catchup->calls : 0);
    const size_t draft_evicted = draft ? draft->evicted() : 0;
    if (release_draft) releaseDraft();
    resources.end(prefixBytes(), released_arena_bytes, session_snapshot_bytes);
    size_t snapshot_bytes = 0;
    for (const auto& saved : snapshots)
      snapshot_bytes += saved.target.bytes.size() + saved.draft.bytes.size() + saved.hidden.size();
    std::cout << "[mtp] request=" << request++ << " prompt=" << prompt.size() << " ttft_ms=" << ttft
              << " total_ms=" << elapsed(started)
              << " draft_prefill_calls=" << reuse_draft_prefill_calls
              << " draft_prefill_ms=" << draft_prefill_ms
              << " catchup_prefill_calls=" << reuse_catchup_prefill_calls
              << " catchup_prefill_ms=" << reuse_catchup_prefill_ms
              << " tail_prefill_calls=" << prefill_calls
              << " first_additional_ms=" << first_additional_ms
              << " decode_ms=" << decode_ms << " target_calls=" << prior_target_calls + target_owner->graph.calls
              << " prefill2_calls=" << prefill2_calls
              << " prefill32_calls=" << prefill32_calls
              << " prefill32_ms=" << prefill32_ms
              << " verify_calls=" << verify_calls << " target_ms=" << prior_target_ms + target_owner->graph.ms
              << " decode_target_ms=" << decode_target_ms
              << " decode_head_ms=" << head.ms - head_prefill_ms
              << " decode_draft_ms=" << decode_draft_ms
              << " decode_commit_ms=" << decode_commit_ms
              << " target_commit_ms=" << prior_commit_ms + target_owner->commit_ms << " head_ms=" << head.ms
              << " head_calls=" << head.calls << " draft_ms=" << draft_ms
              << " draft_calls=" << draft_calls << " accepted=" << accepted
              << " catchup_calls=" << catchup_calls << " catchup_ms=" << catchup_ms
              << " prefix_rows=" << prefix_rows << " prefix_saved_bytes=" << snapshot_bytes
              << " prefix_checkpoint_rows=" << checkpoint_rows << " prefix_replay_rows=" << replayed_rows
              << " session_rows=" << session_rows << " session_finalize_ms=" << session_finalize_ms
              << " target_evicted=" << target_owner->evicted() << " draft_evicted=" << draft_evicted
              << " handoff_bytes=" << target_owner->handoff_bytes + tail_handoff_bytes
              << " handoff_ms=" << target_owner->handoff_ms + tail_handoff_ms
              << " gdn_handoff_copied_bytes=" << target_owner->gdn_handoff_copied_bytes + tail_gdn_bytes
              << " gdn_handoff_shared_bytes=" << target_owner->gdn_handoff_shared_bytes
              << " prefix_restored_bytes=" << restored_bytes << " prefix_save_ms=" << prefix_save_ms
              << " prefix_restore_ms=" << prefix_restore_ms << " draft_load_ms=" << draft_load_ms
              << " draft_release_ms=" << draft_release_ms << " hidden_copy_bytes=" << hidden_copy_bytes
              << " decode_state_copy_bytes=" << decode_copy_bytes
              << " decode_state_rebound_bytes=" << decode_rebound_bytes
              << " proposed=" << proposed << " speculation_rounds=" << speculation_rounds << " tokens=";
    for (size_t index = 0; index < generated.size(); ++index) {
      std::cout << (index ? "," : "") << generated[index];
    }
    if (!generated.empty()) reuse_last_emitted = generated.back();
    std::cout << "\n[text] " << tokenizer.decode(generated) << '\n' << std::flush;
  }
  sustained::instance().finish();
  if (!request) throw std::runtime_error("Empty manifest");
}

}

int main(int argc, char** argv) {
  try {
    if (!std::getenv("XBLAST_MMAP_CONTEXT")) setenv("XBLAST_MMAP_CONTEXT", "1", 0);
    if (argc < 5) {
      throw std::runtime_error("Usage: xblast-mtp MODEL_DIR MANIFEST MAX_NEW MODE [prefill32] [prefill2] [--candidates N] [--optimized] [--prefix N|--prefix-token N|--session] [--ring] [--share-kv] [--share-gdn] [--release-draft] [--catchup]");
    }
    const auto budget = std::stoi(argv[3]);
    const std::string mode = argv[4];
    if (budget < 1 || (mode != "target" && mode != "s1" && mode != "s1-prefill2" && mode != "mtp" &&
                       mode != "fast-target" && mode != "fast-mtp")) {
      throw std::runtime_error("Invalid mode or budget");
    }
    Options options;
    for (int index = 5; index < argc; ++index) {
      const std::string flag = argv[index];
      if (flag == "prefill32") options.prefill32 = true;
      else if (flag == "prefill2") options.prefill2 = true;
      else if (flag == "--optimized") options.optimize = true;
      else if (flag == "--release-draft") options.release_draft = true;
      else if (flag == "--catchup") options.catchup = true;
      else if (flag == "--ring") options.ring = true;
      else if (flag == "--share-kv") options.share_kv = true;
      else if (flag == "--share-gdn") options.share_gdn = true;
      else if (flag == "--session") options.session = true;
      else if ((flag == "--candidates" || flag == "--prefix" || flag == "--prefix-token") && index + 1 < argc) {
        const int value = std::stoi(argv[++index]);
        if (value < 1 || (flag == "--candidates" && value > 3))
          throw std::runtime_error("Invalid argument for " + flag);
        if (flag == "--candidates") options.candidates = value;
        else {
          options.prefix_stride = value;
          options.token_prefix = flag == "--prefix-token";
        }
      } else throw std::runtime_error("Unknown or incomplete option " + flag);
    }
    if (options.session && options.prefix_stride) throw std::runtime_error("Use either session or prefix reuse");
    run(argv[1], argv[2], budget, mode, options);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
