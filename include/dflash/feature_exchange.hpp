#include "dflash/ablation_profile.hpp"
#pragma once
#include "dflash/runtime_session.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dflash {

inline void copyFeatureRows(const uint8_t* source, TensorBuffer& destination,
                            size_t destination_offset, size_t bytes) {
  ablation::Scope ablation_scope(ablation::Feature);
  if (destination.desc.dtype != QNN_DATATYPE_FLOAT_16 ||
      destination_offset > destination.bytes() || bytes > destination.bytes() - destination_offset) {
    throw std::runtime_error("Feature copy exceeds FP16 input");
  }
  ablation::copied(ablation::Feature,bytes);
  std::memcpy(destination.host.data() + destination_offset, source, bytes);
}

class FeatureExchange {
 public:
  struct Page {
    TensorBuffer output;
    std::vector<TensorBuffer> inputs;
    int64_t begin = -1;
    int count = 0;
  };

  bool enabled() const { return enabled_; }
  bool awaitingDraft() const { return ready_ && !shared_ && original_input_.host.empty(); }
  void detachDraft() {
    if (shared_) throw std::logic_error("Draft detach requires page-copy or disabled feature exchange");
    original_input_ = {};
  }

  void initializeCopyTargets(QnnRuntime& prefill_runtime, QnnRuntime& verify_runtime,
                             TargetGraphSession& prefill, TargetGraphSession& verify,
                             int prefill_rows, int delta_rows, int width, int retained_rows) {
    if (ready_) return;
    enabled_ = true;
    shared_ = false;
    prefill_rows_ = prefill_rows;
    delta_rows_ = delta_rows;
    row_bytes_ = size_t(width) * sizeof(uint16_t);
    if (prefill.binding().extra_outputs.size() != 1 || verify.binding().extra_outputs.size() != 1) {
      throw std::runtime_error("Resource ladder requires packed Target features");
    }
    prefill_index_ = prefill.binding().extra_outputs.front();
    const auto desc = prefill.outputs().at(prefill_index_).desc;
    const size_t pages = (retained_rows + prefill_rows - 1) / prefill_rows + 1;
    for (size_t index = 0; index < pages; ++index) {
      Page page;
      page.output = prefill_runtime.makeSharedTensor(desc, QNN_TENSOR_TYPE_APP_READ, delta_rows * row_bytes_);
      if (page.output.desc.dtype != QNN_DATATYPE_FLOAT_16 || page.output.bytes() != size_t(prefill_rows) * row_bytes_) {
        throw std::runtime_error("Incompatible prefill feature page");
      }
      backing_bytes_ += page.output.host.size();
      prefill_pages_.push_back(std::move(page));
    }
    rebindVerify(verify_runtime, verify);
    ready_ = true;
  }

  size_t detachPrefill() {
    if (shared_) throw std::logic_error("Cold prefill release requires page-copy");
    size_t copied = 0;
    for (auto& page : prefill_pages_) {
      const size_t bytes = page.output.host.size();
      if (page.output.mem_handle) backing_bytes_ -= bytes;
      std::vector<uint8_t> storage(bytes, 0);
      const size_t live = size_t(page.count) * row_bytes_;
      if (live) std::memcpy(storage.data(), page.output.host.data(), live);
      copied += live;
      page.output.host.external = nullptr;
      page.output.host.external_size = 0;
      page.output.host.owned = std::move(storage);
      page.output.mem_handle = nullptr;
      page.output.shared_buffer = false;
      page.output.bindClientBuffer(QNN_TENSOR_TYPE_APP_READ);
    }
    return copied;
  }

  void rebindPrefill(QnnRuntime& runtime, TargetGraphSession& session) {
    if (!ready_) return;
    prefill_index_ = session.binding().extra_outputs.at(0);
    for (auto& page : prefill_pages_) {
      if (page.output.mem_handle) backing_bytes_ -= page.output.host.size();
      page.output = runtime.makeSharedTensor(session.outputs().at(prefill_index_).desc,
          QNN_TENSOR_TYPE_APP_READ, delta_rows_ * row_bytes_);
      backing_bytes_ += page.output.host.size();
      page.begin = -1;
      page.count = 0;
    }
  }

  void detachVerify() {
    if (verify_page_.output.mem_handle) backing_bytes_ -= verify_page_.output.host.size();
    verify_page_ = {};
  }

  void rebindVerify(QnnRuntime& runtime, TargetGraphSession& session) {
    verify_index_ = session.binding().extra_outputs.at(0);
    const auto& desc = session.outputs().at(verify_index_).desc;
    detachVerify();
    verify_page_.output = runtime.makeSharedTensor(desc, QNN_TENSOR_TYPE_APP_READ, delta_rows_ * row_bytes_);
    backing_bytes_ += verify_page_.output.host.size();
    if (desc.dtype != QNN_DATATYPE_FLOAT_16 || verify_page_.output.bytes() != size_t(delta_rows_) * row_bytes_) {
      throw std::runtime_error("Incompatible wide Target feature page");
    }
  }

  void adoptConsumedHistory(int64_t end) {
    reset();
    consumed_end_ = end;
  }
  void initialize(QnnRuntime& prefill_runtime, QnnRuntime& verify_runtime, QnnRuntime& draft_runtime,
                  TargetGraphSession& prefill, TargetGraphSession& verify, DraftGraphSession& draft,
                  int prefill_rows, int delta_rows, int width, int retained_rows) {
    if (ready_) {
      if (!original_input_.host.empty()) return;
      draft_index_ = draft.binding().target_hidden_input;
      original_input_ = draft.inputs().at(draft_index_);
      return;
    }
    const char* setting = std::getenv("XBLAST_FEATURE_EXCHANGE");
    const std::string mode = setting ? setting : "off";
    if (mode == "off") return;
    if (mode != "copy" && mode != "shared") throw std::runtime_error("invalid feature exchange mode");
    enabled_ = true;
    shared_ = mode == "shared";
    prefill_rows_ = prefill_rows;
    delta_rows_ = delta_rows;
    row_bytes_ = size_t(width) * sizeof(uint16_t);
    if (prefill.binding().extra_outputs.size() != 1 || verify.binding().extra_outputs.size() != 1) {
      throw std::runtime_error("feature exchange requires packed Target graphs");
    }
    prefill_index_ = prefill.binding().extra_outputs.front();
    verify_index_ = verify.binding().extra_outputs.front();
    draft_index_ = draft.binding().target_hidden_input;
    original_input_ = draft.inputs().at(draft_index_);
    const auto input_desc = original_input_.desc;
    if (input_desc.dtype != QNN_DATATYPE_FLOAT_16 || original_input_.bytes() != row_bytes_ * delta_rows_) {
      throw std::runtime_error("feature exchange requires compatible FP16 Draft input");
    }
    auto create = [&](QnnRuntime& producer, const TensorDesc& output_desc, int rows) {
      if (output_desc.dtype != QNN_DATATYPE_FLOAT_16) throw std::runtime_error("Target features must be FP16");
      Page page;
      page.output = producer.makeSharedTensor(output_desc, QNN_TENSOR_TYPE_APP_READ, delta_rows_ * row_bytes_);
      if (page.output.bytes() != size_t(rows) * row_bytes_) throw std::runtime_error("Target feature shape mismatch");
      backing_bytes_ += page.output.host.size();
      for (int offset = 0; shared_ && offset < rows; ++offset) {
        page.inputs.push_back(draft_runtime.makeSharedView(input_desc, QNN_TENSOR_TYPE_APP_WRITE,
            producer, page.output, size_t(offset) * row_bytes_));
      }
      return page;
    };
    const size_t page_count = (retained_rows + prefill_rows_ - 1) / prefill_rows_ + 1;
    for (size_t index = 0; index < page_count; ++index) {
      prefill_pages_.push_back(create(prefill_runtime, prefill.outputs().at(prefill_index_).desc, prefill_rows_));
    }
    verify_page_ = create(verify_runtime, verify.outputs().at(verify_index_).desc, delta_rows_);
    ready_ = true;
    std::cout << "[feature-exchange-init] mode=" << mode << " prefill_pages=" << page_count
              << " backing_bytes=" << backing_bytes_ << " views=" << (shared_ ? page_count * prefill_rows_ + delta_rows_ : 0) << '\n';
  }

  void reset() {
    bytes_copied_ = zero_bytes_ = handoffs_ = published_rows_ = 0;
    consumed_end_ = 0;
    for (auto& page : prefill_pages_) { page.begin = -1; page.count = 0; }
    verify_page_.begin = -1;
    verify_page_.count = 0;
  }

  void preparePrefill(TargetGraphSession& session, int64_t position) {
    active_prefill_ = size_t(position / prefill_rows_) % prefill_pages_.size();
    auto& page = prefill_pages_[active_prefill_];
    page.begin = position;
    page.count = 0;
    auto& destination = session.outputs().at(prefill_index_);
    destination = page.output;
    destination.bindSharedBuffer(QNN_TENSOR_TYPE_APP_READ, page.output.mem_handle);
  }

  void publishPrefill(int count) {
    prefill_pages_[active_prefill_].count = count;
    published_rows_ += count;
  }

  void prepareVerify(TargetGraphSession& session, int64_t position, bool rows_saved = false) {
    if (!rows_saved && verify_page_.count && consumed_end_ < verify_page_.begin + verify_page_.count) {
      throw std::runtime_error("overwriting unconsumed verify features");
    }
    verify_page_.begin = position;
    verify_page_.count = 0;
    auto& destination = session.outputs().at(verify_index_);
    destination = verify_page_.output;
    destination.bindSharedBuffer(QNN_TENSOR_TYPE_APP_READ, verify_page_.output.mem_handle);
  }

  void publishVerify(int count) { verify_page_.count = count; published_rows_ += count; }

  void saveVerifyRows(std::vector<uint8_t>& destination, int count) const {
    const auto* data = verify_page_.output.host.data();
    destination.insert(destination.end(), data, data + size_t(count) * row_bytes_);
  }

  void replayVerifyRows(int64_t position, int count, const uint8_t* source) {
    std::memcpy(verify_page_.output.host.data(), source, size_t(count) * row_bytes_);
    verify_page_.begin = position;
    verify_page_.count = count;
    consumed_end_ = position;
  }

  int contiguousRows(int64_t position) {
    auto& page = find(position);
    return int(page.begin + page.count - position);
  }

  void fill(DraftGraphSession& draft, int64_t start, int count) {
  ablation::Scope ablation_scope(ablation::Feature);
    if (count == 0) {
      auto& destination = draft.inputs().at(draft_index_);
      destination = original_input_;
      destination.bindSharedBuffer(QNN_TENSOR_TYPE_APP_WRITE, original_input_.mem_handle);
      std::memset(destination.host.data(), 0, destination.bytes());
      zero_bytes_ += destination.bytes();
      return;
    }
    if (count <= 0 || count > delta_rows_) throw std::runtime_error("invalid feature consumption count");
    auto& page = find(start);
    const int offset = int(start - page.begin);
    if (offset + count > page.count) throw std::runtime_error("feature consumption crosses page");
    if (count < delta_rows_ && offset + count != page.count) {
      throw std::runtime_error("partial feature input would overwrite live future rows");
    }
    auto& destination = draft.inputs().at(draft_index_);
    if (shared_) {
      const auto& view = page.inputs.at(offset);
      destination = view;
      destination.bindSharedBuffer(QNN_TENSOR_TYPE_APP_WRITE, view.mem_handle);
      if (count < delta_rows_) {
        const size_t bytes = size_t(delta_rows_ - count) * row_bytes_;
        std::memset(destination.host.data() + size_t(count) * row_bytes_, 0, bytes);
        zero_bytes_ += bytes;
      }
    } else {
      destination = original_input_;
      destination.bindSharedBuffer(QNN_TENSOR_TYPE_APP_WRITE, original_input_.mem_handle);
      copyFeatureRows(page.output.host.data() + size_t(offset) * row_bytes_, destination, 0, size_t(count) * row_bytes_);
      bytes_copied_ += size_t(count) * row_bytes_;
      const size_t bytes = size_t(delta_rows_ - count) * row_bytes_;
      std::memset(destination.host.data() + size_t(count) * row_bytes_, 0, bytes);
      zero_bytes_ += bytes;
    }
    consumed_end_ = start + count;
    ++handoffs_;
  }

  void report() const {
    if (!enabled_) return;
    std::cout << "[feature-exchange] mode=" << (shared_ ? "shared" : "copy")
              << " copied_bytes=" << bytes_copied_ << " zero_bytes=" << zero_bytes_
              << " handoffs=" << handoffs_ << " published_rows=" << published_rows_
              << " backing_bytes=" << backing_bytes_ << '\n';
  }

 private:
  Page& find(int64_t position) {
    if (verify_page_.begin >= 0 && position >= verify_page_.begin && position < verify_page_.begin + verify_page_.count) {
      return verify_page_;
    }
    for (auto& page : prefill_pages_) {
      if (page.begin >= 0 && position >= page.begin && position < page.begin + page.count) return page;
    }
    throw std::runtime_error("feature row is outside retained producer buffers");
  }
  bool enabled_ = false, shared_ = false, ready_ = false;
  int prefill_rows_ = 0, delta_rows_ = 0;
  size_t row_bytes_ = 0, backing_bytes_ = 0, bytes_copied_ = 0, zero_bytes_ = 0;
  size_t handoffs_ = 0, published_rows_ = 0;
  size_t prefill_index_ = 0, verify_index_ = 0, draft_index_ = 0, active_prefill_ = 0;
  int64_t consumed_end_ = 0;
  TensorBuffer original_input_;
  std::vector<Page> prefill_pages_;
  Page verify_page_;
};

}
