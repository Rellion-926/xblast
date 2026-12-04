#include "dflash/sustained_run.hpp"
#include "dflash/ablation_profile.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include <unistd.h>

#include "dflash/draft_preparation.hpp"
#include "dflash/draft_lifecycle.hpp"
#include "dflash/draft_resume_history.hpp"
#include "dflash/request_arenas.hpp"
#include "dflash/request_history.hpp"
#include "dflash/request_resources.hpp"
#include "dflash/resource_snapshot.hpp"
#include "dflash/output_boundary.hpp"
#include "dflash/qwen3_tokenizer.hpp"
#include "dflash/runtime_session.hpp"
#include "dflash/state_workspace.hpp"

namespace {

using dflash::Clock;
using dflash::DraftCacheState;
using dflash::elapsedMs;
using dflash::prepareDraftMetadata;

struct Options {
  std::string target;
  std::string target_prefill;
  std::string target_verify;
  std::string target_narrow;
  std::string draft;
  std::string embedding;
  std::string tokens;
  std::string prompt_file;
  std::string prompt_list;
  std::string tokenizer;
  std::string prefill_graph;
  std::string verify_graph;
  std::string draft_graph;
  std::string target_kv_dtype = "uint8";
  int target_layers = 36;
  int draft_layers = 5;
  int kv_heads = 8;
  int head_dim = 128;
  int draft_hidden = 2560;
  int target_hidden = 12800;
  int vocab = 151936;
  int context_len = 1024;
  int prefill_context_len = 0;
  int prefill_seq = 32;
  int verify_seq = 16;
  int block = 16;
  int max_new = 128;
  int accept_topk = 5;
  int mask_token = 151669;
  int warmup_runs = 0;
  int repeat = 1;
  int prompt_tokens_override = 0;
  bool prefill_only = false;
  bool release_draft = false;
  bool target_only = false;
};

struct RunContext {
  int run_index = 0;
  int phase_index = 0;
  bool warmup = false;
  Clock::time_point process_start;
  Clock::time_point request_start;
};

struct HostTiming {
  double draft_noise_embed = 0.0;
  double draft_sync_host = 0.0;
  double draft_input_fill = 0.0;
  double draft_cache_append = 0.0;
  double draft_argmax = 0.0;
  double target_cache_rearrange = 0.0;
  double target_cache_fill_inputs = 0.0;
  double target_input_fill = 0.0;
  double target_cache_read_outputs = 0.0;
  double target_cache_update = 0.0;
  double target_cache_wait = 0.0;
  double append_hidden = 0.0;
  double output_commit = 0.0;
};


dflash::KeyLayout targetKeyLayoutFromEnv() {
  const char* key_layout_env = std::getenv("DFLASH_TARGET_KEY_LAYOUT");
  const std::string key_layout = key_layout_env ? key_layout_env : "dimension-major";
  if (key_layout == "dimension-major") return dflash::KeyLayout::DimensionMajor;
  if (key_layout == "row-major") return dflash::KeyLayout::RowMajor;
  throw std::invalid_argument("DFLASH_TARGET_KEY_LAYOUT must be dimension-major or row-major");
}

bool targetKvAsyncFromEnv() {
  const char* value = std::getenv("DFLASH_TARGET_KV_ASYNC");
  if (!value || std::string(value) == "0") return false;
  if (std::string(value) == "1") return true;
  throw std::invalid_argument("DFLASH_TARGET_KV_ASYNC must be 0 or 1");
}

bool targetKvJournalFromEnv() {
  const char* value = std::getenv("DFLASH_TARGET_KV_JOURNAL");
  if (!value || std::string(value) == "0") return false;
  if (std::string(value) == "1") return true;
  throw std::invalid_argument("DFLASH_TARGET_KV_JOURNAL must be 0 or 1");
}

int targetKvAsyncCpuFromEnv() {
  const char* value = std::getenv("DFLASH_TARGET_KV_ASYNC_CPU");
  if (!value || !*value) return -1;
  char* end = nullptr;
  const long cpu = std::strtol(value, &end, 10);
  if (!end || *end != '\0' || cpu < 0 || cpu >= CPU_SETSIZE) {
    throw std::invalid_argument("DFLASH_TARGET_KV_ASYNC_CPU must be a valid non-negative CPU index");
  }
  return static_cast<int>(cpu);
}

bool fastGreedyFromEnv() {
  const char* value = std::getenv("XBLAST_FAST_GREEDY");
  return value && std::string(value) == "1";
}

template <typename CacheT>
class TargetKvCommitExecutor {
 public:
  TargetKvCommitExecutor(dflash::KvCacheManager<CacheT>& cache, bool async, int async_cpu)
      : cache_(&cache), async_(async), async_cpu_(async_cpu) {
    if (async_) worker_ = std::thread(&TargetKvCommitExecutor::workerLoop, this);
  }

  ~TargetKvCommitExecutor() {
    if (!async_) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    task_ready_.notify_one();
    worker_.join();
  }

  TargetKvCommitExecutor(const TargetKvCommitExecutor&) = delete;
  TargetKvCommitExecutor& operator=(const TargetKvCommitExecutor&) = delete;

  void submit(int ar_len, int n_past, int n_update) {
    if (!async_) {
      const auto start = Clock::now();
      cache_->update(ar_len, n_past, n_update);
      const auto end = Clock::now();
      const double task_ms = elapsedMs(start, end);
      update_ms_ += task_ms;
      max_update_ms_ = std::max(max_update_ms_, task_ms);
      ++task_count_;
      return;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (task_pending_ || task_running_) {
      throw std::logic_error("Target KV commit submitted before the previous commit completed");
    }
    if (error_) std::rethrow_exception(error_);
    task_ = Task{ar_len, n_past, n_update};
    task_pending_ = true;
    task_ready_.notify_one();
  }

  double wait() {
    if (!async_) return 0.0;
    std::unique_lock<std::mutex> lock(mutex_);
    if (!task_pending_ && !task_running_) {
      if (error_) std::rethrow_exception(error_);
      return 0.0;
    }
    const auto start = Clock::now();
    task_done_.wait(lock, [&] { return !task_pending_ && !task_running_; });
    const auto end = Clock::now();
    if (error_) std::rethrow_exception(error_);
    return elapsedMs(start, end);
  }

  double updateMs() const {
    if (!async_) return update_ms_;
    std::lock_guard<std::mutex> lock(mutex_);
    return update_ms_;
  }

  double maxUpdateMs() const {
    if (!async_) return max_update_ms_;
    std::lock_guard<std::mutex> lock(mutex_);
    return max_update_ms_;
  }

  int taskCount() const {
    if (!async_) return task_count_;
    std::lock_guard<std::mutex> lock(mutex_);
    return task_count_;
  }

  int workerCpu() const {
    if (!async_) return -1;
    std::lock_guard<std::mutex> lock(mutex_);
    return worker_cpu_;
  }

  bool async() const { return async_; }

 private:
  struct Task {
    int ar_len = 0;
    int n_past = 0;
    int n_update = 0;
  };

  void workerLoop() {
    pthread_setname_np(pthread_self(), "target-kv");
    if (async_cpu_ >= 0) {
      cpu_set_t cpus;
      CPU_ZERO(&cpus);
      CPU_SET(async_cpu_, &cpus);
      const int rc = sched_setaffinity(0, sizeof(cpus), &cpus);
      if (rc != 0) {
        std::cerr << "[target-kv] warning: failed to bind async commit worker to CPU "
                  << async_cpu_ << " rc=" << rc << "\n";
      }
    }
    for (;;) {
      Task task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        task_ready_.wait(lock, [&] { return stop_ || task_pending_; });
        if (stop_ && !task_pending_) return;
        task = task_;
        task_pending_ = false;
        task_running_ = true;
      }

      std::exception_ptr task_error;
      const auto start = Clock::now();
      try {
        cache_->update(task.ar_len, task.n_past, task.n_update);
      } catch (...) {
        task_error = std::current_exception();
      }
      const auto end = Clock::now();
      const double task_ms = elapsedMs(start, end);
      const int worker_cpu = sched_getcpu();

      {
        std::lock_guard<std::mutex> lock(mutex_);
        update_ms_ += task_ms;
        max_update_ms_ = std::max(max_update_ms_, task_ms);
        ++task_count_;
        worker_cpu_ = worker_cpu;
        if (task_error) error_ = task_error;
        task_running_ = false;
      }
      task_done_.notify_all();
    }
  }

  dflash::KvCacheManager<CacheT>* cache_ = nullptr;
  bool async_ = false;
  int async_cpu_ = -1;
  mutable std::mutex mutex_;
  std::condition_variable task_ready_;
  std::condition_variable task_done_;
  std::thread worker_;
  Task task_;
  bool task_pending_ = false;
  bool task_running_ = false;
  bool stop_ = false;
  std::exception_ptr error_;
  double update_ms_ = 0.0;
  double max_update_ms_ = 0.0;
  int task_count_ = 0;
  int worker_cpu_ = -1;
};

void usage(const char* argv0) {
  std::cerr
      << "usage: " << argv0 << " [options]\n"
      << "  --target <context.bin> | --target_prefill <bin> --target_verify <bin>\n"
      << "  --draft <context.bin>\n"
      << "  --target_narrow <packed-S1-past-capacity-matched.bin>\n"
      << "  --embedding <embedding.fp16.bin>\n"
      << "  --tokens <ids.txt> | --prompt_file <prompt.txt> --tokenizer <tokenizer.json>\n"
      << "  --target_kv_dtype uint8|uint16\n"
      << "  --max_new <n> --block <n> --accept_topk <n>\n"
      << "  --release-draft | --target-only\n"
      << "  --warmup_runs <n> --repeat <n> [--prompt_tokens_override <n>] [--prefill_only]\n";
}

bool needValue(int argc, char** argv, int i) {
  if (i + 1 < argc) return true;
  std::cerr << "missing value for " << argv[i] << "\n";
  return false;
}

Options parseOptions(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto take_string = [&](std::string& dst) {
      if (!needValue(argc, argv, i)) throw std::runtime_error("bad arguments");
      dst = argv[++i];
    };
    auto take_int = [&](int& dst) {
      if (!needValue(argc, argv, i)) throw std::runtime_error("bad arguments");
      dst = std::atoi(argv[++i]);
    };
    if (arg == "--target") take_string(opt.target);
    else if (arg == "--target_prefill") take_string(opt.target_prefill);
    else if (arg == "--target_verify") take_string(opt.target_verify);
    else if (arg == "--target_narrow") take_string(opt.target_narrow);
    else if (arg == "--draft") take_string(opt.draft);
    else if (arg == "--embedding") take_string(opt.embedding);
    else if (arg == "--tokens") take_string(opt.tokens);
    else if (arg == "--prompt_file") take_string(opt.prompt_file);
    else if (arg == "--prompt_list") take_string(opt.prompt_list);
    else if (arg == "--tokenizer") take_string(opt.tokenizer);
    else if (arg == "--prefill_graph") take_string(opt.prefill_graph);
    else if (arg == "--verify_graph") take_string(opt.verify_graph);
    else if (arg == "--draft_graph") take_string(opt.draft_graph);
    else if (arg == "--target_kv_dtype") take_string(opt.target_kv_dtype);
    else if (arg == "--target_layers") take_int(opt.target_layers);
    else if (arg == "--draft_layers") take_int(opt.draft_layers);
    else if (arg == "--kv_heads") take_int(opt.kv_heads);
    else if (arg == "--head_dim") take_int(opt.head_dim);
    else if (arg == "--draft_hidden") take_int(opt.draft_hidden);
    else if (arg == "--target_hidden") take_int(opt.target_hidden);
    else if (arg == "--vocab") take_int(opt.vocab);
    else if (arg == "--context_len") take_int(opt.context_len);
    else if (arg == "--prefill_context_len") take_int(opt.prefill_context_len);
    else if (arg == "--prefill_seq") take_int(opt.prefill_seq);
    else if (arg == "--verify_seq") take_int(opt.verify_seq);
    else if (arg == "--block") take_int(opt.block);
    else if (arg == "--max_new") take_int(opt.max_new);
    else if (arg == "--accept_topk") take_int(opt.accept_topk);
    else if (arg == "--mask_token") take_int(opt.mask_token);
    else if (arg == "--warmup_runs") take_int(opt.warmup_runs);
    else if (arg == "--repeat") take_int(opt.repeat);
    else if (arg == "--prompt_tokens_override") take_int(opt.prompt_tokens_override);
    else if (arg == "--prefill_only") opt.prefill_only = true;
    else if (arg == "--release-draft") opt.release_draft = true;
    else if (arg == "--target-only") opt.target_only = true;
    else if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      std::exit(0);
    } else {
      std::cerr << "unknown option: " << arg << "\n";
      throw std::runtime_error("bad arguments");
    }
  }
  if (opt.target.empty() && opt.target_prefill.empty()) {
    throw std::runtime_error("target context missing");
  }
  if (!opt.prefill_only && opt.target.empty() && opt.target_verify.empty()) {
    throw std::runtime_error("target verify context missing");
  }
  if (!opt.prefill_only && !opt.target_only && opt.draft.empty()) throw std::runtime_error("draft context missing");
  if (!opt.prefill_only && !opt.target_only && opt.embedding.empty()) throw std::runtime_error("embedding missing");
  if (opt.tokens.empty() && opt.prompt_file.empty() && opt.prompt_list.empty()) throw std::runtime_error("token input missing");
  if ((!opt.prompt_file.empty() || !opt.prompt_list.empty()) && opt.tokenizer.empty()) throw std::runtime_error("tokenizer missing for prompt input");
  if (opt.warmup_runs < 0) throw std::runtime_error("warmup_runs must be non-negative");
  if (opt.repeat <= 0) throw std::runtime_error("repeat must be positive");
  if (opt.prompt_tokens_override < 0) throw std::runtime_error("prompt_tokens_override must be non-negative");
  if (opt.prefill_graph.empty()) opt.prefill_graph = "model.0.s" + std::to_string(opt.prefill_seq);
  if (opt.verify_graph.empty()) opt.verify_graph = "model.0.s" + std::to_string(opt.verify_seq);
  return opt;
}

std::string readTextFile(const std::string& path) {
  std::ifstream fin(path);
  if (!fin) throw std::runtime_error("failed to open text file: " + path);
  std::stringstream ss;
  ss << fin.rdbuf();
  return ss.str();
}

std::vector<int64_t> readTokenIds(const std::string& path, bool allow_empty = false) {
  std::ifstream fin(path);
  if (!fin) throw std::runtime_error("failed to open token id file: " + path);
  std::stringstream ss;
  ss << fin.rdbuf();
  std::string text = ss.str();
  for (char& c : text) {
    if (c == ',' || c == '[' || c == ']') c = ' ';
  }
  std::vector<int64_t> ids;
  std::istringstream in(text);
  int64_t id = 0;
  while (in >> id) ids.push_back(id);
  if (ids.empty() && !allow_empty) throw std::runtime_error("empty token id file: " + path);
  return ids;
}

std::vector<int64_t> makeDraftNoiseTokens(const std::vector<int64_t>& seed_tokens, int block, int mask_token) {
  std::vector<int64_t> tokens(static_cast<size_t>(block), mask_token);
  const int count = std::min(block, static_cast<int>(seed_tokens.size()));
  for (int i = 0; i < count; ++i) tokens[static_cast<size_t>(i)] = seed_tokens[static_cast<size_t>(i)];
  return tokens;
}

[[maybe_unused]] uint16_t fp32ToFp16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  uint32_t sign = (x >> 31) & 1u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xff) - 127;
  uint32_t mant = x & 0x7fffff;
  if (exp == 128) return static_cast<uint16_t>((sign << 15) | (0x1f << 10) | (mant ? 1 : 0));
  if (exp < -14) return static_cast<uint16_t>(sign << 15);
  if (exp > 15) return static_cast<uint16_t>((sign << 15) | (0x1f << 10));
  return static_cast<uint16_t>((sign << 15) | ((exp + 15) << 10) | (mant >> 13));
}

float fp16ToFp32(uint16_t h) {
  int sign = (h & 0x8000) ? -1 : 1;
  int exp = (h >> 10) & 0x1f;
  int mant = h & 0x03ff;
  if (exp == 0) return sign * std::ldexp(static_cast<float>(mant), -24);
  if (exp == 31) return sign * std::numeric_limits<float>::infinity();
  return sign * std::ldexp(static_cast<float>(1024 + mant), exp - 25);
}

class EmbeddingTable {
 public:
  bool load(const std::string& path, int vocab, int hidden) {
    vocab_ = vocab;
    hidden_ = hidden;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto size = in.tellg();
    in.seekg(0, std::ios::beg);
    data_.resize(static_cast<size_t>(size) / sizeof(uint16_t));
    if (!in.read(reinterpret_cast<char*>(data_.data()), size)) return false;
    if (static_cast<int64_t>(data_.size()) < static_cast<int64_t>(vocab_) * hidden_) {
      throw std::runtime_error("embedding table is smaller than vocab*hidden");
    }
    return true;
  }

  std::vector<float> lookupBlock(const std::vector<int64_t>& tokens, int block) const {
    std::vector<float> out(static_cast<size_t>(block) * static_cast<size_t>(hidden_), 0.0f);
    for (int i = 0; i < block && i < static_cast<int>(tokens.size()); ++i) {
      int64_t tok = tokens[static_cast<size_t>(i)];
      if (tok < 0 || tok >= vocab_) continue;
      const uint16_t* src = data_.data() + static_cast<size_t>(tok) * static_cast<size_t>(hidden_);
      float* dst = out.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden_);
      for (int j = 0; j < hidden_; ++j) dst[j] = fp16ToFp32(src[j]);
    }
    return out;
  }

  void fillSlot(dflash::TensorBuffer& destination, const std::vector<int64_t>& tokens, int block,
                std::vector<float>& scratch) const {
    if (destination.desc.dtype == QNN_DATATYPE_FLOAT_16 && destination.bytes() == size_t(block) * hidden_ * 2) {
      auto* output = reinterpret_cast<uint16_t*>(destination.host.data());
      for (int row = 0; row < block; ++row) {
        const int64_t token = row < int(tokens.size()) ? tokens[row] : -1;
        if (token >= 0 && token < vocab_) std::memcpy(output + row * hidden_, data_.data() + token * hidden_, hidden_ * 2);
        else std::fill_n(output + row * hidden_, hidden_, uint16_t(0));
      }
    } else {
      scratch.resize(size_t(block) * hidden_);
      for (int row = 0; row < block; ++row) {
        const int64_t token = row < int(tokens.size()) ? tokens[row] : -1;
        for (int channel = 0; channel < hidden_; ++channel) {
          scratch[row * hidden_ + channel] = token >= 0 && token < vocab_ ? fp16ToFp32(data_[token * hidden_ + channel]) : 0.0f;
        }
      }
      dflash::fillFloatBuffer(destination, scratch);
    }
  }

 private:
  int vocab_ = 0;
  int hidden_ = 0;
  std::vector<uint16_t> data_;
};

bool loadRuntime(dflash::QnnRuntime& runtime, const std::string& path, const char* label) {
  const auto t0 = Clock::now();
  if (!runtime.open(QNN_LOG_LEVEL_ERROR) || !runtime.loadContextBinary(path)) {
    std::cerr << "[runtime] failed to load " << label << ": " << path << "\n";
    return false;
  }
  const auto t1 = Clock::now();
  std::cout << "[runtime] loaded " << label << "=" << path << " in " << elapsedMs(t0, t1) << " ms\n";
  return true;
}

struct PreparedDraft {
  std::unique_ptr<dflash::GraphResources> resources;
  dflash::DraftGraphSession session;
};

using DraftLifecycle = dflash::DraftLifecycle<PreparedDraft>;

std::string findDraftGraph(dflash::QnnRuntime& runtime, const Options& opt) {
  if (!opt.draft_graph.empty() && runtime.hasGraph(opt.draft_graph)) return opt.draft_graph;
  const std::vector<std::string> candidates = {
      "model.0.s" + std::to_string(opt.draft_hidden),
      "draft.0.s" + std::to_string(opt.block),
      "model.0.s2560",
      "model.0.s2048",
      "model.0.s1024",
  };
  for (const auto& name : candidates) {
    if (runtime.hasGraph(name)) return name;
  }
  return "";
}

void appendTargetHidden(const dflash::TargetGraphSession& session,
                        int ar_len,
                        int start_index,
                        int count,
                        int target_hidden,
                        std::vector<float>& history) {
  ablation::Scope ablation_scope(ablation::Feature);
  const auto& binding = session.binding();
  const auto& outputs = session.outputs();
  if (binding.extra_outputs.empty()) {
    history.resize(history.size() + static_cast<size_t>(count) * static_cast<size_t>(target_hidden), 0.0f);
    return;
  }
  std::vector<int> tap_dims;
  std::vector<const dflash::TensorBuffer*> tap_buffers;
  int sum_dim = 0;
  for (size_t idx : binding.extra_outputs) {
    if (idx >= outputs.size()) continue;
    const auto& out = outputs[idx];
    const int64_t elems = dflash::tensorElementCount(out);
    int dim = static_cast<int>(elems / std::max(1, ar_len));
    if (dim <= 0) continue;
    sum_dim += dim;
    tap_dims.push_back(dim);
    tap_buffers.push_back(&out);
  }
  if (sum_dim <= 0) {
    history.resize(history.size() + static_cast<size_t>(count) * static_cast<size_t>(target_hidden), 0.0f);
    return;
  }
  const size_t old_size = history.size();
  history.resize(old_size + static_cast<size_t>(count) * static_cast<size_t>(target_hidden), 0.0f);
  for (int t = 0; t < count; ++t) {
    const size_t base = old_size + static_cast<size_t>(t) * static_cast<size_t>(target_hidden);
    size_t offset = base;
    for (size_t k = 0; k < tap_buffers.size(); ++k) {
      const int dim = tap_dims[k];
      const int src_index = start_index + t;
      if (src_index < 0 || src_index >= ar_len) continue;
      const int copy_dim = std::min<int>(dim, target_hidden - static_cast<int>(offset - base));
      if (copy_dim > 0) {
        const int64_t src_base = static_cast<int64_t>(src_index) * dim;
        dflash::copyTensorRowToFloat(*tap_buffers[k], src_base, history.data() + offset, copy_dim);
        offset += static_cast<size_t>(copy_dim);
      }
    }
  }
}

void appendTargetHidden(const dflash::TargetGraphSession& session, int ar_len, int start_index,
                        int count, int width, dflash::FeatureHistory& history) {
  ablation::Scope ablation_scope(ablation::Feature);
  if (!history.bounded()) {
    appendTargetHidden(session, ar_len, start_index, count, width, history.linear());
    history.updateLinearEnd();
    return;
  }
  for (int row = 0; row < count; ++row) {
    float* destination = history.appendRow();
    std::fill_n(destination, width, 0.0f);
    int offset = 0;
    for (size_t index : session.binding().extra_outputs) {
      const auto& source = session.outputs().at(index);
      const int channels = dflash::tensorElementCount(source) / ar_len;
      const int copy = std::min(channels, width - offset);
      if (copy > 0) dflash::copyTensorRowToFloat(source, int64_t(start_index + row) * channels, destination + offset, copy);
      offset += copy;
    }
  }
}

void fillFeatureInput(dflash::DraftGraphSession& draft, const dflash::FeatureHistory& history,
                      int64_t start, int count, int width, int capacity, dflash::StateWorkspace& workspace) {
  ablation::Scope ablation_scope(ablation::Feature);
  const auto begin = Clock::now();
  if (workspace.exchange.enabled()) {
    workspace.exchange.fill(draft, start, count);
    workspace.profile.hidden_ms += elapsedMs(begin, Clock::now());
    return;
  }
  const auto index = draft.binding().target_hidden_input;
  if (index == dflash::kNoTensor || index >= draft.inputs().size()) {
    throw std::runtime_error("Draft target hidden input is missing");
  }
  count = std::max(0, std::min(count, capacity));
  auto& destination = draft.inputs().at(index);
  size_t bytes_written = 0;
  const char* direct_hidden = std::getenv("XBLAST_DIRECT_HIDDEN");
  if (!history.bounded() && (direct_hidden ? std::string(direct_hidden) == "0" : !workspace.optimize_inputs)) {
    dflash::fillDraftTargetHiddenInput(draft.inputs(), index, history.linear(), start, count, width, capacity);
    bytes_written = destination.bytes();
  } else {
    const size_t element_size = dflash::qnnDtypeSize(destination.desc.dtype);
    const size_t total_elements = destination.host.size() / element_size;
    const size_t required_elements = size_t(capacity) * width;
    if (total_elements < required_elements) {
      throw std::runtime_error("Draft target hidden input is smaller than cache_delta * target_hidden");
    }
    bool direct = true;
    if (!workspace.hidden_slot_ready) {
      direct = dflash::zeroFloatBufferRange(destination, 0, total_elements);
      if (direct) {
        bytes_written += destination.host.size();
        workspace.profile.hidden_zero_bytes += destination.host.size();
      }
    }
    if (direct) {
      for (int row = 0; row < count; ++row) {
        direct = dflash::writeFloatBufferRange(
            destination, size_t(row) * width, history.row(start + row), size_t(width));
        if (!direct) break;
        bytes_written += size_t(width) * element_size;
      }
    }
    if (direct && workspace.hidden_slot_ready && size_t(count) < workspace.hidden_active_rows) {
      const size_t clear_rows = workspace.hidden_active_rows - size_t(count);
      direct = dflash::zeroFloatBufferRange(
          destination, size_t(count) * width, clear_rows * size_t(width));
      if (direct) {
        const size_t clear_bytes = clear_rows * size_t(width) * element_size;
        bytes_written += clear_bytes;
        workspace.profile.hidden_zero_bytes += clear_bytes;
      }
    }
    if (direct) {
      workspace.hidden_slot_ready = true;
      workspace.hidden_active_rows = size_t(count);
      if (std::getenv("XBLAST_VALIDATE_INPUTS")) {
        workspace.packed_hidden.assign(size_t(capacity) * width, 0.0f);
        for (int row = 0; row < count; ++row) {
          std::copy_n(history.row(start + row), width,
                      workspace.packed_hidden.data() + size_t(row) * width);
        }
        dflash::TensorBuffer reference;
        reference.desc = destination.desc;
        reference.host.owned.resize(destination.host.size());
        dflash::fillFloatBuffer(reference, workspace.packed_hidden);
        if (std::memcmp(destination.host.data(), reference.host.data(), destination.host.size()) != 0) {
          throw std::runtime_error("optimized Draft target hidden input differs from reference");
        }
      }
    } else {
      workspace.packed_hidden.assign(size_t(capacity) * width, 0.0f);
      for (int row = 0; row < count; ++row) {
        std::copy_n(history.row(start + row), width,
                    workspace.packed_hidden.data() + size_t(row) * width);
      }
      dflash::fillFloatBuffer(destination, workspace.packed_hidden);
      workspace.profile.hidden_staging_bytes += workspace.packed_hidden.size() * sizeof(float);
      bytes_written = destination.bytes();
      workspace.hidden_slot_ready = false;
      workspace.hidden_active_rows = 0;
    }
  }
  workspace.profile.hidden_ms += elapsedMs(begin, Clock::now());
  workspace.profile.hidden_write_bytes += bytes_written;
}

template <typename CacheT>
int bindTargetCacheToVerifyBuffers(dflash::TargetGraphSession& session,
                                   dflash::KvCacheManager<CacheT>& cache,
                                   bool preserve_inputs = true,
                                   size_t* copied_bytes = nullptr) {
  if (ablation::flag("XBLAST_ABLATION_STAGING")) return 0;
  auto& layers = cache.layers();
  auto& inputs = session.inputs();
  auto& outputs = session.outputs();
  const auto& binding = session.binding();
  const size_t n = std::min(layers.size(), std::min(binding.past_key_inputs.size(), binding.past_value_inputs.size()));
  int bound = 0;
  for (size_t i = 0; i < n; ++i) {
    if (binding.past_key_inputs[i] != dflash::kNoTensor && binding.past_key_inputs[i] < inputs.size()) {
      auto& src = inputs[binding.past_key_inputs[i]];
      auto& storage = layers[i].key_in;
      if (preserve_inputs && copied_bytes) *copied_bytes += std::min(storage.size() * sizeof(CacheT), src.host.size());
      storage.bindExternal(reinterpret_cast<CacheT*>(src.host.data()), src.host.size() / sizeof(CacheT), preserve_inputs);
      ++bound;
    }
    if (binding.past_value_inputs[i] != dflash::kNoTensor && binding.past_value_inputs[i] < inputs.size()) {
      auto& src = inputs[binding.past_value_inputs[i]];
      auto& storage = layers[i].value_in;
      if (preserve_inputs && copied_bytes) *copied_bytes += std::min(storage.size() * sizeof(CacheT), src.host.size());
      storage.bindExternal(reinterpret_cast<CacheT*>(src.host.data()), src.host.size() / sizeof(CacheT), preserve_inputs);
      ++bound;
    }
    if (i < binding.present_key_outputs.size() &&
        binding.present_key_outputs[i] != dflash::kNoTensor &&
        binding.present_key_outputs[i] < outputs.size()) {
      auto& dst = outputs[binding.present_key_outputs[i]];
      layers[i].key_out.bindExternal(reinterpret_cast<CacheT*>(dst.host.data()), dst.host.size() / sizeof(CacheT), false);
      ++bound;
    }
    if (i < binding.present_value_outputs.size() &&
        binding.present_value_outputs[i] != dflash::kNoTensor &&
        binding.present_value_outputs[i] < outputs.size()) {
      auto& dst = outputs[binding.present_value_outputs[i]];
      layers[i].value_out.bindExternal(reinterpret_cast<CacheT*>(dst.host.data()), dst.host.size() / sizeof(CacheT), false);
      ++bound;
    }
  }
  return bound;
}

void clearTargetJournalInputs(dflash::TargetGraphSession& session) {
  const auto& binding = session.binding();
  auto& inputs = session.inputs();
  for (size_t index : binding.delta_key_inputs) {
    if (index != dflash::kNoTensor && index < inputs.size()) {
      std::fill(inputs[index].host.begin(), inputs[index].host.end(), 0);
    }
  }
  for (size_t index : binding.delta_value_inputs) {
    if (index != dflash::kNoTensor && index < inputs.size()) {
      std::fill(inputs[index].host.begin(), inputs[index].host.end(), 0);
    }
  }
}

std::vector<int64_t> draftTokensFromOutput(const dflash::TensorBuffer& out, int draft_count, int vocab) {
  std::vector<int64_t> tokens(static_cast<size_t>(draft_count), 0);
  const int64_t elements = dflash::tensorElementCount(out);
  if (elements >= static_cast<int64_t>(draft_count + 1) * vocab) {
    dflash::argmaxRowsAtRaw(out, 1, draft_count, vocab, tokens.data());
  } else {
    for (int i = 0; i < draft_count; ++i) tokens[static_cast<size_t>(i)] = dflash::readTokenIdAtRaw(out, i + 1);
  }
  return tokens;
}


bool runDraftCacheFillChunk(dflash::DraftGraphSession& draft,
                            DraftCacheState& cache,
                            const dflash::FeatureHistory& target_hidden_history,
                            int64_t start_token,
                            int count,
                            const Options& opt,
                            const dflash::DraftTensorGeometry& geom,
                            double& draft_ms,
                            dflash::StateWorkspace& workspace) {
  std::vector<float> zero_noise(static_cast<size_t>(geom.block) * static_cast<size_t>(opt.draft_hidden), 0.0f);
  dflash::fillDraftNoiseInput(draft.inputs(), draft.binding().noise_input, zero_noise);
  fillFeatureInput(draft, target_hidden_history, start_token, count, opt.target_hidden, geom.cache_delta, workspace);
  cache.fillInputs(draft);
  prepareDraftMetadata(draft, cache, start_token, count, false, geom, workspace);
  const auto t0 = Clock::now();
  if (!draft.execute()) return false;
  const auto t1 = Clock::now();
  draft_ms += elapsedMs(t0, t1);
  cache.appendOutputs(draft, count);
  return true;
}

struct DraftCatchupChunk {
  int64_t start = 0;
  int count = 0;
  std::vector<uint8_t> features;
};

struct AsyncDraftCatchup {
  PreparedDraft prepared;
  DraftCacheState cache;
  dflash::StateWorkspace workspace;
  DraftCacheState::Snapshot initial;
  std::vector<DraftCatchupChunk> validation_chunks;
  int64_t request = 0;
  int64_t initial_cursor = 0;
  size_t generated_start = 0;
  int calls = 0;
  double graph_ms = 0;
  bool validate = false;
  std::future<double> pending;
};

double fillRecoveryChunk(AsyncDraftCatchup& recovery, const DraftCatchupChunk& chunk,
                        const dflash::DraftTensorGeometry& geometry) {
  auto& session = recovery.prepared.session;
  auto& input = session.inputs().at(session.binding().target_hidden_input);
  if (input.desc.dtype != QNN_DATATYPE_FLOAT_16 || chunk.features.size() > input.bytes() ||
      chunk.start != recovery.cache.origin + recovery.cache.tokens) {
    throw std::logic_error("Invalid isolated Draft catch-up chunk");
  }
  std::memcpy(input.host.data(), chunk.features.data(), chunk.features.size());
  std::memset(input.host.data() + chunk.features.size(), 0, input.bytes() - chunk.features.size());
  recovery.workspace.noise.assign(size_t(geometry.block) * geometry.draft_hidden, 0.0f);
  dflash::fillDraftNoiseInput(session.inputs(), session.binding().noise_input, recovery.workspace.noise);
  recovery.cache.fillInputs(session);
  prepareDraftMetadata(session, recovery.cache, chunk.start, chunk.count, false, geometry, recovery.workspace);
  const auto start = Clock::now();
  if (!session.execute()) throw std::runtime_error("Background Draft catch-up graph failed");
  const double graph_ms = elapsedMs(start, Clock::now());
  recovery.cache.appendOutputs(session, chunk.count);
  return graph_ms;
}

void validateRecovery(AsyncDraftCatchup& recovery, const dflash::DraftTensorGeometry& geometry) {
  const auto expected = recovery.cache.snapshot();
  recovery.cache.restore(recovery.initial);
  recovery.workspace.mask_ready = false;
  recovery.workspace.scale_ready = false;
  for (const auto& chunk : recovery.validation_chunks) fillRecoveryChunk(recovery, chunk, geometry);
  const auto actual = recovery.cache.snapshot();
  if (actual.keys != expected.keys || actual.values != expected.values ||
      actual.origin != expected.origin || actual.tokens != expected.tokens ||
      actual.window.writeCursor() != expected.window.writeCursor()) {
    throw std::runtime_error("Async Draft KV differs from synchronous chunk replay");
  }
  std::cout << "[draft-catchup-check] exact=1 chunks=" << recovery.validation_chunks.size()
            << " bytes=" << actual.bytes << " end=" << actual.origin + actual.tokens << '\n';
}

std::pair<int64_t, int> syncDraftCacheToHistory(dflash::DraftGraphSession& draft,
                                                DraftCacheState& cache,
                                                const dflash::FeatureHistory& target_hidden_history,
                                                const Options& opt,
                                                const dflash::DraftTensorGeometry& geom,
                                                double& draft_ms,
                                                dflash::StateWorkspace& workspace) {
  const int64_t history_tokens = target_hidden_history.end();
  const int64_t pending_start_target = std::max<int64_t>(0, history_tokens - geom.cache_delta);
  if (history_tokens < cache.origin + cache.tokens) cache.reset();
  if (pending_start_target - cache.origin > geom.cache_context) {
    cache.reset(std::max<int64_t>(0, pending_start_target - geom.cache_context));
  }
  int64_t next_token = cache.origin + cache.tokens;
  if (workspace.exchange.enabled()) {
    while (next_token < history_tokens) {
      const int remaining = static_cast<int>(history_tokens - next_token);
      const int contiguous = workspace.exchange.contiguousRows(next_token);
      if (remaining <= geom.cache_delta && remaining <= contiguous) break;
      const int count = std::min({geom.cache_delta, remaining, contiguous});
      if (!runDraftCacheFillChunk(draft, cache, target_hidden_history, next_token, count, opt, geom, draft_ms, workspace)) {
        throw std::runtime_error("paged draft cache fill failed");
      }
      next_token += count;
    }
    return {next_token, static_cast<int>(history_tokens - next_token)};
  }
  while (next_token < pending_start_target) {
    const int count = static_cast<int>(std::min<int64_t>(geom.cache_delta, pending_start_target - next_token));
    if (!runDraftCacheFillChunk(draft, cache, target_hidden_history, next_token, count, opt, geom, draft_ms, workspace)) {
      throw std::runtime_error("draft cache fill failed");
    }
    next_token += count;
  }
  const int64_t pending_start = cache.origin + cache.tokens;
  int pending_count = static_cast<int>(std::max<int64_t>(0, history_tokens - pending_start));
  pending_count = std::min(pending_count, geom.cache_delta);
  return {pending_start, pending_count};
}

template <typename CacheT>
bool runPrefillOnly(dflash::TargetGraphSession& prefill,
                    const Options& opt,
                    const std::vector<int64_t>& prompt_tokens,
                    const RunContext& run_context) {
  dflash::AotModelConfig target_cfg;
  target_cfg.context_len = opt.context_len;
  target_cfg.max_cache_len = opt.context_len - opt.verify_seq;
  target_cfg.max_ar_len = std::max(opt.prefill_seq, opt.verify_seq);
  target_cfg.num_layers = opt.target_layers;
  target_cfg.num_heads = opt.kv_heads;
  target_cfg.head_dim = opt.head_dim;
  target_cfg.key_layout = targetKeyLayoutFromEnv();
  dflash::KvCacheManager<CacheT> target_cache(target_cfg);
  target_cache.init(opt.prefill_seq);

  std::vector<float> target_hidden_history;
  target_hidden_history.reserve(prompt_tokens.size() * static_cast<size_t>(opt.target_hidden));
  int64_t pos = 0;
  int prompt_offset = 0;
  int64_t current_token = prompt_tokens.back();

  const auto t_prefill0 = Clock::now();
  while (prompt_offset < static_cast<int>(prompt_tokens.size())) {
    const int chunk = std::min(opt.prefill_seq, static_cast<int>(prompt_tokens.size()) - prompt_offset);
    std::vector<int64_t> block(static_cast<size_t>(opt.prefill_seq), opt.mask_token);
    for (int i = 0; i < chunk; ++i) block[static_cast<size_t>(i)] = prompt_tokens[static_cast<size_t>(prompt_offset + i)];
    target_cache.rearrange(opt.prefill_seq);
    prefill.fillCacheInputs(target_cache);
    prefill.fillBlock(block, pos, opt.prefill_seq);
    prefill.fillPrefillAttention(opt.prefill_seq, static_cast<int>(pos));
    if (!prefill.execute()) return false;
    prefill.fillCacheOutputs(target_cache);
    target_cache.update(opt.prefill_seq, static_cast<int>(pos), chunk);
    appendTargetHidden(prefill, opt.prefill_seq, 0, chunk, opt.target_hidden, target_hidden_history);
    const auto& prefill_logits =
        prefill.outputs()[prefill.binding().logits_output == dflash::kNoTensor ? 0 : prefill.binding().logits_output];
    current_token = dflash::argmaxTensorAtRaw(prefill_logits, chunk - 1, opt.vocab);
    pos += chunk;
    prompt_offset += chunk;
  }
  const auto t_prefill1 = Clock::now();
  const int prefill_chunks =
      (static_cast<int>(prompt_tokens.size()) + opt.prefill_seq - 1) / opt.prefill_seq;
  const double prefill_ms = elapsedMs(t_prefill0, t_prefill1);
  std::cout << std::fixed << std::setprecision(3)
            << "[TTFT] run=" << run_context.run_index
            << " phase=" << (run_context.warmup ? "warmup" : "measure")
            << " phase_index=" << run_context.phase_index
            << " prompt_tokens=" << prompt_tokens.size()
            << " prefill_chunks=" << prefill_chunks
            << " prefill_token_ready_ms=" << prefill_ms
            << " request_token_ready_ms=" << elapsedMs(run_context.request_start, t_prefill1);
  if (run_context.run_index == 1) {
    std::cout << " cold_process_token_ready_ms=" << elapsedMs(run_context.process_start, t_prefill1);
  }
  std::cout << " first_token_id=" << current_token << "\n"
            << "[DFlash] prefill_only: prompt_tokens=" << prompt_tokens.size()
            << " prefill_chunks=" << prefill_chunks
            << " target_prefill=" << prefill_ms
            << " ms prefill_speed="
            << (prompt_tokens.empty() ? 0.0 : prompt_tokens.size() * 1000.0 / prefill_ms)
            << " tok/s\n";
  return true;
}

template <typename CacheT>
struct RetainedState {
  typename dflash::KvCacheManager<CacheT>::Snapshot target;
  DraftCacheState::Snapshot draft;
  dflash::SessionDraftState<DraftCacheState::Snapshot> session_draft;
  std::unique_ptr<dflash::KvCacheManager<CacheT>> live_target;
  std::unique_ptr<DraftCacheState> live_draft;
  std::unique_ptr<dflash::DraftResumeHistory> resume_history;
  std::vector<int64_t> tokens;
  std::vector<int64_t> next_tokens;
  int64_t current = 0;
  bool ready = false;

  size_t prefixBytes() const {
    return target.bytes + draft.bytes + (tokens.size() + next_tokens.size()) * sizeof(int64_t);
  }
};

template <typename CacheT>
bool runDecodeTyped(dflash::QnnRuntime& target_prefill_runtime,
                    dflash::QnnRuntime& target_verify_runtime,
                    const std::function<dflash::GraphResources&()>& get_draft_resources,
                    const std::function<size_t()>& release_draft_resources,
                    dflash::PersistentStateArena& prefill_arena,
                    dflash::PersistentStateArena& verify_arena,
                    const Options& opt,
                    const std::vector<int64_t>& prompt_tokens,
                    const EmbeddingTable& embedding,
                    const RunContext& run_context,
                    std::vector<int64_t>* generated_out,
                    const std::function<void(const std::vector<int64_t>&)>& text_printer,
                    dflash::StateWorkspace& workspace,
                    RetainedState<CacheT>& retained,
                    dflash::RequestResources& resources,
                    dflash::RequestStorage& storage,
                    dflash::DecodeMemoryBudget& decode_budget,
                    DraftLifecycle& draft_lifecycle,
                    const std::function<PreparedDraft(dflash::DraftTensorGeometry)>& prepare_draft,
                    const std::function<void(PreparedDraft)>& install_draft,
                    dflash::ResourceLadder* ladder,
                    int& physical_width,
                    const std::function<bool(bool)>& cold_prefill,
                    const std::function<bool(int)>& switch_target) {
  const auto setup_start = Clock::now();
  workspace.beginRequest();
  auto& prefill = workspace.prefill;
  auto& verify = workspace.verify;
  auto& draft = workspace.draft;
  const char* request_state_setting = std::getenv("XBLAST_REQUEST_STATE");
  const std::string reuse_mode = request_state_setting ? request_state_setting : "off";
  const bool session = reuse_mode == "session";
  const bool token_prefix = reuse_mode == "prefix-token";
  const bool prefix_cache = token_prefix || reuse_mode == "prefix";
  if (reuse_mode != "off" && !prefix_cache && !session) {
    throw std::runtime_error("Invalid request state mode");
  }
  const auto decision = resources.begin(session, prefix_cache ? retained.prefixBytes() : 0);
  const bool initial_load_admitted = (std::getenv("XBLAST_CORUN_GATE") && run_context.run_index == 1) || !ladder ||
      ladder->admitsLoad(decode_budget.observation(), ladder->draftLoadMiB());
  if (prefix_cache && !decision.keep_prefix) retained = RetainedState<CacheT>();
  if (prefix_cache && ladder && !ladder->allowsCaches()) retained = RetainedState<CacheT>();
  if (prefix_cache && ladder && !initial_load_admitted && !draft.initialized()) retained = RetainedState<CacheT>();
  if (decision.target_only) storage.released_arena_bytes = release_draft_resources();
  const bool speculate = !opt.target_only && !decision.target_only;
  const bool stepwise = decode_budget.enabled();
  const char* catchup_setting = std::getenv("XBLAST_ASYNC_DRAFT_CATCHUP");
  const bool async_catchup = catchup_setting && std::string(catchup_setting) == "1";
  if (async_catchup && !stepwise) {
    throw std::invalid_argument("Async Draft catch-up requires decode memory control");
  }
  const bool decode_prefill = ladder && !target_prefill_runtime.context();
  const bool cache_prefix = speculate && prefix_cache && decision.keep_prefix &&
      (!ladder || (ladder->allowsCaches() && (draft.initialized() || initial_load_admitted)));
  storage.release_draft = speculate && (opt.release_draft || decision.release_draft);
  const bool initialize = !workspace.reuse_requests || !workspace.sessions_ready;
  if (!decode_prefill && (initialize || !prefill.initialized()) && !prefill.init(target_prefill_runtime, prefill_arena, "prefill", opt.prefill_graph, opt.target_layers)) {
    return false;
  }
  if ((initialize || !verify.initialized()) && !verify.init(target_verify_runtime, verify_arena, "verify",
      physical_width == opt.verify_seq ? opt.verify_graph : "model.0.s1", opt.target_layers)) {
    return false;
  }

  dflash::DraftTensorGeometry draft_geom;
  draft_geom.block = opt.block;
  draft_geom.cache_delta = opt.block;
  draft_geom.cache_ar_len = 2 * opt.block;
  draft_geom.num_layers = opt.draft_layers;
  draft_geom.draft_hidden = opt.draft_hidden;
  draft_geom.target_hidden = opt.target_hidden;
  if (ladder) {
    workspace.exchange.initializeCopyTargets(target_prefill_runtime, target_verify_runtime, prefill, verify,
        opt.prefill_seq, draft_geom.cache_delta, opt.target_hidden,
        draft_geom.cache_context + draft_geom.cache_delta + opt.prefill_seq + opt.block);
  }
  auto bindDraftSession = [&](bool prepared = false) {
    auto& resources = get_draft_resources();
    const std::string draft_graph = findDraftGraph(resources.runtime, opt);
    if (draft_graph.empty()) throw std::runtime_error("draft graph not found");
    if (((initialize && !prepared) || !draft.initialized()) &&
        !draft.init(resources.runtime, resources.arena, "draft", draft_graph, draft_geom)) {
      throw std::runtime_error("Draft session setup failed");
    }
    if (workspace.bounded_features && !draft.binding().cache_aware) throw std::runtime_error("Bounded features require cache-aware Draft");
    workspace.exchange.initialize(target_prefill_runtime, target_verify_runtime, resources.runtime,
        prefill, verify, draft, opt.prefill_seq, draft_geom.cache_delta, opt.target_hidden,
        draft_geom.cache_context + draft_geom.cache_delta + opt.prefill_seq + opt.block);
    if (workspace.exchange.enabled() && !draft.binding().cache_aware) {
      throw std::runtime_error("Paged features require cache-aware Draft");
    }
  };
  workspace.sessions_ready = true;
  const bool can_defer_draft = speculate && !stepwise && workspace.exchange.awaitingDraft() &&
      dflash::firstTokenBeforeDraft(resources.enabled());
  const bool start_session_draft = ladder && session && !retained.ready && initial_load_admitted &&
      ladder->allowsDraft() && !draft_lifecycle.busy();
  if (speculate && !can_defer_draft && (!stepwise || draft.initialized() || cache_prefix || start_session_draft)) {
    bindDraftSession();
  }
  workspace.exchange.reset();

  const auto graph_setup_end = Clock::now();
  dflash::AotModelConfig target_cfg;
  const bool target_kv_journal = targetKvJournalFromEnv();
  if (target_kv_journal && opt.prefill_seq != 2 * opt.verify_seq) {
    throw std::invalid_argument("J1 journal probe requires prefill_seq == 2 * verify_seq");
  }
  target_cfg.context_len = opt.prefill_context_len ? opt.prefill_context_len : opt.context_len;
  target_cfg.max_cache_len = target_kv_journal ? opt.context_len - opt.prefill_seq
                                                : opt.context_len - opt.verify_seq;
  target_cfg.max_ar_len = std::max(opt.prefill_seq, opt.verify_seq);
  target_cfg.num_layers = opt.target_layers;
  target_cfg.num_heads = opt.kv_heads;
  target_cfg.head_dim = opt.head_dim;
  target_cfg.key_layout = targetKeyLayoutFromEnv();
  target_cfg.fixed_cache_capacity = target_kv_journal || decode_prefill ? target_cfg.max_cache_len : 0;
  if ((session || cache_prefix) && (!workspace.exchange.enabled() || !workspace.reuse_requests || targetKvAsyncFromEnv())) {
    throw std::runtime_error("Request state probe requires page exchange, C1, synchronous commit");
  }
  const char* prefix_setting = std::getenv("XBLAST_PREFIX_ROWS");
  const int prefix_rows = prefix_setting ? std::stoi(prefix_setting) : 64;
  if (prefix_cache && (prefix_rows <= 0 || prefix_rows % opt.prefill_seq || prefix_rows >= opt.context_len - opt.prefill_seq)) {
    throw std::runtime_error("Prefix must be chunk aligned and inside the prefill window");
  }
  if (token_prefix && prefix_rows > draft_geom.cache_context) {
    throw std::runtime_error("Token prefix checkpoint must fit in the unwrapped Draft history");
  }
  const char* persistent_prefill_setting = std::getenv("XBLAST_PREFILL_BIND");
  const int prefill_bind_mode = persistent_prefill_setting ? std::stoi(persistent_prefill_setting) : 0;
  const bool persistent_prefill = prefill_bind_mode > 0 && !decode_prefill;
  const bool shared_prefill = prefill_bind_mode >= 2 && !decode_prefill;
  const bool direct_prefill = prefill_bind_mode == 3 && !decode_prefill;
  if (prefill_bind_mode < 0 || prefill_bind_mode > 3) throw std::runtime_error("Invalid prefill binding mode");
  if (shared_prefill && !workspace.reuse_requests) throw std::runtime_error("Shared prefill requires persistent sessions");

  const auto lookup_start = Clock::now();
  size_t matched_rows = 0;
  if (reuse_mode != "off" && retained.ready) {
    if (token_prefix) {
      matched_rows = dflash::commonTokenPrefix(retained.tokens, prompt_tokens);
    } else if (retained.tokens.size() <= prompt_tokens.size() &&
               std::equal(retained.tokens.begin(), retained.tokens.end(), prompt_tokens.begin())) {
      matched_rows = retained.tokens.size();
    }
  }
  const bool state_hit = matched_rows > 0;
  const bool session_append = state_hit && session;
  const bool defer_draft = can_defer_draft &&
      (session_append || (cache_prefix && state_hit && matched_rows == prompt_tokens.size()));
  if (can_defer_draft && !defer_draft) bindDraftSession();
  const bool live_target = session_append && retained.live_target;
  const bool live_draft = session_append && retained.live_draft;
  const auto target_init_start = Clock::now();
  auto target_owner = live_target ? std::move(retained.live_target) : std::make_unique<dflash::KvCacheManager<CacheT>>(target_cfg);
  auto& target_cache = *target_owner;
  if (!live_target && !direct_prefill) target_cache.init(decode_prefill ? physical_width : opt.prefill_seq);
  const size_t target_host_bytes = !live_target && !direct_prefill ? target_cache.totalBytes() : 0;
  const auto target_init_end = Clock::now();
  const char* target_layout_env = std::getenv("DFLASH_TARGET_KV_LAYOUT");
  const std::string target_layout = target_layout_env ? target_layout_env : "linear";
  if (target_layout != "linear" && target_layout != "ring") {
    throw std::invalid_argument("DFLASH_TARGET_KV_LAYOUT must be linear or ring");
  }
  const bool target_ring_requested = target_layout == "ring";
  bool target_layout_initialized = false;

  const auto draft_init_start = Clock::now();
  auto draft_owner = live_draft ? std::move(retained.live_draft) : std::make_unique<DraftCacheState>();
  auto& draft_cache = *draft_owner;
  auto bindDraftCache = [&] {
    if (live_draft) return;
    draft_cache.init(opt.draft_layers, opt.kv_heads, opt.head_dim, draft_geom.cache_context);
    if (draft.binding().cache_aware && draft_cache.allow_persistent && !draft_cache.bindPersistentInputs(draft)) {
      if (draft_cache.ring) {
        throw std::runtime_error("Draft ring layout could not bind persistent cache input slots");
      }
      draft_cache.persistent = false;
      draft_cache.ensureFallbackStorage();
      std::cerr << "[draft-kv] persistent input binding unavailable; using CPU-vector fallback\n";
    }
  };
  if (speculate && !defer_draft && (!stepwise || draft.initialized())) bindDraftCache();

  const auto draft_init_end = Clock::now();
  auto& target_hidden_history = workspace.features;
  target_hidden_history.reset(opt.target_hidden,
      !stepwise && !workspace.exchange.enabled() && workspace.bounded_features
          ? size_t(draft_geom.cache_context + draft_geom.cache_delta + opt.prefill_seq + opt.block) : 0,
      !speculate || stepwise || workspace.exchange.enabled() ? 0 : prompt_tokens.size() + opt.max_new + opt.block);
  workspace.profile.draft_reset_zero_bytes = workspace.reuse_requests ? 0 :
      size_t(opt.draft_layers) * opt.kv_heads * opt.head_dim * draft_geom.cache_context * 4;
  std::vector<int64_t> generated;
  generated.reserve(static_cast<size_t>(opt.max_new));

  int64_t pos = 0;
  int prompt_offset = 0;
  int64_t current_token = prompt_tokens.back();

  size_t restore_bytes = 0;
  double restore_ms = 0, restore_target_ms = 0, restore_draft_ms = 0;
  auto restoreDraft = [&](int rows) {
    const auto start = Clock::now();
    const auto& snapshot = session_append ? retained.session_draft.restoreAt(matched_rows) : retained.draft;
    draft_cache.restore(snapshot, rows);
    restore_draft_ms = elapsedMs(start, Clock::now());
    restore_bytes += token_prefix ? snapshot.bytes / retained.tokens.size() * matched_rows : snapshot.bytes;
    if (session_append) retained.session_draft.clear();
  };
  auto restore_state = [&]() {
    if (!state_hit) return;
    const auto restore_start = Clock::now();
    const int rows = token_prefix ? static_cast<int>(matched_rows) : -1;
    if (!live_target) {
      target_cache.restore(retained.target, rows);
      restore_target_ms = elapsedMs(restore_start, Clock::now());
      restore_bytes += token_prefix ? retained.target.bytes / retained.tokens.size() * matched_rows : retained.target.bytes;
    }
    if (!live_draft && !defer_draft && (!session_append || !ladder)) restoreDraft(rows);
    pos = prompt_offset = static_cast<int>(matched_rows);
    current_token = token_prefix ? retained.next_tokens.at(matched_rows - 1) : retained.current;
    target_hidden_history.advanceExternal(prompt_offset);
    workspace.exchange.adoptConsumedHistory(pos);
    target_layout_initialized = target_cache.ringEnabled();
    restore_ms = elapsedMs(restore_start, Clock::now());
  };
  if (!direct_prefill) restore_state();
  const auto view_start = Clock::now();
  const bool register_views = shared_prefill && !session_append && workspace.prefill_key_views.empty();
  if (shared_prefill && !session_append) {
    if (workspace.prefill_key_views.empty()) {
      const auto& source_binding = verify.binding();
      const auto& target_binding = prefill.binding();
      for (int layer = 0; layer < opt.target_layers; ++layer) {
        auto make_view = [&](size_t source_index, size_t target_index) {
          const auto& source = verify.inputs().at(source_index);
          const auto& destination = prefill.inputs().at(target_index);
          return dflash::sharePastInput(target_prefill_runtime, destination, target_verify_runtime, source);
        };
        workspace.prefill_key_views.push_back(make_view(source_binding.past_key_inputs.at(layer), target_binding.past_key_inputs.at(layer)));
        workspace.prefill_value_views.push_back(make_view(source_binding.past_value_inputs.at(layer), target_binding.past_value_inputs.at(layer)));
      }
    }
    for (int layer = 0; layer < opt.target_layers; ++layer) {
      prefill.inputs().at(prefill.binding().past_key_inputs.at(layer)) = workspace.prefill_key_views.at(layer);
      prefill.inputs().at(prefill.binding().past_value_inputs.at(layer)) = workspace.prefill_value_views.at(layer);
    }
  }
  const auto bind_start = Clock::now();
  size_t bind_copy_bytes = 0;
  if (session_append) {
    if (!live_target) bindTargetCacheToVerifyBuffers(verify, target_cache);
  } else if (decode_prefill) {
    bindTargetCacheToVerifyBuffers(verify, target_cache, true, &bind_copy_bytes);
  } else if (persistent_prefill) {
    bindTargetCacheToVerifyBuffers(prefill, target_cache, !direct_prefill, &bind_copy_bytes);
  }
  const auto bind_end = Clock::now();
  const size_t slot_zero_bytes = direct_prefill && !session_append ? target_cache.initBoundInputs(opt.prefill_seq) : 0;
  const auto slot_clear_end = Clock::now();
  if (direct_prefill) restore_state();
  std::vector<int64_t> prefix_next_tokens;
  if (cache_prefix && token_prefix && !retained.ready && prompt_tokens.size() >= static_cast<size_t>(prefix_rows)) {
    prefix_next_tokens.resize(prefix_rows);
  }
  auto consumeHistory = [&]() {
    int64_t next = draft_cache.origin + draft_cache.tokens;
    double graph_time = 0;
    while (next < target_hidden_history.end()) {
      const int count = std::min({draft_geom.cache_delta, int(target_hidden_history.end() - next), workspace.exchange.contiguousRows(next)});
      if (!runDraftCacheFillChunk(draft, draft_cache, target_hidden_history, next, count, opt, draft_geom, graph_time, workspace)) {
        throw std::runtime_error("Snapshot Draft catch-up failed");
      }
      next += count;
    }
    return graph_time;
  };
  auto saveState = [&](int64_t end, int64_t next_token) {
    const auto start = Clock::now();
    const double catchup_ms = consumeHistory();
    if (reuse_mode != "session") {
      retained.target = target_cache.snapshot(int(end));
      retained.draft = draft_cache.snapshot(token_prefix);
      retained.next_tokens = std::move(prefix_next_tokens);
    } else if (storage.release_draft) {
      const auto snapshot_start = Clock::now();
      auto snapshot = draft_cache.snapshot();
      storage.session_snapshot_bytes = snapshot.bytes;
      retained.session_draft.save(end, draft_cache.origin + draft_cache.tokens, 0, std::move(snapshot));
      std::cout << "[draft-residency] snapshot_bytes=" << storage.session_snapshot_bytes
                << " snapshot_ms=" << elapsedMs(snapshot_start, Clock::now()) << '\n';
    }
    retained.tokens.assign(prompt_tokens.begin(), prompt_tokens.begin() + std::min<size_t>(end, prompt_tokens.size()));
    retained.current = next_token;
    retained.ready = true;
    std::cout << "[state-save] mode=" << reuse_mode << " rows=" << end
              << " bytes=" << retained.target.bytes + retained.draft.bytes
              << " catchup_graph_ms=" << catchup_ms << " total_ms=" << elapsedMs(start, Clock::now()) << '\n';
  };
  double prefill_input_ms = 0, prefill_output_ms = 0, prefill_commit_ms = 0, prefill_graph_ms = 0;
  size_t prefill_input_bytes = 0, prefill_output_bytes = 0;
  int executed_prefill_chunks = 0;
  auto recordTarget = [&](int width, int64_t position, int count, const std::vector<int64_t>& block, int64_t next) {
    if (!std::getenv("XBLAST_TARGET_SCHEDULE")) return;
    const int capacity = ladder && (width == 1 || decode_prefill) ? opt.context_len - opt.verify_seq : opt.context_len - width;
    const int valid = target_cache.visibleTokens(position + count);
    uint64_t key_hash = 1469598103934665603ULL, value_hash = key_hash;
    auto mix = [](uint64_t& hash, CacheT value) {
      for (size_t index = 0; index < sizeof(CacheT); ++index) {
        hash ^= uint8_t(value >> (index * 8));
        hash *= 1099511628211ULL;
      }
    };
    for (const auto& layer : target_cache.layers()) {
      for (int lane = 0; lane < opt.kv_heads * opt.head_dim; ++lane) {
        for (int row = 0; row < valid; ++row) mix(key_hash, layer.key_in.data()[size_t(lane) * capacity + row]);
      }
      for (int head = 0; head < opt.kv_heads; ++head) {
        for (int index = 0; index < valid * opt.head_dim; ++index) mix(value_hash, layer.value_in.data()[size_t(head) * capacity * opt.head_dim + index]);
      }
    }
    std::cout << "[target-schedule] " << width << ' ' << position << ' ' << count << ' ' << next
              << ' ' << key_hash << ' ' << value_hash;
    for (auto token : block) std::cout << ' ' << token;
    std::cout << '\n';
  };

  const bool wide_session = session_append && live_target && !ladder && !stepwise && !defer_draft &&
      !decode_prefill && prefill.initialized() && workspace.exchange.enabled() &&
      ablation::flag("XBLAST_SESSION_WIDE") && prompt_tokens.size() - prompt_offset >= 16 &&
      prompt_tokens.size() <= size_t(opt.context_len - opt.prefill_seq) &&
      target_cache.canExportUnwrappedPrefix(pos);
  double session_handoff_ms = 0;
  size_t session_handoff_bytes = 0;
  std::unique_ptr<dflash::KvCacheManager<CacheT>> wide_cache;
  if (wide_session) {
    const auto start = Clock::now();
    wide_cache = std::make_unique<dflash::KvCacheManager<CacheT>>(target_cfg);
    bindTargetCacheToVerifyBuffers(prefill, *wide_cache, false);
    session_handoff_bytes += wide_cache->importUnwrappedPrefix(target_cache, pos, opt.prefill_seq, false);
    session_handoff_ms += elapsedMs(start, Clock::now());
  }
  auto& ingest_cache = wide_session ? *wide_cache : target_cache;
  const bool ingest_verify = decode_prefill || (session_append && !wide_session);
  const auto t_prefill0 = Clock::now();
  const size_t feature_row_bytes = size_t(opt.target_hidden) * sizeof(uint16_t);
  auto resume_owner = session_append && ladder ? std::move(retained.resume_history) : nullptr;
  if (!resume_owner) {
    resume_owner = std::make_unique<dflash::DraftResumeHistory>(
        stepwise, draft_geom.cache_delta, draft_geom.cache_context, feature_row_bytes);
    if (stepwise && pos) resume_owner->beginAt(pos, draft.initialized() ? &draft_cache : nullptr);
  }
  auto& resume_history = *resume_owner;
  std::vector<uint8_t> deferred_features;
  if (defer_draft) deferred_features.reserve((prompt_tokens.size() - prompt_offset) * feature_row_bytes);
  while (prompt_offset < static_cast<int>(prompt_tokens.size())) {
    auto& producer = ingest_verify ? verify : prefill;
    const int width = ingest_verify ? physical_width : opt.prefill_seq;
    int chunk = std::min(width, static_cast<int>(prompt_tokens.size()) - prompt_offset);
    if (cache_prefix && !retained.ready && pos < prefix_rows) chunk = std::min(chunk, prefix_rows - int(pos));
    if ((session_append || decode_prefill) && !defer_draft && draft.initialized()) consumeHistory();
    std::vector<int64_t> block(static_cast<size_t>(width), opt.mask_token);
    for (int i = 0; i < chunk; ++i) block[static_cast<size_t>(i)] = prompt_tokens[static_cast<size_t>(prompt_offset + i)];
    ingest_cache.rearrange(width);
    const auto input_start = Clock::now();
    const auto& cache_binding = producer.binding();
    for (size_t layer = 0; layer < ingest_cache.layers().size(); ++layer) {
      const auto& storage = ingest_cache.layers()[layer];
      const auto& key_input = producer.inputs().at(cache_binding.past_key_inputs.at(layer));
      const auto& value_input = producer.inputs().at(cache_binding.past_value_inputs.at(layer));
      const auto& key_output = producer.outputs().at(cache_binding.present_key_outputs.at(layer));
      const auto& value_output = producer.outputs().at(cache_binding.present_value_outputs.at(layer));
      if (!storage.key_in.aliases(key_input.host.data())) prefill_input_bytes += std::min(key_input.bytes(), storage.key_in.size() * sizeof(CacheT));
      if (!storage.value_in.aliases(value_input.host.data())) prefill_input_bytes += std::min(value_input.bytes(), storage.value_in.size() * sizeof(CacheT));
      if (!storage.key_out.aliases(key_output.host.data())) prefill_output_bytes += std::min(key_output.bytes(), storage.key_out.size() * sizeof(CacheT));
      if (!storage.value_out.aliases(value_output.host.data())) prefill_output_bytes += std::min(value_output.bytes(), storage.value_out.size() * sizeof(CacheT));
    }
    producer.fillCacheInputs(ingest_cache);
    prefill_input_ms += elapsedMs(input_start, Clock::now());
    producer.fillBlock(block, pos, width);
    if (ingest_verify) producer.fillVerifyAttention(width, ingest_cache.visibleTokens(pos));
    else producer.fillPrefillAttention(width, static_cast<int>(pos));
    if (speculate && workspace.exchange.enabled() &&
        (!ingest_verify || physical_width == opt.verify_seq)) {
      if (ingest_verify) workspace.exchange.prepareVerify(producer, pos, defer_draft || (stepwise && !draft.initialized()));
      else workspace.exchange.preparePrefill(producer, pos);
    }
    const auto graph_start = Clock::now();
    if (!producer.execute()) return false;
    prefill_graph_ms += elapsedMs(graph_start, Clock::now());
    ++executed_prefill_chunks;
    const auto output_start = Clock::now();
    producer.fillCacheOutputs(ingest_cache);
    prefill_output_ms += elapsedMs(output_start, Clock::now());
    const auto commit_start = Clock::now();
    ingest_cache.update(width, static_cast<int>(pos), chunk);
    prefill_commit_ms += elapsedMs(commit_start, Clock::now());
    resume_history.capture(producer, pos, chunk);
    if (speculate && workspace.exchange.enabled() &&
        (!ingest_verify || physical_width == opt.verify_seq)) {
      if (ingest_verify) workspace.exchange.publishVerify(chunk);
      else workspace.exchange.publishPrefill(chunk);
      target_hidden_history.advanceExternal(chunk);
      if (defer_draft) workspace.exchange.saveVerifyRows(deferred_features, chunk);
    } else if (stepwise) {
      target_hidden_history.advanceExternal(chunk);
    } else if (speculate) {
      appendTargetHidden(producer, width, 0, chunk, opt.target_hidden, target_hidden_history);
    }
    const auto& prefill_logits =
        producer.outputs()[producer.binding().logits_output == dflash::kNoTensor ? 0 : producer.binding().logits_output];
    if (!prefix_next_tokens.empty() && pos + chunk <= prefix_rows) {
      dflash::argmaxRowsAtRaw(prefill_logits, 0, chunk, opt.vocab, prefix_next_tokens.data() + pos);
      current_token = prefix_next_tokens[pos + chunk - 1];
    } else {
      current_token = dflash::argmaxTensorAtRaw(prefill_logits, chunk - 1, opt.vocab);
    }
    recordTarget(width, pos, chunk, block, current_token);
    pos += chunk;
    prompt_offset += chunk;
    // A wide append may advance beyond the old Draft window in one chunk.
    // Consume retained features before the generic decode synchronization can reset it.
    if (wide_session && draft.initialized()) consumeHistory();
    if (cache_prefix && !retained.ready && pos == prefix_rows) saveState(pos, current_token);
  }
  if (wide_session) {
    const auto start = Clock::now();
    session_handoff_bytes += target_cache.importUnwrappedPrefix(ingest_cache, pos, physical_width, target_ring_requested);
    session_handoff_ms += elapsedMs(start, Clock::now());
  }
  std::cout << "[session-ingest] wide=" << wide_session << " width=" << (ingest_verify ? physical_width : opt.prefill_seq)
            << " handoff_ms=" << session_handoff_ms << " handoff_bytes=" << session_handoff_bytes << '\n';
  const auto t_prefill1 = Clock::now();
  std::cout << "[prefill-copy] bound=" << prefill_bind_mode << " input_bytes=" << prefill_input_bytes
            << " output_bytes=" << prefill_output_bytes << " input_ms=" << prefill_input_ms
            << " output_ms=" << prefill_output_ms << " commit_ms=" << prefill_commit_ms
            << " graph_ms=" << prefill_graph_ms << " chunks=" << executed_prefill_chunks
            << " physical_width=" << (decode_prefill ? physical_width : opt.prefill_seq) << '\n';
  std::cout << "[state-hit] mode=" << reuse_mode << " hit=" << state_hit << " reused_tokens=" << matched_rows
            << " restore_bytes=" << restore_bytes << " restore_ms=" << restore_ms
            << " extra_snapshot_bytes=" << (retained.ready ? retained.target.bytes + retained.draft.bytes : 0) << '\n';
  std::cout << std::fixed << std::setprecision(3)
            << "[prefill-setup] total_ms=" << elapsedMs(run_context.request_start, t_prefill0)
            << " outer_ms=" << elapsedMs(run_context.request_start, setup_start)
            << " graph_setup_ms=" << elapsedMs(setup_start, graph_setup_end)
            << " lookup_ms=" << elapsedMs(lookup_start, target_init_start)
            << " host_init_ms=" << elapsedMs(target_init_start, target_init_end)
            << " host_init_bytes=" << target_host_bytes
            << " draft_init_ms=" << elapsedMs(draft_init_start, draft_init_end)
            << " views_ms=" << elapsedMs(view_start, bind_start)
            << " registered_views=" << register_views
            << " bind_ms=" << elapsedMs(bind_start, bind_end)
            << " bind_copy_bytes=" << bind_copy_bytes
            << " slot_clear_ms=" << elapsedMs(bind_end, slot_clear_end)
            << " slot_clear_bytes=" << slot_zero_bytes
            << " restore_target_ms=" << restore_target_ms
            << " restore_draft_ms=" << restore_draft_ms << '\n';
  const int prefill_chunks = executed_prefill_chunks;
  std::cout << std::fixed << std::setprecision(3)
            << "[TTFT] run=" << run_context.run_index
            << " phase=" << (run_context.warmup ? "warmup" : "measure")
            << " phase_index=" << run_context.phase_index
            << " prompt_tokens=" << prompt_tokens.size()
            << " prefill_chunks=" << prefill_chunks
            << " prefill_token_ready_ms=" << elapsedMs(t_prefill0, t_prefill1)
            << " request_token_ready_ms=" << elapsedMs(run_context.request_start, t_prefill1);
  if (run_context.run_index == 1) {
    std::cout << " cold_process_token_ready_ms=" << elapsedMs(run_context.process_start, t_prefill1);
  }
  std::cout << " first_token_id=" << current_token << "\n";
  sustained::instance().tokens(1);
  if (defer_draft) {
    dflash::publishFirstToken(current_token, run_context.request_start);
    bindDraftSession();
    bindDraftCache();
    restoreDraft(token_prefix ? static_cast<int>(matched_rows) : -1);
    std::cout << "[draft-early] restored_bytes=" << restore_bytes << " restore_ms=" << restore_draft_ms
              << " staged_bytes=" << deferred_features.size() << '\n';
    target_hidden_history.reset(opt.target_hidden, 0, 0);
    target_hidden_history.advanceExternal(matched_rows);
    for (size_t start = matched_rows; start < size_t(pos); start += opt.verify_seq) {
      const int count = std::min(size_t(opt.verify_seq), size_t(pos) - start);
      workspace.exchange.replayVerifyRows(start, count, deferred_features.data() + (start - matched_rows) * feature_row_bytes);
      target_hidden_history.advanceExternal(count);
      if (start + count < size_t(pos)) consumeHistory();
    }
  }
  const auto t_bind0 = Clock::now();
  if (shared_prefill && !session_append) {
    for (int layer = 0; layer < opt.target_layers; ++layer) {
      auto& storage = target_cache.layers().at(layer);
      auto& key = verify.inputs().at(verify.binding().past_key_inputs.at(layer));
      auto& value = verify.inputs().at(verify.binding().past_value_inputs.at(layer));
      auto& key_output = verify.outputs().at(verify.binding().present_key_outputs.at(layer));
      auto& value_output = verify.outputs().at(verify.binding().present_value_outputs.at(layer));
      storage.key_in.bindExternal(reinterpret_cast<CacheT*>(key.host.data()), key.bytes() / sizeof(CacheT), false);
      storage.value_in.bindExternal(reinterpret_cast<CacheT*>(value.host.data()), value.bytes() / sizeof(CacheT), false);
      storage.key_out.bindExternal(reinterpret_cast<CacheT*>(key_output.host.data()), key_output.bytes() / sizeof(CacheT), false);
      storage.value_out.bindExternal(reinterpret_cast<CacheT*>(value_output.host.data()), value_output.bytes() / sizeof(CacheT), false);
    }
    target_cache.rearrange(opt.verify_seq);
  } else if (persistent_prefill && !session_append) {
    for (auto& layer : target_cache.layers()) {
      layer.key_in.own(size_t(target_cfg.max_cache_len) * opt.kv_heads * opt.head_dim);
      layer.value_in.own(size_t(target_cfg.max_cache_len) * opt.kv_heads * opt.head_dim);
      layer.key_out.own(size_t(target_cfg.max_ar_len) * opt.kv_heads * opt.head_dim);
      layer.value_out.own(size_t(target_cfg.max_ar_len) * opt.kv_heads * opt.head_dim);
    }
  }
  const int bound_verify_cache_buffers = live_target || shared_prefill || decode_prefill ? 0 : bindTargetCacheToVerifyBuffers(verify, target_cache);
  if (target_kv_journal) {
    if (verify.binding().delta_key_inputs.size() != static_cast<size_t>(opt.target_layers) ||
        verify.binding().delta_value_inputs.size() != static_cast<size_t>(opt.target_layers)) {
      throw std::runtime_error("DFLASH_TARGET_KV_JOURNAL=1 requires per-layer delta key/value inputs");
    }
    clearTargetJournalInputs(verify);
    std::cout << "[target-kv] journal_probe=1 main_capacity=" << target_cfg.fixed_cache_capacity
              << " delta_capacity=" << opt.verify_seq
              << " semantics=masked-zero-overhead-only\n";
  }
  const auto t_bind1 = Clock::now();
  if (bound_verify_cache_buffers > 0) {
    std::cout << "[runtime] target verify cache buffers bound=" << bound_verify_cache_buffers
              << " (external TensorBuffer storage), target_verify_cache_bind="
              << elapsedMs(t_bind0, t_bind1) << " ms\n";
  }
  const bool target_kv_async = targetKvAsyncFromEnv();
  const int target_kv_async_cpu = targetKvAsyncCpuFromEnv();
  TargetKvCommitExecutor<CacheT> target_commit(target_cache, target_kv_async, target_kv_async_cpu);
  const bool fast_greedy = fastGreedyFromEnv();
  std::cout << "[runtime] fast_greedy=" << (fast_greedy ? 1 : 0) << "\n";
  std::cout << "[target-kv] commit_execution=" << (target_kv_async ? "async" : "sync")
            << " requested_worker_cpu=" << target_kv_async_cpu << "\n";

  int rounds = 0;
  uint64_t draft_calls = 0;
  int accepted_draft_tokens = 0;
  int draft_tokens_total = 0;
  double draft_ms = 0.0;
  double verify_ms = 0.0;
  double sample_ms = 0.0;
  double catchup_graph_ms = 0.0;
  std::unique_ptr<AsyncDraftCatchup> recovering_draft;
  double first_round_ms = 0.0;
  double first_token_to_next_burst_ms = 0.0;
  double first_additional_token_ms = -1;
  int first_round_output_tokens = 0;
  int first_round_additional_tokens = 0;
  HostTiming host_timing;

  ablation::begin();
  const auto t_decode0 = Clock::now();
  target_cache.resetProfile();
  bool draft_load_failed = false;
  auto nowMs = [&] { return uint64_t(elapsedMs(run_context.process_start, Clock::now())); };
  auto completeAction = [&](bool success) {
    const auto action = ladder->pending();
    ladder->complete(success, nowMs());
    std::cout << "[resource-ladder] action=" << dflash::resourceActionName(action)
              << " status=" << (success ? "completed" : "failed") << " level=" << ladder->level()
              << " generated=" << generated.size() << " physical_width=" << physical_width
              << " mono_ms=" << dflash::resourceTimeMs() << '\n';
    dflash::resourceSnapshot(dflash::resourceActionName(action));
  };
  auto cancelCatchup = [&](const char* reason) {
    if (!recovering_draft) return;
    std::cout << "[draft-catchup] state=cancelled reason=" << reason
              << " run=" << run_context.run_index << " mono_ms=" << dflash::resourceTimeMs() << '\n';
    draft_lifecycle.release(std::move(recovering_draft));
    if (ladder && ladder->pending() == dflash::ResourceAction::RestoreDraft) completeAction(false);
    else if (ladder) ladder->finishLoad();
  };
  auto changeTarget = [&](int width) {
    const auto start = Clock::now();
    target_commit.wait();
    auto hashKv = [&] {
      uint64_t hash = 1469598103934665603ULL;
      for (const auto& layer : target_cache.layers()) {
        for (const auto* storage : {&layer.key_in, &layer.value_in}) {
          for (size_t index = 0; index < storage->size(); ++index) {
            hash = (hash ^ storage->data()[index]) * 1099511628211ULL;
          }
        }
      }
      return hash;
    };
    const bool validate_kv = std::getenv("XBLAST_VALIDATE_TARGET_SWITCH") != nullptr;
    const uint64_t expected_hash = validate_kv ? hashKv() : 0;
    size_t saved_bytes = 0;
    for (auto& layer : target_cache.layers()) {
      saved_bytes += (layer.key_in.size() + layer.value_in.size()) * sizeof(CacheT);
      layer.key_in.own(layer.key_in.size());
      layer.value_in.own(layer.value_in.size());
      layer.key_out = {};
      layer.value_out = {};
    }
    const bool success = switch_target(width);
    bindTargetCacheToVerifyBuffers(verify, target_cache);
    target_cache.switchDecodeWidth(physical_width, opt.context_len - opt.verify_seq);
    if (validate_kv) {
      const uint64_t actual_hash = hashKv();
      if (actual_hash != expected_hash) throw std::runtime_error("Target KV changed during graph replacement");
      std::cout << "[target-switch-kv] exact=1 hash=" << actual_hash << '\n';
    }
    std::cout << "[target-switch] physical_width=" << physical_width << " saved_kv_bytes=" << saved_bytes
              << " switch_ms=" << elapsedMs(start, Clock::now()) << " success=" << success << '\n';
    return success;
  };
  if (opt.prefill_context_len) {
    const int capacity = opt.context_len - opt.verify_seq;
    target_cache.rearrange(opt.prefill_context_len - capacity);
    target_cache.switchDecodeWidth(physical_width, capacity);
  }
  if (ladder) {
    if (!live_target) target_cache.rearrange(opt.verify_seq);
    target_cache.switchDecodeWidth(physical_width, opt.context_len - opt.verify_seq);
    if (ladder->coldReleaseRequired()) cold_prefill(true);
    dflash::resourceSnapshot("decode-start");
  }
  const char* corun_gate = std::getenv("XBLAST_CORUN_GATE");
  const bool stream_mode = std::getenv("XBLAST_STREAM_INTERVAL_MS") != nullptr;
  const bool stop_at_eos = std::getenv("XBLAST_STOP_AT_EOS") != nullptr;
  bool corun_started = corun_gate && access(corun_gate, F_OK) == 0;
  if (corun_gate) {
    std::cout << "[corun-ready] pid=" << getpid() << " mono_ms=" << dflash::resourceTimeMs()
              << " draft_resident=" << draft.initialized() << " physical_width=" << physical_width << std::endl;
  }
  while (static_cast<int>(generated.size()) < opt.max_new) {
    ablation::Round ablation_round(pos);
    if (corun_gate && !stream_mode && !corun_started && generated.size() >= 32) {
      const auto timestamp = dflash::resourceTimeMs();
      std::ofstream signal(corun_gate);
      signal << timestamp << '\n';
      if (!signal) throw std::runtime_error("Cannot publish co-run start");
      corun_started = true;
      std::cout << "[corun-start] mono_ms=" << timestamp << " generated=" << generated.size() << std::endl;
    }
    const auto t_round0 = Clock::now();
    if (stepwise && (!corun_gate || corun_started)) {
      dflash::MemoryObservation observation;
      if (draft_lifecycle.finishRelease()) {
        std::cout << "[decode-draft] state=released generated=" << generated.size() << '\n';
      }
      if (ladder) {
        using dflash::ResourceAction;
        if (ladder->pending() == ResourceAction::ReleaseCold && cold_prefill(false)) completeAction(true);
        if (ladder->pending() == ResourceAction::ReleaseDraft && !draft.initialized() && !draft_lifecycle.busy()) {
          completeAction(true);
        }
        observation = decode_budget.observation();
        const auto action = ladder->next(observation, nowMs(), opt.max_new - generated.size());
        if (action != ResourceAction::None) {
          std::cout << "[resource-ladder] action=" << dflash::resourceActionName(action)
                    << " status=started generated=" << generated.size() << " available_mib="
                    << observation.available_mib.value_or(0) << " mono_ms=" << dflash::resourceTimeMs() << '\n';
        }
        if (action == ResourceAction::EvictCaches) {
          const size_t prefix_bytes = retained.prefixBytes();
          retained = RetainedState<CacheT>();
          size_t scratch_bytes = 0;
          auto trim = [&](auto& values) {
            scratch_bytes += values.capacity() * sizeof(typename std::decay_t<decltype(values)>::value_type);
            std::decay_t<decltype(values)> empty;
            values.swap(empty);
          };
          trim(workspace.packed_hidden);
          trim(workspace.noise);
          std::cout << "[resource-cache] evicted_prefix_bytes=" << prefix_bytes
                    << " released_scratch_capacity_bytes=" << scratch_bytes << '\n';
          completeAction(true);
        } else if (action == ResourceAction::ReleaseCold) {
          if (cold_prefill(true)) completeAction(true);
        } else if (action == ResourceAction::NarrowTarget) {
          const bool reload_probe = std::getenv("XBLAST_RESOURCE_RELOAD_WIDE_PROBE") != nullptr;
          completeAction(changeTarget(reload_probe ? opt.verify_seq : 1));
        } else if (action == ResourceAction::RestoreWide) {
          completeAction(changeTarget(opt.verify_seq));
        } else if (action == ResourceAction::ResumeCaching) {
          completeAction(true);
        }
      }
      const bool restoring_draft = ladder && ladder->pending() == dflash::ResourceAction::RestoreDraft;
      const bool allow_draft = ladder ? ladder->allowsDraft() || restoring_draft : decode_budget.allowDraft();
      const bool load_admitted = !ladder || ladder->admitsLoad(observation, ladder->draftLoadMiB());
      if (!allow_draft && draft.initialized()) {
        resume_history.save(draft_cache);
        release_draft_resources();
        draft_cache.persistent_key.clear();
        draft_cache.persistent_value.clear();
        draft_cache.persistent = false;
        std::cout << "[decode-draft] state=target-only generated=" << generated.size() << '\n';
      }
      try {
        if (auto loaded = draft_lifecycle.takeReady()) {
          std::cout << "[decode-draft] state=ready-observed mono_ms=" << dflash::resourceTimeMs()
                    << " generated=" << generated.size() << '\n';
          if (!allow_draft || (ladder && !ladder->acceptsLoaded(decode_budget.observation()))) {
            loaded->session = {};
            draft_lifecycle.release(std::move(loaded->resources));
            if (ladder) ladder->finishLoad();
            if (restoring_draft) completeAction(false);
          } else if (async_catchup) {
            recovering_draft = std::make_unique<AsyncDraftCatchup>();
            auto& recovery = *recovering_draft;
            recovery.prepared = std::move(*loaded);
            recovery.request = run_context.run_index;
            recovery.generated_start = generated.size();
            recovery.workspace.optimize_inputs = workspace.optimize_inputs;
            recovery.cache.init(opt.draft_layers, opt.kv_heads, opt.head_dim, draft_geom.cache_context);
            if (!recovery.cache.bindPersistentInputs(recovery.prepared.session)) {
              throw std::runtime_error("Background Draft persistent binding failed");
            }
            resume_history.initializeRecovery(recovery.cache, pos);
            recovery.initial_cursor = recovery.cache.origin + recovery.cache.tokens;
            recovery.validate = std::getenv("XBLAST_CATCHUP_VALIDATE") != nullptr;
            if (recovery.validate) recovery.initial = recovery.cache.snapshot();
            std::cout << "[draft-catchup] state=started run=" << recovery.request
                      << " cursor=" << recovery.initial_cursor << " target_end=" << pos
                      << " backlog=" << pos - recovery.initial_cursor << " generated=" << generated.size()
                      << " mono_ms=" << dflash::resourceTimeMs() << '\n';
          } else {
            if (ladder) ladder->finishLoad();
            install_draft(std::move(*loaded));
            bindDraftSession();
            bindDraftCache();
            std::cout << "[decode-draft] state=catchup-start mono_ms=" << dflash::resourceTimeMs()
                      << " generated=" << generated.size() << '\n';
            const int calls = resume_history.restore(draft_cache, workspace, pos,
                [&](int64_t start, int count) {
                  if (!runDraftCacheFillChunk(draft, draft_cache, target_hidden_history, start, count,
                                             opt, draft_geom, draft_ms, workspace)) {
                    throw std::runtime_error("Draft history fill failed");
                  }
                });
            draft_calls += calls;
            std::cout << "[decode-draft] state=attached generated=" << generated.size()
                      << " fill_calls=" << calls << " mono_ms=" << dflash::resourceTimeMs() << '\n';
            if (restoring_draft) completeAction(true);
          }
        }
        if (recovering_draft) {
          if (!allow_draft || (ladder && !ladder->acceptsLoaded(decode_budget.observation()))) {
            cancelCatchup("memory");
          } else {
            auto& recovery = *recovering_draft;
            if (recovery.request != run_context.run_index) throw std::logic_error("Stale Draft catch-up request");
            if (recovery.pending.valid() &&
                recovery.pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
              const double graph_time = recovery.pending.get();
              recovery.graph_ms += graph_time;
              catchup_graph_ms += graph_time;
              ++recovery.calls;
              ++draft_calls;
              std::cout << "[draft-catchup] state=chunk-complete run=" << recovery.request
                        << " cursor=" << recovery.cache.origin + recovery.cache.tokens << " target_end=" << pos
                        << " graph_ms=" << graph_time << " generated=" << generated.size()
                        << " mono_ms=" << dflash::resourceTimeMs() << '\n';
            }
            if (!recovery.pending.valid()) {
              const int64_t cursor = recovery.cache.origin + recovery.cache.tokens;
              if (cursor < resume_history.oldest()) {
                cancelCatchup("history-overrun");
              } else if (pos - cursor <= draft_geom.cache_delta) {
                const auto attach_start = Clock::now();
                if (recovery.validate) validateRecovery(recovery, draft_geom);
                install_draft(std::move(recovery.prepared));
                bindDraftSession(true);
                draft_cache = std::move(recovery.cache);
                workspace.mask_ready = false;
                workspace.scale_ready = false;
                workspace.hidden_slot_ready = false;
                resume_history.prepareTail(workspace.exchange, cursor, pos);
                std::cout << "[draft-catchup] state=attached run=" << recovery.request
                          << " fill_calls=" << recovery.calls << " cursor=" << cursor << " target_end=" << pos
                          << " pending_rows=" << pos - cursor
                          << " tokens_while_catching=" << generated.size() - recovery.generated_start
                          << " graph_ms=" << recovery.graph_ms << " attach_ms=" << elapsedMs(attach_start, Clock::now())
                          << " generated=" << generated.size() << " mono_ms=" << dflash::resourceTimeMs() << '\n';
                std::cout << "[decode-draft] state=attached generated=" << generated.size()
                          << " fill_calls=" << recovery.calls << " mono_ms=" << dflash::resourceTimeMs() << '\n';
                recovering_draft.reset();
                if (restoring_draft) completeAction(true);
                else if (ladder) ladder->finishLoad();
              } else {
                DraftCatchupChunk chunk;
                chunk.start = cursor;
                chunk.count = draft_geom.cache_delta;
                resume_history.copyRows(cursor, chunk.count, chunk.features);
                if (recovery.validate) recovery.validation_chunks.push_back(chunk);
                auto* worker = &recovery;
                recovery.pending = std::async(std::launch::async,
                    [worker, chunk = std::move(chunk), geometry = draft_geom] {
                      return fillRecoveryChunk(*worker, chunk, geometry);
                    });
              }
            }
          }
        }
        if (allow_draft && load_admitted && physical_width == opt.verify_seq && !draft.initialized() && !recovering_draft && !draft_lifecycle.busy() &&
            (!draft_load_failed || restoring_draft)) {
          if (ladder && !ladder->reserveLoad(observation, ladder->draftLoadMiB()))
            throw std::runtime_error("Draft load budget reservation failed");
          draft_lifecycle.load([prepare_draft, geometry = draft_geom] { return prepare_draft(geometry); });
          std::cout << "[decode-draft] state=loading generated=" << generated.size()
                    << " mono_ms=" << dflash::resourceTimeMs() << '\n';
        }
      } catch (const std::exception& error) {
        if (draft.initialized()) throw;
        const bool cancelled_recovery = bool(recovering_draft);
        if (cancelled_recovery) cancelCatchup("worker-error");
        if (ladder) ladder->finishLoad();
        draft_load_failed = true;
        std::cout << "[decode-draft] state=load-failed generated=" << generated.size()
                  << " error=" << error.what() << '\n';
        if (restoring_draft && !cancelled_recovery) completeAction(false);
      }
      if (restoring_draft && !load_admitted && !recovering_draft && !draft_lifecycle.busy() &&
          ladder->pending() == dflash::ResourceAction::RestoreDraft) completeAction(false);
    }
    const bool use_draft = speculate && (!stepwise || draft.initialized());
    const uint64_t draft_execution_before = use_draft ? draft.executionCount() : 0;
    ++rounds;
    std::vector<int64_t> seed_and_draft;
    seed_and_draft.reserve(static_cast<size_t>(opt.block));
    seed_and_draft.push_back(current_token);
    std::vector<int64_t> prev_draft_tokens;
    prev_draft_tokens.push_back(current_token);
    int remaining_draft = use_draft ? opt.block - 1 : 0;

    while (remaining_draft > 0) {
      const int step = std::min(opt.block, remaining_draft);
      const auto draft_noise0 = Clock::now();
      const auto noise_tokens = makeDraftNoiseTokens(prev_draft_tokens, opt.block, opt.mask_token);
      std::vector<float> noise;
      const bool direct_noise = workspace.optimize_inputs && draft.binding().cache_aware;
      if (!direct_noise) noise = embedding.lookupBlock(noise_tokens, opt.block);
      const auto draft_noise1 = Clock::now();
      host_timing.draft_noise_embed += elapsedMs(draft_noise0, draft_noise1);
      if (draft.binding().cache_aware) {
        const auto draft_sync0 = Clock::now();
        const double draft_ms_before_sync = draft_ms;
        auto [pending_start, pending_count] =
            syncDraftCacheToHistory(draft, draft_cache, target_hidden_history, opt, draft_geom, draft_ms, workspace);
        const auto draft_sync1 = Clock::now();
        const double draft_graph_in_sync = draft_ms - draft_ms_before_sync;
        host_timing.draft_sync_host += std::max(0.0, elapsedMs(draft_sync0, draft_sync1) - draft_graph_in_sync);
        const auto draft_fill0 = Clock::now();
        const auto noise_fill_start = Clock::now();
        if (direct_noise) embedding.fillSlot(draft.inputs().at(draft.binding().noise_input), noise_tokens, opt.block, workspace.noise);
        else dflash::fillDraftNoiseInput(draft.inputs(), draft.binding().noise_input, noise);
        workspace.profile.noise_ms += elapsedMs(noise_fill_start, Clock::now());
        fillFeatureInput(draft, target_hidden_history, pending_start, pending_count, opt.target_hidden, draft_geom.cache_delta, workspace);
        draft_cache.fillInputs(draft);
        prepareDraftMetadata(draft, draft_cache, pending_start, pending_count, true, draft_geom, workspace);
        const auto draft_fill1 = Clock::now();
        host_timing.draft_input_fill += elapsedMs(draft_fill0, draft_fill1);
      } else {
        const auto draft_fill0 = Clock::now();
        draft.fillStandardInputs(pos, noise, target_hidden_history.linear());
        const auto draft_fill1 = Clock::now();
        host_timing.draft_input_fill += elapsedMs(draft_fill0, draft_fill1);
      }
      const auto td0 = Clock::now();
      const char* snapshot_directory = std::getenv("XBLAST_SNAPSHOT_DIR");
      if (snapshot_directory && rounds == 1) {
        for (size_t index = 0; index < draft.inputs().size(); ++index) {
          const auto& buffer = draft.inputs().at(index);
          std::ofstream stream(std::string(snapshot_directory) + "/input-" + std::to_string(index) + ".bin", std::ios::binary);
          stream.write(reinterpret_cast<const char*>(buffer.host.data()), buffer.host.size());
          if (!stream) throw std::runtime_error("Cannot save Draft input snapshot");
        }
      }
      if (!draft.execute()) return false;
      if (snapshot_directory && rounds == 1) {
        for (size_t index = 0; index < draft.outputs().size(); ++index) {
          const auto& buffer = draft.outputs().at(index);
          std::ofstream stream(std::string(snapshot_directory) + "/output-" + std::to_string(index) + ".bin", std::ios::binary);
          stream.write(reinterpret_cast<const char*>(buffer.host.data()), buffer.host.size());
          if (!stream) throw std::runtime_error("Cannot save Draft output snapshot");
        }
      }
      const auto td1 = Clock::now();
      if (draft.binding().cache_aware) {
        const auto draft_append0 = Clock::now();
        const int64_t history_tokens = target_hidden_history.end();
        const int pending_count = static_cast<int>(std::min<int64_t>(
            draft_geom.cache_delta,
            std::max<int64_t>(0, history_tokens - (draft_cache.origin + draft_cache.tokens))));
        draft_cache.appendOutputs(draft, pending_count);
        const auto draft_append1 = Clock::now();
        host_timing.draft_cache_append += elapsedMs(draft_append0, draft_append1);
      }
      draft_ms += elapsedMs(td0, td1);
      if (draft.binding().output0 == dflash::kNoTensor || draft.binding().output0 >= draft.outputs().size()) {
        throw std::runtime_error("draft output0 missing");
      }
      const auto draft_argmax0 = Clock::now();
      auto dtoks = draftTokensFromOutput(draft.outputs()[draft.binding().output0], step, opt.vocab);
      const auto draft_argmax1 = Clock::now();
      host_timing.draft_argmax += elapsedMs(draft_argmax0, draft_argmax1);
      prev_draft_tokens.assign(dtoks.begin(), dtoks.begin() + step);
      for (int i = 0; i < step; ++i) seed_and_draft.push_back(dtoks[static_cast<size_t>(i)]);
      remaining_draft -= step;
    }

    std::vector<int64_t> verify_block(static_cast<size_t>(physical_width), opt.mask_token);
    const int verify_count = std::min(physical_width, static_cast<int>(seed_and_draft.size()));
    for (int i = 0; i < verify_count; ++i) verify_block[static_cast<size_t>(i)] = seed_and_draft[static_cast<size_t>(i)];

    host_timing.target_cache_wait += target_commit.wait();
    const auto tr0 = Clock::now();
    target_cache.rearrange(physical_width);
    if (!target_layout_initialized) {
      if (target_ring_requested) {
        const int initial_valid = target_cache.visibleTokens(pos);
        const int64_t initial_origin = std::max<int64_t>(0, pos - initial_valid);
        target_cache.enableRing(initial_valid, initial_origin);
      }
      target_layout_initialized = true;
    }
    const auto tr1 = Clock::now();
    host_timing.target_cache_rearrange += elapsedMs(tr0, tr1);

    const auto tci0 = Clock::now();
    verify.fillCacheInputs(target_cache);
    const auto tci1 = Clock::now();
    host_timing.target_cache_fill_inputs += elapsedMs(tci0, tci1);

    const auto tfi0 = Clock::now();
    verify.fillBlock(verify_block, pos, physical_width);
    verify.fillVerifyAttention(physical_width, target_cache.visibleTokens(pos));
    if (speculate && workspace.exchange.enabled() && physical_width == opt.verify_seq) {
      workspace.exchange.prepareVerify(verify, pos, stepwise && !use_draft);
    }
    const auto tfi1 = Clock::now();
    host_timing.target_input_fill += elapsedMs(tfi0, tfi1);

    const auto tv0 = Clock::now();
    if (!verify.execute()) return false;
    const auto tv1 = Clock::now();
    verify_ms += elapsedMs(tv0, tv1);

    const auto tco0 = Clock::now();
    verify.fillCacheOutputs(target_cache);
    const auto tco1 = Clock::now();
    host_timing.target_cache_read_outputs += elapsedMs(tco0, tco1);

    const auto ts0 = Clock::now();
    const auto& logits = verify.outputs()[verify.binding().logits_output == dflash::kNoTensor ? 0 : verify.binding().logits_output];
    int accepted_inputs = 1;
    std::vector<int64_t> target_argmax(static_cast<size_t>(verify_count), 0);
    std::vector<bool> target_argmax_valid(static_cast<size_t>(verify_count), false);
    for (int i = 1; i < verify_count && static_cast<int>(generated.size()) + accepted_inputs - 1 < opt.max_new; ++i) {
      const int64_t candidate = seed_and_draft[static_cast<size_t>(i)];
      const auto rank = dflash::rankAcceptTensorAtRaw(logits, i - 1, opt.vocab, static_cast<int>(candidate), opt.accept_topk,
                                                      fast_greedy);
      target_argmax[static_cast<size_t>(i - 1)] = rank.argmax;
      target_argmax_valid[static_cast<size_t>(i - 1)] = true;
      if (rank.accepted) {
        ++accepted_inputs;
      } else {
        break;
      }
    }
    const int correction_index = accepted_inputs - 1;
    if (correction_index >= 0 && correction_index < verify_count && !target_argmax_valid[static_cast<size_t>(correction_index)]) {
      target_argmax[static_cast<size_t>(correction_index)] =
          dflash::argmaxTensorAtRaw(logits, correction_index, opt.vocab);
      target_argmax_valid[static_cast<size_t>(correction_index)] = true;
    }
    int64_t next_current =
        correction_index >= 0 && correction_index < verify_count ? target_argmax[static_cast<size_t>(correction_index)] : 0;
    const auto ts1 = Clock::now();
    sample_ms += elapsedMs(ts0, ts1);

    const auto commit0 = Clock::now();
    const int new_tokens = dflash::committedOutputCount(seed_and_draft, accepted_inputs,
                                                       opt.max_new - generated.size(), stop_at_eos);
    if (new_tokens < accepted_inputs) {
      next_current = dflash::argmaxTensorAtRaw(logits, new_tokens - 1, opt.vocab);
    }
    for (int i = 0; i < new_tokens; ++i) generated.push_back(seed_and_draft[static_cast<size_t>(i)]);
    sustained::instance().tokens(generated.size());
    const auto commit1 = Clock::now();
    host_timing.output_commit += elapsedMs(commit0, commit1);

    ablation_round.emitted = new_tokens;
    ablation_round.accepted = std::max(0,new_tokens-1);
    accepted_draft_tokens += std::max(0, new_tokens - 1);
    draft_tokens_total += std::max(0, verify_count - 1);

    target_commit.submit(physical_width, static_cast<int>(pos), new_tokens);
    recordTarget(physical_width, pos, new_tokens, verify_block, next_current);

    const auto th0 = Clock::now();
    resume_history.capture(verify, pos, new_tokens);
    if (speculate && workspace.exchange.enabled() && physical_width == opt.verify_seq) {
      workspace.exchange.publishVerify(new_tokens);
      target_hidden_history.advanceExternal(new_tokens);
    } else if (stepwise) {
      target_hidden_history.advanceExternal(new_tokens);
    } else if (speculate) {
      appendTargetHidden(verify, opt.verify_seq, 0, new_tokens, opt.target_hidden, target_hidden_history);
    }
    const auto th1 = Clock::now();
    host_timing.append_hidden += elapsedMs(th0, th1);
    pos += new_tokens;
    current_token = next_current;
    if (use_draft) draft_calls += draft.executionCount() - draft_execution_before;
    if (std::getenv("XBLAST_TOKEN_EVENTS")) {
      std::ostringstream event;
      event << "[token-event] run=" << run_context.run_index << " generated=" << generated.size() << " count=" << new_tokens
            << " elapsed_ms=" << elapsedMs(run_context.request_start, Clock::now())
            << " physical_width=" << physical_width << " mono_ms=" << dflash::resourceTimeMs()
            << " draft_active=" << use_draft << " rounds=" << rounds
            << " proposed=" << draft_tokens_total << " accepted=" << accepted_draft_tokens
            << " draft_total_ms=" << draft_ms << " verify_total_ms=" << verify_ms
            << " catchup_graph_ms=" << catchup_graph_ms
            << " sampler_total_ms=" << sample_ms << " draft_calls=" << draft_calls
            << " draft_argmax_ms=" << host_timing.draft_argmax
            << " target_commit_ms=" << target_commit.updateMs()
            << " hidden_append_ms=" << host_timing.append_hidden << '\n';
      std::cout << event.str();
    }
    if (generated.size() > 1 && first_additional_token_ms < 0) {
      first_additional_token_ms = elapsedMs(t_prefill1, Clock::now());
    }
    if (rounds == 1) {
      const auto t_first_round1 = Clock::now();
      first_round_ms = elapsedMs(t_round0, t_first_round1);
      first_token_to_next_burst_ms = elapsedMs(t_prefill1, t_first_round1);
      first_round_output_tokens = new_tokens;
      first_round_additional_tokens = std::max(0, new_tokens - 1);
    }
    if (stop_at_eos && !generated.empty() && dflash::isEndToken(generated.back())) break;
  }
  cancelCatchup("request-end");
  host_timing.target_cache_wait += target_commit.wait();
  host_timing.target_cache_update = target_commit.updateMs();
  workspace.exchange.report();
  std::cout << "[kv-profile] key_ms=" << target_cache.keyMs() << " value_ms=" << target_cache.valueMs()
            << " shift_ms=" << target_cache.shiftMs() << " overflow_updates=" << target_cache.overflowUpdates()
            << " handoff_ms=" << elapsedMs(t_bind0, t_bind1) << "\n";
  std::cout << "[state-profile] A=" << workspace.optimize_inputs << " B=" << workspace.bounded_features
            << " C=" << workspace.reuse_requests << " hidden_ms=" << workspace.profile.hidden_ms
            << " rope_ms=" << workspace.profile.rope_ms << " mask_scale_ms=" << workspace.profile.mask_ms
            << " noise_fill_ms=" << workspace.profile.noise_ms
            << " rope_generated=" << workspace.profile.rope_rows_generated << " rope_reused=" << workspace.profile.rope_rows_reused
            << " mask_writes=" << workspace.profile.mask_writes << " scale_writes=" << workspace.profile.scale_writes
            << " feature_allocated_bytes=" << target_hidden_history.allocatedBytes()
            << " feature_begin=" << target_hidden_history.begin() << " feature_end=" << target_hidden_history.end()
            << " hidden_slot_write_bytes=" << workspace.profile.hidden_write_bytes
            << " hidden_zero_bytes=" << workspace.profile.hidden_zero_bytes
            << " hidden_staging_bytes=" << workspace.profile.hidden_staging_bytes
            << " draft_reset_zero_bytes=" << workspace.profile.draft_reset_zero_bytes << "\n";
  const auto t_decode1 = Clock::now();
  ablation::report();
  if (reuse_mode == "session") {
    if (!ladder || draft.initialized()) saveState(pos, current_token);
    else {
      retained.ready = true;
      retained.current = current_token;
    }
    if (ladder) retained.resume_history = std::move(resume_owner);
    retained.tokens = prompt_tokens;
    retained.tokens.insert(retained.tokens.end(), generated.begin(), generated.end());
  }

  const double prefill_ms = elapsedMs(t_prefill0, t_prefill1);
  const double decode_ms = elapsedMs(t_decode0, t_decode1);
  const double accept_rate = draft_tokens_total ? 100.0 * accepted_draft_tokens / draft_tokens_total : 0.0;
  const char* print_tokens_env = std::getenv("DFLASH_PRINT_TOKENS");
  const bool print_tokens = print_tokens_env && std::string(print_tokens_env) == "1";
  if (print_tokens) {
    std::cout << "[DFlash] output_tokens=";
    for (size_t i = 0; i < generated.size(); ++i) {
      if (i) std::cout << ",";
      std::cout << generated[i];
    }
    std::cout << "\n";
  }
  if (generated_out) *generated_out = generated;
  if (text_printer) text_printer(generated);
  std::cout << std::fixed << std::setprecision(3)
            << "[TTFT] run=" << run_context.run_index
            << " phase=" << (run_context.warmup ? "warmup" : "measure")
            << " phase_index=" << run_context.phase_index
            << " first_decode_round_ms=" << first_round_ms
            << " first_token_to_next_burst_ms=" << first_token_to_next_burst_ms
            << " first_additional_token_ms=" << first_additional_token_ms
            << " request_first_additional_token_ms=" << elapsedMs(run_context.request_start, t_prefill1) + first_additional_token_ms
            << " first_round_output_tokens=" << first_round_output_tokens
            << " first_round_additional_tokens=" << first_round_additional_tokens
            << "\n";
  std::cout << std::fixed << std::setprecision(3)
            << "[DFlash] summary: rounds=" << rounds
            << ", draft_tokens=" << draft_tokens_total
            << ", accepted_draft_tokens=" << accepted_draft_tokens
            << ", draft_accept_rate=" << accept_rate << "%"
            << ", accepted_inputs=" << generated.size()
            << ", avg_accept_inputs=" << (rounds ? static_cast<double>(generated.size()) / rounds : 0.0)
            << "\n";
  const double legacy_like_sampler_ms = sample_ms + host_timing.draft_argmax;
  std::cout << std::fixed << std::setprecision(3)
            << "[DFlash] timing: target_prefill=" << prefill_ms
            << " ms, target_verify=" << verify_ms
            << " ms, draft_model=" << draft_ms
            << " ms, background_catchup=" << catchup_graph_ms
            << " ms, sampler=" << legacy_like_sampler_ms
            << " ms, sampler_accept_only=" << sample_ms
            << " ms, decode_total=" << decode_ms
            << " ms\n";
  const double exposed_target_cache_ms =
      target_commit.async() ? host_timing.target_cache_wait : host_timing.target_cache_update;
  const double hidden_target_cache_ms = target_commit.async()
                                            ? std::max(0.0, host_timing.target_cache_update -
                                                                host_timing.target_cache_wait)
                                            : 0.0;
  const double measured_decode_parts =
      draft_ms + verify_ms + sample_ms + host_timing.draft_noise_embed + host_timing.draft_sync_host +
      host_timing.draft_input_fill + host_timing.draft_cache_append + host_timing.draft_argmax +
      host_timing.target_cache_rearrange + host_timing.target_cache_fill_inputs + host_timing.target_input_fill +
      host_timing.target_cache_read_outputs + exposed_target_cache_ms + host_timing.append_hidden +
      host_timing.output_commit;
  std::cout << std::fixed << std::setprecision(3)
            << "[DFlash] host_breakdown:"
            << " draft_noise_embed=" << host_timing.draft_noise_embed
            << " draft_sync_host=" << host_timing.draft_sync_host
            << " draft_input_fill=" << host_timing.draft_input_fill
            << " draft_cache_append=" << host_timing.draft_cache_append
            << " draft_argmax=" << host_timing.draft_argmax
            << " target_cache_rearrange=" << host_timing.target_cache_rearrange
            << " target_cache_fill_inputs=" << host_timing.target_cache_fill_inputs
            << " target_input_fill=" << host_timing.target_input_fill
            << " target_cache_read_outputs=" << host_timing.target_cache_read_outputs
            << " target_cache_update=" << host_timing.target_cache_update
            << " target_cache_wait=" << host_timing.target_cache_wait
            << " target_cache_hidden=" << hidden_target_cache_ms
            << " append_hidden=" << host_timing.append_hidden
            << " output_commit=" << host_timing.output_commit
            << " measured_decode_parts=" << measured_decode_parts
            << " unaccounted=" << (decode_ms - measured_decode_parts)
            << " ms\n";
  std::cout << "[draft-kv] mode=" << draft_cache.layoutName()
            << " full_input_copy_bytes=" << draft_cache.full_input_copy_bytes
            << " delta_commit_bytes=" << draft_cache.delta_commit_bytes
            << " shift_bytes=" << draft_cache.shift_bytes
            << " mask_fill_bytes=" << draft_cache.mask_fill_bytes
            << " origin=" << draft_cache.origin
            << " valid_tokens=" << draft_cache.tokens;
  if (draft_cache.ring) {
    std::cout << " committed_end=" << draft_cache.window.committedEnd()
              << " write_cursor=" << draft_cache.window.writeCursor()
              << " wrap_count=" << draft_cache.window.wrapCount()
              << " evicted_tokens=" << draft_cache.window.evictedTokens();
  }
  std::cout << "\n";
  std::cout << "[target-kv] mode=" << target_cache.layoutName()
            << " commit_execution=" << (target_commit.async() ? "async" : "sync")
            << " requested_worker_cpu=" << target_kv_async_cpu
            << " observed_worker_cpu=" << target_commit.workerCpu()
            << " commit_tasks=" << target_commit.taskCount()
            << " commit_compute_ms=" << target_commit.updateMs()
            << " commit_wait_ms=" << host_timing.target_cache_wait
            << " commit_hidden_ms=" << hidden_target_cache_ms
            << " max_commit_ms=" << target_commit.maxUpdateMs()
            << " delta_commit_bytes=" << target_cache.deltaCommitBytes()
            << " shift_bytes=" << target_cache.shiftBytes()
            << " visible_tokens=" << target_cache.visibleTokens(pos);
  if (target_cache.ringEnabled()) {
    std::cout << " origin=" << target_cache.window().origin()
              << " committed_end=" << target_cache.window().committedEnd()
              << " write_cursor=" << target_cache.window().writeCursor()
              << " wrap_count=" << target_cache.window().wrapCount()
              << " evicted_tokens=" << target_cache.window().evictedTokens();
  }
  std::cout << "\n";
  std::cout << std::fixed << std::setprecision(3)
            << "#################################\n"
            << "prompt tokens num = " << prompt_tokens.size() << "\n"
            << "decode tokens num = " << generated.size() << "\n"
            << "prefill time = " << prefill_ms / 1000.0 << " s\n"
            << " decode time = " << decode_ms / 1000.0 << " s\n"
            << "prefill speed = " << (prompt_tokens.empty() ? 0.0 : prompt_tokens.size() * 1000.0 / prefill_ms) << " tok/s\n"
            << " decode speed = " << (generated.empty() ? 0.0 : generated.size() * 1000.0 / decode_ms) << " tok/s\n"
            << "#################################\n";
  if (reuse_mode == "session") {
    retained.live_target = std::move(target_owner);
    if (!storage.release_draft && (!ladder || draft.initialized())) retained.live_draft = std::move(draft_owner);
  }
  storage.prefix_bytes = prefix_cache ? retained.prefixBytes() : 0;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const auto process_start = Clock::now();
  try {
    Options opt = parseOptions(argc, argv);
    dflash::RequestResources resources;
    dflash::DecodeMemoryBudget decode_budget;
    const bool tiered = !opt.target_narrow.empty();
    if (opt.prefill_context_len &&
        (!opt.target_only || tiered || opt.prefill_only || opt.prefill_context_len <= opt.context_len ||
         opt.prefill_context_len - opt.context_len + opt.verify_seq > opt.prefill_seq ||
         targetKvJournalFromEnv() ||
         (std::getenv("XBLAST_PREFILL_BIND") && std::string(std::getenv("XBLAST_PREFILL_BIND")) != "0"))) {
      throw std::invalid_argument("Separate prefill context length requires an unshared Target-only path");
    }
    std::unique_ptr<dflash::ResourceLadder> ladder;
    if (tiered) {
      if (!decode_budget.enabled() || !opt.target.empty() || targetKvJournalFromEnv()) {
        throw std::invalid_argument("Resource ladder requires memory watermarks and separate non-journal Target contexts");
      }
      ladder = std::make_unique<dflash::ResourceLadder>(decode_budget.lowMiB(),
          std::getenv("XBLAST_DECODE_MEMORY_RECOVER_MIB") ? decode_budget.recoverMiB() : decode_budget.lowMiB() + 1536,
          150, 1000, std::getenv("XBLAST_RESOURCE_MAX_LEVEL") ? std::stoi(std::getenv("XBLAST_RESOURCE_MAX_LEVEL")) : 4,
          dflash::resourcePolicyFromEnvironment());
    }
    const char* request_state = std::getenv("XBLAST_REQUEST_STATE");
    if (opt.target_only && (opt.release_draft || (request_state && std::string(request_state) != "off"))) {
      throw std::invalid_argument("--target-only requires independent requests without Draft or prefix cache");
    }
    if (!std::getenv("XBLAST_MMAP_CONTEXT")) setenv("XBLAST_MMAP_CONTEXT", "1", 0);
    const char* feature_exchange = std::getenv("XBLAST_FEATURE_EXCHANGE");
    if (decode_budget.enabled() &&
        (opt.target_only || opt.prefill_only || opt.release_draft || resources.enabled() ||
         (request_state && std::string(request_state) != "off" &&
          !(tiered && (std::string(request_state) == "prefix" || std::string(request_state) == "prefix-token" ||
                       (std::string(request_state) == "session" && std::getenv("XBLAST_APPEND_SESSION") &&
                        std::string(std::getenv("XBLAST_APPEND_SESSION")) == "1")))) ||
         !feature_exchange || std::string(feature_exchange) != "copy" ||
         opt.block != opt.verify_seq || targetKvAsyncFromEnv())) {
      throw std::invalid_argument("Decode memory control requires independent page-copy requests and synchronous Target commit");
    }
    if ((opt.release_draft || resources.enabled()) &&
        (opt.prefill_only || (feature_exchange && std::string(feature_exchange) == "shared"))) {
      throw std::invalid_argument("--release-draft requires decode with page-copy or disabled feature exchange");
    }
    std::vector<std::string> request_paths;
    std::vector<std::vector<int64_t>> request_inputs;
    if (!opt.prompt_list.empty()) {
      std::ifstream manifest(opt.prompt_list);
      if (!manifest) throw std::runtime_error("cannot open prompt list");
      std::string path;
      dflash::Qwen3Tokenizer tokenizer;
      if (!tokenizer.load(opt.tokenizer)) throw std::runtime_error("cannot load tokenizer");
      while (std::getline(manifest, path)) {
        if (path.empty()) continue;
        const char* raw_list = std::getenv("XBLAST_RAW_TOKEN_LIST");
        const char* append_session = std::getenv("XBLAST_APPEND_SESSION");
        const bool allow_empty = append_session && std::string(append_session) == "1" && !request_paths.empty();
        auto encoded = raw_list && std::string(raw_list) == "1"
            ? readTokenIds(path, allow_empty) : tokenizer.encodeChatPrompt(readTextFile(path));
        if (encoded.empty() && !allow_empty) {
          throw std::runtime_error("empty prompt tokens");
        }
        request_paths.push_back(path);
        request_inputs.push_back(std::move(encoded));
      }
      if (request_paths.empty()) throw std::runtime_error("empty prompt list");
      opt.prompt_file = request_paths.front();
    }
    std::vector<int64_t> prompt_tokens;
    const bool prompt_uses_tokenizer = !opt.prompt_file.empty();
    const char* decode_text_env = std::getenv("DFLASH_DECODE_TEXT");
    const bool decode_text = prompt_uses_tokenizer && !(decode_text_env && std::string(decode_text_env) == "0");
    const auto t_input0 = Clock::now();
    if (!opt.prompt_file.empty()) {
      dflash::Qwen3Tokenizer tokenizer;
      if (!tokenizer.load(opt.tokenizer)) {
        throw std::runtime_error("failed to load tokenizer: " + opt.tokenizer);
      }
      prompt_tokens = tokenizer.encodeChatPrompt(readTextFile(opt.prompt_file));
      std::cout << "[runtime] tokenized prompt_file=" << opt.prompt_file
                << " tokenizer=" << opt.tokenizer
                << " prompt_tokens=" << prompt_tokens.size() << "\n";
    } else {
      prompt_tokens = readTokenIds(opt.tokens);
    }
    if (opt.prompt_tokens_override > 0 && opt.prompt_tokens_override != static_cast<int>(prompt_tokens.size())) {
      const std::vector<int64_t> source_tokens = prompt_tokens;
      prompt_tokens.resize(static_cast<size_t>(opt.prompt_tokens_override));
      for (int i = 0; i < opt.prompt_tokens_override; ++i) {
        prompt_tokens[static_cast<size_t>(i)] = source_tokens[static_cast<size_t>(i) % source_tokens.size()];
      }
      std::cout << "[runtime] prompt_tokens_override=" << opt.prompt_tokens_override
                << " source_tokens=" << source_tokens.size() << "\n";
    }
    const auto t_input1 = Clock::now();

    const auto t_context0 = Clock::now();
    dflash::QnnRuntime target_merged_runtime;
    dflash::QnnRuntime target_prefill_runtime(tiered);
    const dflash::ArenaBackend arena_backend = dflash::arenaBackendFromEnvironment();
    std::unique_ptr<dflash::GraphResources> draft_resources;
    std::unique_ptr<dflash::QnnRuntime> target_verify_runtime;
    dflash::QnnRuntime* prefill_runtime = nullptr;
    dflash::QnnRuntime* verify_runtime = nullptr;
    if (opt.release_draft || resources.enabled() || decode_budget.enabled()) {
      setenv("XBLAST_KEEP_QNN_LIBRARIES", "1", 1);
    }
    auto load_draft = [&]() {
      draft_resources = std::make_unique<dflash::GraphResources>(
          opt.release_draft || resources.enabled() || decode_budget.enabled(), arena_backend, prefill_runtime->backendOwnerForSharing());
      return loadRuntime(draft_resources->runtime, opt.draft, "draft");
    };
    if (!opt.target.empty()) {
      if (!loadRuntime(target_merged_runtime, opt.target, "target")) return 1;
      prefill_runtime = &target_merged_runtime;
      verify_runtime = &target_merged_runtime;
    } else {
      if (!loadRuntime(target_prefill_runtime, opt.target_prefill, "target_prefill")) return 1;
      prefill_runtime = &target_prefill_runtime;
      if (!opt.prefill_only) {
        target_verify_runtime = std::make_unique<dflash::QnnRuntime>(tiered, prefill_runtime->backendOwnerForSharing());
        if (!loadRuntime(*target_verify_runtime, opt.target_verify, "target_verify")) return 1;
        verify_runtime = target_verify_runtime.get();
      }
    }
    if (!opt.prefill_only && !opt.target_only && !opt.release_draft && !resources.enabled() &&
        !decode_budget.enabled() && !load_draft()) return 1;
    if (decode_budget.enabled() && prefill_runtime->backendOwnerForSharing()) {
      throw std::invalid_argument("Decode memory control requires independent Target and Draft QNN backends");
    }
    const auto t_context1 = Clock::now();

    dflash::RequestArenas arenas(*prefill_runtime, verify_runtime, nullptr, arena_backend);
    const auto& prefill_arena = arenas.prefill();
    auto* verify_arena = arenas.verify();
    std::cout << "[arena] requested_backend="
              << (arena_backend == dflash::ArenaBackend::kRawRpcmemSlab ? "raw-rpcmem-slab"
                                                                        : "registered-slots")
              << "\n";

    EmbeddingTable embedding;
    const auto t_embedding0 = Clock::now();
    if (!opt.prefill_only && !opt.target_only) {
      if (!embedding.load(opt.embedding, opt.vocab, opt.draft_hidden)) {
        throw std::runtime_error("failed to load embedding: " + opt.embedding);
      }
      std::cout << "[runtime] loaded embedding=" << opt.embedding
                << " vocab=" << opt.vocab
                << " hidden=" << opt.draft_hidden << "\n";
    }
    const auto t_embedding1 = Clock::now();
    std::cout << std::fixed << std::setprecision(3)
              << "[TTFT] setup input_prepare_ms=" << elapsedMs(t_input0, t_input1)
              << " context_load_ms=" << elapsedMs(t_context0, t_context1)
              << " embedding_load_ms=" << elapsedMs(t_embedding0, t_embedding1)
              << " process_to_model_ready_ms=" << elapsedMs(process_start, t_embedding1)
              << " warmup_runs=" << opt.warmup_runs
              << " repeat=" << opt.repeat
              << "\n";

    std::vector<int64_t> generated_tokens;
    std::function<void(const std::vector<int64_t>&)> text_printer;
    if (decode_text) {
      text_printer = [&](const std::vector<int64_t>& tokens) {
        dflash::Qwen3Tokenizer tokenizer;
        if (!tokenizer.load(opt.tokenizer)) {
          throw std::runtime_error("failed to reload tokenizer for decode: " + opt.tokenizer);
        }
        std::cout << "========== Generated Text ==========\n"
                  << tokenizer.decode(tokens)
                  << "\n========== End Generated Text ==========\n";
      };
    }
    if (opt.target_kv_dtype != "uint16" && opt.target_kv_dtype != "uint8") {
      throw std::runtime_error("unsupported target_kv_dtype: " + opt.target_kv_dtype);
    }

    dflash::TargetGraphSession prefill_only_session;
    if (opt.prefill_only &&
        !prefill_only_session.init(*prefill_runtime,
                                   *prefill_arena,
                                   "prefill-only",
                                   opt.prefill_graph,
                                   opt.target_layers)) {
      return 1;
    }

    const int requests_per_repeat = request_paths.empty() ? 1 : static_cast<int>(request_paths.size());
    const int total_runs = opt.warmup_runs + opt.repeat * requests_per_repeat;
    dflash::StateWorkspace workspace;
    RetainedState<uint16_t> retained_u16;
    RetainedState<uint8_t> retained_u8;
    std::vector<int64_t> session_history;
    auto enabled = [](const char* name) { const char* value = std::getenv(name); return value && std::string(value) == "1"; };
    workspace.optimize_inputs = enabled("XBLAST_STATE_A");
    workspace.bounded_features = enabled("XBLAST_STATE_B");
    workspace.reuse_requests = enabled("XBLAST_STATE_C");
    if (decode_budget.enabled() && (!workspace.reuse_requests || !enabled("DFLASH_DRAFT_KV_PERSISTENT") ||
        !std::getenv("DFLASH_DRAFT_KV_LAYOUT") || std::string(std::getenv("DFLASH_DRAFT_KV_LAYOUT")) != "ring")) {
      throw std::invalid_argument("Decode memory control requires persistent Draft ring slots");
    }
    const auto prepare_draft = [&](dflash::DraftTensorGeometry geometry) {
      PreparedDraft prepared;
      prepared.resources = std::make_unique<dflash::GraphResources>(true, arena_backend);
      auto& runtime = prepared.resources->runtime;
      if (!loadRuntime(runtime, opt.draft, "draft")) throw std::runtime_error("Draft context load failed");
      const auto graph = findDraftGraph(runtime, opt);
      if (graph.empty() || !prepared.session.init(runtime, prepared.resources->arena, "draft", graph, geometry) ||
          !prepared.session.binding().cache_aware) {
        throw std::runtime_error("Draft slot initialization failed");
      }
      return prepared;
    };
    DraftLifecycle draft_lifecycle;
    const auto install_draft = [&](PreparedDraft prepared) {
      if (draft_resources || workspace.draft.initialized()) throw std::logic_error("Draft context is still resident");
      draft_resources = std::move(prepared.resources);
      workspace.draft = std::move(prepared.session);
    };
    int physical_width = opt.verify_seq;
    std::future<void> cold_release;
    const auto cold_prefill = [&](bool start) {
      if (cold_release.valid()) {
        if (cold_release.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
        cold_release.get();
        std::cout << "[resource-cold] state=released\n";
      }
      if (!start || !prefill_runtime->context()) return true;
      const size_t live_features = workspace.exchange.detachPrefill();
      workspace.prefill = {};
      workspace.prefill_key_views.clear();
      workspace.prefill_value_views.clear();
      const size_t arena_bytes = prefill_arena->stats().backing_bytes;
      prefill_arena->clear();
      std::cout << "[resource-cold] state=releasing arena_backing_bytes=" << arena_bytes
                << " preserved_feature_bytes=" << live_features << '\n';
      cold_release = std::async(std::launch::async, [prefill_runtime] { prefill_runtime->releaseContext(); });
      return false;
    };
    const auto switch_target = [&](int width) {
      const int old_width = physical_width;
      std::vector<dflash::TensorDesc> expected;
      for (auto index : workspace.verify.binding().past_key_inputs) expected.push_back(workspace.verify.inputs().at(index).desc);
      for (auto index : workspace.verify.binding().past_value_inputs) expected.push_back(workspace.verify.inputs().at(index).desc);
      const auto clear = [&] {
        if (prefill_runtime->context()) {
          for (const auto& view : workspace.prefill_key_views) prefill_runtime->releaseSharedView(view);
          for (const auto& view : workspace.prefill_value_views) prefill_runtime->releaseSharedView(view);
        }
        workspace.prefill_key_views.clear();
        workspace.prefill_value_views.clear();
        workspace.exchange.detachVerify();
        workspace.verify = {};
        verify_arena->clear();
        verify_runtime->releaseContext();
      };
      const auto load = [&](int selected_width) {
        const std::string path = selected_width == opt.verify_seq ? opt.target_verify : opt.target_narrow;
        const std::string graph = selected_width == opt.verify_seq ? opt.verify_graph : "model.0.s1";
        if (!verify_runtime->loadContextBinary(path) ||
            !workspace.verify.init(*verify_runtime, *verify_arena, "verify", graph, opt.target_layers)) {
          throw std::runtime_error("Replacement Target load failed");
        }
        std::vector<size_t> inputs = workspace.verify.binding().past_key_inputs;
        const auto& values = workspace.verify.binding().past_value_inputs;
        inputs.insert(inputs.end(), values.begin(), values.end());
        if (inputs.size() != expected.size()) throw std::runtime_error("Replacement Target KV layer mismatch");
        for (size_t index = 0; index < inputs.size(); ++index) {
          const auto& actual = workspace.verify.inputs().at(inputs[index]).desc;
          const auto& previous = expected[index];
          if (actual.dims != previous.dims || actual.dtype != previous.dtype ||
              actual.quant.quantizationEncoding != previous.quant.quantizationEncoding ||
              actual.quant.scaleOffsetEncoding.scale != previous.quant.scaleOffsetEncoding.scale ||
              actual.quant.scaleOffsetEncoding.offset != previous.quant.scaleOffsetEncoding.offset) {
            throw std::runtime_error("Replacement Target KV shape or quantization mismatch");
          }
        }
        const auto& binding = workspace.verify.binding();
        if (binding.extra_outputs.size() != 1) throw std::runtime_error("Replacement Target packed features missing");
        const auto& features = workspace.verify.outputs().at(binding.extra_outputs.front());
        if (features.desc.dtype != QNN_DATATYPE_FLOAT_16 || features.bytes() != size_t(selected_width) * opt.target_hidden * 2) {
          throw std::runtime_error("Replacement Target feature dtype or shape mismatch");
        }
        if (selected_width == opt.verify_seq) workspace.exchange.rebindVerify(*verify_runtime, workspace.verify);
        physical_width = selected_width;
      };
      clear();
      dflash::resourceSnapshot("target-released");
      try {
        load(width);
        return true;
      } catch (const std::exception& error) {
        std::cerr << "[target-switch] replacement_failed=" << error.what() << " restoring_width=" << old_width << '\n';
        clear();
        load(old_width);
        return false;
      }
    };
    const char* stream_setting = std::getenv("XBLAST_STREAM_INTERVAL_MS");
    const uint64_t stream_interval = stream_setting ? std::stoull(stream_setting) : 0;
    uint64_t stream_epoch = 0;
    if (stream_setting && (!std::getenv("XBLAST_CORUN_GATE") || opt.warmup_runs != 1 ||
                           !std::getenv("XBLAST_STOP_AT_EOS"))) {
      throw std::invalid_argument("Request stream requires one warmup, a common gate and EOS termination");
    }
    for (int run = 0; run < total_runs; ++run) {
      if (!sustained::instance().next()) break;
      const bool warmup = run < opt.warmup_runs;
      const int phase_index = warmup ? run + 1 : run - opt.warmup_runs + 1;
      uint64_t arrival_ms = 0;
      if (stream_setting && !warmup) {
        if (!stream_epoch) {
          stream_epoch = dflash::resourceTimeMs();
          std::ofstream signal(std::getenv("XBLAST_CORUN_GATE"));
          signal << stream_epoch << '\n';
          if (!signal) throw std::runtime_error("Cannot publish service epoch");
          std::cout << "[stream-start] mono_ms=" << stream_epoch << " interval_ms=" << stream_interval
                    << " requests=" << total_runs - opt.warmup_runs << std::endl;
        }
        arrival_ms = stream_epoch + uint64_t(phase_index - 1) * stream_interval;
        const auto now = dflash::resourceTimeMs();
        if (arrival_ms > now) std::this_thread::sleep_for(std::chrono::milliseconds(arrival_ms - now));
        std::cout << "[stream-request] index=" << phase_index << " run=" << run + 1
                  << " arrival_ms=" << arrival_ms << " start_ms=" << dflash::resourceTimeMs() << std::endl;
      }
      if (ladder) {
        uint64_t needed = std::numeric_limits<uint64_t>::max();
        if (stream_setting && !warmup && run + 1 < total_runs && !enabled("XBLAST_APPEND_SESSION")) {
          const auto process_epoch = std::chrono::duration_cast<std::chrono::milliseconds>(
              process_start.time_since_epoch()).count();
          needed = stream_epoch + uint64_t(phase_index) * stream_interval - uint64_t(process_epoch);
        }
        ladder->setPrefillNeededAt(needed);
      }
      const RunContext run_context{
          run + 1,
          phase_index,
          warmup,
          process_start,
          Clock::now(),
      };
      const bool print_text_this_run = decode_text && run + 1 == total_runs;
      const std::function<void(const std::vector<int64_t>&)> run_text_printer =
          print_text_this_run ? text_printer : std::function<void(const std::vector<int64_t>&)>();
      auto request_tokens = prompt_tokens;
      if (!request_paths.empty()) {
        const int request_index = warmup ? run % requests_per_repeat : (run - opt.warmup_runs) % requests_per_repeat;
        request_tokens = request_inputs.at(request_index);
        std::cout << "[eval-request] sample=" << request_paths.at(request_index)
                  << " phase=" << (warmup ? "warmup" : "measure")
                  << " repeat=" << (warmup ? 0 : (run - opt.warmup_runs) / requests_per_repeat + 1) << '\n';
      }
      if (enabled("XBLAST_ALTERNATE_PROMPTS") && run % 2 == 1) {
        request_tokens.resize(std::max<size_t>(1, request_tokens.size() / 2));
        std::cout << "[state-test] shortened_request_tokens=" << request_tokens.size() << "\n";
      }
      if (enabled("XBLAST_APPEND_SESSION") && !session_history.empty()) {
        if (enabled("XBLAST_REUSE_CHAT_SUFFIX") && !request_tokens.empty() &&
            session_history.back() == request_tokens.front() && request_tokens.front() == 151645)
          request_tokens.erase(request_tokens.begin());
        request_tokens.insert(request_tokens.begin(), session_history.begin(), session_history.end());
      }
      auto get_draft_resources = [&]() -> dflash::GraphResources& {
        if (!draft_resources) {
          const auto load_start = Clock::now();
          if (!load_draft()) throw std::runtime_error("Draft context load failed");
          draft_resources->arena.resetRequest();
          std::cout << "[draft-residency] run=" << run + 1
                    << " context_load_ms=" << elapsedMs(load_start, Clock::now()) << '\n';
        }
        return *draft_resources;
      };
      auto release_draft_resources = [&]() -> size_t {
        if (!draft_resources) return 0;
        const auto release_start = Clock::now();
        const size_t backing_bytes = draft_resources->arena.stats().backing_bytes;
        workspace.exchange.detachDraft();
        workspace.draft = {};
        workspace.scale_ready = false;
        workspace.hidden_slot_ready = false;
        workspace.hidden_active_rows = 0;
        if (decode_budget.enabled()) draft_lifecycle.release(std::move(draft_resources));
        else draft_resources.reset();
        std::cout << "[draft-residency] run=" << run + 1
                  << " release_ms=" << elapsedMs(release_start, Clock::now()) << '\n';
        return backing_bytes;
      };
      if (tiered && cold_release.valid()) {
        cold_release.get();
        if (ladder->pending() == dflash::ResourceAction::ReleaseCold) {
          ladder->complete(true, uint64_t(elapsedMs(process_start, Clock::now())));
        }
      }
      if (tiered && !(run > 0 && enabled("XBLAST_APPEND_SESSION")) &&
          !prefill_runtime->context() && !ladder->coldReleaseRequired() &&
          ladder->admitsLoad(decode_budget.observation(), ladder->prefillLoadMiB())) {
        const auto start = Clock::now();
        if (!prefill_runtime->loadContextBinary(opt.target_prefill) ||
            !workspace.prefill.init(*prefill_runtime, *prefill_arena, "prefill", opt.prefill_graph, opt.target_layers)) {
          throw std::runtime_error("On-demand prefill reload failed");
        }
        workspace.exchange.rebindPrefill(*prefill_runtime, workspace.prefill);
        std::cout << "[resource-cold] state=reloaded run=" << run + 1
                  << " mono_ms=" << dflash::resourceTimeMs() << " reload_ms=" << elapsedMs(start, Clock::now()) << '\n';
      }
      arenas.resetRequest();
      if (draft_resources) draft_resources->arena.resetRequest();
      bool ok = false;
      dflash::RequestStorage storage;
      if (opt.prefill_only && opt.target_kv_dtype == "uint16") {
        ok = runPrefillOnly<uint16_t>(prefill_only_session, opt, prompt_tokens, run_context);
      } else if (opt.prefill_only) {
        ok = runPrefillOnly<uint8_t>(prefill_only_session, opt, prompt_tokens, run_context);
      } else if (opt.target_kv_dtype == "uint16") {
        ok = runDecodeTyped<uint16_t>(*prefill_runtime,
                                      *verify_runtime,
                                      get_draft_resources,
                                      release_draft_resources,
                                      *prefill_arena,
                                      *verify_arena,
                                      opt,
                                      request_tokens,
                                      embedding,
                                      run_context,
                                      &generated_tokens,
                                      run_text_printer,
                                      workspace, retained_u16, resources, storage, decode_budget,
                                      draft_lifecycle, prepare_draft, install_draft,
                                      ladder.get(), physical_width, cold_prefill, switch_target);
      } else {
        ok = runDecodeTyped<uint8_t>(*prefill_runtime,
                                     *verify_runtime,
                                     get_draft_resources,
                                     release_draft_resources,
                                     *prefill_arena,
                                     *verify_arena,
                                     opt,
                                     request_tokens,
                                     embedding,
                                     run_context,
                                     &generated_tokens,
                                     run_text_printer,
                                     workspace, retained_u8, resources, storage, decode_budget,
                                     draft_lifecycle, prepare_draft, install_draft,
                                     ladder.get(), physical_width, cold_prefill, switch_target);
      }
      if (!ok) return 1;
      if (enabled("XBLAST_APPEND_SESSION")) {
        session_history = request_tokens;
        session_history.insert(session_history.end(), generated_tokens.begin(), generated_tokens.end());
      }
      if (enabled("DFLASH_PRINT_TOKENS")) {
        std::cout << "[request-input] tokens=";
        for (size_t index = 0; index < request_tokens.size(); ++index) std::cout << (index ? "," : "") << request_tokens[index];
        std::cout << '\n';
      }
      std::cout << "[eval-request-end] request_total_ms=" << elapsedMs(run_context.request_start, Clock::now()) << '\n';
      const bool guards_ok = arenas.validateGuards() && (!draft_resources || draft_resources->arena.validateGuards());
      if (!guards_ok) {
        std::cerr << "[arena] guard validation failed; refusing to continue\n";
        return 1;
      }
      auto print_arena = [](const char* role, const dflash::PersistentStateArena& arena) {
        const auto& stats = arena.stats();
        std::cout << "[arena] role=" << role
                  << " backend=" << arena.backendName()
                  << " sets=" << stats.buffer_sets
                  << " hits=" << stats.acquire_hits
                  << " misses=" << stats.acquire_misses
                  << " allocations=" << stats.allocation_count
                  << " registrations=" << stats.registration_count
                  << " payload_bytes=" << stats.payload_bytes
                  << " backing_bytes=" << stats.backing_bytes
                  << " resets=" << stats.reset_count
                  << " reset_zero_bytes=" << stats.reset_zero_bytes
                  << " guard_failures=" << stats.guard_failures;
        if (!arena.fallbackReason().empty()) {
          std::cout << " fallback_reason=" << arena.fallbackReason();
        }
        std::cout << "\n";
      };
      print_arena("prefill", *prefill_arena);
      if (verify_arena && verify_arena != prefill_arena.get()) print_arena("verify", *verify_arena);
      if (draft_resources) print_arena("draft", draft_resources->arena);
      if (storage.release_draft) storage.released_arena_bytes += release_draft_resources();
      resources.end(storage.prefix_bytes, storage.released_arena_bytes, storage.session_snapshot_bytes);
      if (stream_setting && !warmup) {
        std::cout << "[stream-end] index=" << phase_index << " run=" << run + 1
                  << " end_ms=" << dflash::resourceTimeMs() << " tokens=" << generated_tokens.size()
                  << " reason=" << (!generated_tokens.empty() && dflash::isEndToken(generated_tokens.back()) ? "eos" : "budget")
                  << " prefill_resident=" << bool(prefill_runtime->context())
                  << " draft_resident=" << workspace.draft.initialized() << std::endl;
      }
    }
    sustained::instance().finish();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[runtime] fatal: " << e.what() << "\n";
    usage(argv[0]);
    return 2;
  }
}
