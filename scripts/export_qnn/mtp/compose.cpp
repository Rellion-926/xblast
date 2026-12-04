#include <cstdio>
#include <cstdlib>
#include <deque>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "QnnModel.hpp"
#include "QnnOpDef.h"

using namespace qnn_wrapper_api;

namespace {

struct Weights {
  explicit Weights(const std::string& path) {
    const int file = open(path.c_str(), O_RDONLY);
    struct stat metadata {};
    if (file < 0 || fstat(file, &metadata)) std::abort();
    size = metadata.st_size;
    mapping = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, file, 0);
    close(file);
    if (mapping == MAP_FAILED) std::abort();
  }
  ~Weights() { munmap(mapping, size); }
  void* mapping;
  size_t size;
};

Qnn_Tensor_t tensor(const char* name, Qnn_TensorType_t type, std::vector<uint32_t>& shape,
                    Qnn_DataType_t dtype = QNN_DATATYPE_FLOAT_16) {
  Qnn_Tensor_t output = QNN_TENSOR_INIT;
  output.version = QNN_TENSOR_VERSION_1;
  output.v1.name = name;
  output.v1.type = type;
  output.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
  output.v1.dataType = dtype;
  output.v1.rank = shape.size();
  output.v1.dimensions = shape.data();
  output.v1.memType = QNN_TENSORMEMTYPE_RAW;
  return output;
}

std::vector<uint32_t> dimensions(std::istream& input) {
  unsigned rank;
  input >> rank;
  std::vector<uint32_t> shape(rank);
  for (auto& dimension : shape) input >> dimension;
  return shape;
}

ModelError_t compose(QnnModel& model, std::istream& stream, const Weights& weights) {
  ModelError_t error = MODEL_NO_ERROR;
  struct LpbqParameters {
    std::vector<Qnn_ScaleOffset_t> channels;
    Qnn_BlockwiseExpansion_t encoding = QNN_BLOCKWISE_EXPANSION_INIT;
  };
  std::deque<LpbqParameters> lpbq_params;
  std::string line;
  while (std::getline(stream, line)) {
    std::istringstream input(line);
    std::string kind, name;
    input >> kind >> name;
    if (kind == "input") {
      auto shape = dimensions(input);
      VALIDATE(model.addTensor(name.c_str(), tensor(name.c_str(), QNN_TENSOR_TYPE_APP_WRITE, shape)), error);
    } else if (kind == "weight" || kind == "lpbq") {
      auto shape = dimensions(input);
      size_t offset, bytes;
      input >> offset >> bytes;
      if (offset > weights.size || bytes > weights.size - offset) std::abort();
      auto descriptor = tensor(name.c_str(), QNN_TENSOR_TYPE_STATIC, shape);
      descriptor.v1.clientBuf = {static_cast<char*>(weights.mapping) + offset, static_cast<uint32_t>(bytes)};
      if (kind == "lpbq") {
        size_t channel_offset, block_offset, block_size;
        if (!(input >> channel_offset >> block_offset >> block_size) || shape.size() != 4 || !block_size ||
            shape[2] % block_size || channel_offset > weights.size || block_offset > weights.size ||
            shape[3] * sizeof(float) > weights.size - channel_offset ||
            size_t(shape[3]) * (shape[2] / block_size) > weights.size - block_offset) std::abort();
        lpbq_params.emplace_back();
        auto& params = lpbq_params.back();
        params.channels.resize(shape[3]);
        for (size_t channel = 0; channel < params.channels.size(); ++channel) {
          std::memcpy(&params.channels[channel].scale,
                      static_cast<char*>(weights.mapping) + channel_offset + channel * sizeof(float), sizeof(float));
          params.channels[channel].offset = 0;
        }
        params.encoding.axis = 3;
        params.encoding.scaleOffsets = params.channels.data();
        params.encoding.numBlocksPerAxis = shape[2] / block_size;
        params.encoding.blockScaleBitwidth = 4;
        params.encoding.blockScaleStorageType = QNN_BLOCKWISE_EXPANSION_BITWIDTH_SCALE_STORAGE_8;
        params.encoding.blocksScale8 = static_cast<uint8_t*>(weights.mapping) + block_offset;
        const auto buffer = descriptor.v1.clientBuf;
        descriptor.version = QNN_TENSOR_VERSION_2;
        descriptor.v2 = QNN_TENSOR_V2_INIT;
        descriptor.v2.name = name.c_str();
        descriptor.v2.type = QNN_TENSOR_TYPE_STATIC;
        descriptor.v2.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        descriptor.v2.dataType = QNN_DATATYPE_SFIXED_POINT_8;
        descriptor.v2.rank = shape.size();
        descriptor.v2.dimensions = shape.data();
        descriptor.v2.memType = QNN_TENSORMEMTYPE_RAW;
        descriptor.v2.clientBuf = buffer;
        descriptor.v2.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
        descriptor.v2.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION;
        descriptor.v2.quantizeParams.blockwiseExpansion = &params.encoding;
      }
      VALIDATE(model.addTensor(name.c_str(), descriptor), error);
    } else if (kind == "node" || kind == "qnode") {
      std::string operation;
      unsigned external, count;
      float scale = 0;
      if (kind == "qnode") input >> scale;
      input >> operation >> external;
      auto shape = dimensions(input);
      input >> count;
      std::vector<std::string> inputs(count);
      std::vector<const char*> names;
      for (auto& alias : inputs) {
        input >> alias;
        names.push_back(alias.c_str());
      }
      input >> count;
      std::vector<Qnn_Param_t> params(count, QNN_PARAM_INIT);
      std::vector<std::string> keys(count), identifiers(count);
      std::vector<std::vector<uint32_t>> shapes(count), values(count);
      for (unsigned index = 0; index < count; ++index) {
        auto& param = params[index];
        char type;
        input >> keys[index] >> type;
        param.name = keys[index].c_str();
        if (type == 'U' || type == 'I') {
          param.paramType = QNN_PARAMTYPE_TENSOR;
          shapes[index] = dimensions(input);
          size_t elements = 1;
          for (auto dimension : shapes[index]) elements *= dimension;
          values[index].resize(elements);
          for (auto& value : values[index]) {
            int64_t number;
            input >> number;
            value = static_cast<uint32_t>(number);
          }
          identifiers[index] = name + "_param_" + std::to_string(index);
          param.tensorParam = tensor(identifiers[index].c_str(), QNN_TENSOR_TYPE_STATIC, shapes[index],
                                     type == 'U' ? QNN_DATATYPE_UINT_32 : QNN_DATATYPE_INT_32);
          param.tensorParam.v1.clientBuf = {values[index].data(), static_cast<uint32_t>(elements * 4)};
        } else {
          param.paramType = QNN_PARAMTYPE_SCALAR;
          if (type == 'f') {
            param.scalarParam.dataType = QNN_DATATYPE_FLOAT_32;
            input >> param.scalarParam.floatValue;
          } else if (type == 'b') {
            unsigned value;
            input >> value;
            param.scalarParam.dataType = QNN_DATATYPE_BOOL_8;
            param.scalarParam.bool8Value = value;
          } else if (type == 'i') {
            param.scalarParam.dataType = QNN_DATATYPE_INT_32;
            input >> param.scalarParam.int32Value;
          } else {
            param.scalarParam.dataType = QNN_DATATYPE_UINT_32;
            input >> param.scalarParam.uint32Value;
          }
        }
      }
      if (!input) std::abort();
      auto output = tensor(name.c_str(), external ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE, shape);
      if (kind == "qnode") {
        output.v1.dataType = QNN_DATATYPE_UFIXED_POINT_16;
        output.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
        output.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
        output.v1.quantizeParams.scaleOffsetEncoding = {scale, -32768};
      }
      error = model.addNode(QNN_OPCONFIG_VERSION_1, name.c_str(), QNN_OP_PACKAGE_NAME_QTI_AISW,
                            operation.c_str(), params.data(), params.size(), names.data(), names.size(),
                            &output, 1);
      if (error != MODEL_NO_ERROR) {
        std::fprintf(stderr, "Failed node %s: %s (%d)\n", name.c_str(), operation.c_str(), error);
        return error;
      }
    } else {
      std::abort();
    }
  }
  return MODEL_NO_ERROR;
}

}  // namespace

extern "C" {

QNN_API ModelError_t QnnModel_composeGraphs(Qnn_BackendHandle_t backend, QNN_INTERFACE_VER_TYPE interface,
                                          Qnn_ContextHandle_t context, const GraphConfigInfo_t** configs,
                                          const uint32_t config_count, GraphInfoPtr_t** result,
                                          uint32_t* graph_count, bool debug, QnnLog_Callback_t, QnnLog_Level_t) {
  ModelError_t error = MODEL_NO_ERROR;
  static const std::string directory = std::getenv("XBLAST_MTP_GRAPH_DIR");
  static const Weights weights(directory + "/weights.bin");
  std::ifstream list(directory + "/graphs.txt");
  std::vector<std::string> names;
  std::string name;
  while (list >> name) names.push_back(name);
  if (names.empty()) std::abort();
  std::vector<QnnModel> models(names.size());
  for (size_t index = 0; index < names.size(); ++index) {
    const QnnGraph_Config_t** configuration = nullptr;
    VALIDATE(getQnnGraphConfigFromInfo(names[index].c_str(), configs, config_count, configuration), error);
    VALIDATE(models[index].initialize(backend, interface, context, names[index].c_str(), debug, true,
                                      configuration), error);
    std::ifstream stream(directory + "/" + names[index] + ".graph");
    if (!stream) std::abort();
    VALIDATE(compose(models[index], stream, weights), error);
  }
  VALIDATE(getGraphInfoFromModels(models.data(), models.size(), result), error);
  *graph_count = models.size();
  return MODEL_NO_ERROR;
}

QNN_API ModelError_t QnnModel_freeGraphsInfo(GraphInfoPtr_t** graphs, uint32_t count) {
  return qnn_wrapper_api::freeGraphsInfo(graphs, count);
}

}
