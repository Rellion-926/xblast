import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from safetensors import safe_open


VOCAB = 248320
GDN_HEADS = 16
GDN_DIM = 128
KV_HEADS = 2
HEAD_DIM = 256
CONV_CHANNELS = 6144


class Checkpoint:
    def __init__(self, directory, stack):
        index = directory / "model.safetensors.index.json"
        weights = json.loads(index.read_text())["weight_map"] if index.is_file() else None
        shards = set(weights.values()) if weights is not None else {p.name for p in directory.glob("*.safetensors")}
        if not shards or (weights is None and len(shards) != 1):
            raise ValueError(f"Expected an indexed or single-file checkpoint in {directory}")
        self.weights = weights
        self.files = {name: stack.enter_context(safe_open(directory / name, framework="pt")) for name in shards}

    def get_tensor(self, name):
        file = next(iter(self.files.values())) if self.weights is None else self.files[self.weights[name]]
        return file.get_tensor(name)


class Graph:
    def __init__(self, path, name, ranges=None):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self.weights = (path / "weights.bin").open("wb")
        self.name = name
        self.lines = []
        self.shapes = {}
        self.ranges = ranges

    @staticmethod
    def shape(shape):
        return " ".join(map(str, (len(shape), *shape)))

    def input(self, name, shape):
        self.shapes[name] = tuple(shape)
        self.lines.append(f"input {name} {self.shape(shape)}")
        return name

    def weight(self, name, value):
        if name not in self.shapes:
            data = np.ascontiguousarray(value, dtype="<f2")
            offset = self.weights.tell()
            self.weights.write(data)
            self.shapes[name] = data.shape
            self.lines.append(f"weight {name} {self.shape(data.shape)} {offset} {data.nbytes}")
        return name

    def scalar(self, value):
        return self.weight(f"scalar{len(self.lines)}", [value])

    def node(self, op, inputs, shape, *, output=None, parameters=(), scale=None):
        name = output or f"temp{len(self.lines)}"
        params = " ".join(parameters)
        descriptor = f"qnode {name} {scale:.12g}" if scale is not None else f"node {name}"
        self.lines.append(f"{descriptor} {op} {int(output is not None)} {self.shape(shape)} "
                          f"{len(inputs)} {' '.join(inputs)} {len(parameters)} {params}")
        self.shapes[name] = tuple(shape)
        return name

    def reshape(self, name, shape, output=None):
        assert math.prod(self.shapes[name]) == math.prod(shape)
        return self.node("Reshape", [name], shape, output=output)

    def unary(self, op, name):
        return self.node(op, [name], self.shapes[name])

    def binary(self, op, left, right, output=None):
        shape = np.broadcast_shapes(self.shapes[left], self.shapes[right])
        return self.node("ElementWise" + op, [left, right], shape, output=output)

    def slice(self, name, axis, start, end):
        shape = list(self.shapes[name])
        ranges = [(0, length, 1) for length in shape]
        ranges[axis] = (start, end, 1)
        shape[axis] = end - start
        param = "ranges I 2 " + f"{len(shape)} 3 " + " ".join(str(x) for row in ranges for x in row)
        return self.node("StridedSlice", [name], shape, parameters=(param,))

    def transpose(self, name, permutation):
        shape = [self.shapes[name][i] for i in permutation]
        param = "perm U " + self.shape((len(permutation),)) + " " + " ".join(map(str, permutation))
        return self.node("Transpose", [name], shape, parameters=(param,))

    def concat(self, names, axis, output=None):
        shape = list(self.shapes[names[0]])
        shape[axis] = sum(self.shapes[name][axis] for name in names)
        return self.node("Concat", names, shape, output=output, parameters=(f"axis u {axis}",))

    def matmul(self, left, right, transpose_left=False, transpose_right=False, output=None):
        lhs, rhs = self.shapes[left], self.shapes[right]
        assert lhs[-2 if transpose_left else -1] == rhs[-1 if transpose_right else -2]
        shape = (*np.broadcast_shapes(lhs[:-2], rhs[:-2]),
                 lhs[-1 if transpose_left else -2], rhs[-2 if transpose_right else -1])
        return self.node("MatMul", [left, right], shape, output=output,
                         parameters=(f"transpose_in0 b {int(transpose_left)}",
                                     f"transpose_in1 b {int(transpose_right)}"))

    def norm(self, name, weight, eps=1e-6, output=None):
        shape = self.shapes[name]
        scaled = self.binary("Multiply", name, self.scalar(1 / math.sqrt(shape[-1])))
        squares = self.binary("Multiply", scaled, scaled)
        mean = self.node("ReduceSum", [squares], (*shape[:-1], 1),
                         parameters=(f"axes U 1 1 {len(shape) - 1}", "keep_dims b 1"))
        inverse = self.unary("ElementWiseRsqrt", self.binary("Add", mean, self.scalar(eps)))
        return self.binary("Multiply", self.binary("Multiply", name, inverse), weight, output)

    def linear(self, tensor, weight, output=None):
        source = self.shapes[tensor]
        rows = math.prod(source[:-1])
        columns = self.shapes[weight][0]
        flattened = self.reshape(tensor, (rows, source[-1]))
        value = self.node("FullyConnected", [flattened, weight], (rows, columns),
                          parameters=("keep_dims b 0",))
        return self.reshape(value, (*source[:-1], columns), output)

    def int4_linear(self, tensor, name, matrix, calibration, output=None):
        rows, columns = matrix.shape
        block_size = 16
        if columns % block_size or rows % 2:
            raise ValueError(f"Invalid LPBQ matrix shape for {name}: {matrix.shape}")
        blocks = matrix.reshape(rows, columns // block_size, block_size)
        scales = np.maximum(np.max(np.abs(blocks), axis=2) / 7, 1e-9)
        channel = np.max(scales, axis=1) / 16
        levels = np.clip(np.rint(scales / channel[:, None]), 1, 16).astype(np.uint8)
        codes = np.clip(np.rint(blocks / scales[..., None]), -7, 7).astype(np.int8)
        hwio = np.ascontiguousarray(codes.reshape(rows, columns).T.astype(np.uint8) & 15)
        data = (hwio, channel.astype("<f4"), levels)
        offsets = []
        for array in data:
            offsets.append(self.weights.tell())
            self.weights.write(array.tobytes())
        shape = (1, 1, columns, rows)
        self.shapes[name] = shape
        self.lines.append(f"lpbq {name} {self.shape(shape)} {offsets[0]} {hwio.nbytes} "
                          f"{offsets[1]} {offsets[2]} {block_size}")
        input_range, output_range = self.ranges[calibration]
        source = self.shapes[tensor]
        quant = self.node("Quantize", [tensor], source, scale=max(input_range * 1.35 / 32767, 1e-8))
        result_shape = (*source[:-1], rows)
        conv = self.node("Conv2d", [quant, name], result_shape,
                         parameters=("stride U 1 2 1 1", "pad_amount U 2 2 2 0 0 0 0",
                                     "dilation U 1 2 1 1", "group u 1"),
                         scale=max(output_range * 1.35 / 32767, 1e-8))
        return self.node("Dequantize", [conv], result_shape, output=output)

    def finish(self):
        self.weights.close()
        (self.path / f"{self.name}.graph").write_text("\n".join(self.lines) + "\n")
        (self.path / "graphs.txt").write_text(self.name + "\n")


class Qwen:
    def __init__(self, graph, checkpoint, prefix):
        self.g = graph
        self.checkpoint = checkpoint
        self.prefix = prefix

    def array(self, name):
        return self.checkpoint.get_tensor(self.prefix + name).float().numpy()

    def weight(self, name, transform=lambda value: value):
        key = name.replace(".", "_")
        if key not in self.g.shapes:
            self.g.weight(key, transform(self.array(name)))
        return key

    def linear(self, name, tensor, output=None):
        if self.g.ranges is not None:
            return self.g.int4_linear(tensor, name.replace(".", "_") + "_weight",
                                      self.array(name + ".weight"), name, output)
        return self.g.linear(tensor, self.weight(name + ".weight"), output)

    def norm(self, name, tensor, output=None):
        return self.g.norm(tensor, self.weight(name + ".weight", lambda value: 1 + value), output=output)

    def sigmoid(self, tensor):
        return self.g.node("ElementWiseNeuron", [tensor], self.g.shapes[tensor],
                           parameters=("operation u 6",))

    def silu(self, tensor):
        return self.g.binary("Multiply", tensor, self.sigmoid(tensor))

    def mlp(self, prefix, tensor):
        gate = self.silu(self.linear(prefix + ".gate_proj", tensor))
        product = self.g.binary("Multiply", gate, self.linear(prefix + ".up_proj", tensor))
        return self.linear(prefix + ".down_proj", product)

    def recurrence(self, prefix, tensor, width, layer, taps):
        graph = self.g
        convolution = graph.input(f"conv_in{layer}", (1, 1, 3, CONV_CHANNELS))
        state = graph.input(f"state_in{layer}", (1, GDN_HEADS, GDN_DIM, GDN_DIM))
        qkv = self.linear(prefix + ".in_proj_qkv", tensor)
        gate = self.linear(prefix + ".in_proj_z", tensor)
        beta = self.sigmoid(self.linear(prefix + ".in_proj_b", tensor))
        bias = self.weight(prefix + ".dt_bias")
        decay = graph.binary("Add", self.linear(prefix + ".in_proj_a", tensor), bias)
        decay = graph.node("ElementWiseNeuron", [decay], graph.shapes[decay],
                           parameters=("operation u 7", "beta f 1", "threshold f 20"))
        decay = graph.unary("ElementWiseExp", graph.binary(
            "Multiply", decay, self.weight(prefix + ".A_log", lambda weights: -np.exp(weights))))
        combined = graph.concat([convolution, qkv], 2)
        channels = GDN_HEADS * GDN_DIM
        rms_scale = graph.weight("gdn_l2_scale", np.full(GDN_DIM, 1 / math.sqrt(GDN_DIM)))
        query_scale = graph.weight("gdn_query_scale", np.full(GDN_DIM, 1 / GDN_DIM))
        outputs = []
        for row in range(width):
            state_name = f"state_out{layer}_{row}" if row in taps else None
            if row in taps:
                graph.reshape(graph.slice(combined, 2, row + 1, row + 4),
                              (1, 1, 3, CONV_CHANNELS), f"conv_out{layer}_{row}")
            products = []
            for index in range(4):
                weight = graph.weight(prefix.replace(".", "_") + f"_tap{index}",
                                      self.array(prefix + ".conv1d.weight")[:, 0, index])
                sliced = graph.slice(combined, 2, row + index, row + index + 1)
                products.append(graph.binary("Multiply", sliced, weight))
            mixed = products[0]
            for product in products[1:]:
                mixed = graph.binary("Add", mixed, product)
            mixed = self.silu(mixed)
            query, key, value = [graph.reshape(graph.slice(mixed, 3, start, start + channels),
                                               (1, GDN_HEADS, 1, GDN_DIM))
                                 for start in (0, channels, channels * 2)]
            query = graph.norm(query, query_scale, eps=1e-6 / GDN_DIM)
            key = graph.norm(key, rms_scale, eps=1e-6 / GDN_DIM)
            decay_row, beta_row = [
                graph.reshape(graph.slice(name, 2, row, row + 1), (1, GDN_HEADS, 1, 1))
                for name in (decay, beta)]
            decayed = graph.binary("Multiply", state, decay_row)
            memory = graph.matmul(key, decayed)
            delta = graph.binary("Multiply", graph.binary("Subtract", value, memory), beta_row)
            state = graph.binary("Add", decayed, graph.matmul(key, delta, transpose_left=True), state_name)
            output = graph.matmul(query, state)
            output = graph.norm(output, self.weight(prefix + ".norm.weight"))
            output = graph.reshape(output, (1, 1, 1, channels))
            outputs.append(graph.binary("Multiply", output, self.silu(graph.slice(gate, 2, row, row + 1))))
        merged = graph.concat(outputs, 2) if width > 1 else outputs[0]
        return self.linear(prefix + ".out_proj", merged)

    def rope(self, tensor, cosine, sine):
        graph = self.g
        rotary = graph.slice(tensor, 3, 0, 64)
        first = graph.slice(rotary, 3, 0, 32)
        last = graph.slice(rotary, 3, 32, 64)
        rotated = graph.concat([graph.unary("ElementWiseNeg", last), first], 3)
        rotated = graph.binary("Add", graph.binary("Multiply", rotary, cosine),
                               graph.binary("Multiply", rotated, sine))
        return graph.concat([rotated, graph.slice(tensor, 3, 64, HEAD_DIM)], 3)

    def attention(self, prefix, tensor, width, layer, past, cosine, sine, mask):
        graph = self.g
        qgate = graph.reshape(self.linear(prefix + ".q_proj", tensor), (1, width, 8, 512))
        query = graph.transpose(self.norm(prefix + ".q_norm", graph.slice(qgate, 3, 0, 256)), (0, 2, 1, 3))
        gate = graph.reshape(graph.slice(qgate, 3, 256, 512), (1, 1, width, 2048))
        key, value = self.attention_kv(prefix, tensor, width, layer, cosine, sine)
        key_past = graph.input(f"key_in{layer}", (1, KV_HEADS, past, HEAD_DIM))
        value_past = graph.input(f"value_in{layer}", (1, KV_HEADS, past, HEAD_DIM))
        keys = graph.concat([key_past, key], 2)
        values = graph.concat([value_past, value], 2)
        query = graph.binary("Multiply", self.rope(query, cosine, sine), graph.scalar(1 / math.sqrt(HEAD_DIM)))
        groups = []
        for group in range(KV_HEADS):
            q_group = graph.slice(query, 1, 4 * group, 4 * (group + 1))
            k_group = graph.slice(keys, 1, group, group + 1)
            v_group = graph.slice(values, 1, group, group + 1)
            scores = graph.binary("Add", graph.matmul(q_group, k_group, transpose_right=True), mask)
            probabilities = graph.node("Softmax", [scores], graph.shapes[scores], parameters=("axis u 3",))
            groups.append(graph.matmul(probabilities, v_group))
        context = graph.transpose(graph.concat(groups, 1), (0, 2, 1, 3))
        context = graph.reshape(context, (1, 1, width, 2048))
        return self.linear(prefix + ".o_proj", graph.binary("Multiply", context, self.sigmoid(gate)))

    def attention_kv(self, prefix, tensor, width, layer, cosine, sine):
        graph = self.g
        key, value = [graph.reshape(self.linear(prefix + f".{kind}_proj", tensor),
                                    (1, width, KV_HEADS, HEAD_DIM)) for kind in ("k", "v")]
        key = graph.transpose(self.norm(prefix + ".k_norm", key), (0, 2, 1, 3))
        key = self.rope(key, cosine, sine)
        value = graph.transpose(value, (0, 2, 1, 3))
        return (graph.reshape(key, (1, KV_HEADS, width, HEAD_DIM), f"key_out{layer}"),
                graph.reshape(value, (1, KV_HEADS, width, HEAD_DIM), f"value_out{layer}"))

    def layer(self, tensor, index, width, past, rope, linear, taps):
        graph = self.g
        layer = f"layers.{index}"
        normalized = self.norm(layer + ".input_layernorm", tensor)
        if linear:
            mixed = self.recurrence(layer + ".linear_attn", normalized, width, index, taps)
        else:
            mixed = self.attention(layer + ".self_attn", normalized, width, index, past, *rope)
        tensor = graph.binary("Add", tensor, mixed)
        feed_forward = self.mlp(layer + ".mlp", self.norm(layer + ".post_attention_layernorm", tensor))
        return graph.binary("Add", tensor, feed_forward)


def export(args):
    target = args.target
    config = json.loads((target / "config.json").read_text())
    text = config.get("text_config", config)
    hidden = text["hidden_size"]
    expected = {
        "vocab_size": VOCAB, "num_hidden_layers": 24, "num_attention_heads": 8,
        "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "linear_num_key_heads": GDN_HEADS,
        "linear_num_value_heads": GDN_HEADS, "linear_key_head_dim": GDN_DIM,
        "linear_value_head_dim": GDN_DIM, "linear_conv_kernel_dim": 4,
    }
    for field, value in expected.items():
        if text.get(field) != value:
            raise ValueError(f"Unsupported {field}: expected {value}, got {text.get(field)}")
    ranges = json.loads(args.int4_ranges.read_text()) if args.int4_ranges else None
    for part in args.parts:
        draft = part in ("draft", "catchup")
        width = 16 if part == "catchup" else 1 if draft or part == "head" else args.width
        path = args.output / part
        graph = Graph(path, "mtp_" + part, ranges if part in ("layer", "target", "head") else None)
        with ExitStack() as stack:
            file = (stack.enter_context(safe_open(args.draft / "mtp_layer_parameters.safetensors", framework="pt"))
                    if draft and args.draft else Checkpoint(target, stack))
            qwen = Qwen(graph, file, "mtp." if draft else "model.language_model.")
            shape = (1, 1, width, hidden)
            if part == "head":
                feature = graph.input("embedding", shape)
                embedding = file.get_tensor("model.language_model.embed_tokens.weight").half()
                for index, matrix in enumerate(embedding.split(31040)):
                    if graph.ranges is not None:
                        graph.int4_linear(feature, f"head_weight{index}", matrix.float().numpy(),
                                          "head", output=f"logits{index}")
                    else:
                        weight = graph.weight(f"head_weight{index}", matrix.numpy())
                        graph.linear(feature, weight, output=f"logits{index}")
                embedding.numpy().tofile(args.output / "embedding.fp16")
            else:
                tensor = graph.input("embedding", shape)
                if draft:
                    feature = graph.input("feature", shape)
                    token = qwen.norm("pre_fc_norm_embedding", tensor)
                    feature = qwen.norm("pre_fc_norm_hidden", feature)
                    tensor = qwen.linear("fc", graph.concat([token, feature], 3))
                if part == "catchup":
                    cosine = graph.input("cosine", (1, 1, width, 64))
                    sine = graph.input("sine", (1, 1, width, 64))
                    tensor = qwen.norm("layers.0.input_layernorm", tensor)
                    qwen.attention_kv("layers.0.self_attn", tensor, width, 0, cosine, sine)
                    graph.finish()
                    continue
                has_attention = draft or (part == "target" and args.layers >= 4)
                rope = tuple(graph.input(name, dimensions) for name, dimensions in (
                    ("cosine", (1, 1, width, 64)), ("sine", (1, 1, width, 64)),
                    ("mask", (1, 1, width, args.past + width)))) if has_attention else ()
                for index in range(1 if draft or part == "layer" else args.layers):
                    taps = (width - 1,) if width == 32 else range(width)
                    tensor = qwen.layer(tensor, index, width, args.past, rope,
                                        not draft and index % 4 != 3, taps)
                if part == "layer":
                    graph.reshape(tensor, shape, "hidden")
                else:
                    qwen.norm("norm", tensor, "hidden")
        graph.finish()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--draft", type=Path, help="Use a separate MTP checkpoint instead of the target's MTP weights")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--parts", nargs="+", choices=("layer", "target", "draft", "head", "catchup"), required=True)
    parser.add_argument("--width", type=int, choices=(1, 2, 3, 4, 32), default=2)
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--past", type=int, default=128)
    parser.add_argument("--int4-ranges", type=Path, help="LPBQ Target/Head projection calibration ranges")
    export(parser.parse_args())


if __name__ == "__main__":
    main()
