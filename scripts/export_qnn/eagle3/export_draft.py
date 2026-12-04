import argparse
import math
from pathlib import Path

import numpy as np
import onnx
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


class EagleStep(nn.Module):
    def __init__(self, weights, capacity):
        super().__init__()
        self.capacity = capacity
        self.hidden = weights["fc.weight"].shape[0]
        self.head_dim = 128
        prefix = next(key.removesuffix("self_attn.q_proj.weight") for key in weights
                      if key.endswith("self_attn.q_proj.weight"))
        self.heads = weights[prefix + "self_attn.q_proj.weight"].shape[0] // self.head_dim
        self.kv_heads = weights[prefix + "self_attn.k_proj.weight"].shape[0] // self.head_dim
        self.register_buffer("fc", weights["fc.weight"].float())
        self.register_buffer("lm_head", weights["lm_head.weight"].float())
        self.register_buffer("output_norm", weights["norm.weight"].float())
        for name, field in (
            ("embedding_norm", "input_layernorm"), ("hidden_norm", "hidden_norm"),
            ("ffn_norm", "post_attention_layernorm"), ("query", "self_attn.q_proj"),
            ("key", "self_attn.k_proj"), ("value", "self_attn.v_proj"),
            ("output", "self_attn.o_proj"), ("gate", "mlp.gate_proj"),
            ("up", "mlp.up_proj"), ("down", "mlp.down_proj"),
        ):
            self.register_buffer(name, weights[prefix + field + ".weight"].float())

    @staticmethod
    def norm(tensor, scale):
        return tensor * torch.rsqrt((tensor * tensor).mean(dim=-1, keepdim=True) + 1e-6) * scale

    @staticmethod
    def rotate(tensor, sine, cosine):
        first, second = tensor.chunk(2, dim=-1)
        return tensor * cosine + torch.cat((-second, first), dim=-1) * sine

    def join(self, embedding, hidden):
        return torch.cat((self.norm(embedding, self.embedding_norm),
                          self.norm(hidden, self.hidden_norm)), dim=-1)

    def project_kv(self, joined, sine, cosine):
        key = F.linear(joined, self.key).reshape(-1, self.kv_heads, self.head_dim).transpose(0, 1)
        value = F.linear(joined, self.value).reshape(-1, self.kv_heads, self.head_dim).transpose(0, 1)
        return self.rotate(key, sine, cosine), value

    def forward(self, embedding, feature, previous, past_key, past_value, mask, sine, cosine):
        hidden = F.linear(feature, self.fc) + previous
        joined = self.join(embedding, hidden)
        query = self.rotate(F.linear(joined, self.query).reshape(self.heads, 1, self.head_dim), sine, cosine)
        key, value = self.project_kv(joined, sine, cosine)
        key_history = torch.cat((past_key, key), dim=1)
        value_history = torch.cat((past_value, value), dim=1)
        query = query.reshape(self.kv_heads, self.heads // self.kv_heads, self.head_dim)
        scores = torch.matmul(query, key_history.transpose(-1, -2)) / math.sqrt(self.head_dim)
        probability = torch.softmax(scores + mask, dim=-1)
        attention = torch.matmul(probability, value_history).reshape(1, -1)
        residual = hidden + F.linear(attention, self.output)
        normalized = self.norm(residual, self.ffn_norm)
        next_hidden = residual + F.linear(F.silu(F.linear(normalized, self.gate)) *
                                          F.linear(normalized, self.up), self.down)
        logits = F.linear(self.norm(next_hidden, self.output_norm), self.lm_head)
        return logits, next_hidden, key, value


class EagleCatchup(nn.Module):
    def __init__(self, step):
        super().__init__()
        self.step = step

    def forward(self, embedding, feature, sine, cosine):
        hidden = F.linear(feature, self.step.fc)
        return self.step.project_kv(self.step.join(embedding, hidden), sine, cosine)


def export_model(checkpoint, destination, capacity, catchup_width=0):
    if checkpoint.suffix == ".safetensors":
        weights = load_file(str(checkpoint))
    else:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = EagleStep(weights, capacity).eval()
    hidden = model.hidden
    if catchup_width:
        inputs = (
            torch.randn(catchup_width, hidden), torch.randn(catchup_width, 3 * hidden),
            torch.randn(catchup_width, model.head_dim), torch.randn(catchup_width, model.head_dim),
        )
        catchup = EagleCatchup(model).eval()
        with torch.inference_mode():
            batch = catchup(*inputs)
            for row in range(catchup_width):
                embedding, feature, sine, cosine = (tensor[row] for tensor in inputs)
                step = model(embedding[None], feature[None], torch.zeros(1, hidden),
                             torch.zeros(model.kv_heads, capacity, model.head_dim),
                             torch.zeros(model.kv_heads, capacity, model.head_dim),
                             torch.zeros(capacity + 1), sine, cosine)
                for actual, expected in zip(batch, step[2:]):
                    torch.testing.assert_close(actual[:, row:row + 1], expected, atol=1e-4, rtol=1e-4)
            torch.onnx.export(catchup, inputs, str(destination),
                              input_names=("embedding", "feature", "sine", "cosine"),
                              output_names=("present_key", "present_value"),
                              opset_version=17, dynamo=False)
        onnx.checker.check_model(str(destination))
        return
    inputs = (
        torch.randn(1, hidden), torch.randn(1, 3 * hidden), torch.zeros(1, hidden),
        torch.zeros(model.kv_heads, capacity, model.head_dim),
        torch.zeros(model.kv_heads, capacity, model.head_dim),
        torch.cat((torch.full((capacity,), -1e4), torch.zeros(1))),
        torch.zeros(model.head_dim), torch.ones(model.head_dim),
    )
    input_names = ("embedding", "feature", "previous", "past_key", "past_value", "mask", "sine", "cosine")
    output_names = ("draft_logits", "next_hidden", "present_key", "present_value")
    with torch.inference_mode():
        reference = model(*inputs)
        torch.onnx.export(model, inputs, str(destination), input_names=input_names, output_names=output_names,
                          opset_version=17, dynamo=False)
    onnx.checker.check_model(str(destination))
    mapping = (torch.arange(weights["d2t"].numel()) + weights["d2t"]).numpy().astype("<i4")
    if len(set(mapping)) != len(mapping) or mapping.min() < 0 or mapping.max() >= weights["t2d"].numel():
        raise ValueError("Invalid Eagle draft-to-target vocabulary mapping")
    if not np.array_equal(np.sort(mapping), weights["t2d"].nonzero().flatten().numpy()):
        raise ValueError("Draft-to-target and target-to-draft vocabulary tables disagree")
    mapping.tofile(destination.with_name("vocab.i32"))
    np.savez(destination.with_name("draft-reference.npz"),
             **{name: data.numpy() for name, data in zip(input_names + output_names, inputs + reference)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--capacity", type=int, default=256)
    parser.add_argument("--catchup-width", type=int, choices=(4, 8, 16, 32), default=0)
    arguments = parser.parse_args()
    torch.manual_seed(0)
    export_model(arguments.checkpoint, arguments.destination, arguments.capacity, arguments.catchup_width)
