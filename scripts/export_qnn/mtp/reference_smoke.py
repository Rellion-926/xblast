import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, DynamicCache
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig


def load_target(root, device):
    config = Qwen3_5TextConfig(**json.loads((root / "config.json").read_text())["text_config"])
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = qwen.Qwen3_5TextModel(config)
    shard = next(root.glob("*.safetensors"))
    with safe_open(shard, framework="pt") as file:
        weights = {name: file.get_tensor("model.language_model." + name) for name in model.state_dict()}
    model.load_state_dict(weights, strict=True, assign=True)
    model.rotary_emb = qwen.Qwen3_5TextRotaryEmbedding(config=config)
    return model.to(device).eval(), shard


def load_draft(root, target, shard, device):
    config = Qwen3_5TextConfig(**json.loads((root / "config.json").read_text())["text_config"])
    config._attn_implementation = "eager"
    embedding_key = "model.language_model.embed_tokens.weight"
    draft = qwen.Qwen3_5TextModel(config)
    with safe_open(root / "mtp_layer_parameters.safetensors", framework="pt") as sidecar, \
         safe_open(shard, framework="pt") as official:
        checksums = {}
        for name in sidecar.keys():
            data = sidecar.get_tensor(name)
            official_data = official.get_tensor(name)
            if not torch.equal(data, official_data):
                raise RuntimeError(f"Sidecar mismatch: {name}")
            checksums[name] = hashlib.sha256(data.view(torch.uint8).numpy()).hexdigest()
        parameters = {
            name: sidecar.get_tensor("mtp." + name)
            for name in draft.state_dict() if name != "embed_tokens.weight"
        }
        parameters["embed_tokens.weight"] = sidecar.get_tensor(embedding_key)
        draft.load_state_dict(parameters, strict=True, assign=True)
        embedding_norm = qwen.Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        hidden_norm = qwen.Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        embedding_norm.weight = torch.nn.Parameter(sidecar.get_tensor("mtp.pre_fc_norm_embedding.weight"))
        hidden_norm.weight = torch.nn.Parameter(sidecar.get_tensor("mtp.pre_fc_norm_hidden.weight"))
        projection = sidecar.get_tensor("mtp.fc.weight")
    draft = draft.to(device).eval()
    draft.embed_tokens = target.embed_tokens
    return draft, embedding_norm.to(device), hidden_norm.to(device), projection.to(device), checksums


def top(model, hidden):
    return torch.nn.functional.linear(hidden, model.embed_tokens.weight).argmax(dim=-1)


@torch.inference_mode()
def reference(target, draft, embed_norm, hidden_norm, projection, prompt, steps):
    prefill = target(input_ids=prompt, use_cache=True)
    cache = prefill.past_key_values
    draft_cache = DynamicCache(config=draft.config)

    def advance_draft(tokens, previous_hidden, position):
        embedded = embed_norm(target.embed_tokens(tokens))
        fused = torch.nn.functional.linear(torch.cat((embedded, hidden_norm(previous_hidden)), dim=-1),
                                           projection)
        return draft(inputs_embeds=fused, use_cache=True, past_key_values=draft_cache,
                     position_ids=position).last_hidden_state

    length = prompt.shape[1]
    if length > 1:
        advance_draft(prompt[:, 1:], prefill.last_hidden_state[:, :-1],
                      torch.arange(1, length, device=prompt.device)[None])
    current = top(target, prefill.last_hidden_state[:, -1:])
    hidden = prefill.last_hidden_state[:, -1:]
    generated = [int(current.item())]
    trajectory = []
    while len(generated) < steps:
        position = torch.tensor([[length]], device=prompt.device)
        proposed = top(target, advance_draft(current, hidden, position))
        inputs = torch.cat((current, proposed), dim=1)
        block = target(input_ids=inputs, past_key_values=copy.deepcopy(cache), use_cache=True)
        candidate_matches = int(top(target, block.last_hidden_state[:, :1]).item()) == int(proposed.item())
        accept = candidate_matches and len(generated) + 1 < steps
        if accept:
            advance_draft(proposed, block.last_hidden_state[:, :1], position + 1)
            cache = block.past_key_values
            hidden = block.last_hidden_state[:, 1:]
            generated.append(int(proposed.item()))
            length += 2
        else:
            serial = target(input_ids=current, past_key_values=cache, use_cache=True)
            hidden = serial.last_hidden_state
            length += 1
        current = top(target, hidden)
        generated.append(int(current.item()))
        trajectory.append({"proposed": int(proposed.item()), "accepted": accept})
    baseline = [int(top(target, prefill.last_hidden_state[:, -1:]).item())]
    independent = target(input_ids=prompt, use_cache=True).past_key_values
    while len(baseline) < steps:
        next_input = torch.tensor([[baseline[-1]]], device=prompt.device)
        out = target(input_ids=next_input, past_key_values=independent, use_cache=True)
        baseline.append(int(top(target, out.last_hidden_state).item()))
    return {"speculative": generated, "target_only": baseline, "exact": generated == baseline,
            "accepted": sum(row["accepted"] for row in trajectory), "rounds": trajectory}


@torch.inference_mode()
def capture(target, prompt, destination):
    prefill = target(input_ids=prompt, use_cache=True)
    current = top(target, prefill.last_hidden_state[:, -1:])
    captured = {}
    original = qwen.torch_recurrent_gated_delta_rule
    token_index = 0
    first_layer = next(layer for layer in target.layers if layer.block_type == "linear_attention")

    def record(query, key, value, g, beta, initial_state=None, **options):
        def save(name, tensor):
            captured[name] = tensor.detach().float().cpu().numpy()

        query = qwen.l2norm(query.float(), dim=-1) / math.sqrt(query.shape[-1])
        key = qwen.l2norm(key.float(), dim=-1)
        if token_index == 0:
            save("state_in", initial_state)
        save(f"query{token_index}", query.transpose(1, 2))
        save(f"key{token_index}", key.permute(0, 2, 3, 1))
        save(f"value{token_index}", value.transpose(1, 2))
        save(f"decay{token_index}", g.transpose(1, 2).exp().unsqueeze(-1))
        save(f"beta{token_index}", beta.transpose(1, 2).unsqueeze(-1))

    def forward(*arguments, **options):
        with patch.object(qwen, "torch_recurrent_gated_delta_rule", patched):
            return model_forward(*arguments, **options)

    def patched(*arguments, **options):
        record(*arguments, **options)
        return original(*arguments, **options)

    model_forward = first_layer.linear_attn.forward
    with patch.object(first_layer.linear_attn, "forward", forward):
        for token_index in range(2):
            output = target(input_ids=current, past_key_values=prefill.past_key_values, use_cache=True)
            current = top(target, output.last_hidden_state)
    if len(captured) != 11:
        raise RuntimeError("Failed to capture both recurrent steps")
    np.savez(destination, **captured)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    options = parser.parse_args()
    torch.set_num_threads(4)
    target, shard = load_target(options.target, options.device)
    draft, embedding_norm, hidden_norm, projection, checksums = load_draft(
        options.draft, target, shard, options.device)
    tokenizer = AutoTokenizer.from_pretrained(options.target, local_files_only=True)
    if tokenizer.chat_template is None:
        tokenizer.chat_template = (options.draft / "chat_template.jinja").read_text()
    prompts = ["What is the capital of France? Give a short answer.",
               "If a train travels 90 kilometers in 2 hours, what is its average speed?"]
    results = []
    for text in prompts:
        prepared = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                                  tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        ids = tokenizer(prepared, return_tensors="pt").input_ids.to(options.device)
        output = reference(target, draft, embedding_norm, hidden_norm, projection, ids, 16)
        output.update(prompt=text, text=tokenizer.decode(output["speculative"], skip_special_tokens=True))
        results.append(output)
        print(text, output["exact"], output["accepted"], len(output["rounds"]), flush=True)
    capture(target, ids, options.out / "real-gdn-inputs.npz")
    (options.out / "reference-smoke.json").write_text(json.dumps(
        {"weight_sha256": checksums, "requests": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
