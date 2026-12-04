import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from reference_smoke import load_target


PROMPTS = (
    "Summarize how ocean currents influence weather and the climate of coastal regions.",
    "Write a Python function that returns the first index of a value in a sorted list.",
    "A gardener planted 54 flowers in three rows. Two rows have the same number of flowers, while the third has six more. Show how to find each row's size.",
    "Compare mechanical, electrical, and chemical energy and provide an example of each.",
    "Suggest a quiet afternoon itinerary for visitors with limited mobility. Explain the transportation choices.",
    "说明如何将一份长文档整理成包含行动项、截止日期和负责人的会议纪要。",
    "Explain why bread dough rises and what happens if the dough gets too hot.",
    "Write a short dialogue in which two colleagues resolve a scheduling conflict without changing their deadline.",
)


@torch.inference_mode()
def calibrate(args):
    model, _ = load_target(args.target, args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    ranges = {}

    def observe(name, *tensors):
        observed = torch.stack([value.detach().abs().float().amax() for value in tensors])
        ranges[name] = torch.maximum(ranges[name], observed) if name in ranges else observed

    hooks = [layer.register_forward_hook(lambda _, inputs, output, name=name: observe(name, inputs[0], output))
             for name, layer in model.named_modules()
             if name.startswith("layers.") and isinstance(layer, torch.nn.Linear)]
    records = []
    try:
        for prompt in PROMPTS:
            text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
            input_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(args.device)
            cache = None
            tokens = input_ids
            generated = []
            for _ in range(8):
                result = model(input_ids=tokens, past_key_values=cache, use_cache=True)
                cache = result.past_key_values
                features = result.last_hidden_state[:, -1:]
                logits = torch.nn.functional.linear(features, model.embed_tokens.weight)
                observe("head", features, logits)
                tokens = logits.argmax(dim=-1)
                generated.append(tokens.item())
            records.append({"prompt": prompt, "input_ids": input_ids[0].tolist(), "generated_ids": generated})
    finally:
        for hook in hooks:
            hook.remove()

    args.output.mkdir(parents=True, exist_ok=True)
    values = {name: value.tolist() for name, value in sorted(ranges.items())}
    if not values or any(not torch.isfinite(value).all().item() for value in ranges.values()):
        raise ValueError("Calibration failed to produce finite activation ranges")
    (args.output / "ranges.json").write_text(json.dumps(values, indent=2) + "\n")
    (args.output / "calibration.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    print(f"Calibrated {len(values)} projections from {len(records)} prompts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    calibrate(parser.parse_args())
