from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM

from encode import (
    DEFAULT_BYTES_PER_THREAD,
    DEFAULT_THREADS_PER_BLOCK,
    EncodedArtifact,
    encode_weights,
    save_artifact,
)


def load_model(model_name_or_path: str) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        # low_cpu_mem_usage=True,
        # device_map=None,
    )
    model.eval()
    return model


def collect_bf16_tensors(
    model: torch.nn.Module,
    only_linear: bool = True,
    include_lm_head: bool = True,
) -> Tuple[List[str], List[torch.Tensor]]:
    names: List[str] = []
    weights: List[torch.Tensor] = []

    if only_linear:
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                if name == "lm_head" and not include_lm_head:
                    continue
                w = module.weight.detach().cpu()
                if w.dtype == torch.bfloat16:
                    names.append(f"{name}.weight")
                    weights.append(w.contiguous())
    else:
        state = model.state_dict()
        for name, tensor in state.items():
            if isinstance(tensor, torch.Tensor) and tensor.dtype == torch.bfloat16:
                if not include_lm_head and name == "lm_head.weight":
                    continue
                names.append(name)
                weights.append(tensor.detach().cpu().contiguous())

    if not weights:
        raise ValueError("No BF16 tensors found to compress.")

    return names, weights


def maybe_filter_by_name(
    names: List[str],
    weights: List[torch.Tensor],
    keep_names: List[str] | None,
) -> Tuple[List[str], List[torch.Tensor]]:
    if not keep_names:
        return names, weights

    keep = set(keep_names)
    out_names: List[str] = []
    out_weights: List[torch.Tensor] = []

    for name, weight in zip(names, weights):
        if name in keep:
            out_names.append(name)
            out_weights.append(weight)

    if not out_weights:
        raise ValueError("None of the requested tensor names were found in the model.")

    return out_names, out_weights


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load a Hugging Face BF16 model and compress its weights using encode.py"
    )
    parser.add_argument(
        "--model",
        required=True,
        help="HF model name or local path",
    )
    parser.add_argument(
        "--output-prefix",
        required=True,
        help="Output prefix for compressed artifact (.pt + .json)",
    )
    parser.add_argument(
        "--tensor",
        action="append",
        default=None,
        help="Specific tensor name(s) to compress, e.g. model.layers.0.self_attn.q_proj.weight",
    )
    parser.add_argument(
        "--all-bf16",
        action="store_true",
        help="Compress all BF16 tensors from state_dict instead of only Linear weights",
    )
    parser.add_argument(
        "--exclude-lm-head",
        action="store_true",
        help="Skip lm_head.weight",
    )
    parser.add_argument(
        "--bytes-per-thread",
        type=int,
        default=DEFAULT_BYTES_PER_THREAD,
    )
    parser.add_argument(
        "--threads-per-block",
        type=int,
        default=DEFAULT_THREADS_PER_BLOCK,
    )
    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    model = load_model(args.model)

    names, weights = collect_bf16_tensors(
        model,
        only_linear=not args.all_bf16,
        include_lm_head=not args.exclude_lm_head,
    )
    names, weights = maybe_filter_by_name(names, weights, args.tensor)

    print(f"Selected {len(weights)} tensor(s)")
    total_params = sum(w.numel() for w in weights)
    print(f"Total values: {total_params}")

    artifact: EncodedArtifact = encode_weights(
        weights,
        names=names,
        bytes_per_thread=args.bytes_per_thread,
        threads_per_block=args.threads_per_block,
    )

    artifact_path, meta_path = save_artifact(artifact, args.output_prefix)

    summary = {
        "model": args.model,
        "num_tensors": artifact.meta["num_tensors"],
        "num_values": artifact.meta["num_values"],
        "compression_ratio_vs_bf16": artifact.meta["compression_ratio_vs_bf16"],
        "artifact_path": str(artifact_path),
        "meta_path": str(meta_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()