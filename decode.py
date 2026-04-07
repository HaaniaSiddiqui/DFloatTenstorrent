from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch


class HuffmanCodec:
    class _Node:
        __slots__ = ("symbol", "left", "right")

        def __init__(self, symbol=None, left=None, right=None):
            self.symbol = symbol
            self.left = left
            self.right = right

    def __init__(self, code_table: Dict[Any, Any]):
        self._eof = "<EOF>"
        self.root = HuffmanCodec._Node()
        for symbol, (bits, value) in code_table.items():
            curr = self.root
            for shift in range(bits - 1, -1, -1):
                bit = (value >> shift) & 1
                if bit == 0:
                    if curr.left is None:
                        curr.left = HuffmanCodec._Node()
                    curr = curr.left
                else:
                    if curr.right is None:
                        curr.right = HuffmanCodec._Node()
                    curr = curr.right
            curr.symbol = symbol

    def decode(self, data: bytes) -> List[int]:
        out: List[int] = []
        node = self.root
        for byte in data:
            for shift in range(7, -1, -1):
                bit = (byte >> shift) & 1
                node = node.right if bit else node.left
                if node is None:
                    raise ValueError("Invalid Huffman bitstream")
                if node.symbol is not None:
                    if node.symbol == self._eof:
                        return out
                    out.append(int(node.symbol))
                    node = self.root
        return out


def _codec_from_meta(meta: Dict[str, Any]) -> HuffmanCodec:
    code_table = {int(k): (int(v["bits"]), int(v["value"])) for k, v in meta["code_table"].items()}
    # Add an EOF code by rebuilding from the saved counter if present.
    if "counter" in meta:
        from encode import HuffmanCodec as EncoderHuffmanCodec  # local file import
        counter = {int(k): int(v) for k, v in meta["counter"].items()}
        codec = EncoderHuffmanCodec.from_frequencies(counter)
        return HuffmanCodec(codec.get_code_table())
    return HuffmanCodec(code_table)


def _decode_exponents(encoded_exponent: torch.Tensor, num_values: int, codec: HuffmanCodec) -> torch.Tensor:
    decoded = codec.decode(bytes(encoded_exponent.tolist()))
    if len(decoded) < num_values:
        raise ValueError(f"Decoded only {len(decoded)} exponents, expected {num_values}")
    return torch.tensor(decoded[:num_values], dtype=torch.uint8)


def decode_artifact(artifact_path: str | Path, meta_path: str | Path) -> Dict[str, torch.Tensor]:
    tensors = torch.load(str(artifact_path), map_location="cpu")
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))

    codec = _codec_from_meta(meta)
    num_values = int(meta["num_values"])
    exponent = _decode_exponents(tensors["encoded_exponent"], num_values, codec)
    sign_mantissa = tensors["sign_mantissa"].to(torch.uint8)

    sign_bit = (sign_mantissa & 0x80).to(torch.int16) << 8
    mantissa = (sign_mantissa & 0x7F).to(torch.int16)
    exp_bits = exponent.to(torch.int16) << 7
    bf16_bits = sign_bit | exp_bits | mantissa
    flat = bf16_bits.view(torch.bfloat16)

    names: List[str] = meta["tensor_names"]
    shapes: List[List[int]] = meta["tensor_shapes"]
    flat_sizes: List[int] = meta["flat_sizes"]

    outputs: Dict[str, torch.Tensor] = {}
    offset = 0
    for name, shape, flat_size in zip(names, shapes, flat_sizes):
        chunk = flat[offset: offset + flat_size]
        outputs[name] = chunk.reshape(shape).contiguous()
        offset += flat_size
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple CPU decoder for the simple DFloat11-style artifact.")
    parser.add_argument("--artifact", required=True, help="Path to encoded .pt")
    parser.add_argument("--meta", required=True, help="Path to metadata .json")
    parser.add_argument("--output", required=True, help="Path to decoded .pt")
    args = parser.parse_args()

    outputs = decode_artifact(args.artifact, args.meta)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(outputs, str(out_path))

    print(f"Wrote {out_path}")
    print(f"Decoded tensors: {list(outputs.keys())}")


if __name__ == "__main__":
    main()
