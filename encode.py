from __future__ import annotations


import argparse
import heapq
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


import numpy as np
import torch


try:
    from safetensors.torch import load_file as load_safetensors_file
except Exception:
    load_safetensors_file = None




DEFAULT_BYTES_PER_THREAD = 8
DEFAULT_THREADS_PER_BLOCK = 512




class HuffmanCodec:
    """Small self-contained Huffman codec compatible with this script."""


    class _Node:
        __slots__ = ("freq", "symbol", "left", "right")


        def __init__(self, freq: int, symbol: Optional[int] = None, left=None, right=None):
            self.freq = freq
            self.symbol = symbol
            self.left = left
            self.right = right


    def __init__(self, counter: Dict[int, int]):
        if not counter:
            raise ValueError("counter cannot be empty")
        self._eof = "<EOF>"
        eof_counter = dict(counter)
        eof_counter[self._eof] = 1
        self._counter = eof_counter
        self._table, self._decode_root = self._build(eof_counter)


    @classmethod
    def from_frequencies(cls, counter: Dict[int, int]) -> "HuffmanCodec":
        return cls(counter)


    def get_code_table(self) -> Dict[Any, Tuple[int, int]]:
        return dict(self._table)


    def decode(self, data: bytes) -> List[int]:
        out: List[int] = []
        node = self._decode_root
        for byte in data:
            for shift in range(7, -1, -1):
                bit = (byte >> shift) & 1
                node = node.right if bit else node.left
                if node.symbol is not None:
                    if node.symbol == self._eof:
                        return out
                    out.append(int(node.symbol))
                    node = self._decode_root
        return out


    def _build(self, counter: Dict[Any, int]):
        heap = []
        uid = 0
        for symbol, freq in counter.items():
            heap.append((int(freq), uid, HuffmanCodec._Node(int(freq), symbol=symbol)))
            uid += 1
        heapq.heapify(heap)


        if len(heap) == 1:
            _, _, only = heap[0]
            root = HuffmanCodec._Node(only.freq, left=only, right=None)
        else:
            while len(heap) > 1:
                f1, _, n1 = heapq.heappop(heap)
                f2, _, n2 = heapq.heappop(heap)
                parent = HuffmanCodec._Node(f1 + f2, left=n1, right=n2)
                heapq.heappush(heap, (parent.freq, uid, parent))
                uid += 1
            root = heap[0][2]


        table: Dict[Any, Tuple[int, int]] = {}


        def walk(node, bits: int, value: int) -> None:
            if node is None:
                return
            if node.symbol is not None:
                table[node.symbol] = (max(bits, 1), value)
                return
            walk(node.left, bits + 1, value << 1)
            walk(node.right, bits + 1, (value << 1) | 1)


        walk(root, 0, 0)
        return table, root




def _load_mapping(path: str | Path) -> Dict[str, torch.Tensor]:
    path = Path(path)
    if path.suffix == ".safetensors":
        if load_safetensors_file is None:
            raise RuntimeError("safetensors is not installed in this environment")
        state = load_safetensors_file(str(path))
    else:
        loaded = torch.load(str(path), map_location="cpu")
        state = loaded["state_dict"] if isinstance(loaded, dict) and "state_dict" in loaded else loaded


    if not isinstance(state, dict):
        raise TypeError("Input file must contain a state_dict-like mapping")
    return state




def _require_bfloat16(weights: Sequence[torch.Tensor]) -> None:
    for i, w in enumerate(weights):
        if w.dtype != torch.bfloat16:
            raise TypeError(f"weights[{i}] must be torch.bfloat16, got {w.dtype}")




def get_codec_from_weights(weights: Sequence[torch.Tensor]) -> Tuple[HuffmanCodec, Dict[int, int]]:
    _require_bfloat16(weights)
    combined = torch.cat([w.reshape(-1) for w in weights]).view(torch.int16)
    exponent_8bits = ((combined >> 7) & 0xFF).to(torch.uint8)
    vals, freqs = torch.unique(exponent_8bits, return_counts=True)
    counter = {int(v): int(f) for v, f in zip(vals.tolist(), freqs.tolist())}
    codec = HuffmanCodec.from_frequencies(counter)
    return codec, counter




def get_32bit_codec(counter: Dict[int, int]) -> Tuple[HuffmanCodec, Dict[int, int], Dict[Any, Any]]:
    codec = HuffmanCodec.from_frequencies(counter)
    table = codec.get_code_table()
    max_len = max(bits for bits, _ in table.values() if isinstance(bits, int))


    compressed_codec = codec
    compressed_counter = dict(counter)
    if max_len <= 32:
        return compressed_codec, compressed_counter, table


    freq = np.array(list(counter.values()))
    keys = np.array(list(counter.keys()))
    min_k = 2
    while max_len > 32:
        min_indices = np.argpartition(freq, min_k)[:min_k]
        min_keys = keys[min_indices]
        compressed_counter = dict(counter)
        for k in min_keys:
            compressed_counter[int(k)] = 1
        compressed_codec = HuffmanCodec.from_frequencies(compressed_counter)
        table = compressed_codec.get_code_table()
        max_len = max(bits for bits, _ in table.values() if isinstance(bits, int))
        min_k += 1
    return compressed_codec, compressed_counter, table




def get_luts(table: Dict[Any, Any]) -> torch.Tensor:
    prefixes = [""]
    for key, (bits, val) in table.items():
        if isinstance(key, int):
            prefix = bin(val)[2:].rjust(bits, "0")[: ((bits - 1) // 8 * 8)]
            if prefix not in prefixes:
                prefixes.append(prefix)
    prefixes.sort(key=len)


    luts = np.zeros((len(prefixes), 256), dtype=np.uint8)
    for pi, p in enumerate(prefixes):
        bytes_dict: Dict[int, int] = {}
        pl = len(p) // 8
        for key, (bits, val) in table.items():
            if not isinstance(key, int):
                continue
            bin_val = bin(val)[2:].rjust(bits, "0")
            if not bin_val.startswith(p):
                continue
            if (bits - 1) // 8 == pl:
                dict_key = int(bin_val[(pl * 8):].ljust(8, "0"), 2)
                dict_value = int(key)
            else:
                next_prefix = bin_val[: (pl * 8 + 8)]
                dict_key = int(bin_val[(pl * 8):(pl * 8 + 8)], 2)
                dict_value = 256 - prefixes.index(next_prefix)
            if dict_key in bytes_dict and bytes_dict[dict_key] != dict_value:
                raise ValueError(f"Conflicting LUT entry for byte {dict_key}")
            bytes_dict[dict_key] = dict_value
        for i in range(256):
            if i in bytes_dict:
                luts[pi, i] = bytes_dict[i]


    lens = np.zeros((1, 256), dtype=np.uint8)
    for key, (bits, _) in table.items():
        if isinstance(key, int):
            lens[0, int(key)] = bits
    return torch.from_numpy(np.concatenate((luts, lens), axis=0))




def _encode_symbols(
    symbols: Iterable[int],
    codec: HuffmanCodec,
    bytes_per_thread: int,
    threads_per_block: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    encoded: List[int] = []
    gaps: List[int] = []
    output_positions: List[int] = []
    buffer = 0
    size = 0
    total_size = 0
    element_count = 0


    for s in symbols:
        if total_size // (8 * bytes_per_thread) + 1 > len(gaps):
            gaps.append(total_size - total_size // (8 * bytes_per_thread) * (8 * bytes_per_thread))
        if total_size // (8 * bytes_per_thread * threads_per_block) + 1 > len(output_positions):
            output_positions.append(element_count)


        bits, value = codec._table[int(s)]
        buffer = (buffer << bits) + value
        size += bits
        total_size += bits
        element_count += 1


        if element_count % 10_000_000 == 0:
            print(f"  processed {element_count} symbols")


        while size >= 8:
            byte = buffer >> (size - 8)
            encoded.append(byte)
            buffer = buffer - (byte << (size - 8))
            size -= 8


    if size > 0:
        if total_size // (8 * bytes_per_thread) + 1 > len(gaps):
            gaps.append(total_size - total_size // (8 * bytes_per_thread) * (8 * bytes_per_thread))
        if total_size // (8 * bytes_per_thread * threads_per_block) + 1 > len(output_positions):
            output_positions.append(element_count)
        bits, value = codec._table[codec._eof]
        buffer = (buffer << bits) + value
        size += bits
        if size >= 8:
            byte = buffer >> (size - 8)
        else:
            byte = buffer << (8 - size)
        encoded.append(byte)


    output_positions.append(element_count)
    blocks_per_grid = int(np.ceil(len(encoded) / (threads_per_block * bytes_per_thread)))
    gaps.extend([0] * (threads_per_block * blocks_per_grid - len(gaps)))
    binary_gaps = [int(bit) for gap in gaps for bit in format(gap, "05b")]
    return (
        np.frombuffer(bytes(encoded), dtype=np.uint8),
        np.packbits(binary_gaps),
        np.array(output_positions, dtype=np.int64),
    )




@dataclass
class EncodedArtifact:
    encoded_exponent: torch.Tensor
    sign_mantissa: torch.Tensor
    output_positions: torch.Tensor
    gaps: torch.Tensor
    split_positions: torch.Tensor
    luts: torch.Tensor
    meta: Dict[str, Any]




def encode_weights(
    weights: Sequence[torch.Tensor],
    names: Sequence[str] | None = None,
    bytes_per_thread: int = DEFAULT_BYTES_PER_THREAD,
    threads_per_block: int = DEFAULT_THREADS_PER_BLOCK,
    force_32bit_codes: bool = True,
) -> EncodedArtifact:
    _require_bfloat16(weights)
    if names is None:
        names = [f"tensor_{i}" for i in range(len(weights))]
    if len(names) != len(weights):
        raise ValueError("names and weights must have the same length")


    base_codec, counter = get_codec_from_weights(weights)
    codec = base_codec
    code_counter = counter
    code_table = codec.get_code_table()
    if force_32bit_codes:
        codec, code_counter, code_table = get_32bit_codec(counter)


    luts = get_luts(code_table)
    flat_sizes = [int(w.numel()) for w in weights]
    split_positions = torch.tensor(np.cumsum(flat_sizes[:-1]), dtype=torch.int64)


    combined = torch.cat([w.reshape(-1) for w in weights]).view(torch.int16)
    exponent_8bits = ((combined >> 7) & 0xFF).to(torch.uint8)
    sign_mantissa = (((combined >> 8) & 0x80) | (combined & 0x7F)).to(torch.uint8)


    enc_np, gaps_np, outpos_np = _encode_symbols(
        exponent_8bits.tolist(), codec, bytes_per_thread, threads_per_block
    )
    encoded_exponent = torch.from_numpy(enc_np.copy())
    gaps = torch.from_numpy(gaps_np.copy())
    output_positions = torch.from_numpy(outpos_np.copy())


    total_uncompressed_bytes = combined.numel() * 2
    total_compressed_bytes = (
        encoded_exponent.numel() * encoded_exponent.element_size()
        + sign_mantissa.numel() * sign_mantissa.element_size()
        + output_positions.numel() * output_positions.element_size()
        + gaps.numel() * gaps.element_size()
        + luts.numel() * luts.element_size()
    )


    meta = {
        "format": "dfloat11_grouped_v1",
        "dtype": "bfloat16",
        "bytes_per_thread": int(bytes_per_thread),
        "threads_per_block": int(threads_per_block),
        "tensor_names": list(names),
        "tensor_shapes": [list(w.shape) for w in weights],
        "flat_sizes": flat_sizes,
        "num_tensors": len(weights),
        "num_values": int(combined.numel()),
        "compression_ratio_vs_bf16": float(total_uncompressed_bytes / total_compressed_bytes),
        "counter": {str(k): int(v) for k, v in code_counter.items()},
        "code_table": {
            str(k): {"bits": int(bits), "value": int(val)}
            for k, (bits, val) in code_table.items()
            if isinstance(k, int)
        },
    }


    return EncodedArtifact(
        encoded_exponent=encoded_exponent,
        sign_mantissa=sign_mantissa,
        output_positions=output_positions,
        gaps=gaps,
        split_positions=split_positions,
        luts=luts,
        meta=meta,
    )




def save_artifact(artifact: EncodedArtifact, output_prefix: str | Path) -> Tuple[Path, Path]:
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    artifact_path = output_prefix.with_suffix(".pt")
    meta_path = output_prefix.with_suffix(".json")


    payload = {
        "encoded_exponent": artifact.encoded_exponent,
        "sign_mantissa": artifact.sign_mantissa,
        "output_positions": artifact.output_positions,
        "gaps": artifact.gaps,
        "split_positions": artifact.split_positions,
        "luts": artifact.luts,
    }
    torch.save(payload, artifact_path)
    meta_path.write_text(json.dumps(artifact.meta, indent=2), encoding="utf-8")
    return artifact_path, meta_path




def _load_tensors_from_file(input_path: str | Path, tensor_names: Sequence[str] | None = None) -> Tuple[List[str], List[torch.Tensor]]:
    state = _load_mapping(input_path)
    items = list(state.items())
    if tensor_names is not None:
        selected = set(tensor_names)
        items = [(k, v) for k, v in items if k in selected]


    names: List[str] = []
    weights: List[torch.Tensor] = []
    for name, tensor in items:
        if isinstance(tensor, torch.Tensor) and tensor.dtype == torch.bfloat16:
            names.append(name)
            weights.append(tensor.contiguous())


    if not weights:
        raise ValueError("No bfloat16 tensors were found to encode")
    return names, weights




def main() -> None:
    parser = argparse.ArgumentParser(description="Grouped DFloat11-style encoder for BF16 tensors.")
    parser.add_argument("--input", required=True, help=".pt or .safetensors file containing BF16 tensors")
    parser.add_argument("--output-prefix", required=True, help="Output prefix for .pt and .json")
    parser.add_argument("--tensor", action="append", default=None, help="Tensor name to encode; can be passed multiple times")
    parser.add_argument("--bytes-per-thread", type=int, default=DEFAULT_BYTES_PER_THREAD)
    parser.add_argument("--threads-per-block", type=int, default=DEFAULT_THREADS_PER_BLOCK)
    args = parser.parse_args()


    names, weights = _load_tensors_from_file(args.input, args.tensor)
    artifact = encode_weights(
        weights,
        names=names,
        bytes_per_thread=args.bytes_per_thread,
        threads_per_block=args.threads_per_block,
    )
    artifact_path, meta_path = save_artifact(artifact, args.output_prefix)


    print(f"Wrote {artifact_path}")
    print(f"Wrote {meta_path}")
    print(json.dumps({
        "num_tensors": artifact.meta["num_tensors"],
        "num_values": artifact.meta["num_values"],
        "compression_ratio_vs_bf16": artifact.meta["compression_ratio_vs_bf16"],
    }, indent=2))




if __name__ == "__main__":
    main()









