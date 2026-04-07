# DFloat on Tenstorrent

## Files

- `encode.py`  
  Compresses BF16 tensors using DFloat-style per-tensor encoding

- `decode.py`  
  Simple CPU decoder for validation (not optimized, not TT runtime)

- `compress_hf_model.py`  
  Loads Hugging Face model and compresses its weights

## Pipeline

HF model → compress_hf_model.py → encode.py → artifacts (.pt + .json)
                                           ↓
                                      decode.py → reconstructed weights

## Run

`python compress_hf_model.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --output-prefix compressed/test`

## Outputs

- `compressed/test.pt`
- `compressed/test.json`
