## Dfloat on Tenstorrent

`encode.py` : compresses the model weights using Dfloat style

`decode.py`: follows simple huffman decoding

`compress_hf_model.py`: loads the models and compresses its weights

Run: 
``` python compress_hf_model.py   --model TinyLlama/TinyLlama-1.1B-Chat-v1.0   --output-prefix compressed/test ```

