import os
from onnxruntime.quantization import quantize_dynamic, QuantType

INPUT  = "export/onnx/whisper_decoder_kvcache.onnx"
OUTPUT = "export/onnx/whisper_decoder_kvcache_int8.onnx"

print("Quantising KV-cache decoder to INT8...")
quantize_dynamic(
    INPUT,
    OUTPUT,
    weight_type=QuantType.QInt8,
)

# quantize_dynamic's shape inference bakes the dynamic cross-attn (enc_seq) axis to a
# fixed 1500 on the past_cross inputs; restore it so the decoder accepts a variable
# encoder length (content-aware / variable-window encoding).
import onnx

_m = onnx.load(OUTPUT)
for _inp in _m.graph.input:
    if "past_cross" in _inp.name:
        _inp.type.tensor_type.shape.dim[2].dim_param = "enc_seq"
onnx.save(_m, OUTPUT)

size_mb = os.path.getsize(OUTPUT) / 1e6
print(f"KV-cache decoder INT8 size: {size_mb:.1f} MB")

import onnxruntime as ort
import numpy as np

NUM_LAYERS = 12
NUM_HEADS = 12
HEAD_DIM = 64
ENC_SEQ = 250  # short window — proves the dynamic cross-attn axis survived quantization
D_MODEL = 768

session = ort.InferenceSession(OUTPUT)
# cross-attn caches are full length (enc_seq); self-attn caches start empty
feeds = {}
for inp in session.get_inputs():
    name = inp.name
    if name == "input_ids":
        feeds[name] = np.zeros((1, 1), dtype=np.int64)
    elif "cross" in name:
        feeds[name] = np.zeros((1, NUM_HEADS, ENC_SEQ, HEAD_DIM), dtype=np.float32)
    else:
        feeds[name] = np.zeros((1, NUM_HEADS, 0, HEAD_DIM), dtype=np.float32)

outputs = session.run(None, feeds)
print(f"Logits shape: {outputs[0].shape}")
print(f"Present self_k_0 shape: {outputs[1].shape}")
print("KV-cache INT8 decoder verified.")
