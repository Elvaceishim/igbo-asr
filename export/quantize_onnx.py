import os
from onnxruntime.quantization import quantize_dynamic, QuantType

INPUT = "export/onnx/whisper_encoder.onnx"
OUTPUT = "export/onnx/whisper_encoder_int8.onnx"

# We deliberately do NOT run onnxslim here: its shape inference bakes the dynamic
# mel-frames axis back to a fixed 3000, which breaks variable-length encoding.
# Quantizing the exported model directly preserves the dynamic axis.
# matmul-only: quantizing the conv stem emits ConvInteger, which the CPU EP can't run.
print("Quantising encoder to INT8 (dynamic axes preserved)...")
quantize_dynamic(
    INPUT,
    OUTPUT,
    weight_type=QuantType.QInt8,
    op_types_to_quantize=["MatMul"],
)
print(f"INT8 size: {os.path.getsize(OUTPUT) / 1e6:.1f} MB")

print("Verifying INT8 encoder at full and short windows...")
import onnxruntime as ort
import numpy as np

session = ort.InferenceSession(OUTPUT)
for L in (3000, 500):
    out = session.run(None, {"input_features": np.zeros((1, 80, L), dtype=np.float32)})[0]
    print(f"  mel={L} -> {out.shape}")
print("INT8 encoder verified (variable length).")
