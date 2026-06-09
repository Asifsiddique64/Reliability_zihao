# Checkpoint Quantization

Weight-only INT8 quantization for BEVFusion checkpoints. Shrinks weight storage and can be used with runtimes that support quantized ops.

## What this is (and what it isn't)

- **This script:** Quantizes weights to INT8 and stores them in a custom `.pt` file. To run with the current BEVFusion pipeline you must dequantize back to float32, so **inference still runs in float** — you get **smaller checkpoints**, not faster inference. This is sometimes called *weight-only* or *storage* quantization.
- **Actual quantization:** Means the **inference runtime** runs in INT8 (or mixed precision) so that compute and memory bandwidth are reduced and **inference gets faster**. That requires a quantized runtime (TensorRT, ONNX Runtime, etc.) or PyTorch's quantization with a supported backend.

## How to do actual (INT8) quantization

To get real speedup and run in INT8 at inference time:

### 1. TensorRT (recommended for deployment)

Use NVIDIA's BEVFusion TensorRT solution, which includes INT8:

- **[CUDA-BEVFusion](https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion)** — TensorRT deployment with INT8 acceleration; see the repo README for calibration and building the engine. Your trained `.pth` is exported/converted and then run as an INT8 TensorRT engine on GPU (e.g. 25 FPS on Jetson Orin).

### 2. ONNX Runtime

1. **Export to ONNX** (e.g. using `tools/export.py` or your own export path).
2. **Quantize the ONNX model** with ONNX Runtime's tools:
   - [Quantization Overview](https://onnxruntime.ai/docs/performance/quantization.html)
   - Static quantization: `onnxruntime.quantization.quantize_static()` with a calibration dataset.
   - Or use the [ONNX Runtime quantization script](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/python/tools/quantization/quantize.py).
3. Run inference with **ONNX Runtime** loading the quantized ONNX model so that supported ops run in INT8.

### 3. PyTorch native quantization

- Use **torch.ao.quantization** (e.g. static quantization with a calibration dataloader). This works best for models that use standard PyTorch ops; BEVFusion has custom ops (voxelization, BEV pooling, etc.) that often have no quantized kernel, so you may need to keep those in float or use a custom quantization config. Prefer TensorRT or ONNX Runtime for full-model INT8 unless you are already maintaining a PyTorch-only deployment.

---

## Overview (this repo's scripts)

- **quantize_checkpoint.py** — Converts a `.pth` checkpoint to a quantized `.pt` file (INT8 weights + scale/zero_point).
- **dequantize_checkpoint.py** — Converts the quantized file back to a standard float32 `.pth` for evaluation with the normal pipeline.

Quantization is **per-tensor asymmetric**: each weight tensor gets one scale and one zero_point. Only `.weight` tensors (Conv2d/Linear) are quantized; biases and other parameters stay float.

## Usage

### 1. Quantize a checkpoint

```bash
python tools/compression/quantization/quantize_checkpoint.py path/to/checkpoint.pth --out path/to/checkpoint_quantized.pt
```

| Argument | Description | Default |
|----------|-------------|---------|
| `checkpoint` | Input checkpoint (.pth) | required |
| `--out` / `-o` | Output quantized file | `<checkpoint>_quantized.pt` |
| `--bits` | Quantization bits (only 8) | 8 |

### 2. Dequantize for evaluation

To measure accuracy with the quantized weights (no custom runtime):

```bash
python tools/compression/quantization/dequantize_checkpoint.py path/to/checkpoint_quantized.pt -o path/to/checkpoint_dequantized.pth
```

Then run test as usual with the dequantized checkpoint:

```bash
torchpack dist-run -np 1 python tools/test.py configs/.../convfuser.yaml path/to/checkpoint_dequantized.pth --eval bbox
```

## File format

**Quantized file (`.pt`):**

- `quantized_state`: dict of `key -> {"q": uint8 tensor, "scale": float, "zero_point": int}` for each weight.
- `rest`: dict of non-weight parameters (float, unchanged).
- `meta`: copied from original checkpoint if present.

**Dequantized file (`.pth`):** Standard format with `state_dict` and optional `meta`, compatible with `load_from` and `test.py`.

## Notes

- **Weight-only:** Only weights are quantized. Activation quantization and faster inference need a quantized runtime (e.g. ONNX, TensorRT) or PyTorch’s quantization APIs with a built model.
- **Accuracy:** Run evaluation on the dequantized checkpoint to see the impact of weight quantization.
- **With pruning:** You can prune first, then quantize the pruned checkpoint (quantize the already pruned `.pth`).
