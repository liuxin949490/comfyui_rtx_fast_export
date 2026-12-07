# comfyui_rtx_fast_export

Zero-copy GPU video post-processing and hardware NVENC MP4+AAC export nodes for ComfyUI (`PyNvVideoCodec` + `PyAV` + optional `nvidia-vfx` RTX Video Super Resolution + optimized GPU RIFE).

## Nodes

1. **`RTX SuperRes + GPU Video Export ⚡`** (`RTXSuperResVideoExport`)
   - Chunked H2D → NVIDIA RTX Video Super Resolution → GPU BT.709 NV12 → NVENC (`h264`/`hevc`) → PyAV MP4+AAC (`+faststart`).
2. **`RIFE + GPU Video Export ⚡`** (`RIFE_GPUVideoExport`)
   - Optimized GPU RIFE (`4.26`/`4.17`/`4.7`, `m=64` alignment, sliding-window frame & `Head()` feature reuse, `channels_last`) → GPU BT.709 NV12 → NVENC → PyAV MP4+AAC. Does **not** require `nvidia-vfx`.
3. **`RIFE + RTX SuperRes + GPU Export ⚡`** (`RIFE_RTXSuperResVideoExport`)
   - 3-in-1 zero-copy GPU pipeline: RIFE → RTX VSR → NV12 → NVENC → PyAV MP4+AAC.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone <your-repo-url> comfyui_rtx_fast_export
pip install -r comfyui_rtx_fast_export/requirements.txt
```

- Requires an NVIDIA RTX GPU, `av` (PyAV), and `PyNvVideoCodec>=2.2.4`.
- `nvidia-vfx` (~800 MB) is only needed if you use the RTX SuperRes nodes.
- RIFE checkpoints (`rife426.pth`, etc.) are searched in `ComfyUI/models/rife/` and `comfyui-frame-interpolation/ckpts/rife/`.
