"""
RTXSuperResVideoExport & RIFE_RTXSuperResVideoExport:
Zero-copy streaming GPU pipeline:
  (Optional GPU RIFE 4.26/4.17/4.7 with Feature Reuse + torch.compile CUDA Graphs)
  -> NVIDIA RTX Video Super Resolution
  -> GPU BT.709 NV12
  -> PyNvVideoCodec hardware NVENC
  -> direct PyAV MP4+AAC mux (zero full-clip CPU allocation, zero temp files).
"""

from __future__ import annotations

from fractions import Fraction
import logging
import os
import subprocess
import sys

import av
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils
import folder_paths

from .fast_rife import DEFAULT_RIFE_MODEL, get_rife_runner, plan as rife_plan, rife_model_choices

logger = logging.getLogger(__name__)

try:
    import nvvfx
except Exception:
    nvvfx = None

try:
    import PyNvVideoCodec as nvc
except Exception:
    nvc = None


_NVENC_AVAILABLE: bool | None = None
_NVENC_PROBE_CACHE: dict[tuple[int, str], tuple[bool, str]] = {}

# Run PyNvVideoCodec capability check in a disposable child process so an
# NV_ENC_ERR_UNSUPPORTED_DEVICE failure cannot poison ComfyUI's CUDA context.
_NVENC_PROBE_CODE = (
    "import sys, PyNvVideoCodec as nvc\n"
    "gpu_id = int(sys.argv[1])\n"
    "codec = sys.argv[2]\n"
    "enc = nvc.CreateEncoder("
    "256, 256, 'NV12', False, gpuid=gpu_id, codec=codec, preset='P4', "
    "tuning_info='high_quality', rc='constqp', constqp='25', fps='24', bf='0')\n"
    "enc.EndEncode()\n"
    "print('NVENC_OK')\n"
)


def _probe_nvenc_isolated(device: torch.device, codec: str) -> tuple[bool, str]:
    global _NVENC_AVAILABLE
    if device.index is not None:
        gpu_id = int(device.index)
    elif torch.cuda.is_available():
        gpu_id = int(torch.cuda.current_device())
    else:
        gpu_id = 0

    cache_key = (gpu_id, codec)
    cached = _NVENC_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if nvc is None:
        res = (False, "PyNvVideoCodec is not installed")
        _NVENC_PROBE_CACHE[cache_key] = res
        _NVENC_AVAILABLE = False
        return res

    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _NVENC_PROBE_CODE, str(gpu_id), codec],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except subprocess.TimeoutExpired:
        reason = "isolated NVENC probe timed out after 15s"
        res = (False, reason)
        _NVENC_PROBE_CACHE[cache_key] = res
        _NVENC_AVAILABLE = False
        logger.warning(
            "[comfyui_rtx_fast_export] NVENC unavailable on gpu %d (%s) via isolated probe (%s); caching _NVENC_AVAILABLE=False and falling back to PyAV libx264/libx265.",
            gpu_id,
            codec,
            reason,
        )
        return res
    except Exception as exc:
        reason = f"isolated probe error: {exc}"[:400]
        res = (False, reason)
        _NVENC_PROBE_CACHE[cache_key] = res
        _NVENC_AVAILABLE = False
        logger.warning(
            "[comfyui_rtx_fast_export] NVENC unavailable on gpu %d (%s) via isolated probe (%s); caching _NVENC_AVAILABLE=False and falling back to PyAV libx264/libx265.",
            gpu_id,
            codec,
            reason,
        )
        return res

    if proc.returncode == 0 and "NVENC_OK" in proc.stdout:
        res = (True, "ok")
        _NVENC_PROBE_CACHE[cache_key] = res
        _NVENC_AVAILABLE = True
        return res

    raw_reason = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
    reason = " | ".join(line.strip() for line in raw_reason.splitlines() if line.strip())[:400]
    if "OUT_OF_MEMORY" in reason.upper():
        logger.warning(
            "[comfyui_rtx_fast_export] transient OOM during isolated NVENC probe on gpu %d (%s): %s; falling back to PyAV for this export without permanently disabling NVENC.",
            gpu_id,
            codec,
            reason,
        )
        return (False, reason)

    res = (False, reason)
    _NVENC_PROBE_CACHE[cache_key] = res
    _NVENC_AVAILABLE = False
    logger.warning(
        "[comfyui_rtx_fast_export] NVENC unavailable on gpu %d (%s) via isolated probe (%s); caching _NVENC_AVAILABLE=False and falling back to PyAV libx264/libx265.",
        gpu_id,
        codec,
        reason,
    )
    return res


def _get_cpu_threads() -> int:
    raw = os.environ.get("COMFYUI_MAX_CPU_THREADS", "16")
    try:
        return max(1, int(raw))
    except Exception:
        return 16


class _NvTensor(torch.Tensor):
    """Lightweight Tensor subclass bridging PyTorch 2.9 keyword-only __dlpack__(*, stream=...)
    to PyNvVideoCodec's positional __dlpack__(stream) call without mutating global torch.Tensor."""

    def __dlpack__(self, stream=None, **kwargs):
        return super().__dlpack__(stream=stream, **kwargs)


def _get_nvvfx_quality_enum():
    if nvvfx is None:
        return None
    return getattr(nvvfx, "QualityLevel", None) or getattr(getattr(nvvfx, "effects", None), "QualityLevel", None)


def _rgb_chw_to_nv12_bt709(rgb_chw: torch.Tensor, nv12_buf: torch.Tensor) -> None:
    """Convert float32 RGB CHW [0..1] on CUDA (shape 3, H, W where H, W are even)
    into preallocated contiguous uint8 CUDA NV12 tensor of shape (H * 3 // 2, W) using BT.709 TV range."""
    _, h, w = rgb_chw.shape
    r, g, b = rgb_chw[0], rgb_chw[1], rgb_chw[2]

    # BT.709 limited-range Y [16..235]
    y = 16.0 + 219.0 * (0.2126 * r + 0.7152 * g + 0.0722 * b)
    nv12_buf[:h].copy_(y.round_().clamp_(16.0, 235.0).to(torch.uint8))

    # 4:2:0 chroma subsampling via 2x2 average pooling
    sub = F.avg_pool2d(rgb_chw.unsqueeze(0), kernel_size=2, stride=2).squeeze(0)
    sr, sg, sb = sub[0], sub[1], sub[2]

    # BT.709 limited-range Cb, Cr [16..240]
    cb = 128.0 + 224.0 * (-0.114572106 * sr - 0.385427894 * sg + 0.500000000 * sb)
    cr = 128.0 + 224.0 * (0.500000000 * sr - 0.454152908 * sg - 0.045847092 * sb)

    uv_view = nv12_buf[h:].view(h // 2, w // 2, 2)
    uv_view[..., 0].copy_(cb.round_().clamp_(16.0, 240.0).to(torch.uint8))
    uv_view[..., 1].copy_(cr.round_().clamp_(16.0, 240.0).to(torch.uint8))


def _extract_pkt_bytes(pkt) -> bytes:
    if isinstance(pkt, (bytes, bytearray, memoryview)):
        return bytes(pkt)
    if isinstance(pkt, dict) and "data" in pkt:
        return bytes(pkt["data"])
    return bytes(pkt)


def _is_annexb_keyframe(data: bytes, codec: str) -> bool:
    """Detect IDR / keyframe NAL unit in H.264 or HEVC Annex-B packet so MP4 stss seek table is accurate."""
    n = len(data)
    i = 0
    while i + 4 < n:
        pos = data.find(b"\x00\x00\x01", i)
        if pos < 0 or pos + 3 >= n:
            break
        nal_hdr = data[pos + 3]
        if codec == "hevc":
            nal_type = (nal_hdr >> 1) & 0x3F
            if 16 <= nal_type <= 21:
                return True
        else:
            nal_type = nal_hdr & 0x1F
            if nal_type == 5:
                return True
        i = pos + 3
    return False


def _parse_bitrate(s: str) -> int:
    s = str(s).strip().lower()
    if s.endswith("k"):
        return int(float(s[:-1]) * 1000)
    if s.endswith("m"):
        return int(float(s[:-1]) * 1_000_000)
    return int(float(s))


_UPSCALE_MODE_PREFIX = {
    "upscale": "",
    "upscale (clean source)": "HIGHBITRATE_",
    "denoise": "DENOISE_",
    "deblur": "DEBLUR_",
}


def _resolve_rtx_geometry(in_w: int, in_h: int, upscale_mode: str, quality: str, scale: float):
    use_rtx = upscale_mode != "none"
    same_size = upscale_mode in ("denoise", "deblur")
    if not use_rtx or same_size:
        ow = max(8, ((in_w + 7) // 8) * 8 if use_rtx else (in_w // 2) * 2)
        oh = max(8, ((in_h + 7) // 8) * 8 if use_rtx else (in_h // 2) * 2)
    else:
        raw_w = round(in_w * float(scale))
        raw_h = round(in_h * float(scale))
        ow = max(8, round(raw_w / 8) * 8)
        oh = max(8, round(raw_h / 8) * 8)

    vfx_level = None
    if use_rtx:
        levels = _get_nvvfx_quality_enum()
        if nvvfx is None or levels is None:
            raise RuntimeError("nvidia-vfx is required for RTX Super Resolution. Run: pip install nvidia-vfx")
        level_name = _UPSCALE_MODE_PREFIX[upscale_mode] + quality
        if level_name not in levels.__members__:
            raise ValueError(f"Unsupported RTX VSR quality level '{level_name}' in installed nvidia-vfx.")
        vfx_level = levels[level_name]

    return ow, oh, use_rtx, same_size, vfx_level


class _GPUMuxSession:
    """Shared NV12 buffer + PyNvVideoCodec NVENC encoder + PyAV MP4+AAC muxer lifecycle."""

    def __init__(
        self,
        device: torch.device,
        ow: int,
        oh: int,
        frame_rate: float,
        out_frames: int,
        filename_prefix: str,
        save_output: bool,
        codec: str,
        cq: int,
        preset: str,
        audio=None,
        audio_bitrate: str = "192k",
        encoder_backend: str = "auto",
    ):
        global _NVENC_AVAILABLE
        self.device = device
        self.ow = ow
        self.oh = oh
        self.codec = codec
        self.save_output = save_output

        out_root = folder_paths.get_output_directory() if save_output else folder_paths.get_temp_directory()
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, out_root, ow, oh
        )
        os.makedirs(full_output_folder, exist_ok=True)
        has_audio = audio is not None and isinstance(audio, dict) and "waveform" in audio
        suffix = "_audio.mp4" if has_audio else "_.mp4"
        while True:
            self.final_filename = f"{filename}_{counter:05}{suffix}"
            self.final_path = os.path.join(full_output_folder, self.final_filename)
            if not os.path.exists(self.final_path):
                break
            counter += 1
        self.subfolder = subfolder

        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        fps_frac = Fraction(round(float(frame_rate) * 1000), 1000)
        self.src_tb = Fraction(1000, round(float(frame_rate) * 1000))
        fps_int = max(1, int(round(frame_rate)))

        self.nv12_buf = torch.empty((oh * 3 // 2, ow), device=device, dtype=torch.uint8)
        self.nv12_wrapped = self.nv12_buf.as_subclass(_NvTensor)

        backend = (encoder_backend or "auto").strip().lower()
        self.encoder = None
        self.use_nvenc = False

        enc_kwargs = {
            "codec": codec,
            "preset": preset,
            "tuning_info": "high_quality",
            "rc": "constqp",
            "constqp": str(int(cq)),
            "fps": str(fps_int),
            "bf": "0",
            "cudastream": stream_ptr,
        }

        if backend == "nvenc":
            if nvc is None:
                raise RuntimeError("PyNvVideoCodec is not installed. Run: pip install PyNvVideoCodec")
            ok, reason = _probe_nvenc_isolated(device, codec)
            if not ok:
                raise RuntimeError(f"NVENC unavailable on gpu {device} ({codec}): {reason}")
            self.encoder = nvc.CreateEncoder(ow, oh, "NV12", False, **enc_kwargs)
            _NVENC_AVAILABLE = True
            self.use_nvenc = True
        elif backend == "auto":
            ok, _ = _probe_nvenc_isolated(device, codec)
            if ok:
                try:
                    self.encoder = nvc.CreateEncoder(ow, oh, "NV12", False, **enc_kwargs)
                    _NVENC_AVAILABLE = True
                    self.use_nvenc = True
                except Exception as exc:
                    gpu_id = int(device.index) if device.index is not None else 0
                    _NVENC_PROBE_CACHE[(gpu_id, codec)] = (False, str(exc))
                    _NVENC_AVAILABLE = False
                    logger.warning(
                        "[comfyui_rtx_fast_export] NVENC unavailable (%s); caching _NVENC_AVAILABLE=False and falling back to PyAV libx264/libx265.",
                        exc,
                    )

        self.container = av.open(self.final_path, mode="w", options={"movflags": "+faststart"})
        if self.use_nvenc:
            self.vstream = self.container.add_stream(codec, rate=fps_frac)
            self.vstream.width = ow
            self.vstream.height = oh
            self.vstream.pix_fmt = "nv12"
        else:
            sw_codec = "libx265" if codec == "hevc" else "libx264"
            self.vstream = self.container.add_stream(sw_codec, rate=fps_frac)
            self.vstream.width = ow
            self.vstream.height = oh
            self.vstream.pix_fmt = "yuv420p"
            self.vstream.options = {
                "preset": "veryfast",
                "crf": str(int(cq)),
                "threads": str(_get_cpu_threads()),
            }

        self.vstream.time_base = self.src_tb
        self.vstream.color_range = 1        # TV (limited 16..235)
        self.vstream.colorspace = 1         # bt709
        self.vstream.color_trc = 1          # bt709
        self.vstream.color_primaries = 1    # bt709

        self.astream = None
        self.audio_arr = None
        self.audio_sr = 44100
        if has_audio:
            wf = audio["waveform"]
            self.audio_sr = int(audio.get("sample_rate", 44100))
            if hasattr(wf, "detach"):
                audio_arr = wf.detach().cpu().float().numpy()
            else:
                audio_arr = np.asarray(wf, dtype=np.float32)
            if audio_arr.ndim == 3:
                audio_arr = audio_arr[0]
            if audio_arr.ndim == 1:
                audio_arr = audio_arr[None, :]
            max_samples = int(round(float(out_frames) / float(frame_rate) * self.audio_sr))
            if audio_arr.shape[1] > max_samples > 0:
                audio_arr = audio_arr[:, :max_samples]
            layout = "mono" if audio_arr.shape[0] == 1 else "stereo"
            if audio_arr.shape[0] > 2:
                audio_arr = audio_arr[:2]
            self.audio_arr = np.ascontiguousarray(audio_arr, dtype=np.float32)
            self.astream = self.container.add_stream("aac", rate=self.audio_sr, layout=layout)
            self.astream.bit_rate = _parse_bitrate(audio_bitrate)

        self.pts = 0

    def _mux_encoded(self, pkts) -> None:
        for raw in pkts:
            data = _extract_pkt_bytes(raw)
            if not data:
                continue
            pkt = av.Packet(data)
            pkt.stream = self.vstream
            pkt.time_base = self.src_tb
            pkt.pts = self.pts
            pkt.dts = self.pts
            pkt.duration = 1
            if self.pts == 0 or _is_annexb_keyframe(data, self.codec):
                pkt.is_keyframe = True
            self.container.mux(pkt)
            self.pts += 1

    def encode_rgb_chw(self, rgb_chw_f32: torch.Tensor) -> None:
        _rgb_chw_to_nv12_bt709(rgb_chw_f32, self.nv12_buf)
        if self.use_nvenc:
            self._mux_encoded(self.encoder.Encode(self.nv12_wrapped))
        else:
            nv12_np = self.nv12_buf.cpu().numpy()
            vframe = av.VideoFrame.from_ndarray(nv12_np, format="nv12")
            vframe.pts = self.pts
            vframe.time_base = self.src_tb
            vframe.color_range = 1
            vframe.colorspace = 1
            self.pts += 1
            for pkt in self.vstream.encode(vframe):
                self.container.mux(pkt)

    def finish(self) -> None:
        if self.use_nvenc:
            self._mux_encoded(self.encoder.EndEncode())
        else:
            for pkt in self.vstream.encode(None):
                self.container.mux(pkt)
        if self.astream is not None and self.audio_arr is not None:
            aframe = av.AudioFrame.from_ndarray(
                self.audio_arr,
                format="fltp",
                layout="mono" if self.audio_arr.shape[0] == 1 else "stereo",
            )
            aframe.sample_rate = self.audio_sr
            aframe.pts = 0
            for apkt in self.astream.encode(aframe):
                self.container.mux(apkt)
            for apkt in self.astream.encode(None):
                self.container.mux(apkt)

    def close(self) -> None:
        self.container.close()

    def ui_payload(self):
        return {
            "images": [
                {
                    "filename": self.final_filename,
                    "subfolder": self.subfolder,
                    "type": "output" if self.save_output else "temp",
                }
            ],
            "animated": (True,),
        }


def _open_rtx_context(use_rtx: bool, vfx_level, cuda_idx: int, ow: int, oh: int):
    if not use_rtx:
        return None
    try:
        return nvvfx.VideoSuperRes(quality=vfx_level, device=cuda_idx)
    except TypeError:
        return nvvfx.VideoSuperRes(vfx_level)


def _partition_rife_steps(steps, max_span: int):
    """Group steps along complete source-index runs so consecutive chunks share at most 1 boundary frame."""
    if not steps:
        return []
    groups = []
    n_steps = len(steps)
    idx = 0
    while idx < n_steps:
        g_start = idx
        lo = steps[idx][0]
        cur_i = lo
        # Always include at least the full run for `lo`
        while idx < n_steps:
            next_i = steps[idx][0]
            if next_i != cur_i:
                if next_i - lo >= max_span:
                    break
                cur_i = next_i
            idx += 1
        groups.append(steps[g_start:idx])
    return groups


class RTXSuperResVideoExport:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "frame_rate": ("FLOAT", {"default": 48.0, "min": 1.0, "max": 240.0, "step": 1.0}),
                "filename_prefix": ("STRING", {"default": "rtx_export/video"}),
                "upscale_mode": (["upscale", "upscale (clean source)", "denoise", "deblur", "none"], {"default": "upscale"}),
                "quality": (["LOW", "MEDIUM", "HIGH", "ULTRA"], {"default": "ULTRA"}),
                "scale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.05}),
                "codec": (["h264", "hevc"], {"default": "h264"}),
                "cq": ("INT", {"default": 26, "min": 0, "max": 51, "step": 1}),
                "preset": (["P1", "P2", "P3", "P4", "P5", "P6", "P7"], {"default": "P4"}),
                "save_output": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "audio": ("AUDIO",),
                "audio_bitrate": ("STRING", {"default": "192k"}),
                "encoder_backend": (["auto", "nvenc", "libx264"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "INT")
    RETURN_NAMES = ("video_path", "width", "height")
    FUNCTION = "execute"
    OUTPUT_NODE = True
    CATEGORY = "video/export"
    DESCRIPTION = (
        "Zero-copy GPU pipeline: chunked H2D -> NVIDIA RTX Video Super Resolution -> GPU BT.709 NV12 -> "
        "PyNvVideoCodec hardware NVENC (with cached auto-fallback to PyAV libx264/libx265) -> direct PyAV MP4+AAC mux."
    )

    def execute(
        self,
        images,
        frame_rate: float,
        filename_prefix: str,
        upscale_mode: str,
        quality: str,
        scale: float,
        codec: str,
        cq: int,
        preset: str,
        save_output: bool,
        audio=None,
        audio_bitrate: str = "192k",
        encoder_backend: str = "auto",
    ):
        device = comfy.model_management.get_torch_device()
        if device.type != "cuda":
            raise RuntimeError("RTXSuperResVideoExport requires a CUDA device.")

        b, in_h, in_w, c = images.shape
        if c < 3:
            raise ValueError(f"Expected >=3 channels (RGB), got {c}")

        ow, oh, use_rtx, same_size, vfx_level = _resolve_rtx_geometry(in_w, in_h, upscale_mode, quality, scale)
        cuda_idx = device.index if device.index is not None else torch.cuda.current_device()

        session = _GPUMuxSession(
            device=device,
            ow=ow,
            oh=oh,
            frame_rate=frame_rate,
            out_frames=b,
            filename_prefix=filename_prefix,
            save_output=save_output,
            codec=codec,
            cq=cq,
            preset=preset,
            audio=audio,
            audio_bitrate=audio_bitrate,
            encoder_backend=encoder_backend,
        )

        chunk_size = 16
        try:
            with torch.cuda.device(device):
                pbar = comfy.utils.ProgressBar(b) if b > 1 else None
                ctx = _open_rtx_context(use_rtx, vfx_level, cuda_idx, ow, oh)
                if ctx is not None:
                    with ctx as effect:
                        effect.output_width = ow
                        effect.output_height = oh
                        effect.load()
                        for s in range(0, b, chunk_size):
                            e = min(b, s + chunk_size)
                            chunk = images[s:e, :, :, :3].to(device=device, dtype=torch.float32, non_blocking=True)
                            chunk_bchw = chunk.movedim(-1, 1).clamp_(0.0, 1.0)
                            if same_size and (ow, oh) != (in_w, in_h):
                                chunk_bchw = F.pad(chunk_bchw, (0, ow - in_w, 0, oh - in_h), mode="replicate")
                            chunk_bchw = chunk_bchw.contiguous()
                            for j in range(e - s):
                                comfy.model_management.throw_exception_if_processing_interrupted()
                                y = torch.from_dlpack(effect.run(chunk_bchw[j]).image).clamp_(0.0, 1.0)
                                session.encode_rgb_chw(y)
                                if pbar is not None:
                                    pbar.update(1)
                else:
                    for s in range(0, b, chunk_size):
                        e = min(b, s + chunk_size)
                        chunk = images[s:e, :, :, :3].to(device=device, dtype=torch.float32, non_blocking=True)
                        chunk_bchw = chunk.movedim(-1, 1).clamp_(0.0, 1.0)
                        if (ow, oh) != (in_w, in_h):
                            chunk_bchw = chunk_bchw[:, :, :oh, :ow]
                        for j in range(e - s):
                            comfy.model_management.throw_exception_if_processing_interrupted()
                            session.encode_rgb_chw(chunk_bchw[j])
                            if pbar is not None:
                                pbar.update(1)

                session.finish()
        finally:
            session.close()

        return {
            "ui": session.ui_payload(),
            "result": (session.final_path, int(ow), int(oh)),
        }


class RIFE_RTXSuperResVideoExport:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "source_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001}),
                "target_fps": ("FLOAT", {"default": 48.0, "min": 1.0, "max": 240.0, "step": 0.001}),
                "rife_model": (rife_model_choices(), {"default": DEFAULT_RIFE_MODEL}),
                "scene_cut": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 1.0, "step": 0.01}),
                "rife_batch_size": ("INT", {"default": 16, "min": 1, "max": 32, "step": 1}),
                "compile_rife": ("BOOLEAN", {"default": True}),
                "filename_prefix": ("STRING", {"default": "rtx_export/video"}),
                "upscale_mode": (["upscale", "upscale (clean source)", "denoise", "deblur", "none"], {"default": "upscale"}),
                "quality": (["LOW", "MEDIUM", "HIGH", "ULTRA"], {"default": "ULTRA"}),
                "scale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.05}),
                "codec": (["h264", "hevc"], {"default": "h264"}),
                "cq": ("INT", {"default": 26, "min": 0, "max": 51, "step": 1}),
                "preset": (["P1", "P2", "P3", "P4", "P5", "P6", "P7"], {"default": "P4"}),
                "save_output": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "audio": ("AUDIO",),
                "audio_bitrate": ("STRING", {"default": "192k"}),
                "encoder_backend": (["auto", "nvenc", "libx264"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("STRING", "FLOAT", "INT", "INT")
    RETURN_NAMES = ("video_path", "fps", "width", "height")
    FUNCTION = "execute"
    OUTPUT_NODE = True
    CATEGORY = "video/export"
    DESCRIPTION = (
        "3-in-1 Zero-Copy GPU Pipeline: GPU RIFE Interpolation (m=64 align, feature reuse, channels_last, "
        "torch.compile) -> NVIDIA RTX Video Super Resolution -> GPU BT.709 NV12 -> "
        "PyNvVideoCodec NVENC (auto-fallback to PyAV libx264/libx265) -> direct PyAV MP4+AAC mux."
    )

    def execute(
        self,
        images,
        source_fps: float,
        target_fps: float,
        rife_model: str,
        scene_cut: float,
        rife_batch_size: int,
        compile_rife: bool,
        filename_prefix: str,
        upscale_mode: str,
        quality: str,
        scale: float,
        codec: str,
        cq: int,
        preset: str,
        save_output: bool,
        audio=None,
        audio_bitrate: str = "192k",
        encoder_backend: str = "auto",
    ):
        device = comfy.model_management.get_torch_device()
        if device.type != "cuda":
            raise RuntimeError("RIFE_RTXSuperResVideoExport requires a CUDA device.")

        n, in_h, in_w, c = images.shape
        if c < 3:
            raise ValueError(f"Expected >=3 channels (RGB), got {c}")

        has_audio = audio is not None and isinstance(audio, dict) and "waveform" in audio
        use_rife = rife_model != "none" and n > 1
        if use_rife:
            out_fps = float(target_fps)
            if has_audio:
                dur = float(audio["waveform"].shape[-1]) / float(audio.get("sample_rate", 44100))
            else:
                dur = float(n) / float(source_fps)
            out_count = max(1, int(round(dur * out_fps)))
            steps = rife_plan(n, float(source_fps), out_fps, out_count)
        else:
            out_fps = float(source_fps)
            out_count = n
            steps = [(k, 0.0) for k in range(n)]

        ow, oh, use_rtx, same_size, vfx_level = _resolve_rtx_geometry(in_w, in_h, upscale_mode, quality, scale)
        cuda_idx = device.index if device.index is not None else torch.cuda.current_device()

        runner = None
        pw = ph = 0
        if use_rife and any(t > 0.0 for _, t in steps):
            runner = get_rife_runner(rife_model, in_h, in_w, device=device, compile_rife=compile_rife)
            align = runner.align
            ph = (align - in_h % align) % align
            pw = (align - in_w % align) % align

        session = _GPUMuxSession(
            device=device,
            ow=ow,
            oh=oh,
            frame_rate=out_fps,
            out_frames=out_count,
            filename_prefix=filename_prefix,
            save_output=save_output,
            codec=codec,
            cq=cq,
            preset=preset,
            audio=audio,
            audio_bitrate=audio_bitrate,
            encoder_backend=encoder_backend,
        )

        groups = _partition_rife_steps(steps, max_span=max(1, int(rife_batch_size)))

        def _process_group(grp, prev_cache, effect):
            lo = grp[0][0]
            hi = max(i + 1 if t > 0.0 else i for i, t in grp)
            reuse_prev = prev_cache is not None and prev_cache["idx"] == lo
            upload_lo = lo + 1 if reuse_prev else lo

            src_dtype = runner.dtype if runner is not None else torch.float32
            if upload_lo <= hi:
                new_raw = (
                    images[upload_lo : hi + 1, :, :, :3]
                    .to(device=device, dtype=src_dtype, non_blocking=True)
                    .permute(0, 3, 1, 2)
                    .clamp_(0.0, 1.0)
                )
                if runner is not None:
                    new_raw = new_raw.contiguous(memory_format=torch.channels_last)
                    new_pad = F.pad(new_raw, (0, pw, 0, ph), mode="replicate") if (pw or ph) else new_raw
                    new_pad = new_pad.contiguous(memory_format=torch.channels_last)
                    new_feat = runner.encode_frames(new_pad, fixed_bs=rife_batch_size)
                    new_thumb = (
                        F.adaptive_avg_pool2d(new_raw.float().mean(dim=1, keepdim=True), (64, 64))
                        if scene_cut > 0.0
                        else None
                    )
                else:
                    new_pad = new_feat = new_thumb = None
            else:
                new_raw = new_pad = new_feat = new_thumb = None

            if reuse_prev:
                if new_raw is not None:
                    raw_chunk = torch.cat((prev_cache["raw"], new_raw), dim=0)
                    pad_chunk = torch.cat((prev_cache["pad"], new_pad), dim=0) if runner is not None else None
                    feat_chunk = torch.cat((prev_cache["feat"], new_feat), dim=0) if runner is not None else None
                    thumb_chunk = (
                        torch.cat((prev_cache["thumb"], new_thumb), dim=0)
                        if (runner is not None and scene_cut > 0.0)
                        else None
                    )
                else:
                    raw_chunk = prev_cache["raw"]
                    pad_chunk = prev_cache["pad"]
                    feat_chunk = prev_cache["feat"]
                    thumb_chunk = prev_cache["thumb"]
            else:
                raw_chunk = new_raw
                pad_chunk = new_pad
                feat_chunk = new_feat
                thumb_chunk = new_thumb

            if runner is not None and scene_cut > 0.0 and raw_chunk.shape[0] > 1:
                diffs = (thumb_chunk[:-1] - thumb_chunk[1:]).abs().mean(dim=(1, 2, 3))
                cut_flags = (diffs > scene_cut).tolist()
            else:
                cut_flags = [False] * max(0, raw_chunk.shape[0] - 1)

            interp_jobs = []
            if runner is not None:
                for pos, (i, t) in enumerate(grp):
                    rel = i - lo
                    if t > 0.0 and not cut_flags[rel]:
                        interp_jobs.append((pos, rel, t))

            interp_map = {}
            if interp_jobs:
                for s in range(0, len(interp_jobs), rife_batch_size):
                    sub = interp_jobs[s : s + rife_batch_size]
                    rel_a = torch.tensor([rel for _, rel, _ in sub], device=device, dtype=torch.long)
                    rel_b = rel_a + 1
                    ts_t = torch.tensor([t for _, _, t in sub], device=device, dtype=runner.dtype).view(-1, 1, 1, 1)
                    out_batch = runner.interp_batch(
                        pad_chunk.index_select(0, rel_a),
                        pad_chunk.index_select(0, rel_b),
                        feat_chunk.index_select(0, rel_a),
                        feat_chunk.index_select(0, rel_b),
                        ts_t,
                        fixed_bs=rife_batch_size,
                    )
                    for j, (pos, _, _) in enumerate(sub):
                        interp_map[pos] = out_batch[j]

            for pos, (i, t) in enumerate(grp):
                comfy.model_management.throw_exception_if_processing_interrupted()
                rel = i - lo
                if pos in interp_map:
                    chw = interp_map[pos][:, :in_h, :in_w]
                elif t > 0.0 and cut_flags[rel]:
                    chw = raw_chunk[rel if t < 0.5 else rel + 1]
                else:
                    chw = raw_chunk[rel]

                frame_f32 = chw.to(dtype=torch.float32).contiguous()
                if same_size and (ow, oh) != (in_w, in_h):
                    frame_f32 = F.pad(frame_f32, (0, ow - in_w, 0, oh - in_h), mode="replicate").contiguous()
                if effect is not None:
                    y = torch.from_dlpack(effect.run(frame_f32).image).clamp_(0.0, 1.0)
                else:
                    y = frame_f32[:, :oh, :ow]
                session.encode_rgb_chw(y)
                if pbar is not None:
                    pbar.update(1)

            return {
                "idx": hi,
                "raw": raw_chunk[-1:],
                "pad": pad_chunk[-1:] if pad_chunk is not None else None,
                "feat": feat_chunk[-1:] if feat_chunk is not None else None,
                "thumb": thumb_chunk[-1:] if thumb_chunk is not None else None,
            }

        try:
            with torch.cuda.device(device):
                pbar = comfy.utils.ProgressBar(out_count) if out_count > 1 else None
                prev_cache = None
                ctx = _open_rtx_context(use_rtx, vfx_level, cuda_idx, ow, oh)
                if ctx is not None:
                    with ctx as effect:
                        effect.output_width = ow
                        effect.output_height = oh
                        effect.load()
                        for grp in groups:
                            prev_cache = _process_group(grp, prev_cache, effect)
                else:
                    for grp in groups:
                        prev_cache = _process_group(grp, prev_cache, None)
                session.finish()
        finally:
            session.close()

        return {
            "ui": session.ui_payload(),
            "result": (session.final_path, float(out_fps), int(ow), int(oh)),
        }


class RIFE_GPUVideoExport:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "source_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001}),
                "target_fps": ("FLOAT", {"default": 48.0, "min": 1.0, "max": 240.0, "step": 0.001}),
                "rife_model": (rife_model_choices(), {"default": DEFAULT_RIFE_MODEL}),
                "scene_cut": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 1.0, "step": 0.01}),
                "rife_batch_size": ("INT", {"default": 16, "min": 1, "max": 32, "step": 1}),
                "compile_rife": ("BOOLEAN", {"default": False}),
                "filename_prefix": ("STRING", {"default": "rtx_export/video"}),
                "codec": (["h264", "hevc"], {"default": "h264"}),
                "cq": ("INT", {"default": 26, "min": 0, "max": 51, "step": 1}),
                "preset": (["P1", "P2", "P3", "P4", "P5", "P6", "P7"], {"default": "P4"}),
                "save_output": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "audio": ("AUDIO",),
                "audio_bitrate": ("STRING", {"default": "192k"}),
                "encoder_backend": (["auto", "nvenc", "libx264"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("STRING", "FLOAT", "INT", "INT")
    RETURN_NAMES = ("video_path", "fps", "width", "height")
    FUNCTION = "execute"
    OUTPUT_NODE = True
    CATEGORY = "video/export"
    DESCRIPTION = (
        "2-in-1 Zero-Copy GPU Pipeline (no RTX SuperRes): GPU RIFE Interpolation (m=64 align, feature reuse, "
        "channels_last) -> GPU BT.709 NV12 -> PyNvVideoCodec NVENC (auto-fallback to PyAV libx264/libx265) -> direct PyAV MP4+AAC mux."
    )

    def execute(
        self,
        images,
        source_fps: float,
        target_fps: float,
        rife_model: str,
        scene_cut: float,
        rife_batch_size: int,
        compile_rife: bool,
        filename_prefix: str,
        codec: str,
        cq: int,
        preset: str,
        save_output: bool,
        audio=None,
        audio_bitrate: str = "192k",
        encoder_backend: str = "auto",
    ):
        return RIFE_RTXSuperResVideoExport().execute(
            images=images,
            source_fps=source_fps,
            target_fps=target_fps,
            rife_model=rife_model,
            scene_cut=scene_cut,
            rife_batch_size=rife_batch_size,
            compile_rife=compile_rife,
            filename_prefix=filename_prefix,
            upscale_mode="none",
            quality="ULTRA",
            scale=1.0,
            codec=codec,
            cq=cq,
            preset=preset,
            save_output=save_output,
            audio=audio,
            audio_bitrate=audio_bitrate,
            encoder_backend=encoder_backend,
        )


NODE_CLASS_MAPPINGS = {
    "RTXSuperResVideoExport": RTXSuperResVideoExport,
    "RIFE_RTXSuperResVideoExport": RIFE_RTXSuperResVideoExport,
    "RIFE_GPUVideoExport": RIFE_GPUVideoExport,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RTXSuperResVideoExport": "RTX SuperRes + GPU Video Export ⚡",
    "RIFE_RTXSuperResVideoExport": "RIFE + RTX SuperRes + GPU Export ⚡",
    "RIFE_GPUVideoExport": "RIFE + GPU Video Export ⚡",
}
