"""
Fast RIFE Runner: zero-graph-break IFNet (4.26 / 4.17 / 4.7) with minimal alignment,
Head() feature reuse, channels_last, and static-shape torch.compile CUDA Graphs.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import folder_paths

logger = logging.getLogger(__name__)

VERSIONS = {
    "rife426.pth": "4.26",
    "rife417.pth": "4.17",
    "rife49.pth": "4.7",
    "rife47.pth": "4.7",
}
DEFAULT_RIFE_MODEL = "rife426.pth"
RIFE_DOWNLOAD_URL = "https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models/"

_BASE_GRID_CACHE: Dict[Tuple[str, int, int], torch.Tensor] = {}
_RUNNER_CACHE: Dict[Tuple[str, float, str, torch.dtype, bool], "FastRIFERunner"] = {}


def _rife_search_dirs() -> List[str]:
    custom_nodes_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return [
        os.path.join(folder_paths.models_dir, "rife"),
        os.path.join(custom_nodes_dir, "comfyui-frame-interpolation", "ckpts", "rife"),
        os.path.join(custom_nodes_dir, "ComfyUI-Frame-Interpolation", "ckpts", "rife"),
    ]


def find_rife_checkpoint(name: str) -> Optional[str]:
    for d in _rife_search_dirs():
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def rife_model_choices() -> List[str]:
    have = [n for n in VERSIONS if find_rife_checkpoint(n) is not None]
    out = ([DEFAULT_RIFE_MODEL] if DEFAULT_RIFE_MODEL not in have else []) + have
    out.append("none")
    return out


def plan(n: int, src_fps: float, dst_fps: float, out_count: int) -> List[Tuple[int, float]]:
    """Identical frame timing planner to LCFrameInterpolate."""
    ratio = src_fps / dst_fps
    out: List[Tuple[int, float]] = []
    for k in range(out_count):
        pos = min(k * ratio, n - 1)
        i = min(int(math.floor(pos + 1e-6)), n - 1)
        t = pos - i
        out.append((i, 0.0 if t < 1e-3 or i >= n - 1 else t))
    return out


def _get_base_grid(device: torch.device, h: int, w: int) -> torch.Tensor:
    key = (str(device), h, w)
    grid = _BASE_GRID_CACHE.get(key)
    if grid is None:
        horiz = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32).view(1, 1, 1, w).expand(1, 1, h, w)
        vert = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32).view(1, 1, h, 1).expand(1, 1, h, w)
        grid = torch.cat((horiz, vert), dim=1).contiguous()
        _BASE_GRID_CACHE[key] = grid
    return grid


def _warp_static(x: torch.Tensor, flow: torch.Tensor, base_grid: torch.Tensor) -> torch.Tensor:
    inv_w = 2.0 / (x.shape[3] - 1.0)
    inv_h = 2.0 / (x.shape[2] - 1.0)
    flow_norm = torch.cat((flow[:, 0:1] * inv_w, flow[:, 1:2] * inv_h), dim=1)
    g = (base_grid + flow_norm).permute(0, 2, 3, 1).to(x.dtype)
    return F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=True)


def _conv(in_planes: int, out_planes: int, kernel_size: int = 3, stride: int = 1, padding: int = 1, dilation: int = 1):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=True),
        nn.LeakyReLU(0.2, True),
    )


class ResConv(nn.Module):
    def __init__(self, c: int, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes: int, c: int = 64, arch_ver: str = "4.26"):
        super().__init__()
        self.arch_ver = arch_ver
        self.conv0 = nn.Sequential(
            _conv(in_planes, c // 2, 3, 2, 1),
            _conv(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
        out_ch = 52 if arch_ver == "4.26" else 24
        self.lastconv = nn.Sequential(
            nn.ConvTranspose2d(c, out_ch, 4, 2, 1),
            nn.PixelShuffle(2),
        )

    def forward(
        self,
        x: torch.Tensor,
        flow: Optional[torch.Tensor],
        scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if scale != 1.0:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
                x = torch.cat((x, flow), dim=1)
        elif flow is not None:
            x = torch.cat((x, flow), dim=1)

        feat = self.convblock(self.conv0(x))
        tmp = self.lastconv(feat)
        if scale != 1.0:
            tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
        flow_out = tmp[:, :4] * scale if scale != 1.0 else tmp[:, :4]
        mask_out = tmp[:, 4:5]
        if self.arch_ver == "4.26":
            return flow_out, mask_out, tmp[:, 5:]
        return flow_out, mask_out, None


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class Head417(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 32, 3, 2, 1)
        self.cnn1 = nn.Conv2d(32, 32, 3, 1, 1)
        self.cnn2 = nn.Conv2d(32, 32, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(32, 8, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class FastIFNet(nn.Module):
    """Exact weight-compatible RIFE IFNet split into encode() + graph-clean interp()."""

    def __init__(self, arch_ver: str = "4.26"):
        super().__init__()
        self.arch_ver = arch_ver
        if arch_ver == "4.26":
            self.block0 = IFBlock(7 + 8, c=192, arch_ver=arch_ver)
            self.block1 = IFBlock(8 + 4 + 8 + 8, c=128, arch_ver=arch_ver)
            self.block2 = IFBlock(8 + 4 + 8 + 8, c=96, arch_ver=arch_ver)
            self.block3 = IFBlock(8 + 4 + 8 + 8, c=64, arch_ver=arch_ver)
            self.block4 = IFBlock(8 + 4 + 8 + 8, c=32, arch_ver=arch_ver)
            self.encode = Head()
        elif arch_ver == "4.17":
            self.block0 = IFBlock(7 + 16, c=192, arch_ver=arch_ver)
            self.block1 = IFBlock(8 + 4 + 16, c=128, arch_ver=arch_ver)
            self.block2 = IFBlock(8 + 4 + 16, c=96, arch_ver=arch_ver)
            self.block3 = IFBlock(8 + 4 + 16, c=64, arch_ver=arch_ver)
            self.encode = Head417()
        elif arch_ver == "4.7":
            self.block0 = IFBlock(7 + 8, c=192, arch_ver=arch_ver)
            self.block1 = IFBlock(8 + 4 + 8, c=128, arch_ver=arch_ver)
            self.block2 = IFBlock(8 + 4 + 8, c=96, arch_ver=arch_ver)
            self.block3 = IFBlock(8 + 4 + 8, c=64, arch_ver=arch_ver)
            self.encode = nn.Sequential(
                nn.Conv2d(3, 16, 3, 2, 1),
                nn.ConvTranspose2d(16, 4, 4, 2, 1),
            )
        else:
            raise ValueError(f"Unsupported arch_ver: {arch_ver}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)

    def interp_from_features(
        self,
        img0: torch.Tensor,
        img1: torch.Tensor,
        f0: torch.Tensor,
        f1: torch.Tensor,
        ts: torch.Tensor,
        base_grid: torch.Tensor,
        scales: Tuple[float, ...],
    ) -> torch.Tensor:
        timestep = ts.expand(-1, -1, img0.shape[2], img0.shape[3])

        if self.arch_ver == "4.26":
            blocks = (self.block0, self.block1, self.block2, self.block3, self.block4)
            flow, mask, feat = blocks[0](torch.cat((img0, img1, f0, f1, timestep), dim=1), None, scales[0])
            warped_img0 = _warp_static(img0, flow[:, :2], base_grid)
            warped_img1 = _warp_static(img1, flow[:, 2:4], base_grid)

            for idx in range(1, 5):
                wf0 = _warp_static(f0, flow[:, :2], base_grid)
                wf1 = _warp_static(f1, flow[:, 2:4], base_grid)
                fd, mask, feat = blocks[idx](
                    torch.cat((warped_img0, warped_img1, wf0, wf1, timestep, mask, feat), dim=1),
                    flow,
                    scales[idx],
                )
                flow = flow + fd
                warped_img0 = _warp_static(img0, flow[:, :2], base_grid)
                warped_img1 = _warp_static(img1, flow[:, 2:4], base_grid)

            final_mask = torch.sigmoid(mask)
            return warped_img0 * final_mask + warped_img1 * (1.0 - final_mask)

        # 4.7 / 4.17
        blocks = (self.block0, self.block1, self.block2, self.block3)
        flow, mask, _ = blocks[0](torch.cat((img0, img1, f0, f1, timestep), dim=1), None, scales[0])
        warped_img0 = _warp_static(img0, flow[:, :2], base_grid)
        warped_img1 = _warp_static(img1, flow[:, 2:4], base_grid)

        for idx in range(1, 4):
            wf0 = _warp_static(f0, flow[:, :2], base_grid)
            wf1 = _warp_static(f1, flow[:, 2:4], base_grid)
            fd, mask, _ = blocks[idx](
                torch.cat((warped_img0, warped_img1, wf0, wf1, timestep, mask), dim=1),
                flow,
                scales[idx],
            )
            flow = flow + fd
            warped_img0 = _warp_static(img0, flow[:, :2], base_grid)
            warped_img1 = _warp_static(img1, flow[:, 2:4], base_grid)

        final_mask = torch.sigmoid(mask)
        return warped_img0 * final_mask + warped_img1 * (1.0 - final_mask)


class _InterpModule(nn.Module):
    def __init__(self, net: FastIFNet, scales: Tuple[float, ...]):
        super().__init__()
        self.net = net
        self.scales = scales

    def forward(
        self,
        img0: torch.Tensor,
        img1: torch.Tensor,
        f0: torch.Tensor,
        f1: torch.Tensor,
        ts: torch.Tensor,
        base_grid: torch.Tensor,
    ) -> torch.Tensor:
        return self.net.interp_from_features(img0, img1, f0, f1, ts, base_grid, self.scales)


class FastRIFERunner:
    def __init__(
        self,
        model_name: str,
        sf: float,
        device: torch.device,
        dtype: torch.dtype,
        compile_rife: bool,
    ):
        self.model_name = model_name
        self.arch_ver = VERSIONS[model_name]
        self.sf = sf
        self.device = device
        self.dtype = dtype
        self.compile_rife = compile_rife

        if self.arch_ver == "4.26":
            self.scales: Tuple[float, ...] = (16.0 / sf, 8.0 / sf, 4.0 / sf, 2.0 / sf, 1.0 / sf)
        else:
            self.scales = (8.0 / sf, 4.0 / sf, 2.0 / sf, 1.0 / sf)
        # IFBlock downsamples by 4 after scale_factor 1/scales[0]: minimum exact alignment is scales[0] * 4
        self.align = int(self.scales[0] * 4)

        ckpt_path = find_rife_checkpoint(model_name)
        if ckpt_path is None:
            ckpt_path = os.path.join(_rife_search_dirs()[0], model_name)
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            logger.info("[FastRIFE] Downloading %s to %s", model_name, ckpt_path)
            torch.hub.download_url_to_file(RIFE_DOWNLOAD_URL + model_name, ckpt_path)

        net = FastIFNet(arch_ver=self.arch_ver)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = {k.replace("module.", "", 1): v for k, v in sd.items() if not k.startswith(("teacher.", "caltime."))}
        net.load_state_dict(sd, strict=True)
        net.eval()
        self.net = net.to(device=device, dtype=dtype, memory_format=torch.channels_last)

        self._eager_encode = self.net.encode
        self._eager_interp = _InterpModule(self.net, self.scales)
        self._encode_fn = self._eager_encode
        self._interp_mod = self._eager_interp
        self._compiled_mode = False

        if compile_rife and device.type == "cuda":
            try:
                self._encode_fn = torch.compile(self._eager_encode, mode="default", fullgraph=True)
                self._interp_mod = torch.compile(self._eager_interp, mode="default", fullgraph=True)
                self._compiled_mode = True
            except Exception as exc:
                logger.warning("[FastRIFE] torch.compile fullgraph=True failed (%s); trying fullgraph=False", exc)
                try:
                    self._encode_fn = torch.compile(self._eager_encode, mode="default", fullgraph=False)
                    self._interp_mod = torch.compile(self._eager_interp, mode="default", fullgraph=False)
                    self._compiled_mode = True
                except Exception as exc2:
                    logger.warning("[FastRIFE] torch.compile unavailable (%s); falling back to eager.", exc2)
                    self._encode_fn = self._eager_encode
                    self._interp_mod = self._eager_interp
                    self._compiled_mode = False

    def _fallback_to_eager(self, exc: Exception) -> None:
        logger.warning("[FastRIFE] torch.compile runtime error (%s); falling back to eager mode.", exc)
        self._compiled_mode = False
        self._encode_fn = self._eager_encode
        self._interp_mod = self._eager_interp

    def encode_frames(self, x_padded: torch.Tensor, fixed_bs: Optional[int] = None) -> torch.Tensor:
        """Encode padded (N, 3, H_pad, W_pad) frames once; chunks & pads to fixed_bs when compiled."""
        n = x_padded.shape[0]
        if not self._compiled_mode or fixed_bs is None or fixed_bs <= 0:
            with torch.inference_mode():
                return self._eager_encode(x_padded.contiguous(memory_format=torch.channels_last))

        outs = []
        with torch.inference_mode():
            for s in range(0, n, fixed_bs):
                sub = x_padded[s : s + fixed_bs]
                cur_b = sub.shape[0]
                if cur_b < fixed_bs:
                    pad_n = fixed_bs - cur_b
                    sub = torch.cat((sub, sub[-1:].expand(pad_n, -1, -1, -1)), dim=0)
                sub = sub.contiguous(memory_format=torch.channels_last)
                try:
                    feat = self._encode_fn(sub)[:cur_b]
                except Exception as exc:
                    self._fallback_to_eager(exc)
                    return self._eager_encode(x_padded.contiguous(memory_format=torch.channels_last))
                outs.append(feat)
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)

    def interp_batch(
        self,
        img0: torch.Tensor,
        img1: torch.Tensor,
        f0: torch.Tensor,
        f1: torch.Tensor,
        ts: torch.Tensor,
        fixed_bs: int,
    ) -> torch.Tensor:
        """Run interpolation on GPU; pads batch dim to fixed_bs when compiled for static-shape fusion."""
        cur_b = img0.shape[0]
        _, _, hp, wp = img0.shape
        base_grid = _get_base_grid(self.device, hp, wp)

        with torch.inference_mode():
            if self._compiled_mode and cur_b < fixed_bs:
                pad_n = fixed_bs - cur_b
                img0_in = torch.cat((img0, img0[-1:].expand(pad_n, -1, -1, -1)), dim=0).contiguous(
                    memory_format=torch.channels_last
                )
                img1_in = torch.cat((img1, img1[-1:].expand(pad_n, -1, -1, -1)), dim=0).contiguous(
                    memory_format=torch.channels_last
                )
                f0_in = torch.cat((f0, f0[-1:].expand(pad_n, -1, -1, -1)), dim=0).contiguous(
                    memory_format=torch.channels_last
                )
                f1_in = torch.cat((f1, f1[-1:].expand(pad_n, -1, -1, -1)), dim=0).contiguous(
                    memory_format=torch.channels_last
                )
                ts_in = torch.cat((ts, ts[-1:].expand(pad_n, -1, -1, -1)), dim=0).contiguous()
            else:
                img0_in = img0.contiguous(memory_format=torch.channels_last)
                img1_in = img1.contiguous(memory_format=torch.channels_last)
                f0_in = f0.contiguous(memory_format=torch.channels_last)
                f1_in = f1.contiguous(memory_format=torch.channels_last)
                ts_in = ts.contiguous()

            if self._compiled_mode:
                try:
                    out = self._interp_mod(img0_in, img1_in, f0_in, f1_in, ts_in, base_grid)[:cur_b]
                except Exception as exc:
                    self._fallback_to_eager(exc)
                    out = self._eager_interp(
                        img0.contiguous(memory_format=torch.channels_last),
                        img1.contiguous(memory_format=torch.channels_last),
                        f0.contiguous(memory_format=torch.channels_last),
                        f1.contiguous(memory_format=torch.channels_last),
                        ts.contiguous(),
                        base_grid,
                    )
            else:
                out = self._eager_interp(img0_in, img1_in, f0_in, f1_in, ts_in, base_grid)
            return out.clamp_(0.0, 1.0)


def get_rife_runner(
    model_name: str,
    h: int,
    w: int,
    device: torch.device,
    compile_rife: bool = True,
) -> FastRIFERunner:
    sf = 1.0 if max(h, w) <= 2048 else 0.5
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    key = (model_name, sf, str(device), dtype, bool(compile_rife))
    runner = _RUNNER_CACHE.get(key)
    if runner is None:
        runner = FastRIFERunner(model_name, sf, device, dtype, compile_rife=compile_rife)
        _RUNNER_CACHE[key] = runner
    return runner
