from __future__ import annotations

import inspect
import zlib
from dataclasses import dataclass
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image

from config import AppConfig

try:
    import torch
except Exception:  # pragma: no cover - runtime dependency guard
    torch = None

try:
    from diffusers import ZImageImg2ImgPipeline
except Exception:  # pragma: no cover - runtime dependency guard
    ZImageImg2ImgPipeline = None

try:
    from diffusers import AutoPipelineForImage2Image
except Exception:  # pragma: no cover - runtime dependency guard
    AutoPipelineForImage2Image = None


@dataclass
class InferenceParams:
    prompt: str
    strength: float
    steps: int
    guidance_scale: float
    seed: int


class ZImageTurboEngine:
    """
    Z-Image-Turbo image-to-image inference engine.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._model = None
        self._load_error: Optional[str] = None
        self._signature_params: set[str] = set()
        self._image_arg_name: Optional[str] = None
        self._active_dtype_name: str = "uninitialized"
        self._attempted_float32_recovery = False
        self._last_warning: Optional[str] = None
        self._last_effective_strength: float = 0.0
        self._last_effective_seed: int = 0
        self._last_blend_alpha: float = 0.0
        self._last_target_size: tuple[int, int] = (0, 0)
        self._init_model()

    @property
    def is_ready(self) -> bool:
        return self._model is not None or self.config.fallback_to_mock

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def runtime_info(self) -> str:
        pipe_name = type(self._model).__name__ if self._model is not None else "unloaded"
        warning = f" | warn: {self._last_warning}" if self._last_warning else ""
        return (
            f"pipe={pipe_name} dtype={self._active_dtype_name} "
            f"size={self._last_target_size[0]}x{self._last_target_size[1]} "
            f"strength={self._last_effective_strength:.2f} blend={self._last_blend_alpha:.2f} "
            f"seed={self._last_effective_seed}{warning}"
        )

    def _dtype_candidates(self) -> list[tuple[str, Any]]:
        if torch is None:
            raise RuntimeError("torch is unavailable")

        requested = self.config.dtype.lower()
        if requested == "auto":
            # Avoid fp16 by default because Z-Image can produce black outputs in fp16.
            return [("bfloat16", torch.bfloat16), ("float32", torch.float32)]
        if requested == "bfloat16":
            return [("bfloat16", torch.bfloat16), ("float32", torch.float32)]
        if requested == "float16":
            return [("float16", torch.float16), ("float32", torch.float32)]
        if requested == "float32":
            return [("float32", torch.float32)]
        raise RuntimeError(f"Unsupported dtype: {self.config.dtype}")

    def _build_pipe(self, torch_dtype: Any) -> Any:
        if ZImageImg2ImgPipeline is not None:
            return ZImageImg2ImgPipeline.from_pretrained(
                self.config.model_id,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=False,
            )
        if AutoPipelineForImage2Image is not None:
            return AutoPipelineForImage2Image.from_pretrained(
                self.config.model_id,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=False,
            )
        raise RuntimeError("Missing diffusers image2image pipeline classes")

    def _capture_signature(self) -> None:
        if self._model is None:
            raise RuntimeError("Pipeline is not loaded")
        self._signature_params = set(inspect.signature(self._model.__call__).parameters.keys())
        self._image_arg_name = None
        for candidate in ("image", "init_image", "images"):
            if candidate in self._signature_params:
                self._image_arg_name = candidate
                break
        if self._image_arg_name is None:
            raise RuntimeError(
                "Loaded pipeline does not expose an image input parameter "
                f"(available: {sorted(self._signature_params)})"
            )

    def _load_with_dtype(self, dtype_name: str, dtype_value: Any) -> None:
        self._model = self._build_pipe(dtype_value)
        self._model = self._model.to(self.config.device)
        if hasattr(self._model, "enable_attention_slicing"):
            self._model.enable_attention_slicing()
        self._capture_signature()
        self._active_dtype_name = dtype_name
        self._load_error = None

    def _init_model(self) -> None:
        try:
            if torch is None:
                raise RuntimeError("Missing runtime dependency: torch")
            if ZImageImg2ImgPipeline is None and AutoPipelineForImage2Image is None:
                raise RuntimeError(
                    "Missing runtime dependency: diffusers.ZImageImg2ImgPipeline/"
                    "diffusers.AutoPipelineForImage2Image"
                )

            if self.config.device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

            load_errors: list[str] = []
            for dtype_name, dtype_value in self._dtype_candidates():
                try:
                    self._load_with_dtype(dtype_name, dtype_value)
                    return
                except Exception as exc:  # pragma: no cover - environment-specific
                    load_errors.append(f"{dtype_name}: {exc}")
                    self._model = None

            raise RuntimeError("No dtype could load the model. " + " | ".join(load_errors))
        except Exception as exc:  # pragma: no cover - runtime guard
            self._load_error = f"Model load failed: {exc}"
            self._model = None

    def transform(self, frame_bgr: np.ndarray, params: InferenceParams) -> np.ndarray:
        if frame_bgr is None:
            raise ValueError("frame_bgr is required")

        target_w, target_h = self._target_size_for_frame(frame_bgr)
        self._last_target_size = (target_w, target_h)
        resized = cv2.resize(
            frame_bgr,
            (target_w, target_h),
            interpolation=cv2.INTER_AREA,
        )

        if self._model is None:
            if self.config.fallback_to_mock:
                return self._mock_transform(resized, params)
            raise RuntimeError(self._load_error or "Z-Image-Turbo model is not loaded")

        try:
            out = self._run_real_inference(resized, params, target_w, target_h)
            out = self._apply_input_blend(input_bgr=resized, generated_bgr=out)
            if self._is_degenerate_image(out):
                recovered = self._recover_with_float32(resized, params)
                if recovered is not None:
                    return recovered
            return out
        except Exception:
            if self.config.fallback_to_mock:
                return self._mock_transform(resized, params)
            raise

    def _recover_with_float32(self, frame_bgr: np.ndarray, params: InferenceParams) -> Optional[np.ndarray]:
        if torch is None:
            return None
        if self._active_dtype_name == "float32" or self._attempted_float32_recovery:
            return None

        self._attempted_float32_recovery = True
        try:
            self._load_with_dtype("float32", torch.float32)
            self._last_warning = "Detected degenerate output; switched to float32"
            target_h, target_w = frame_bgr.shape[:2]
            recovered = self._run_real_inference(frame_bgr, params, target_w, target_h)
            return self._apply_input_blend(input_bgr=frame_bgr, generated_bgr=recovered)
        except Exception as exc:  # pragma: no cover - environment-specific
            self._last_warning = f"Float32 recovery failed: {exc}"
            return None

    def _run_real_inference(
        self,
        frame_bgr: np.ndarray,
        params: InferenceParams,
        target_w: int,
        target_h: int,
    ) -> np.ndarray:
        if torch is None:
            raise RuntimeError("torch is unavailable")
        if self._model is None or self._image_arg_name is None:
            raise RuntimeError("Pipeline not initialized for image-to-image")

        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_in = Image.fromarray(image_rgb)

        effective_strength = float(
            np.clip(
                params.strength,
                self.config.min_effective_strength,
                self.config.max_effective_strength,
            )
        )
        self._last_effective_strength = effective_strength

        kwargs: Dict[str, Any] = {self._image_arg_name: pil_in}
        if "prompt" in self._signature_params:
            kwargs["prompt"] = params.prompt
        if "negative_prompt" in self._signature_params and self.config.negative_prompt:
            kwargs["negative_prompt"] = self.config.negative_prompt
        if "strength" in self._signature_params:
            kwargs["strength"] = effective_strength
        if "num_inference_steps" in self._signature_params:
            kwargs["num_inference_steps"] = int(params.steps)
        if "guidance_scale" in self._signature_params:
            kwargs["guidance_scale"] = float(params.guidance_scale)
        if "generator" in self._signature_params:
            eff_seed = self._resolve_seed(frame_bgr, int(params.seed))
            kwargs["generator"] = torch.Generator(device=self.config.device).manual_seed(eff_seed)
        if "width" in self._signature_params:
            kwargs["width"] = int(target_w)
        if "height" in self._signature_params:
            kwargs["height"] = int(target_h)
        if "cfg_normalization" in self._signature_params:
            kwargs["cfg_normalization"] = False
        if "output_type" in self._signature_params:
            kwargs["output_type"] = "pil"

        with torch.inference_mode():
            output = self._model(**kwargs)

        if not hasattr(output, "images") or not output.images:
            raise RuntimeError("Pipeline returned no images")

        return self._to_bgr(output.images[0])

    def _resolve_seed(self, frame_bgr: np.ndarray, user_seed: int) -> int:
        if user_seed < 0:
            user_seed = 0

        if not self.config.mix_seed_with_input:
            self._last_effective_seed = int(user_seed)
            return int(user_seed)

        small = cv2.resize(frame_bgr, (24, 24), interpolation=cv2.INTER_AREA)
        frame_seed = int(zlib.adler32(small.tobytes()) & 0x7FFFFFFF)
        effective = int((user_seed ^ frame_seed) & 0x7FFFFFFF)
        self._last_effective_seed = effective
        return effective

    def _apply_input_blend(self, input_bgr: np.ndarray, generated_bgr: np.ndarray) -> np.ndarray:
        base = float(np.clip(self.config.input_blend, 0.0, 0.8))
        adaptive = float(np.clip(0.6 - self._last_effective_strength, 0.0, 0.4)) * 0.45
        alpha = float(np.clip(base + adaptive, 0.0, 0.75))
        self._last_blend_alpha = alpha
        if alpha <= 0.0:
            return generated_bgr
        return cv2.addWeighted(generated_bgr, 1.0 - alpha, input_bgr, alpha, 0.0)

    def _is_degenerate_image(self, image_bgr: np.ndarray) -> bool:
        mean_v = float(image_bgr.mean())
        std_v = float(image_bgr.std())
        return mean_v < 8.0 and std_v < 6.0

    def _target_size_for_frame(self, frame_bgr: np.ndarray) -> tuple[int, int]:
        in_h, in_w = frame_bgr.shape[:2]
        if in_h <= 0 or in_w <= 0:
            raise RuntimeError("Invalid input frame shape")

        side_cap = int(self.config.max_model_side)
        if self.config.enforce_strictly_less_than_max:
            side_cap -= 1
        if side_cap < 16:
            raise RuntimeError("max_model_side is too small")

        multiple = max(1, int(self.config.size_multiple))
        scale = min(side_cap / float(in_w), side_cap / float(in_h), 1.0)
        raw_w = max(1, int(np.floor(in_w * scale)))
        raw_h = max(1, int(np.floor(in_h * scale)))

        target_w = max(multiple, (raw_w // multiple) * multiple)
        target_h = max(multiple, (raw_h // multiple) * multiple)

        max_snapped = (side_cap // multiple) * multiple
        target_w = min(target_w, max_snapped)
        target_h = min(target_h, max_snapped)
        return target_w, target_h

    def _to_bgr(self, image_out: Any) -> np.ndarray:
        if isinstance(image_out, Image.Image):
            out_rgb = np.array(image_out.convert("RGB"))
            return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

        if torch is not None and isinstance(image_out, torch.Tensor):
            return self._to_bgr(image_out.detach().float().cpu().numpy())

        if isinstance(image_out, np.ndarray):
            arr = image_out
            if arr.ndim == 4:
                arr = arr[0]
            if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                arr = np.transpose(arr, (1, 2, 0))
            if arr.ndim != 3:
                raise RuntimeError(f"Unexpected image output shape: {arr.shape}")

            if arr.dtype != np.uint8:
                arr = arr.astype(np.float32)
                min_v = float(arr.min())
                max_v = float(arr.max())
                if min_v < 0.0:
                    arr = (arr + 1.0) / 2.0
                elif max_v > 1.5:
                    arr = arr / 255.0
                arr = np.clip(arr, 0.0, 1.0)
                arr = (arr * 255.0).astype(np.uint8)

            if arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=-1)
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
            if arr.shape[-1] != 3:
                raise RuntimeError(f"Unexpected channel count in output: {arr.shape}")

            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

        raise RuntimeError(f"Unsupported output image type: {type(image_out)!r}")

    def _mock_transform(self, frame_bgr: np.ndarray, params: InferenceParams) -> np.ndarray:
        img = frame_bgr.copy()
        edges = cv2.Canny(img, 80, 160)
        edges_color = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        blend = cv2.addWeighted(img, 0.70, edges_color, 0.30, 0)

        label = (
            "MOCK Z-Image-Turbo | "
            f"steps={params.steps} strength={params.strength:.2f} cfg={params.guidance_scale:.2f}"
        )
        cv2.rectangle(blend, (8, 8), (blend.shape[1] - 8, 44), (0, 0, 0), -1)
        cv2.putText(
            blend,
            label,
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return blend
