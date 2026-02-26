from __future__ import annotations

import time
from dataclasses import asdict
from typing import Optional, Tuple

import cv2
import gradio as gr
import numpy as np

from config import load_config
from inference import InferenceParams, ZImageTurboEngine


def build_app() -> gr.Blocks:
    cfg = load_config()
    engine = ZImageTurboEngine(cfg)

    with gr.Blocks(title="Z-Image-Turbo Realtime I2I") as demo:
        gr.Markdown("## Realtime Z-Image-Turbo (Side-by-Side)")
        gr.Markdown("Click Start to enable inference from webcam frames.")

        is_running = gr.State(False)

        with gr.Row():
            webcam = gr.Image(label="Webcam Input", sources=["webcam"], streaming=True, type="numpy")
            generated = gr.Image(label="Z-Image-Turbo Output", type="numpy")

        with gr.Row():
            prompt = gr.Textbox(label="Prompt", value=cfg.default_prompt)
            strength = gr.Slider(
                label="Denoise Strength (higher = less input preserved)",
                value=cfg.default_strength,
                minimum=0.0,
                maximum=1.0,
                step=0.01,
            )
            steps = gr.Slider(label="Steps", value=cfg.default_steps, minimum=1, maximum=20, step=1)
            guidance = gr.Slider(
                label="Guidance Scale",
                value=cfg.default_guidance_scale,
                minimum=0.0,
                maximum=10.0,
                step=0.1,
            )
            seed = gr.Number(label="Seed", value=cfg.default_seed, precision=0)

        with gr.Row():
            start_btn = gr.Button("Start")
            stop_btn = gr.Button("Stop")
            status = gr.Textbox(label="Status", value="Idle", interactive=False)

        gr.JSON(label="Runtime Config", value=asdict(cfg))

        def run_inference(
            frame: Optional[np.ndarray],
            p: str,
            s: float,
            st: int,
            gs: float,
            sd: float,
        ) -> Tuple[Optional[np.ndarray], str]:
            if frame is None:
                return None, "No webcam frame available yet."
            if not engine.is_ready:
                return None, f"Model not ready: {engine.load_error or 'unknown error'}"

            params = InferenceParams(
                prompt=p,
                strength=float(s),
                steps=int(st),
                guidance_scale=float(gs),
                seed=int(sd),
            )
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            try:
                t0 = time.perf_counter()
                out_bgr = engine.transform(frame_bgr, params)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

                out_mean = float(out_rgb.mean())
                out_std = float(out_rgb.std())
                if out_mean < 8.0 and out_std < 6.0:
                    return out_rgb, (
                        "Running but output is near black. "
                        f"{engine.runtime_info} | Try higher strength or change dtype to float32."
                    )

                return out_rgb, (
                    f"Running | Latency: {latency_ms:.1f} ms | "
                    f"mean={out_mean:.1f} std={out_std:.1f} | {engine.runtime_info}"
                )
            except Exception as exc:
                return None, f"Inference error: {exc}"

        def on_start(
            frame: Optional[np.ndarray],
            p: str,
            s: float,
            st: int,
            gs: float,
            sd: float,
        ) -> Tuple[bool, Optional[np.ndarray], str]:
            out, msg = run_inference(frame, p, s, st, gs, sd)
            return True, out, msg

        def on_stop() -> Tuple[bool, str]:
            return False, "Stopped."

        def on_webcam_stream(
            running: bool,
            frame: Optional[np.ndarray],
            p: str,
            s: float,
            st: int,
            gs: float,
            sd: float,
        ) -> Tuple[Optional[np.ndarray], str]:
            if not running:
                return None, "Idle. Click Start."
            return run_inference(frame, p, s, st, gs, sd)

        start_btn.click(
            fn=on_start,
            inputs=[webcam, prompt, strength, steps, guidance, seed],
            outputs=[is_running, generated, status],
        )
        stop_btn.click(fn=on_stop, outputs=[is_running, status])

        webcam.stream(
            fn=on_webcam_stream,
            inputs=[is_running, webcam, prompt, strength, steps, guidance, seed],
            outputs=[generated, status],
            show_progress="hidden",
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.queue(max_size=1).launch(server_name="0.0.0.0", server_port=7860)
