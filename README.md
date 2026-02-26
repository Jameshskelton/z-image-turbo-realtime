# Realtime Z-Image-Turbo Skeleton (Gradio)

This project provides a realtime image-to-image app that:
- captures webcam frames in browser
- runs `Tongyi-MAI/Z-Image-Turbo` in a background worker
- renders side-by-side input/output in near real time

The app includes a mock fallback transform if model load/inference fails.

## Files

- `app.py`: Gradio UI + realtime frame scheduling (`latest-frame-wins`)
- `inference.py`: model engine skeleton + transform API
- `config.py`: runtime configuration dataclass
- `requirements.txt`: dependencies

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

Open: `http://localhost:7860`

## Runtime Behavior

- The engine loads `ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo")`.
- It attempts image-conditioned generation first (`image`, `strength` args).
- If your installed diffusers build exposes a different call signature, it falls back to prompt-only generation.
- If model invocation fails, mock mode is used to keep realtime streaming alive.

## Configure

Edit `config.py`:
- `model_id`: model checkpoint id
- `device`: `cuda` or `cpu`
- `dtype`: `float16` or `bfloat16`
- `width`/`height`: inference resolution
- defaults for prompt, steps, strength, and guidance

## Notes

- Queue strategy intentionally drops stale frames to preserve responsiveness.
- Use smaller resolution / fewer steps first, then tune for quality.
- If model load fails, app still runs in mock mode when `fallback_to_mock=True`.
