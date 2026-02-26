from dataclasses import dataclass


@dataclass
class AppConfig:
    model_id: str = "Tongyi-MAI/Z-Image-Turbo"
    device: str = "cuda"
    dtype: str = "auto"
    max_model_side: int = 1024
    enforce_strictly_less_than_max: bool = True
    size_multiple: int = 16
    default_prompt: str = "cinematic portrait, high detail"
    negative_prompt: str = ""
    default_strength: float = 0.45
    default_steps: int = 9
    default_guidance_scale: float = 0.0
    default_seed: int = 42
    min_effective_strength: float = 0.2
    max_effective_strength: float = 0.6
    input_blend: float = 0.22
    mix_seed_with_input: bool = True
    max_queue_size: int = 1
    fallback_to_mock: bool = False


def load_config() -> AppConfig:
    # Keep this simple for the skeleton; swap for env/toml later.
    return AppConfig()
