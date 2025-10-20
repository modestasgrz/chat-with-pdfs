import os
from types import SimpleNamespace


os.environ["GEMINI_API_KEY"] = "test-api-key"


def _embedder_for(
    dimension: int,
    overrides: dict[str, list[float]] | None = None,
) -> SimpleNamespace:
    overrides = dict(overrides or {})

    def encode(texts: list[str], convert_to_numpy: bool = True) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            if text in overrides:
                vectors.append(list(overrides[text]))
                continue
            seed = sum(ord(ch) for ch in text) % 97
            vectors.append([((seed + idx) % 10) / 10.0 for idx in range(dimension)])
        return vectors

    return SimpleNamespace(encode=encode)
