from typing import Dict, List
from pydantic import BaseModel, ConfigDict, Field, field_validator
import math

FEATURE_COLUMNS: List[str] = (
    ["filename", "length"]
    + [
        "chroma_stft_mean", "chroma_stft_var",
        "rms_mean", "rms_var",
        "spectral_centroid_mean", "spectral_centroid_var",
        "spectral_bandwidth_mean", "spectral_bandwidth_var",
        "rolloff_mean", "rolloff_var",
        "zero_crossing_rate_mean", "zero_crossing_rate_var",
        "harmony_mean", "harmony_var",
        "perceptr_mean", "perceptr_var",
        "tempo",
    ]
    + [f"mfcc{i}_mean" for i in range(1, 21)]
    + [f"mfcc{i}_var" for i in range(1, 21)]
)

class GenreFeatureRow(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    filename: str
    length: float = Field(..., ge=0.0)

    chroma_stft_mean: float
    chroma_stft_var: float

    rms_mean: float
    rms_var: float

    spectral_centroid_mean: float
    spectral_centroid_var: float

    spectral_bandwidth_mean: float
    spectral_bandwidth_var: float

    rolloff_mean: float
    rolloff_var: float

    zero_crossing_rate_mean: float
    zero_crossing_rate_var: float

    harmony_mean: float
    harmony_var: float

    perceptr_mean: float
    perceptr_var: float

    tempo: float = Field(..., ge=0.0)

    mfcc_mean: List[float] = Field(..., min_length=20, max_length=20)
    mfcc_var: List[float] = Field(..., min_length=20, max_length=20)

    @field_validator("mfcc_mean", "mfcc_var")
    @classmethod
    def _validate_mfcc(cls, v: List[float]) -> List[float]:
        clean: List[float] = []
        for x in v:
            try:
                fx = float(x)
                if math.isnan(fx) or math.isinf(fx):
                    fx = 0.0
            except Exception:
                fx = 0.0
            clean.append(fx)

        if len(clean) > 20:
            clean = clean[:20]

        if len(clean) < 20:
            clean = clean + [0.0] * (20 - len(clean))

        return clean
