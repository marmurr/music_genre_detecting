from typing import List, Tuple
import math
import numpy as np
import librosa

def load_wav(
    wav_path: str,
    sr: int = 22050,
) -> Tuple[np.ndarray, int]:
    y, sr = librosa.load(wav_path, sr=sr, mono=True)
    return y, sr


def split_into_segments(
    y: np.ndarray,
    sr: int,
    segment_seconds: float,
) -> List[np.ndarray]:
    seg_len = int(segment_seconds * sr)

    if len(y) < seg_len:
        y = np.pad(y, (0, seg_len - len(y)), mode="constant")

    n_segments = math.ceil(len(y) / seg_len)
    segments: List[np.ndarray] = []

    for i in range(n_segments):
        start = i * seg_len
        end = start + seg_len
        seg = y[start:end]

        if len(seg) < seg_len:
            seg = np.pad(seg, (0, seg_len - len(seg)), mode="constant")

        segments.append(seg)

    return segments


def compute_basic_features(
    y: np.ndarray,
    sr: int,
) -> dict:
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    rms = librosa.feature.rms(y=y)
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)

    y_harm, y_perc = librosa.effects.hpss(y)
    harmony_rms = librosa.feature.rms(y=y_harm)
    perceptr_rms = librosa.feature.rms(y=y_perc)

    tempo = float(np.median(librosa.beat.tempo(y=y, sr=sr)))

    return {
        "chroma_mean": float(np.mean(chroma)),
        "chroma_var": float(np.var(chroma)),

        "rms_mean": float(np.mean(rms)),
        "rms_var": float(np.var(rms)),

        "spec_centroid_mean": float(np.mean(spec_cent)),
        "spec_centroid_var": float(np.var(spec_cent)),

        "spec_bw_mean": float(np.mean(spec_bw)),
        "spec_bw_var": float(np.var(spec_bw)),

        "rolloff_mean": float(np.mean(rolloff)),
        "rolloff_var": float(np.var(rolloff)),

        "zcr_mean": float(np.mean(zcr)),
        "zcr_var": float(np.var(zcr)),

        "harmony_mean": float(np.mean(harmony_rms)),
        "harmony_var": float(np.var(harmony_rms)),

        "perceptr_mean": float(np.mean(perceptr_rms)),
        "perceptr_var": float(np.var(perceptr_rms)),

        "tempo": tempo,
    }


def compute_mfcc_features(
    y: np.ndarray,
    sr: int,
    n_mfcc: int = 20,
) -> Tuple[List[float], List[float]]:

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

    mfcc_mean = [float(np.mean(mfcc[i])) for i in range(mfcc.shape[0])]
    mfcc_var = [float(np.var(mfcc[i])) for i in range(mfcc.shape[0])]

    return mfcc_mean, mfcc_var
