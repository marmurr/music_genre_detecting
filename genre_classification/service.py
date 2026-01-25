import os
import math
from typing import Optional, List, Any, Dict, Tuple

import numpy as np
import pandas as pd
import librosa

from .dto import GenreFeatureRow, FEATURE_COLUMNS
from .utils import load_wav, split_into_segments, compute_basic_features, compute_mfcc_features


class GenreService:
    def __init__(
        self,
        sr: int = 22050,
        segment_seconds: float = 3.0,
        model: Optional[Any] = None,
        scaler: Optional[Any] = None,
        label_encoder: Optional[Any] = None,
        feature_cols: Optional[List[str]] = None,  # из feature_cols.pkl
        drop_length: bool = True,
    ):
        self.sr = sr
        self.segment_seconds = segment_seconds

        self.model = model
        self.scaler = scaler
        self.label_encoder = label_encoder

        self.feature_cols = list(feature_cols) if feature_cols is not None else None
        self.drop_length = drop_length

    def _dto_to_flat_dict(self, row: GenreFeatureRow) -> dict:
        d = row.model_dump()
        mfcc_mean = d.pop("mfcc_mean", [])
        mfcc_var = d.pop("mfcc_var", [])

        mfcc_mean = (mfcc_mean + [0.0] * 20)[:20]
        mfcc_var = (mfcc_var + [0.0] * 20)[:20]

        for i in range(20):
            d[f"mfcc{i+1}_mean"] = float(mfcc_mean[i])
            d[f"mfcc{i+1}_var"] = float(mfcc_var[i])

        return d


    def transform(self, wav_path: str) -> Tuple[pd.DataFrame, np.ndarray]:
        y, sr = load_wav(wav_path, sr=self.sr)
        segments = split_into_segments(y, sr, self.segment_seconds)

        base_name = os.path.basename(wav_path)
        rows: List[dict] = []

        for i, seg in enumerate(segments):
            basic = compute_basic_features(seg, sr)
            mfcc_mean, mfcc_var = compute_mfcc_features(seg, sr, n_mfcc=20)

            row = GenreFeatureRow(
                filename=f"{base_name}__seg{i:03d}",
                length=float(self.segment_seconds),

                chroma_stft_mean=basic["chroma_mean"],
                chroma_stft_var=basic["chroma_var"],

                rms_mean=basic["rms_mean"],
                rms_var=basic["rms_var"],

                spectral_centroid_mean=basic["spec_centroid_mean"],
                spectral_centroid_var=basic["spec_centroid_var"],

                spectral_bandwidth_mean=basic["spec_bw_mean"],
                spectral_bandwidth_var=basic["spec_bw_var"],

                rolloff_mean=basic["rolloff_mean"],
                rolloff_var=basic["rolloff_var"],

                zero_crossing_rate_mean=basic["zcr_mean"],
                zero_crossing_rate_var=basic["zcr_var"],

                harmony_mean=basic["harmony_mean"],
                harmony_var=basic["harmony_var"],

                perceptr_mean=basic["perceptr_mean"],
                perceptr_var=basic["perceptr_var"],

                tempo=basic["tempo"],

                mfcc_mean=mfcc_mean,
                mfcc_var=mfcc_var,
            )

            rows.append(self._dto_to_flat_dict(row))


        df_feat = pd.DataFrame(rows).reindex(columns=FEATURE_COLUMNS, fill_value=0.0)

        if self.feature_cols is not None:
            X_df = df_feat[self.feature_cols].copy()
        else:
            X_df = df_feat.drop(columns=["filename"], errors="ignore")
            if self.drop_length:
                X_df = X_df.drop(columns=["length"], errors="ignore")

        X_df = X_df.astype(np.float32)

        if self.scaler is not None:
            X_scaled = self.scaler.transform(X_df.values)
        else:
            X_scaled = X_df.values

        return df_feat, X_scaled



    def predict(self, wav_path: str, return_details: bool = False) -> Dict[str, Any]:
        df_feat, X = self.transform(wav_path)

        if hasattr(self.model, "predict_proba"):
            per_seg_proba = self.model.predict_proba(X)
            mean_proba = per_seg_proba.mean(axis=0)
            class_id = int(np.argmax(mean_proba))
        else:
            pred = self.model.predict(X)
            if isinstance(pred, (list, np.ndarray)) and len(pred) > 1:
                values, counts = np.unique(pred, return_counts=True)
                class_id = int(values[np.argmax(counts)])
            else:
                class_id = int(pred[0]) if isinstance(pred, (list, np.ndarray)) else int(pred)
            per_seg_proba = None
            mean_proba = None

        if self.label_encoder is not None:
            genre = self.label_encoder.inverse_transform([class_id])[0]
        else:
            genre = class_id

        result: Dict[str, Any] = {
            "genre": genre,
            "class_id": class_id,
            "segments": int(X.shape[0]),
        }

        if mean_proba is not None:
            result["mean_proba"] = mean_proba

        if return_details:
            result["features_df"] = df_feat
            if per_seg_proba is not None:
                result["per_segment_proba"] = per_seg_proba

        return result
