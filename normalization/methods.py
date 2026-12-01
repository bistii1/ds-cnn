"""Five ways to even out clip loudness before the keyword-spotting model.

Each method is applied to the waveform the network actually trains on, after
background-noise mixing. The same function has to be runnable on a captured
1-second buffer on the microcontroller.

    peak        Scale so the loudest sample sits near full scale.
    rms         Scale so the whole clip's average loudness is the target.
    active_rms  Same target, but measure loudness only on the speech frames.
    c0_max      Leave the audio alone. After MFCC, shift the loudness
                coefficient so the loudest frame of each clip lines up.
    pcen        Per-channel energy normalization. Replaces the log step
                inside the mel front-end. This one does not go through
                CMSIS arm_mfcc.

Waveform methods cap the boost at +20 dB so a near-silent clip is not turned
into amplified noise, and they keep the peak under full scale.
"""
from __future__ import annotations

import numpy as np

METHODS = ("none", "peak", "rms", "active_rms", "c0_max", "pcen")

# Peak target is -1 dBFS: close to full scale, with a little headroom.
PEAK_TARGET_DBFS = -1.0
# Average-loudness target. Matches audio.target_dbfs in config.yaml.
DEFAULT_TARGET_DBFS = -20.0
# Frames quieter than (loudest frame - this) are treated as silence.
DEFAULT_TRIM_TOP_DB = 30.0
# Do not multiply a clip by more than this. +20 dB covers a +/-12 dB mic
# mismatch with some room to spare, and still refuses to boost pure noise.
MAX_BOOST_DB = 20.0
# Hard ceiling after the gain, just under clipping.
PEAK_CEILING = 0.98
# Below this RMS the clip is treated as digital silence and left alone.
SILENCE_RMS = 1e-8

# Fixed PCEN settings from Wang et al., ICASSP 2017 (the published example,
# not the later trained-per-band version).
PCEN_S = 0.025
PCEN_ALPHA = 0.98
PCEN_DELTA = 2.0
PCEN_R = 0.5
PCEN_EPS = 1e-6

SUMMARIES = {
    "none": "No amplitude change.",
    "peak": "Scale each clip so its loudest sample is -1 dBFS. Boost capped at +20 dB.",
    "rms": "Scale each clip so its average loudness is -20 dBFS. Boost capped at +20 dB.",
    "active_rms": (
        "Scale each clip so the speech (frames within 30 dB of the loudest "
        "frame) averages -20 dBFS. Silence around a short word is ignored."
    ),
    "c0_max": (
        "After MFCC, shift the first coefficient so the loudest frame of "
        "each clip is at 0. Other coefficients stay as they are."
    ),
    "pcen": (
        "Replace log compression with per-channel energy normalization "
        "(s=0.025, alpha=0.98, delta=2, r=0.5). TensorFlow mel front-end, "
        "not CMSIS arm_mfcc."
    ),
}


def resolve_settings(cfg: dict | None = None, overrides: dict | None = None) -> dict:
    """Knobs for the waveform methods. Config wins over the defaults, then overrides."""
    audio = {}
    if cfg:
        audio = dict(cfg.get("audio") or {})
    settings = {
        "target_dbfs": float(audio.get("target_dbfs", DEFAULT_TARGET_DBFS)),
        "trim_top_db": float(audio.get("trim_top_db", DEFAULT_TRIM_TOP_DB)),
        "max_boost_db": float(audio.get("max_boost_db", MAX_BOOST_DB)),
        "peak_target_dbfs": float(audio.get("peak_target_dbfs", PEAK_TARGET_DBFS)),
        "peak_ceiling": float(audio.get("peak_ceiling", PEAK_CEILING)),
    }
    if overrides:
        for key in settings:
            if overrides.get(key) is not None:
                settings[key] = float(overrides[key])
    return settings


def norm_record(method: str, cfg: dict | None = None) -> dict:
    """JSON-ready description of the method, stored in kws_tf.json."""
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f"unknown amplitude norm '{method}' (use one of {METHODS})")
    record = {"method": method, "summary": SUMMARIES[method], **resolve_settings(cfg)}
    if method == "pcen":
        record["pcen"] = {
            "s": PCEN_S,
            "alpha": PCEN_ALPHA,
            "delta": PCEN_DELTA,
            "r": PCEN_R,
            "eps": PCEN_EPS,
        }
    return record


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _apply_gain(wav: np.ndarray, gain: float, peak_ceiling: float) -> np.ndarray:
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0.0 and peak * gain > peak_ceiling:
        gain = peak_ceiling / peak
    return np.clip(wav * np.float32(gain), -1.0, 1.0).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _active_mask(wav: np.ndarray, frame_length: int, frame_step: int,
                 trim_top_db: float) -> np.ndarray:
    """True for samples that belong to a frame within trim_top_db of the loudest frame."""
    n = len(wav)
    if n < frame_length or frame_length <= 0 or frame_step <= 0:
        return np.ones(n, dtype=bool)
    starts = np.arange(0, n - frame_length + 1, frame_step)
    idx = starts[:, None] + np.arange(frame_length)[None, :]
    rms = np.sqrt(np.mean(np.square(wav[idx], dtype=np.float64), axis=1) + 1e-20)
    db = 20.0 * np.log10(rms)
    keep = db >= (float(db.max()) - trim_top_db)
    mask = np.zeros(n, dtype=bool)
    for start in starts[keep]:
        mask[int(start):int(start) + frame_length] = True
    if not mask.any():
        mask[:] = True
    return mask


def normalize_waveform(wav: np.ndarray, method: str, frame_length: int, frame_step: int,
                       settings: dict) -> np.ndarray:
    """Return a gain-adjusted copy of one clip. `method` is peak, rms, or active_rms."""
    wav = np.asarray(wav, dtype=np.float32)
    method = method.lower()
    ceiling = float(settings["peak_ceiling"])
    max_gain = _db_to_lin(float(settings["max_boost_db"]))

    if method == "peak":
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak < SILENCE_RMS:
            return wav.copy()
        gain = min(_db_to_lin(float(settings["peak_target_dbfs"])) / peak, max_gain)
        return _apply_gain(wav, gain, ceiling)

    if method == "active_rms":
        ref = wav[_active_mask(wav, frame_length, frame_step,
                               float(settings["trim_top_db"]))]
    elif method == "rms":
        ref = wav
    else:
        raise ValueError(f"normalize_waveform does not handle '{method}'")

    rms = _rms(ref)
    if rms < SILENCE_RMS:
        return wav.copy()
    gain = min(_db_to_lin(float(settings["target_dbfs"])) / rms, max_gain)
    return _apply_gain(wav, gain, ceiling)


def normalize_c0_max(feats: np.ndarray) -> np.ndarray:
    """Shift coefficient 0 so each clip's loudest frame lands at 0.

    `feats` is (batch, frames, coeffs) or (frames, coeffs). Other coefficients
    are copied through unchanged.
    """
    single = feats.ndim == 2
    if single:
        feats = feats[None, ...]
    out = np.array(feats, dtype=np.float32, copy=True)
    shift = np.max(out[:, :, 0], axis=1, keepdims=True)
    out[:, :, 0] -= shift
    return out[0] if single else out


def _pcen(mel: np.ndarray) -> np.ndarray:
    """Paper PCEN on mel energy (batch, frames, bands).

    The smoother starts already adapted to the first frame, so a clip that
    opens on speech does not get a huge gain spike. s=0.025 is a slow
    smoother (about 40 frames, 0.8 s at a 20 ms hop) — that is the published
    example, and it is long relative to a 1 s command.
    """
    energy = np.asarray(mel, dtype=np.float64)
    smooth = np.empty_like(energy)
    smooth[:, 0] = energy[:, 0]
    keep = 1.0 - PCEN_S
    for t in range(1, energy.shape[1]):
        smooth[:, t] = keep * smooth[:, t - 1] + PCEN_S * energy[:, t]
    normalized = energy / np.power(PCEN_EPS + smooth, PCEN_ALPHA)
    compressed = np.power(normalized + PCEN_DELTA, PCEN_R) - (PCEN_DELTA ** PCEN_R)
    return compressed.astype(np.float32)


def pcen_mfcc(wavs: np.ndarray, p) -> np.ndarray:
    """(batch, samples) float waveform -> (batch, frames, num_mfcc) via PCEN.

    Framing, Hann window, FFT, and mel matrix match `mfcc_tf.waveform_to_mfcc`.
    The log is replaced by PCEN, then the same DCT the TF MFCC path uses.
    """
    import tensorflow as tf

    wavs = np.asarray(wavs, dtype=np.float32)
    if wavs.ndim == 1:
        wavs = wavs[None, :]
    frames = tf.signal.frame(
        tf.constant(wavs), frame_length=p.frame_length, frame_step=p.frame_step
    )
    window = tf.signal.hann_window(p.frame_length, periodic=True)
    spec = tf.abs(tf.signal.rfft(frames * window, fft_length=[p.fft_length]))
    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=p.num_mel_bins,
        num_spectrogram_bins=p.fft_length // 2 + 1,
        sample_rate=p.sample_rate,
        lower_edge_hertz=p.lower_hz,
        upper_edge_hertz=p.upper_hz,
    )
    mel = tf.matmul(tf.square(spec), mel_matrix).numpy()
    pcen = _pcen(mel)
    mfcc = tf.signal.mfccs_from_log_mel_spectrograms(tf.constant(pcen))
    out = mfcc[..., : p.num_mfcc].numpy().astype(np.float32)
    if out.shape[1] != p.num_frames:
        raise RuntimeError(
            f"PCEN produced {out.shape[1]} frames, expected {p.num_frames}"
        )
    return out


def wrap_frontend(frontend, p, method: str, cfg: dict | None = None,
                  overrides: dict | None = None):
    """Return a frontend with this amplitude method applied.

    `frontend(wavs) -> (batch, frames, coeffs)` is the project's MFCC
    (tf.signal or CMSIS). For `pcen` that callable is not used.
    """
    method = (method or "none").lower()
    if method not in METHODS:
        raise ValueError(f"unknown amplitude norm '{method}' (use one of {METHODS})")
    if method == "none":
        return frontend

    settings = resolve_settings(cfg, overrides)

    def wrapped(wavs: np.ndarray) -> np.ndarray:
        wavs = np.asarray(wavs, dtype=np.float32)
        if wavs.ndim == 1:
            wavs = wavs[None, :]
        if method in ("peak", "rms", "active_rms"):
            adjusted = np.empty_like(wavs)
            for i in range(len(wavs)):
                adjusted[i] = normalize_waveform(
                    wavs[i], method, p.frame_length, p.frame_step, settings
                )
            wavs = adjusted
        if method == "pcen":
            feats = pcen_mfcc(wavs, p)
        else:
            feats = np.asarray(frontend(wavs), dtype=np.float32)
        if method == "c0_max":
            feats = normalize_c0_max(feats)
        return feats

    return wrapped


def _self_check() -> None:
    """Check the gain math on a synthetic clip. Run: python normalization/methods.py"""
    settings = resolve_settings(None)
    n = 16000
    t = np.arange(n) / 16000.0
    tone = (0.05 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)

    def rms_db(x: np.ndarray) -> float:
        return 20.0 * np.log10(_rms(x) + 1e-12)

    def peak_db(x: np.ndarray) -> float:
        return 20.0 * float(np.log10(np.max(np.abs(x)) + 1e-12))

    peaked = normalize_waveform(tone, "peak", 480, 320, settings)
    # 0.05 peak is -26 dBFS; +20 dB cap lands at -6 dBFS, not all the way to -1.
    got = peak_db(peaked)
    if abs(got - (peak_db(tone) + MAX_BOOST_DB)) > 0.2:
        raise SystemExit(f"peak norm off: {got:.2f} dBFS")

    leveled = normalize_waveform(tone, "rms", 480, 320, settings)
    if abs(rms_db(leveled) - DEFAULT_TARGET_DBFS) > 0.2:
        raise SystemExit(f"rms norm off: {rms_db(leveled):.2f} dBFS")

    burst = np.zeros(n, dtype=np.float32)
    burst[4000:8000] = 0.2 * np.sin(2 * np.pi * 220.0 * t[4000:8000])
    mask = _active_mask(burst, 480, 320, settings["trim_top_db"])
    active = normalize_waveform(burst, "active_rms", 480, 320, settings)
    speech_db = rms_db(active[mask])
    if abs(speech_db - DEFAULT_TARGET_DBFS) > 0.2:
        raise SystemExit(f"active rms off: speech {speech_db:.2f} dBFS")
    if rms_db(active) > speech_db - 1.0:
        raise SystemExit("active rms ignored the surrounding silence")

    quiet = (1e-4 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    capped = normalize_waveform(quiet, "rms", 480, 320, settings)
    if abs(rms_db(capped) - (rms_db(quiet) + MAX_BOOST_DB)) > 0.3:
        raise SystemExit(f"boost cap off: {rms_db(capped):.2f}")

    zeros = np.zeros(n, dtype=np.float32)
    if np.any(normalize_waveform(zeros, "rms", 480, 320, settings)):
        raise SystemExit("silence was amplified")

    feats = np.arange(4 * 5 * 2, dtype=np.float32).reshape(4, 5, 2)
    shifted = normalize_c0_max(feats)
    if not np.allclose(shifted[:, :, 0].max(axis=1), 0.0):
        raise SystemExit("c0 max did not land on 0")
    if not np.allclose(shifted[:, :, 1], feats[:, :, 1]):
        raise SystemExit("c0 max changed the other coefficients")

    # Constant mel energy: the smoother stays put, and a 10x level change
    # should move PCEN only a little (alpha is 0.98, almost full AGC).
    steady = np.full((2, 49, 8), 3.0, dtype=np.float64)
    louder = steady * 10.0
    base = _pcen(steady)
    bumped = _pcen(louder)
    if base.shape != steady.shape or not np.isfinite(base).all():
        raise SystemExit("pcen output is not finite")
    move = float(np.max(np.abs(bumped - base)))
    if move > 0.05:
        raise SystemExit(f"pcen did not level a steady tone (moved {move:.3f})")

    print("[self-check] waveform methods, c0_max, and pcen formula ok")
    try:
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "src"))
        from mfcc_tf import MFCCParams
        cfg = {
            "audio": {"sample_rate": 16000, "clip_ms": 1000},
            "mfcc_reference": {
                "frame_length_ms": 30, "frame_stride_ms": 20,
                "num_filters": 48, "num_coefficients": 13,
                "fmin_hz": 20, "fmax_hz": 7600,
            },
        }
        params = MFCCParams(cfg)
        batch = np.stack([tone, tone * 0.25])
        feats = pcen_mfcc(batch, params)
        if feats.shape != (2, params.num_frames, params.num_mfcc) or not np.isfinite(feats).all():
            raise SystemExit(f"pcen shape/values bad: {feats.shape}")
        print(f"[self-check] pcen ok  shape={feats.shape}")
    except Exception as exc:
        print(f"[self-check] pcen skipped ({exc})")


if __name__ == "__main__":
    _self_check()
