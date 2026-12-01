"""Score a trained run at several microphone gains.

The clean test accuracy can look the same for every method. This rescales the
test clips quieter and louder, then runs the same loudness method the model
was trained with. A method that is doing its job should hold accuracy across
the sweep. The existing baseline (no amplitude_norm in kws_tf.json) is scored
with the gain left as-is.

Usage (from the repo root, with processed/ wavs and a finished run):

    python normalization/gain_sweep.py --run-dir runs/norm_rms
    python normalization/gain_sweep.py --run-dir runs/baseline_v2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from config import PROCESSED_DIR, load_config  # noqa: E402
from mfcc import make_frontend  # noqa: E402
from mfcc_tf import MFCCParams  # noqa: E402
from normalization.methods import wrap_frontend  # noqa: E402
from train_tf import _load_waveform  # noqa: E402


def _method(meta: dict) -> tuple[str, dict]:
    block = meta.get("amplitude_norm") or {}
    if isinstance(block, str):
        return block, {}
    return str(block.get("method", "none")), block


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True,
                    help="Folder with kws_tf.keras and kws_tf.json (e.g. runs/norm_rms)")
    ap.add_argument("--data-dir", default=str(PROCESSED_DIR))
    ap.add_argument("--gains", default="-12,-6,0,6,12",
                    help="Comma-separated gain steps in dB applied before the normalizer.")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    meta = json.loads((run_dir / "kws_tf.json").read_text())
    keras_path = run_dir / "kws_tf.keras"
    if not keras_path.is_file():
        raise SystemExit(f"missing {keras_path}")

    method, overrides = _method(meta)
    cfg = load_config()
    dsp = meta.get("dsp") or {}
    if dsp.get("backend") and dsp["backend"] != "pcen":
        cfg.setdefault("dsp", {})
        cfg["dsp"]["backend"] = dsp["backend"]
        if dsp.get("window"):
            cfg["dsp"]["window"] = dsp["window"]
    p = MFCCParams(cfg)
    if int(meta["mfcc"]["num_frames"]) != p.num_frames:
        raise SystemExit(
            f"frame count mismatch: json={meta['mfcc']['num_frames']} config={p.num_frames}"
        )
    _, frontend = make_frontend(cfg, p=p)
    frontend = wrap_frontend(frontend, p, method, cfg, overrides=overrides or None)

    labels = list(meta["labels"])
    root = Path(args.data_dir)
    files: list[Path] = []
    ys: list[int] = []
    for i, label in enumerate(labels):
        for wav in sorted((root / label).glob("test_*.wav")):
            files.append(wav)
            ys.append(i)
    if not files:
        raise SystemExit(f"no test_*.wav under {root}/<label>/ — run prepare_hf_v2.py first")
    y = np.asarray(ys, dtype=np.int64)
    print(f"[sweep] {run_dir.name}  method={method}  test_clips={len(files)}")

    wavs = np.stack([
        _load_waveform(path, p.n_samples, tgt_sr=p.sample_rate) for path in files
    ]).astype(np.float32)

    import tensorflow as tf
    model = tf.keras.models.load_model(keras_path, compile=False)
    mean = float(meta["feature_norm"]["mean"])
    std = float(meta["feature_norm"]["std"])

    print(f"{'gain_dB':>8}  {'accuracy':>8}")
    for gain_db in (float(g) for g in args.gains.split(",")):
        scale = float(10.0 ** (gain_db / 20.0))
        scaled = np.clip(wavs * np.float32(scale), -1.0, 1.0)
        chunks = []
        for start in range(0, len(scaled), args.batch):
            chunks.append(frontend(scaled[start:start + args.batch]))
        feats = np.concatenate(chunks, axis=0)
        feats = ((feats - mean) / std).astype(np.float32)[..., None]
        pred = model.predict(feats, batch_size=256, verbose=0)
        acc = float((pred.argmax(axis=1) == y).mean())
        print(f"{gain_db:8.1f}  {acc:8.4f}")


if __name__ == "__main__":
    main()
