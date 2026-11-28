"""Export and validate the logo-family PathNet decoder for browser inference."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "web/sound-in-pieces/public/js/pathnet-logo.js"
FAMILY = "APHEX LOGO"
LATENT_RANGE = 0.28
MAX_ERROR = 0.001  # normalized control-point units, not millimeters


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def finite_array(value, shape, label):
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{label} must have finite shape {shape}, got {array.shape}")
    return array


def encode_half(array):
    with np.errstate(over="ignore"):
        half = np.ascontiguousarray(array, dtype="<f2")
    if not np.isfinite(half).all():
        raise ValueError("Nonfinite float16 browser weight")
    return base64.b64encode(half.tobytes()).decode("ascii")


def decode_half(encoded, shape):
    raw = base64.b64decode(encoded, validate=True)
    data = np.frombuffer(raw, dtype="<f2")
    if data.size != int(np.prod(shape)) or not np.isfinite(data).all():
        raise ValueError("Invalid browser weight array")
    return data.astype(np.float32).reshape(shape)


def model_arrays(decoder, reference):
    names = decoder["names"]
    if names.count(FAMILY) != 1 or len(names) != len(set(names)):
        raise ValueError("Expected unique decoder family names and one logo family")
    points, latent = decoder["points"], decoder["latent"]
    if type(points) is not int or type(latent) is not int or points <= 0 or latent <= 0:
        raise ValueError("Invalid decoder dimensions")
    emb = np.asarray(decoder["emb"], dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != len(names) or emb.shape[1] == 0 or not np.isfinite(emb).all():
        raise ValueError("Invalid family embedding table")
    layers = []
    width = emb.shape[1] + latent
    for i, layer in enumerate(decoder["layers"]):
        bias = np.asarray(layer["b"], dtype=np.float32)
        if bias.ndim != 1 or not bias.size or not np.isfinite(bias).all():
            raise ValueError(f"Invalid bias in layer {i}")
        weight = finite_array(layer["w"], (bias.size, width), f"Weight layer {i}")
        layers.append((weight, bias))
        width = bias.size
    if not layers or width != points * 2:
        raise ValueError("Decoder output must contain x/y for every control point")
    ref = reference["logo_control_points"]
    finite_array(ref, (points, 2), "Logo reference")
    return points, latent, emb[names.index(FAMILY)], layers, ref


def export_payload(decoder, reference):
    points, latent, embedding, layers, ref = model_arrays(decoder, reference)
    w, b = layers[0]
    # Accumulate in double precision before quantizing. This avoids differences
    # due to float32 BLAS reduction order across operating systems.
    fixed_bias = b.astype(np.float64) + w[:, :embedding.size].astype(np.float64) @ embedding.astype(np.float64)
    folded = [(w[:, embedding.size:], fixed_bias)] + layers[1:]
    return {
        "N": points, "Z": latent, "range": LATENT_RANGE,
        "layers": [
            {"i": int(w.shape[1]), "o": int(w.shape[0]), "w": encode_half(w), "b": encode_half(b)}
            for w, b in folded
        ],
        "ref": ref,
    }


def infer(samples, layers):
    # Browser accumulates in JS Number and writes each layer to Float32Array.
    x = np.asarray(samples, dtype=np.float32)
    for i, (w, b) in enumerate(layers):
        y = x.astype(np.float64) @ w.astype(np.float64).T + b.astype(np.float64)
        if i < len(layers) - 1:
            y = y / (1 + np.exp(-np.clip(y, -700, 700)))
        x = y.astype(np.float32)
    return x


def validate_payload(decoder, reference, payload):
    points, latent, embedding, layers, ref = model_arrays(decoder, reference)
    if payload["N"] != points or payload["Z"] != latent or payload["range"] != LATENT_RANGE or payload["ref"] != ref:
        raise ValueError("Browser decoder metadata or reference disagrees with source")
    if len(payload["layers"]) != len(layers):
        raise ValueError("Browser layer count differs from source")
    browser = []
    width = latent
    for layer, (source_w, _) in zip(payload["layers"], layers):
        if layer["i"] != width or layer["o"] != source_w.shape[0]:
            raise ValueError("Browser decoder dimensions do not match source")
        width = layer["o"]
        browser.append((decode_half(layer["w"], (layer["o"], layer["i"])), decode_half(layer["b"], (layer["o"],))))
    rng = np.random.default_rng(42)
    z = np.vstack([
        np.zeros((1, latent)), np.full((1, latent), -LATENT_RANGE),
        np.full((1, latent), LATENT_RANGE),
        rng.uniform(-LATENT_RANGE, LATENT_RANGE, (64, latent)),
    ]).astype(np.float32)
    full_input = np.concatenate([np.broadcast_to(embedding, (len(z), embedding.size)), z], axis=1)
    original = infer(full_input, layers)
    decoded = infer(z, browser)
    error = np.abs(original - decoded)
    report = {
        "samples": len(z), "control_points": points, "latent_dimensions": latent,
        "maximum_error": float(error.max()), "rms_error": float(np.sqrt(np.mean(error**2))),
        "limit": MAX_ERROR,
    }
    if not np.isfinite(error).all() or report["maximum_error"] > MAX_ERROR:
        raise ValueError(f"Browser quantization error exceeds limit: {report}")
    return report


def serialize(payload):
    return "window.PATHNET_LOGO=" + json.dumps(payload, separators=(",", ":"), allow_nan=False) + ";\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate exact committed browser output without writing")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    decoder = read_json(ROOT / "pathnet/decoder.json")
    reference = read_json(ROOT / "pathnet/reference.json")
    payload = export_payload(decoder, reference)
    report = validate_payload(decoder, reference, payload)
    content = serialize(payload)
    if args.check:
        if not args.output.is_file() or args.output.read_text(encoding="utf-8") != content:
            print("Stale browser decoder:", args.output)
            return 1
    else:
        if not args.output.is_file() or args.output.read_text(encoding="utf-8") != content:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temp = args.output.with_suffix(".js.tmp")
            temp.write_text(content, encoding="utf-8", newline="\n")
            temp.replace(args.output)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
