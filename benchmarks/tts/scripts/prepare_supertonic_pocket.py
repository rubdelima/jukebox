"""Download only exact official assets; never instantiate a speech model.

Run with Pocket's isolated Python (4.0.1 package supplies pinned config templates).
Writes local Pocket configs so inference never probes gated/HF endpoints.
"""
import argparse
import hashlib
import importlib.resources
import json
from pathlib import Path
import re
import urllib.request


def fetch(repo, revision, remote, target):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{remote}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        partial = target.with_suffix(target.suffix + ".part")
        print(f"Downloading {repo}/{remote}", flush=True)
        with urllib.request.urlopen(url) as source, partial.open("wb") as out:
            while block := source.read(1024 * 1024):
                out.write(block)
        partial.replace(target)
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return {"path": str(target), "url": url, "bytes": target.stat().st_size, "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("benchmarks/tts/models"))
    parser.add_argument("--model", choices=["all", "supertonic3", "pocket"], default="all")
    parser.add_argument("--include-24l", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = []
    if args.model in ("all", "supertonic3"):
        repo, rev = "supertone-oss-archive/supertonic-3", "aafc6e32416a594460b32413efc49d7fe4ce6d46"
        for filename in ["onnx/duration_predictor.onnx", "onnx/text_encoder.onnx", "onnx/vector_estimator.onnx",
                         "onnx/vocoder.onnx", "onnx/tts.json", "onnx/unicode_indexer.json", "voice_styles/M1.json"]:
            manifest.append(fetch(repo, rev, filename, root / "supertonic3" / filename))
    if args.model in ("all", "pocket"):
        from importlib.metadata import version
        if version("pocket-tts") != "4.0.1":
            raise RuntimeError("Pinned templates require pocket-tts==4.0.1")
        variants = ["portuguese", "english"] + (["portuguese_24l"] if args.include_24l else [])
        repo = "kyutai/pocket-tts-without-voice-cloning"
        voice_rev = "a7056f505a4a8ca72d8b5fb1440071d6f1a35739"
        for variant in variants:
            template = importlib.resources.files("pocket_tts").joinpath("config", variant + ".yaml").read_text()
            directory = root / "pocket" / variant
            weight_uri = re.search(r"^weights_path_without_voice_cloning: (.+)$", template, re.M).group(1)
            weight_remote, weight_rev = weight_uri.removeprefix("hf://" + repo + "/").split("@")
            token_uri = re.search(r"^    tokenizer_path: (.+)$", template, re.M).group(1)
            token_remote, token_rev = token_uri.removeprefix("hf://" + repo + "/").split("@")
            manifest.append(fetch(repo, weight_rev, weight_remote, directory / "model.safetensors"))
            manifest.append(fetch(repo, token_rev, token_remote, directory / "tokenizer.json"))
            voice = "rafael" if variant.startswith("portuguese") else "charles"
            manifest.append(fetch(repo, voice_rev, f"languages/{variant}/embeddings/{voice}.safetensors",
                                  directory / (voice + ".safetensors")))
            template = re.sub(r"^weights_path: .+$", "weights_path: " + json.dumps(str(directory / "model.safetensors")), template, flags=re.M)
            template = re.sub(r"^weights_path_without_voice_cloning: .+\n", "", template, flags=re.M)
            template = re.sub(r"^    tokenizer_path: .+$", "    tokenizer_path: " + json.dumps(str(directory / "tokenizer.json")), template, flags=re.M)
            (root / "pocket" / (variant + ".yaml")).write_text(template)
    output = root / (args.model + "-download-manifest.json")
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Verified {len(manifest)} files, {sum(x['bytes'] for x in manifest)} bytes; {output}")


if __name__ == "__main__":
    main()
