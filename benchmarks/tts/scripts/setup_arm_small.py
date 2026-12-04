"""Validate transferred assets and generate host-local PT-only configs.

No download, model construction, inference, or remote access. Invoked using an
installed isolated runtime by setup_arm_small.sh. Paths may differ from notebook.
"""
import argparse
import hashlib
import importlib.resources
import json
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def localize_pocket_config(template, directory):
    """Preserve official architecture/settings; replace only asset locations."""
    directory = Path(directory).resolve()
    template = re.sub(r"^weights_path: .+$", "weights_path: " + json.dumps(str(directory / "model.safetensors")), template, flags=re.M)
    template = re.sub(r"^weights_path_without_voice_cloning: .+\n", "", template, flags=re.M)
    template = re.sub(r"^    tokenizer_path: .+$", "    tokenizer_path: " + json.dumps(str(directory / "tokenizer.json")), template, flags=re.M)
    if "hf://" in template or "https://" in template:
        raise ValueError("Unexpected network asset reference in localized Pocket config")
    return template


def validate_assets(model_dir, manifest, selected, verify_sha256=False):
    checked = []
    for item in manifest["files"]:
        relative = Path(item["path"])
        if relative.parts[0] not in selected:
            continue
        path = model_dir / relative
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Missing/incomplete transferred asset: {path}; expected {item['bytes']} bytes")
        if verify_sha256:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
            if digest.hexdigest() != item["sha256"]:
                raise ValueError(f"Transferred asset hash mismatch: {path}")
        checked.append(str(relative))
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--model-dir", type=Path, help="Root containing supertonic3/ and pocket/")
    parser.add_argument("--output-dir", type=Path, help="Defaults to PROJECT_ROOT/benchmarks/tts/configs/arm")
    parser.add_argument("--only", choices=["all", "supertonic3", "pocket"], default="all")
    parser.add_argument("--verify-sha256", action="store_true")
    args = parser.parse_args()
    project = args.project_root.expanduser().resolve()
    benchmark = project / "benchmarks/tts"
    models = (args.model_dir.expanduser() if args.model_dir else benchmark / "models").resolve()
    output = (args.output_dir.expanduser() if args.output_dir else benchmark / "configs/arm").resolve()
    selected = ["supertonic3", "pocket"] if args.only == "all" else [args.only]
    manifest = json.loads((benchmark / "configs/arm-supertonic-pocket-assets.json").read_text())
    checked = validate_assets(models, manifest, selected, args.verify_sha256)
    output.mkdir(parents=True, exist_ok=True)
    for ident in selected:
        if ident == "pocket":
            from importlib.metadata import version
            if version("pocket-tts") != "4.0.1":
                raise ValueError("Pocket local YAML requires exact pocket-tts==4.0.1")
            template = importlib.resources.files("pocket_tts").joinpath("config", "portuguese.yaml").read_text()
            (models / "pocket/portuguese.yaml").write_text(localize_pocket_config(template, models / "pocket/portuguese"))
        config = {"id": ident, "adapter": f"benchmarks.tts.adapters.{ident}",
                  "model_dir": str(models / ident),
                  "python": str(benchmark / "envs" / ("arm-" + ident) / "bin/python"),
                  "device": "cpu", "options": {"languages": ["pt"]} if ident == "pocket" else {}}
        (output / (ident + ".json")).write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps({"configs": [str(output / (ident + '.json')) for ident in selected],
                      "validated_files": len(checked), "sha256_checked": args.verify_sha256,
                      "inference_performed": False}, indent=2))


if __name__ == "__main__":
    main()
