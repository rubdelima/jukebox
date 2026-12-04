"""Write portable ARM CPU reference configs and a conservative resource plan.

Local filesystem only: never connects to any device, installs or runs a model.
Run this script from the checkout on the target to resolve that user's paths.
"""
import argparse
import json
from pathlib import Path


def prepare(root, output, omni_model_dir=None):
    root = Path(root).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    reference = root / "benchmarks/tts/references/supertonic3_m1_pt_br.wav"
    provenance_path = reference.with_suffix(".json")
    if not reference.is_file() or not provenance_path.is_file():
        raise FileNotFoundError("Copy the fixed reference WAV + JSON into benchmarks/tts/references first")
    provenance = json.loads(provenance_path.read_text())
    provenance["source_file"] = str(reference)
    # Original workstation path is provenance history, not an execution path.
    original_file = provenance.pop("original_file", None)
    if original_file:
        provenance["original_artifact_name"] = Path(original_file).name
    transcript = provenance["transcript"]
    shared = {"reference_audio": str(reference), "reference_text": transcript,
              "reference_provenance": provenance, "seed": 42, "dtype": "float32"}
    if omni_model_dir is None:
        omni_model_dir = (Path.home() / ".cache/huggingface/hub/models--k2-fsa--OmniVoice/snapshots/"
                          "3fc979d1cd72492cd679c5ac2611e0d7ac047ba1")
    configurations = {
        "chatterbox-v3": {"python": str(root / "benchmarks/tts/.venvs/chatterbox/bin/python"),
                          "adapter": "benchmarks.tts.adapters.chatterbox",
                          "model_dir": str(root / "benchmarks/tts/models/chatterbox-v3"),
                          "options": {**shared, "quantization": "none"}},
        "omnivoice-int8": {"python": str(root / ".venv/bin/python"),
                           "adapter": "benchmarks.tts.adapters.omnivoice",
                           "model_dir": str(Path(omni_model_dir).expanduser().resolve()),
                           "options": {**shared, "quantization": "int8", "num_step": 32,
                                       "denoise": False, "postprocess_output": False,
                                       "preprocess_prompt": True}},
    }
    for model, config in configurations.items():
        config.update(id=model, device="cpu")
        (output / f"{model}.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    plan = {
        "execution_performed": False,
        "rule": "Run arm_reference_preflight.py before starting a fresh model process. Physical MemAvailable only; swap is not RAM capacity.",
        "warm_protocol": {"language": "pt-br", "scenario": "BASE", "measured_repetitions": 3,
                          "exclude_from_statistics": ["model loading", "reference preparation", "warmup"],
                          "note": "A warm-only report still requires a successful safe model load first."},
        "models": {
            "chatterbox-v3": {"notebook_observed_peak_rss_bytes": 7058518016,
                              "resource_status_on_4gb": "RESOURCE_BLOCKED_STOCK_LOADER",
                              "source_artifact": "chatterbox-v3_cpu_t4_smoke_e6c9789d.jsonl",
                              "reason": "Native FP32 loader retains T3 checkpoint state while copying into model; S3Gen allocations follow.",
                              "int8_t3": "Research only. Quantizing after the native FP32 load does not remove its initial peak; no validated low-memory loader or acoustic result is provided."},
            "omnivoice-int8": {"notebook_observed_peak_rss_bytes": 7394656256,
                               "resource_status_on_4gb": "RESOURCE_BLOCKED_FRESH_LOAD_PENDING_LOW_MEMORY_PATH",
                               "source_artifact": "omnivoice-int8_cpu_t4_smoke_7feca0a7.jsonl",
                               "reason": "Current adapter loads FP32 primary model/codec before transformer conversion; transient peak is not the packed steady-state footprint.",
                               "resident_api_alternative": "Root will measure the user's already-loaded INT8 API without unloading/reloading first. Verify runtime configuration, exclude reference preparation/first warmup, record swap and thermal state, stop at80C. Do not equate different API voice/reference/settings to notebook configuration automatically.",
                               "resident_api_warm_status": "PERMITTED_AFTER_RUNTIME_CONFIG_AND_THERMAL_CHECK",
                               "preflight_scope": "The memory gate below applies to fresh stock-loader processes, not an already-loaded resident API."}},
        "portability": {"chatterbox_cpu": "Official torch2.6.0+cpu and torchaudio2.6.0+cpu ARM64 Python3.12 wheels; use existing setup_chatterbox.sh only after resource review.",
                        "omnivoice": "Reuse target checkout .venv with CPU Torch2.8; never install notebook cu128 wheels on ARM.",
                        "required_assets": ["fixed reference WAV+JSON", "pinned model snapshots", "pkuseg archive and extracted text model for Chatterbox"],
                        "no_paths_in_config_require_workstation_username": True},
    }
    (output / "reference_resource_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--omni-model-dir", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "benchmarks/tts/configs/arm"
    prepare(args.root, output, args.omni_model_dir)
    print(f"Wrote portable configs and resource plan to {output}; no model executed")
