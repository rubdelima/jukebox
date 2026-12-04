"""Physical-memory gate for the current stock reference adapters; no model load."""
import argparse
import json
from pathlib import Path

OBSERVED_NOTEBOOK_PEAKS = {
    "chatterbox-v3": 7058518016,
    "omnivoice-int8": 7394656256,
}


def check(model, meminfo=None):
    if meminfo is None:
        meminfo = Path("/proc/meminfo").read_text()
    memory = {line.split(":", 1)[0]: int(line.split()[1]) * 1024
              for line in meminfo.splitlines() if line.startswith(("MemTotal:", "MemAvailable:"))}
    required = OBSERVED_NOTEBOOK_PEAKS[model]
    reserve = 512 * 1024 * 1024
    passed = memory.get("MemAvailable", 0) >= required + reserve
    return {"model": model, "status": "PASS_CONSERVATIVE_MEMORY_GATE" if passed else "RESOURCE_BLOCKED",
            "physical_total_bytes": memory.get("MemTotal"),
            "physical_available_bytes": memory.get("MemAvailable"),
            "notebook_observed_peak_rss_bytes": required, "safety_reserve_bytes": reserve,
            "swap_counted_as_capacity": False, "model_loaded": False,
            "scope": "Conservative gate from observed notebook stock-loader peak; not an ARM measurement or prediction of steady-state RAM",
            "next_action": "Proceed to setup/load only after reviewing runtime compatibility" if passed else
                           "Do not launch the stock loader. Record RESOURCE_BLOCKED or validate a separate lower-memory loader first."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=OBSERVED_NOTEBOOK_PEAKS)
    args = parser.parse_args()
    result = check(args.model)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"].startswith("PASS") else 2)
