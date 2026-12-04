"""Warm-only PT benchmark of an already-loaded, owned local OmniVoice API.

Never loads/unloads a model or retries synthesis. A timeout or thermal limit
sends SIGTERM only to the validated API PID. Successful completion preserves it.
"""
import argparse
import csv
import datetime as dt
import io
import ipaddress
import json
import os
from pathlib import Path
import signal
import statistics
import threading
import time
from urllib.parse import urlparse
import wave

import httpx
import psutil

TEXT = "Hoje o dia está bonito, podemos preparar um café, colocar uma música tranquila e conversar sobre os nossos planos futuros."


def validate_health(health, model, threads, backend, linear_layers, embeddings):
    expected = {"model": model, "device": "cpu", "quantization": "int8",
                "resolved_dtype": "float32", "threads": threads,
                "quantization_backend": backend, "loaded": True, "busy": False,
                "quantized_linear_layers": linear_layers, "quantized_embeddings": embeddings}
    wrong = {k: {"expected": v, "actual": health.get(k)} for k, v in expected.items() if health.get(k) != v}
    if wrong:
        raise RuntimeError(f"Resident API preflight mismatch; no inference sent: {wrong}")


def summarize(rows):
    measured = [r for r in rows if not r["warmup"] and r["status"] == "PASS"]
    result = {"measured_successful_calls": len(measured), "loading_included": False,
              "warmup_included": False, "reference_preparation_included": False}
    for field in ("server_generation_s", "http_elapsed_s", "audio_duration_s", "rtf"):
        values = [r[field] for r in measured]
        result[field] = {"mean": statistics.mean(values), "stddev": statistics.stdev(values) if len(values) > 1 else 0,
                         "min": min(values), "max": max(values)} if values else None
    return result


def audio_duration(content):
    with wave.open(io.BytesIO(content), "rb") as wav:
        return wav.getnframes() / wav.getframerate(), wav.getframerate()


def proc_swap_bytes(status):
    for line in status.splitlines():
        if line.startswith("VmSwap:"):
            return int(line.split()[1]) * 1024
    return None


class OwnedAPI:
    def __init__(self, pid, port):
        self.process = psutil.Process(pid)
        self.pid = pid
        self.created = self.process.create_time()
        if self.process.uids().real != os.getuid():
            raise RuntimeError("Refusing API PID owned by another user")
        command = " ".join(self.process.cmdline())
        if not any(word in command for word in ("voice-server", "uvicorn", "jukebokx")):
            raise RuntimeError("PID command does not identify the Jukebokx API")
        family = [self.process, *self.process.children(recursive=True)]
        if not any(c.status == psutil.CONN_LISTEN and c.laddr.port == port
                   for proc in family for c in proc.net_connections(kind="inet")):
            raise RuntimeError("Requested API port is not owned by the specified PID tree")
        self.command = command
        self.signal_events = []
        self._signal_lock = threading.Lock()

    def terminate(self, reason):
        with self._signal_lock:
            if self.signal_events:
                return
            if self.process.is_running() and self.process.create_time() == self.created:
                if self.process.uids().real != os.getuid():
                    raise RuntimeError("API ownership changed; refusing signal")
                self.process.send_signal(signal.SIGTERM)
                self.signal_events.append({"signal": "SIGTERM", "pid": self.pid, "reason": reason,
                                           "time_utc": dt.datetime.now(dt.timezone.utc).isoformat()})


class Monitor:
    def __init__(self, owner, limit, interval=.2, minimum_available=64*1024*1024):
        self.owner, self.limit, self.interval = owner, limit, interval
        self.minimum_available = minimum_available
        self.records = []
        self.phase = "baseline"
        self.stop = threading.Event()
        self.thermal = threading.Event()
        self.memory = threading.Event()
        self.failed = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def snapshot(self):
        row = {"monotonic_s": time.perf_counter(), "phase": self.phase,
               "rss_bytes": 0, "process_swap_bytes": 0, "process_swap_available": True,
               "cpu_percent": 0.0, "temperatures_c": {}, "cpu_frequency_khz": {}}
        try:
            family = [self.owner.process, *self.owner.process.children(recursive=True)]
            for proc in family:
                try:
                    row["rss_bytes"] += proc.memory_info().rss
                    swap = proc_swap_bytes(Path(f"/proc/{proc.pid}/status").read_text())
                    if swap is not None:
                        row["process_swap_bytes"] += swap
                    else:
                        row["process_swap_available"] = False
                    row["cpu_percent"] += proc.cpu_percent(None)
                except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                    row["process_swap_available"] = False
        except psutil.NoSuchProcess:
            row["api_exited"] = True
        for path in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
            try:
                temperature = float(path.read_text().strip()) / 1000
                if -20 <= temperature <= 200:
                    row["temperatures_c"][path.parent.name] = temperature
            except (OSError, ValueError):
                pass
        for path in Path("/sys/devices/system/cpu").glob("cpufreq/policy*/scaling_cur_freq"):
            try:
                row["cpu_frequency_khz"][path.parent.name] = int(path.read_text().strip())
            except (OSError, ValueError):
                pass
        row["system_swap_used_bytes"] = psutil.swap_memory().used
        row["physical_available_bytes"] = psutil.virtual_memory().available
        return row

    def run(self):
        while not self.stop.is_set():
            try:
                row = self.snapshot()
                self.records.append(row)
                if self.guard(row):
                    break
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                self.failed.set()
                self.owner.terminate("resource_monitor_failure")
                break
            self.stop.wait(self.interval)

    def guard(self, row):
        if not row["temperatures_c"]:
            self.failed.set()
            self.owner.terminate("thermal_sensor_unavailable")
            return True
        if max(row["temperatures_c"].values()) >= self.limit:
            self.thermal.set()
            self.owner.terminate("thermal_limit")
            return True
        if row["physical_available_bytes"] < self.minimum_available:
            self.memory.set()
            self.owner.terminate("physical_memory_available_below_guard")
            return True
        return False

    def abort_requested(self):
        return self.thermal.is_set() or self.memory.is_set() or self.failed.is_set()


def phase_peak(records, phase):
    rows = [r for r in records if r["phase"] == phase]
    return {"peak_rss_bytes": max((r["rss_bytes"] for r in rows), default=None),
            "peak_process_swap_bytes": max((r["process_swap_bytes"] for r in rows), default=None),
            "peak_temperature_c": max((t for r in rows for t in r["temperatures_c"].values()), default=None),
            "samples": len(rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--model", default="k2-fsa/OmniVoice")
    parser.add_argument("--temperature-limit", type=float, default=80)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--expected-backend", default="onednn")
    parser.add_argument("--expected-linear-layers", type=int, default=196)
    parser.add_argument("--expected-embeddings", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--minimum-available-mib", type=float, default=64)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[3] / "benchmarks/arm")
    args = parser.parse_args(argv)
    parsed = urlparse(args.base_url)
    if parsed.scheme != "http" or not ipaddress.ip_address(parsed.hostname).is_loopback:
        parser.error("Only an HTTP loopback API is supported")
    if args.temperature_limit > 80 or args.temperature_limit <= 0:
        parser.error("Thermal limit must be above0 and at most80C")
    if not 4 <= args.steps <= 64 or not 0 < args.timeout <= 600 or args.minimum_available_mib < 64:
        parser.error("Steps must be4..64, timeout0..600s, minimum physical available RAM at least64MiB")
    owner = OwnedAPI(args.pid, parsed.port or 80)
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    args.output.mkdir(parents=True, exist_ok=True)
    audio_dir = args.output / "audio"
    audio_dir.mkdir(exist_ok=True)
    monitor = Monitor(owner, args.temperature_limit, minimum_available=int(args.minimum_available_mib*1024*1024))
    payload = {"text": TEXT, "language": "pt", "instruct": "male, young adult, low pitch",
               "num_step": args.steps, "seed": 42, "speed": 1.0, "stabilize_voice": True,
               "denoise": False, "postprocess_output": False}
    rows = []
    report = {"run_id": run_id, "model": args.model, "pid": args.pid,
              "pid_create_time": owner.created, "command": owner.command,
              "request": payload, "status": "FAIL_PREFLIGHT", "calls": rows,
              "scope": "already-resident CPUINT8 API, warm-only PTBASE; no fresh load, no retries",
              "audio_encoding": "API-returned WAV bytes preserved unchanged; API uses PCM16",
              "temperature_limit_c": args.temperature_limit, "sampling_interval_s": .2,
              "minimum_physical_available_bytes": monitor.minimum_available,
              "memory_guard_note": "0.2s reactive guard; swap is recorded separately and never counted as available physical RAM"}
    headers = {"Authorization": "Bearer " + os.environ["JUKEBOKX_API_KEY"]} if os.environ.get("JUKEBOKX_API_KEY") else {}
    try:
        with httpx.Client(base_url=args.base_url, headers=headers, timeout=args.timeout, trust_env=False,
                          transport=httpx.HTTPTransport(retries=0)) as client:
            def health():
                response = client.get("/health", timeout=5)
                response.raise_for_status()
                data = response.json()
                validate_health(data, args.model, args.threads, args.expected_backend,
                                args.expected_linear_layers, args.expected_embeddings)
                return data
            report["health_before"] = health()
            report["baseline"] = monitor.snapshot()
            if not report["baseline"]["temperatures_c"]:
                raise RuntimeError("No readable thermal sensor; refusing unmonitored inference")
            if monitor.guard(report["baseline"]):
                raise RuntimeError("Baseline failed thermal or physical-memory guard; no inference sent")
            monitor.thread.start()
            for index in range(4):
                if monitor.abort_requested():
                    raise RuntimeError("Resource guard stopped benchmark before request")
                health()  # A loaded=false API never receives synthesis from this script.
                phase = "warmup" if index == 0 else f"measured-{index}"
                monitor.phase = phase
                started = time.perf_counter()
                row = {"index": index, "warmup": index == 0, "phase": phase, "status": "FAIL"}
                rows.append(row)
                try:
                    response = client.post("/v1/audio/speech", json=payload)
                    row["http_elapsed_s"] = time.perf_counter() - started
                    response.raise_for_status()
                except httpx.TimeoutException:
                    row["http_elapsed_s"] = time.perf_counter() - started
                    owner.terminate("client_timeout_server_may_still_be_running")
                    raise
                except httpx.RequestError:
                    owner.terminate("connection_failure_server_work_state_unknown")
                    raise
                duration, rate = audio_duration(response.content)
                generation = float(response.headers["x-generation-seconds"])
                reference = float(response.headers["x-reference-seconds"])
                path = audio_dir / f"omnivoice-resident_{run_id}_{phase}.wav"
                path.write_bytes(response.content)
                row.update(server_generation_s=generation, reference_preparation_s=reference,
                           server_generation_excluding_reference_s=max(0, generation-reference),
                           audio_duration_s=duration, sample_rate=rate, rtf=generation/duration,
                           server_headers={k: v for k, v in response.headers.items() if k.startswith("x-")},
                           audio=str(path.resolve()))
                if monitor.abort_requested():
                    raise RuntimeError("Resource guard stopped benchmark during inference")
                if index > 0 and reference > 0:
                    raise RuntimeError("Measured request prepared a new voice reference; warm-only protocol violated")
                row["status"] = "PASS"
                monitor.phase = "between_calls"
            report["health_after"] = health()
            report["status"] = "PASS"
    except Exception as exc:
        report["status"] = ("FAIL_THERMAL" if monitor.thermal.is_set() else
                            "FAIL_MEMORY_GUARD" if monitor.memory.is_set() else "FAIL")
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        monitor.stop.set()
        if monitor.thread.is_alive():
            monitor.thread.join(timeout=3)
        report["signals"] = owner.signal_events
        report["monitor_error"] = monitor.error
        report["api_alive_at_completion"] = owner.process.is_running()
        for row in rows:
            row.update(phase_peak(monitor.records, row["phase"]))
        report["summary"] = summarize(rows)
        report["warmup_resource_peak"] = phase_peak(monitor.records, "warmup")
        report["measured_resource_peak"] = phase_peak(
            [{**r, "phase": "measured"} for r in monitor.records if r["phase"].startswith("measured-")], "measured")
        prefix = args.output / f"omnivoice-resident_{run_id}"
        prefix.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        prefix.with_suffix(".telemetry.jsonl").write_text("".join(json.dumps(r)+"\n" for r in monitor.records))
        csv_fields = ["index", "warmup", "status", "server_generation_s", "http_elapsed_s", "reference_preparation_s",
                      "audio_duration_s", "rtf", "peak_rss_bytes", "peak_process_swap_bytes", "peak_temperature_c", "audio"]
        with prefix.with_suffix(".csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=csv_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps({"status": report["status"], "report": str(prefix.with_suffix('.json')),
                          "summary": report["summary"]}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
