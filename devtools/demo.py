"""Run the gateway's existing HTTP probes as one repeatable terminal demonstration."""

import argparse
import importlib.metadata
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from devtools.smoke import ROOT


class DemoError(RuntimeError):
    """A required demonstration check or prerequisite failed."""


def _stop_group(process: subprocess.Popen) -> None:
    """Reap the owned probe and remove descendants left after timeout or failure."""
    try:
        # Python probes use finally blocks to remove their temporary configs.
        os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    # A probe can exit before a child server finishes shutting down.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def run_probe(module: str, *arguments: str, timeout: float = 45.0) -> dict:
    """Run an existing JSON-reporting probe in its own process group."""
    if os.name != "posix":
        raise DemoError("The unified demo requires macOS or Linux process-group support.")
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GATEWAY_", "OLLAMA_")) and key != "PYTHONOPTIMIZE"
    }
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", module, *arguments],
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError:
        raise DemoError(f"{module} could not start.") from None
    try:
        try:
            stdout, _stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            raise DemoError(f"{module} exceeded its {timeout:g} second safety timeout.") from None
        if process.returncode != 0:
            raise DemoError(f"{module} failed with exit status {process.returncode}.")
        try:
            report = json.loads(stdout)
        except (ValueError, TypeError):
            raise DemoError(f"{module} did not return a valid JSON report.") from None
        if not isinstance(report, dict):
            raise DemoError(f"{module} did not return an object report.")
        return report
    finally:
        try:
            _stop_group(process)
        finally:
            process.stdout.close()
            process.stderr.close()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DemoError(message)


def rows_for(stage: str, report: dict) -> list[tuple[str, str, str, str, str]]:
    """Validate observed probe evidence and format scenario/HTTP/cache/call rows."""
    _require(report.get("real_model_inference") is False, "Expected simulated inference evidence.")
    try:
        if stage == "smoke":
            checks = report["checks"]
            expected = {
                "unauthorized": 401,
                "invalid_stream": 422,
                "unknown_model": 404,
                "model_listing": 200,
                "completion": 200,
            }
            _require(checks == expected, "HTTP forwarding/authentication checks differ.")
            return [
                ("Authenticated forwarding", "200", str(checks["completion"]), "--", "--"),
                ("Authentication rejected", "401", str(checks["unauthorized"]), "--", "--"),
                ("Streaming rejected", "422", str(checks["invalid_stream"]), "--", "--"),
                ("Unknown model rejected", "404", str(checks["unknown_model"]), "--", "--"),
            ]
        if stage == "cache":
            sequences, dispositions = report["client_cache_sequences"], report["cache_dispositions"]
            _require(
                sequences["client-a"] == ["MISS", "HIT", "HIT"]
                and sequences["client-b"] == ["MISS", "HIT"]
                and sequences["sampled_client-a"] == "BYPASS"
                and dispositions == {"MISS": 2, "HIT": 3, "BYPASS": 1}
                and report["actual_upstream_calls"] == 3
                and report["authenticated_successful_requests"] == 6
                and report["byte_identical_cache_replays"]
                and report["client_isolation_verified"]
                and report["backend_active_at_completion"] == 0,
                "Exact-cache replay/isolation accounting differs.",
            )
            _require(
                report["unauthorized_status"] == 401
                and report["unauthorized_backend_calls"] == 0
                and report["sampling_bypass_verified"],
                "Warm-cache authentication check failed.",
            )
            return [
                (
                    "Exact cache + tenant isolation",
                    "200 x6",
                    f"200 x{report['authenticated_successful_requests']}",
                    "/".join(sequences["client-a"]),
                    str(report["actual_upstream_calls"]),
                ),
                (
                    "Sampled request bypass",
                    "200",
                    "200",
                    sequences["sampled_client-a"],
                    "included above",
                ),
                (
                    "Warm-cache auth rejected",
                    "401",
                    str(report["unauthorized_status"]),
                    "--",
                    str(report["unauthorized_backend_calls"]),
                ),
            ]
        if stage == "traffic":
            quota, capacity = report["quota_scenario"], report["capacity_scenario"]
            counts = quota["client_status_counts"]
            _require(
                counts == {"client-a": {"200": 3, "429": 9}, "client-b": {"200": 2, "429": 10}}
                and quota["backend_calls"] == 5
                and quota["positive_retry_after"]
                and quota["client_isolation_verified"],
                "Client quota accounting differs.",
            )
            _require(
                capacity["overload_rejections"] == capacity["excess_requests"] == 20
                and capacity["configured_capacity"] == capacity["backend_peak_in_flight"] == 2
                and capacity["recovery_status"] == 200
                and capacity["backend_calls_before_release"] == 2
                and capacity["backend_calls_after_recovery"] == 3
                and capacity["gateway_metrics"]["gauges"]["inference_in_flight"] == 0,
                "Admission/recovery accounting differs.",
            )
            denied = sum(row.get("429", 0) for row in counts.values())
            return [
                ("Client quotas", "429 x19", f"429 x{denied}", "--", str(quota["backend_calls"])),
                (
                    "Inference capacity full",
                    "503 x20",
                    f"503 x{capacity['overload_rejections']}",
                    "--",
                    str(capacity["backend_calls_before_release"]),
                ),
                (
                    "Recovery after overload",
                    "200",
                    str(capacity["recovery_status"]),
                    "--",
                    str(
                        capacity["backend_calls_after_recovery"]
                        - capacity["backend_calls_before_release"]
                    ),
                ),
            ]
        if stage == "deadline":
            metrics = report["gateway_metrics"]
            _require(
                report["status"] == 504
                and report["fixture_chunks_sent"] >= 2
                and metrics["counts"]["upstream_attempts"] == 1
                and metrics["gauges"]["inference_in_flight"] == 0,
                "Backend deadline/permit cleanup check failed.",
            )
            return [
                (
                    "Backend deadline + cleanup",
                    "504",
                    str(report["status"]),
                    "--",
                    str(metrics["counts"]["upstream_attempts"]),
                )
            ]
        if stage == "semantic":
            _require(
                report["actual_local_embeddings"] is True,
                "Semantic demo requires actual local MiniLM embeddings.",
            )
            rows = report["request_observations"]
            dispositions = report["cache_dispositions"]
            _require(
                dispositions.get("SEMANTIC_HIT", 0) >= 1
                and any(
                    row["case"] == "germany_negative" and row["cache"] == "BYPASS" for row in rows
                )
                and report["requests"] == len(rows)
                and all(row["status"] == 200 for row in rows)
                and report["actual_upstream_calls"]
                == sum(row["cache"] in {"MISS", "BYPASS"} for row in rows),
                "Reviewed semantic reuse/bypass accounting differs.",
            )
            return [
                (
                    "MiniLM reviewed reuse + bypass",
                    f"200 x{report['requests']}",
                    f"200 x{len(rows)}",
                    f"SEMANTIC_HIT x{dispositions['SEMANTIC_HIT']}",
                    str(report["actual_upstream_calls"]),
                )
            ]
    except (KeyError, TypeError, ValueError):
        raise DemoError(f"{stage} report is incomplete or invalid.") from None
    raise DemoError("Unknown demonstration stage.")


def semantic_arguments(model_dir: Path, evaluation: Path) -> tuple[str, ...]:
    """Verify local optional prerequisites without loading/downloading models."""
    from llm_gateway.embeddings import (
        MODELS,
        EmbeddingArtifactError,
        fingerprint_for_model,
        verify_model_files,
    )

    model_dir, evaluation = (ROOT / model_dir).resolve(), (ROOT / evaluation).resolve()
    _require(
        model_dir.is_relative_to(ROOT) and evaluation.is_relative_to(ROOT),
        "Semantic model and evaluation must be inside this repository.",
    )
    missing = []
    for name in ("numpy", "onnxruntime", "tokenizers"):
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    _require(
        not missing,
        "Semantic demo unavailable. Missing optional packages "
        + ", ".join(missing)
        + ". Run uv sync --locked --extra semantic.",
    )
    required = [model_dir / "manifest.json", *(model_dir / name for name in MODELS["l3"].files)]
    absent = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    _require(
        not absent,
        "Semantic demo unavailable. Missing pinned L3 artifacts "
        + ", ".join(absent)
        + ". See the semantic setup instructions in README.md.",
    )
    try:
        spec, _ = verify_model_files(model_dir)
    except EmbeddingArtifactError:
        raise DemoError(
            "Semantic demo unavailable. Local embedding artifacts failed verification."
        ) from None
    _require(spec == MODELS["l3"], "Semantic demo requires the pinned MiniLM L3 model.")
    _require(evaluation.is_file(), "Semantic demo unavailable. Evaluation file is missing.")
    try:
        evidence = json.loads(evaluation.read_text())
        fingerprint_matches = evidence["model_fingerprint"] == fingerprint_for_model(model_dir)
    except (OSError, ValueError, KeyError, TypeError):
        raise DemoError("Semantic demo unavailable. Evaluation file is invalid.") from None
    _require(
        fingerprint_matches,
        "Semantic demo unavailable. Evaluation fingerprint differs from "
        "the local model/runtime. Run devtools.semantic_eval explicitly and pass its report "
        "with --evaluation; see README.md.",
    )
    return ("--model-dir", str(model_dir), "--evaluation", str(evaluation))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--semantic", action="store_true", help="Also run actual local MiniLM L3 reuse"
    )
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/embeddings/l3"))
    parser.add_argument("--evaluation", type=Path, default=Path("evaluation/l3_results.json"))
    args = parser.parse_args(argv)

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    previous_handler = signal.signal(signal.SIGTERM, interrupted)
    try:
        semantic = semantic_arguments(args.model_dir, args.evaluation) if args.semantic else ()
        stages = [
            ("smoke", "devtools.smoke"),
            ("cache", "devtools.cache_probe"),
            ("traffic", "devtools.traffic_probe"),
            ("deadline", "devtools.deadline_probe"),
        ]
        if args.semantic:
            stages.append(("semantic", "devtools.semantic_probe"))
        print(
            "Actual loopback HTTP | simulated LLM inference | generated temporary credentials",
            flush=True,
        )
        print(
            f"{'Scenario':34} {'Expected HTTP':14} {'Actual HTTP':14} {'Cache':24} Upstream calls",
            flush=True,
        )
        for stage, module in stages:
            report = run_probe(module, *(semantic if stage == "semantic" else ()))
            for name, expected, actual, cache, calls in rows_for(stage, report):
                print(f"PASS {name:29} {expected:14} {actual:14} {cache:24} {calls}", flush=True)
        print("PASS all required checks; owned temporary services stopped.")
        if args.semantic:
            print(
                "Semantic mode used actual pinned MiniLM L3 embeddings "
                "with simulated LLM responses."
            )
        return 0
    except DemoError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("FAIL demonstration interrupted; owned probe processes cleaned up.", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


if __name__ == "__main__":
    raise SystemExit(main())
