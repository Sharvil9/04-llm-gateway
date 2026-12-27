"""Demonstration failures and process ownership, without model downloads."""

import json
import os
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from devtools import demo, traffic_probe

ROOT = Path(__file__).resolve().parents[1]


def test_probe_failure_does_not_echo_private_child_output():
    marker = "synthetic-child-credential-do-not-print"
    statement = f"import sys; print({marker!r}); sys.stderr.write({marker!r}); raise RuntimeError()"
    with pytest.raises(demo.DemoError) as failure:
        demo.run_probe("timeit", "-n", "1", "-r", "1", statement)
    assert marker not in str(failure.value)


def test_probe_rejects_successful_process_with_non_json_output():
    with pytest.raises(demo.DemoError):
        demo.run_probe("timeit", "-n", "1", "-r", "1", "pass")


def test_wrong_observed_http_status_cannot_be_reported_as_passed():
    report = {
        "real_model_inference": False,
        "checks": {
            "unauthorized": 200,
            "invalid_stream": 422,
            "unknown_model": 404,
            "model_listing": 200,
            "completion": 200,
        },
    }
    with pytest.raises(demo.DemoError, match="authentication"):
        demo.rows_for("smoke", report)


def test_probe_subprocess_start_failure_is_reported(monkeypatch):
    def fail_start(*_args, **_kwargs):
        raise OSError("synthetic-private-environment-value")

    monkeypatch.setattr(demo.subprocess, "Popen", fail_start)
    with pytest.raises(demo.DemoError) as failure:
        demo.run_probe("devtools.smoke")
    assert "synthetic-private-environment-value" not in str(failure.value)


def test_existing_probe_port_conflict_preserves_the_other_listener(monkeypatch):
    with socket.socket() as occupied, socket.socket() as spare:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        spare.bind(("127.0.0.1", 0))
        ports = iter([occupied.getsockname()[1], spare.getsockname()[1]])
        spare.close()
        monkeypatch.setattr(traffic_probe, "free_port", lambda: next(ports))
        original = subprocess.Popen
        processes = []

        def start(*args, **kwargs):
            process = original(*args, **kwargs)
            processes.append(process)
            return process

        monkeypatch.setattr(traffic_probe.subprocess, "Popen", start)
        with pytest.raises(RuntimeError, match="exited before readiness"):
            with traffic_probe.servers("max_in_flight = 1\n"):
                pytest.fail("Conflicting backend port must not be accepted")
        assert processes and all(process.poll() is not None for process in processes)
        assert occupied.getsockname()[1] > 0


@pytest.mark.parametrize("interrupt", [False, True], ids=["timeout", "interrupt"])
def test_aborted_probe_cleans_up_its_descendant_listener(monkeypatch, interrupt):
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="demo-test-", dir=artifacts) as directory:
        observed = Path(directory) / "child.json"
        child = (
            "import json,os,socket,time; from pathlib import Path; "
            "s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(); "
            f"Path({str(observed)!r}).write_text(json.dumps([os.getpid(),s.getsockname()[1]])); "
            "time.sleep(60)"
        )
        parent = (
            "import subprocess,sys,time; "
            f"subprocess.Popen([sys.executable,'-c',{child!r}]); time.sleep(60)"
        )
        original_popen = demo.subprocess.Popen
        processes = []

        def start(*args, **kwargs):
            process = original_popen(*args, **kwargs)
            processes.append(process)
            if interrupt:
                communicate = process.communicate
                first_call = True

                def interrupted(*args, **kwargs):
                    nonlocal first_call
                    if first_call:
                        first_call = False
                        deadline = time.monotonic() + 2
                        while not observed.exists() and time.monotonic() < deadline:
                            time.sleep(0.01)
                        raise KeyboardInterrupt
                    return communicate(*args, **kwargs)

                monkeypatch.setattr(process, "communicate", interrupted)
            return process

        monkeypatch.setattr(demo.subprocess, "Popen", start)
        pid = None
        try:
            expected = KeyboardInterrupt if interrupt else demo.DemoError
            with pytest.raises(expected):
                demo.run_probe("timeit", "-n", "1", "-r", "1", parent, timeout=2)
            assert observed.exists(), "Descendant must be listening before abort"
            pid, port = json.loads(observed.read_text())
            assert processes and all(process.poll() is not None for process in processes)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                with socket.socket() as connection:
                    if connection.connect_ex(("127.0.0.1", port)) != 0:
                        break
                time.sleep(0.01)
            else:
                pytest.fail("Owned descendant kept its port after probe cleanup")
        finally:
            # A failing regression still cleans up only this test's owned group.
            for process in processes:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=3)
            if pid is None and observed.exists():
                pid, _ = json.loads(observed.read_text())
            if pid is not None:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_missing_semantic_assets_fail_without_starting_a_probe(monkeypatch, capsys):
    def forbidden_probe(*_args, **_kwargs):
        pytest.fail("Missing semantic prerequisites must be checked before services start")

    monkeypatch.setattr(demo, "run_probe", forbidden_probe)
    missing = ROOT / "artifacts/demo-test-missing-embedding-model"
    assert not missing.exists()
    assert demo.main(["--semantic", "--model-dir", str(missing)]) != 0
    output = capsys.readouterr()
    assert "PASS" not in output.out
    assert "semantic" in (output.out + output.err).lower()


def test_missing_optional_packages_are_reported_before_services_start(monkeypatch, capsys):
    def missing_package(name):
        raise demo.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(demo.importlib.metadata, "version", missing_package)
    monkeypatch.setattr(demo, "run_probe", lambda *_args, **_kwargs: pytest.fail("Probe started"))
    assert demo.main(["--semantic"]) == 1
    output = capsys.readouterr()
    assert "Missing optional packages numpy, onnxruntime, tokenizers" in output.err
    assert "uv sync --locked --extra semantic" in output.err
    assert "PASS" not in output.out


def test_optimized_parent_cannot_disable_probe_assertions(monkeypatch):
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    original = demo.subprocess.Popen
    environments = []

    def start(*args, **kwargs):
        environments.append(kwargs["env"])
        return original(*args, **kwargs)

    monkeypatch.setattr(demo.subprocess, "Popen", start)
    with pytest.raises(demo.DemoError):
        demo.run_probe("timeit", "-n", "1", "-r", "1", "assert False")
    assert environments and environments[0].get("PYTHONOPTIMIZE", "0") == "0"
