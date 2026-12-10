"""Resilient launcher for accelerated pure TCM-SD Qwen3.5-9B (fla-auto8) with automatic checkpoint resume."""
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcm_sd_lab.training.full_support import atomic_json, read_json


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    py = str(ROOT / ".venv-train27/Scripts/python.exe")
    run_dir = ROOT / "data/private/full-runs/qwen35-9b-auto8-detection3072-20261209"
    cfg_path = ROOT / "configs/qwen35_9b_detection_3072.json"
    status_path = ROOT / "data/private/full-runs/qwen35_9b_auto8_launcher.json"

    fla_env = {
        **os.environ,
        "PYTHONPATH": f"{ROOT / 'experiments/kernel-probe/site'};{ROOT / 'src'}",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
        "WANDB_DISABLED": "true",
        "TOKENIZERS_PARALLELISM": "false",
    }

    state = {"created_utc": now_utc(), "run_dir": str(run_dir), "status": "running", "attempts": []}
    atomic_json(status_path, state)

    try:
        for attempt in range(1, 5):
            cmd = [
                py,
                str(ROOT / "experiments/classifier/full_run.py"),
                "--config",
                str(cfg_path),
                "--run-dir",
                str(run_dir),
                "--runtime-profile",
                "fla-auto8",
            ]
            if (run_dir / "checkpoints/latest.json").exists():
                cmd.append("--resume")

            rec = {"attempt": attempt, "started_utc": now_utc(), "resumed": "--resume" in cmd}
            state["attempts"].append(rec)
            atomic_json(status_path, state)
            print(f"[{now_utc()}] Launching 9B fla-auto8 (attempt {attempt}/4, resume={rec['resumed']})...", flush=True)

            proc = subprocess.run(cmd, cwd=str(ROOT), env=fla_env)
            rec["exit_code"] = proc.returncode
            rec["ended_utc"] = now_utc()

            prog_file = run_dir / "progress.json"
            if prog_file.exists():
                prog = read_json(prog_file)
                if prog.get("status") == "completed":
                    state["status"] = "completed"
                    atomic_json(status_path, state)
                    print(f"[{now_utc()}] 9B fla-auto8 completed!", flush=True)
                    return
                if prog.get("status") == "stopped" and prog.get("reason") == "user_stop":
                    state["status"] = "stopped_by_user"
                    atomic_json(status_path, state)
                    return

            if (run_dir / "checkpoints/latest.json").exists() and attempt < 4:
                print(f"[{now_utc()}] Cooling down 20s before auto-resume...", flush=True)
                time.sleep(20)
                continue

            state["status"] = f"failed_exit_{proc.returncode}"
            atomic_json(status_path, state)
            raise SystemExit(proc.returncode or 1)
    finally:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
