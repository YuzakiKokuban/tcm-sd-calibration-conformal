"""Sequential overnight queue: 24-core detection TF-IDF -> 4B cal backfill -> 0.8B -> 2B -> 9B pure TCM-SD."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcm_sd_lab.training.full_support import atomic_json, read_json


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def run_step(name, cmd, env, queue_state, status_file, allow_auto_resume_dir=None, runtime_profile=None, config_path=None, critical=True):
    step_record = {
        "name": name,
        "command": [str(x) for x in cmd],
        "started_utc": now_utc(),
        "status": "running",
        "attempts": 0,
    }
    queue_state["current_step"] = name
    queue_state["steps"].append(step_record)
    atomic_json(status_file, queue_state)

    max_attempts = 3 if allow_auto_resume_dir is not None else 1
    current_cmd = list(cmd)

    for attempt in range(1, max_attempts + 1):
        step_record["attempts"] = attempt
        atomic_json(status_file, queue_state)
        print(f"\n=== [{now_utc()}] Starting {name} (attempt {attempt}/{max_attempts}) ===", flush=True)
        proc = subprocess.run(current_cmd, cwd=str(ROOT), env=env)
        if proc.returncode == 0:
            if allow_auto_resume_dir is not None:
                prog_path = allow_auto_resume_dir / "progress.json"
                if prog_path.exists():
                    prog = read_json(prog_path)
                    if prog.get("status") == "completed":
                        step_record["status"] = "completed"
                        step_record["completed_utc"] = now_utc()
                        atomic_json(status_file, queue_state)
                        return
                    if prog.get("status") == "stopped" and prog.get("reason") == "user_stop":
                        step_record["status"] = "user_stopped"
                        step_record["completed_utc"] = now_utc()
                        queue_state["status"] = "stopped_by_user"
                        atomic_json(status_file, queue_state)
                        raise SystemExit(0)
            else:
                step_record["status"] = "completed"
                step_record["completed_utc"] = now_utc()
                atomic_json(status_file, queue_state)
                return

        # Check if checkpoint exists for safe auto-resume after transient RAM/Windows lock pause
        if allow_auto_resume_dir is not None and attempt < max_attempts:
            latest = allow_auto_resume_dir / "checkpoints/latest.json"
            if latest.exists():
                print(f"[{now_utc()}] {name} paused/exited ({proc.returncode}); cooling down 20s and auto-resuming from verified checkpoint...", flush=True)
                time.sleep(20)
                current_cmd = [
                    str(ROOT / ".venv-train27/Scripts/python.exe"),
                    str(ROOT / "experiments/classifier/full_run.py"),
                    "--config",
                    str(config_path),
                    "--run-dir",
                    str(allow_auto_resume_dir),
                    "--runtime-profile",
                    str(runtime_profile),
                    "--resume",
                ]
                continue

        step_record["status"] = f"failed_exit_{proc.returncode}"
        step_record["completed_utc"] = now_utc()
        if not critical:
            print(f"[{now_utc()}] Non-critical step {name} exited with {proc.returncode}; continuing overnight GPU queue...", flush=True)
            atomic_json(status_file, queue_state)
            return
        queue_state["status"] = "failed"
        atomic_json(status_file, queue_state)
        raise SystemExit(proc.returncode or 1)


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    status_file = ROOT / "data/private/full-runs/overnight_queue_20261209.json"
    py = str(ROOT / ".venv-train27/Scripts/python.exe")

    base_env = os.environ.copy()
    cpu_env = {**base_env, "PYTHONPATH": str(ROOT / "src")}
    fla_env = {
        **base_env,
        "PYTHONPATH": f"{ROOT / 'experiments/kernel-probe/site'};{ROOT / 'src'}",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
        "WANDB_DISABLED": "true",
        "TOKENIZERS_PARALLELISM": "false",
    }

    # Clean incomplete 1-file baseline dir from earlier RAM dip if present
    stale_baseline = ROOT / "data/private/baseline-runs/tfidf-20261208T171420.475794Z"
    if stale_baseline.exists() and not (stale_baseline / "metrics.json").exists():
        shutil.rmtree(stale_baseline)

    queue_state = {
        "created_utc": now_utc(),
        "status": "running",
        "current_step": None,
        "steps": [],
    }
    atomic_json(status_file, queue_state)

    try:
        # 1. 24-core detection TF-IDF linear baselines (~5 min)
        run_step(
            "baseline_tfidf_detection_24core",
            [py, str(ROOT / "experiments/baseline/run.py"), "--config", str(ROOT / "configs/baseline_detection.json")],
            cpu_env,
            queue_state,
            status_file,
            critical=False,
        )

        # 2. Backfill calibration_predictions.npz on completed 4B detection+3072 bundle (~2 min)
        det4b_dir = ROOT / "data/private/full-runs/qwen35-4b-detection3072-20261207T014144.566882Z"
        if not (det4b_dir / "calibration_predictions.npz").exists():
            run_step(
                "backfill_4b_detection3072_calibration",
                [py, str(ROOT / "experiments/classifier/backfill_calibration_scores.py"), "--run-dir", str(det4b_dir)],
                fla_env,
                queue_state,
                status_file,
                critical=False,
            )

        # 3. Homologous Qwen3.5-0.8B pure TCM-SD detection+3072 (~1.5-2h)
        dir_08b = ROOT / "data/private/full-runs/qwen35-08b-detection3072-20261209"
        cfg_08b = ROOT / "configs/qwen35_08b_detection_3072.json"
        cmd_08b = [py, str(ROOT / "experiments/classifier/full_run.py"), "--config", str(cfg_08b),
                   "--run-dir", str(dir_08b), "--runtime-profile", "fla-micro4"]
        if (dir_08b / "checkpoints/latest.json").exists():
            cmd_08b.append("--resume")
        run_step("train_qwen35_08b_detection3072", cmd_08b, fla_env, queue_state, status_file,
                 allow_auto_resume_dir=dir_08b, runtime_profile="fla-micro4", config_path=cfg_08b)

        # 4. Homologous Qwen3.5-2B pure TCM-SD detection+3072 (~2.5-3.5h)
        dir_2b = ROOT / "data/private/full-runs/qwen35-2b-detection3072-20261209"
        cfg_2b = ROOT / "configs/qwen35_2b_detection_3072.json"
        cmd_2b = [py, str(ROOT / "experiments/classifier/full_run.py"), "--config", str(cfg_2b),
                  "--run-dir", str(dir_2b), "--runtime-profile", "fla-micro4"]
        if (dir_2b / "checkpoints/latest.json").exists():
            cmd_2b.append("--resume")
        run_step("train_qwen35_2b_detection3072", cmd_2b, fla_env, queue_state, status_file,
                 allow_auto_resume_dir=dir_2b, runtime_profile="fla-micro4", config_path=cfg_2b)

        # 5. Homologous Qwen3.5-9B pure TCM-SD detection+3072 (fla-micro1)
        dir_9b = ROOT / "data/private/full-runs/qwen35-9b-detection3072-20261209"
        cfg_9b = ROOT / "configs/qwen35_9b_detection_3072.json"
        cmd_9b = [py, str(ROOT / "experiments/classifier/full_run.py"), "--config", str(cfg_9b),
                  "--run-dir", str(dir_9b), "--runtime-profile", "fla-micro1"]
        if (dir_9b / "checkpoints/latest.json").exists():
            cmd_9b.append("--resume")
        run_step("train_qwen35_9b_detection3072", cmd_9b, fla_env, queue_state, status_file,
                 allow_auto_resume_dir=dir_9b, runtime_profile="fla-micro1", config_path=cfg_9b)

        queue_state["status"] = "completed"
        queue_state["current_step"] = None
        queue_state["completed_utc"] = now_utc()
        atomic_json(status_file, queue_state)
        print(f"\n=== [{now_utc()}] Overnight homologous queue completed! ===", flush=True)
    finally:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
