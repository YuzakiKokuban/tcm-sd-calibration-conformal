import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from experiments.classifier import monitor


class MonitorTests(unittest.TestCase):
    def serve(self, payload):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f'http://127.0.0.1:{server.server_port}/'

    def test_latest_progress_discovers_nested_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / 'old' / 'progress.json'
            current = root / 'pair' / 'control' / 'progress.json'
            for path, value, timestamp in ((old, {'run': 'old'}, 100), (current, {'run': 'control', 'global_step': 5300}, 200)):
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(value), encoding='utf-8')
                os.utime(path, (timestamp, timestamp))
            result = monitor.latest_progress(root)
            self.assertEqual(result['run'], 'control')
            self.assertEqual(result['global_step'], 5300)

    def test_empty_progress_directory_shows_waiting_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(monitor.latest_progress(Path(tmp))['status'], '等待训练启动')

    def test_tensorboard_ready_accepts_only_matching_project(self):
        with tempfile.TemporaryDirectory(prefix='monitor logs ') as tmp:
            logs = Path(tmp)
            url = self.serve({'logdir': str(logs)})
            self.assertTrue(monitor.tensorboard_ready(url, logs))
            with self.assertRaises(RuntimeError):
                monitor.tensorboard_ready(url, logs / 'other-project')

    def test_tensorboard_ready_rejects_unrelated_http_service(self):
        url = self.serve({'service': 'unrelated'})
        with self.assertRaises(RuntimeError):
            monitor.tensorboard_ready(url, Path('unused'))

    def test_tensorboard_ready_reports_not_listening(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), BaseHTTPRequestHandler)
        url = f'http://127.0.0.1:{server.server_port}/'
        server.server_close()
        self.assertFalse(monitor.tensorboard_ready(url, Path('unused')))

    def test_web_startup_timeout_stops_its_own_process(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'monitoring/tensorboard').mkdir(parents=True)
            child = subprocess.Popen([sys._base_executable, '-c', 'import time; time.sleep(60)'])
            try:
                with patch.object(monitor, 'ROOT', root), patch.object(monitor, 'tensorboard_ready', return_value=False), patch.object(monitor.subprocess, 'Popen', return_value=child):
                    with self.assertRaises(RuntimeError):
                        monitor.open_tensorboard(timeout=0)
                self.assertIsNotNone(child.poll())
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=5)

    def test_concurrent_web_launch_is_rejected(self):
        from unittest.mock import patch
        from tcm_sd_lab.training.full_support import RunLock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'monitoring/tensorboard').mkdir(parents=True)
            with RunLock(root / 'monitoring/tensorboard-launch.lock'), patch.object(monitor, 'ROOT', root), patch.object(monitor, 'tensorboard_ready', return_value=True), patch.object(monitor.webbrowser, 'open', return_value=True):
                with self.assertRaises(RuntimeError):
                    monitor.open_tensorboard()

    @unittest.skipUnless(os.name == 'nt' and (Path(__file__).resolve().parents[1] / '打开训练监控.cmd').exists(), 'Local Windows launcher not bundled')
    def test_double_click_entry_shows_menu_and_exits_without_shell_errors(self):
        script = Path(__file__).resolve().parents[1] / '打开训练监控.cmd'
        with tempfile.TemporaryDirectory(prefix='monitor menu ') as tmp:
            result = subprocess.run(['cmd.exe', '/d', '/c', str(script)], input='0\n', cwd=tmp,
                                    capture_output=True, encoding='utf-8', errors='replace', timeout=20)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, '')
        self.assertIn('[0] 退出', result.stdout)
        self.assertIn('请选择', result.stdout)

    @unittest.skipUnless(os.name == 'nt' and (Path(__file__).resolve().parents[1] / '打开训练监控.cmd').exists(), 'Local Windows launcher not bundled')
    def test_menu_can_select_terminal_after_invalid_input(self):
        script = Path(__file__).resolve().parents[1] / '打开训练监控.cmd'
        result = subprocess.run(['cmd.exe', '/d', '/c', str(script), '--menu', '--once'], input='invalid\n2\n',
                                capture_output=True, encoding='utf-8', errors='replace', timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, '')
        self.assertIn('请输入 1、2 或 0', result.stdout)
        self.assertIn('状态 / 阶段', result.stdout)
        self.assertIn('只读监控', result.stdout)

    def test_menu_selects_web_without_launching_terminal(self):
        from unittest.mock import patch
        with patch('builtins.input', return_value='1'):
            self.assertEqual(monitor.choose_monitor(), '1')

    @unittest.skipUnless(os.name == 'nt' and (Path(__file__).resolve().parents[1] / '打开训练监控.cmd').exists(), 'Local Windows launcher not bundled')
    def test_launcher_works_from_another_working_directory(self):
        script = Path(__file__).resolve().parents[1] / '打开训练监控.cmd'
        with tempfile.TemporaryDirectory(prefix='monitor launch ') as tmp:
            result = subprocess.run(['cmd.exe', '/d', '/c', str(script), '--help'], cwd=tmp,
                                    capture_output=True, encoding='utf-8', errors='replace', timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--web', result.stdout)
        self.assertIn('--once', result.stdout)

    def test_tensorboard_ready_bypasses_system_http_proxy_for_localhost(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            url = self.serve({'logdir': str(logs)})
            dead_proxy = {'HTTP_PROXY': 'http://127.0.0.1:1', 'http_proxy': 'http://127.0.0.1:1'}
            with patch.dict(os.environ, dead_proxy, clear=False):
                self.assertTrue(monitor.tensorboard_ready(url, logs))

    def test_latest_progress_prefers_running_experiment_over_newer_completed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / 'run_9b' / 'progress.json'
            done = root / 'run_4b' / 'progress.json'
            active.parent.mkdir(parents=True)
            done.parent.mkdir(parents=True)
            active.write_text(json.dumps({'run': 'qwen35-9b', 'status': 'running', 'global_step': 400}), encoding='utf-8')
            done.write_text(json.dumps({'run': 'qwen35-4b', 'status': 'completed', 'global_step': 12948}), encoding='utf-8')
            os.utime(active, (100, 100))
            os.utime(done, (300, 300))
            picked = monitor.latest_progress(root)
            self.assertEqual(picked['run'], 'qwen35-9b')

    def test_render_displays_dynamic_model_beijing_time_sliding_speed_wddm_alert_and_scoreboard(self):
        try:
            from rich.console import Console
        except ImportError:
            self.skipTest('optional dependency rich not installed')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / 'qwen35-9b-auto8-detection3072-20261209'
            run_dir.mkdir(parents=True)
            (run_dir / 'config.json').write_text(json.dumps({
                'model_path': 'models/Qwen3.5-9B',
                'runtime_profile': 'fla-auto8',
                'input_fields': ['chief_complaint', 'description', 'detection'],
                'max_sequence_length': 3072,
            }), encoding='utf-8')
            history_rows = [
                {'step': 10 + i, 'seconds': 2.2, 'loss': 1.8 - 0.02 * i, 'samples_per_second': 3.63}
                for i in range(10)
            ]
            (run_dir / 'history.jsonl').write_text('\n'.join(json.dumps(r) for r in history_rows), encoding='utf-8')
            data = {
                'run': run_dir.name,
                'status': 'running',
                'phase': 'train',
                'pid': os.getpid(),
                'total_epochs': 3,
                'train_records': 34526,
                'validation_records': 5914,
                'total_steps': 12948,
                'global_step': 400,
                'epoch': 0.0926,
                'samples_seen': 3200,
                'loss': 1.62,
                'gradient_norm': 14.3,
                'lr_lora': 1e-4,
                'lr_head': 5e-4,
                'seconds_per_step_ema': 14.0,
                'eta_training_seconds': 170000.0,
                'gpu_allocated_gib': 7.4,
                'gpu_peak_allocated_gib': 10.5,
                'gpu_peak_reserved_gib': 12.1,
                'available_ram_gib': 10.4,
                'last_update_utc': '2026-12-09T02:00:00+00:00',
                'checkpoint': 'step-00000400-abcd1234',
                'tensorboard_url': 'http://127.0.0.1:6006/',
                'validation': {'accuracy': 0.8289, 'macro_f1': 0.4947, 'nll': 0.8812, 'predicted_classes': 125},
            }
            gpu_hw = {'used_mib': 15500.0, 'total_mib': 16303.0, 'util_pct': 99.0, 'power_w': 95.0, 'temp_c': 44.0}
            scoreboard = [
                {'name': 'Qwen3.5-4B (det+3072)', 'status': 'completed', 'progress': '100.0%', 'accuracy': '82.89%', 'macro_f1': '49.47%', 'cal_nll': '0.6989'},
            ]
            rendered = monitor.render(data, run_dir=run_dir, gpu_info=gpu_hw, overview=scoreboard)
            console = Console(width=120, record=True)
            console.print(rendered)
            text = console.export_text()
            self.assertIn('Qwen3.5-9B', text)
            self.assertNotIn('Qwen3.5-4B 全量训练', text)
            self.assertIn('10:00:00', text)  # UTC 02:00 -> Beijing 10:00
            self.assertIn('2.20s/步', text)  # sliding median speed, distinct from polluted 14.0s EMA
            self.assertIn('82.89%', text)
            self.assertIn('WDDM', text)      # physical VRAM thrashing alert


if __name__ == '__main__':
    unittest.main()
