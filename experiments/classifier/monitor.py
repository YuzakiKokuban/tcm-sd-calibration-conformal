"""Read-only terminal progress monitor; displays aggregates, hardware telemetry & multi-run scoreboard, never case records."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener
import webbrowser

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from tcm_sd_lab.training.full_support import RunLock, read_json

BEIJING_TZ = timezone(timedelta(hours=8))
_LOCAL_OPENER = build_opener(ProxyHandler({}))
_SPARK_CHARS = '▁▂▃▄▅▆▇█'
_GPU_CACHE = {'ts': 0.0, 'data': None}


def _safe_read_json(path: Path):
    try:
        return read_json(path)
    except Exception:
        return None


def latest_progress_with_dir(root):
    root = Path(root)
    if not root.exists():
        return {'status': '等待训练启动'}, None
    paths = list(root.rglob('progress.json'))
    if not paths:
        return {'status': '等待训练启动'}, None

    entries = []
    for p in paths:
        data = _safe_read_json(p)
        if isinstance(data, dict):
            try:
                mtime = p.stat().st_mtime_ns
            except OSError:
                mtime = 0
            entries.append((p, data, mtime))
    if not entries:
        return {'status': '等待训练启动'}, None

    running = [item for item in entries if item[1].get('status') == 'running']
    if running:
        try:
            import psutil
            alive = [item for item in running if isinstance(item[1].get('pid'), int) and psutil.pid_exists(item[1]['pid'])]
            pool = alive if alive else running
        except Exception:
            pool = running
        chosen = max(pool, key=lambda item: item[2])
        return chosen[1], chosen[0].parent

    chosen = max(entries, key=lambda item: item[2])
    return chosen[1], chosen[0].parent


def latest_progress(root):
    data, _ = latest_progress_with_dir(root)
    return data


def tensorboard_ready(url, logdir):
    try:
        with _LOCAL_OPENER.open(url.rstrip('/') + '/data/logdir', timeout=1) as response:
            result = json.load(response)
    except HTTPError:
        raise RuntimeError('监控端口被其他 HTTP 服务占用；不会停止该服务。') from None
    except (URLError, TimeoutError, OSError):
        return False
    except (ValueError, UnicodeError):
        raise RuntimeError('监控端口返回的不是 TensorBoard 数据。') from None
    if not isinstance(result, dict) or not isinstance(result.get('logdir'), str):
        raise RuntimeError('监控端口不是 TensorBoard 服务。')
    if Path(result['logdir']).resolve() != Path(logdir).resolve():
        raise RuntimeError('监控端口已运行其他项目的 TensorBoard；不会覆盖。')
    return True


def open_tensorboard(timeout=30):
    url = 'http://127.0.0.1:6006/'
    logdir = ROOT / 'monitoring/tensorboard'
    if not logdir.is_dir():
        raise RuntimeError('尚未找到训练曲线日志，请先启动训练。')
    try:
        lock = RunLock(ROOT / 'monitoring/tensorboard-launch.lock')
    except RuntimeError:
        raise RuntimeError('另一个监控启动窗口正在工作，请稍后重试。') from None
    with lock:
        if not tensorboard_ready(url, logdir):
            print('正在启动本项目 TensorBoard（仅本机可访问）……', flush=True)
            options = {'creationflags': subprocess.CREATE_NEW_CONSOLE} if os.name == 'nt' else {'start_new_session': True}
            process = subprocess.Popen(
                [sys.executable, '-m', 'tensorboard.main', '--logdir', str(logdir), '--host', '127.0.0.1', '--port', '6006'],
                cwd=ROOT,
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONUTF8': '1', 'NO_PROXY': '127.0.0.1,localhost'},
                **options,
            )
            deadline = time.monotonic() + timeout
            try:
                while not tensorboard_ready(url, logdir):
                    if process.poll() is not None:
                        raise RuntimeError('TensorBoard 启动失败，请查看新打开的服务窗口。')
                    if time.monotonic() >= deadline:
                        raise RuntimeError('TensorBoard 启动超时，已回收本次启动的服务；可稍后重试。')
                    time.sleep(0.5)
            except BaseException:
                if process.poll() is None:
                    import psutil
                    try:
                        children = psutil.Process(process.pid).children(recursive=True)
                    except psutil.NoSuchProcess:
                        children = []
                    for child in reversed(children):
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                    process.kill()
                    process.wait(timeout=5)
                    psutil.wait_procs(children, timeout=5)
                raise
    print('网页监控：' + url + '#scalars', flush=True)
    print('可在左侧勾选 0.8B / 2B / 4B / 9B 同源实验对比曲线；建议在右上角设置中勾选 Reload data 自动刷新。', flush=True)
    print('关闭监控窗口不会停止训练。', flush=True)
    if not webbrowser.open(url + '#scalars'):
        print('未能自动打开浏览器，请复制上方地址。', flush=True)


def duration(seconds):
    if seconds is None:
        return '测量中'
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f'{hours}h {minutes:02d}m {secs:02d}s'


def format_beijing_time(iso_str):
    if not iso_str or not isinstance(iso_str, str):
        return '未知'
    try:
        dt = datetime.fromisoformat(iso_str.replace('Z', '+00:00'))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        bj = dt.astimezone(BEIJING_TZ)
        return bj.strftime('%Y-%m-%d %H:%M:%S') + ' (北京时间)'
    except ValueError:
        return str(iso_str)


def sparkline(values, width=16):
    vals = [float(v) for v in values if isinstance(v, (int, float)) and v == v]
    if not vals:
        return ''
    vals = vals[-width:]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return _SPARK_CHARS[3] * len(vals)
    return ''.join(_SPARK_CHARS[min(len(_SPARK_CHARS) - 1, int((v - lo) / (hi - lo) * (len(_SPARK_CHARS) - 1)))] for v in vals)


def tail_history(run_dir: Path | None, limit=20):
    if run_dir is None:
        return []
    hist = Path(run_dir) / 'history.jsonl'
    if not hist.is_file():
        return []
    try:
        size = hist.stat().st_size
        with hist.open('rb') as stream:
            stream.seek(max(0, size - 16384))
            chunk = stream.read().decode('utf-8', errors='ignore')
        lines = [ln for ln in chunk.splitlines() if ln.strip().startswith('{')]
        rows = []
        for ln in lines[-limit:]:
            try:
                rows.append(json.loads(ln))
            except ValueError:
                continue
        return rows
    except OSError:
        return []


def query_gpu_hardware(cache_ttl=4.0):
    now = time.monotonic()
    if now - _GPU_CACHE['ts'] < cache_ttl:
        return _GPU_CACHE['data']
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu', '--format=csv,noheader,nounits'],
            encoding='utf-8',
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        ).strip()
        first = out.splitlines()[0]
        parts = [float(x.strip()) for x in first.split(',')]
        info = {'used_mib': parts[0], 'total_mib': parts[1], 'util_pct': parts[2], 'power_w': parts[3], 'temp_c': parts[4]}
    except Exception:
        info = None
    _GPU_CACHE['ts'] = now
    _GPU_CACHE['data'] = info
    return info


def collect_scoreboard(root=ROOT):
    rows = []
    # 1. Latest detection TF-IDF baseline if present
    base_root = Path(root) / 'data/private/baseline-runs'
    if base_root.is_dir():
        for bdir in sorted(base_root.glob('tfidf-*'), key=lambda p: p.stat().st_mtime_ns, reverse=True):
            m = _safe_read_json(bdir / 'metrics.json')
            if isinstance(m, dict) and m.get('input_fields') == ['chief_complaint', 'description', 'detection']:
                for kind, label in (('svm', 'TF-IDF LinearSVC (det)'), ('logistic', 'TF-IDF SGD Logistic (det)')):
                    if kind in m.get('models', {}):
                        ev = m['models'][kind]['evaluation']
                        rows.append({
                            'name': label,
                            'status': 'completed',
                            'progress': '100.0%',
                            'accuracy': f"{ev['classification']['accuracy'] * 100:.2f}%",
                            'macro_f1': f"{ev['classification']['macro_f1'] * 100:.2f}%",
                            'cal_nll': f"{ev['calibrated']['nll']:.4f}",
                        })
                break

    # 2. Key homologous Qwen3.5 runs (pure TCM-SD detection+3072)
    full_root = Path(root) / 'data/private/full-runs'
    if full_root.is_dir():
        candidates = []
        for rdir in full_root.iterdir():
            if not rdir.is_dir():
                continue
            cfg = _safe_read_json(rdir / 'config.json')
            prog = _safe_read_json(rdir / 'progress.json')
            if not isinstance(cfg, dict) or not isinstance(prog, dict):
                continue
            if cfg.get('input_fields') != ['chief_complaint', 'description', 'detection'] or 'supplemental_train' in cfg:
                continue
            candidates.append((rdir, cfg, prog))

        # Group by model_path, keep completed or running (newest per scale)
        by_scale = {}
        for rdir, cfg, prog in sorted(candidates, key=lambda x: (x[2].get('status') == 'running', x[2].get('status') == 'completed', x[0].stat().st_mtime_ns)):
            by_scale[cfg.get('model_path', rdir.name)] = (rdir, cfg, prog)

        scale_order = ('models/chinese-roberta-wwm-ext', 'models/Qwen3.5-0.8B', 'models/Qwen3.5-2B', 'models/Qwen3.5-4B', 'models/Qwen3.5-9B')
        for mpath in scale_order:
            if mpath not in by_scale:
                continue
            rdir, cfg, prog = by_scale[mpath]
            scale_name = Path(mpath).name + ' (det+3072)'
            final_m = _safe_read_json(rdir / 'final_development_metrics.json')
            total = max(1, int(prog.get('total_steps', 1)))
            step = int(prog.get('global_step', 0))
            pct = f"{100.0 * step / total:.1f}%"
            if isinstance(final_m, dict):
                rows.append({
                    'name': scale_name,
                    'status': prog.get('status', 'completed'),
                    'progress': '100.0%',
                    'accuracy': f"{final_m['classification']['accuracy'] * 100:.2f}%",
                    'macro_f1': f"{final_m['classification']['macro_f1'] * 100:.2f}%",
                    'cal_nll': f"{final_m['calibrated']['nll']:.4f}",
                })
            else:
                val = prog.get('validation') or {}
                rows.append({
                    'name': scale_name,
                    'status': prog.get('status', 'unknown'),
                    'progress': f"{pct} ({step:,}/{total:,})",
                    'accuracy': f"{val['accuracy'] * 100:.2f}%" if 'accuracy' in val else '—',
                    'macro_f1': f"{val['macro_f1'] * 100:.2f}%" if 'macro_f1' in val else '—',
                    'cal_nll': f"{val['nll']:.4f}*" if 'nll' in val else '—',
                })
    return rows


def _infer_title_and_protocol(data, run_dir: Path | None):
    cfg = _safe_read_json(Path(run_dir) / 'config.json') if run_dir else None
    rt = _safe_read_json(Path(run_dir) / 'runtime_acceleration.json') if run_dir else None
    if isinstance(cfg, dict):
        model_name = Path(cfg.get('model_path', 'Qwen3.5')).name
        profile = (rt or {}).get('profile') or cfg.get('runtime_profile') or 'default'
        fields = cfg.get('input_fields') or ['chief_complaint', 'description']
        label_map = {'chief_complaint': '主诉', 'description': '病史', 'detection': '检查'}
        field_desc = '+'.join(label_map.get(f, f) for f in fields)
        seq = cfg.get('max_sequence_length', '')
        extra = ' + TriCM' if 'supplemental_train' in cfg else ''
        return f"TCM-SD · {model_name} 全量训练 ({profile})", f"{field_desc}{extra} · 上限 {seq} tokens"
    run_name = str(data.get('run', ''))
    for tag, label in (('9b', 'Qwen3.5-9B'), ('4b', 'Qwen3.5-4B'), ('2b', 'Qwen3.5-2B'), ('08b', 'Qwen3.5-0.8B'), ('0.8b', 'Qwen3.5-0.8B')):
        if tag in run_name.lower():
            return f"TCM-SD · {label} 全量训练", '冻结开发角色协议'
    return 'TCM-SD · 模型训练监控', '冻结开发角色协议'


def _format_status(data):
    status = str(data.get('status', ''))
    phase = str(data.get('phase', ''))
    pid = data.get('pid')
    pid_note = ''
    if isinstance(pid, int):
        try:
            import psutil
            alive = psutil.pid_exists(pid)
            pid_note = f" (PID {pid} {'在线' if alive else '已退出'})"
        except Exception:
            pid_note = f" (PID {pid})"
    if status == 'running':
        badge = '[bold green]● running[/bold green]'
    elif status == 'completed':
        badge = '[bold cyan]✔ completed[/bold cyan]'
    elif status == 'stopped':
        reason = data.get('reason')
        badge = f"[bold yellow]⏸ stopped{f' ({reason})' if reason else ''}[/bold yellow]"
    elif status == 'failed':
        err = data.get('error_type')
        badge = f"[bold red]✖ failed{f' ({err})' if err else ''}[/bold red]"
    else:
        badge = status
    return f"{badge} / {phase}{pid_note}"


def render(data, run_dir: Path | None = None, gpu_info: dict | None = None, overview: list[dict] | None = None):
    from rich.console import Group
    from rich.panel import Panel
    from rich.progress import BarColumn, Progress, TextColumn
    from rich.table import Table
    from rich.text import Text

    title, protocol_desc = _infer_title_and_protocol(data, run_dir)
    history = tail_history(run_dir, limit=20)

    total = max(1, int(data.get('total_steps', 1)))
    step = int(data.get('global_step', 0))
    bar = Progress(
        TextColumn('[bold]训练进度'),
        BarColumn(bar_width=42),
        TextColumn('[bold]{task.percentage:>6.2f}%[/bold] ({task.completed:,}/{task.total:,} 步)'),
    )
    bar.add_task('train', total=total, completed=min(step, total))
    renderables = [bar]

    if str(data.get('phase', '')).startswith('score_') and data.get('score_total'):
        s_total = max(1, int(data.get('score_total', 1)))
        s_done = int(data.get('scored_records', 0))
        s_bar = Progress(
            TextColumn('[cyan]评估推理'),
            BarColumn(bar_width=42),
            TextColumn('{task.percentage:>6.2f}% ({task.completed:,}/{task.total:,} 例)'),
        )
        s_bar.add_task('score', total=s_total, completed=min(s_done, s_total))
        renderables.append(s_bar)

    table = Table.grid(padding=(0, 3))
    table.add_column(style='bold')
    table.add_column()

    table.add_row('实验目录', f"{data.get('run', '尚未开始')}  [dim]({protocol_desc})[/dim]")
    table.add_row('状态 / 阶段', _format_status(data))
    table.add_row('数据规模', f"{data.get('train_records', 0):,} 训练 · {data.get('validation_records', 0):,} 验证 · 已处理 {data.get('samples_seen', 0):,} 例次")
    table.add_row('Epoch 进度', f"{data.get('epoch', 0):.4f} / {data.get('total_epochs', 0)}")

    # Sliding-window speed vs EMA
    recent_secs = [float(r['seconds']) for r in history if isinstance(r.get('seconds'), (int, float)) and r['seconds'] > 0]
    ema_sec = data.get('seconds_per_step_ema')
    effective_sec = None
    if recent_secs:
        med_sec = statistics.median(recent_secs)
        last_sec = recent_secs[-1]
        effective_sec = med_sec
        ema_part = f" · 全局EMA {ema_sec:.2f}s" if isinstance(ema_sec, (int, float)) else ''
        table.add_row(
            '实时步速',
            f"[bold]{med_sec:.2f}s/步[/bold] ({8.0 / med_sec:.2f} 例/秒, 近{len(recent_secs)}步中位) · 最新 {last_sec:.2f}s{ema_part}  {sparkline(recent_secs)}",
        )
    elif isinstance(ema_sec, (int, float)) and ema_sec > 0:
        effective_sec = float(ema_sec)
        table.add_row('实时步速', f"{ema_sec:.2f}s/步 ({8.0 / ema_sec:.2f} 例/秒, EMA)")

    recent_losses = [float(r['loss']) for r in history if isinstance(r.get('loss'), (int, float))]
    loss_trend = f"  (近{len(recent_losses)}步均值 {statistics.mean(recent_losses):.4f}  {sparkline(recent_losses)})" if recent_losses else ''
    table.add_row('Loss / 梯度', f"{data.get('loss', 0):.5f}{loss_trend}  ·  GradNorm {data.get('gradient_norm', 0):.4f}")
    table.add_row('学习率 (LoRA / Head)', f"{data.get('lr_lora', 0):.3e} / {data.get('lr_head', 0):.3e}")

    # Realistic ETA + Beijing clock completion time
    rem_steps = max(0, total - step)
    if data.get('status') == 'completed' or rem_steps == 0:
        table.add_row('预计剩余训练时间', '0h 00m 00s（训练步已完成）')
    else:
        eta_sec = rem_steps * effective_sec if effective_sec is not None else data.get('eta_training_seconds')
        eta_str = duration(eta_sec)
        if isinstance(eta_sec, (int, float)):
            finish_bj = (datetime.now(timezone.utc) + timedelta(seconds=float(eta_sec))).astimezone(BEIJING_TZ)
            eta_str += f"  →  预计训练步完成时刻：[bold]{finish_bj.strftime('%m-%d %H:%M')} (北京时间)[/bold]（不含轮末验证）"
        table.add_row('预计剩余训练时间', eta_str)

    # PyTorch + Whole-card physical GPU memory & WDDM thrashing alert
    alloc_gib = data.get('gpu_allocated_gib', 0.0)
    peak_alloc = data.get('gpu_peak_allocated_gib', 0.0)
    peak_resv = data.get('gpu_peak_reserved_gib', 0.0)
    ram_gib = data.get('available_ram_gib', 0.0)
    mem_line = f"PyTorch 分配 {alloc_gib:.2f} (峰值 {peak_alloc:.2f} / 缓存池 {peak_resv:.2f}) GiB  ·  可用系统 RAM {ram_gib:.2f} GiB"
    table.add_row('显存 / 可用 RAM', mem_line)

    wddm_warning = False
    if isinstance(gpu_info, dict) and gpu_info.get('total_mib', 0) > 0:
        used_gib = gpu_info['used_mib'] / 1024.0
        tot_gib = gpu_info['total_mib'] / 1024.0
        ratio = gpu_info['used_mib'] / gpu_info['total_mib']
        hw_line = (
            f"整卡物理显存 {used_gib:.2f} / {tot_gib:.2f} GiB ({ratio * 100:.1f}%)  ·  "
            f"GPU 利用率 {gpu_info['util_pct']:.0f}%  ·  功耗 {gpu_info['power_w']:.0f}W  ·  温度 {gpu_info['temp_c']:.0f}°C"
        )
        table.add_row('显卡硬件遥测', hw_line)
        if ratio >= 0.93 or (gpu_info['util_pct'] >= 95 and gpu_info['power_w'] < 120 and (effective_sec or 0) > 8.0):
            wddm_warning = True

    if 'validation' in data and isinstance(data['validation'], dict):
        v = data['validation']
        v_str = (
            f"Accuracy [bold]{v.get('accuracy', 0) * 100:.2f}%[/bold]  ·  "
            f"Macro-F1 [bold]{v.get('macro_f1', 0) * 100:.2f}%[/bold]  ·  "
            f"未校准 NLL {v.get('nll', 0):.4f}  ·  预测覆盖 {v.get('predicted_classes', 0)}/148 类"
        )
        table.add_row('最近一轮验证', v_str)

    table.add_row('最新检查点', str(data.get('checkpoint', '尚未保存')))
    table.add_row('最后更新时间', format_beijing_time(data.get('last_update_utc', '')))
    table.add_row('WebUI 曲线', str(data.get('tensorboard_url', 'http://127.0.0.1:6006/')))
    renderables.append(table)

    if wddm_warning:
        renderables.append(
            Text(
                '⚠️ WDDM 共享显存换页告警：整卡物理显存已超 93%（可能受 Wallpaper Engine / 浏览器 / 聊天软件叠加占用影响），'
                'Windows 正通过 PCIe 借用系统内存导致单步耗时显著变慢。建议暂时暂停桌面动态壁纸或高显存后台窗口。',
                style='bold yellow',
            )
        )

    if overview:
        sb = Table(title='SCI 同源规模与同口径基线总览（Validation 5,914 例 · *号为轮中未校准 NLL）', expand=True)
        sb.add_column('模型 / 协议', style='bold')
        sb.add_column('状态', justify='center')
        sb.add_column('进度', justify='right')
        sb.add_column('Accuracy', justify='right')
        sb.add_column('Macro-F1', justify='right')
        sb.add_column('校准后 NLL', justify='right')
        for item in overview:
            st = item['status']
            st_disp = '[green]running[/green]' if st == 'running' else ('[cyan]completed[/cyan]' if st == 'completed' else st)
            sb.add_row(item['name'], st_disp, item['progress'], item['accuracy'], item['macro_f1'], item['cal_nll'])
        renderables.append(sb)

    return Panel(
        Group(*renderables),
        title=title,
        subtitle='只读监控 · 仅显示聚合统计，绝不读取患者病历与官方 Test · Ctrl+C 安全退出面板（不停止训练）',
    )


def choose_monitor():
    print('\nTCM-SD 训练监控\n[1] 打开 TensorBoard 网页曲线\n[2] 打开实时终端面板（含实时步速、显卡硬件遥测与四尺度总览）\n[3] 选择指定实验目录查看\n[0] 退出\n')
    print('此入口只打开监控，不会启动或停止训练。')
    while True:
        try:
            choice = input('请选择 [1/2/3/0]，输入后按回车：').strip()
        except EOFError:
            return '0'
        if choice in ('1', '2', '3', '0'):
            return choice
        print('请输入 1、2 或 0（或 3 选择指定实验）。')


def choose_run_directory(full_runs_root: Path):
    if not full_runs_root.is_dir():
        return None
    dirs = sorted(
        [p for p in full_runs_root.iterdir() if p.is_dir() and (p / 'progress.json').is_file()],
        key=lambda p: (p / 'progress.json').stat().st_mtime_ns,
        reverse=True,
    )
    if not dirs:
        return None
    print('\n可用实验目录：')
    for idx, d in enumerate(dirs[:12], 1):
        prog = _safe_read_json(d / 'progress.json') or {}
        st = prog.get('status', '?')
        step = prog.get('global_step', 0)
        tot = prog.get('total_steps', 0)
        print(f'  [{idx}] {d.name}  ({st}, {step}/{tot})')
    while True:
        try:
            raw = input(f'请输入编号 [1-{min(12, len(dirs))}]（直接回车返回最新活跃实验）：').strip()
        except EOFError:
            return None
        if not raw:
            return None
        if raw.isdigit() and 1 <= int(raw) <= min(12, len(dirs)):
            return dirs[int(raw) - 1]
        print('编号无效，请重新输入。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--no-overview', action='store_true', help='Hide the multi-run comparison table')
    parser.add_argument('--web', action='store_true', help='Start or reuse local TensorBoard and open the browser')
    parser.add_argument('--menu', action='store_true', help='Choose the web or terminal monitor interactively')
    args = parser.parse_args()
    if args.menu:
        choice = choose_monitor()
        if choice == '0':
            return
        if choice == '3':
            picked = choose_run_directory(ROOT / 'data/private/full-runs')
            if picked is not None:
                args.run_dir = picked
        args.web = choice == '1'
    if args.web:
        open_tensorboard()
        if args.menu:
            try:
                input('按回车关闭此启动窗口（不会停止训练）：')
            except EOFError:
                pass
        return

    from rich.console import Console
    from rich.live import Live

    def current_panel():
        if args.run_dir:
            rdir = args.run_dir.resolve()
            data = read_json(rdir / 'progress.json')
        else:
            data, rdir = latest_progress_with_dir(ROOT / 'data/private/full-runs')
        gpu_hw = query_gpu_hardware()
        overview = None if args.no_overview else collect_scoreboard(ROOT)
        return render(data, run_dir=rdir, gpu_info=gpu_hw, overview=overview)

    if args.once:
        Console().print(current_panel())
        return
    with Live(current_panel(), refresh_per_second=1, screen=True) as live:
        while True:
            live.update(current_panel())
            time.sleep(2)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
