import sys
from time import perf_counter_ns

import numpy as np
import psutil


def benchmark(score_batch, texts, repetitions=5, batch_size=32):
    process = psutil.Process()
    score_batch(texts[:batch_size])
    started = perf_counter_ns()
    for _ in range(repetitions):
        for start in range(0, len(texts), batch_size):
            score_batch(texts[start:start + batch_size])
    elapsed = (perf_counter_ns() - started) / 1e9
    latencies = []
    for _ in range(repetitions):
        for text in texts:
            started = perf_counter_ns()
            score_batch([text])
            latencies.append((perf_counter_ns() - started) / 1e6)
    if sys.platform == "win32":
        peak_rss = process.memory_info().peak_wset
    else:
        import resource

        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak_rss *= 1024
    return {
        "device": "cpu", "batch_size": batch_size, "repetitions": repetitions,
        "cases_per_second": repetitions * len(texts) / elapsed,
        "single_case_latency_p50_ms": float(np.median(latencies)),
        "single_case_latency_p95_ms": float(np.quantile(latencies, .95)),
        "process_lifetime_peak_rss_bytes": peak_rss,
        "peak_vram_bytes": None,
    }
