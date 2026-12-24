"""Runs shader compilers side by side for compile_k.py and compile_m.py (m_d3d12_build.py).

glslangValidator, dxc and spirv-opt are single-threaded, and a model is 100 or more of them, most independent of each
other. run() and submit() queue a job; wait() returns when all are done and raises what the first failed one raised.
A job that reads another one's output must come after a wait() (or be the same job).

D4R_DXC_JOBS: how many run at once (default: the logical processors; build_engine_models.py sets it from the PC's memory
and the models it builds side by side). 1 compiles one after the other.
"""
from concurrent import futures
import os
import subprocess

_pool = None
_jobs = []


def workers():
    return max(1, int(os.environ.get('D4R_DXC_JOBS') or os.cpu_count() or 4))


def submit(function, *args, **options):
    """queue FUNCTION(*ARGS, **OPTIONS)"""
    global _pool
    if _pool is None:
        _pool = futures.ThreadPoolExecutor(workers())
    _jobs.append(_pool.submit(function, *args, **options))


def run(command, **options):
    """queue a compiler's command line; it must succeed"""
    submit(subprocess.run, command, check=True, **options)


def wait():
    """every queued job done; after a failure the ones not started yet are dropped and the running ones end first (they
    may still write into a folder the caller removes)"""
    jobs = list(_jobs)
    _jobs.clear()
    try:
        for job in jobs:
            job.result()
    except BaseException:
        futures.wait([job for job in jobs if not job.cancel()])
        raise
