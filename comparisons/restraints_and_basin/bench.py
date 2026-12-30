"""Every example with every given method, each in its own process, killed
after TIMEOUT seconds. Usage: python bench.py out.csv JOBS method [method...]"""

import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable
EXAMPLES = os.environ.get(
    "EXAMPLES",
    "refine_silicon refine_gdohco3 le_bail_gdohco3 le_bail_ka_doublet"
    " le_bail_with_sample_holder",
).split()
TIMEOUT = 60
MEMORY = 4 * 2**30  # a diverging fit can take all the machine's memory


def cap_memory():
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))


ENV = (
    os.environ
    | dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "4")
    | {"MPLBACKEND": "Agg"}
)


def run(example, method):
    """method may end in +uncapped: no max_nfev limit (as minimize has none)"""
    log = os.path.join(HERE, "logs", f"{example}.{method}.jsonl")
    if os.path.exists(log):
        os.remove(log)
    start = time.perf_counter()
    proc = subprocess.Popen(
        [PYTHON, os.path.join(HERE, "child.py"), example, method, log],
        env=ENV
        | ({"UNCAPPED": "1"} if method.endswith("+uncapped") else {})
        | {"PYTHONPATH": HERE},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        preexec_fn=cap_memory,
    )
    killed = False
    while True:  # wait4: this child's own peak memory
        pid, code, usage = os.wait4(proc.pid, os.WNOHANG)
        if pid:
            break
        if time.perf_counter() - start > TIMEOUT and not killed:
            os.killpg(proc.pid, signal.SIGKILL)
            killed = True
        time.sleep(0.05)
    proc.returncode = (
        -os.WTERMSIG(code) if os.WIFSIGNALED(code) else os.WEXITSTATUS(code)
    )
    wall = time.perf_counter() - start
    records = [json.loads(line) for line in open(log)] if os.path.exists(log) else []
    steps = [r for r in records if r.get("step")]
    end = next((r for r in records if "done" in r or "error" in r), {})
    status = (
        "killed >60 s"
        if killed
        else (
            "error"
            if "error" in end
            else ("done" if end else f"crashed ({proc.returncode})")
        )
    )
    return {
        "example": example,
        "method": method,
        "status": status,
        "wall_s": round(wall, 1),
        "peak_gb": round(usage.ru_maxrss / 2**20, 2),
        "refine_s": round(sum(s["seconds"] for s in steps), 1),
        "steps": len(steps),
        "evaluations": sum(s["evaluations"] for s in steps),
        "nfev": sum(s["nfev"] for s in steps),
        "njev": sum(s["njev"] for s in steps),
        "nit": sum(s["nit"] for s in steps),
        "converged": sum(s["success"] for s in steps),
        "max_parameters": max((s["n_parameters"] for s in steps), default=0),
        "rwp": round(steps[-1]["rwp"], 3) if steps else None,
        "error": end.get("error", ""),
        "warnings": " | ".join(r["warning"] for r in records if "warning" in r),
        "last_message": steps[-1]["message"] if steps else "",
    }


if __name__ == "__main__":
    out, jobs, methods = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    pairs = [(e, m) for m in methods for e in EXAMPLES]
    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(lambda p: run(*p), pairs))
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(d.drop(columns=["warnings", "last_message"]).to_string(index=False))
