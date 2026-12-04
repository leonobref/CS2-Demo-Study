"""
cs2_benchmark.py
================
Desempenho computacional do pipeline (revisão do TCC, P2-03).

Para uma amostra de demos fixada antes da execução (a menor, a mediana, a maior
e uma com prorrogação, pelo tamanho do arquivo no manifesto), roda a extração
completa em um banco TEMPORÁRIO novo, uma demo por vez, em um processo separado,
e mede:

  - tempo total da extração e gravação (relógio de parede);
  - pico de memória do processo (Windows: PeakWorkingSetSize);
  - linhas gravadas e tamanho do banco;
  - tempo de uma segunda execução sobre o mesmo banco (demo já processada).

A taxa de amostragem de player_ticks (--tick-rate) varia em 4, 8, 16 e 32;
a taxa 8, usada no trabalho, é repetida três vezes para medir a variação. As
demais tabelas registram o tick exato dos eventos e não dependem desse parâmetro.

O banco cs2.db do projeto não é aberto. Os bancos temporários ficam em --workdir
e são apagados ao fim de cada execução.

Uso:
  python coleta/cs2_benchmark.py --manifest docs/MANIFESTO_COLETA.csv --demos demos \
      --workdir <pasta temporária> --output results/benchmark
"""

import argparse
import ctypes
import os
import platform
import re
import sqlite3
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RATES = [4, 8, 16, 32]
REPEATS = {8: 3}          # demais taxas: 1 execução


# No Windows, o python.exe de um ambiente virtual é um lançador que abre o
# interpretador real como OUTRO processo; medir o lançador daria poucos MB. Por
# isso o próprio processo que roda o pipeline informa o seu pico ao terminar.
WRAPPER = r"""
import atexit, ctypes, os, runpy, sys
from ctypes import wintypes
class C(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t)] + [(f"f{i}", ctypes.c_size_t) for i in range(7)]
def report():
    if os.name == "nt":
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(C), wintypes.DWORD]
        c = C(); c.cb = ctypes.sizeof(c)
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        print(f"PEAK_MB={c.PeakWorkingSetSize / 2**20:.1f}", flush=True)
atexit.register(report)
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
"""


def parse_peak(log: str) -> float:
    m = re.findall(r"PEAK_MB=([\d.]+)", log)
    return float(m[-1]) if m else float("nan")


def environment() -> dict:
    mem = None
    if os.name == "nt":
        class MEMSTAT(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEMSTAT()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        mem = round(m.ullTotalPhys / 2**30, 1)
    return {"sistema": f"{platform.system()} {platform.release()} ({platform.version()})",
            "processador": platform.processor(), "nucleos_logicos": os.cpu_count(),
            "ram_gb": mem, "python": platform.python_version()}


def pick_sample(manifest: pd.DataFrame) -> pd.DataFrame:
    m = manifest.sort_values("bytes").reset_index(drop=True)
    picks = {"menor": m.iloc[0], "mediana": m.iloc[len(m) // 2], "maior": m.iloc[-1]}
    ot = m[m["round_count"] > 24]
    picks["prorrogacao"] = ot.iloc[len(ot) // 2]
    return pd.DataFrame([{**p.to_dict(), "perfil": k} for k, p in picks.items()])


def run_once(demo: Path, rate: int, workdir: Path, tag: str) -> dict:
    db = workdir / f"bench_{tag}.db"
    for f in workdir.glob(f"bench_{tag}.db*"):
        f.unlink()
    cmd = [sys.executable, "-c", WRAPPER, str(ROOT / "coleta" / "cs2_pipeline.py"), str(demo),
           "--db", f"sqlite:///{db.as_posix()}", "--tick-rate", str(rate)]
    env = {**os.environ, "PYTHONUTF8": "1"}
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", env=env, cwd=ROOT)
    log, _ = p.communicate()
    wall = time.perf_counter() - t0
    peak = parse_peak(log)
    if p.returncode != 0:
        raise RuntimeError(f"falhou ({rate}): {log[-800:]}")
    con = sqlite3.connect(db)
    rows = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("rounds", "kills", "grenades", "economy", "player_ticks")}
    con.close()
    size = sum(f.stat().st_size for f in workdir.glob(f"bench_{tag}.db*")) / 2**20
    # segunda execução: a demo já está no banco e deve ser pulada
    t1 = time.perf_counter()
    q = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=env, cwd=ROOT)
    skip = time.perf_counter() - t1
    skipped = "Pulando" in (q.stdout + q.stderr)
    for f in workdir.glob(f"bench_{tag}.db*"):
        f.unlink()
    total = sum(rows.values())
    return {"tempo_s": wall, "pico_memoria_mb": peak, "banco_mb": size,
            "linhas_total": total, "linhas_por_s": total / wall,
            **{f"linhas_{k}": v for k, v in rows.items()},
            "segunda_execucao_s": skip, "segunda_execucao_pulou": skipped}


def main():
    ap = argparse.ArgumentParser(description="Benchmark do pipeline")
    ap.add_argument("--manifest", default="docs/MANIFESTO_COLETA.csv")
    ap.add_argument("--demos", default="demos")
    ap.add_argument("--workdir", required=True, help="Pasta temporária (fora do projeto)")
    ap.add_argument("--output", "-o", default="results/benchmark")
    args = ap.parse_args()
    out, work = Path(args.output), Path(args.workdir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    sample = pick_sample(pd.read_csv(args.manifest))
    pd.DataFrame([environment()]).to_csv(out / "ambiente.csv", index=False)
    rows = []
    for _, d in sample.iterrows():
        demo = Path(args.demos) / d["demo_file"]
        for rate in RATES:
            for rep in range(REPEATS.get(rate, 1)):
                r = run_once(demo, rate, work, "x")
                rows.append({"perfil": d["perfil"], "demo_file": d["demo_file"], "demo_mb": d["bytes"] / 2**20,
                             "rounds": d["round_count"], "tick_rate": rate, "repeticao": rep + 1, **r})
                print(f"{d['perfil']:<12} rate={rate:<2} rep={rep + 1} {r['tempo_s']:.1f}s "
                      f"pico={r['pico_memoria_mb']:.0f}MB banco={r['banco_mb']:.0f}MB", flush=True)
                pd.DataFrame(rows).to_csv(out / "benchmark_execucoes.csv", index=False)
    res = pd.DataFrame(rows)
    resumo = (res.groupby(["perfil", "tick_rate"])
                 .agg(demo_mb=("demo_mb", "first"), rounds=("rounds", "first"),
                      tempo_medio_s=("tempo_s", "mean"), tempo_dp_s=("tempo_s", "std"),
                      pico_memoria_mb=("pico_memoria_mb", "max"), banco_mb=("banco_mb", "mean"),
                      linhas_player_ticks=("linhas_player_ticks", "first"),
                      linhas_eventos=("linhas_kills", "first"), segunda_execucao_s=("segunda_execucao_s", "mean"),
                      pulou=("segunda_execucao_pulou", "all"))
                 .reset_index())
    resumo.to_csv(out / "benchmark_resumo.csv", index=False)
    print(resumo.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
