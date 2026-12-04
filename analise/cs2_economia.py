"""
cs2_economia.py
===============
Análises econômicas complementares (revisão do TCC, P1-01 e P1-02), feitas só
com os dados já extraídos.

  1. Matrizes de confronto: taxa de vitória por compra própria × compra do
     adversário, separadas por lado (sem pistols).
  2. Sensibilidade dos cortes: os limites 1.000 / 2.700 / 4.000 multiplicados
     por fatores FIXADOS ANTES DE RODAR (0,8; 0,9; 1,0; 1,1; 1,2).
  3. Equipamento comprado × trazido: quanto de cada categoria vem do gasto no
     round e quanto de armas preservadas do round anterior.

As categorias são a classificação operacional do trabalho (valor médio do
equipamento por jogador no fim do freeze time), não a intenção da equipe.
Os intervalos de confiança reamostram séries inteiras (2.000 vezes, semente 42).

Uso:
  python analise/cs2_economia.py --db cs2.db --csv datasets/model_rounds.csv --output results/economia
"""

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # raiz: cs2_common
from cs2_common import BUY_THRESHOLDS, is_pistol_round, team_buys

log = logging.getLogger("cs2_economia")

CATS = ["eco", "force_buy", "half_buy", "full_buy"]
LABEL = {"eco": "Eco", "force_buy": "Force", "half_buy": "Half", "full_buy": "Full"}
FACTORS = [0.8, 0.9, 1.0, 1.1, 1.2]      # fixados antes da execução
MIN_N_CI = 30                            # abaixo disso a célula é marcada como rara
N_BOOT, SEED = 2000, 42


# =============================================================================
# DADOS
# =============================================================================

def side_table(rounds: pd.DataFrame) -> pd.DataFrame:
    """Duas linhas por round (perspectiva TR e CT), com o equipamento médio por jogador."""
    parts = []
    for side, opp in (("T", "CT"), ("CT", "T")):
        s, o = side.lower(), opp.lower()
        parts.append(pd.DataFrame({
            "series": rounds["series"], "match_id": rounds["match_id"],
            "round_num": rounds["round_num"], "side": side,
            "win": (rounds["winner_team"] == side).astype(int),
            "buy": rounds[f"{s}_buy_team"], "buy_opp": rounds[f"{o}_buy_team"],
            # 5 jogadores por lado em todos os rounds (verificado nos testes)
            "equip_mean": rounds[f"{s}_equip_total"] / 5,
            "equip_mean_opp": rounds[f"{o}_equip_total"] / 5,
        }))
    return pd.concat(parts, ignore_index=True)


def classify(values: pd.Series, factor: float) -> pd.Series:
    edges = [limit * factor for limit, _ in BUY_THRESHOLDS]
    labels = [label for _, label in BUY_THRESHOLDS] + ["full_buy"]
    return pd.Series(pd.cut(values, [-np.inf] + edges + [np.inf], right=False,
                            labels=labels).astype(str), index=values.index)


# =============================================================================
# INTERVALOS POR SÉRIE
# =============================================================================

def series_ci(df: pd.DataFrame, by: list, rng) -> pd.DataFrame:
    """Taxa de vitória por grupo, com IC 95% reamostrando séries inteiras."""
    g = df.groupby(["series"] + by)["win"].agg(["sum", "size"]).reset_index()
    series = g["series"].unique()
    idx = {s: i for i, s in enumerate(series)}
    g["k"] = g["series"].map(idx)
    w = rng.multinomial(len(series), np.full(len(series), 1 / len(series)), size=N_BOOT)
    out = []
    for key, part in g.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        wins = w[:, part["k"]] @ part["sum"].to_numpy()
        n = w[:, part["k"]] @ part["size"].to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = wins / n
        tot_w, tot_n = part["sum"].sum(), part["size"].sum()
        out.append({**dict(zip(by, key)), "vitorias": int(tot_w), "n": int(tot_n),
                    "taxa": tot_w / tot_n,
                    "ic_inf": np.nanpercentile(rate, 2.5), "ic_sup": np.nanpercentile(rate, 97.5),
                    "rara": tot_n < MIN_N_CI})
    return pd.DataFrame(out)


# =============================================================================
# 1. MATRIZES DE CONFRONTO
# =============================================================================

def confront_matrices(sides: pd.DataFrame, rng) -> pd.DataFrame:
    d = sides[sides["buy"].isin(CATS) & sides["buy_opp"].isin(CATS)]
    m = series_ci(d, ["side", "buy", "buy_opp"], rng)
    # Células sem observação ficam explícitas (NA), não como 0%
    full = pd.MultiIndex.from_product([["T", "CT"], CATS, CATS], names=["side", "buy", "buy_opp"])
    return m.set_index(["side", "buy", "buy_opp"]).reindex(full).reset_index()


def check_symmetry(m: pd.DataFrame) -> int:
    """TR (a × b) e CT (b × a) são os mesmos rounds: n igual e taxas complementares."""
    t = m[m["side"] == "T"].set_index(["buy", "buy_opp"])
    ct = m[m["side"] == "CT"].set_index(["buy_opp", "buy"])
    ct.index.names = ["buy", "buy_opp"]
    j = t.join(ct, lsuffix="_t", rsuffix="_ct").dropna(subset=["n_t"])
    bad = (j["n_t"] != j["n_ct"]) | ((j["taxa_t"] + j["taxa_ct"] - 1).abs() > 1e-9)
    return int(bad.sum())


def plot_matrices(m: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, side, title in zip(axes, ["T", "CT"], ["Equipe no lado TR", "Equipe no lado CT"]):
        s = m[m["side"] == side].set_index(["buy", "buy_opp"])
        grid = np.full((4, 4), np.nan)
        for i, a in enumerate(CATS):
            for j, b in enumerate(CATS):
                grid[i, j] = s.loc[(a, b), "taxa"]
        ax.imshow(np.ma.masked_invalid(grid), cmap="RdBu", vmin=0, vmax=1)
        for i, a in enumerate(CATS):
            for j, b in enumerate(CATS):
                r = s.loc[(a, b)]
                if np.isnan(r["taxa"]):
                    txt, color = "sem\nrounds", "#777"
                else:
                    pct = f"{100 * r['taxa']:.0f}%".replace(".", ",")
                    txt = f"{pct}\nn={int(r['n'])}" + (" *" if r["rara"] else "")
                    color = "white" if abs(r["taxa"] - 0.5) > 0.3 else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=color)
        ax.set_xticks(range(4), [LABEL[c] for c in CATS])
        ax.set_yticks(range(4), [LABEL[c] for c in CATS])
        ax.set_xlabel("Compra do adversário")
        ax.set_ylabel("Compra da equipe")
        ax.set_title(title, fontsize=11)
    fig.suptitle("Taxa de vitória por confronto de compras (sem pistol rounds)", fontsize=12)
    fig.text(0.5, 0.01, f"* menos de {MIN_N_CI} rounds", ha="center", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig_matrizes_confronto.png", dpi=200)
    plt.close(fig)


# =============================================================================
# 2. SENSIBILIDADE DOS CORTES
# =============================================================================

def sensitivity(sides: pd.DataFrame, rng) -> tuple:
    d = sides[~sides["round_num"].map(is_pistol_round)].copy()
    base = classify(d["equip_mean"], 1.0)
    # A classificação de referência tem de reproduzir a do banco
    if not (base == d["buy"]).all():
        raise SystemExit("❌ A classificação recalculada difere da do dataset.")
    rates, summary = [], []
    for f in FACTORS:
        d["cat"] = classify(d["equip_mean"], f)
        r = series_ci(d, ["cat"], rng).assign(fator=f)
        rates.append(r)
        r_side = series_ci(d, ["side", "cat"], rng).assign(fator=f)
        rates.append(r_side)
        ordered = r.set_index("cat").reindex(CATS)["taxa"]
        summary.append({"fator": f,
                        "cortes": " / ".join(f"{lim * f:,.0f}".replace(",", ".")
                                             for lim, _ in BUY_THRESHOLDS),
                        "reclassificadas": int((d["cat"] != base).sum()),
                        "pct_reclassificadas": (d["cat"] != base).mean(),
                        "ordem_mantida": bool(ordered.is_monotonic_increasing),
                        **{f"taxa_{c}": ordered[c] for c in CATS}})
    return pd.concat(rates, ignore_index=True), pd.DataFrame(summary)


# =============================================================================
# 3. EQUIPAMENTO COMPRADO × TRAZIDO
# =============================================================================

def bought_vs_carried(db_path: str, rounds: pd.DataFrame) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        e = pd.read_sql("SELECT match_id, round_num, team_label, equip_value, equip_start, "
                        "money_spent FROM economy WHERE round_num > 0", con)
    finally:
        con.close()
    t = team_buys(e).merge(
        e.groupby(["match_id", "round_num", "team_label"])
         .agg(gasto_medio=("money_spent", "mean"), trazido_medio=("equip_start", "mean"))
         .reset_index(), on=["match_id", "round_num", "team_label"])
    t = t[t["buy_team"].isin(CATS)]
    t["sem_compra"] = t["gasto_medio"] < 1000     # mantém o que tinha, gasta pouco
    w = rounds[["match_id", "round_num", "winner_team"]]
    t = t.merge(w, on=["match_id", "round_num"])
    t["win"] = (t["team_label"] == t["winner_team"]).astype(int)
    return (t.groupby("buy_team")
              .agg(equipes_round=("win", "size"), equip_medio=("equip_mean", "mean"),
                   gasto_medio=("gasto_medio", "mean"), trazido_medio=("trazido_medio", "mean"),
                   pct_sem_compra=("sem_compra", "mean"), taxa_vitoria=("win", "mean"))
              .reindex(CATS).reset_index())


# =============================================================================
# CLI
# =============================================================================

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="Análises econômicas complementares")
    ap.add_argument("--db", default="cs2.db")
    ap.add_argument("--csv", default="datasets/model_rounds.csv")
    ap.add_argument("--output", "-o", default="results/economia")
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    rounds = pd.read_csv(args.csv)
    sides = side_table(rounds)
    rng = np.random.default_rng(SEED)

    m = confront_matrices(sides, rng)
    asym = check_symmetry(m)
    if asym:
        raise SystemExit(f"❌ {asym} células sem simetria entre TR e CT")
    m.to_csv(out / "matrizes_confronto.csv", index=False)
    plot_matrices(m, out)
    n_mat = int(m["n"].sum())
    n_ref = int((~sides["round_num"].map(is_pistol_round)).sum())
    log.info(f"  ✔ matrizes: {n_mat} equipes-round = {n_ref} fora dos pistols")

    rates, summary = sensitivity(sides, rng)
    rates.to_csv(out / "sensibilidade_taxas.csv", index=False)
    summary.to_csv(out / "sensibilidade_resumo.csv", index=False)
    log.info("  ✔ sensibilidade")

    bought_vs_carried(args.db, rounds).to_csv(out / "comprado_vs_trazido.csv", index=False)
    log.info(f"💾 Resultados em {out}/")

    pd.set_option("display.width", 160)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
