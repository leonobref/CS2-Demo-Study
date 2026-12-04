"""
cs2_granadas_janela.py
======================
Granadas em janelas fixas de tempo (revisão do TCC, P2-06).

No cenário pós-abertura, as granadas são contadas até a primeira eliminação, e
por isso cada round tem uma janela de duração diferente. Aqui o corte é fixo:
10, 20 ou 30 segundos após o fim do freeze time (fixados antes da execução).

Para cada janela:
  - população elegível: rounds ainda não decididos no instante do corte;
  - comparação: regressão logística com as variáveis pré-round contra a mesma
    regressão com as contagens de granadas de cada lado e tipo DETONADAS até o
    corte. A primeira eliminação NÃO entra, para isolar o que as granadas
    acrescentam à economia;
  - mesmas regras de validação do trabalho (partições por série, previsões fora
    da amostra) e IC 95% da diferença de AUC por bootstrap de séries.

Também informa em quantos rounds elegíveis a primeira eliminação já tinha
acontecido no corte, porque nesses rounds as granadas convivem com a abertura.

Uso:
  python modelagem/cs2_granadas_janela.py --db cs2.db --csv datasets/model_rounds.csv \
      --output results/granadas_janela
"""

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # raiz: cs2_common
from cs2_classification import SCENARIOS, TARGET, make_models
from cs2_common import SIDES, TICKRATE, side_lookup
from cs2_model_data import GRENADE_COLS
from cs2_robustness import diff_ci, folds, oof, series_bootstrap

log = logging.getLogger("cs2_granadas_janela")
WINDOWS = [10, 20, 30]      # segundos após o freeze time, fixados antes da execução


def load(db_path: str) -> tuple:
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        g = pd.read_sql("SELECT match_id, round_num, tick, thrower_steam_id, thrower_team, grenade_type "
                        "FROM grenades WHERE round_num > 0", con)
        r = pd.read_sql("SELECT match_id, round_num, tick_freeze_end, tick_round_end FROM rounds "
                        "WHERE round_num > 0", con)
        e = pd.read_sql("SELECT match_id, round_num, steam_id, team_label FROM economy "
                        "WHERE round_num > 0", con)
    finally:
        con.close()
    # Lado do lançador no round, como no dataset de modelagem
    sides = side_lookup(e).rename(columns={"steam_id": "thrower_steam_id", "team_label": "side"})
    g = g.merge(sides, on=["match_id", "round_num", "thrower_steam_id"], how="left")
    g["side"] = g["side"].fillna(g["thrower_team"].where(g["thrower_team"].isin(SIDES)))
    g = g[g["grenade_type"].isin(GRENADE_COLS) & g["side"].isin(SIDES)]
    return g.merge(r, on=["match_id", "round_num"]), r


def window_features(g: pd.DataFrame, rounds: pd.DataFrame, seconds: int) -> pd.DataFrame:
    cut = rounds["tick_freeze_end"] + seconds * TICKRATE
    alive = rounds.loc[rounds["tick_round_end"] > cut, ["match_id", "round_num"]]
    gg = g[(g["tick"] >= g["tick_freeze_end"]) &
           (g["tick"] <= g["tick_freeze_end"] + seconds * TICKRATE)].copy()
    gg["col"] = gg["side"].str.lower() + "_" + gg["grenade_type"].map(GRENADE_COLS) + "_janela"
    c = gg.groupby(["match_id", "round_num", "col"]).size().unstack(fill_value=0).reset_index()
    out = alive.merge(c, on=["match_id", "round_num"], how="left")
    for s in ("t", "ct"):
        for gcol in GRENADE_COLS.values():
            name = f"{s}_{gcol}_janela"
            out[name] = out[name].fillna(0) if name in out else 0
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="Granadas em janelas fixas de tempo")
    ap.add_argument("--db", default="cs2.db")
    ap.add_argument("--csv", default="datasets/model_rounds.csv")
    ap.add_argument("--output", "-o", default="results/granadas_janela")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(args.csv)
    g, rounds = load(args.db)
    pre = SCENARIOS["pre"][0] + SCENARIOS["pre"][1]
    logit = make_models()["logistica"]
    rows = []
    for w in WINDOWS:
        f = window_features(g, rounds, w)
        df = base.merge(f, on=["match_id", "round_num"], how="inner").reset_index(drop=True)
        gcols = [c for c in f.columns if c.endswith("_janela")]
        y = df[TARGET].values
        cv = folds(df)
        p_pre = oof(df, pre, logit, cv)
        p_gr = oof(df, pre + gcols, logit, cv)
        ci = diff_ci(y, p_gr, p_pre, series_bootstrap(df, args.n_boot))
        opened = (df["time_to_opening_s"] <= w).mean()
        rows.append({"janela_s": w, "rounds_elegiveis": len(df),
                     "pct_com_abertura_no_corte": opened,
                     "granadas_medias_por_round": df[gcols].sum(axis=1).mean(),
                     "auc_pre": roc_auc_score(y, p_pre), "auc_pre_granadas": roc_auc_score(y, p_gr),
                     "ganho_auc": ci["dif_auc"], "ic_inf": ci["ic_inf"], "ic_sup": ci["ic_sup"]})
        log.info(f"  ✔ janela {w}s: {len(df)} rounds, ganho {ci['dif_auc']:+.4f} "
                 f"[{ci['ic_inf']:+.4f}, {ci['ic_sup']:+.4f}]")
    res = pd.DataFrame(rows)
    res.to_csv(out / "granadas_janela.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
