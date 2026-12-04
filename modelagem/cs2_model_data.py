"""
cs2_model_data.py
=================
Construção dos datasets de modelagem do TCC 2 a partir do banco SQLite
gerado pelo cs2_pipeline.py (tabelas matches, rounds, economy, kills, grenades).

Unidade de análise: o ROUND.

Dois formatos de saída:

  build_round_dataset()  → 1 linha por round, alvo t_win (o lado T venceu?)
                           Usado pelos modelos de classificação.

  build_side_dataset()   → 2 linhas por round (perspectiva T e perspectiva CT),
                           alvo win. Usado pelas regras de associação, em que
                           cada (round, lado) vira uma "cesta".

Grupos de variáveis
-------------------
  PRÉ-ROUND (conhecidas no fim do freeze time — sem vazamento do resultado):
    mapa, número do round, round de pistol, metade (1ª/2ª/prorrogação),
    placar de cada equipe ANTES do round, resultado do round anterior,
    valor de equipamento por lado, rifles, AWPs, colete, capacete, kits.

  INTRA-ROUND (ocorrem durante o round, mas antes do primeiro contato decisivo):
    lado que fez o opening kill, tempo até o opening kill, arma do opening kill,
    granadas usadas por cada lado ANTES do opening kill.

  Nunca entram como feature: total de kills do round, sobreviventes, motivo
  de vitória — esses praticamente definem o resultado (vazamento).

Decisões de implementação (ver notas técnicas do projeto)
----------------------------------------------------------
  * Kills: só rounds válidos e até a decisão do round (tick_round_end). Suicídio,
    queda, C4 e fogo amigo não contam como opening kill.
  * "Granada usada antes do opening" = granada DETONADA até o opening kill.
  * O placar por equipe é reconstruído pelo elenco (steam_ids da economy), o
    que respeita as trocas de lado no intervalo e na prorrogação.
  * equip_inicio_total soma economy.equip_start (equipamento trazido do round
    anterior); dinheiro_total soma economy.money_start (caixa no início).

Uso:
  python modelagem/cs2_model_data.py cs2.db --output datasets/
"""

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # raiz: cs2_common
from cs2_common import (SIDES, TICKRATE, canonical_team, fill_kill_teams, fix_overtime_money,
                        is_enemy_kill,
                        is_pistol_round, live_only, series_key, side_lookup, team_buys)

log = logging.getLogger("cs2_model_data")

GRENADE_COLS = {
    "SmokeGrenade": "smokes",
    "Flashbang": "flashes",
    "HEGrenade": "hes",
    "Inferno": "molotovs",   # molotov e incendiária detonam como inferno
}


# =============================================================================
# LEITURA
# =============================================================================

def _read(conn, sql: str) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn)


def load_tables(db_path: str) -> dict:
    """Carrega as tabelas necessárias (player_ticks não é lida — pesada demais)."""
    conn = sqlite3.connect(db_path)
    try:
        t = {
            "matches": _read(conn, "SELECT id AS match_id, demo_file, map_name FROM matches"),
            "rounds": _read(conn, """
                SELECT match_id, round_num, tick_start, tick_freeze_end, tick_round_end,
                       winner_team, win_reason_label, t_team_name, ct_team_name
                FROM rounds
                WHERE round_num > 0 AND winner_team IN ('T', 'CT')
            """),
            "economy": _read(conn, """
                SELECT match_id, round_num, steam_id, team_label,
                       money_start, money_spent, equip_start, equip_value, buy_type,
                       has_rifle, has_awp, has_armor, has_helmet, has_defuser
                FROM economy
                WHERE round_num > 0 AND team_label IN ('T', 'CT')
            """),
            "kills": _read(conn, """
                SELECT match_id, round_num, tick, attacker_steam_id, attacker_team,
                       victim_steam_id, victim_team, weapon
                FROM kills
                WHERE round_num > 0
            """),
            "grenades": _read(conn, """
                SELECT match_id, round_num, tick, thrower_steam_id, thrower_team,
                       grenade_type
                FROM grenades
                WHERE round_num > 0
            """),
        }
        t["economy"] = fix_overtime_money(t["economy"], conn)
    finally:
        conn.close()

    for name, df in t.items():
        log.info(f"  {name:<9}: {len(df):>8,} linhas")
    return t


# =============================================================================
# AUXILIARES
# =============================================================================

def round_phase(round_num: int) -> str:
    """CS2 usa MR12: 1–12 primeira metade, 13–24 segunda, 25+ prorrogação."""
    if round_num <= 12:
        return "1a_metade"
    if round_num <= 24:
        return "2a_metade"
    return "prorrogacao"


# =============================================================================
# 1. ECONOMIA POR LADO (pré-round)
# =============================================================================

def economy_features(economy: pd.DataFrame) -> pd.DataFrame:
    g = economy.groupby(["match_id", "round_num", "team_label"])
    agg = g.agg(
        equip_total=("equip_value", "sum"),
        equip_inicio_total=("equip_start", "sum"),
        dinheiro_total=("money_start", "sum"),
        rifles=("has_rifle", "sum"),
        awps=("has_awp", "sum"),
        armors=("has_armor", "sum"),
        helmets=("has_helmet", "sum"),
        defusers=("has_defuser", "sum"),
        n_players=("steam_id", "nunique"),
    ).reset_index()
    agg = agg.merge(team_buys(economy), on=["match_id", "round_num", "team_label"])

    wide = agg.pivot(index=["match_id", "round_num"], columns="team_label")
    wide.columns = [f"{side.lower()}_{col}" for col, side in wide.columns]
    wide = wide.reset_index()

    for col in ["equip_total", "rifles", "awps"]:
        if f"t_{col}" in wide and f"ct_{col}" in wide:
            wide[f"diff_{col}"] = wide[f"t_{col}"] - wide[f"ct_{col}"]
    return wide


# =============================================================================
# 2. PLACAR POR EQUIPE (reconstruído pelo elenco)
# =============================================================================

def team_context(rounds: pd.DataFrame, economy: pd.DataFrame) -> pd.DataFrame:
    """
    Identifica as duas equipes de cada mapa pelo elenco e calcula, para cada
    round, o placar ANTES do round e o resultado do round anterior,
    na perspectiva do lado T e do lado CT.
    """
    rows = []
    for match_id, r_match in rounds.groupby("match_id"):
        e_match = economy[economy["match_id"] == match_id]
        if e_match.empty:
            continue
        first_round = e_match["round_num"].min()
        roster_a = set(e_match[(e_match["round_num"] == first_round)
                               & (e_match["team_label"] == "T")]["steam_id"])
        if not roster_a:
            continue

        score = {"A": 0, "B": 0}
        last_winner = None
        for _, r in r_match.sort_values("round_num").iterrows():
            t_players = set(e_match[(e_match["round_num"] == r["round_num"])
                                    & (e_match["team_label"] == "T")]["steam_id"])
            if not t_players:
                continue
            # Equipe que está de T neste round = maior sobreposição de elenco
            overlap_a = len(t_players & roster_a)
            t_team = "A" if overlap_a >= len(t_players) / 2 else "B"
            ct_team = "B" if t_team == "A" else "A"

            rows.append({
                "match_id": match_id,
                "round_num": r["round_num"],
                "t_score_before": score[t_team],
                "ct_score_before": score[ct_team],
                "t_won_prev": (np.nan if last_winner is None
                               else int(last_winner == t_team)),
            })
            winner = t_team if r["winner_team"] == "T" else ct_team
            score[winner] += 1
            last_winner = winner

    ctx = pd.DataFrame(rows)
    if not ctx.empty:
        ctx["score_diff"] = ctx["t_score_before"] - ctx["ct_score_before"]
    return ctx


# =============================================================================
# 3. OPENING KILL E UTILIDADE ANTES DO PRIMEIRO CONTATO (intra-round)
# =============================================================================

def opening_features(kills: pd.DataFrame, grenades: pd.DataFrame,
                     rounds: pd.DataFrame, economy: pd.DataFrame) -> pd.DataFrame:
    sides = side_lookup(economy)
    k = fill_kill_teams(kills, economy)
    # Ordenação estável: kills no mesmo tick ficam na ordem dos eventos da demo
    k = live_only(k[is_enemy_kill(k)], rounds).sort_values("tick", kind="stable")
    k["killer_side"] = k["attacker_team"]
    first = k.groupby(["match_id", "round_num"]).head(1)

    op = first[["match_id", "round_num", "tick", "killer_side", "weapon"]].rename(
        columns={"tick": "opening_tick", "killer_side": "opening_side",
                 "weapon": "opening_weapon"})
    op = rounds[["match_id", "round_num", "tick_freeze_end", "tick_round_end"]].merge(
        op, on=["match_id", "round_num"], how="left")

    # 1 = TR fez a abertura, 0 = CT. Round sem eliminação em adversário (todos
    # decididos pela bomba) fica em 0,5: nenhum lado abriu vantagem numérica.
    # Imputar a mediana (0) diria, sem base, que o CT abriu.
    op["opening_t"] = (op["opening_side"] == "T").astype(float)
    op.loc[op["opening_side"].isna(), "opening_t"] = 0.5
    op["opening_awp"] = op["opening_weapon"].fillna("").str.lower().str.contains("awp").astype(int)
    op["time_to_opening_s"] = (op["opening_tick"] - op["tick_freeze_end"]) / TICKRATE

    # --- Granadas DETONADAS até o opening kill. Sem opening kill, a contagem fica
    # indefinida (NaN, imputada dentro de cada partição): contar até o fim do
    # round usaria informação posterior ao corte dos demais rounds.
    g = grenades.copy()
    g = g.merge(sides.rename(columns={"steam_id": "thrower_steam_id",
                                      "team_label": "thrower_side"}),
                on=["match_id", "round_num", "thrower_steam_id"], how="left")
    g["thrower_side"] = g["thrower_side"].fillna(
        g["thrower_team"].where(g["thrower_team"].isin(SIDES)))
    g = g[g["grenade_type"].isin(GRENADE_COLS) & g["thrower_side"].isin(SIDES)]

    g = g.merge(op[["match_id", "round_num", "tick_freeze_end", "opening_tick", "tick_round_end"]],
                on=["match_id", "round_num"], how="inner")
    g = g[g["opening_tick"].notna() & (g["tick"] <= g["opening_tick"])]
    # Granadas lançadas antes do freeze_end não existem no jogo; o filtro protege
    # contra atribuição de round imprecisa
    g = g[g["tick_freeze_end"].isna() | (g["tick"] >= g["tick_freeze_end"])]

    g["gcol"] = g["grenade_type"].map(GRENADE_COLS)
    counts = (g.groupby(["match_id", "round_num", "thrower_side", "gcol"])
                .size().unstack(["thrower_side", "gcol"], fill_value=0))
    counts.columns = [f"{side.lower()}_{gcol}_pre" for side, gcol in counts.columns]
    counts = counts.reset_index()

    out = op.drop(columns=["tick_freeze_end", "tick_round_end", "opening_tick",
                           "opening_weapon"]).merge(counts, on=["match_id", "round_num"],
                                                    how="left")
    for side in ("t", "ct"):
        for gcol in GRENADE_COLS.values():
            c = f"{side}_{gcol}_pre"
            if c not in out:
                out[c] = 0
            out[c] = out[c].fillna(0).astype(float)
            out.loc[out["opening_side"].isna(), c] = np.nan
        out[f"{side}_util_pre"] = out[[f"{side}_{gc}_pre" for gc in GRENADE_COLS.values()]].sum(
            axis=1, min_count=1)   # indefinida se as contagens forem
    out["diff_util_pre"] = out["t_util_pre"] - out["ct_util_pre"]
    return out


# =============================================================================
# 4. DATASET FINAL — 1 LINHA POR ROUND
# =============================================================================

PRE_ROUND_FEATURES = [
    "round_num",
    "t_score_before", "ct_score_before", "t_won_prev",
    "t_equip_total", "ct_equip_total",
    "t_rifles", "ct_rifles",
    "t_awps", "ct_awps",
    "t_armors", "ct_armors", "t_helmets", "ct_helmets", "ct_defusers",
]
# is_pistol fica no CSV, mas fora dos modelos: equivale à categoria "pistol" de
# t_buy_team e ct_buy_team.
PRE_ROUND_CATEGORICAL = ["map_name", "phase", "t_buy_team", "ct_buy_team"]

IN_ROUND_FEATURES = [
    "opening_t", "opening_awp", "time_to_opening_s",
    "t_smokes_pre", "t_flashes_pre", "t_hes_pre", "t_molotovs_pre",
    "ct_smokes_pre", "ct_flashes_pre", "ct_hes_pre", "ct_molotovs_pre",
]

# Diferenças T − CT e totais de utilidade: combinações lineares exatas de colunas já presentes nas
# listas acima. Ficam no CSV (úteis para EDA e regras de associação), mas
# não entram nos modelos, para não tornar instáveis os coeficientes da
# logística nem dividir artificialmente a importância por permutação.
DIFF_COLUMNS = ["score_diff", "diff_equip_total", "diff_rifles", "diff_util_pre",
                "t_util_pre", "ct_util_pre"]


def build_round_dataset(db_path: str) -> pd.DataFrame:
    log.info(f"📂 Lendo {db_path}")
    t = load_tables(db_path)
    rounds, economy = t["rounds"], t["economy"]

    df = rounds.merge(t["matches"], on="match_id", how="left")
    df["series"] = df["demo_file"].apply(series_key)
    # Só para a avaliação por equipe; não são variáveis dos modelos
    for side in ("t", "ct"):
        df[f"{side}_team"] = df[f"{side}_team_name"].map(canonical_team)
    df["t_win"] = (df["winner_team"] == "T").astype(int)
    df["is_pistol"] = df["round_num"].map(is_pistol_round).astype(int)
    df["phase"] = df["round_num"].apply(round_phase)

    df = df.merge(economy_features(economy), on=["match_id", "round_num"], how="left")
    df = df.merge(team_context(rounds, economy), on=["match_id", "round_num"], how="left")
    df = df.merge(opening_features(t["kills"], t["grenades"], rounds, economy),
                  on=["match_id", "round_num"], how="left")

    # Rounds sem snapshot econômico de algum dos lados não servem ao modelo
    before = len(df)
    df = df.dropna(subset=["t_equip_total", "ct_equip_total"])
    if len(df) < before:
        log.warning(f"  ⚠ {before - len(df)} rounds sem economia de um dos lados foram descartados")

    # Controle de qualidade: lados com número de jogadores diferente de 5
    odd = df[(df["t_n_players"] != 5) | (df["ct_n_players"] != 5)]
    if len(odd):
        log.warning(f"  ⚠ {len(odd)} rounds com contagem de jogadores ≠ 5 em algum lado "
                    f"(verificar coaches/desconexões)")

    constant = [c for c in PRE_ROUND_FEATURES + IN_ROUND_FEATURES
                if c in df.columns and df[c].nunique(dropna=False) <= 1]
    if constant:
        log.warning(f"  ⚠ Variáveis constantes (provável falha de extração): {constant}")

    keep = (["match_id", "series", "t_team", "ct_team", "map_name", "round_num", "phase",
             "winner_team", "win_reason_label", "t_win", "is_pistol", "t_buy_team", "ct_buy_team", "opening_side"]
            + [c for c in PRE_ROUND_FEATURES + IN_ROUND_FEATURES + DIFF_COLUMNS
               if c not in ("round_num",)])
    keep = list(dict.fromkeys(c for c in keep if c in df.columns))
    df = df[keep].sort_values(["match_id", "round_num"]).reset_index(drop=True)

    log.info(f"✅ Dataset por round: {len(df):,} rounds | {df['match_id'].nunique()} mapas | "
             f"{df['series'].nunique()} séries | taxa de vitória T = {df['t_win'].mean():.3f}")
    return df


# =============================================================================
# 5. DATASET POR LADO — 2 LINHAS POR ROUND (regras de associação)
# =============================================================================

def build_side_dataset(round_df: pd.DataFrame) -> pd.DataFrame:
    """Reescreve cada round nas perspectivas T e CT ("minha equipe" x "adversário")."""
    parts = []
    for side, opp in (("T", "CT"), ("CT", "T")):
        s, o = side.lower(), opp.lower()
        p = pd.DataFrame({
            "match_id": round_df["match_id"],
            "series": round_df["series"],
            "map_name": round_df["map_name"],
            "round_num": round_df["round_num"],
            "phase": round_df["phase"],
            "is_pistol": round_df["is_pistol"],
            "side": side,
            "win": (round_df["winner_team"] == side).astype(int),
            "buy_team": round_df[f"{s}_buy_team"],
            "buy_opp": round_df[f"{o}_buy_team"],
            "equip_diff": round_df[f"{s}_equip_total"] - round_df[f"{o}_equip_total"],
            "awps": round_df[f"{s}_awps"],
            "score_diff": (round_df["score_diff"] if side == "T" else -round_df["score_diff"]),
            "won_prev": (round_df["t_won_prev"] if side == "T" else 1 - round_df["t_won_prev"]),
            "opening_won": np.where(round_df["opening_side"].isna(), np.nan,
                                    (round_df["opening_side"] == side).astype(float)),
            "smokes_pre": round_df[f"{s}_smokes_pre"],
            "flashes_pre": round_df[f"{s}_flashes_pre"],
            "molotovs_pre": round_df[f"{s}_molotovs_pre"],
            "util_pre": round_df[f"{s}_util_pre"],
            "util_pre_opp": round_df[f"{o}_util_pre"],
        })
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


# =============================================================================
# CLI
# =============================================================================

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="Gera os datasets de modelagem (TCC 2)")
    ap.add_argument("db", help="Caminho do banco SQLite (ex.: cs2.db)")
    ap.add_argument("--output", "-o", default="datasets", help="Pasta de saída")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rounds = build_round_dataset(args.db)
    rounds.to_csv(out / "model_rounds.csv", index=False)
    build_side_dataset(rounds).to_csv(out / "model_sides.csv", index=False)
    log.info(f"💾 Salvo em {out}/model_rounds.csv e {out}/model_sides.csv")


if __name__ == "__main__":
    main()
