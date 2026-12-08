"""
cs2_common.py
=============
Regras compartilhadas por extração, preparação, EDA e modelagem. Cada cálculo
existe em um único lugar para que uma correção valha para todos os módulos.
"""

import re
import sqlite3
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

TICKRATE = 64
TRADE_WINDOW = 5 * TICKRATE          # 5 segundos
SIDES = ("T", "CT")
TEAM_NUM = {2: "T", 3: "CT"}
BUY_THRESHOLDS = [(1000, "eco"), (2700, "force_buy"), (4000, "half_buy")]
PISTOL_ROUNDS = (1, 13)              # MR12; a prorrogação começa com dinheiro cheio
BUY_ORDER = ["pistol", "eco", "force_buy", "half_buy", "full_buy"]


# Nome na demo → nome usado na análise. O banco guarda o nome original; a
# equivalência foi conferida pelos elencos (4 ou 5 jogadores em comum).
TEAM_ALIASES = {
    "9z Globant":   "9z",
    "Aurora Gaming": "Aurora",
    "BB TEAM":      "BetBoom",
    "BetBoom Team": "BetBoom",
    "FUT Esports":  "FUT",
    "Team Falcons": "Falcons",
    "Team Spirit":  "Spirit",
    "Team Vitality": "Vitality",
}


def canonical_team(name):
    """Nome unificado do time; nomes sem apelido passam inalterados."""
    return TEAM_ALIASES.get(name, name)


def is_pistol_round(round_num) -> bool:
    return int(round_num) in PISTOL_ROUNDS


def classify_buy(equip_value, round_num) -> str:
    """
    Tipo de compra. Pistol é categoria própria: todos começam com $800, então
    pelo valor do equipamento ele pareceria eco (ou force), mas é um round
    equilibrado, e não uma decisão de economizar.
    """
    if is_pistol_round(round_num):
        return "pistol"
    if pd.isna(equip_value) or equip_value < 0:
        return "unknown"
    for limit, label in BUY_THRESHOLDS:
        if equip_value < limit:
            return label
    return "full_buy"


def buy_types(df: pd.DataFrame, value_col: str = "equip_value") -> list:
    """classify_buy linha a linha."""
    return [classify_buy(v, n) for v, n in zip(df[value_col], df["round_num"])]


def team_buys(economy: pd.DataFrame) -> pd.DataFrame:
    """
    Compra da EQUIPE em cada round, pela média do equipamento dos jogadores.
    Única definição usada por EDA, modelos e regras.
    """
    df = (economy.groupby(["match_id", "round_num", "team_label"])["equip_value"]
          .mean().reset_index(name="equip_mean"))
    df["buy_team"] = buy_types(df, "equip_mean")
    return df


def is_overtime_start(round_num) -> bool:
    """Primeiro round de cada prorrogação (MR3: 25, 31, 37, ...), quando o dinheiro é recarregado."""
    n = int(round_num)
    return n >= 25 and (n - 25) % 6 == 0


def fix_overtime_money(economy: pd.DataFrame, con: sqlite3.Connection) -> pd.DataFrame:
    """
    Corrige economy.money_start no primeiro round de cada prorrogação.

    Nesses rounds, o start_balance da demo traz o saldo de ANTES da recarga da
    prorrogação (o gasto chega a superar o caixa). O caixa real é o saldo no fim
    do freeze time mais o que foi gasto no round. O saldo vem do último snapshot
    de player_ticks até o fim do freeze (no máximo 7 ticks antes, com tick-rate 8).
    Bancos sem player_ticks ficam como estão. Não altera o banco.
    """
    if economy.empty or "money_start" not in economy:
        return economy
    mask = economy["round_num"].map(is_overtime_start)
    if not mask.any():
        return economy
    rows = economy.loc[mask, ["match_id", "round_num"]].drop_duplicates()
    found = []
    for match_id, round_num in rows.itertuples(index=False):
        found.append(pd.read_sql(
            "SELECT pt.match_id, pt.round_num, pt.steam_id, pt.money FROM player_ticks pt "
            "WHERE pt.match_id = ? AND pt.round_num = ? AND pt.tick = ("
            "  SELECT MAX(p2.tick) FROM player_ticks p2 JOIN rounds r "
            "  ON r.match_id = p2.match_id AND r.round_num = p2.round_num "
            "  WHERE p2.match_id = pt.match_id AND p2.round_num = pt.round_num "
            "  AND p2.steam_id = pt.steam_id AND p2.tick <= r.tick_freeze_end)",
            con, params=(int(match_id), int(round_num))))
    bal = pd.concat(found, ignore_index=True) if found else pd.DataFrame()
    if bal.empty:
        return economy
    economy = economy.copy()
    key = ["match_id", "round_num", "steam_id"]
    m = economy.loc[mask, key + ["money_spent"]].reset_index().merge(bal, on=key, how="inner")
    economy.loc[m["index"], "money_start"] = (m["money"] + m["money_spent"]).to_numpy()
    return economy


def demo_key(path) -> str:
    """
    Identificador da demo no banco. Se a pasta é a de um confronto
    ('...-vs-...'), ela faz parte do nome: dois jogos entre os mesmos times no
    mesmo mapa têm arquivos homônimos. Não depende da pasta passada na linha
    de comando.
    """
    path = Path(path).resolve()
    folder = path.parent.name
    return f"{folder}/{path.name}" if "-vs-" in folder.lower() else path.name


def series_key(demo_file: str) -> str:
    """
    Chave da série (MD3/MD5): a pasta do confronto, se houver; senão o nome do
    arquivo, ignorando a ordem dos times ('a-vs-b' = 'b-vs-a').
    """
    path = PurePosixPath(str(demo_file))
    if len(path.parts) > 1:
        return str(path.parent)          # sem lower(): o id da pasta diferencia maiúsculas
    stem = path.stem.lower()
    key = re.sub(r"-m\d+(-.*)?$", "", stem) or stem
    teams = key.split("-vs-")
    return "-vs-".join(sorted(teams)) if len(teams) == 2 else key


def side_lookup(economy: pd.DataFrame) -> pd.DataFrame:
    """(match_id, round_num, steam_id) → lado naquele round."""
    e = economy[economy["team_label"].isin(SIDES)]
    return (e[["match_id", "round_num", "steam_id", "team_label"]]
            .dropna(subset=["steam_id"])
            .drop_duplicates(["match_id", "round_num", "steam_id"]))


def fill_kill_teams(kills: pd.DataFrame, economy: pd.DataFrame) -> pd.DataFrame:
    """Completa attacker_team/victim_team pela economy quando vierem vazios."""
    if kills.empty or economy.empty:
        return kills
    sides = side_lookup(economy)
    for who in ("attacker", "victim"):
        look = sides.rename(columns={"steam_id": f"{who}_steam_id", "team_label": "_side"})
        kills = kills.merge(look, on=["match_id", "round_num", f"{who}_steam_id"], how="left")
        team = kills[f"{who}_team"].where(kills[f"{who}_team"].isin(SIDES))
        kills[f"{who}_team"] = team.fillna(kills.pop("_side"))
    return kills


def is_enemy_kill(kills: pd.DataFrame) -> pd.Series:
    """Exclui suicídio, dano do mundo (queda/C4) e fogo amigo."""
    return (kills["attacker_steam_id"].notna()
            & (kills["attacker_steam_id"] != kills["victim_steam_id"])
            & kills["attacker_team"].isin(SIDES)
            & kills["victim_team"].isin(SIDES)
            & (kills["attacker_team"] != kills["victim_team"]))


def mark_trades(kills: pd.DataFrame, window: int = TRADE_WINDOW) -> pd.DataFrame:
    """
    is_trade_kill: matou um adversário que, até `window` ticks antes, havia
                   matado um colega do atacante.
    was_traded:    a vítima desta linha foi vingada dentro da janela.
    """
    df = kills.sort_values(["match_id", "round_num", "tick"]).reset_index(drop=True)
    trade = np.zeros(len(df), dtype=int)
    traded = np.zeros(len(df), dtype=int)
    if len(df):
        for _, g in df[is_enemy_kill(df)].groupby(["match_id", "round_num"], sort=False):
            ix = g.index.to_numpy()
            tick = g["tick"].to_numpy()
            att = g["attacker_steam_id"].to_numpy()
            vic = g["victim_steam_id"].to_numpy()
            for i in range(len(g)):
                for j in range(i):
                    # i vinga j: a vítima de i é quem matou em j. Como ambas são
                    # kills em adversários, atacante de i e vítima de j são colegas.
                    if vic[i] == att[j] and tick[i] - tick[j] <= window:
                        trade[ix[i]] = 1
                        traded[ix[j]] = 1
    df["is_trade_kill"] = trade
    df["was_traded"] = traded
    return df


def live_only(events: pd.DataFrame, rounds: pd.DataFrame) -> pd.DataFrame:
    """Mantém só eventos até a decisão do round (descarta exit kills etc.)."""
    if events.empty:
        return events
    lim = rounds[["match_id", "round_num", "tick_round_end"]]
    e = events.merge(lim, on=["match_id", "round_num"], how="inner")
    return e[e["tick"] <= e["tick_round_end"]].drop(columns="tick_round_end")


def first_enemy_kills(kills: pd.DataFrame, rounds: pd.DataFrame) -> pd.DataFrame:
    """Primeira eliminação válida por round; em empate de tick, ordem de gravação."""
    valid = live_only(kills[is_enemy_kill(kills)], rounds)
    order = ["tick", "id"] if "id" in valid else ["tick"]
    return valid.sort_values(order, kind="stable").drop_duplicates(["match_id", "round_num"])


# =============================================================================
# AMOSTRAGEM DE player_ticks
# =============================================================================

def tick_gap(con: sqlite3.Connection) -> int:
    """Espaçamento entre snapshots gravados (8 com --tick-rate 8)."""
    first = con.execute("SELECT MIN(match_id) FROM player_ticks").fetchone()[0]
    if first is None:
        return 1
    ticks = [r[0] for r in con.execute(
        "SELECT DISTINCT tick FROM player_ticks WHERE match_id = ? "
        "ORDER BY tick LIMIT 500", (first,))]
    gaps = np.diff(ticks)
    return max(1, int(np.median(gaps))) if len(gaps) else 1


def snapshot_filter(con: sqlite3.Connection, every: int, col: str = "tick") -> str:
    """
    SQL que escolhe 1 a cada `every` SNAPSHOTS (todos os jogadores do tick).

    Filtrar por `tick % N` não serve: com ticks gravados de 8 em 8, só
    sobrevivem partidas cujo resto coincide com N. A divisão inteira pelo
    espaçamento transforma o tick em índice de snapshot e elimina o problema.
    """
    if every <= 1:
        return "1=1"
    return f"(({col} / {tick_gap(con)}) % {int(every)} = 0)"


def after_freeze(alias: str) -> str:
    """
    SQL: só ticks de rounds válidos a partir do fim do freeze time. Durante o
    freeze todos ficam parados no spawn, o que dominaria heatmaps e zonas.
    """
    return (f"{alias}.round_num > 0 AND {alias}.tick >= ("
            f"SELECT r.tick_freeze_end FROM rounds r WHERE r.match_id = {alias}.match_id "
            f"AND r.round_num = {alias}.round_num)")


def sample_ticks(db_path: str, cols: list, match_id: int = None,
                 n: int = 500_000, where: str = "1=1") -> pd.DataFrame:
    """Amostra ~n linhas de jogadores vivos em rounds válidos, sem LIMIT."""
    cond = f"alive = 1 AND round_num > 0 AND {where}"
    if match_id is not None:
        cond += f" AND match_id = {int(match_id)}"
    con = sqlite3.connect(db_path)
    try:
        total = con.execute(f"SELECT COUNT(*) FROM player_ticks WHERE {cond}").fetchone()[0]
        every = max(1, -(-total // n))
        return pd.read_sql(f"SELECT {', '.join(cols)} FROM player_ticks "
                           f"WHERE {cond} AND {snapshot_filter(con, every)}", con)
    finally:
        con.close()
