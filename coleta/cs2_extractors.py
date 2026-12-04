"""
cs2_extractors.py
=================
Extração de eventos de demos CS2 via demoparser2 (>= 0.42.2).

  - extract_rounds()   → rounds válidos (numeração oficial da demo)
  - extract_economy()  → estado de cada jogador no fim do freeze time
  - extract_kills()    → eliminações
  - extract_grenades() → granadas (posição de DETONAÇÃO)
  - extract_ticks()    → posicionamento por tick (tabela pesada)
"""

import logging
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from demoparser2 import DemoParser

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # raiz: cs2_common
from cs2_common import TEAM_NUM, TICKRATE, buy_types

log = logging.getLogger("cs2_extractors")

# A demo traz o motivo como número ou como texto, conforme a versão do parser.
# Atenção: 't_killed' = os T foram eliminados, portanto vitória CT.
WIN_REASON_MAP = {
    1:  "bomb_exploded",
    7:  "bomb_defused",
    8:  "t_killed",
    9:  "ct_killed",
    12: "time_ran_out",
    17: "t_surrender",
    18: "ct_surrender",
}
WIN_REASON_CODE = {label: code for code, label in WIN_REASON_MAP.items()}

# Molotov e incendiária chegam como inferno_startburn (não há molotov_detonate)
GRENADE_TYPE_MAP = {
    "flashbang_detonate":    "Flashbang",
    "hegrenade_detonate":    "HEGrenade",
    "smokegrenade_detonate": "SmokeGrenade",
    "inferno_startburn":     "Inferno",
    "decoy_started":         "Decoy",
}
GRENADE_END = {"smokegrenade_detonate": "smokegrenade_expired",
               "inferno_startburn": "inferno_expire"}

# Nomes como aparecem na prop `inventory` (active_weapon é só um handle inteiro)
RIFLES = {"AK-47", "M4A4", "M4A1-S", "AWP", "SG 553", "AUG", "FAMAS", "Galil AR", "SSG 08"}

PLAYER_PROPS = [
    "X", "Y", "Z", "yaw", "pitch",
    "health", "armor_value", "is_alive", "team_num",
    "active_weapon_name", "has_defuser", "has_helmet",
    "flash_duration", "duck_amount", "DUCK",
    "velocity_X", "velocity_Y", "velocity_Z",
    "is_scoped", "spotted", "balance",
]

MAX_SPEED = 3500          # limite do motor (sv_maxvelocity)

SNAPSHOT_PROPS = [
    "team_num", "team_clan_name", "total_rounds_played", "team_rounds_total",
    "inventory", "armor_value", "has_helmet", "has_defuser",
    "current_equip_value", "round_start_equip_value",
    "start_balance", "balance", "cash_spent_this_round",
]


# =============================================================================
# UTILITÁRIOS
# =============================================================================

def _event(parser: DemoParser, event: str, player: list = None) -> pd.DataFrame:
    """
    Vazio SÓ quando o evento não ocorreu. Erros do parser (EntityNotFound,
    IllegalPathOp...) sobem: escondê-los fazia demos ilegíveis parecerem demos
    sem eventos.
    """
    df = parser.parse_event(event, **({"player": player} if player else {}))
    return df if isinstance(df, pd.DataFrame) else pd.DataFrame()


def _ticks_of(df: pd.DataFrame) -> list:
    return sorted({int(t) for t in df["tick"].dropna()}) if "tick" in df else []


def _col(df: pd.DataFrame, name: str, default=None) -> pd.Series:
    return df[name] if name in df else pd.Series(default, index=df.index, dtype=object)


def _num(df: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(_col(df, name))


def _steam_id(s: pd.Series) -> pd.Series:
    """Sempre texto (parse_ticks devolve uint64; eventos devolvem str)."""
    return pd.Series([None if pd.isna(v) else str(v) for v in s], index=s.index, dtype=object)


def _assign_rounds(df: pd.DataFrame, rounds: pd.DataFrame) -> pd.DataFrame:
    """round_num pelo tick; -1 fora dos rounds válidos (warmup, faca, reinícios)."""
    df = df.copy()
    df["round_num"] = -1
    for r in rounds.itertuples():
        df.loc[(df["tick"] >= r.tick_start) & (df["tick"] <= r.tick_end), "round_num"] = r.round_num
    return df


# =============================================================================
# 1. ROUNDS
# =============================================================================

def freeze_snapshot(parser: DemoParser) -> pd.DataFrame:
    """Estado de todos os jogadores em cada fim de freeze time."""
    ticks = _ticks_of(_event(parser, "round_freeze_end"))
    if not ticks:
        return pd.DataFrame()
    snap = parser.parse_ticks(SNAPSHOT_PROPS, ticks=ticks)
    # Faltar uma prop geraria colunas zeradas sem aviso: melhor falhar aqui.
    missing = set(SNAPSHOT_PROPS) - {"team_clan_name"} - set(snap.columns)
    if missing:
        raise RuntimeError(f"Demo sem as props obrigatórias: {sorted(missing)}")
    snap = snap[snap["team_num"].isin(list(TEAM_NUM))].copy()
    snap["side"] = snap["team_num"].astype(int).map(TEAM_NUM)
    snap["steam_id"] = _steam_id(snap["steamid"])
    return snap


def _parse_winner(value):
    return {"T": "T", "2": "T", "2.0": "T", "CT": "CT", "3": "CT", "3.0": "CT"}.get(str(value))


def _parse_reason(value):
    if value is None or pd.isna(value):
        return None, None
    try:
        code = int(value)
        return code, WIN_REASON_MAP.get(code, f"reason_{code}")
    except (TypeError, ValueError):
        return WIN_REASON_CODE.get(str(value)), str(value)


def extract_rounds(parser: DemoParser, snap: pd.DataFrame) -> pd.DataFrame:
    """
    Um round por valor de total_rounds_played no fim do freeze time.

    O contador da demo resolve faca, warmup, reinício e restauração de backup:
    se um round é rejogado, prevalece a última versão. Os nomes das equipes são
    lidos em cada round, sem supor quando há troca de lado.

    tick_round_end = decisão do round; tick_end = round_officially_ended.
    t_score/ct_score = placar, após o round, da EQUIPE que jogou em cada lado.
    """
    log.info("  → Extraindo rounds...")
    ends = _event(parser, "round_end")
    if snap.empty or ends.empty:
        raise RuntimeError("Demo sem eventos de round (freeze_end/round_end)")

    ends = ends.copy()
    ends["winner_team"] = [_parse_winner(v) for v in _col(ends, "winner")]
    ends = ends[ends["winner_team"].notna()].sort_values("tick")
    starts = _ticks_of(_event(parser, "round_start"))
    official = _ticks_of(_event(parser, "round_officially_ended"))
    freezes = sorted(int(t) for t in snap["tick"].unique())

    valid = {}
    for i, freeze in enumerate(freezes):
        nxt = freezes[i + 1] if i + 1 < len(freezes) else np.inf
        after = ends[(ends["tick"] > freeze) & (ends["tick"] < nxt)]
        if after.empty:
            continue
        end = after.iloc[0]
        s = snap[snap["tick"] == freeze]
        name, score = {}, {}
        for side in ("T", "CT"):
            p = s[s["side"] == side]
            clan = _col(p, "team_clan_name").dropna()
            clan = clan[clan != ""]
            name[side] = str(clan.iloc[0]) if len(clan) else None
            rounds_won = p["team_rounds_total"].dropna()
            score[side] = (int(rounds_won.iloc[0]) if len(rounds_won) else 0) \
                + int(end["winner_team"] == side)
        tick_re = int(end["tick"])
        code, label = _parse_reason(end.get("reason"))
        num = int(s["total_rounds_played"].max()) + 1
        valid[num] = {
            "round_num": num,
            "tick_start": max((t for t in starts if t <= freeze), default=freeze),
            "tick_freeze_end": freeze,
            "tick_round_end": tick_re,
            "tick_end": min((t for t in official if tick_re <= t < nxt), default=tick_re),
            "winner_team": end["winner_team"],
            "winner_team_name": name[end["winner_team"]],
            "t_team_name": name["T"],
            "ct_team_name": name["CT"],
            "win_reason": code,
            "win_reason_label": label,
            "t_score": score["T"],
            "ct_score": score["CT"],
        }
    if not valid:
        raise RuntimeError("Nenhum round válido encontrado na demo")

    df = pd.DataFrame([valid[n] for n in sorted(valid)])
    gaps = sorted(set(range(1, int(df["round_num"].max()) + 1)) - set(df["round_num"]))
    if gaps:
        log.warning(f"  ⚠ Rounds ausentes na demo: {gaps}")
    log.info(f"  ✅ {len(df)} rounds extraídos")
    return df


# =============================================================================
# 2. KILLS
# =============================================================================

def extract_kills(parser: DemoParser, rounds: pd.DataFrame) -> pd.DataFrame:
    log.info("  → Extraindo kills...")
    ev = _event(parser, "player_death", player=["X", "Y", "Z", "team_num"])
    if ev.empty:
        log.warning("  ⚠ Nenhum evento player_death encontrado.")
        return pd.DataFrame()

    df = pd.DataFrame({"tick": ev["tick"].astype(int)})
    for src, dst in (("attacker", "attacker"), ("user", "victim")):
        df[f"{dst}_steam_id"] = _steam_id(_col(ev, f"{src}_steamid"))
        df[f"{dst}_name"] = _col(ev, f"{src}_name")
        df[f"{dst}_team"] = _num(ev, f"{src}_team_num").map(TEAM_NUM)
        for ax in "XYZ":
            df[f"{dst}_{ax.lower()}"] = _num(ev, f"{src}_{ax}")
    df["assister_steam_id"] = _steam_id(_col(ev, "assister_steamid"))
    df["assister_name"] = _col(ev, "assister_name")
    df["weapon"] = _col(ev, "weapon")
    for col in ("headshot", "penetrated", "noscope", "thrusmoke"):
        df[col] = (_num(ev, col).fillna(0) > 0).astype(int)
    df["distance"] = sum((df[f"attacker_{a}"] - df[f"victim_{a}"]) ** 2 for a in "xyz") ** 0.5

    df = _assign_rounds(df, rounds)
    plants = _ticks_of(_event(parser, "bomb_planted"))
    start = dict(zip(rounds["round_num"], rounds["tick_start"]))
    df["bomb_planted"] = [int(rn in start and any(start[rn] <= p <= t for p in plants))
                          for rn, t in zip(df["round_num"], df["tick"])]
    log.info(f"  ✅ {len(df)} kills extraídas")
    return df


# =============================================================================
# 3. GRENADES
# =============================================================================

def pair_durations(begin: pd.DataFrame, end: pd.DataFrame) -> list:
    """
    Pareia por entityid com o primeiro fim posterior. O id é reutilizado pelo
    jogo: se outra granada o usa antes do fim, a duração fica desconhecida.
    """
    out = []
    for b in begin.itertuples():
        stops = end.loc[(end["entityid"] == b.entityid) & (end["tick"] > b.tick), "tick"]
        reuse = begin.loc[(begin["entityid"] == b.entityid) & (begin["tick"] > b.tick), "tick"]
        ok = len(stops) and not (len(reuse) and reuse.min() < stops.min())
        out.append(float(stops.min() - b.tick) if ok else np.nan)
    return out


def extract_grenades(parser: DemoParser, rounds: pd.DataFrame) -> pd.DataFrame:
    log.info("  → Extraindo granadas...")
    parts = []
    for name, label in GRENADE_TYPE_MAP.items():
        ev = _event(parser, name, player=["team_num"])
        if ev.empty:
            continue
        part = pd.DataFrame({
            "tick": ev["tick"].astype(int),
            "thrower_steam_id": _steam_id(_col(ev, "user_steamid")),
            "thrower_name": _col(ev, "user_name"),
            "thrower_team": _num(ev, "user_team_num").map(TEAM_NUM),
            "grenade_type": label,
            # x/y/z = detonação; user_X/Y/Z seria a posição do arremessador
            "det_x": _num(ev, "x"), "det_y": _num(ev, "y"), "det_z": _num(ev, "z"),
            "duration_ticks": np.nan,
        })
        end = _event(parser, GRENADE_END[name]) if name in GRENADE_END else pd.DataFrame()
        if not end.empty:
            part["duration_ticks"] = pair_durations(ev, end)
        parts.append(part)
    if not parts:
        log.warning("  ⚠ Nenhum evento de granada encontrado.")
        return pd.DataFrame()
    df = _assign_rounds(pd.concat(parts, ignore_index=True), rounds)
    log.info(f"  ✅ {len(df)} eventos de granada extraídos")
    return df


# =============================================================================
# 4. ECONOMY
# =============================================================================

def extract_economy(snap: pd.DataFrame, rounds: pd.DataFrame) -> pd.DataFrame:
    """
    Estado por jogador no fim do freeze time.

    money_start = dinheiro em caixa no início do round; money_spent = gasto no
    round; equip_start = equipamento trazido do round anterior.
    """
    log.info("  → Extraindo economia...")
    s = snap.merge(rounds[["round_num", "tick_freeze_end"]],
                   left_on="tick", right_on="tick_freeze_end", how="inner")
    inv = [set(i) if isinstance(i, (list, tuple, np.ndarray)) else set() for i in s["inventory"]]

    def flag(name):
        return (pd.to_numeric(s[name]).fillna(0) > 0).astype(int)

    s["equip_value"] = s["current_equip_value"]
    df = pd.DataFrame({
        "steam_id": s["steam_id"],
        "player_name": s["name"],
        "round_num": s["round_num"],
        "team_label": s["side"],
        # start_balance vem antes da recarga da prorrogação; saldo + gasto, não
        "money_start": s["balance"] + s["cash_spent_this_round"],
        "money_spent": s["cash_spent_this_round"],
        "equip_start": s["round_start_equip_value"],
        "equip_value": s["equip_value"],
        "buy_type": buy_types(s),
        "has_rifle": [int(bool(RIFLES & i)) for i in inv],
        "has_awp": [int("AWP" in i) for i in inv],
        "has_armor": flag("armor_value"),
        "has_helmet": flag("has_helmet"),
        "has_defuser": flag("has_defuser"),
    }).drop_duplicates(["steam_id", "round_num"])
    log.info(f"  ✅ {len(df)} snapshots econômicos extraídos")
    return df


# =============================================================================
# 5. PLAYER TICKS
# =============================================================================

TICK_COLUMNS = {
    "steamid": "steam_id", "name": "player_name",
    "X": "pos_x", "Y": "pos_y", "Z": "pos_z",
    "yaw": "view_yaw", "pitch": "view_pitch",
    "health": "hp", "armor_value": "armor", "is_alive": "alive",
    "team_num": "team", "active_weapon_name": "weapon",
    "has_defuser": "defuser", "has_helmet": "helmet", "DUCK": "in_crouch",
    "velocity_X": "vel_x", "velocity_Y": "vel_y", "velocity_Z": "vel_z",
    "is_scoped": "scoped", "balance": "money",
}


def extract_ticks(parser: DemoParser, rounds: pd.DataFrame, tick_rate: int = 1) -> pd.DataFrame:
    """
    Estado de todos os jogadores. tick_rate=8 grava os ticks múltiplos de 8:
    a grade é a mesma em todas as demos, mesmo com lacunas na gravação.
    """
    log.info(f"  → Extraindo ticks (tick_rate={tick_rate})...")
    t0 = time.time()
    df = parser.parse_ticks(PLAYER_PROPS)
    missing = set(PLAYER_PROPS) - set(df.columns)
    if missing:
        log.warning(f"  ⚠ Props de tick ausentes: {sorted(missing)}")
    if tick_rate > 1:
        df = df[df["tick"] % tick_rate == 0]
    df = df[df["team_num"].isin(list(TEAM_NUM))].rename(columns=TICK_COLUMNS).copy()
    df["steam_id"] = _steam_id(df["steam_id"])
    df["team_label"] = df["team"].astype(int).map(TEAM_NUM)
    if "duck_amount" in df:
        df["crouching"] = (df["duck_amount"] > 0.5).astype(int)   # in_crouch = tecla apertada
    if {"vel_x", "vel_y"} <= set(df.columns):
        df["speed"] = (df["vel_x"] ** 2 + df["vel_y"] ** 2) ** 0.5
        # A velocidade é derivada da posição: o teleporte ao spawn gera picos impossíveis
        bad = df["speed"] > MAX_SPEED
        df.loc[bad, [c for c in ("vel_x", "vel_y", "vel_z", "speed") if c in df]] = np.nan
    df = _assign_rounds(df, rounds)
    log.info(f"  ✅ {len(df):,} ticks extraídos em {time.time() - t0:.1f}s")
    return df


# =============================================================================
# ORQUESTRADOR
# =============================================================================

def extract_all(demo_path: str, tick_rate: int = 1, with_ticks: bool = True) -> dict:
    """Extrai tudo de uma demo. Lança exceção se a demo não puder ser lida."""
    parser = DemoParser(str(demo_path))
    header = parser.parse_header()
    log.info(f"📁 {Path(demo_path).name} | mapa {header.get('map_name', '?')}")

    snap = freeze_snapshot(parser)
    rounds = extract_rounds(parser, snap)
    span = rounds["tick_end"].max() - rounds["tick_start"].min()
    return {
        "header":   header,
        "rounds":   rounds,
        "kills":    extract_kills(parser, rounds),
        "grenades": extract_grenades(parser, rounds),
        "economy":  extract_economy(snap, rounds),
        "ticks":    extract_ticks(parser, rounds, tick_rate) if with_ticks else pd.DataFrame(),
        "duration_secs": round(float(span) / TICKRATE, 1),
    }
