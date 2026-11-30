"""
cs2_pipeline.py
================
Pipeline completo CS2 Demo → Database.

Parseia demos, extrai todos os eventos e popula um banco
relacional (SQLite ou PostgreSQL) de forma incremental
e idempotente (demos já processadas são puladas).

Estrutura do banco:
  matches       → 1 linha por demo
  players       → jogadores únicos
  match_players → jogador ↔ partida
  rounds        → resultado de cada round
  kills         → eliminações
  grenades      → granadas
  economy       → snapshot econômico por jogador/round
  player_ticks  → posicionamento por tick (maior tabela)

Uso:
  # SQLite (zero configuração)
  python coleta/cs2_pipeline.py demos/ --db sqlite:///cs2.db

  # Pasta com tick-rate reduzido (recomendado para datasets grandes)
  python coleta/cs2_pipeline.py demos/ --db sqlite:///cs2.db --tick-rate 8

  # PostgreSQL com workers paralelos
  python coleta/cs2_pipeline.py demos/ \\
      --db postgresql://user:senha@localhost:5432/cs2 \\
      --workers 4 --tick-rate 4

  # Só um arquivo
  python coleta/cs2_pipeline.py partida.dem --db sqlite:///cs2.db
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from sqlalchemy import create_engine, event, inspect, text, MetaData, Table, Column
from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy import Integer, SmallInteger, Float, Text
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # raiz: cs2_common
from cs2_common import demo_key
from cs2_extractors import extract_all

# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("cs2_pipeline")

# =============================================================================
# SCHEMA SQLAlchemy (portável SQLite + PostgreSQL)
# =============================================================================

metadata = MetaData()

t_matches = Table("matches", metadata,
    Column("id",            Integer,  primary_key=True, autoincrement=True),
    Column("demo_file",     Text,     nullable=False, unique=True),
    Column("map_name",      Text),
    Column("server_name",   Text),
    Column("processed_at",  Text),
    Column("tick_count",    Integer),
    Column("round_count",   Integer),
    Column("duration_secs", Float),
    Column("tick_rate",     Integer),
)

t_players = Table("players", metadata,
    Column("steam_id",        Text, primary_key=True),
    Column("last_known_name", Text),
    Column("first_seen_at",   Text),
    Column("last_seen_at",    Text),
)

t_match_players = Table("match_players", metadata,
    Column("match_id",   Integer, ForeignKey("matches.id", ondelete="CASCADE"), primary_key=True),
    Column("steam_id",   Text,    ForeignKey("players.steam_id"), primary_key=True),
    Column("team_label", Text),
    Column("team_name",  Text),
)

t_rounds = Table("rounds", metadata,
    Column("id",                Integer, primary_key=True, autoincrement=True),
    Column("match_id",          Integer, ForeignKey("matches.id", ondelete="CASCADE"), nullable=False),
    Column("round_num",         Integer),
    Column("tick_start",        Integer),
    Column("tick_freeze_end",   Integer),
    Column("tick_round_end",    Integer),
    Column("tick_end",          Integer),
    Column("winner_team",       Text),
    Column("winner_team_name",  Text),
    Column("t_team_name",       Text),
    Column("ct_team_name",      Text),
    Column("win_reason",        Integer),
    Column("win_reason_label",  Text),
    Column("t_score",           Integer),
    Column("ct_score",          Integer),
    UniqueConstraint("match_id", "round_num"),
)

t_kills = Table("kills", metadata,
    Column("id",                Integer, primary_key=True, autoincrement=True),
    Column("match_id",          Integer, ForeignKey("matches.id", ondelete="CASCADE"), nullable=False),
    Column("round_id",          Integer, ForeignKey("rounds.id")),
    Column("tick",              Integer),
    Column("round_num",         Integer),
    Column("attacker_steam_id", Text),
    Column("attacker_name",     Text),
    Column("attacker_team",     Text),
    Column("attacker_x",        Float),
    Column("attacker_y",        Float),
    Column("attacker_z",        Float),
    Column("victim_steam_id",   Text),
    Column("victim_name",       Text),
    Column("victim_team",       Text),
    Column("victim_x",          Float),
    Column("victim_y",          Float),
    Column("victim_z",          Float),
    Column("assister_steam_id", Text),
    Column("assister_name",     Text),
    Column("weapon",            Text),
    Column("headshot",          Integer),
    Column("penetrated",        Integer),
    Column("noscope",           Integer),
    Column("thrusmoke",         Integer),
    Column("distance",          Float),
    Column("bomb_planted",      Integer),
)

t_grenades = Table("grenades", metadata,
    Column("id",                Integer, primary_key=True, autoincrement=True),
    Column("match_id",          Integer, ForeignKey("matches.id", ondelete="CASCADE"), nullable=False),
    Column("round_id",          Integer, ForeignKey("rounds.id")),
    Column("tick",              Integer),
    Column("round_num",         Integer),
    Column("thrower_steam_id",  Text),
    Column("thrower_name",      Text),
    Column("thrower_team",      Text),
    Column("grenade_type",      Text),
    Column("det_x",             Float),
    Column("det_y",             Float),
    Column("det_z",             Float),
    Column("duration_ticks",    Integer),
    Column("players_flashed",   Integer),
)

t_economy = Table("economy", metadata,
    Column("id",           Integer, primary_key=True, autoincrement=True),
    Column("match_id",     Integer, ForeignKey("matches.id", ondelete="CASCADE"), nullable=False),
    Column("round_id",     Integer, ForeignKey("rounds.id")),
    Column("steam_id",     Text),
    Column("round_num",    Integer),
    Column("team_label",   Text),
    Column("money_start",  Integer),
    Column("equip_start",  Integer),
    Column("equip_value",  Integer),
    Column("money_spent",  Integer),
    Column("buy_type",     Text),
    Column("has_rifle",    Integer),
    Column("has_awp",      Integer),
    Column("has_armor",    Integer),
    Column("has_helmet",   Integer),
    Column("has_defuser",  Integer),
    UniqueConstraint("match_id", "steam_id", "round_num"),
)

t_player_ticks = Table("player_ticks", metadata,
    Column("id",            Integer, primary_key=True, autoincrement=True),
    Column("match_id",      Integer, ForeignKey("matches.id", ondelete="CASCADE"), nullable=False),
    Column("round_id",      Integer, ForeignKey("rounds.id")),
    Column("steam_id",      Text),
    Column("tick",          Integer),
    Column("round_num",     SmallInteger),
    Column("pos_x",         Float),
    Column("pos_y",         Float),
    Column("pos_z",         Float),
    Column("view_yaw",      Float),
    Column("view_pitch",    Float),
    Column("hp",            Integer),
    Column("armor",         Integer),
    Column("alive",         Integer),
    Column("team",          Integer),
    Column("team_label",    Text),
    Column("weapon",        Text),
    Column("helmet",        Integer),
    Column("defuser",       Integer),
    Column("vel_x",         Float),
    Column("vel_y",         Float),
    Column("vel_z",         Float),
    Column("speed",         Float),
    Column("crouching",     Integer),
    Column("in_crouch",     Integer),
    Column("scoped",        Integer),
    Column("spotted",       Integer),
    Column("flash_duration",Float),
    Column("money",         Integer),
)

ALL_TABLES = [
    t_matches, t_players, t_match_players,
    t_rounds, t_kills, t_grenades, t_economy, t_player_ticks,
]

INDEX_DDL = [
    "CREATE INDEX IF NOT EXISTS idx_kills_match       ON kills         (match_id)",
    "CREATE INDEX IF NOT EXISTS idx_kills_round       ON kills         (match_id, round_num)",
    "CREATE INDEX IF NOT EXISTS idx_kills_attacker    ON kills         (attacker_steam_id)",
    "CREATE INDEX IF NOT EXISTS idx_kills_victim      ON kills         (victim_steam_id)",
    "CREATE INDEX IF NOT EXISTS idx_grenades_match    ON grenades      (match_id, round_num)",
    "CREATE INDEX IF NOT EXISTS idx_grenades_type     ON grenades      (match_id, grenade_type)",
    "CREATE INDEX IF NOT EXISTS idx_ticks_match       ON player_ticks  (match_id, steam_id)",
    "CREATE INDEX IF NOT EXISTS idx_ticks_round       ON player_ticks  (match_id, round_num)",
    "CREATE INDEX IF NOT EXISTS idx_ticks_tick        ON player_ticks  (match_id, tick)",
    "CREATE INDEX IF NOT EXISTS idx_econ_match        ON economy       (match_id, round_num)",
    "CREATE INDEX IF NOT EXISTS idx_econ_player       ON economy       (steam_id)",
    "CREATE INDEX IF NOT EXISTS idx_rounds_match      ON rounds        (match_id)",
]

# =============================================================================
# ENGINE
# =============================================================================

def build_engine(db_url: str):
    if db_url.startswith("sqlite"):
        engine = create_engine(db_url, connect_args={"check_same_thread": False})
        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_con, _record):
            dbapi_con.execute("PRAGMA foreign_keys=ON")

        with engine.connect() as c:
            c.execute(text("PRAGMA journal_mode=WAL"))
            c.execute(text("PRAGMA synchronous=NORMAL"))
            c.execute(text("PRAGMA cache_size=-128000"))
            c.execute(text("PRAGMA temp_store=MEMORY"))
            c.commit()
    else:
        engine = create_engine(db_url, pool_size=5, max_overflow=10)
    return engine


def check_schema(engine):
    """Recusa banco criado por versão anterior, em vez de misturar os formatos."""
    insp = inspect(engine)
    for t in ALL_TABLES:
        if insp.has_table(t.name):
            missing = {c.name for c in t.columns} - {c["name"] for c in insp.get_columns(t.name)}
            if missing:
                raise SystemExit(
                    f"❌ O banco tem formato antigo (tabela {t.name} sem {sorted(missing)}).\n"
                    "   Renomeie-o (ex.: cs2.db.bak-antigo) e rode o pipeline para gerar um novo.")


def init_schema(engine):
    check_schema(engine)
    metadata.create_all(engine)
    with engine.connect() as c:
        for ddl in INDEX_DDL:
            c.execute(text(ddl))
        c.commit()
    log.info("✅ Schema e índices criados.")

# =============================================================================
# INSERÇÃO DE UMA DEMO
# =============================================================================

def _match_id(conn, demo_file: str):
    row = conn.execute(text("SELECT id FROM matches WHERE demo_file = :f"),
                       {"f": demo_file}).fetchone()
    return row[0] if row else None


def _delete_match(conn, match_id: int):
    """Remove todos os dados de uma demo (mesma transação da reinserção)."""
    for tbl in ["economy", "kills", "grenades", "player_ticks", "rounds", "match_players"]:
        conn.execute(text(f"DELETE FROM {tbl} WHERE match_id = :mid"), {"mid": match_id})
    conn.execute(text("DELETE FROM matches WHERE id = :mid"), {"mid": match_id})


def _upsert_player(conn, steam_id, name, now):
    conn.execute(text("""
        INSERT INTO players (steam_id, last_known_name, first_seen_at, last_seen_at)
        VALUES (:sid, :name, :now, :now)
        ON CONFLICT(steam_id) DO UPDATE SET
            last_known_name = excluded.last_known_name,
            last_seen_at    = excluded.last_seen_at
    """), {"sid": steam_id, "name": name, "now": now})


def _bulk_insert(conn, table, df: pd.DataFrame, chunk_size: int = 50_000) -> int:
    """Insere em chunks, dentro da transação aberta em `conn`."""
    if df is None or df.empty:
        return 0
    cols = [c for c in table.columns if c.name != "id" and c.name in df.columns]
    names = [c.name for c in cols]
    for start in range(0, len(df), chunk_size):
        part = df.iloc[start:start + chunk_size]
        values = []
        for c in cols:
            v = part[c.name].tolist()
            cast = int if isinstance(c.type, Integer) else None
            values.append([None if x is None or x != x else (cast(x) if cast else x) for x in v])
        conn.execute(table.insert(), [dict(zip(names, row)) for row in zip(*values)])
    return len(df)


def _insert_demo(engine, demo_path: str, demo_file: str, tick_rate: int, chunk_size: int,
                 force: bool = False, with_ticks: bool = True) -> dict:
    """
    Extrai e insere uma demo em UMA transação: ou entra inteira, ou nada entra.
    Com --force, os dados antigos só são apagados se a nova extração der certo.
    """
    result = {"demo": demo_file, "status": "ok", "rows": {}, "error": None}
    t0 = time.time()
    try:
        with engine.connect() as conn:
            exists = _match_id(conn, demo_file) is not None
        if exists and not force:
            log.info(f"⏭  Pulando (já processada): {demo_file}")
            result["status"] = "skipped"
            return result

        data = extract_all(demo_path, tick_rate=tick_rate, with_ticks=with_ticks)
        rounds, economy, kills, ticks = (data[k] for k in ("rounds", "economy", "kills", "ticks"))
        now = pd.Timestamp.now("UTC").isoformat()

        with engine.begin() as conn:
            old = _match_id(conn, demo_file)
            if old is not None:
                _delete_match(conn, old)

            match_id = conn.execute(t_matches.insert().values(
                demo_file=demo_file,
                map_name=data["header"].get("map_name", "unknown"),
                server_name=data["header"].get("server_name", ""),
                processed_at=now,
                tick_count=int(ticks["tick"].nunique()) if not ticks.empty else 0,
                round_count=len(rounds),
                duration_secs=data["duration_secs"],
                tick_rate=tick_rate,
            )).inserted_primary_key[0]

            names = {}
            for df, sid, name in [(economy, "steam_id", "player_name"),
                                  (kills, "victim_steam_id", "victim_name"),
                                  (kills, "attacker_steam_id", "attacker_name")]:
                if not df.empty:
                    for s, n in df[[sid, name]].drop_duplicates(sid).itertuples(index=False):
                        if pd.notna(s):
                            names.setdefault(s, n if pd.notna(n) else None)
            for s, n in sorted(names.items()):
                _upsert_player(conn, s, n, now)

            # Lado e equipe de cada jogador no primeiro round em que aparece
            mp = (economy.sort_values("round_num").drop_duplicates("steam_id")
                  .merge(rounds[["round_num", "t_team_name", "ct_team_name"]], on="round_num"))
            _bulk_insert(conn, t_match_players, pd.DataFrame({
                "match_id": match_id,
                "steam_id": mp["steam_id"],
                "team_label": mp["team_label"],
                "team_name": mp["t_team_name"].where(mp["team_label"] == "T", mp["ct_team_name"]),
            }))

            result["rows"]["rounds"] = _bulk_insert(conn, t_rounds, rounds.assign(match_id=match_id))
            round_ids = {n: i for n, i in conn.execute(
                text("SELECT round_num, id FROM rounds WHERE match_id = :m"), {"m": match_id})}

            for key, table in [("kills", t_kills), ("grenades", t_grenades),
                               ("economy", t_economy), ("ticks", t_player_ticks)]:
                df = data[key]
                if not df.empty:
                    df = df.assign(match_id=match_id, round_id=df["round_num"].map(round_ids))
                    result["rows"][key] = _bulk_insert(conn, table, df, chunk_size)

        log.info(f"✅ {demo_file} concluído em {time.time() - t0:.1f}s | {result['rows']}")
    except Exception as e:
        result["status"] = "error"
        result["rows"] = {}
        result["error"] = f"{type(e).__name__}: {e}"
        log.error(f"❌ Erro em {demo_file} (nada foi gravado): {e}", exc_info=True)
    return result


def _worker(db_url: str, *args) -> dict:
    """Cada processo cria a própria engine (engines não são serializáveis)."""
    engine = build_engine(db_url)
    try:
        return _insert_demo(engine, *args)
    finally:
        engine.dispose()


# =============================================================================
# PIPELINE PÚBLICO
# =============================================================================

def run_pipeline(
    input_path: str,
    db_url:     str,
    tick_rate:  int = 8,
    workers:    int = 1,
    chunk_size: int = 50_000,
    force:      bool = False,
    with_ticks: bool = True,
):
    """
    Executa o pipeline completo em um arquivo ou diretório de demos.
    """
    engine = build_engine(db_url)
    init_schema(engine)

    # Coleta demos
    p = Path(input_path)
    demos = sorted(p.glob("**/*.dem")) if p.is_dir() else ([p] if p.suffix == ".dem" else [])

    if not demos:
        log.error("Nenhuma demo .dem encontrada.")
        sys.exit(1)

    jobs = [(str(d), demo_key(d), tick_rate, chunk_size, force, with_ticks) for d in demos]
    keys = [job[1] for job in jobs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        log.error(f"Demos diferentes com o mesmo nome: {dup}. Coloque cada confronto "
                  f"em uma pasta '<evento>-<time>-vs-<time>-...'.")
        sys.exit(1)

    log.info(f"🎯 {len(demos)} demo(s) | db={db_url} | tick_rate={tick_rate}")

    # SQLite não suporta escrita paralela
    if db_url.startswith("sqlite") and workers > 1:
        log.warning("SQLite não suporta escrita paralela → workers=1")
        workers = 1

    results = []

    if workers <= 1:
        for job in tqdm(jobs, desc="demos", disable=None):
            results.append(_insert_demo(engine, *job))
    else:
        engine.dispose()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_worker, db_url, *job): job[1] for job in jobs}
            for fut in as_completed(futures):
                try:
                    results.append(fut.result())
                except Exception as e:
                    results.append({"demo": futures[fut], "status": "error",
                                    "rows": {}, "error": f"{type(e).__name__}: {e}"})

    # ── Resumo ───────────────────────────────────────────────────────────────
    ok      = [r for r in results if r["status"] == "ok"]
    skipped = [r for r in results if r["status"] == "skipped"]
    errors  = [r for r in results if r["status"] == "error"]

    print("\n" + "="*60)
    print("📊 RESUMO FINAL DO PIPELINE")
    print("="*60)
    print(f"  ✅ Processadas  : {len(ok)}")
    print(f"  ⏭  Puladas      : {len(skipped)}")
    print(f"  ❌ Erros        : {len(errors)}")

    if ok:
        for table in ["rounds", "kills", "grenades", "economy", "ticks"]:
            total = sum(r["rows"].get(table, 0) for r in ok)
            if total:
                print(f"  📦 {table:<10} : {total:>12,} linhas")

    if errors:
        print("\n  Demos com erro:")
        for r in errors:
            print(f"    • {r['demo']} → {r['error']}")

    print("="*60)
    if errors:
        sys.exit(1)


# =============================================================================
# CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(
        description="CS2 Full Pipeline: Demos → Banco de Dados",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python coleta/cs2_pipeline.py demos/      --db sqlite:///cs2.db
  python coleta/cs2_pipeline.py demo.dem    --db sqlite:///cs2.db --tick-rate 8
  python coleta/cs2_pipeline.py demos/      --db postgresql://u:p@localhost/cs2 --workers 4
        """
    )
    ap.add_argument("input",                           help="Arquivo .dem ou diretório")
    ap.add_argument("--db",    default="sqlite:///cs2.db", help="URL do banco (SQLAlchemy)")
    ap.add_argument("--tick-rate",  "-t", type=int, default=8,      help="Downsample de ticks (1=todos, padrão=8)")
    ap.add_argument("--workers",    "-w", type=int, default=1,      help="Workers paralelos (só PostgreSQL)")
    ap.add_argument("--chunk-size", "-c", type=int, default=50_000, help="Linhas por batch INSERT")
    ap.add_argument("--force",      "-f", action="store_true",      help="Reprocessa demos já inseridas (apaga e re-insere)")
    ap.add_argument("--skip-ticks", action="store_true",            help="Não grava player_ticks (rápido; sem heatmaps)")
    args = ap.parse_args()

    run_pipeline(
        input_path = args.input,
        db_url     = args.db,
        tick_rate  = args.tick_rate,
        workers    = args.workers,
        chunk_size = args.chunk_size,
        force      = args.force,
        with_ticks = not args.skip_ticks,
    )


if __name__ == "__main__":
    main()
