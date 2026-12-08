"""
cs2_manifest.py
===============
Manifesto da coleta: uma linha por demo processada, com o que o banco e o disco
permitem afirmar sem inferência (evento, confronto, mapa, rounds, placar final,
tamanho e SHA-256 do arquivo). Datas, placares e URLs de referência vêm de
docs/PLACARES_HLTV.csv. Uma partida sem correspondência fica sem metadados externos.

Uso:
  python coleta/cs2_manifest.py --db cs2.db --demos demos --output docs/MANIFESTO_COLETA.csv
"""

import argparse
import hashlib
import sqlite3
import sys
from pathlib import Path

import pandas as pd
from demoparser2 import DemoParser

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # raiz: cs2_common
from cs2_common import canonical_team, series_key

EVENTS = {
    "blast-rivals-2026-season-2": "BLAST Rivals 2026 Season 2",
    "esl-pro-league-season-24": "ESL Pro League Season 24",
    "iem-beijing-2026": "IEM Beijing 2026",
    "pgl-masters-bucharest-2026": "PGL Masters Bucharest 2026",
    "thunderpick-world-championship-2026": "Thunderpick World Championship 2026",
}


def sha256(path: Path, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Manifesto da coleta")
    ap.add_argument("--db", default="cs2.db")
    ap.add_argument("--demos", default="demos")
    ap.add_argument("--output", default="docs/MANIFESTO_COLETA.csv")
    ap.add_argument("--placares", default=str(Path(__file__).resolve().parents[1] / "docs/PLACARES_HLTV.csv"))
    ap.add_argument("--no-hash", action="store_true", help="Não calcula o SHA-256 (rápido)")
    args = ap.parse_args()

    con = sqlite3.connect(f"file:{Path(args.db).as_posix()}?mode=ro", uri=True)
    try:
        m = pd.read_sql("SELECT id AS match_id, demo_file, map_name, round_count, tick_rate "
                        "FROM matches ORDER BY demo_file", con)
        last = pd.read_sql("SELECT r.match_id, r.t_team_name, r.ct_team_name, r.t_score, r.ct_score "
                           "FROM rounds r JOIN (SELECT match_id, MAX(round_num) n FROM rounds "
                           "GROUP BY match_id) x ON x.match_id = r.match_id AND x.n = r.round_num", con)
    finally:
        con.close()
    m = m.merge(last, on="match_id")
    m["serie"] = m["demo_file"].map(series_key)
    m["evento"] = [next((v for k, v in EVENTS.items() if s.startswith(k)), "?") for s in m["serie"]]
    m["equipe_TR_final"] = m["t_team_name"].map(canonical_team)
    m["equipe_CT_final"] = m["ct_team_name"].map(canonical_team)
    m["placar_final"] = m["t_score"].astype(str) + "-" + m["ct_score"].astype(str)
    sizes, hashes, patches = [], [], []
    for f in m["demo_file"]:
        p = Path(args.demos) / f
        sizes.append(p.stat().st_size if p.exists() else None)
        hashes.append(sha256(p) if p.exists() and not args.no_hash else None)
        patches.append(DemoParser(str(p)).parse_header().get("patch_version") if p.exists() else None)
        if not p.exists():
            print(f"⚠ demo ausente no disco: {f}", file=sys.stderr)
    m["bytes"] = sizes
    m["sha256"] = hashes
    m["patch_version"] = patches
    external = pd.read_csv(args.placares, dtype={"hltv_id": str})
    m = m.merge(external, on=["serie", "map_name"], how="left", validate="many_to_one")
    m["origem_arquivo"] = "Demo local da coleta"
    cols = ["evento", "serie", "demo_file", "map_name", "round_count", "equipe_TR_final",
            "equipe_CT_final", "placar_final", "tick_rate", "bytes", "sha256",
            "data_partida", "url_hltv", "hltv_id", "hora_exibida_hltv", "fase",
            "patch_version", "origem_arquivo"]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    m[cols].to_csv(args.output, index=False)
    print(f"💾 {len(m)} demos em {args.output} | eventos: {m['evento'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
