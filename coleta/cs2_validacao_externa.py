"""Confronta placares e parciais por equipe, além de eliminações em uma amostra."""
import argparse
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cs2_common import canonical_team, fill_kill_teams, first_enemy_kills, is_enemy_kill, series_key


def team(name):
    normalized = canonical_team(name).casefold()
    return {"parivision":"pvision","faze clan":"faze","nip":"ninjas in pyjamas"}.get(normalized,normalized)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default="cs2.db")
    ap.add_argument("--output", default="results/validacao_externa")
    args = ap.parse_args()
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(Path(args.db).resolve().as_uri()+"?mode=ro",uri=True)
    try:
        matches = pd.read_sql("SELECT id AS match_id,demo_file,map_name FROM matches",con)
        rounds = pd.read_sql("SELECT * FROM rounds ORDER BY match_id,round_num",con)
        kills = pd.read_sql("SELECT * FROM kills WHERE round_num>0",con)
        eco = pd.read_sql("SELECT match_id,round_num,steam_id,team_label FROM economy",con)
    finally:
        con.close()
    scores = pd.read_csv("docs/PLACARES_HLTV.csv")
    expected = pd.read_csv("docs/AMOSTRA_JOGADORES_HLTV.csv")
    maps = matches.assign(serie=matches.demo_file.map(series_key)).merge(scores,on=["serie","map_name"],
                             how="left",validate="one_to_one")
    if maps.hltv_id.isna().any():
        raise ValueError("Mapa sem fonte externa")
    stats = []
    for row in maps.itertuples():
        r = rounds[rounds.match_id.eq(row.match_id)].sort_values("round_num")
        won = np.where(r.winner_team.eq("T"),r.t_team_name,r.ct_team_name)
        a = np.array([team(x)==team(row.equipe_a) for x in won])
        halves = [tuple(map(int,v)) for v in re.findall(r"(\d+):(\d+)",row.parciais_hltv)]
        segments = [a[:12],a[12:24]]
        if len(a)>24:
            segments.append(a[24:])  # HLTV informa o total da prorrogação
        local = [(int(g.sum()),int((~g).sum())) for g in segments if len(g)]
        stats.append(dict(serie=row.serie,mapa=row.map_name,url=row.url_hltv,rounds=len(r),
            placar_ok=(a.sum()==row.placar_a and (~a).sum()==row.placar_b),
            parciais_ok=local==halves,parciais_locais=str(local),parciais_hltv=row.parciais_hltv))
    pd.DataFrame(stats).to_csv(dest/"mapas.csv",index=False)
    k = fill_kill_teams(kills,eco)
    eligible = k[is_enemy_kill(k)].merge(maps[["match_id","hltv_id"]],on="match_id")
    # Placar individual inclui eliminações após a decisão, até o fim oficial.
    actual = eligible.groupby(["hltv_id",eligible.attacker_name.str.casefold()]).size().rename("kills_demo")
    deaths = k.merge(maps[["match_id","hltv_id"]],on="match_id")
    deaths = deaths.groupby(["hltv_id",deaths.victim_name.str.casefold()]).size().rename("mortes_demo")
    sample = expected.assign(nome=expected.jogador.str.casefold()).join(actual,on=["hltv_id","nome"]).join(deaths,on=["hltv_id","nome"])
    sample.to_csv(dest/"jogadores.csv",index=False)
    op = first_enemy_kills(k,rounds).merge(rounds[["match_id","round_num","t_team_name","ct_team_name"]],
                                        on=["match_id","round_num"]).merge(maps[["match_id","map_name","hltv_id"]],on="match_id")
    op = op[op.hltv_id.eq(2400201) & op.map_name.eq("de_mirage")].copy()
    op["equipe"] = np.where(op.attacker_team.eq("T"),op.t_team_name,op.ct_team_name)
    op[["round_num","tick","attacker_name","equipe"]].to_csv(dest/"aberturas_mirage.csv",index=False)
    print(pd.DataFrame(stats)[["placar_ok","parciais_ok"]].sum().to_dict(),len(stats))
    print(sample[sample.kills_demo.ne(sample.kills_hltv)|sample.mortes_demo.ne(sample.mortes_hltv)].to_string(index=False))
    print(op.equipe.value_counts().to_dict())


if __name__ == "__main__":
    main()
