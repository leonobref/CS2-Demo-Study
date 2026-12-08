"""Métricas espaciais descritivas e sensibilidade da grade de ticks em Mirage."""
import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from demoparser2 import DemoParser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cs2_common import TICKRATE

KEY = ["match_id", "round_num", "side"]
WINDOWS = (10, 15, 30)


def summarize(x, step, seconds):
    # Intervalo semiaberto, exclui a decisão e os registros após a morte.
    x = x[(x.tick % step == 0) & (x.tick >= x.tick_freeze_end) &
          (x.tick < x.tick_round_end) & (x.tick < x.tick_freeze_end + seconds*TICKRATE)].copy()
    x = x.dropna(subset=["x", "y"]).sort_values(KEY + ["steam_id", "tick"])
    player = x.groupby(KEY + ["steam_id"])
    consecutive = player.tick.diff().eq(step)
    x["segmento"] = np.hypot(player.x.diff(), player.y.diff()).where(consecutive)
    paths = x.groupby(KEY + ["steam_id"]).segmento.sum(min_count=1).groupby(KEY).mean()
    frame = KEY + ["tick"]
    center = x.groupby(frame)[["x","y"]].transform("mean")
    x["dist_centro"] = np.hypot(x.x-center.x, x.y-center.y)
    dispersion = x.groupby(frame).dist_centro.agg(["mean","size"])
    dispersion = dispersion.loc[dispersion["size"] >= 2, "mean"].groupby(KEY).mean()
    # Em cada instante há até cinco jogadores. Compute os pares por deslocamento
    # na ordem dos jogadores, sem materializar um produto cartesiano.
    g = x.groupby(frame)
    parts = [np.hypot(x.x-g.x.shift(k), x.y-g.y.shift(k)) for k in range(1,5)]
    distances = pd.concat(parts,axis=1)
    pair_sum = distances.sum(axis=1).groupby([x[c] for c in frame]).sum()
    pairs = distances.count(axis=1).groupby([x[c] for c in frame]).sum()
    mean_pair = (pair_sum / pairs.replace(0, np.nan)).groupby(KEY).mean()
    x["cx"], x["cy"] = np.floor(x.x/256).astype(int), np.floor(x.y/256).astype(int)
    cells = x.groupby(KEY + ["cx","cy"]).size()
    mass = cells / cells.groupby(KEY).transform("sum")
    result = pd.concat([paths.rename("percurso"), dispersion.rename("dispersao"),
                        mean_pair.rename("dist_pares"), mass.groupby(KEY).max().rename("ocupacao_max")], axis=1)
    return result.assign(janela_s=seconds, passo=step).reset_index(), mass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default="cs2.db")
    ap.add_argument("--csv", default="datasets/model_rounds.csv")
    ap.add_argument("--demos", default="demos")
    ap.add_argument("--output", default="results/espaco")
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    df = df[df.map_name.eq("de_mirage")]
    meta = pd.concat([df.assign(side=s, team=df[f"{s.lower()}_team"], buy=df[f"{s.lower()}_buy_team"])
                      for s in ("T","CT")])
    meta = meta[meta.team.isin(["FURIA","Vitality"])][KEY + ["series","team","buy","time_to_opening_s"]]
    con = sqlite3.connect(Path(args.db).resolve().as_uri()+"?mode=ro", uri=True)
    try:
        matches = pd.read_sql("SELECT id AS match_id, demo_file, round_count FROM matches WHERE map_name='de_mirage'", con)
        maps = matches[matches.match_id.isin(meta.match_id)]
        marks = pd.read_sql("SELECT match_id,round_num,tick_freeze_end,tick_round_end FROM rounds", con)
        raw = pd.read_sql("""SELECT pt.match_id,pt.round_num,pt.tick,pt.steam_id,pt.team_label AS side,
          pt.pos_x AS x,pt.pos_y AS y,r.tick_freeze_end,r.tick_round_end FROM player_ticks pt
          JOIN rounds r ON pt.round_id=r.id JOIN matches m ON pt.match_id=m.id
          WHERE m.map_name='de_mirage' AND pt.alive=1 AND pt.tick>=r.tick_freeze_end
          AND pt.tick<r.tick_round_end AND pt.tick<r.tick_freeze_end+1920""", con)
    finally:
        con.close()
    raw = raw.merge(meta[KEY], on=KEY, validate="many_to_one")
    detail = pd.concat([summarize(raw,8,w)[0] for w in WINDOWS]).merge(meta,on=KEY,validate="many_to_one")
    detail.to_csv(out/"rounds.csv",index=False)
    for name, keys in [("por_lado",["team","side","janela_s"]),("por_compra",["team","side","janela_s","buy"])]:
        summary = detail.groupby(keys).agg(rounds=("round_num","size"),mapas=("match_id","nunique"),
                    series=("series","nunique"), percurso=("percurso","mean"),dispersao=("dispersao","mean"),
                    dist_pares=("dist_pares","mean"),ocupacao_max=("ocupacao_max","mean"),
                    abertura_s=("time_to_opening_s","median"))
        summary.to_csv(out/(name+".csv"))
    # Menor e maior número de rounds entre os mapas estudados; desempate pelo arquivo.
    ordered = maps.sort_values(["round_count","demo_file"])
    sensitivity = []
    for match in ordered.iloc[[0,-1]].itertuples():
        r = marks[marks.match_id.eq(match.match_id)]
        parser = DemoParser(str(Path(args.demos)/match.demo_file))
        target_ticks = np.unique(np.concatenate([np.arange(row.tick_freeze_end,
                        min(row.tick_round_end,row.tick_freeze_end+30*TICKRATE)) for row in r.itertuples()]))
        x = parser.parse_ticks(["X","Y","team_num","is_alive"],ticks=target_ticks.tolist())
        x = x[x.is_alive & x.team_num.isin([2,3])].rename(columns={"X":"x","Y":"y","steamid":"steam_id"})
        x["side"] = x.team_num.map({2:"T",3:"CT"})
        x["tick"] = x.tick.astype(r.tick_freeze_end.dtype)
        x = pd.merge_asof(x.sort_values("tick"),r.sort_values("tick_freeze_end"),left_on="tick",right_on="tick_freeze_end")
        x = x.merge(meta[KEY],on=KEY,validate="many_to_one")
        for step in (1,4,8,16,32):
            current, mass = summarize(x,step,30)
            if step == 1:
                reference, baseline = current.set_index(KEY), mass
            current = current.set_index(KEY)
            tv = mass.subtract(baseline,fill_value=0).abs().groupby(KEY).sum()/2
            sensitivity.append(dict(demo=match.demo_file,passo=step,equipes_round=len(current),
                erro_percurso_pct=100*(current.percurso.mean()/reference.percurso.mean()-1),
                erro_dist_pares_pct=100*(current.dist_pares.mean()/reference.dist_pares.mean()-1),
                erro_dispersao_pct=100*(current.dispersao.mean()/reference.dispersao.mean()-1),
                variacao_total_ocupacao=tv.mean()))
    pd.DataFrame(sensitivity).to_csv(out/"resolucao.csv",index=False)


if __name__ == "__main__":
    main()
