"""Verificação dos preços pelas transições observadas no freeze time, por patch."""
import argparse
from collections import Counter
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from demoparser2 import DemoParser


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default="cs2.db")
    ap.add_argument("--manifest", default="docs/MANIFESTO_COLETA.csv")
    ap.add_argument("--demos", default="demos")
    ap.add_argument("--output", default="results/precos")
    args = ap.parse_args()
    manifest = pd.read_csv(args.manifest).sort_values(["patch_version","demo_file"])
    con = sqlite3.connect(Path(args.db).resolve().as_uri()+"?mode=ro",uri=True)
    try:
        rounds = pd.read_sql("""SELECT demo_file,round_num,tick_start,tick_freeze_end
                                FROM rounds JOIN matches ON rounds.match_id=matches.id""",con)
    finally:
        con.close()
    obs = []
    for demo in manifest.drop_duplicates("patch_version").itertuples():
        r = rounds[rounds.demo_file.eq(demo.demo_file)].sort_values("tick_start")
        ticks = np.concatenate([np.arange(q.tick_start,q.tick_freeze_end+1,4) for q in r.itertuples()])
        parser = DemoParser(str(Path(args.demos)/demo.demo_file))
        cols = ["balance","current_equip_value","inventory","armor_value","has_helmet","has_defuser"]
        x = parser.parse_ticks(cols,ticks=ticks.tolist()).dropna(subset=cols)
        x["tick"] = x.tick.astype("int64")
        x = pd.merge_asof(x.sort_values("tick"),r,left_on="tick",right_on="tick_start")
        x = x.sort_values(["round_num","steamid","tick"])
        previous = x.groupby(["round_num","steamid"])[cols].shift()
        spent = previous.balance - x.balance
        keep = spent.gt(0) & spent.eq(x.current_equip_value - previous.current_equip_value)
        for i in x.index[keep]:
            now, old = x.loc[i], previous.loc[i]
            new, prior = Counter(now.inventory), Counter(old.inventory)
            added = list((new-prior).elements())
            item = None
            if (len(added)==1 and not prior-new and now.armor_value==old.armor_value
                    and now.has_helmet==old.has_helmet and now.has_defuser==old.has_defuser
                    and added[0] in {"AK-47","M4A1-S","M4A4"}):
                item = added[0]
            elif (new==prior and old.armor_value==0 and now.armor_value==100 and
                  not old.has_helmet and now.has_helmet and now.has_defuser==old.has_defuser):
                item = "colete+capacete"
            if item:
                obs.append((demo.patch_version,demo.demo_file,item,int(spent[i])))
        start = x[x.round_num.isin([1,13]) & x.balance.eq(800) & x.armor_value.eq(0) & ~x.has_defuser]
        for q in start.drop_duplicates(["steamid","round_num"]).itertuples():
            if len(q.inventory)==2 and any(w in q.inventory for w in ("USP-S","Glock-18","P2000")):
                obs.append((demo.patch_version,demo.demo_file,"equipamento inicial com pistola",q.current_equip_value))
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    result = pd.DataFrame(obs,columns=["patch","demo","item","valor"])
    result.value_counts(sort=False).rename("ocorrencias").to_csv(out/"observacoes.csv")


if __name__ == "__main__":
    main()
