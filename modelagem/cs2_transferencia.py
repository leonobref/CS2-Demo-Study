"""Avaliação pareada dos modelos econômicos e completos em séries fora do treino."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from cs2_classification import SCENARIOS, SEED, TARGET, make_pipeline, scenario_data
from cs2_complementos import THREE
from cs2_robustness import ece, split_types


def load_sample(csv, manifest):
    r = pd.read_csv(csv)
    m = pd.read_csv(manifest)
    meta = m[["serie", "map_name", "evento", "data_partida", "patch_version"]].rename(columns={"serie": "series"})
    sample = r.merge(meta, on=["series", "map_name"], how="left", validate="many_to_one")
    if sample.evento.isna().any() or sample.duplicated(["match_id", "round_num"]).any():
        raise ValueError("Manifesto incompleto ou rounds duplicados")
    sample["data_partida"] = pd.to_datetime(sample.data_partida, format="%Y-%m-%d")
    return sample, m


def check_independent(dev, test, dev_manifest, test_manifest):
    for key in ("serie", "sha256", "hltv_id"):
        a, b = dev_manifest[key], test_manifest[key]
        if a.isna().any() or b.isna().any() or set(a.astype(str)) & set(b.astype(str)):
            raise ValueError(f"Chave ausente ou sobreposição entre bases: {key}")
    def signatures(df):
        return set((g.map_name.iloc[0], tuple(g.winner_team), int(g.t_score_before.iloc[-1]),
                    int(g.ct_score_before.iloc[-1])) for _, g in df.sort_values("round_num").groupby("match_id"))
    if signatures(dev) & signatures(test):
        raise ValueError("Sequência de round e placar repetidos")


def metrics(y, p):
    pred = p >= .5
    tp, tn = (pred & (y == 1)).sum(), (~pred & (y == 0)).sum()
    fp, fn = pred.sum() - tp, len(y) - pred.sum() - tn
    return np.array([roc_auc_score(y, p), np.mean((p-y)**2), (tp+tn)/len(y),
                     2*tp/max(2*tp+fp+fn, 1), .5*(tp/(tp+fn)+tn/(tn+fp)), ece(y, p)])


def compare(train, test, protocol, group, repeats=1000):
    if set(train.series) & set(test.series):
        raise ValueError("Série presente no treino e no teste")
    rows = []
    for scen in SCENARIOS:
        tr, te = scenario_data(train, scen), scenario_data(test, scen)
        y = te[TARGET].to_numpy()
        models = {"simples": THREE[:2] if scen == "pre" else THREE, "completo": sum(SCENARIOS[scen], [])}
        probs = []
        for cols in models.values():
            num, cat = split_types(cols)
            pipe = make_pipeline(LogisticRegression(C=1, max_iter=2000), num, cat)
            probs.append(pipe.fit(tr[cols], tr[TARGET]).predict_proba(te[cols])[:, 1])
        point = np.array([metrics(y, p) for p in probs])
        rng = np.random.default_rng(SEED)
        ix = list(te.groupby("series", sort=False).indices.values())
        boots = []
        for _ in range(repeats):
            idx = np.concatenate([ix[i] for i in rng.integers(len(ix), size=len(ix))])
            if np.unique(y[idx]).size == 2:
                boots.append([metrics(y[idx], p[idx]) for p in probs])
        boots = np.asarray(boots)
        teams = set(tr.t_team) | set(tr.ct_team)
        for model, val, draws in zip(["simples", "completo", "simples-completo"],
                                     [*point, point[0]-point[1]],
                                     [boots[:,0], boots[:,1], boots[:,0]-boots[:,1]]):
            row = dict(protocolo=protocol, teste=group, cenario=scen, modelo=model,
                       series_treino=tr.series.nunique(), series_teste=len(ix), mapas=te.match_id.nunique(),
                       rounds=len(te), prevalencia=y.mean(), replicas_validas=len(draws),
                       fim_treino=tr.data_partida.max(), inicio_teste=te.data_partida.min(),
                       equipes_recorrentes=len(teams & (set(te.t_team) | set(te.ct_team))),
                       mapas_novos=",".join(sorted(set(te.map_name)-set(tr.map_name))),
                       patches_treino=",".join(map(str, sorted(tr.patch_version.dropna().unique()))),
                       patches_teste=",".join(map(str, sorted(te.patch_version.dropna().unique()))))
            for j, metric in enumerate(["auc", "brier", "acuracia", "f1", "acuracia_balanceada", "ece"]):
                row[metric] = val[j]
                row[metric+"_inf"], row[metric+"_sup"] = np.percentile(draws[:,j], [2.5,97.5])
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="datasets/model_rounds.csv")
    ap.add_argument("--manifest", default="docs/MANIFESTO_COLETA.csv")
    ap.add_argument("--confirmacao", help="CSV de rounds do evento independente pré-especificado")
    ap.add_argument("--manifesto-confirmacao")
    ap.add_argument("--output", default="results/transferencia")
    args = ap.parse_args()
    sample, manifest = load_sample(args.csv, args.manifest)
    rows = []
    if args.confirmacao or args.manifesto_confirmacao:
        if not (args.confirmacao and args.manifesto_confirmacao):
            ap.error("Informe o CSV e o manifesto da confirmação")
        other, m = load_sample(args.confirmacao, args.manifesto_confirmacao)
        check_independent(sample, other, manifest, m)
        if other.evento.nunique() != 1 or other.data_partida.isna().any() or sample.data_partida.max() >= other.data_partida.min():
            raise ValueError("A confirmação exige um evento datado posterior ao desenvolvimento")
        rows.extend(compare(sample, other, "confirmacao", other.evento.iloc[0]))
    else:
        if sample.data_partida.isna().any():
            raise ValueError("Datas verificadas são necessárias para as partições temporais")
        for event, test in sample.groupby("evento"):
            rows.extend(compare(sample[sample.evento != event], test, "campeonato", event))
            # Só séries de outros eventos inteiramente anteriores ao início do teste.
            last_date = sample.groupby("series").data_partida.transform("max")
            train = sample[(sample.evento != event) & (last_date < test.data_partida.min())]
            if not train.empty:
                rows.extend(compare(train, test, "cronologico", event))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    file = "confirmacao.csv" if args.confirmacao else "avaliacao_pareada.csv"
    pd.DataFrame(rows).to_csv(out / file, index=False)


if __name__ == "__main__":
    main()
