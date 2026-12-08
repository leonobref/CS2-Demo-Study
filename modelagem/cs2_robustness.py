"""
cs2_robustness.py
=================
Análises complementares da classificação (TCC 2). Usa os mesmos folds por série
de cs2_classification.py e trabalha com as previsões fora da amostra (cada round
é previsto pelo modelo que não viu a sua série).

Saídas (pasta --output):
  desempenho_agrupado.csv     AUC, Brier, ECE e inclinação de calibração
  comparacoes_ic.csv          diferença de AUC entre modelos e cenários, IC 95%
  ablacao.csv                 logística com subconjuntos de variáveis
  permutacao_grupos.csv       queda de AUC ao embaralhar GRUPOS de variáveis
  ajuste_hiperparametros.csv  validação cruzada aninhada
  comparacoes_ic_ajustados.csv  diferenças de AUC entre os modelos ajustados
  por_equipe.csv              treino sem as séries de uma equipe, teste nelas
  por_tipo_round.csv          AUC em pistols e nos demais rounds
  matriz_confusao.csv         logística, limiar 0,5
  fig_roc_calibracao.png

Os IC reamostram séries inteiras com as previsões fixas: medem a incerteza da
amostra de teste, e não a do treino.

Uso:
  python modelagem/cs2_robustness.py --csv datasets/model_rounds.csv --output results/robustez
"""

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from cs2_classification import (SCENARIOS, SEED, TARGET, make_models, make_pipeline,
                               scenario_data)

log = logging.getLogger("cs2_robustness")

ECON = ["t_equip_total", "ct_equip_total", "t_rifles", "ct_rifles", "t_awps", "ct_awps",
        "t_armors", "ct_armors", "t_helmets", "ct_helmets", "ct_defusers",
        "t_buy_team", "ct_buy_team"]
GROUPS = {
    "economia": ECON,
    "placar e fase": ["round_num", "t_score_before", "ct_score_before", "t_won_prev", "phase"],
    "mapa": ["map_name"],
    "primeira eliminação": ["opening_t", "opening_awp", "time_to_opening_s"],
    "granadas": [f"{s}_{g}_pre" for s in ("t", "ct")
                 for g in ("smokes", "flashes", "hes", "molotovs")],
}
GRIDS = {
    "logistica": {"model__C": [0.0003, 0.001, 0.003, 0.01, 0.1, 1.0]},
    "arvore": {"model__max_depth": [2, 3, 4, 6], "model__min_samples_leaf": [15, 30, 60, 100]},
    "random_forest": {"model__min_samples_leaf": [5, 15, 30, 60, 100],
                      "model__max_features": ["sqrt", 0.5, 0.8]},
    "xgboost": {"model__max_depth": [1, 2, 3], "model__learning_rate": [0.01, 0.02, 0.05],
                "model__n_estimators": [100, 200, 400]},
}


def folds(df, n_splits=5):
    return list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=SEED)
                .split(df, df[TARGET], df["series"]))


def split_types(cols):
    cat = [c for c in cols if c in SCENARIOS["pre"][1]]
    return [c for c in cols if c not in cat], cat


def oof(df, cols, model, cv):
    """Previsão de cada round pelo modelo que não viu a série dele."""
    num, cat = split_types(cols)
    p = np.zeros(len(df))
    for tr, te in cv:
        pipe = make_pipeline(clone(model), num, cat).fit(df[cols].iloc[tr], df[TARGET].values[tr])
        p[te] = pipe.predict_proba(df[cols].iloc[te])[:, 1]
    return p


def ece(y, p, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return sum((b == i).mean() * abs(p[b == i].mean() - y[b == i].mean())
               for i in range(bins) if (b == i).any())


def calibration_slope(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return LogisticRegression(C=1e9).fit(np.log(p / (1 - p))[:, None], y).coef_[0][0]


def series_bootstrap(df, n_boot):
    idx = [np.flatnonzero(df["series"].values == s) for s in df["series"].unique()]
    rng = np.random.default_rng(SEED)
    return [np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
            for _ in range(n_boot)]


def diff_ci(y, a, b, boots):
    d = [roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in boots]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"dif_auc": roc_auc_score(y, a) - roc_auc_score(y, b), "ic_inf": lo, "ic_sup": hi}


def group_permutation(df, cols, model, cv, repeats):
    """Embaralha as colunas do grupo em conjunto, preservando a relação entre elas."""
    num, cat = split_types(cols)
    rng = np.random.default_rng(SEED)
    rows = []
    for f, (tr, te) in enumerate(cv):
        pipe = make_pipeline(clone(model), num, cat).fit(df[cols].iloc[tr], df[TARGET].values[tr])
        X, y = df[cols].iloc[te].reset_index(drop=True), df[TARGET].values[te]
        base = roc_auc_score(y, pipe.predict_proba(X)[:, 1])
        for g, members in GROUPS.items():
            members = [c for c in members if c in cols]
            if not members:
                continue
            drops = []
            for _ in range(repeats):
                Z = X.copy()
                Z[members] = X[members].iloc[rng.permutation(len(X))].set_axis(X.index)
                drops.append(base - roc_auc_score(y, pipe.predict_proba(Z)[:, 1]))
            rows.append({"grupo": g, "fold": f, "queda_auc": np.mean(drops)})
    return pd.DataFrame(rows).groupby("grupo")["queda_auc"].agg(["mean", "std"]).reset_index()


def nested_cv(df, cols, name, model, cv):
    """Escolhe hiperparâmetros só com as séries de treino de cada fold externo."""
    num, cat = split_types(cols)
    y, aucs, briers, best = df[TARGET].values, [], [], []
    oof_p = np.zeros(len(df))
    for tr, te in cv:
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=SEED)
        gs = GridSearchCV(make_pipeline(clone(model), num, cat), GRIDS[name],
                          scoring="roc_auc", cv=inner)
        gs.fit(df[cols].iloc[tr], y[tr], groups=df["series"].values[tr])
        p = gs.predict_proba(df[cols].iloc[te])[:, 1]
        oof_p[te] = p
        aucs.append(roc_auc_score(y[te], p))
        briers.append(brier_score_loss(y[te], p))
        best.append({k.replace("model__", ""): v for k, v in gs.best_params_.items()})
    return {"auc": np.mean(aucs), "auc_dp": np.std(aucs, ddof=1),
            "brier": np.mean(briers), "ece": ece(y, oof_p),
            "inclinacao": calibration_slope(y, oof_p), "melhores": best}, oof_p


def plot_roc_calibration(ys, preds, out):
    """ys: resultado observado de cada cenário (as populações diferem)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    names = {"logistica": "Regressão logística", "random_forest": "Random Forest",
             "xgboost": "XGBoost", "arvore": "Árvore de decisão"}
    colors = {"logistica": "#1F4E79", "random_forest": "#C8553D",
              "xgboost": "#4F8A4C", "arvore": "#8A8F98"}
    styles = {"logistica": "-", "random_forest": "--", "xgboost": "-.", "arvore": ":"}
    for col, (scen, title) in enumerate([("pre", "pré-round"), ("full", "pós-abertura")]):
        y = ys[scen]
        for (s, m), p in preds.items():
            if s != scen:
                continue
            kw = dict(color=colors[m], ls=styles[m], lw=1.6)
            fpr, tpr, _ = roc_curve(y, p)
            auc = f"{roc_auc_score(y, p):.3f}".replace(".", ",")
            axes[0, col].plot(fpr, tpr, label=f"{names[m]} ({auc})", **kw)
            q = pd.qcut(p, 10, duplicates="drop")
            g = pd.DataFrame({"p": p, "y": y}).groupby(q, observed=True).mean()
            axes[1, col].plot(g["p"], g["y"], marker="o", ms=3, label=names[m], **kw)
        axes[0, col].set(title=f"Curva ROC, cenário {title}", xlabel="Taxa de falsos positivos",
                         ylabel="Taxa de verdadeiros positivos")
        axes[1, col].set(title=f"Calibração, cenário {title}",
                         xlabel="Probabilidade prevista (média por decil)",
                         ylabel="Frequência de vitória do TR", xlim=(0, 1), ylim=(0, 1))
    for ax in axes.flat:
        ax.plot([0, 1], [0, 1], color="#999", lw=0.8, zorder=0)
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_roc_calibracao.png", dpi=200)
    plt.close(fig)


def by_round_type(df, y, preds, boots):
    rows = []
    for (s, m), p in preds.items():
        if m != "logistica":
            continue
        for label, value in (("pistol", 1), ("demais", 0)):
            mask = (df["is_pistol"] == value).values
            b = [roc_auc_score(y[i[mask[i]]], p[i[mask[i]]]) for i in boots]
            rows.append({"cenario": s, "rounds": label, "n": int(mask.sum()),
                         "auc": roc_auc_score(y[mask], p[mask]),
                         "ic_inf": np.percentile(b, 2.5), "ic_sup": np.percentile(b, 97.5)})
    return pd.DataFrame(rows)


def by_team(df, y, preds, cols, model, min_series=10):
    """Nenhuma série da equipe entra no treino (as adversárias podem entrar)."""
    long = pd.concat([df[["series", c]].set_axis(["series", "team"], axis=1)
                      for c in ("t_team", "ct_team")]).drop_duplicates()
    n_series = long.groupby("team").size()
    rows = []
    for team in n_series[n_series >= min_series].index:
        test = df["series"].isin(long.loc[long["team"] == team, "series"]).values
        for s in cols:
            p = oof(df, cols[s], model, [(np.flatnonzero(~test), np.flatnonzero(test))])
            rows.append({"equipe": team, "cenario": s, "series": n_series[team],
                         "n_treino": int((~test).sum()), "n_teste": int(test.sum()),
                         "auc": roc_auc_score(y[test], p[test]),
                         "auc_cv_mesmos_rounds": roc_auc_score(y[test],
                                                               preds[s, "logistica"][test])})
    return pd.DataFrame(rows)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="Análises complementares da classificação")
    ap.add_argument("--csv", default="datasets/model_rounds.csv")
    ap.add_argument("--output", "-o", default="results/robustez")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--perm-repeats", type=int, default=20)
    ap.add_argument("--skip-tuning", action="store_true")
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.csv)
    cols = {s: n + c for s, (n, c) in SCENARIOS.items()}
    # População, partições e reamostragens próprias de cada cenário (scenario_data)
    D = {s: scenario_data(raw, s) for s in cols}
    Y = {s: D[s][TARGET].values for s in cols}
    CV = {s: folds(D[s]) for s in cols}
    BOOT = {s: series_bootstrap(D[s], args.n_boot) for s in cols}
    models = {k: m for k, m in make_models().items() if k != "dummy"}
    logit = models["logistica"]
    log.info(f"  rounds: pré-round {len(D['pre'])}, pós-abertura {len(D['full'])}")

    # Cada variável do cenário pós-abertura pertence a exatamente um grupo
    members = [c for g in GROUPS.values() for c in g]
    if sorted(members) != sorted(cols["full"]):
        raise SystemExit(f"GROUPS desatualizado: {set(members) ^ set(cols['full'])}")

    preds = {(s, m): oof(D[s], cols[s], mod, CV[s]) for s in cols for m, mod in models.items()}
    pd.DataFrame([{"cenario": s, "modelo": m, "rounds": len(p), "auc": roc_auc_score(Y[s], p),
                   "acuracia": accuracy_score(Y[s], p >= .5), "brier": brier_score_loss(Y[s], p),
                   "ece": ece(Y[s], p), "inclinacao": calibration_slope(Y[s], p)}
                  for (s, m), p in preds.items()]).to_csv(out / "desempenho_agrupado.csv", index=False)
    pd.DataFrame([{"cenario": s, **dict(zip(["vn", "fp", "fn", "vp"], confusion_matrix(
        Y[s], preds[s, "logistica"] >= .5).ravel()))} for s in cols]
    ).to_csv(out / "matriz_confusao.csv", index=False)
    plot_roc_calibration(Y, preds, out)

    # Ablação: todos os subconjuntos na MESMA população (rounds com primeira
    # eliminação), para que as diferenças entre eles sejam comparáveis
    da, ya, cva, ba = D["full"], Y["full"], CV["full"], BOOT["full"]
    sets = {
        "só mapa": ["map_name"],
        "só placar, fase e mapa": GROUPS["placar e fase"] + ["map_name"],
        "só equipamento total dos dois lados": ["t_equip_total", "ct_equip_total"],
        "só economia": ECON,
        "pré-round": cols["pre"],
        "só lado da primeira eliminação": ["opening_t"],
        "equipamento total + primeira eliminação": ["t_equip_total", "ct_equip_total", "opening_t"],
        "pré-round + primeira eliminação": cols["pre"] + ["opening_t"],
        "pré-round + granadas": cols["pre"] + GROUPS["granadas"],
        "completo sem granadas": [c for c in cols["full"] if c not in GROUPS["granadas"]],
        "completo": cols["full"],
    }
    abl = {k: oof(da, v, logit, cva) for k, v in sets.items()}
    pd.DataFrame([{"variaveis": k, "n": len(sets[k]), "rounds": len(da), "auc": roc_auc_score(ya, p),
                   "acuracia": accuracy_score(ya, p >= .5), "brier": brier_score_loss(ya, p)}
                  for k, p in abl.items()]).to_csv(out / "ablacao.csv", index=False)

    comp = []
    for s in cols:
        for m in models:
            if m != "logistica":
                comp.append({"comparacao": f"{s}: logistica - {m}",
                             **diff_ci(Y[s], preds[s, "logistica"], preds[s, m], BOOT[s])})
    for a, b in [("completo", "pré-round"),
                 ("pré-round + primeira eliminação", "pré-round"),
                 ("pré-round", "só equipamento total dos dois lados"),
                 ("completo", "completo sem granadas"),
                 ("pré-round + granadas", "pré-round"),
                 ("completo", "pré-round + primeira eliminação"),
                 ("completo", "equipamento total + primeira eliminação")]:
        comp.append({"comparacao": f"{a} - {b}", **diff_ci(ya, abl[a], abl[b], ba)})
    pd.DataFrame(comp).to_csv(out / "comparacoes_ic.csv", index=False)
    log.info("  ✔ ablação e intervalos")

    pd.concat([by_round_type(D[s], Y[s], {k: v for k, v in preds.items() if k[0] == s}, BOOT[s])
               for s in cols]).to_csv(out / "por_tipo_round.csv", index=False)
    pd.concat([by_team(D[s], Y[s], preds, {s: cols[s]}, logit) for s in cols]
              ).to_csv(out / "por_equipe.csv", index=False)
    log.info("  ✔ por tipo de round e por equipe")

    pd.concat([group_permutation(D[s], cols[s], mod, CV[s], args.perm_repeats).assign(cenario=s, modelo=m)
               for s in cols for m, mod in models.items()]
              ).to_csv(out / "permutacao_grupos.csv", index=False)
    log.info("  ✔ permutação por grupo")

    if not args.skip_tuning:
        rows, tuned = [], {}
        for s in cols:
            for m, mod in models.items():
                res, tuned[s, m] = nested_cv(D[s], cols[s], m, mod, CV[s])
                rows.append({"cenario": s, "modelo": m, **res})
        pd.DataFrame(rows).to_csv(out / "ajuste_hiperparametros.csv", index=False)
        pd.DataFrame([{"comparacao": f"{s}: logistica - {m}",
                       **diff_ci(Y[s], tuned[s, "logistica"], tuned[s, m], BOOT[s])}
                      for s, m in tuned if m != "logistica"]
                     ).to_csv(out / "comparacoes_ic_ajustados.csv", index=False)
        log.info("  ✔ ajuste aninhado")
    log.info(f"💾 Resultados em {out}/")


if __name__ == "__main__":
    main()
