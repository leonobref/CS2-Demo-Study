"""
cs2_complementos.py
===================
Análises complementares da classificação pedidas na revisão do TCC (P1-06,
P1-07 e P2-02), feitas só com o dataset existente.

  1. Desempenho por classe (CT e TR) e por limiar, a partir das previsões fora
     da amostra da regressão logística (mesmas partições por série).
  2. Validação por campeonato: treina com quatro eventos e testa no quinto
     (leave-one-tournament-out). É uma avaliação de transferência entre
     eventos, não uma previsão cronológica (as datas não estão no banco).
  3. Modelo de três variáveis (equipamento das duas equipes + lado da primeira
     eliminação): coeficientes na escala original, razões de chances, IC por
     bootstrap de séries e probabilidades previstas em cenários típicos.
     Ajuste na base inteira, só para leitura: a avaliação continua sendo a
     fora da amostra (cs2_robustness.py, ablação).

Tudo o que é escolha (limiares, cenários, número de reamostragens) está fixado
abaixo, antes da execução.

Uso:
  python modelagem/cs2_complementos.py --csv datasets/model_rounds.csv --output results/complementos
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
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cs2_classification import SCENARIOS, SEED, TARGET, make_models, scenario_data
from cs2_robustness import folds, oof

log = logging.getLogger("cs2_complementos")

THRESHOLDS = [0.30, 0.35, 0.40, 0.445, 0.50, 0.55, 0.60, 0.65, 0.70]   # 0,445 = taxa de vitória TR
N_BOOT = 1000
EVENTS = {   # prefixo da pasta da série → nome do evento
    "blast-rivals-2026-season-2": "BLAST Rivals 2026 S2",
    "esl-pro-league-season-24": "ESL Pro League S24",
    "iem-beijing-2026": "IEM Beijing 2026",
    "pgl-masters-bucharest-2026": "PGL Masters Bucharest 2026",
    "thunderpick-world-championship-2026": "Thunderpick WC 2026",
}
THREE = ["t_equip_total", "ct_equip_total", "opening_t"]
# Cenários: equipamento total = mediana da categoria no próprio lado (fora dos pistols)
SCEN = [("full_buy", "full_buy"), ("full_buy", "force_buy"), ("force_buy", "full_buy"),
        ("full_buy", "eco"), ("eco", "full_buy"), ("half_buy", "full_buy")]
LABEL = {"eco": "eco", "force_buy": "force", "half_buy": "half", "full_buy": "full"}


def event_of(series: str) -> str:
    for prefix, name in EVENTS.items():
        if series.startswith(prefix):
            return name
    raise ValueError(f"Série sem evento conhecido: {series}")


def series_boot(df, rng):
    idx = [np.flatnonzero(df["series"].values == s) for s in df["series"].unique()]
    return [np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
            for _ in range(N_BOOT)]


# =============================================================================
# 1. DESEMPENHO POR CLASSE E POR LIMIAR
# =============================================================================

def per_class(data, preds):
    rows, curve = [], []
    for scen, p in preds.items():
        y = data[scen][TARGET].values
        pred = (p >= 0.5).astype(int)
        prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
        for k, cls in enumerate(["CT", "TR"]):
            rows.append({"cenario": scen, "classe": cls, "precisao": prec[k], "revocacao": rec[k],
                         "f1": f1[k], "suporte": int(sup[k])})
        rows.append({"cenario": scen, "classe": "acuracia balanceada",
                     "revocacao": balanced_accuracy_score(y, pred)})
        for t in THRESHOLDS:
            pr = (p >= t).astype(int)
            pc, rc, _, _ = precision_recall_fscore_support(y, pr, labels=[0, 1], zero_division=0)
            curve.append({"cenario": scen, "limiar": t, "acuracia": (pr == y).mean(),
                          "acuracia_balanceada": balanced_accuracy_score(y, pr),
                          "revocacao_CT": rc[0], "revocacao_TR": rc[1],
                          "previstos_TR": pr.mean()})
    return pd.DataFrame(rows), pd.DataFrame(curve)


# =============================================================================
# 2. VALIDAÇÃO POR CAMPEONATO
# =============================================================================

def leave_one_tournament_out(raw, rng):
    rows = []
    for scen, (num, cat) in SCENARIOS.items():
        df = scenario_data(raw, scen)
        ev = df["series"].map(event_of)
        cols = [c for c in num + cat if c in df]
        for m, model in make_models().items():
            if m == "dummy":
                continue
            for name in EVENTS.values():
                te = np.flatnonzero(ev == name)
                tr = np.flatnonzero(ev != name)
                p = oof(df, cols, model, [(tr, te)])[te]
                y = df[TARGET].values[te]
                sub = df.iloc[te].reset_index(drop=True)
                aucs = [roc_auc_score(y[i], p[i]) for i in series_boot(sub, rng)
                        if len(np.unique(y[i])) > 1]
                rows.append({"cenario": scen, "modelo": m, "evento_teste": name,
                             "series": sub["series"].nunique(), "rounds": len(te),
                             "auc": roc_auc_score(y, p), "ic_inf": np.percentile(aucs, 2.5),
                             "ic_sup": np.percentile(aucs, 97.5), "brier": brier_score_loss(y, p)})
    return pd.DataFrame(rows)


# =============================================================================
# 3. MODELO DE TRÊS VARIÁVEIS
# =============================================================================

def fit_three(df):
    X = df[THREE].astype(float)
    return Pipeline([("sc", StandardScaler()),
                     ("model", LogisticRegression(max_iter=2000, C=1.0))]).fit(X, df[TARGET])


def raw_coefs(pipe):
    """Coeficientes na escala original (por $1.000 de equipamento; abertura TR vs CT)."""
    sc, lr = pipe.named_steps["sc"], pipe.named_steps["model"]
    beta = lr.coef_[0] / sc.scale_
    return {"t_equip_total": beta[0] * 1000, "ct_equip_total": beta[1] * 1000,
            "opening_t": beta[2],
            "intercepto": lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_)}


def three_variable(df, rng):
    pipe = fit_three(df)
    point = raw_coefs(pipe)
    boots = []
    for i in series_boot(df, rng):
        boots.append(raw_coefs(fit_three(df.iloc[i])))
    b = pd.DataFrame(boots)
    unit = {"t_equip_total": "+$1.000 no equipamento total do TR",
            "ct_equip_total": "+$1.000 no equipamento total do CT",
            "opening_t": "primeira eliminação do TR (em vez do CT)",
            "intercepto": "intercepto (log-chance)"}
    coef = pd.DataFrame([{"variavel": k, "efeito": unit[k], "coef": v,
                          "coef_ic_inf": b[k].quantile(.025), "coef_ic_sup": b[k].quantile(.975),
                          "razao_chances": np.exp(v),
                          "rc_ic_inf": np.exp(b[k].quantile(.025)),
                          "rc_ic_sup": np.exp(b[k].quantile(.975))} for k, v in point.items()])

    no_pistol = df[df["is_pistol"] == 0]
    med = {(s, c): no_pistol.loc[no_pistol[f"{s}_buy_team"] == c, f"{s}_equip_total"].median()
           for s in ("t", "ct") for c in LABEL}
    rows = []
    for t_buy, ct_buy in SCEN:
        for opening, op_label in ((1.0, "TR"), (0.0, "CT")):
            x = pd.DataFrame([[med["t", t_buy], med["ct", ct_buy], opening]], columns=THREE)
            # Conferência: frequência observada nos rounds com as mesmas categorias e abertura
            obs = no_pistol[(no_pistol["t_buy_team"] == t_buy) & (no_pistol["ct_buy_team"] == ct_buy)
                            & (no_pistol["opening_t"] == opening)]
            rows.append({"compra_TR": LABEL[t_buy], "compra_CT": LABEL[ct_buy],
                         "equip_TR": med["t", t_buy], "equip_CT": med["ct", ct_buy],
                         "primeira_eliminacao": op_label,
                         "prob_vitoria_TR": pipe.predict_proba(x)[0, 1],
                         "rounds_observados": len(obs),
                         "vitoria_TR_observada": obs[TARGET].mean() if len(obs) else np.nan})
    return coef, pd.DataFrame(rows)


def plot_threshold(curve, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    names = {"pre": "pré-round", "full": "pós-abertura"}
    for ax, scen in zip(axes, ["pre", "full"]):
        c = curve[curve["cenario"] == scen]
        for col, lab, st in (("revocacao_CT", "Revocação CT", "--"), ("revocacao_TR", "Revocação TR", "-."),
                             ("acuracia_balanceada", "Acurácia balanceada", "-")):
            ax.plot(c["limiar"], c[col], st, marker="o", ms=3, label=lab)
        ax.axvline(0.5, color="#999", lw=0.8)
        ax.set(title=f"Cenário {names[scen]}", xlabel="Limiar de decisão (prob. de vitória do TR)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Valor")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_limiar.png", dpi=200)
    plt.close(fig)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="Análises complementares da classificação")
    ap.add_argument("--csv", default="datasets/model_rounds.csv")
    ap.add_argument("--output", "-o", default="results/complementos")
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    rng = np.random.default_rng(SEED)
    logit = make_models()["logistica"]

    data = {s: scenario_data(df, s) for s in SCENARIOS}
    preds = {s: oof(data[s], n + c, logit, folds(data[s])) for s, (n, c) in SCENARIOS.items()}
    cls, curve = per_class(data, preds)
    cls.to_csv(out / "desempenho_por_classe.csv", index=False)
    curve.to_csv(out / "desempenho_por_limiar.csv", index=False)
    plot_threshold(curve, out)
    log.info("  ✔ por classe e limiar")

    leave_one_tournament_out(df, rng).to_csv(out / "validacao_por_evento.csv", index=False)
    log.info("  ✔ validação por campeonato")

    # O modelo de três variáveis usa a abertura: mesma população do pós-abertura
    coef, scen = three_variable(data["full"], rng)
    coef.to_csv(out / "modelo_tres_variaveis_coef.csv", index=False)
    scen.to_csv(out / "modelo_tres_variaveis_cenarios.csv", index=False)
    log.info(f"💾 Resultados em {out}/")


if __name__ == "__main__":
    main()
