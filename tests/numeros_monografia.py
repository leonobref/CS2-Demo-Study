"""
numeros_monografia.py
=====================
Números da monografia calculados a partir dos arquivos de results/. Usado por
tests/test_monografia.py para conferir se o texto (pasta ../Monografia) está
de acordo com os resultados, e pelo script que atualiza o texto.

Cada função devolve trechos EXATOS que o texto deve conter.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def f3(v):
    return f"{v:.3f}".replace(".", ",")


def f2(v):
    return f"{v:.2f}".replace(".", ",")


def f1(v):
    return f"{v:.1f}".replace(".", ",")


def pct(v):
    return f"{100 * v:.1f}".replace(".", ",") + r"\%"


def sg(v):
    """Número com sinal para o texto: negativo em modo matemático."""
    return f"$-${f3(-v)}" if round(v, 3) < 0 else f3(abs(v))


NM = {"dummy": r"\textit{Dummy}", "logistica": "Regressão logística", "arvore": "Árvore de decisão",
      "random_forest": "Random Forest", "xgboost": "XGBoost"}
SL = {"pre": "Pré-round", "full": "Pós-abertura"}


def tabela_metricas():
    mt = pd.read_csv(RES / "classificacao/metricas_resumo.csv").set_index(["cenario", "modelo"])
    rows = []
    for s in ("pre", "full"):
        for k, n in NM.items():
            r = mt.loc[(s, k)]
            rows.append(f"{SL[s] if k == 'dummy' else '':<12} & {n} & " + " & ".join(
                f"{f3(r[c + '_mean'])} ({f3(r[c + '_std'])})"
                for c in ("acuracia", "f1", "roc_auc", "brier")) + r" \\")
        rows.append(r"\hline")
    return "\n".join(rows) + "\n"


def tabela_ajuste():
    tj = pd.read_csv(RES / "robustez/ajuste_hiperparametros.csv").set_index(["cenario", "modelo"])
    rows = []
    for s in ("pre", "full"):
        for k in ("logistica", "arvore", "random_forest", "xgboost"):
            r = tj.loc[(s, k)]
            rows.append(f"{SL[s] if k == 'logistica' else ''} & {NM[k]} & {f3(r.auc)} ({f3(r.auc_dp)}) & "
                        f"{f3(r.brier)} & {f3(r.ece)} & {f2(r.inclinacao)} \\\\")
        rows.append(r"\hline")
    return "\n".join(rows) + "\n"


def tabela_ablacao():
    ab = pd.read_csv(RES / "robustez/ablacao.csv")
    ren = {"completo sem granadas": "Pós-abertura sem granadas", "completo": "Pós-abertura (todas)"}
    cap = lambda s: ren.get(s, s[0].upper() + s[1:])
    return "\n".join(f"{cap(r.variaveis)} & {r.n} & {f3(r.auc)} & {f3(r.acuracia)} & {f3(r.brier)} \\\\"
                     for r in ab.itertuples()) + "\n"


def tabela_grupos():
    g = pd.read_csv(RES / "robustez/permutacao_grupos.csv")
    g = g[g.modelo == "logistica"].set_index(["cenario", "grupo"])
    def num(v):
        return f"${f3(v)}$" if round(v, 3) < 0 else f3(abs(v))

    cell = lambda s, k: (f"{num(g.loc[(s, k), 'mean'])} ({f3(g.loc[(s, k), 'std'])})"
                         if (s, k) in g.index else "---")
    return "\n".join(f"{k[0].upper() + k[1:]} & {cell('pre', k)} & {cell('full', k)} \\\\"
                     for k in ("economia", "primeira eliminação", "placar e fase", "mapa", "granadas")) + "\n"


def tabela_eventos():
    ev = pd.read_csv(RES / "complementos/validacao_por_evento.csv")
    le = ev[ev.modelo == "logistica"]
    rows = []
    for e, grp in le.groupby("evento_teste", sort=True):
        g = grp.set_index("cenario")
        rows.append(f"{e} & {int(g.loc['pre', 'series'])} & "
                    f"{int(g.loc['pre', 'rounds']):,}".replace(",", ".") + " & "
                    + " & ".join(f"{f3(g.loc[s, 'auc'])} ({f3(g.loc[s, 'ic_inf'])} a {f3(g.loc[s, 'ic_sup'])})"
                                 for s in ("pre", "full")) + r" \\")
    return "\n".join(rows) + "\n"


def trechos():
    """(arquivo, trecho) que precisam aparecer literalmente no texto."""
    mt = pd.read_csv(RES / "classificacao/metricas_resumo.csv").set_index(["cenario", "modelo"])
    dg = pd.read_csv(RES / "robustez/desempenho_agrupado.csv").set_index(["cenario", "modelo"])
    mc = pd.read_csv(RES / "robustez/matriz_confusao.csv").set_index("cenario")
    ab = pd.read_csv(RES / "robustez/ablacao.csv").set_index("variaveis")
    lr_full, lr_pre = mt.loc[("full", "logistica")], mt.loc[("pre", "logistica")]
    B = "sections/05-resultados.tex"
    out = [
        (B, tabela_metricas()), (B, tabela_ajuste()), (B, tabela_ablacao()),
        (B, tabela_grupos()), (B, tabela_eventos()),
        (B, f"logística alcançou ROC-AUC de {f3(lr_pre.roc_auc_mean)}"),
        (B, f"logística subiu para {f3(lr_full.roc_auc_mean)}"),
        (B, f"acurácia, para {pct(lr_full.acuracia_mean)}"),
        (B, f"acertou {int(mc.loc['full', 'vn']):,} dos".replace(",", ".")),
        (B, f"e {int(mc.loc['full', 'vp']):,} dos".replace(",", ".")),
        (B, f"alcançaram {f3(ab.loc['equipamento total + primeira eliminação', 'auc'])}"),
        ("pretextuais/resumo.tex", f"o valor subiu para {f3(lr_full.roc_auc_mean)}"),
        ("pretextuais/resumo.tex", f"alcançou ROC-AUC de {f3(ab.loc['equipamento total + primeira eliminação', 'auc'])}"),
        ("pretextuais/abstract.tex", f"raised it to {f'{lr_full.roc_auc_mean:.3f}'}"),
        ("sections/06-consideracoes-finais.tex", f"de {f3(lr_full.roc_auc_mean)} com"),
    ]
    return out
