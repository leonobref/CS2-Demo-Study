"""
Garantias da avaliação (sem vazamento) e integridade do banco real.

    python -m unittest discover tests

Os testes de banco abrem cs2.db SOMENTE PARA LEITURA e são pulados se ele não
existir (por exemplo, num clone do repositório sem as demos processadas).
"""

import logging
import sqlite3
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for folder in ("", "coleta", "analise", "modelagem"):
    sys.path.insert(0, str(ROOT / folder))

import cs2_common as C
from cs2_classification import SCENARIOS, make_pipeline
from cs2_robustness import folds
from sklearn.linear_model import LogisticRegression

logging.disable(logging.CRITICAL)
DB = ROOT / "cs2.db"


def toy(n_series=20, per=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_series):
        for i in range(per):
            rows.append(dict(series=f"s{s}", t_win=int(rng.random() < .45),
                             x=rng.normal(s, 1), mapa=rng.choice(["a", "b"])))
    return pd.DataFrame(rows)


class SemVazamento(unittest.TestCase):
    def test_folds_nao_compartilham_series(self):
        df = toy()
        cv = folds(df)
        self.assertEqual(len(cv), 5)
        vistos = set()
        for tr, te in cv:
            treino, teste = set(df["series"].iloc[tr]), set(df["series"].iloc[te])
            self.assertFalse(treino & teste)
            vistos |= teste
        self.assertEqual(vistos, set(df["series"]))     # cada série é testada uma vez

    def test_imputacao_e_padronizacao_usam_so_o_treino(self):
        tr = pd.DataFrame({"x": [1.0, 2.0, np.nan, 3.0], "mapa": ["a", "b", "a", "b"]})
        te = pd.DataFrame({"x": [1000.0, np.nan], "mapa": ["a", "c"]})
        pipe = make_pipeline(LogisticRegression(), ["x"], ["mapa"]).fit(tr, [0, 1, 0, 1])
        num = pipe.named_steps["prep"].named_transformers_["num"]
        self.assertEqual(num.named_steps["imp"].statistics_[0], 2.0)      # mediana do treino
        self.assertAlmostEqual(num.named_steps["sc"].mean_[0], 2.0)        # média do treino
        pipe.predict_proba(te)    # categoria nova no teste não quebra (handle_unknown)
        self.assertEqual(num.named_steps["imp"].statistics_[0], 2.0)      # prever não reajusta

    def test_cenario_pre_round_nao_usa_a_rodada(self):
        pre = set(SCENARIOS["pre"][0]) | set(SCENARIOS["pre"][1])
        proibidas = {"opening_t", "opening_awp", "time_to_opening_s", "win_reason_label",
                     "winner_team", "t_win"}
        self.assertFalse(pre & proibidas)
        # granadas antes da abertura só existem no cenário pós-primeira eliminação
        granadas = ("smokes", "flashes", "hes", "molotovs", "util")
        self.assertFalse([c for c in pre if any(g in c for g in granadas)])


@unittest.skipUnless(DB.exists(), "cs2.db ausente")
class BancoReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)

    @classmethod
    def tearDownClass(cls):
        cls.con.close()

    def one(self, sql):
        return self.con.execute(sql).fetchone()[0]

    def test_integridade_e_chaves(self):
        self.assertEqual(self.one("PRAGMA quick_check"), "ok")
        self.assertEqual(self.con.execute("PRAGMA foreign_key_check").fetchall(), [])
        for t in ("rounds", "kills", "grenades", "economy", "match_players"):
            self.assertEqual(self.one(f"SELECT COUNT(*) FROM {t} x LEFT JOIN matches m "
                                      f"ON m.id = x.match_id WHERE m.id IS NULL"), 0, t)

    def test_cinco_jogadores_por_lado_em_todo_round(self):
        self.assertEqual(self.one("SELECT COUNT(*) FROM (SELECT COUNT(*) n FROM economy "
                                  "WHERE round_num > 0 GROUP BY match_id, round_num, team_label "
                                  "HAVING n <> 5)"), 0)

    def test_rounds_sem_lacuna_e_ticks_em_ordem(self):
        self.assertEqual(self.one("SELECT COUNT(*) FROM (SELECT match_id FROM rounds "
                                  "GROUP BY match_id HAVING MIN(round_num) <> 1 "
                                  "OR MAX(round_num) <> COUNT(*))"), 0)
        self.assertEqual(self.one("SELECT COUNT(*) FROM rounds WHERE NOT (tick_start <= "
                                  "tick_freeze_end AND tick_freeze_end < tick_round_end "
                                  "AND tick_round_end <= tick_end)"), 0)

    def test_placar_final_respeita_mr12_e_prorrogacao(self):
        r = pd.read_sql("SELECT match_id, round_num, t_score, ct_score FROM rounds", self.con)
        fim = r.sort_values("round_num").groupby("match_id").tail(1)
        venc = fim[["t_score", "ct_score"]].max(axis=1)
        self.assertTrue(((venc == 13) | ((venc > 13) & ((venc - 13) % 3 == 0))).all())

    def test_caixa_corrigido_cobre_o_gasto(self):
        e = pd.read_sql("SELECT match_id, round_num, steam_id, money_start, money_spent "
                        "FROM economy WHERE round_num > 0", self.con)
        cru = int((e["money_spent"] > e["money_start"]).sum())
        e = C.fix_overtime_money(e, self.con)
        self.assertGreater(cru, 0)                                    # o defeito existe no banco
        self.assertEqual(int((e["money_spent"] > e["money_start"]).sum()), 0)   # e é corrigido


if __name__ == "__main__":
    unittest.main()
