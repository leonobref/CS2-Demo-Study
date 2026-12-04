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

    def test_pos_abertura_exclui_rounds_sem_primeira_eliminacao(self):
        from cs2_classification import scenario_data
        df = pd.DataFrame({"opening_side": ["T", None, "CT"], "t_win": [1, 1, 0]})
        self.assertEqual(len(scenario_data(df, "full")), 2)    # sem instante de previsão
        self.assertEqual(len(scenario_data(df, "pre")), 3)

    def test_cenario_pre_round_nao_usa_a_rodada(self):
        pre = set(SCENARIOS["pre"][0]) | set(SCENARIOS["pre"][1])
        proibidas = {"opening_t", "opening_awp", "time_to_opening_s", "win_reason_label",
                     "winner_team", "t_win"}
        self.assertFalse(pre & proibidas)
        # granadas antes da abertura só existem no cenário pós-primeira eliminação
        granadas = ("smokes", "flashes", "hes", "molotovs", "util")
        self.assertFalse([c for c in pre if any(g in c for g in granadas)])


class AnalisesComplementares(unittest.TestCase):
    def test_cortes_escalados_preservam_a_regra(self):
        import cs2_economia as E
        v = pd.Series([999, 1000, 2699, 2700, 3999, 4000])
        self.assertEqual(E.classify(v, 1.0).tolist(),
                         ["eco", "force_buy", "force_buy", "half_buy", "half_buy", "full_buy"])
        self.assertEqual(E.classify(pd.Series([1000]), 1.2).tolist(), ["eco"])   # 1.000 < 1.200

    def test_classificacao_escalada_igual_a_do_projeto_no_fator_1(self):
        import cs2_economia as E
        v = pd.Series(np.linspace(0, 8000, 801))
        self.assertEqual(E.classify(v, 1.0).tolist(), [C.classify_buy(x, 5) for x in v])

    def test_toda_serie_tem_evento(self):
        from cs2_complementos import event_of
        self.assertEqual(event_of("iem-beijing-2026-mouz-vs-tyloo-bo3-x"), "IEM Beijing 2026")
        with self.assertRaises(ValueError):
            event_of("evento-desconhecido-a-vs-b")

    def test_simetria_das_matrizes(self):
        import cs2_economia as E
        rounds = pd.DataFrame([dict(series="s", match_id=1, round_num=n, winner_team=w,
                                    t_buy_team=tb, ct_buy_team=cb, t_equip_total=1, ct_equip_total=1)
                               for n, w, tb, cb in ((2, "T", "eco", "full_buy"),
                                                    (3, "CT", "full_buy", "eco"),
                                                    (4, "CT", "eco", "full_buy"))])
        m = E.confront_matrices(E.side_table(rounds), np.random.default_rng(0))
        self.assertEqual(E.check_symmetry(m), 0)
        t = m.set_index(["side", "buy", "buy_opp"])
        self.assertEqual((t.loc[("T", "eco", "full_buy"), "n"], t.loc[("T", "eco", "full_buy"), "taxa"]), (2, 0.5))
        self.assertTrue(np.isnan(t.loc[("T", "eco", "eco"), "n"]))     # sem rounds = NA, não 0%


class Etapa5(unittest.TestCase):
    def test_amostra_do_benchmark(self):
        import cs2_benchmark as Bm
        man = pd.DataFrame({"demo_file": list("abcdefg"), "bytes": [5, 1, 7, 3, 2, 6, 4],
                            "round_count": [24, 13, 36, 30, 22, 27, 19]})
        s = Bm.pick_sample(man).set_index("perfil")["demo_file"]
        self.assertEqual((s["menor"], s["maior"]), ("b", "c"))
        self.assertIn(s["prorrogacao"], {"c", "d", "f"})          # mais de 24 rounds
        self.assertEqual(Bm.parse_peak("x\nPEAK_MB=12.5\n"), 12.5)

    def test_janela_de_granadas_so_usa_rounds_em_andamento(self):
        import cs2_granadas_janela as G
        rounds = pd.DataFrame([dict(match_id=1, round_num=1, tick_freeze_end=0, tick_round_end=64 * 5),
                               dict(match_id=1, round_num=2, tick_freeze_end=0, tick_round_end=64 * 60)])
        g = pd.DataFrame([dict(match_id=1, round_num=2, tick=t, side="T", grenade_type="SmokeGrenade",
                               tick_freeze_end=0) for t in (64 * 3, 64 * 15)])
        f = G.window_features(g, rounds, 10).set_index("round_num")
        self.assertEqual(list(f.index), [2])                  # round 1 já tinha acabado
        self.assertEqual(f.loc[2, "t_smokes_janela"], 1)      # a fumaça de 15 s fica fora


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

    def test_nenhum_mapa_duplicado(self):
        # Duas demos do mesmo mapa com a mesma sequência de vencedores e o mesmo
        # placar seriam a mesma partida gravada duas vezes (séries duplicadas
        # contaminariam a validação agrupada)
        r = pd.read_sql("SELECT r.match_id, m.map_name, r.round_num, r.winner_team, r.t_score, "
                        "r.ct_score FROM rounds r JOIN matches m ON m.id = r.match_id", self.con)
        r = r.sort_values(["match_id", "round_num"])
        sig = r.groupby("match_id").apply(
            lambda g: (g["map_name"].iloc[0], "".join(g["winner_team"].str[0]),
                       int(g["t_score"].iloc[-1]), int(g["ct_score"].iloc[-1])), include_groups=False)
        self.assertEqual(sig.duplicated().sum(), 0)
        manifest = ROOT / "docs" / "MANIFESTO_COLETA.csv"
        if manifest.exists():
            h = pd.read_csv(manifest)["sha256"].dropna()
            self.assertEqual(h.duplicated().sum(), 0)

    def test_caixa_corrigido_cobre_o_gasto(self):
        e = pd.read_sql("SELECT match_id, round_num, steam_id, money_start, money_spent "
                        "FROM economy WHERE round_num > 0", self.con)
        cru = int((e["money_spent"] > e["money_start"]).sum())
        e = C.fix_overtime_money(e, self.con)
        self.assertGreater(cru, 0)                                    # o defeito existe no banco
        self.assertEqual(int((e["money_spent"] > e["money_start"]).sum()), 0)   # e é corrigido


if __name__ == "__main__":
    unittest.main()
