"""
Testes das regras que já causaram erro silencioso. Não precisam de demos.

    python -m unittest discover tests
"""

import logging
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for folder in ("", "coleta", "analise", "modelagem"):
    sys.path.insert(0, str(ROOT / folder))

import cs2_common as C
import cs2_extractors as X
import cs2_model_data as M
import cs2_pipeline as P
import cs2_preparation as Prep
import cs2_rules as R

logging.disable(logging.CRITICAL)


def kills(*rows):
    return pd.DataFrame([dict(match_id=1, round_num=1, tick=t, attacker_steam_id=a,
                              attacker_team=at, victim_steam_id=v, victim_team=vt,
                              weapon="ak47", assister_steam_id=None)
                         for t, a, at, v, vt in rows])


ROUND = pd.DataFrame([dict(match_id=1, round_num=1, tick_start=0, tick_freeze_end=0,
                           tick_round_end=1000, tick_end=1400, winner_team="T",
                           win_reason_label="bomb_exploded")])


class FakeParser:
    def __init__(self, events, snap=None):
        self.events, self.snap = events, snap

    def parse_event(self, name, player=None):
        return self.events.get(name, [])


class Layout(unittest.TestCase):
    def test_radares_sao_encontrados(self):
        import cs2_eda as E
        self.assertTrue((E.RADAR_DIR / "map-data.json").exists())


class Trades(unittest.TestCase):
    def test_duas_kills_do_mesmo_jogador_nao_sao_trade(self):
        k = C.mark_trades(kills((100, "A", "T", "B", "CT"), (164, "A", "T", "C", "CT")))
        self.assertEqual(k["is_trade_kill"].tolist(), [0, 0])

    def test_trade_marca_vingador_e_vingado(self):
        k = C.mark_trades(kills((100, "A", "T", "B", "CT"), (164, "C", "CT", "A", "T")))
        self.assertEqual(k["is_trade_kill"].tolist(), [0, 1])
        self.assertEqual(k["was_traded"].tolist(), [1, 0])

    def test_fora_da_janela(self):
        k = C.mark_trades(kills((100, "A", "T", "B", "CT"), (421, "C", "CT", "A", "T")))
        self.assertEqual(k["is_trade_kill"].sum(), 0)

    def test_kast_credita_o_vingado(self):
        k = C.mark_trades(kills((100, "A", "T", "B", "CT"), (164, "C", "CT", "A", "T")))
        kast = Prep.feature_kast(k, ROUND).set_index("steam_id")["kast_pct"]
        self.assertEqual(kast["B"], 100)

    def test_kast_nao_credita_quem_nao_foi_vingado(self):
        k = C.mark_trades(kills((50, "X", "T", "A", "CT"), (100, "Y", "T", "B", "CT")))
        kast = Prep.feature_kast(k, ROUND).set_index("steam_id")["kast_pct"]
        self.assertEqual((kast["A"], kast["B"]), (0, 0))


class Features(unittest.TestCase):
    def test_kdr_ignora_suicidio_e_fogo_amigo(self):
        k = kills((1, "A", "T", "B", "CT"), (2, "A", "T", "A", "T"), (3, "A", "T", "D", "T"))
        k = C.mark_trades(k).assign(headshot=0, penetrated=0, noscope=0, thrusmoke=0, distance=1.0)
        kdr = Prep.feature_kdr(k).set_index("steam_id")
        self.assertEqual(kdr.loc["A", "kills"], 1)
        self.assertEqual(kdr.loc["A", "deaths"], 1)
        self.assertTrue(np.isnan(kdr.loc["B", "avg_distance"]))

    def test_morte_apos_o_fim_nao_cria_clutch(self):
        k = kills(*[(i, "x", "CT", f"v{i}", "T") for i in (1, 2, 3)], (1100, "x", "CT", "v4", "T"))
        self.assertEqual(Prep.feature_round_sequences(k, ROUND)["clutch_vs"].iloc[0], 0)

    def test_granada_nao_conta_kill_do_adversario(self):
        g = pd.DataFrame([dict(match_id=1, round_num=1, tick=10, thrower_team="CT",
                               grenade_type="Flashbang")])
        out = Prep.feature_grenade_success(g, kills((20, "A", "T", "B", "CT")))
        self.assertEqual(out["effective"].iloc[0], 0)

    def test_opening_ignora_suicidio(self):
        eco = pd.DataFrame(columns=["match_id", "round_num", "steam_id", "team_label"])
        gr = pd.DataFrame([dict(match_id=1, round_num=1, tick=5, thrower_steam_id="A",
                                thrower_team="T", grenade_type="Inferno")])
        out = M.opening_features(kills((1, "Z", "CT", "Z", "CT"), (9, "B", "CT", "A", "T")),
                                 gr, ROUND, eco)
        self.assertEqual(out["opening_side"].iloc[0], "CT")
        self.assertEqual(out["t_molotovs_pre"].iloc[0], 1)   # Inferno = molotov

    def test_abertura_desempata_pela_ordem_de_gravacao(self):
        eventos = kills((9, "A", "T", "B", "CT"), (9, "C", "CT", "D", "T")).assign(id=[12, 11])
        self.assertEqual(C.first_enemy_kills(eventos, ROUND)["id"].tolist(), [11])

    def test_leitura_nao_cria_banco_ausente(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inexistente.db"
            with self.assertRaises(sqlite3.OperationalError):
                M.load_tables(str(path))
            self.assertFalse(path.exists())

    def test_round_sem_abertura_nao_usa_o_futuro(self):
        eco = pd.DataFrame(columns=["match_id", "round_num", "steam_id", "team_label"])
        gr = pd.DataFrame([dict(match_id=1, round_num=1, tick=900, thrower_steam_id="A",
                                thrower_team="T", grenade_type="SmokeGrenade")])
        sem_kill = kills((1, "Z", "CT", "Z", "CT"))            # só suicídio
        out = M.opening_features(sem_kill, gr, ROUND, eco)
        self.assertEqual(out["opening_t"].iloc[0], 0.5)       # nenhum lado abriu
        self.assertTrue(np.isnan(out["t_smokes_pre"].iloc[0]))  # não conta até o fim do round

    def test_kdr_e_kast_ignoram_exit_kills(self):
        k = C.mark_trades(kills((10, "A", "T", "B", "CT"), (1200, "A", "T", "C", "CT")))
        k = C.live_only(k, ROUND).assign(headshot=0, penetrated=0, noscope=0, thrusmoke=0,
                                         distance=1.0)
        self.assertEqual(Prep.feature_kdr(k).set_index("steam_id").loc["A", "kills"], 1)

    def test_primeiro_round_da_prorrogacao(self):
        self.assertEqual([n for n in range(1, 44) if C.is_overtime_start(n)], [25, 31, 37, 43])

    def test_caixa_da_prorrogacao_vem_do_saldo(self):
        con = sqlite3.connect(":memory:")
        pd.DataFrame([dict(match_id=1, round_num=25, tick_freeze_end=100)]).to_sql("rounds", con, index=False)
        pd.DataFrame([dict(match_id=1, round_num=25, steam_id="1", tick=t, money=m)
                      for t, m in ((88, 12500), (96, 7000), (104, 7000))]
                     ).to_sql("player_ticks", con, index=False)
        e = pd.DataFrame([dict(match_id=1, round_num=25, steam_id="1", money_start=3540,
                               money_spent=5500),
                          dict(match_id=1, round_num=24, steam_id="1", money_start=5000,
                               money_spent=4000)])
        out = C.fix_overtime_money(e, con).set_index("round_num")["money_start"]
        con.close()
        self.assertEqual(out[25], 7000 + 5500)   # saldo no fim do freeze + gasto
        self.assertEqual(out[24], 5000)          # outros rounds não mudam

    def test_soma_de_utilidade_nao_entra_no_modelo(self):
        self.assertFalse({"t_util_pre", "ct_util_pre"} & set(M.IN_ROUND_FEATURES))


class Buy(unittest.TestCase):
    def test_pistol_nunca_e_eco_nem_force(self):
        for n in (1, 13):
            for v in (200, 850, 1200, np.nan):
                self.assertEqual(C.classify_buy(v, n), "pistol")

    def test_limites_fora_do_pistol(self):
        got = [C.classify_buy(v, 2) for v in (0, 999, 1000, 2699, 2700, 3999, 4000)]
        self.assertEqual(got, ["eco", "eco", "force_buy", "force_buy",
                               "half_buy", "half_buy", "full_buy"])
        self.assertEqual(C.classify_buy(np.nan, 2), "unknown")

    def test_prorrogacao_nao_tem_pistol(self):
        self.assertFalse(any(C.is_pistol_round(n) for n in (2, 12, 14, 24, 25, 28, 31, 37)))

    def test_equipe_usa_a_mesma_regra(self):
        e = pd.DataFrame([dict(match_id=1, round_num=n, team_label=s, steam_id=s, equip_value=800,
                               equip_start=200, money_start=800, has_rifle=0, has_awp=0, has_armor=0,
                               has_helmet=0, has_defuser=0) for n in (1, 2) for s in ("T", "CT")])
        out = M.economy_features(e).set_index("round_num")
        self.assertEqual(out["t_buy_team"].to_dict(), {1: "pistol", 2: "eco"})

    def test_compra_da_equipe_usa_a_media_e_nao_a_moda(self):
        # 3 jogadores em half e 2 em full: moda = half_buy, média (4.600) = full_buy
        e = pd.DataFrame([dict(match_id=1, round_num=5, team_label="T", equip_value=v)
                          for v in (3000, 3000, 3000, 7000, 7000)])
        self.assertEqual(C.team_buys(e)["buy_team"].tolist(), ["full_buy"])

    def test_preparacao_corrige_banco_antigo(self):
        e = pd.DataFrame([dict(match_id=1, round_num=1, steam_id="a", equip_value=800, buy_type="eco")])
        self.assertEqual(Prep.clean_economy(e)["buy_type"].tolist(), ["pistol"])

    def test_itens_de_pistol_nao_se_repetem(self):
        base = dict(side="T", map_name="de_nuke", phase="1a_metade", win=1, is_pistol=1,
                    buy_team="pistol", buy_opp="pistol", equip_diff=0, awps=0, score_diff=0,
                    won_prev=np.nan, opening_won=1, smokes_pre=0, flashes_pre=0, molotovs_pre=0,
                    util_pre=0, util_pre_opp=0)
        items = R.side_to_items(pd.Series(base), 5000)
        self.assertEqual([i for i in items if "pistol" in i], ["compra=pistol"])
        self.assertNotIn("is_pistol", M.PRE_ROUND_FEATURES)


class Names(unittest.TestCase):
    def test_apelidos_de_times(self):
        self.assertEqual(C.canonical_team("Team Spirit"), C.canonical_team("Spirit"))
        self.assertEqual(C.canonical_team("BB TEAM"), C.canonical_team("BetBoom Team"))
        self.assertEqual(C.canonical_team("MOUZ"), "MOUZ")
        # um apelido nunca aponta para outro apelido
        self.assertFalse(set(C.TEAM_ALIASES.values()) & set(C.TEAM_ALIASES))

    def test_serie(self):
        self.assertEqual(C.series_key("a-vs-b-m1-nuke.dem"), C.series_key("b-vs-a-m2-dust2.dem"))
        self.assertNotEqual(C.series_key("evento-a-vs-b-X1/a-vs-b-m1-nuke.dem"),
                            C.series_key("evento-a-vs-b-X2/a-vs-b-m1-nuke.dem"))

    def test_demos_homonimas_tem_chaves_diferentes(self):
        self.assertNotEqual(C.demo_key("d/ev-a-vs-b-1/a-vs-b-m1.dem"),
                            C.demo_key("d/ev-a-vs-b-2/a-vs-b-m1.dem"))
        self.assertEqual(C.demo_key("demos/x.dem"), "x.dem")


class Extraction(unittest.TestCase):
    def snap(self, rows):
        out = []
        for tick, played, t_name, ct_name in rows:
            for side, team in (("T", t_name), ("CT", ct_name)):
                out.append(dict(tick=tick, side=side, team_clan_name=team,
                                total_rounds_played=played, team_rounds_total=0))
        return pd.DataFrame(out)

    def test_round_end_sem_vencedor_e_round_rejogado(self):
        ev = {"round_end": pd.DataFrame(dict(tick=[1, 200, 400, 600],
                                             winner=[None, "T", "CT", "T"],
                                             reason=[None, "ct_killed", "t_killed", "ct_killed"])),
              "round_start": pd.DataFrame(dict(tick=[1, 210, 410])),
              "round_officially_ended": pd.DataFrame(dict(tick=[210, 410]))}
        # dois freeze_end com contador 0: o segundo (rejogado) prevalece
        s = self.snap([(100, 0, "A", "B"), (300, 0, "A", "B"), (500, 1, "B", "A")])
        r = X.extract_rounds(FakeParser(ev), s)
        self.assertEqual(r["round_num"].tolist(), [1, 2])
        self.assertEqual(r["winner_team"].tolist(), ["CT", "T"])
        self.assertEqual(r["winner_team_name"].tolist(), ["B", "B"])
        self.assertEqual(r["tick_round_end"].tolist(), [400, 600])

    def test_motivo_numerico_e_textual(self):
        self.assertEqual(X._parse_reason(1), (1, "bomb_exploded"))
        self.assertEqual(X._parse_reason(8), (8, "t_killed"))
        self.assertEqual(X._parse_reason("t_killed"), (8, "t_killed"))
        self.assertEqual(X._parse_reason(None), (None, None))

    def test_erro_do_parser_nao_e_escondido(self):
        class Bad:
            def parse_event(self, *_a, **_k):
                raise RuntimeError("EntityNotFound")
        with self.assertRaises(RuntimeError):
            X._event(Bad(), "round_end")

    def test_duracao_por_entityid(self):
        b = pd.DataFrame(dict(entityid=[1, 2, 1], tick=[10, 20, 500]))
        e = pd.DataFrame(dict(entityid=[2, 1], tick=[120, 210]))
        self.assertEqual(X.pair_durations(b, e)[:2], [200.0, 100.0])
        self.assertTrue(np.isnan(X.pair_durations(b, e)[2]))


class Database(unittest.TestCase):
    def data(self):
        r = ROUND.drop(columns="match_id").assign(
            winner_team_name="A", t_team_name="A", ct_team_name="B",
            win_reason=1, t_score=1, ct_score=0)
        e = pd.DataFrame([dict(steam_id=s, player_name=s, round_num=1, team_label=t)
                          for s, t in (("1", "T"), ("2", "CT"))])
        k = kills((10, "1", "T", "2", "CT")).drop(columns="match_id").assign(
            attacker_name="x", victim_name="y")
        t = pd.DataFrame([dict(steam_id="1", round_num=1, tick=8, alive=True)])
        return dict(header={"map_name": "de_x"}, rounds=r, economy=e, kills=k,
                    grenades=pd.DataFrame(), ticks=t, duration_secs=1.0)

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = Path(self.dir.name) / "t.db"
        self.engine = P.build_engine(f"sqlite:///{self.path.as_posix()}")
        P.init_schema(self.engine)

    def tearDown(self):
        self.engine.dispose()
        self.dir.cleanup()

    def count(self, table):
        with self.engine.connect() as c:
            return c.execute(P.text(f"SELECT COUNT(*) FROM {table}")).scalar()

    def insert(self, **kw):
        return P._insert_demo(self.engine, "x.dem", "x.dem", 8, 1000, **kw)["status"]

    def test_falha_no_meio_nao_deixa_residuo(self):
        real = P._bulk_insert

        def boom(conn, table, *a, **k):
            if table.name == "player_ticks":
                raise RuntimeError("queda")
            return real(conn, table, *a, **k)

        with mock.patch.object(P, "extract_all", return_value=self.data()):
            with mock.patch.object(P, "_bulk_insert", boom):
                self.assertEqual(self.insert(), "error")
            for t in ("matches", "rounds", "kills", "players"):
                self.assertEqual(self.count(t), 0, t)
            self.assertEqual(self.insert(), "ok")
            self.assertEqual(self.insert(), "skipped")
            self.assertEqual(self.insert(force=True), "ok")
        self.assertEqual(self.count("matches"), 1)
        self.assertEqual(self.count("player_ticks"), 1)

    def test_force_com_falha_preserva_dados_antigos(self):
        with mock.patch.object(P, "extract_all", return_value=self.data()):
            self.insert()
        with mock.patch.object(P, "extract_all", side_effect=RuntimeError("ilegível")):
            self.assertEqual(self.insert(force=True), "error")
        self.assertEqual(self.count("matches"), 1)

    def test_banco_antigo_e_recusado(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            path = Path(d) / "old.db"
            con = sqlite3.connect(path)
            con.execute("CREATE TABLE matches (id INTEGER, demo_file TEXT)")
            con.close()
            eng = P.build_engine(f"sqlite:///{path.as_posix()}")
            with self.assertRaises(SystemExit):
                P.init_schema(eng)
            eng.dispose()

    def test_schema_sql_acompanha_o_pipeline(self):
        sql = (Path(P.__file__).parent / "cs2_schema.sql").read_text(encoding="utf-8")
        con = sqlite3.connect(":memory:")
        con.executescript(sql)
        for t in P.ALL_TABLES:
            cols = {r[1] for r in con.execute(f"PRAGMA table_info({t.name})")}
            self.assertEqual(cols, {c.name for c in t.columns}, t.name)
        con.close()


class Sampling(unittest.TestCase):
    def test_todas_as_partidas_e_jogadores_entram(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            path = str(Path(d) / "s.db")
            rows = [(m, str(p), 8 * i + m, 1, 1) for m in range(1, 9)
                    for i in range(500) for p in range(10)]
            con = sqlite3.connect(path)
            pd.DataFrame(rows, columns=["match_id", "steam_id", "tick", "alive", "round_num"]
                         ).to_sql("player_ticks", con, index=False)
            con.close()
            df = C.sample_ticks(path, ["match_id", "steam_id"], n=4000)
            self.assertEqual(df["match_id"].nunique(), 8)
            self.assertEqual(df["steam_id"].nunique(), 10)
            per_match = df.groupby("match_id").size()
            self.assertEqual(per_match.min(), per_match.max())


class Heatmap(unittest.TestCase):
    def test_freeze_time_fica_fora(self):
        con = sqlite3.connect(":memory:")
        pd.DataFrame([(1, 1, 100), (1, 2, 500)], columns=["match_id", "round_num", "tick_freeze_end"]
                     ).to_sql("rounds", con, index=False)
        pd.DataFrame([(1, 1, 99), (1, 1, 100), (1, 2, 400), (1, 2, 501), (1, -1, 900)],
                     columns=["match_id", "round_num", "tick"]).to_sql("player_ticks", con, index=False)
        got = con.execute(f"SELECT tick FROM player_ticks pt WHERE {C.after_freeze('pt')}").fetchall()
        con.close()
        self.assertEqual(got, [(100,), (501,)])


class Rules(unittest.TestCase):
    def test_ruido_puro_raramente_gera_regra_significativa(self):
        rng = np.random.default_rng(0)
        hits = 0
        for _ in range(60):
            tx = [[f"{n}={rng.integers(0, 2)}" for n in "abcdefgh"]
                  + ["resultado=vitoria" if rng.random() < .5 else "resultado=derrota"]
                  for _ in range(600)]
            z = R.mine_rules(tx, "fpgrowth", .02, .55, 1.1, 4, n_boot=0)
            hits += bool(len(z) and (z["p_ajustado"] < .05).any())
        self.assertLessEqual(hits / 60, 0.15)


if __name__ == "__main__":
    unittest.main()
