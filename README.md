# CS2 Demo Study (TCC)

Extração, análise e modelagem de demos profissionais de CS2.

```
demos/*.dem → cs2_pipeline (cs2_extractors) → cs2.db ─┬→ cs2_preparation → tabelas feat_*
                                                      ├→ cs2_eda         → plots/
                                                      └→ cs2_model_data ─┬→ cs2_classification
                                                                         └→ cs2_rules
```

| Pasta | Conteúdo |
|---|---|
| `coleta/` | demos → banco: `cs2_extractors.py`, `cs2_pipeline.py`, `cs2_schema.sql` |
| `analise/` | features derivadas e gráficos: `cs2_preparation.py`, `cs2_eda.py` |
| `modelagem/` | datasets, classificação e regras ([README](modelagem/README.md)) |
| `tests/` | testes automatizados |

`cs2_common.py`, na raiz, reúne as regras usadas por mais de uma pasta (trades, lados,
série, amostragem). Rode todos os comandos a partir da raiz do projeto.

## Instalação

Use **Python 3.12** (as versões fixadas não têm pacote para o 3.15).

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

O demoparser2 precisa ser 0.42.2: a 0.41.3 não lê parte das demos da BLAST Rivals 2026.

## Execução

```bash
python coleta/cs2_pipeline.py demos/ --db sqlite:///cs2.db    # --skip-ticks: rápido, sem heatmaps
python analise/cs2_preparation.py cs2.db
python analise/cs2_eda.py cs2.db --output plots
```

Cada confronto deve ficar em uma pasta com `-vs-` no nome; a pasta identifica a
série e distingue demos homônimas. Cada demo é gravada em uma única transação.
Bancos de formato antigo são recusados: renomeie e gere outro.

## Convenções do banco

- `rounds.round_num`: contador oficial da demo (`total_rounds_played` + 1).
- `tick_round_end`: decisão do round; `tick_end`: fim oficial (inclui exit kills).
- `t_score`/`ct_score`: placar da equipe que jogou naquele lado, após o round.
- `economy.money_start`: caixa no início; `equip_start`: equipamento trazido do round anterior.
- `grenades.det_*`: ponto de detonação. Molotov e incendiária aparecem como `Inferno`.
- `round_num = -1`: fora de round válido (warmup, faca, trecho reiniciado).
- Nomes de times ficam como na demo; a análise os unifica por `TEAM_ALIASES`
  (`cs2_common.py`). Ao incluir torneios novos, confira se há variações.
- `economy.buy_type`: `pistol` (rounds 1 e 13), `eco`, `force_buy`, `half_buy`, `full_buy`.
- Heatmaps e `feat_zones` não incluem o freeze time.
- `t_killed` = os T foram eliminados (vitória CT).

`coleta/cs2_schema.sql` é só referência: quem cria as tabelas é o `coleta/cs2_pipeline.py`.

## Testes

```bash
python -m unittest discover tests
```
