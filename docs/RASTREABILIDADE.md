# Rastreabilidade: monografia → script → arquivo

Cada tabela e figura de resultados da monografia, o comando que a gera e o arquivo de onde os números saem. Todos os comandos rodam a partir da raiz do repositório, na ordem abaixo, sobre o banco `cs2.db` produzido pela coleta. Os números da monografia correspondem ao código do commit em que este arquivo foi atualizado pela última vez.

## Ordem de execução

```bash
python coleta/cs2_pipeline.py demos/ --db sqlite:///cs2.db            # 1. coleta (demos → banco)
python coleta/cs2_manifest.py --db cs2.db --demos demos                # 2. manifesto (docs/MANIFESTO_COLETA.csv)
python analise/cs2_preparation.py cs2.db                               # 3. limpeza e tabelas feat_*
python analise/cs2_eda.py cs2.db --output plots                        # 4. análise exploratória
python modelagem/cs2_model_data.py cs2.db --output datasets            # 5. datasets de modelagem
python modelagem/cs2_classification.py --csv datasets/model_rounds.csv --output results/classificacao
python modelagem/cs2_robustness.py --csv datasets/model_rounds.csv --output results/robustez
python modelagem/cs2_complementos.py --csv datasets/model_rounds.csv --output results/complementos
python analise/cs2_economia.py --db cs2.db --csv datasets/model_rounds.csv --output results/economia
python modelagem/cs2_granadas_janela.py --db cs2.db --csv datasets/model_rounds.csv
python coleta/cs2_benchmark.py --workdir <pasta temporária>   # opcional, reprocessa 4 demos
python analise/cs2_posicionamento.py --db cs2.db              # opcional, figuras fora do texto
python modelagem/cs2_rules.py --csv datasets/model_rounds.csv --lado T  --output results/regras_T
python modelagem/cs2_rules.py --csv datasets/model_rounds.csv --lado CT --output results/regras_CT
python -m unittest discover tests                                       # 50 testes
```

Ambiente: Python 3.12, versões fixadas em `requirements.txt`. Sementes: 42 em todas as partições, modelos e *bootstraps*.

## Capítulo 4 (Materiais e Métodos)

| Elemento | Origem |
|---|---|
| Figuras da metodologia, do pipeline, do esquema e da validação | TikZ em `Monografia/figuras/fontes/*.tex` (desenhos, sem dados) |
| Tabela de classificação econômica | `cs2_common.py` (`BUY_THRESHOLDS`, `PISTOL_ROUNDS`, `team_buys`) |

## Capítulo 5 (Resultados)

| Elemento | Script | Arquivo |
|---|---|---|
| Distribuição dos mapas e rounds; registros por tabela | consulta direta ao `cs2.db` | — |
| Desempenho da extração (`tab:desempenho`) | `coleta/cs2_benchmark.py` | `results/benchmark/benchmark_resumo.csv`, `ambiente.csv` |
| Verificações de integridade (`tab:integridade`) | `tests/test_validacao.py` (classe `BancoReal`); números em `docs/AUDITORIA_TCC.md`, Seção 5 | — |
| Registros por tabela de *features* | `analise/cs2_preparation.py` | tabelas `feat_*` do `cs2.db` |
| Histogramas (`fig:histogramas`) | `analise/cs2_eda.py` | `plots/01_histogramas.png` |
| Taxa de vitória por compra (`tab:compra`) | `analise/cs2_economia.py`, sensibilidade com fator 1,0 | `results/economia/sensibilidade_taxas.csv` |
| Matrizes de confronto (`fig:matrizes`) | `analise/cs2_economia.py` | `results/economia/matrizes_confronto.csv`, `fig_matrizes_confronto.png` |
| Sensibilidade dos cortes; comprado × trazido | `analise/cs2_economia.py` | `sensibilidade_resumo.csv`, `comprado_vs_trazido.csv` |
| Correlações (`fig:correlacao`) | `analise/cs2_eda.py` | `plots/03_correlacao.png` |
| Primeira eliminação e motivos de vitória (`fig:winrates`) | `analise/cs2_eda.py` | `plots/08_win_rates.png` |
| Granadas (`fig:granadas`) | `analise/cs2_eda.py` | `plots/05_granadas.png` |
| Mapas de calor (`fig:heatmaps`) | `analise/cs2_eda.py` (`plot_team_map_heatmaps`) | `plots/teams/FURIA/de_mirage.png`, `plots/teams/Vitality/de_mirage.png` |
| Métricas dos classificadores (`tab:metricas`) | `modelagem/cs2_classification.py` | `results/classificacao/metricas_resumo.csv` |
| Importância por permutação (`fig:importancia`) | `modelagem/cs2_classification.py` | `fig_importancia_logistica_pre.png`, `..._full.png`, `importancia_permutacao.csv` |
| Comparações entre modelos (texto) | `modelagem/cs2_robustness.py` | `results/robustez/comparacoes_ic.csv`, `comparacoes_ic_ajustados.csv` |
| Hiperparâmetros ajustados (`tab:ajuste`) | `modelagem/cs2_robustness.py` | `results/robustez/ajuste_hiperparametros.csv` |
| ROC e calibração (`fig:roc`) | `modelagem/cs2_robustness.py` | `fig_roc_calibracao.png`, `desempenho_agrupado.csv`, `matriz_confusao.csv` |
| Desempenho por classe e limiar (texto) | `modelagem/cs2_complementos.py` | `results/complementos/desempenho_por_classe.csv`, `desempenho_por_limiar.csv` |
| Ablação (`tab:ablacao`) | `modelagem/cs2_robustness.py` | `results/robustez/ablacao.csv` |
| Granadas em janelas fixas (texto) | `modelagem/cs2_granadas_janela.py` | `results/granadas_janela/granadas_janela.csv` |
| Importância por grupo (`tab:grupos`) | `modelagem/cs2_robustness.py` | `results/robustez/permutacao_grupos.csv` |
| Pistol × demais rounds; por equipe (texto) | `modelagem/cs2_robustness.py` | `por_tipo_round.csv`, `por_equipe.csv` |
| Por campeonato (`tab:eventos`) | `modelagem/cs2_complementos.py` | `results/complementos/validacao_por_evento.csv` |
| Modelo de três variáveis (`tab:tres`, `tab:cenarios`) | `modelagem/cs2_complementos.py` | `modelo_tres_variaveis_coef.csv`, `modelo_tres_variaveis_cenarios.csv` |
| Regras selecionadas (`tab:regras`) e figura (`fig:regras`) | `modelagem/cs2_rules.py --lado T` / `--lado CT` | `results/regras_T/`, `results/regras_CT/` (`regras_*.csv`, `fig_regras_top.png`) |

## Apêndices

| Elemento | Origem |
|---|---|
| Partidas coletadas | `docs/MANIFESTO_COLETA.csv` (gerado por `coleta/cs2_manifest.py`) |
| Hiperparâmetros | `modelagem/cs2_classification.py` (`make_models`) e `modelagem/cs2_robustness.py` (`GRIDS`) |
| Dez regras de maior *lift* por lado | `results/regras_T/` e `results/regras_CT/` |
| Chaves e restrições do banco | `coleta/cs2_pipeline.py` (esquema SQLAlchemy) e `coleta/cs2_schema.sql` |
| Dicionário temporal | `modelagem/cs2_model_data.py` (`PRE_ROUND_FEATURES`, `IN_ROUND_FEATURES`, `opening_features`) |

As demos não são distribuídas com o repositório. O manifesto traz o SHA-256 de cada arquivo para conferir se uma demo obtida novamente é idêntica à usada; datas e endereços das séries no HLTV.org não estão no banco e não foram preenchidos.
