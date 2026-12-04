# Auditoria técnica do TCC — resposta ao relatório `REVISAO_TCC_CODEX.md`

**Data:** 03/12/2026
**Estado auditado:** código em `main` @ `57f8248` (árvore limpa, igual a `origin/main`); banco `cs2.db` (6,7 GB, aberto **somente leitura**); `datasets/` e `results/` gerados por esse commit; monografia em `../Monografia` (fora do Git, compilada localmente com MiKTeX: 67 páginas, sem erros).
**Escopo desta etapa:** diagnóstico. Nenhum experimento novo, nenhuma alteração de código, banco, demos, resultados ou texto. Este arquivo é o único criado.

---

## 0. Como ler este documento

Cada achado recebe uma das classes abaixo. A distinção importa porque o relatório de origem foi feito **só sobre o PDF** e tratou várias suspeitas como hipóteses.

| Classe | Significado |
|---|---|
| **COMPROVADO** | Defeito verificado no código ou nos dados, com o comando que o mostra. |
| **RISCO** | Escolha metodológica defensável, mas que limita a conclusão e deve ser declarada ou mitigada. |
| **JÁ ATENDIDO** | O código ou o texto atual já faz o que a revisão pede. |
| **MELHORIA** | Acréscimo opcional que fortalece o trabalho sem corrigir erro. |
| **NÃO APLICÁVEL** | A recomendação parte de uma premissa que não vale para este projeto. |
| **BLOQUEADO / AGUARDA AUTOR** | Depende de dados, acesso ou decisão que não estão no repositório. |

Rótulos de esforço: **P** (até 2 h), **M** (meio dia a 1 dia), **G** (vários dias). Reprocessar as demos (≈ 130 arquivos, ≈ 40 GB) é tratado como custo à parte.

Todas as verificações desta etapa foram feitas com `sqlite3.connect("file:cs2.db?mode=ro", uri=True)` e com os CSV de `datasets/` e `results/`. Os comandos estão resumidos na Seção 5.

---

## 1. Resumo executivo

**Os números centrais da monografia se sustentam.** Não foi encontrado vazamento de dados nem erro que altere as Tabelas 7 a 9, a taxa da primeira eliminação (73,1%) ou as taxas por compra (5,1 / 20,7 / 44,6 / 58,4%).

**Integridade do banco: aprovada nas checagens automáticas.** `PRAGMA quick_check` = ok; 0 violações de chave estrangeira; 0 registros órfãos; 0 kills duplicadas; exatamente 10 registros de economia por round (5 por lado) em todos os 2.754 rounds; 10 jogadores por mapa nos 130 mapas; rounds numerados de 1 sem lacunas; ticks em ordem; todos os 130 placares finais são válidos para MR12 com prorrogação MR3 (115 × 13, 13 × 16, 2 × 19).

**Problemas comprovados novos (não citados na revisão):**

1. **`economy.money_start` está errado no primeiro round de cada prorrogação.** Nos rounds 25 e 31, `start_balance` traz o saldo de **antes** da recarga de dinheiro. São 127 linhas (0,46%) em que o gasto supera o caixa inicial. **Não afeta os modelos** (`dinheiro_total` não está entre as variáveis), mas afeta a estatística descritiva de dinheiro e `feat_economy_adv.total_money_*`.
2. **KDR e KAST contam 168 kills feitas depois da decisão do round** (exit kills), pois `feature_kdr` e `feature_kast` não aplicam `live_only`. As features de modelagem e a EDA de vitória aplicam. Afeta só as tabelas `feat_kdr`/`feat_kast`, que não entram nos modelos.
3. **Três rounds sem primeira eliminação** (todos vitória TR por explosão da bomba) têm as granadas contadas **até o fim do round** e `opening_t` imputado pela mediana (0 = "CT fez a abertura"). É informação posterior ao corte e uma imputação semanticamente errada, em 3 de 2.754 rounds (0,1%). Impacto numérico desprezível, mas precisa ser corrigido ou declarado.
4. **`grenades.players_flashed` está vazio nas 59.545 linhas.** O texto já foi corrigido para dizer isso; a coluna segue no esquema.

**Problemas de texto comprovados ainda presentes** (a revisão está certa): "equivalente ou superior" no resumo e no cap. 6; "qualquer *lift* um pouco acima de 1"; Brier descrito como medida de calibração; pistol "apenas com pistolas"; vitória CT "ao eliminar todos" sem a ressalva da bomba plantada; frase sobre XGBoost de profundidade 1 "coerente com o modelo linear"; ausência da versão do Python; Awpy descrita como incompatível com CS2 sem verificação.

**O que mais fortalece o trabalho com os dados que já existem**, por ordem de custo-benefício: matrizes de confronto econômico (P1-02), sensibilidade dos cortes (P1-01), coeficientes do modelo de três variáveis (P1-06), métricas por classe (P1-07), validação por campeonato *leave-one-tournament-out* (P2-02, parte executável) e a subseção de integridade com as checagens acima (P0-01).

**O que não dá para fazer sem dados externos:** confirmação do modelo de três variáveis em base independente (as demos do TCC 1 não estão no computador) e validação cronológica (as datas das partidas não estão no banco nem nos nomes dos arquivos).

---

## 2. Quadro geral das 19 tarefas

| ID | Tema | Classe predominante | Esforço | Reprocessa demos? | Decisão do autor? |
|---|---|---|---|---|---|
| P0-01 | Integridade da extração | Parte JÁ ATENDIDO; 3 defeitos COMPROVADOS de baixo impacto; validação externa BLOQUEADA | M | Só para corrigir `money_start` (opcional; há alternativa sem demos) | Não |
| P0-02 | Vazamento e temporalidade | Sem vazamento; 1 defeito COMPROVADO (3 rounds); RISCO de nomenclatura | P–M | Não | Não |
| P0-03 | Título, objetivos e escopo | RISCO (desalinhamento real) | P | Não | **Sim** (título e objetivos) |
| P0-04 | Equivalência e granadas | COMPROVADO no texto | P | Não | Não |
| P0-05 | Pendências e referências | Parte COMPROVADO; parte AGUARDA AUTOR | P | Não | **Sim** (banca, personas) |
| P1-01 | Classificação econômica | JÁ ATENDIDO (definição única); sensibilidade é MELHORIA | M | Não | Não |
| P1-02 | Matrizes de confronto | MELHORIA de alto valor | P | Não | Não |
| P1-03 | Inferência das regras | Implementação correta; RISCO de interpretação; 1 frase COMPROVADA errada | P | Não | Não |
| P1-04 | Personas | RISCO; parte já declarada | P | Não | **Sim** (artefatos originais) |
| P1-05 | Trabalhos relacionados | RISCO alto (revisão desatualizada) | M | Não | Não |
| P1-06 | Coeficientes da logística | MELHORIA | P | Não | Não |
| P1-07 | Desempenho por classe | Parte JÁ ATENDIDO; MELHORIA | P | Não | Não |
| P1-08 | Métricas derivadas | 1 defeito COMPROVADO (exit kills); demais MELHORIA de texto | P–M | Não | Não |
| P2-01 | Confirmação externa | BLOQUEADO (sem demos independentes) | G | **Sim** (nova coleta) | **Sim** |
| P2-02 | Validação temporal/campeonato | LOTO executável; cronológica BLOQUEADA | P (LOTO) | Não | Datas: sim |
| P2-03 | Desempenho computacional | MELHORIA executável | M | Reprocessa amostra em banco temporário | Não |
| P2-04 | Documentação do esquema | MELHORIA | P | Não | Não |
| P2-05 | Reprodutibilidade | Parte JÁ ATENDIDO; manifesto faltando | P–M | Não (hashes exigem só ler arquivos) | Não |
| P2-06 | Posicionamento/granadas no tempo | MELHORIA opcional; janela por lançamento exige reprocessar | M–G | Parcial | Escopo: sim |

---

## 3. Diagnóstico por tarefa

### P0-01 — Integridade semântica da extração

**Diagnóstico.** A integridade estrutural está comprovada; a semântica está parcialmente coberta por testes; a conferência contra fonte externa não foi feita. Três defeitos reais foram encontrados, todos de impacto baixo e nenhum nas variáveis dos modelos.

**Evidências.**
- Estrutura: `quick_check` ok; `foreign_key_check` vazio; 0 órfãos em `rounds`, `kills`, `grenades`, `economy`, `match_players`; 0 kills duplicadas por `(match_id, tick, victim)`; 0 kills de round válido sem `round_id`.
- Completude: 10 linhas de `economy` em cada um dos 2.754 rounds (5 por lado, sem exceção); 10 jogadores em cada `match_players`.
- Coerência de rounds: começam em 1, sem lacunas; `tick_start ≤ tick_freeze_end < tick_round_end ≤ tick_end` em todos; placar final do vencedor em {13, 16, 19}, o que bate com MR12 + prorrogação MR3; 94 rounds de prorrogação em 15 mapas.
- Exclusões: 335 kills e 54 granadas com `round_num = -1` (aquecimento, round de faca, reinícios). As 8 kills de faca em rounds válidos foram mantidas, como deve ser.
- Testes existentes que já cobrem casos-limite (`tests/test_pipeline.py`, 32 testes passando): round rejogado prevalece sobre o anterior; `round_end` sem vencedor ignorado; motivo numérico e textual; erro do parser não é escondido; inserção atômica (falha no meio não deixa resíduo); `--force` com falha preserva dados antigos; **idempotência** (`insert` → `ok`, segundo `insert` → `skipped`); banco de formato antigo recusado; esquema SQL igual ao do pipeline.
- Chaves estrangeiras: o pipeline liga `PRAGMA foreign_keys=ON` em toda conexão (`coleta/cs2_pipeline.py`, `build_engine`).
- **COMPROVADO — caixa inicial na prorrogação.** Nos rounds 25 e 31, a média de `money_start` é 4.437 e 5.950, contra 12.167 no round 28. Há 127 linhas em que `money_spent > money_start`, **todas** nos rounds 25 (113) e 31 (14). `extract_economy` lê `start_balance` no fim do freeze time, e o jogo aplica a recarga da prorrogação depois desse valor ser fixado.
- **COMPROVADO — `players_flashed`:** `count(players_flashed) = 0` em 59.545 granadas. O evento `player_blind` não aparece nas demos testadas.

**Arquivos/funções.** `coleta/cs2_extractors.py` (`freeze_snapshot`, `extract_rounds`, `extract_economy`, `extract_kills`, `extract_grenades`); `coleta/cs2_pipeline.py` (`build_engine`, `_insert_demo`); `tests/test_pipeline.py`.

**Impacto científico.** Baixo nos resultados, alto na defesa: hoje a monografia mostra contagens, e a banca pode perguntar como se sabe que os dados estão certos. As checagens acima respondem a isso com números.

**Complexidade.** M. Checagens automáticas: P. Conferência manual em replay: depende do autor.

**Dependências.** Para a parte externa: placares do HLTV ou abrir as demos no jogo.

**Reprocessamento.** Não necessário para documentar. Para corrigir `money_start`: (a) sem demos — recalcular nos rounds afetados como `money` do primeiro snapshot de `player_ticks` após o freeze + `money_spent`, que vale para qualquer round; ou (b) reextrair só a economia em banco de teste, mudando `extract_economy` para `start_balance := balance_no_freeze_end + cash_spent_this_round`.

**Proposta.**
1. Transformar as checagens desta seção em `tests/test_integridade_banco.py`, que roda sobre um banco real quando existir (`skip` se não houver).
2. Adicionar o teste de regressão "caixa inicial ≥ gasto" e corrigir `money_start` pela via (a), registrando as 127 linhas alteradas.
3. Conferência externa por amostra: placar final dos 130 mapas contra o HLTV (o autor exporta ou digita os placares; nada de inferir). Para 5 mapas escolhidos (com prorrogação, reinício e troca de lado), conferir no replay a primeira eliminação de 3 rounds cada.
4. Remover `players_flashed` do esquema ou documentá-la como não preenchida.
5. Criar a subseção "Validação e integridade dos dados extraídos" no cap. 5, com a tabela de checagens (verificação, denominador, resultado).

---

### P0-02 — Vazamento de dados e alinhamento temporal

**Diagnóstico.** **Não há vazamento entre treino e teste.** O pré-processamento é ajustado dentro de cada partição, inclusive na validação aninhada. O único problema temporal comprovado atinge 3 rounds. A crítica de nomenclatura ("cenário completo") procede.

**Evidências.**
- Pré-processamento dentro do fold: `make_pipeline` (`modelagem/cs2_classification.py`) monta `SimpleImputer` → `StandardScaler` / `OneHotEncoder(handle_unknown="ignore")` → modelo num único `Pipeline`, ajustado com `pipe.fit(X.iloc[tr], …)` em cada partição. Em `cs2_robustness.nested_cv`, `GridSearchCV` recebe o mesmo `Pipeline` e `StratifiedGroupKFold(4)` interno com `groups=series` só das séries de treino. Não há seleção de variáveis ajustada aos dados.
- Separação por série: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` com `groups = df["series"]`. Por construção, nenhuma série aparece em treino e teste. Não há teste automatizado afirmando isso. Confrontos repetidos são séries distintas (MOUZ × Spirit 3×, MOUZ × Vitality 3×, e outros 4 pares 2×), então as **mesmas equipes** podem estar em treino e teste. A avaliação por equipe (`por_equipe.csv`) mostra que isso não infla o resultado (diferença ≤ 0,012).
- Placar: `team_context` (`modelagem/cs2_model_data.py`) soma vitórias **antes** de processar o round corrente; `t_won_prev` é `NaN` nos 130 primeiros rounds (correto).
- Economia: lida no fim do freeze time (`freeze_snapshot`).
- Abertura: `opening_features` usa só kills em adversários (`is_enemy_kill`), até `tick_round_end` (`live_only`). Suicídio, fogo amigo, queda e C4 não contam (testado).
- Granadas: contam pela **detonação** (`*_detonate`, `inferno_startburn`), com `tick ≤ opening_tick` e `tick ≥ tick_freeze_end`. O tick de lançamento não é extraído.
- **COMPROVADO — rounds sem abertura:** 3 rounds (todos `bomb_exploded`) usam `limit = tick_round_end`, então as granadas vão até o fim do round (média de 17,3 do TR, contra 6,2 nos demais). `opening_t` e `time_to_opening_s` ficam `NaN` e são imputados pela mediana do treino (`opening_t` → 0, que significa "CT fez a abertura").
- Empates: em 9 rounds, duas ou mais kills ocorrem no mesmo tick da primeira. O desempate usa a ordem de `sort_values("tick")`, que não é determinística entre lados.

**Arquivos/funções.** `cs2_classification.py` (`make_pipeline`, `evaluate`); `cs2_robustness.py` (`oof`, `nested_cv`, `group_permutation`); `cs2_model_data.py` (`team_context`, `opening_features`); `cs2_common.py` (`live_only`, `is_enemy_kill`).

**Impacto científico.** Alto no argumento (é a pergunta 7 da banca), quase nulo nos números.

**Complexidade.** P (testes e dicionário); P (correção dos 3 rounds).

**Dependências.** Nenhuma.

**Reprocessamento.** Não. Basta regenerar `datasets/` e as métricas a partir do banco.

**Proposta.**
1. Teste `test_folds_nao_compartilham_series` e teste `test_preprocessamento_dentro_do_pipeline` (verifica que `X_test` não participa do `fit`).
2. Rounds sem abertura: criar a categoria explícita `opening_side = "nenhuma"` (indicador próprio em vez de imputar 0) e cortar as granadas no mesmo instante de referência dos demais (por exemplo, a mediana de `time_to_opening_s`, ou simplesmente zero granadas "antes da abertura"). Documentar a população elegível do cenário: rounds com pelo menos uma eliminação em adversário (2.751 de 2.754).
3. Desempate determinístico (por `tick`, depois `attacker_team`, depois `victim_steam_id`), documentando os 9 casos.
4. Renomear "cenário completo" para **"cenário pós-primeira eliminação"** no texto, nas tabelas e no código (`full` → manter a chave, mudar rótulos). Deixar explícito que "pré-round + granadas" já usa informação da abertura.
5. Acrescentar ao Apêndice B um **dicionário temporal**: variável, origem, instante máximo de informação, cenário.

---

### P0-03 — Título, pergunta, objetivos e escopo

**Diagnóstico.** RISCO real. Os resultados quantificam associações entre economia, primeira eliminação e vitória. "Padrões estratégicos" sugere execuções, rotações e estratégias por equipe, que o trabalho não mede. O texto atual já reconhece que o objetivo 4 foi atendido parcialmente e que clustering, sequências e redes ficaram de fora.

**Evidências.** `Monografia/main.tex` (`\titulo{…IDENTIFICAÇÃO DE PADRÕES ESTRATÉGICOS}`); `sections/01-introducao.tex` (objetivo geral "padrões estratégicos e indicadores de desempenho"); `sections/06-consideracoes-finais.tex` (síntese dos objetivos).

**Arquivos.** `main.tex`, `01-introducao.tex`, `06-consideracoes-finais.tex`, `pretextuais/resumo.tex`, `pretextuais/abstract.tex`.

**Impacto científico.** Alto na avaliação: um título que promete mais do que o trabalho entrega é a crítica mais fácil de a banca fazer.

**Complexidade.** P (texto). **Dependências:** aprovação do autor e do orientador; conferir se a UEA exige o título registrado na proposta. **Reprocessamento:** não.

**Proposta.** Levar ao orientador as duas opções de título da revisão, preferindo "…: Identificação de Fatores Associados à Vitória em Rounds Profissionais", que descreve exatamente o que foi feito. Se o título não puder mudar, manter e acrescentar na introdução um parágrafo que defina "padrão estratégico" operacionalmente (combinações de condições econômicas e táticas associadas ao resultado), e ajustar o objetivo 3 para incluir "avaliar a integridade dos dados", que P0-01 passará a sustentar.

---

### P0-04 — Equivalência e granadas

**Diagnóstico.** COMPROVADO. O texto afirma equivalência sem teste de equivalência.

**Evidências.** `pretextuais/resumo.tex:24` ("teve desempenho equivalente ou superior"); `sections/06-consideracoes-finais.tex:55` ("tem desempenho equivalente ou superior"); `abstract.tex` ("on par with or better than"); `05-resultados.tex:390` (XGBoost com profundidade 1 "coerente com o bom desempenho do modelo linear"). Os dados não autorizam "equivalente". Com hiperparâmetros ajustados, no pré-round as médias entre partições são 0,716 (logística) e 0,717 (XGBoost); nas previsões reunidas, a diferença logística − XGBoost é 0,003 (IC −0,003 a 0,009). Ou seja, não se detecta diferença, mas também não há margem de equivalência definida de antemão. Sobre as granadas, o texto já diz "não melhora a predição", mas sem o condicionamento "dada a representação adotada".

**Arquivos.** Os quatro acima e `05-resultados.tex` (seções de comparação e análises complementares).

**Impacto científico.** Médio. É precisão de linguagem estatística, e a banca costuma cobrar.

**Complexidade.** P. **Dependências:** nenhuma. **Reprocessamento:** não.

**Proposta.** Usar as substituições da revisão ("desempenho competitivo… sem evidência consistente de ganhos"; granadas "não apresentaram ganho preditivo estatisticamente detectável, na representação adotada e condicionadas às demais variáveis"). Na frase do XGBoost: "árvores de profundidade 1 produzem um modelo aditivo, sem interações entre variáveis, o que é compatível com o bom desempenho de um modelo também aditivo como a regressão logística", sem afirmar linearidade. Não criar margem de equivalência agora: escolhida depois de ver os resultados, ela seria exatamente o vício que a revisão aponta.

---

### P0-05 — Pendências formais e referências

**Diagnóstico.** Parte COMPROVADA, parte AGUARDA AUTOR.

**Evidências.**
- `\pendente` restantes: `pretextuais/folha-aprovacao.tex:29-30` (banca), `sections/04-materiais-metodos.tex` (fonte dos preços), `sections/apendices.tex:64` (personas, mapas de empatia).
- Compilação local: sem citações indefinidas nem referências cruzadas quebradas. Restam 1 *overfull* de 3,3 pt (figura dos mapas de calor) e o aviso `page.1` duplicado.
- O README da monografia ainda é o do template.

**Impacto.** Alto: a monografia não pode ir para a banca com marcadores em vermelho.

**Complexidade.** P. **Dependências:** nomes da banca, material das personas e manual da UEA (autor).

**Proposta.** Preços: citar os valores da versão do jogo usada, extraídos dos arquivos de jogo (`items_game.txt`, distribuído com o CS2) ou da página oficial de atualizações da Valve, e explicitar que os **cortes** (1.000 / 2.700 / 4.000) são operacionalização do autor (ver P1-01). Personas: ver P1-04. Banca e data: só com o autor. Reescrever o README da monografia.

---

### P1-01 — Classificação econômica e sensibilidade

**Diagnóstico.** A unificação pedida já está feita. A sensibilidade aos cortes não foi testada (MELHORIA). Há dados para separar "equipamento disponível" de "compra no round", o que a revisão supôs não existir.

**Evidências.**
- Definição única: `cs2_common.classify_buy(equip_value, round_num)`, `buy_types` e `team_buys` (média por jogador da equipe). Usada pela extração, pela preparação, pela EDA (`plot_distributions`, `plot_win_rates`), pelos modelos (`economy_features`) e pelas regras. Testes: `test_pistol_nunca_e_eco_nem_force`, `test_limites_fora_do_pistol`, `test_prorrogacao_nao_tem_pistol`, `test_compra_da_equipe_usa_a_media_e_nao_a_moda`.
- Prorrogação: rounds 25+ não são pistol (testado). A média de `equip_value` no round 25 é 5.670, compatível com compra completa após a recarga.
- Unknown: nenhuma equipe-round cai em `unknown` (nenhum valor negativo).
- Dados de compra: `economy.money_spent` (0 nulos), `equip_start` (equipamento trazido do round anterior) e `equip_value` existem para todas as 27.540 linhas. `money_start` está errado em 127 linhas (P0-01).

**Arquivos.** `cs2_common.py`; `modelagem/cs2_model_data.py`; `modelagem/cs2_rules.py`; `analise/cs2_eda.py`.

**Impacto científico.** Médio a alto: é a pergunta 4 da banca, e os cortes são da comunidade, sem documento oficial.

**Complexidade.** M. **Dependências:** nenhuma. **Reprocessamento:** não.

**Proposta.**
1. Script `analise/cs2_sensibilidade_economica.py` com as **variantes fixadas antes de rodar**: cortes × {0,8; 0,9; 1,0; 1,1; 1,2}, mantendo pistol e unknown. Saídas: reclassificações por variante, taxas de vitória por categoria e lado com IC por série, e se a ordem eco < force < half < full se mantém em todas.
2. Indicador de "capacidade material" contra "decisão de compra": por equipe-round, `gasto_medio = mean(money_spent)` e `trazido_medio = mean(equip_start)`. Mostrar, por exemplo, quantos *full buys* vêm de armas preservadas (gasto baixo, equipamento alto).
3. Adotar no texto a redação da revisão ("classificação operacional… aproximação da capacidade material").
4. Cortes por lado (CT tem armas mais caras): só como análise secundária e com justificativa por preço, não escolhida pelo resultado.

---

### P1-02 — Matrizes de confronto econômico

**Diagnóstico.** MELHORIA de alto valor e baixo custo. Os dados já estão em `datasets/model_sides.csv` (`buy_team` × `buy_opp` × `side` × `win`). A EDA preliminar desta auditoria mostrou, por exemplo, *full* contra *eco* com 94,8% e *full* contra *full* com 50,0% fora dos pistols, o que deixa claro por que a taxa agregada do *full* (58,4%) mistura situações diferentes.

**Evidências.** Fora dos pistols: *eco* só enfrenta *full* (271) ou *half* (23); nunca *eco* × *eco* nem *eco* × *force* nesta base. Essas células precisam aparecer como NA, não como 0%.

**Arquivos.** Novo `analise/cs2_matrizes_economicas.py`; reusa `team_buys` e `model_sides.csv`.

**Impacto científico.** Alto para a interpretação da Tabela de compra e para as personas do eixo "decidir".

**Complexidade.** P. **Dependências:** nenhuma. **Reprocessamento:** não.

**Proposta.** Matrizes 4×4 separadas para TR e CT (linhas = compra própria, colunas = compra do adversário), com vitórias/total, taxa e IC por *bootstrap* de séries quando n ≥ 30. Células com n < 30 sinalizadas, células vazias = NA. Pistol fica fora da matriz e é reconciliado numa nota (520 equipes-round). Verificar a simetria: célula (TR: a × b) + célula (CT: b × a) = mesmos rounds. Saída em CSV e uma figura de heatmap anotado.

---

### P1-03 — Inferência das regras de associação

**Diagnóstico.** A implementação está correta e já faz mais do que a revisão supõe. O RISCO é de interpretação. Uma frase do texto é COMPROVADAMENTE errada.

**Evidências.**
- Família do BH (`modelagem/cs2_rules._fisher_bh`): todo antecedente frequente (exceto "só lado") × cada resultado, **antes** dos filtros de confiança, *lift* e poda. O filtro de suporte usa só o antecedente, que não depende do resultado. O consequente é fixado no resultado por desenho, e isso é documentado.
- Fisher unilateral: `hypergeom.sf(k-1, N, K, n)` = P(X ≥ k), correto.
- *Bootstrap* (`_cluster_ci`): pesos multinomiais por série (equivale a sortear séries com reposição, preservando a multiplicidade), 1.000 reamostragens, semente 42, `nanpercentile` para *lift* indefinido.
- Poda (`_prune_redundant`): melhoria mínima de 2 p.p. sobre qualquer subconjunto do antecedente, com o mesmo consequente.
- Teste de ruído (`Rules.test_ruido_puro_raramente_gera_regra_significativa`): em dados aleatórios, ≤ 15% das execuções produzem regra significativa.
- Texto errado: `05-resultados.tex`, "qualquer *lift* um pouco acima de 1 é suficiente para rejeitar a hipótese de independência".
- Dependência: Fisher supõe cestas independentes, o que não vale dentro de uma série nem entre as cestas TR e CT do mesmo round. O código já documenta isso, e a coluna `robusta` exige também o IC por série acima de 1.

**Arquivos.** `modelagem/cs2_rules.py`; `05-resultados.tex`; `04-materiais-metodos.tex`.

**Impacto científico.** Médio. A conclusão não muda, mas a linguagem inferencial precisa ser rebaixada a exploratória.

**Complexidade.** P. **Dependências:** nenhuma. **Reprocessamento:** não.

**Proposta.**
1. Texto: tratar Fisher + BH como **filtro exploratório**, não como controle de FDR válido para dados dependentes; usar o IC por série como principal medida de incerteza; trocar a frase do *lift* por "com 2.754 cestas, associações de magnitude modesta já produzem valores-*p* muito pequenos; por isso, a seleção usou suporte, confiança, *lift* e IC".
2. Escrever no método os critérios de seleção da Tabela de regras (hoje "interesse tático"), por exemplo: regra robusta, n ≥ 90 rounds no antecedente, sem sobreposição com outra regra já listada.
3. Teste de fórmula num exemplo de 2×2 feito à mão (suporte, confiança, *lift*, p) para documentar a correção.
4. Confirmação com regras congeladas em séries reservadas: só junto com P2-01.

---

### P1-04 — Personas

**Diagnóstico.** RISCO, parcialmente tratado. O texto já declara nas limitações que as personas foram geradas com modelos de linguagem e não validadas. Falta classificá-las como protopersonas no método, e o Apêndice C ainda está incompleto (`\pendente`). Não há no repositório nem na pasta `TCC` nenhum arquivo com o material original das personas (prompts, saídas dos três modelos, mapas de empatia). Uma busca por "persona" encontra só os `.tex` da monografia.

**Arquivos.** `04-materiais-metodos.tex` (seção de personas), `apendices.tex`, `figuras/fontes/metodologia.tex`, `06-consideracoes-finais.tex`.

**Impacto científico.** Médio. É a pergunta 3 da banca.

**Complexidade.** P. **Dependências:** o autor informar se guardou os prompts e as respostas. **Reprocessamento:** não.

**Proposta.** Renomear para "protopersonas" no método; registrar quais modelos foram usados e quando, se o autor souber; completar o Apêndice C **só** com o que existir. Se os mapas de empatia não foram guardados, remover a menção a eles em vez de reconstruí-los. A figura da metodologia já marca as etapas 6 e 7 como futuras.

---

### P1-05 — Trabalhos relacionados

**Diagnóstico.** RISCO alto. O capítulo cita só trabalhos até 2022 sobre CS:GO e afirma que "nenhum deles trata do CS2". Isso só é verdade para os trabalhos listados. A revisão aponta quatro candidatos sobre CS2 e CS:GO de 2025–2026, e a afirmação sobre ferramentas é frágil.

**Evidências.** `03-trabalhos-relacionados.tex:52` ("formato de demo é incompatível com as ferramentas do CS:GO"), `:66`, `:105` ("Nenhum deles trata do CS2"). O procedimento de busca não informa data, consultas completas nem números de trabalhos encontrados e incluídos.

**Atenção — não verificado nesta auditoria:** as quatro referências candidatas e o suporte atual da Awpy a CS2. A Awpy é da mesma linha de pesquisa citada (Xenopoulos) e, até onde se sabe, passou a ler demos de CS2 usando o próprio `demoparser2`. Isso precisa ser confirmado na documentação oficial antes de entrar no texto.

**Arquivos.** `03-trabalhos-relacionados.tex`, `Referencias.bib`, Tabela de comparação.

**Impacto científico.** Alto: é a pergunta 1 da banca ("qual a contribuição diante da Awpy e do demoparser2?").

**Complexidade.** M (leitura). **Dependências:** acesso à internet e aos textos. **Reprocessamento:** não.

**Proposta.** Abrir e ler as quatro candidatas e a documentação da Awpy; incluir só o que for lido; atualizar a Tabela de comparação; restringir a lacuna aos trabalhos examinados. Reposicionar a contribuição: não é "o primeiro *parser* de CS2", mas um pipeline incremental e transacional com banco relacional, validação agrupada por série e comparação cuidadosa de modelos. Documentar a busca (bases, data, *strings*, número de resultados) como revisão narrativa.

---

### P1-06 — Coeficientes da regressão logística

**Diagnóstico.** MELHORIA. Hoje o texto (corretamente) não interpreta coeficientes do modelo de 30 variáveis, que são instáveis (VIF até 70 nos equipamentos). O modelo de três variáveis não tem esse problema e é o melhor candidato a interpretação.

**Evidências.** `interpret_full_fit` (`cs2_classification.py`) já exporta `coeficientes_logistica.csv` padronizados para os cenários `pre` e `full`, ajustados na base inteira (o arquivo diz isso). Codificação: `opening_t` ∈ {0, 1}, com `NaN` em 3 rounds (ver P0-02); `t_equip_total` e `ct_equip_total` em $; `C = 1,0` (L2) e `StandardScaler` antes do modelo.

**Arquivos.** `cs2_classification.py`, `cs2_robustness.py` (`sets["equipamento total + primeira eliminação"]`).

**Impacto científico.** Alto para comunicação: transforma "AUC 0,805" em algo que um analista lê (efeito de +$1.000 de equipamento; efeito de ganhar a abertura).

**Complexidade.** P. **Dependências:** P0-02 item 2 (tratar os 3 rounds sem abertura antes). **Reprocessamento:** não.

**Proposta.** Ajustar o modelo de três variáveis na base inteira, só para leitura. Converter o coeficiente padronizado para a escala original (β por $1.000 = β_padronizado × 1.000 / desvio padrão) e exportar *odds ratios*. Para incerteza, usar *bootstrap* por série do próprio coeficiente, declarando a regularização. Tabela de probabilidades previstas em cenários típicos (por exemplo, TR com $20 mil contra CT com $25 mil, com e sem a abertura). Deixar explícito que a avaliação continua sendo a fora da amostra.

---

### P1-07 — Desempenho por classe e calibração

**Diagnóstico.** Parte JÁ ATENDIDA. As matrizes que a revisão reconstruiu batem exatamente com `results/robustez/matriz_confusao.csv`. ECE, inclinação de calibração e Brier já existem e estão no texto. Falta métrica por classe, acurácia balanceada e sensibilidade ao limiar (MELHORIA).

**Evidências.** `matriz_confusao.csv`: pré-round VN 1.272, FP 256, FN 706, VP 520; pós-abertura VN 1.226, FP 302, FN 383, VP 843. Revocação TR no pré-round = 520 / 1.226 = 42,4%, como na revisão. ECE com 10 faixas de largura igual (`ece` em `cs2_robustness.py`); inclinação = coeficiente da regressão do resultado no *logit* da previsão. Definições ainda sem referência bibliográfica no texto.

**Arquivos.** `cs2_robustness.py`; `05-resultados.tex`; `02-referencial-teorico.tex`.

**Impacto científico.** Médio.

**Complexidade.** P. **Dependências:** nenhuma. **Reprocessamento:** não.

**Proposta.** Acrescentar ao `cs2_robustness.py` uma tabela por classe (precisão, revocação, F1 para CT e TR) e a acurácia balanceada; curva de métricas contra o limiar, apenas descritiva (sem escolher limiar no teste). No texto, definir ECE e inclinação com referência e dizer que a assimetria CT/TR no limiar 0,5 reflete a classe majoritária (55,5% CT), não um erro do modelo.

---

### P1-08 — Métricas derivadas e visualizações

**Diagnóstico.** Um defeito COMPROVADO (exit kills); o resto são melhorias de definição e de nomenclatura.

**Evidências.**

| Item | Estado no código | Classe |
|---|---|---|
| KDR | `kdr = kills / max(1, deaths)` (`feature_kdr`); mortes incluem suicídio e queda; kills só em adversário. Conta as 168 exit kills | **COMPROVADO** (exit kills) + texto |
| KAST | K/A/S/T por round; trade = vingança em ≤ 5 s (`TRADE_WINDOW`, `mark_trades`); denominador = rounds do mapa. Conta exit kills | **COMPROVADO** (exit kills) |
| Granadas | `feat_grenade.success_rate` = kill do time do lançador em ≤ 320 ticks | Nome enganoso → "associação temporal" |
| Zonas | Decis de x e y por mapa (`feature_positioning_zones`) | Texto: zonas estatísticas, não regiões táticas |
| Vantagem econômica | EDA 2.000 (`feature_economy_advantage`); regras 5.000 (`--econ-gap`) | JÁ declarado no texto; sem sensibilidade |
| Teste t | `ttest_ind` sobre kills individuais (p = 1,2 × 10⁻⁵), que não são independentes | RISCO |
| Heatmaps | Escala log, por equipe e lado, sem normalizar pelo número de rounds | MELHORIA |
| Regras | Denominadores e IC já nos CSV | Ver P1-03 |

**Arquivos.** `analise/cs2_preparation.py` (`feature_kdr`, `feature_kast`, `feature_grenade_success`, `feature_positioning_zones`, `feature_economy_advantage`); `analise/cs2_eda.py` (`plot_boxplots`, `_plot_sides`).

**Impacto científico.** Baixo nos resultados principais: nenhuma dessas tabelas entra nos modelos.

**Complexidade.** P–M. **Dependências:** nenhuma. **Reprocessamento:** não (só `cs2_preparation.py`).

**Proposta.** Aplicar `live_only` em `feature_kdr` e `feature_kast`, com teste de regressão. Renomear `success_rate` para `taxa_kill_proxima`. Teste t: trocar por comparação de médias por série (uma média por série e lado) ou declará-lo exploratório. Heatmaps: normalizar pela exposição (ticks por round jogado no lado) para comparar FURIA e Vitality na mesma escala. Fechar o dicionário de *features* com as definições formais.

---

### P2-01 — Confirmação do modelo de três variáveis em base separada

**Diagnóstico.** BLOQUEADO. As demos do TCC 1 (IEM Rio, PGL Astana, IEM Atlanta, CS Asia Championship) não estão no computador. `Demos Zipadas/` contém só as séries da base atual. Sem base independente, a limitação continua, e ela já está declarada.

**Evidências.** `ls "../Demos Zipadas"` → pastas Falcons, Furia, Mouz, Spirit, Vitality com os arquivos dos eventos atuais.

**Impacto científico.** Alto: é a pergunta 12 da banca. Hoje a resposta honesta é "não confirmado fora da amostra de desenvolvimento".

**Complexidade.** G. **Dependências:** baixar demos novas ou recuperar as do TCC 1; tempo de extração. **Reprocessamento:** sim, das demos novas (o banco atual não é tocado).

**Proposta.** **Congelar já**, num arquivo versionado (`modelagem/protocolo_confirmacao.json`), as variáveis (`t_equip_total`, `ct_equip_total`, `opening_t`), o pré-processamento, `C = 1,0`, a semente e as métricas (AUC, Brier, IC por série). Só então coletar: (a) séries de eventos **posteriores** a dezembro de 2026, sem sobreposição; ou (b) a base do TCC 1, descrita como verificação complementar, porque seus resultados já eram conhecidos. Treinar na base atual, avaliar uma única vez na nova, reportar sem reajuste. Extrair num banco separado (`cs2_confirmacao.db`).

---

### P2-02 — Validação temporal e por campeonato

**Diagnóstico.** Dividido. A parte *leave-one-tournament-out* (LOTO) é executável já. A cronológica está BLOQUEADA porque o banco não tem a data das partidas, e a data dos arquivos é a do download, não a do jogo.

**Evidências.** Eventos identificáveis pelo nome da pasta da série: PGL Masters Bucharest (14 séries), BLAST Rivals S2 (13), IEM Beijing (13), ESL Pro League S24 (6), Thunderpick World Championship (4). `matches` tem só `processed_at`.

**Arquivos.** `cs2_common.series_key` (nova função `event_key`), `cs2_robustness.py`.

**Impacto científico.** Médio: mostra se o modelo se transfere entre organizadoras, formatos e momentos.

**Complexidade.** P (LOTO). **Dependências:** datas reais por série, informadas pelo autor a partir do HLTV, para a parte cronológica. **Reprocessamento:** não.

**Proposta.** LOTO com 5 partições, uma por evento, reportando AUC e Brier por evento com IC por série. Thunderpick (4 séries, 260 rounds) terá IC largo, e isso deve ser dito. Para a cronológica: o autor fornece um CSV `serie,data` copiado do HLTV; com isso, treinar nos eventos anteriores e testar no último. Marcar ambas como exploratórias, pois a base já foi usada para desenvolver o método.

---

### P2-03 — Desempenho computacional

**Diagnóstico.** MELHORIA executável. Hoje o texto não traz tempo nem custo. As 130 demos estão no disco, e o banco final tem 6,7 GB (`player_ticks` com 30,2 milhões de linhas, amostradas a cada 8 ticks).

**Evidências.** `coleta/cs2_pipeline.py` já mede o tempo por demo (`concluído em …s`) e imprime o resumo, mas os *logs* da extração original não foram guardados.

**Arquivos.** Novo `coleta/cs2_benchmark.py`.

**Impacto científico.** Médio (pergunta 13 da banca) e bom diferencial de engenharia.

**Complexidade.** M. **Dependências:** tempo de máquina. **Reprocessamento:** sim, de uma **amostra** (por exemplo 6 demos: 2 curtas, 2 médias, 2 com prorrogação) em banco temporário, nunca no `cs2.db`.

**Proposta.** Para cada demo da amostra: tempo de *parse*, de inserção e total, linhas por segundo, tamanho do banco e pico de memória, com 3 repetições. Repetir com `--tick-rate` 4, 8, 16 e 32 para mostrar o efeito no volume de `player_ticks` e no tempo, sabendo que as outras tabelas não mudam. Registrar CPU, RAM, sistema e versão do Python. Reprocessamento incremental: segunda execução deve resultar em `skipped`, com o tempo medido.

---

### P2-04 — Documentação do esquema relacional

**Diagnóstico.** MELHORIA. O esquema está correto e testado (`test_schema_sql_acompanha_o_pipeline`), mas a documentação esconde dois fatos: `matches` é **um mapa** (não uma partida) e a série não é uma entidade, porque é derivada do caminho da demo (`series_key(demo_file)`).

**Evidências.** `coleta/cs2_schema.sql`: PK, FK com `ON DELETE CASCADE`, `UNIQUE(demo_file)`, `UNIQUE(match_id, round_num)`, `UNIQUE(match_id, steam_id, round_num)` em `economy`, 12 índices. A Figura do esquema e o Apêndice A não mostram as restrições UNIQUE nem a cardinalidade série → mapa.

**Arquivos.** `coleta/cs2_schema.sql`, `Monografia/figuras/fontes/esquema.tex`, `sections/apendices.tex`.

**Impacto científico.** Baixo a médio.

**Complexidade.** P. **Dependências:** gerar de novo o PDF da figura (agora há LaTeX local). **Reprocessamento:** não.

**Proposta.** Não migrar o esquema. Documentar no Apêndice A as PK, FK, UNIQUE e índices, e explicar que `matches` = mapa disputado e que a série é derivada da pasta do confronto. Atualizar a figura (inclusive a seta da EDA, pendente da etapa anterior). Uma tabela `series` só vale a pena se P2-02 precisar das datas: nesse caso, um CSV externo basta.

---

### P2-05 — Reprodutibilidade integral

**Diagnóstico.** Parte JÁ ATENDIDA: versões fixadas em `requirements.txt`, sementes fixas (42) em CV, *bootstrap* e modelos, comandos em `README.md` e `modelagem/README.md`, código público com o commit `57f8248` citável. Faltam: manifesto da coleta, versão do Python no texto, mapa "tabela/figura da monografia → script → arquivo", e a monografia está fora de controle de versão.

**Evidências.** `README.md` pede Python 3.12; o texto da seção de ferramentas diz só "Python". Não existe `docs/` nem manifesto. As pastas das demos têm um sufixo (por exemplo `TSjIL18fH2zGFOyCx3k7qN`) que **não** deve ser tratado como ID do HLTV sem confirmação.

**Arquivos.** Novo `docs/MANIFESTO_COLETA.csv` e `docs/RASTREABILIDADE.md`; `04-materiais-metodos.tex`.

**Impacto científico.** Médio a alto: a monografia promete reprodutibilidade.

**Complexidade.** P–M. **Dependências:** URLs e datas do HLTV, que só o autor confirma. **Reprocessamento:** não; o SHA-256 das demos só exige ler os arquivos.

**Proposta.** Manifesto gerado do banco e do disco: evento, confronto, formato, mapa, `demo_file`, número de rounds, placar e SHA-256; datas e URLs só se o autor fornecer. Tabela de rastreabilidade (por exemplo, "Tabela de métricas ← `cs2_classification.py` → `results/classificacao/metricas_resumo.csv`"). Citar Python 3.12.x e o commit final na monografia. Versionar a monografia num repositório **privado**. Tag do commit final só com autorização.

---

### P2-06 — Posicionamento e uso temporal de granadas (opcional)

**Diagnóstico.** MELHORIA opcional, parcialmente executável sem reprocessar.

**Evidências.** `player_ticks` (30,2 milhões de linhas, posições após o freeze time) permite mapas de calor por lado, por janela de tempo (0–15 s, 15–30 s) e por situação econômica. A tabela `grenades` só tem o tick de **detonação**. Contar por **lançamento** exigiria extrair `weapon_fire` das granadas (reprocessamento).

**Arquivos.** `analise/cs2_eda.py` (`plot_team_map_heatmaps`, `_plot_sides`); `cs2_model_data.opening_features`.

**Impacto científico.** Médio, mas é a parte mais próxima de "padrões estratégicos" (ver P0-03).

**Complexidade.** M (mapas de calor e janelas por detonação); G (por lançamento).

**Dependências:** decisão de escopo do autor; prazo. **Reprocessamento:** não para a versão por detonação.

**Proposta.** Se houver tempo: (a) mapas de calor FURIA × Vitality no Mirage em janelas de 0–15 s e 15–30 s, normalizados por exposição e na mesma escala; (b) granadas por janela fixa após o freeze (10, 20 e 30 s), com população elegível "rounds ainda em andamento no corte", como ablação adicional no cenário pós-abertura. Caso contrário, manter em trabalhos futuros.

---

## 4. Revisão textual pontual (Seção 6 do relatório)

Todos verificados nos fontes atuais.

| Ponto | Situação no texto atual | Classe | Ação |
|---|---|---|---|
| LAN houses (cap. 1) | Cita Assumpção (2023), reportagem sobre *esports*; o período "anos 1990 e 2000" não está claramente nela | RISCO | Conferir a fonte ou suavizar |
| Vitória CT por eliminação | `02-referencial-teorico.tex:34-36` sem a ressalva | COMPROVADO | Acrescentar: com a bomba plantada, o CT precisa desarmá-la |
| Pistol "apenas com pistolas" | `02:45` | COMPROVADO | "predominantemente com pistolas e equipamentos baratos" |
| Registro "a cada tick" | Seção 2.3 | RISCO | Distinguir eventos, estados e a amostragem de 8 ticks usada aqui |
| Máxima verossimilhança | Seção 2.5.1 sem regularização | COMPROVADO | Citar a penalização L2 (`C = 1`) |
| Brier | `02:233` ("mais bem calibradas") | COMPROVADO | "qualidade global da previsão probabilística (calibração e discriminação)" |
| ROC-AUC e empates | Ausente | MELHORIA | Uma frase: empates contam meio |
| Importância por permutação | Cita só Breiman | MELHORIA | Acrescentar referência específica e o problema de variáveis correlacionadas, já resolvido pela importância por grupo |
| Ambiente | `04:40` sem versão do Python | COMPROVADO | Python 3.12 |
| "Cenário completo" | Em todo o texto | RISCO | Ver P0-02 |
| ECE e inclinação | Definidos, sem referência | COMPROVADO | Acrescentar referência |
| XGBoost profundidade 1 | `05:390` | COMPROVADO | Ver P0-04 |
| Fisher e *lift* | "qualquer *lift*…" | COMPROVADO | Ver P1-03 |
| Aplicabilidade | Já diz "não devem ser lidas como causa e efeito" | JÁ ATENDIDO | Revisar a seção das personas com o mesmo cuidado |
| Contribuições | Já diz "nesta base" para o modelo de três variáveis | Parcial | Delimitar as demais contribuições |
| Siglas | Faltam AWP, MD1, WPA, F1, SQL | COMPROVADO | Acrescentar |
| Figuras 5–8 e 11 | Não conferidas impressas | PENDENTE | Conferir no PDF |

A numeração de páginas da revisão segue um PDF de 68 páginas; a compilação atual tem 67.

---

## 5. Evidências: comandos executados

Todos somente leitura.

```text
git status -sb ; git log --oneline -2                    → main == origin/main @ 57f8248, árvore limpa
python -m unittest discover tests                        → 32 testes OK (etapa anterior)
PRAGMA quick_check                                       → ok
PRAGMA foreign_key_check                                 → 0 linhas
LEFT JOIN de cada tabela de eventos com matches           → 0 órfãos
GROUP BY match_id, round_num em economy                   → {10: 2754}; por lado ≠ 5: 0
GROUP BY match_id em match_players                        → {10: 130}
placar final do vencedor                                  → {13: 115, 16: 13, 19: 2}
economy: money_spent > money_start                        → 127 linhas, todas nos rounds 25 e 31
média de money_start nos rounds 25 / 28 / 31              → 4.437 / 12.167 / 5.950
kills com tick > tick_round_end em rounds válidos         → 168
count(players_flashed)                                    → 0 de 59.545
model_rounds.csv: opening_side nulo                       → 3 rounds (bomb_exploded, todos vitória TR)
rounds com 2+ kills no tick da primeira                   → 9
confrontos repetidos em séries distintas                  → MOUZ×Spirit 3, MOUZ×Vitality 3, outros 4 pares 2
séries por evento                                         → PGL 14, BLAST 13, IEM 13, ESL 6, Thunderpick 4
results/robustez/matriz_confusao.csv                      → igual às matrizes reconstruídas pela revisão
```

---

## 6. O que dá para fazer com os dados existentes e o que exige coleta

**Só com o banco e os CSV atuais (sem reprocessar):** P0-01 (checagens e testes; correção de `money_start` pela via sem demos), P0-02, P1-01, P1-02, P1-03, P1-06, P1-07, P1-08, P2-02 (LOTO), P2-04, P2-05 (exceto datas e URLs) e P2-06 (versão por detonação).

**Reprocessa uma amostra das demos em banco temporário:** P2-03 (benchmark); opcionalmente P0-01 (reextrair a economia para validar a correção de `money_start`).

**Exige coleta nova ou dados externos:** P2-01 (demos independentes); P2-02 cronológica (datas do HLTV); P0-01 conferência externa (placares do HLTV ou replay); P1-05 (leitura das referências); P0-05 (banca, manual da UEA); P1-04 (material original das personas).

---

## 7. Plano de implementação revisado

Ordem pensada para que nenhum número já escrito precise mudar duas vezes. Cada etapa termina com testes passando e o resultado registrado.

**Etapa 1 — Correções pequenas no código, sem mudar resultados principais (≈ 1 dia).**
1. P1-08: `live_only` em `feature_kdr`/`feature_kast`; renomear `success_rate`. Testes de regressão.
2. P0-01: corrigir `money_start` dos rounds 25 e 31 (via sem demos) e teste "caixa ≥ gasto".
3. P0-02: categoria "sem abertura", corte das granadas nesses 3 rounds e desempate determinístico. Regenerar `datasets/` e rodar `cs2_classification.py` e `cs2_robustness.py`. **Registrar a diferença** em relação às Tabelas 7–9; espera-se variação na terceira casa decimal.
4. Testes novos: separação de séries nos folds, pré-processamento dentro do *fold*, integridade do banco.

**Etapa 2 — Análises com os dados existentes (≈ 2 dias).**
P1-02 (matrizes), P1-01 (sensibilidade e gasto contra equipamento trazido), P1-06 (coeficientes do modelo de três variáveis), P1-07 (métricas por classe), P2-02 (LOTO). Cada uma em script próprio, com saída em `results/`, e congelando as variantes antes de executar.

**Etapa 3 — Texto (≈ 1–2 dias, com aprovação do autor onde indicado).**
P0-04 e a Seção 4 deste documento (linguagem); P1-03 (regras como exploratórias); renomear o cenário (P0-02); subseção de integridade (P0-01); dicionário temporal; ambiente e siglas; P0-03 (**título e objetivos só após o orientador**); P1-04 (só com o material que existir).

**Etapa 4 — Literatura e reprodutibilidade (≈ 1–2 dias).**
P1-05 (ler e verificar as quatro candidatas e a Awpy); P2-05 (manifesto, rastreabilidade, versão da monografia); P2-04 (esquema e figura).

**Etapa 5 — Opcional, conforme o prazo.**
P2-03 (benchmark numa amostra); P2-06 (posicionamento e janelas de granadas); P2-02 cronológica (com as datas do autor); P2-01 (confirmação externa: congelar o protocolo já, coletar depois).

**Fora do escopo desta versão:** dashboard, clustering, redes, novos modelos.

---

## 8. Decisões que dependem do autor

1. **Título e objetivo geral** (P0-03): levar as duas propostas ao orientador e confirmar se a UEA permite mudar o título registrado.
2. **Personas** (P1-04): existe o material original (prompts, respostas, mapas de empatia)? Se não, aceitar remover as menções em vez de reconstruir.
3. **Banca e data** (P0-05).
4. **Datas e URLs das séries** no HLTV (P2-02 cronológica; P2-05 manifesto).
5. **Nova coleta para confirmação** (P2-01): fazer agora (custo G), recuperar as demos do TCC 1, ou manter como limitação declarada.
6. **P2-06**: entra nesta versão ou fica em trabalhos futuros.
7. **Versionar a monografia** num repositório privado.
