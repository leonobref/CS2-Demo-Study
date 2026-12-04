# Status da revisão do TCC

Acompanha o plano de `docs/AUDITORIA_TCC.md` (Seção 7). Estados: CONCLUÍDO, PENDENTE, BLOQUEADO, AGUARDA AUTOR.

| Etapa | Estado | Resumo |
|---|---|---|
| 1. Correções no código | **CONCLUÍDO** (03/12/2026, não commitado) | 4 defeitos corrigidos, 12 testes novos, resultados regenerados |
| 2. Análises com dados existentes | **CONCLUÍDO** (03/12/2026, não commitado) | P1-02, P1-01, P1-06, P1-07, P2-02 (LOTO); 4 testes novos (48 no total) |
| 3. Texto da monografia | **CONCLUÍDO em parte** (03/12/2026) | Tudo o que não depende do autor; ver Seção 3. Monografia fora do Git (backup em `../_backup_2026-12-03_pre_etapa3`) |
| 4. Literatura e reprodutibilidade | PENDENTE | P1-05, P2-05, P2-04 |
| 5. Opcionais | PENDENTE / BLOQUEADO | P2-01 e P2-02 cronológica dependem de dados externos |

---

## 1. Etapa 1 — correções no código

### 1.1 O que foi corrigido

| ID | Defeito | Correção | Arquivos |
|---|---|---|---|
| P0-01 | `money_start` errado no 1º round de cada prorrogação (rounds 25, 31…; 127 linhas com gasto > caixa) | Extração: `money_start = balance + cash_spent_this_round` no fim do freeze. Banco atual: `fix_overtime_money` recalcula na leitura a partir do último snapshot de `player_ticks` até o fim do freeze. **O `cs2.db` não é alterado.** | `cs2_common.py` (`is_overtime_start`, `fix_overtime_money`), `coleta/cs2_extractors.py`, chamada em `analise/cs2_preparation.py`, `analise/cs2_eda.py`, `modelagem/cs2_model_data.py` |
| P1-08 | KDR, KAST e sequências contavam 168 kills feitas depois da decisão do round | `live_only` aplicado em `build_features` antes de todas as features por jogador | `analise/cs2_preparation.py` |
| P0-02 | 3 rounds sem eliminação em adversário: granadas contadas até o fim do round (informação posterior ao corte) e `opening_t` imputado como 0 ("CT abriu") | `opening_t = 0,5` (nenhum lado abriu); contagens de granadas = NaN (imputadas dentro de cada partição); `util_pre` indefinida | `modelagem/cs2_model_data.py` (`opening_features`), `modelagem/cs2_rules.py` |
| P0-02 | Desempate de kills no mesmo tick dependia de ordenação instável | `sort_values("tick", kind="stable")` preserva a ordem dos eventos da demo. Só 2 empates entre kills em adversários, ambos do mesmo lado: o lado da abertura não muda | `modelagem/cs2_model_data.py` |
| P1-08 | `feat_grenade.success_rate` sugeria causalidade | Renomeada para `taxa_kill_proxima` | `analise/cs2_preparation.py` |

**Verificação da fórmula do caixa** (demo `furia-vs-natus-vincere-m1-ancient`, com prorrogação): `balance + cash_spent_this_round` = `start_balance` em 270 de 280 jogador-rounds; as 10 divergências são todas do round 25, onde a fórmula dá $12.500 (recarga oficial) e `start_balance` dá $3.540. Reconstrução pelo banco (`player_ticks.money` + `money_spent`): igual à do parser em 279 de 280. Após a correção: média do caixa nos rounds 25 e 31 = $12.186 e $12.500; 0 linhas com gasto maior que o caixa.

### 1.2 Testes

De 32 para **44 testes, todos passando** (`python -m unittest discover tests`, ~28 s com o banco real).

- `tests/test_pipeline.py` (+4): round sem abertura não usa o futuro; KDR ignora exit kills; quais rounds abrem prorrogação; caixa da prorrogação vem do saldo.
- `tests/test_validacao.py` (novo, 8):
  - Sem vazamento: partições não compartilham séries e cada série é testada uma vez; imputação e padronização usam só o treino (e categoria nova no teste não quebra); o cenário pré-round não contém variáveis da abertura nem de granadas.
  - Banco real (somente leitura; pulados se `cs2.db` não existir): `quick_check` e chaves estrangeiras; 5 jogadores por lado em todo round; rounds sem lacuna e ticks em ordem; placar final compatível com MR12 + prorrogação MR3; o defeito do caixa existe no banco e `fix_overtime_money` o elimina.

### 1.3 Efeito nos resultados

Backup dos resultados anteriores: `../_backup_2026-12-03_pre_etapa1/` (`results/`, `datasets/`). Regenerados: `datasets/`, `results/classificacao`, `results/robustez`, `results/regras*` e as tabelas `feat_*` do banco (escritas pela preparação, como sempre; as tabelas originais não foram tocadas).

- **Dataset:** só os 3 rounds sem abertura mudaram (`opening_t` e as 12 colunas de granadas). Nenhuma outra célula.
- **Cenário pré-round: idêntico** em todas as saídas.
- **Cenário pós-abertura:** variações na 3ª casa decimal.

| Métrica (pós-abertura) | Antes | Depois |
|---|---|---|
| AUC média — logística / RF / XGBoost / árvore | 0,801 / 0,794 / 0,792 / 0,786 | 0,801 / 0,794 / 0,794 / 0,784 |
| AUC ajustada — logística / RF / XGBoost / árvore | 0,804 / 0,800 / 0,803 / 0,788 | 0,804 / 0,800 / 0,802 / 0,790 |
| Matriz de confusão (VN, FP, FN, VP) | 1226, 302, 383, 843 | 1226, 302, 382, 844 |
| Importância por grupo — abertura / economia | 0,142 / 0,114 | 0,143 / 0,115 |

**Nenhuma conclusão muda.** As regras citadas no texto (7 da tabela, top-10 dos apêndices, 12 da figura) ficaram **idênticas**. Mudaram só as contagens totais de regras.

- **Tabelas `feat_*`:** KDR mudou em 225 de 1.300 jogador-mapa (máx. 0,8); KAST em 53 (máx. 10,5 p.p.). Essas tabelas não entram nos modelos nem nos números do texto.

### 1.4 Números da monografia que ficaram desatualizados (corrigir na etapa 3)

| Onde | Texto atual | Valor novo |
|---|---|---|
| Tab. de métricas, pós-abertura, árvore | ROC-AUC 0,786 (0,006); acurácia 0,747; F1 0,705 | 0,784 (0,006); 0,748; 0,706 |
| idem, Random Forest | acurácia 0,745; F1 0,699 | 0,747; 0,701 |
| idem, XGBoost | 0,740; 0,694; 0,792 (0,010); Brier 0,183 | 0,741; 0,696; 0,794 (0,010); 0,182 |
| idem, logística | F1 0,711 | 0,711 (sem mudança visível) |
| Comparação, hiperparâmetros fixos | logística − RF 0,006 (0,000 a 0,013); − XGBoost 0,009 (0,004 a 0,014); − árvore 0,019 no completo | 0,007 (0,001 a 0,013); 0,007 (0,002 a 0,012); 0,019 |
| Tab. de ajuste, pós-abertura | árvore 0,788 (0,012) / 0,183 / 0,032 / 0,84; XGBoost 0,803 (0,013) / 0,176 / 0,022 / 1,11; RF ECE 0,039 / incl. 1,14 | árvore 0,790 (0,011) / 0,182 / 0,035 / 0,87; XGBoost 0,802 (0,011) / 0,176 / 0,018 / 1,08; RF 0,038 / 1,15 |
| Texto do ajuste | logística − árvore 0,017 (0,009 a 0,025) | 0,014 (0,006 a 0,022) |
| Texto de calibração | ECE da logística no completo 0,025; menor ECE ajustado do XGBoost 0,022 | 0,024; 0,018 |
| Matriz de confusão (texto) | 843 dos 1.226 vencidos pelo TR | 844 |
| Tab. de ablação | "Só lado da primeira eliminação" 0,709; "Pré-round + primeira eliminação" 0,799; "Completo sem granadas" 0,799 | 0,711; 0,800; 0,800 |
| Tab. de importância por grupo (pós-abertura) | economia 0,114 (0,009); primeira eliminação 0,142 (0,011) | 0,115 (0,008); 0,143 (0,011) |
| Pistols, pós-abertura | 0,730 | 0,731 |
| Avaliação por equipe | completo de 0,776 (FURIA) a 0,824 (Vitality) | 0,777 a 0,823 |
| Contagem de regras | TR 204 vitória / 249 derrota; CT 268 / 241; significativas 203/239 e 252/241 | TR 203 / 250; CT 272 / 242; significativas 202/239 e 255/242 |
| Figuras | `fig_roc_calibracao.png`, `fig_importancia_logistica_full.png` | Copiar de `results/` |

Novos fatos a mencionar no método: a população do cenário pós-abertura inclui 3 rounds sem eliminação em adversário, tratados como "nenhum lado abriu"; e o caixa inicial da prorrogação foi corrigido (afeta só estatística descritiva).

---

## 2. Etapa 2 — análises com os dados existentes

Nenhum reprocessamento de demos; banco aberto só para leitura. Escolhas (fatores de corte, limiares, cenários, reamostragens) fixadas no código **antes** da primeira execução. IC = 95%, *bootstrap* de séries inteiras, semente 42.

| ID | Script | Saídas |
|---|---|---|
| P1-02, P1-01 | `analise/cs2_economia.py` | `results/economia/`: `matrizes_confronto.csv`, `fig_matrizes_confronto.png`, `sensibilidade_resumo.csv`, `sensibilidade_taxas.csv`, `comprado_vs_trazido.csv` |
| P1-07, P2-02, P1-06 | `modelagem/cs2_complementos.py` | `results/complementos/`: `desempenho_por_classe.csv`, `desempenho_por_limiar.csv`, `fig_limiar.png`, `validacao_por_evento.csv`, `modelo_tres_variaveis_coef.csv`, `modelo_tres_variaveis_cenarios.csv` |

Testes novos em `tests/test_validacao.py`: cortes escalados preservam a regra; no fator 1,0 a classificação é idêntica à do projeto; toda série tem evento; matrizes simétricas entre TR e CT, com célula vazia = NA.

### 2.1 Matrizes de confronto (P1-02)

4.988 equipes-round fora dos pistols, reconciliadas com a base; a verificação automática confirma que TR (a × b) e CT (b × a) são os mesmos rounds.

| Equipe × adversário | TR: vitória (n) [IC] | CT: vitória (n) [IC] |
|---|---|---|
| Full × Full | 44,8% (1.351) [42,0–47,3] | 55,2% (1.351) [52,7–58,0] |
| Full × Half | 73,1% (104) [63,6–82,0] | 67,5% (197) [59,4–75,1] |
| Full × Force | 78,2% (174) [71,8–84,0] | 80,4% (280) [75,9–84,5] |
| Full × Eco | 91,8% (85) [86,0–97,6] | 96,2% (186) [92,6–99,4] |
| Half × Full | 32,5% (197) [24,9–40,6] | 26,9% (104) [18,0–36,4] |
| Force × Full | 19,6% (280) [15,5–24,1] | 21,8% (174) [16,0–28,2] |
| Eco × Full | 3,8% (186) [0,6–7,4] | 8,2% (85) [2,4–14,0] |

- Não há rounds eco × eco, eco × force, force × eco nem force × force: quando uma equipe economiza ou força, a outra quase sempre está com compra completa.
- Células com menos de 30 rounds são marcadas (por exemplo, half × eco: 9 e 14 rounds).
- Leitura: a taxa agregada do *full buy* (58,4%) mistura 45–55% contra outro *full* com 92–96% contra *eco*. No confronto mais comum (full × full, 2.702 equipes-round), o CT vence 55,2%: a vantagem do lado aparece mesmo com economias equivalentes.

### 2.2 Sensibilidade dos cortes (P1-01)

| Fator | Cortes ($) | Reclassificadas | Eco | Force | Half | Full | Ordem mantida |
|---|---|---|---|---|---|---|---|
| 0,8 | 800 / 2.160 / 3.200 | 11,2% | 4,3% | 17,8% | 24,6% | 57,8% | sim |
| 0,9 | 900 / 2.430 / 3.600 | 6,4% | 4,7% | 19,2% | 30,4% | 58,3% | sim |
| 1,0 | 1.000 / 2.700 / 4.000 | — | 5,1% | 20,7% | 44,6% | 58,4% | sim |
| 1,1 | 1.100 / 2.970 / 4.400 | 8,5% | 5,4% | 21,9% | 54,1% | 58,2% | sim |
| 1,2 | 1.200 / 3.240 / 4.800 | 19,2% | 5,5% | 22,2% | 56,1% | 58,7% | sim |

- A ordem eco < force < half < full se mantém nas cinco variantes; entre as variantes, o eco varia 1,2 p.p. (4,3% a 5,5%), o full 0,9 p.p. (57,8% a 58,7%) e o force 4,4 p.p. (17,8% a 22,2%)
- **O *half buy* é instável** (24,6% a 56,1%): a categoria fica entre duas faixas de equipamento e muda de composição com o corte. Leituras sobre o *half* devem ser feitas com cautela.

### 2.3 Equipamento comprado × trazido (P1-01)

| Categoria | Equipes-round | Equip. médio/jogador | Gasto médio | Trazido médio | Gasto < $1.000 | Vitória |
|---|---|---|---|---|---|---|
| Eco | 294 | 486 | 342 | 212 | 100% | 5,1% |
| Force | 542 | 1.937 | 1.598 | 423 | 18,6% | 20,7% |
| Half | 424 | 3.506 | 2.987 | 544 | 2,4% | 44,6% |
| Full | 3.728 | 5.336 | 3.396 | 1.981 | 3,0% | 58,4% |

No *full buy*, cerca de 37% do equipamento médio vem de armas preservadas do round anterior. Isso sustenta a redação "capacidade material no início do round", e não "decisão de compra".

### 2.4 Desempenho por classe e por limiar (P1-07)

Logística, previsões fora da amostra, limiar 0,5:

| Cenário | Precisão CT | Revocação CT | Precisão TR | Revocação TR | Acurácia balanceada |
|---|---|---|---|---|---|
| Pré-round | 0,643 | 0,832 | 0,670 | 0,424 | 0,628 |
| Pós-primeira eliminação | 0,762 | 0,802 | 0,736 | 0,688 | 0,745 |

No pré-round, com o limiar 0,445 (taxa de vitória do TR) as revocações se equilibram (CT 0,616; TR 0,654), com acurácia balanceada praticamente igual (0,635). A assimetria em 0,5 vem do desbalanceamento das classes, não de falha do modelo. Nenhum limiar foi escolhido com base nos dados de teste; a curva é apenas descritiva.

### 2.5 Validação deixando um campeonato de fora (P2-02, parte executável)

Logística (AUC [IC por série]):

| Evento de teste | Séries | Rounds | Pré-round | Pós-primeira eliminação |
|---|---|---|---|---|
| BLAST Rivals 2026 S2 | 13 | 713 | 0,682 [0,657–0,708] | 0,770 [0,737–0,801] |
| ESL Pro League S24 | 6 | 315 | 0,742 [0,717–0,781] | 0,791 [0,770–0,813] |
| IEM Beijing 2026 | 13 | 695 | 0,717 [0,670–0,756] | 0,792 [0,755–0,829] |
| PGL Masters Bucharest 2026 | 14 | 771 | 0,729 [0,692–0,763] | 0,822 [0,790–0,848] |
| Thunderpick WC 2026 | 4 | 260 | 0,717 [0,679–0,755] | 0,848 [0,773–0,907] |

O modelo se transfere entre eventos: todos os valores ficam perto dos da validação por série (0,717 e 0,801). BLAST é o evento mais difícil nos dois cenários. Thunderpick tem só 4 séries e IC largo. Os demais modelos seguem o mesmo padrão (`validacao_por_evento.csv`). A validação **cronológica** segue BLOQUEADA: faltam as datas das séries.

### 2.6 Modelo de três variáveis (P1-06)

Regressão logística com `t_equip_total`, `ct_equip_total` e `opening_t` (padronizadas, C = 1), ajustada na base inteira só para leitura; IC por 1.000 reamostragens de séries.

| Efeito | Razão de chances [IC 95%] |
|---|---|
| +$1.000 no equipamento total do TR | 1,085 [1,071–1,101] |
| +$1.000 no equipamento total do CT | 0,925 [0,915–0,935] |
| Primeira eliminação do TR (em vez do CT) | 5,98 [5,04–7,10] |

Probabilidade prevista de vitória do TR (equipamento = mediana da categoria em cada lado) e conferência com a frequência observada nos mesmos rounds:

| TR × CT | 1ª elim. TR: previsto / observado (n) | 1ª elim. CT: previsto / observado (n) |
|---|---|---|
| Full × Full | 70,3% / 70,0% (533) | 28,3% / 28,3% (817) |
| Full × Force | 90,7% / 91,2% (102) | 62,0% / 59,2% (71) |
| Force × Full | 39,1% / 41,3% (75) | 9,7% / 11,7% (205) |
| Half × Full | 57,3% / 56,9% (58) | 18,4% / 22,3% (139) |
| Full × Eco | 94,8% / 95,8% (71) | 75,3% / 71,4% (14) |
| Eco × Full | 25,9% / 19,0% (21) | 5,5% / 1,8% (165) |

O modelo reproduz bem os cenários mais comuns (diferença ≤ 4 p.p.) e **superestima a chance da equipe em eco**: um efeito linear do equipamento não capta que, abaixo de certo nível, a chance quase zera. São associações observacionais, não efeitos de uma intervenção (comprar mais não "causa" a vitória).

### 2.7 O que a etapa 2 muda no texto (etapa 3)

- Incluir as matrizes (figura) e reescrever a interpretação das taxas por compra a partir delas.
- Incluir a sensibilidade em tabela curta, com a ressalva sobre o *half buy*.
- Incluir a tabela de razões de chances e cenários do modelo de três variáveis, com a conferência observada.
- Incluir as métricas por classe e a validação por campeonato na seção de análises complementares.
- Ajustar a frase sobre "decisões de compra" para "capacidade material no início do round".

---

## 3. Etapa 3 — texto da monografia

Feito só o que não depende de decisão do autor. Compilação local (MiKTeX, pdfLaTeX + BibTeX): **74 páginas, sem erros, sem referências ou citações indefinidas e sem caixas largas demais**. Todos os números novos foram gerados a partir dos CSV de `results/`, e os da lista da Seção 1.4 foram atualizados (busca final sem sobras).

| Item | O que mudou | Onde |
|---|---|---|
| P0-04 | "equivalente ou superior" → desempenho competitivo, sem ganho detectável; parágrafo explicando que ausência de diferença não é equivalência; XGBoost de profundidade 1 = modelo aditivo, sem falar em linearidade; granadas: "sem ganho preditivo detectável, na representação adotada" e discussão do que a contagem não mede | resumo, abstract, cap. 5 e 6 |
| P0-02 | "Cenário completo" → **"pós-abertura"** (texto, tabelas, figuras); os 3 rounds sem abertura; granadas por detonação; ajuste do pré-processamento só no treino; nota de que "pré-round + granadas" já usa a abertura; novo **Apêndice C, dicionário temporal** | cap. 4, 5, apêndices; títulos das figuras no código |
| P0-01 | Nova seção 5.2 **"Validação e Integridade dos Dados Extraídos"**, com tabela das 11 verificações e a ressalva de que não houve conferência externa | cap. 5 |
| P1-01 | Classificação "operacional" (capacidade material, não intenção); limites como operacionalização do autor; sensibilidade e comprado × trazido no texto | cap. 4 e 5 |
| P1-02 | Figura das matrizes de confronto e sua interpretação | cap. 5 |
| P1-03 | Fisher e BH como filtro exploratório; definição de regra robusta; critério de seleção da tabela de regras (robusta, ≥ 90 rounds no antecedente); frase do "qualquer *lift*" removida; contagens atualizadas | cap. 2, 4 e 5 |
| P1-04 | "Protopersonas" no método (o Apêndice das personas e os mapas de empatia aguardam o autor) | cap. 4 |
| P1-06 | Tabelas de razões de chances e de cenários previstos × observados do modelo de três variáveis, com a ressalva sobre o *eco* | cap. 5 |
| P1-07 | Revocação por classe, limiar 0,445 e acurácia balanceada | cap. 5 |
| P1-08 | KAST definido formalmente; "taxa de *kill* próxima"; zonas estatísticas; teste *t* exploratório; exclusão das kills após a decisão; correção do caixa da prorrogação | cap. 4, apêndice B |
| P2-02 | Tabela de validação por campeonato | cap. 4 e 5 |
| Seção 6 da revisão | Vitória CT com bomba plantada; pistol "predominantemente"; ticks, eventos e estados; regularização L2 e o parâmetro C; empates na ROC-AUC (meio acerto); Brier = discriminação + calibração; ECE e inclinação definidos com referência; importância por permutação com variáveis correlacionadas; Python 3.12; siglas MD1 e WPA | cap. 2 e 4, siglas |
| Limitações | Novas: inferência nas regras, validação externa, sensibilidade da classificação | cap. 6 |

**Referências novas** (dados bibliográficos escritos de memória; **conferir antes da entrega**): Naeini, Cooper e Hauskrecht (2015), AAAI, pp. 2901–2907 (ECE); Cox (1958), *Biometrika* 45(3/4), pp. 562–565 (inclinação de calibração); Fisher, Rudin e Dominici (2019), *JMLR* 20(177), pp. 1–81 (importância por permutação).

### 3.1 Pendências que dependem do autor

| Item | Situação |
|---|---|
| P0-03 título e objetivos | AGUARDA AUTOR/ORIENTADOR. Propostas na `AUDITORIA_TCC.md` |
| P0-05 banca e data | AGUARDA AUTOR (`\pendente` na folha de aprovação) |
| P0-05 fonte dos preços | AGUARDA AUTOR (`\pendente` no cap. 4); sugestão: arquivos do jogo ou página oficial de atualizações da Valve |
| P1-04 personas | AGUARDA AUTOR: o material original existe? Se não, remover as menções a mapas de empatia em vez de reconstruí-los (`\pendente` no apêndice) |
| LAN houses (cap. 1) | Conferir se Assumpção (2023) sustenta o período citado |
| Figura do pipeline | A seta da EDA ainda sai de `feat_*`; corrigir `figuras/fontes/pipeline.tex` e gerar o PDF (agora há LaTeX local) |

Etapa 4 (literatura: P1-05; reprodutibilidade: P2-05; esquema: P2-04) segue pendente.

---

## 4. Etapa 4 — literatura, esquema e reprodutibilidade

Concluída em 03/12/2026. Compilação: **76 páginas, sem erros, sem referências ou citações indefinidas, sem caixas largas demais**.

### 4.1 P1-05 — trabalhos relacionados (fontes verificadas no navegador)

| Fonte | O que foi lido | Uso no texto |
|---|---|---|
| Awpy 3.3.1 (GitHub, README oficial) | Lê demos do **CS2** com analisador próprio em Rust; entrega rounds, kills, dano, granadas, compras, estatísticas (KAST, ADR), classificação de compra e probabilidade de vitória | Corrige a afirmação de que o formato do CS2 é "incompatível com as ferramentas do CS:GO"; reposiciona a contribuição (banco relacional incremental + estudo de modelagem, não a leitura das demos) |
| Čech (2026), monografia de bacharelado, VŠE Praga | Resumo completo | Probabilidade de vitória ao longo do round no CS2 (XGBoost ≈ rede neural, acurácia ≈ 78%; SHAP: vivos, vida, equipamento) |
| Rocha (2026), TCC, UFSCar | Resumo completo | Previsão antes da partida no CS2; regressão logística L2, ROC-AUC 0,683 em validação temporal |
| Jing et al. (2025), *Int. J. Sports Sci. & Coaching* 21(5):3298–3314, DOI 10.1177/17479541251388864 | Resumo e metadados via Crossref (a página da editora exige verificação anti-robô) | Desempenho individual de jogadores de CS:GO e CS2 com XGBoost e SHAP |
| Daka e Haziri (2026), *Int. J. Human Factors Modelling and Simulation* 8(2):130–144 | **Só metadados** (resumo inacessível) | **Não citado**; o texto diz que um trabalho identificado não foi incluído por falta de acesso |

Mudanças: procedimento de busca (revisão narrativa, atualizada em dez./2026, sem contagens); nova seção 3.6 "Trabalhos Recentes sobre o CS2"; parágrafo sobre a Awpy; tabela comparativa com 4 linhas novas; síntese restrita aos trabalhos examinados; introdução ajustada.

### 4.2 P2-04 — esquema

Apêndice A: tabela de chaves primárias, estrangeiras e restrições UNIQUE, nota sobre exclusão em cascata, chaves estrangeiras ativas e 12 índices; explicação de que `matches` = mapa e de que a série é derivada da pasta do confronto. Figura do pipeline corrigida (a EDA lê o banco, não as tabelas `feat_*`).

### 4.3 P2-05 — reprodutibilidade

- `coleta/cs2_manifest.py` → `docs/MANIFESTO_COLETA.csv`: 130 demos com evento, série, mapa, rounds, placar final, tamanho e **SHA-256** (130 hashes válidos, nenhum repetido). Datas e URLs do HLTV deixadas em branco de propósito.
- `docs/RASTREABILIDADE.md`: ordem de execução completa e, para cada tabela e figura da monografia, o script e o arquivo de origem.
- Apêndice de código da monografia cita o manifesto e a rastreabilidade.

### 4.4 Ainda pendente

- Itens da Seção 3.1 (autor/orientador).
- ~~Conferir as referências da etapa 3~~: conferidas em 04/12/2026 (Naeini et al. 2015 e Cox 1958 no Crossref, com DOI acrescentado; Fisher, Rudin e Dominici 2019 na página oficial da JMLR).
- Etapa 5 (opcionais): P2-03 benchmark, P2-06 posicionamento/granadas por janela; P2-01 e P2-02 cronológica bloqueados por falta de dados externos.

---

## 5. Etapa 5 — opcionais

Concluída em 04/12/2026 no que é possível sem dados externos. Monografia: **78 páginas, sem erros, sem referências indefinidas, sem caixas largas demais**. Testes: **50**, todos passando.

| ID | Estado | Script | Resultado |
|---|---|---|---|
| P2-03 | CONCLUÍDO | `coleta/cs2_benchmark.py` → `results/benchmark/` | Amostra de 4 demos fixada pelo tamanho (menor, mediana, maior, com prorrogação), banco temporário fora do projeto, processo separado. Com tick-rate 8: 5,3 s (186 MB, 13 rounds) a 13,0 s (559 MB, 36 rounds) por demo; variação ≤ 0,1 s em 3 repetições; pico de memória 1,0 a 2,5 GB, proporcional ao arquivo e não à taxa; segunda execução ≈ 0,8 s (demo pulada). Na maior demo, tick-rate 4 → 32: banco 162 → 20 MB, tempo 17,8 → 9,1 s. Ambiente: Windows 11, AMD com 16 núcleos lógicos, 31 GB, Python 3.12.16. **Correção durante a execução:** a primeira medição de memória (5 MB) estava errada, porque o `python.exe` do venv no Windows é um lançador; o processo filho passou a medir o próprio pico. |
| P2-06 (granadas) | CONCLUÍDO | `modelagem/cs2_granadas_janela.py` → `results/granadas_janela/` | Janelas fixas de 10, 20 e 30 s, sem a primeira eliminação, nos rounds ainda em andamento: ganho de AUC sobre o pré-round de +0,001 [−0,007; +0,008], −0,007 [−0,013; −0,001] e −0,002 [−0,011; +0,006]. A ausência de ganho das granadas não depende do corte na abertura. |
| P2-06 (posicionamento) | CONCLUÍDO, **fora do texto** | `analise/cs2_posicionamento.py` → `results/posicionamento/` | FURIA × Vitality no Mirage, por lado, janelas 0–15, 15–30 e 30–60 s; densidade normalizada pela exposição e escala comum. 51 a 72 rounds por painel (6 mapas por equipe). As figuras não foram incluídas na monografia: a leitura tática por regiões do mapa fica com o autor. |
| P2-01 | BLOQUEADO | — | Sem demos independentes (as do TCC 1 não estão no computador). Protocolo a congelar: `t_equip_total`, `ct_equip_total`, `opening_t`; logística `C = 1` com padronização; AUC e Brier com IC por série. |
| P2-02 (cronológica) | BLOQUEADO | — | As datas das séries não estão no banco; o manifesto tem a coluna `data_partida` para o autor preencher a partir do HLTV. |

Texto: método do benchmark (seção 4.5.2) e das janelas de granadas (lista das análises complementares); tabela de desempenho e parágrafo na seção de coleta; parágrafo das janelas de granadas nas análises complementares.

---

## 6. Decisões do autor (04/12/2026)

| Item | Decisão / situação |
|---|---|
| P0-03 título e objetivos | **Mantidos** pelo autor. Não reabrir. |
| P0-05 banca e data | Folha de aprovação **comentada** no `main.tex` (linha `% \input{pretextuais/folha-aprovacao}`); volta quando sair a nota. |
| P0-05 fonte dos preços | **RESOLVIDO.** O artigo do TCC 1 não tinha fonte (tabela sem citação). Citada a página "Buy menu" da Counter-Strike Wiki (Fandom), revisão 185114 de 1/3/2026: colete + capacete $1.000; AK-47 $2.700; M4A4/M4A1-S $2.900; pistola inicial $200. O texto relaciona cada limite a esses preços ($1.000 = colete com capacete; $2.700 = AK-47; $4.000 ≈ fuzil + colete com capacete + pistola, $3.900 no TR e $4.100 no CT) e avisa que os preços mudam com as atualizações. A Liquipedia foi tentada, mas exige verificação anti-robô. |
| P1-04 personas | Adiado pelo autor; único `\pendente` visível no PDF. |
| Lan houses (cap. 1) | **RESOLVIDO.** Frase sobre lan houses removida: a fonte (Assumpção, TechTudo, 2/7/2023) trata da Pesquisa Game Brasil. Reescrita com o que a reportagem afirma, conferido no texto dela: 48,8% dos jogadores brasileiros praticam algum *esport*, e o Counter-Strike é o jogo mais popular entre eles. Título da referência corrigido ("no Brasil") e data de acesso atualizada. |

---

## 7. Segunda rodada de revisão (04/12/2026)

| Item | Diagnóstico | O que foi feito |
|---|---|---|
| 3.2 rounds sem eliminação | **Procedente.** Um round sem eliminação só é reconhecido como tal quando termina; não tem instante de previsão no pós-abertura. | `scenario_data()` em `cs2_classification.py`: o pós-abertura usa só os **2.751** rounds com primeira eliminação; o pré-round, os 2.754. Classificação, análises complementares, ablação (toda na população de 2.751), comparações entre cenários, avaliação por campeonato e modelo de três variáveis refeitos. Texto: método, Apêndice C e notas das tabelas. |
| 3.3 séries 25 e 26 | **Não há duplicação.** Mesmo elenco, mas placares (13–6 e 16–14 contra 13–7 e 13–8), sequências de rounds e SHA-256 diferentes. | Teste novo: nenhum par de mapas com a mesma sequência de vencedores e o mesmo placar; nenhum SHA-256 repetido no manifesto. A validação por campeonato já isolava as duas séries no mesmo grupo. |
| 3.4 texto × tabelas | **Procedente.** O texto citava 75,1% e a tabela, 0,752. | Texto distingue média entre partições (tabela) e previsões reunidas (matriz de confusão). Novo `tests/test_monografia.py` + `tests/numeros_monografia.py`: confere 5 tabelas e 10 números-chave do texto contra `results/` (falha em 12 de 15 trechos na versão anterior do texto, ou seja, detecta divergências). |
| 3.5 equivalência | **Procedente.** | Contribuição reescrita ("desempenho preditivo semelhante, sem diferença estatisticamente detectável, confirmação independente ainda necessária"); resumo e abstract com "semelhante à do modelo com todas as variáveis"; "cresceu com o investimento" → "cresceu com o valor do equipamento disponível" (resumo, abstract, cap. 5). |
| 3.6 Benjamini-Hochberg | **Procedente.** | Cap. 2: o BH controla a FDR também sob certas dependências positivas (Benjamini e Yekutieli, 2001, *Ann. Statist.* 29(4):1165–1188, conferido no Crossref); o problema está nos valores-*p* de Fisher, que supõem rounds independentes. Limitação no cap. 6 reescrita. |

### Efeito nos números (pós-abertura, 2.751 rounds)

| Métrica | Antes (2.754) | Agora (2.751) |
|---|---|---|
| ROC-AUC média da logística (tabela) | 0,801 | 0,802 |
| Acurácia média da logística (tabela) | 0,752 | 0,752 |
| Acurácia nas previsões reunidas | 75,2% | 75,2% |
| Ganho pré-round → pós-abertura (mesma população) | 0,085 [0,072; 0,099] | 0,088 [0,074; 0,102] |
| Modelo de três variáveis | 0,805 | 0,805 |
| Importância da primeira eliminação (variável) | 0,133 | 0,141 |
| Logística ajustada − XGBoost ajustado | 0,003 [−0,001; 0,008] | 0,001 [−0,003; 0,006] |
| ECE da logística (hiperparâmetros fixos) | 0,024 (o menor) | 0,031 (o menor passou a ser o do XGBoost, 0,027) |

**Conclusões inalteradas.** Uma frase mudou de sentido: no pós-abertura, a logística segue com o menor Brier, mas não mais com o menor ECE; o texto foi ajustado.
