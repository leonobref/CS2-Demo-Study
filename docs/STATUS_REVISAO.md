# Status da revisão do TCC

Acompanha o plano de `docs/AUDITORIA_TCC.md` (Seção 7). Estados: CONCLUÍDO, PENDENTE, BLOQUEADO, AGUARDA AUTOR.

| Etapa | Estado | Resumo |
|---|---|---|
| 1. Correções no código | **CONCLUÍDO** (03/12/2026, não commitado) | 4 defeitos corrigidos, 12 testes novos, resultados regenerados |
| 2. Análises com dados existentes | PENDENTE | P1-02, P1-01, P1-06, P1-07, P2-02 (LOTO) |
| 3. Texto da monografia | PENDENTE | Inclui atualizar os números da Seção 1.4 abaixo |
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
