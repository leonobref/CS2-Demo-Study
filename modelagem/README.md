# TCC 2 — Modelagem (etapa 5)

Módulos da pasta `modelagem/`. Rode os comandos a partir da raiz do projeto:

| Arquivo | Função |
|---|---|
| `cs2_model_data.py` | Monta o dataset por round (alvo `t_win`) e por lado (cestas para regras) direto do `cs2.db` |
| `cs2_classification.py` | Dummy, Regressão Logística, Árvore de Decisão, Random Forest e XGBoost, com validação cruzada agrupada por série |
| `cs2_robustness.py` | Ablação, intervalos por série, calibração, importância por grupo, ajuste aninhado e avaliação por equipe |
| `cs2_complementos.py` | Métricas por classe e por limiar, validação deixando um campeonato de fora, coeficientes e cenários do modelo de três variáveis |
| `cs2_rules.py` | Apriori / FP-Growth com consequente fixo no resultado do round, poda de redundância e teste de Fisher com correção de Benjamini-Hochberg |

## Instalação

```bash
pip install scikit-learn xgboost mlxtend scipy matplotlib
```

## Execução

```bash
# 1. Gera os datasets (opcional, mas permite inspecionar antes de modelar)
python modelagem/cs2_model_data.py cs2.db --output datasets/

# 2. Classificação (~10 min com importância por permutação; --perm-repeats 0 para teste rápido)
python modelagem/cs2_classification.py --csv datasets/model_rounds.csv --output results/classificacao

# 3. Análises complementares (ablação, IC, calibração, ajuste; ~8 min, --skip-tuning para rápido)
python modelagem/cs2_robustness.py --csv datasets/model_rounds.csv --output results/robustez

# 4. Desempenho por classe e limiar, validação por campeonato, modelo de três variáveis (~30 s)
python modelagem/cs2_complementos.py --csv datasets/model_rounds.csv --output results/complementos

# 5. Matrizes de confronto econômico, sensibilidade dos cortes, comprado × trazido (~10 s)
python analise/cs2_economia.py --db cs2.db --csv datasets/model_rounds.csv --output results/economia

# 6. Granadas em janelas fixas de 10, 20 e 30 s (~15 s)
python modelagem/cs2_granadas_janela.py --db cs2.db --csv datasets/model_rounds.csv --output results/granadas_janela

# 7. Regras de associação
python modelagem/cs2_rules.py --csv datasets/model_rounds.csv --output results/regras
python modelagem/cs2_rules.py --csv datasets/model_rounds.csv --lado T  --output results/regras_T
python modelagem/cs2_rules.py --csv datasets/model_rounds.csv --lado CT --output results/regras_CT
```

## Decisões que precisam aparecer no texto

1. **Dois cenários de variáveis.** `pre` usa só o que se sabe no fim do freeze time
   (economia, placar, mapa, round anterior). `full` acrescenta a abertura do round
   (lado do opening kill, tempo até ele, granadas usadas antes dele). Total de kills,
   sobreviventes e motivo da vitória nunca entram: definem o resultado (vazamento).
2. **Validação agrupada por série.** `StratifiedGroupKFold` mantém todos os rounds de
   uma mesma série MD3/MD5 no mesmo fold. A série é a pasta do confronto
   (sem pasta, o nome da demo); `--group match` agrupa por mapa.
3. **Linha de base.** O Dummy mostra o desempenho de quem sempre chuta a classe
   majoritária; os modelos devem ser lidos em relação a ele.
4. **Importância por permutação** calculada nos folds de teste (não nos de treino).
   Variáveis correlacionadas dividem a importância entre si; leia em conjunto.
5. **Regras de associação.** Cada round gera duas cestas (T e CT). Regras mais longas
   só são mantidas se ganharem ao menos 2 p.p. de confiança sobre uma regra mais
   simples. O p-valor ajustado considera
   todos os candidatos testados, não só as regras que passaram nos filtros.

## Como os dados chegam ao modelo

- `economy.money_start` é o dinheiro em caixa no início do round e `equip_start` o
  equipamento trazido do round anterior. A feature econômica principal segue sendo
  `equip_value`.
- `rounds.t_score`/`ct_score` são o placar da equipe em cada lado **após** o round. O
  modelo usa o placar **antes** do round, reconstruído pelo elenco.
- Opening kill: primeira kill em adversário até a decisão do round. Suicídio, queda,
  C4 e fogo amigo não contam.
- Molotovs vêm do evento `Inferno` (molotov e incendiária).
- `t_util_pre`/`ct_util_pre` ficam no CSV, mas fora dos modelos: são somas exatas das
  quatro granadas.
- Pistol (rounds 1 e 13) é categoria de compra própria, separada de eco e force. Por isso
  `is_pistol` fica fora dos modelos e as regras usam `compra=pistol`.
- A classificação aborta se houver variável constante (`--allow-constant` ignora).
- A coluna `robusta` das regras exige p ajustado < 0,05 **e** IC 95% do lift, por
  bootstrap de séries, acima de 1.
