# PathoShift-CRC — Classificação de tecido colorretal com normalização de cor

**Autor:** Lohan Vieira  
**Disciplina:** Processamento de Imagens — UFRRJ  
**Data:** 08/12/2026  
**Repositório:** https://github.com/Lohannz/pathoshift-crc

Trabalho final de Processamento de Imagens (UFRRJ). Classifica tiles de
histopatologia colorretal em **9 classes** (`ADI, BACK, DEB, LYM, MUC, MUS,
NORM, STR, TUM`) e investiga se a **normalização de cor de Reinhard** torna o
classificador mais robusto a perturbações de imagem.

## Entrega

O código completo está no GitHub: **https://github.com/Lohannz/pathoshift-crc**

O zip de entrega contém:

| Arquivo | Conteúdo |
|---|---|
| `README.md` | este arquivo |
| `Relatorio.pdf` | relatório final, 5 páginas |
| `requirements.txt` | dependências do pipeline |
| `predictions_validation.csv` | 2.250 predições na validação |
| `predictions_robustness.csv` | 2.250 predições na robustez |

As predições seguem o contrato `image_id,predicted_label,confidence`, em UTF-8,
sem índice. Os `image_id` são os dos manifestos correspondentes; na robustez,
usam o prefixo `robust_`. A `confidence` é a probabilidade da classe predita,
entre 0 e 1.

## Dados

O pacote oficial `PathoShift-CRC-images/` (não versionado) contém:

- `NCT-CRC-HE-100K-NONORM/` — 11.250 imagens TIFF 224x224 RGB;
- `manifests/train.csv` — 9.000 imagens (1.000 por classe), para treino;
- `manifests/validation.csv` — 2.250 imagens (250 por classe), para escolha;
- `manifests/robustness.csv` — 2.250 perturbações determinísticas da validação;
- `manifests/labels.csv` — rótulos de treino e validação;
- `evaluate_pathoshift_crc.mjs` — avaliador oficial (Node.js >= 18).

Os caminhos dos manifestos são relativos a `PathoShift-CRC-images/`.

## Requisitos

Python 3.14 (testado em Windows 10) e as versões de `requirements.txt`:

```powershell
pip install -r requirements.txt
```

Opcional, só para rodar o avaliador oficial: Node.js >= 18.

## Como reproduzir

Execute na raiz do projeto, nesta ordem:

```powershell
python verificar.py          # 24 checagens de integridade dos dados
python eda.py                # análise inicial -> outputs/eda/
python baseline_trivial.py   # piso: sempre a classe mais frequente

python referencia.py         # cor de referência (só treino) -> outputs/referencia_lab.npz
python extrair.py nenhum     # features sem normalização
python extrair.py reinhard   # features com normalização de Reinhard
python treinar.py nenhum     # compara cor / lbp / cor+lbp na validação
python treinar.py reinhard

python prever.py reinhard outputs/predictions_validation.csv
python prever.py reinhard outputs/predictions_robustness.csv --robustez
```

Avaliação oficial:

```powershell
node PathoShift-CRC-images/evaluate_pathoshift_crc.mjs `
  --manifest PathoShift-CRC-images/manifests/validation.csv `
  --predictions outputs/predictions_validation.csv `
  --output outputs/metricas_reinhard_validacao.json

node PathoShift-CRC-images/evaluate_pathoshift_crc.mjs `
  --manifest PathoShift-CRC-images/manifests/robustness.csv `
  --predictions outputs/predictions_robustness.csv `
  --output outputs/metricas_reinhard_robustez.json
```

Análise:

```powershell
python analisar_robustez.py outputs/predictions_robustness.csv
python analisar_erros.py
python figuras_erro.py       # figuras de acertos e erros
python ablation_robustez.py  # ablação cor/LBP na robustez
```

## Configuração principal

- **Seed:** 42 (referência de cor, treino e ruído).
- **Features (263):** 7 de cor (média e desvio de R, G, B e saturação) +
  256 de LBP 3x3 em escala de cinza.
- **Classificador:** `StandardScaler` + `LogisticRegression(max_iter=2000)`.
- **Baseline:** mesmo classificador, pré-processamento `nenhum`.
- **Proposta:** normalização de Reinhard em LAB, referência calculada com 500
  imagens **apenas do treino**.
- **Avaliação:** F1-macro e acurácia pelo avaliador oficial.
- **Hardware, versões e tempos:** registrados em `execucao.json`.

## Resultados principais (F1-macro)

| Configuração | Validação | Robustez | Queda |
|---|---:|---:|---:|
| baseline (sem normalizar) | 0,860 | 0,459 | −0,400 |
| proposta (Reinhard) | 0,819 | 0,495 | −0,324 |

O ganho da proposta aparece em **brilho/contraste** (F1 0,493 → 0,620), que é
justamente a perturbação que a normalização de cor combate.

## Robustez por perturbação

| Perturbação | Sem normalizar | Reinhard | Diferença |
|---|---:|---:|---:|
| Brilho/contraste | 0,493 | 0,620 | +0,127 |
| Desfoque gaussiano | 0,512 | 0,553 | +0,041 |
| Ruído gaussiano | 0,026 | 0,088 | +0,062 |
| JPEG (q = 35) | 0,609 | 0,602 | −0,007 |

## Ablação na validação limpa

| Features | Sem normalizar | Reinhard | Diferença |
|---|---:|---:|---:|
| Cor (7) | 0,708 | 0,603 | −0,105 |
| LBP (256) | 0,770 | 0,764 | −0,006 |
| Cor + LBP (263) | 0,860 | 0,819 | −0,041 |

O efeito da normalização está quase todo na cor: −0,105; o LBP quase não muda:
−0,006. Na robustez, a perda do LBP é 0,384 (sem normalizar) e 0,351
(Reinhard), contra 0,106 e 0,144 da cor isolada — a textura é o principal
gargalo.

## Predições

Os arquivos finais estão em `outputs/`:

- `outputs/predictions_validation.csv` — 2.250 linhas, IDs de `validation.csv`;
- `outputs/predictions_robustness.csv` — 2.250 linhas, IDs de `robustness.csv`
  (prefixo `robust_`).

Contrato: `image_id,predicted_label,confidence`, UTF-8, sem índice, com
`confidence` entre 0 e 1. Cada arquivo tem 2.250 IDs únicos.

## Análise de erros

- **BACK vira sorvedouro:** 747 previsões para 250 imagens reais; 502 dos
  1.114 erros (45%) vão para BACK. O recall é 0,98, mas a precisão é 0,33.
- **Ruído quebra a textura:** o F1 cai para 0,088 com Reinhard. O LBP compara
  vizinhos; ruído desfaz os empates das regiões planas, e o código 255 deixa
  de aparecer.
- **Piores classes sob perturbação (F1 absoluto):** NORM (0,359), TUM (0,379)
  e MUS (0,427).

## Estrutura do repositório

```
dados.py                 leitura dos manifestos e caminhos
verificar.py             24 checagens de integridade
eda.py                   análise exploratória -> outputs/eda/
baseline_trivial.py      piso (classe mais frequente)
referencia.py            referência de cor do Reinhard
execucao.json            hardware, versões, seed e tempos
extrair.py               imagem -> tabela de features (.npz)
treinar.py               compara conjuntos de features
prever.py                gera os CSVs de predição
analisar_robustez.py     quebra a robustez por perturbação
analisar_erros.py        F1 por classe, matriz de confusão, confusões
figuras_erro.py          figuras de acertos e erros
ablation_robustez.py     ablação cor/LBP na robustez
models/lbp.py            LBP 3x3 com autoteste
models/features.py       263 features (cor + LBP)
models/preprocess.py     nenhum / padronizar / reinhard
models/perturbacoes.py   as 4 perturbações do robustness.csv
outputs/                 artefatos gerados (métricas, predições, figuras, EDA)
```

## Limitações

- A fórmula exata das perturbações não é dada no kit; `models/perturbacoes.py`
  é a implementação de referência deste trabalho e está documentada no relatório.
- `robustness.csv` reutiliza as imagens da validação, então a queda mede o
  efeito da perturbação, não generalização para dados novos.
- O dataset não traz identificação de paciente; não há validação clínica.
- O ruído gaussiano derruba o LBP porque ele quebra os empates das regiões
  planas (o código 255 do LBP); isso é discutido na análise de erros.
- Os resultados vêm de uma execução, sem intervalo de confiança nem teste
  estatístico.

## Uso de IA generativa

Ferramentas de IA foram usadas como apoio de programação, depuração e redação.
Todos os resultados foram gerados executando o código localmente e conferidos
com o avaliador oficial. A seção **AI-Assisted Engineering** do relatório
detalha esse uso.
