# PathoShift-CRC — Classificação de tecido colorretal com normalização de cor

Trabalho final de Processamento de Imagens (UFRRJ). Autor: Lohan Vieira.
Classifica tiles de
histopatologia colorretal em **9 classes** (`ADI, BACK, DEB, LYM, MUC, MUS,
NORM, STR, TUM`) e investiga se a **normalização de cor de Reinhard** torna o
classificador mais robusto a perturbações de imagem.

## Dados

O pacote oficial `PathoShift-CRC-images/` (não versionado) contém:

- `NCT-CRC-HE-100K-NONORM/` — 11.250 imagens TIFF 224x224 RGB;
- `manifests/train.csv` — 9.000 imagens (1.000 por classe), para treino;
- `manifests/validation.csv` — 2.250 imagens (250 por classe), para escolha;
- `manifests/robustness.csv` — 2.250 perturbações determinísticas da validação;
- `manifests/labels.csv` — rótulos de treino e validação;
- `evaluate_pathoshift_crc.mjs` — avaliador oficial (Node.js >= 18).

Os caminhos dos manifestos
são relativos a `PathoShift-CRC-images/`.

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
| baseline (sem normalizar) | 0,860 | 0,459 | -0,400 |
| proposta (Reinhard) | 0,819 | 0,495 | -0,324 |

O ganho da proposta aparece em **brilho/contraste** (F1 0,493 -> 0,620), que é
justamente a perturbação que a normalização de cor combate.

Na ablação da robustez, o LBP isolado perde 0,384 (sem normalizar) e 0,351
(Reinhard), contra 0,106 e 0,144 da cor isolada — a textura é o principal
gargalo.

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
outputs/                 artefatos gerados (incluídos na entrega)
```

## Limitações

- A fórmula exata das perturbações não é dada no kit; `models/perturbacoes.py`
  é a implementação de referência deste trabalho e está documentada no relatório.
- `robustness.csv` reutiliza as imagens da validação, então a queda mede o
  efeito da perturbação, não generalização para dados novos.
- O dataset não traz identificação de paciente; não há validação clínica.
- O ruído gaussiano derruba o LBP porque ele quebra os empates das regiões
  planas (o código 255 do LBP); isso é discutido na análise de erros.

## Uso de IA generativa

Ferramentas de IA foram usadas como apoio de programação, depuração e redação.
Todos os resultados foram gerados executando o código localmente e conferidos
com o avaliador oficial. A seção **AI-Assisted Engineering** do relatório
detalha esse uso.
