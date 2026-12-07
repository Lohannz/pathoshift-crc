"""
Análise de erros a partir dos JSONs do avaliador oficial.

    python analisar_erros.py

Lê outputs/metricas_*.json e imprime:
  - F1 por classe na validação e na robustez (configuração final: reinhard);
  - a matriz de confusão da robustez em forma de tabela;
  - os pares (real -> previsto) que mais se confundem.
"""
import json

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def carregar(nome):
    with open(f"outputs/metricas_{nome}.json", encoding="utf-8") as arquivo:
        return json.load(arquivo)


validacao = carregar("reinhard_validacao")
robustez = carregar("reinhard_robustez")

print("F1 por classe (configuração final: reinhard)\n")
print(f"{'classe':6s} {'validação':>10s} {'robustez':>10s} {'queda':>8s}")
for classe in CLASSES:
    f1_val = validacao["by_class"][classe]["f1"]
    f1_rob = robustez["by_class"][classe]["f1"]
    print(f"{classe:6s} {f1_val:10.3f} {f1_rob:10.3f} {f1_rob - f1_val:+8.3f}")

print("\nMatriz de confusão na robustez (linhas = real, colunas = previsto)")
print("        " + " ".join(f"{c:>5s}" for c in CLASSES))
for real in CLASSES:
    linha = robustez["confusion_matrix"][real]
    print(f"{real:6s}  " + " ".join(f"{linha[previsto]:5d}" for previsto in CLASSES))

print("\nErros mais comuns na robustez")
pares = []
for real in CLASSES:
    for previsto in CLASSES:
        if real != previsto:
            n = robustez["confusion_matrix"][real][previsto]
            if n:
                pares.append((n, real, previsto))
for n, real, previsto in sorted(pares, reverse=True)[:10]:
    print(f"  {real} -> {previsto}: {n}")
