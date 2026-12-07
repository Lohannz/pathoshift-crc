"""
Quebra o resultado da robustez por tipo de perturbação.

    python analisar_robustez.py outputs/predictions_robustness.csv

Serve para responder: a queda veio toda de uma perturbação só, ou todas
atacaram igual? A resposta muda a interpretação do relatório.
"""
import csv
import sys
from collections import defaultdict

from sklearn.metrics import accuracy_score, f1_score

from dados import ler_manifesto

predicoes = {}
with open(sys.argv[1], encoding="utf-8") as arquivo:
    for linha in csv.DictReader(arquivo):
        predicoes[linha["image_id"]] = linha["predicted_label"]

linhas = ler_manifesto("robustness")
por_perturbacao = defaultdict(lambda: {"real": [], "previsto": []})
for linha in linhas:
    grupo = por_perturbacao[linha["perturbation"]]
    grupo["real"].append(linha["label"])
    grupo["previsto"].append(predicoes[linha["image_id"]])

print(f"arquivo: {sys.argv[1]}")
print(f"{'perturbação':22s} {'n':>5s} {'acurácia':>10s} {'F1-macro':>10s}")
for nome in sorted(por_perturbacao):
    grupo = por_perturbacao[nome]
    print(f"{nome:22s} {len(grupo['real']):5d} "
          f"{accuracy_score(grupo['real'], grupo['previsto']):10.3f} "
          f"{f1_score(grupo['real'], grupo['previsto'], average='macro'):10.3f}")
