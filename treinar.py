"""
Compara conjuntos de características na VALIDAÇÃO.

    python treinar.py                # sem pré-processamento
    python treinar.py reinhard       # com normalização de Reinhard

"""
import csv
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_SETS = {
    "cor": slice(0, 7),
    "lbp": slice(7, 263),
    "corlbp": slice(0, 263),
}
SEED = 42


def carregar(prep, split):
    arquivo = np.load(f"outputs/features_{prep}_{split}.npz")
    return arquivo["X"], arquivo["y"]


def main():
    prep = sys.argv[1] if len(sys.argv) > 1 else "nenhum"
    X_treino, y_treino = carregar(prep, "train")
    X_validacao, y_validacao = carregar(prep, "validation")

    print(f"pré-processamento: {prep} | treino {X_treino.shape} | "
          f"validação {X_validacao.shape}\n")
    print(f"{'conjunto':10s} {'acurácia':>10s} {'F1-macro':>10s}")

    resultados = []
    for nome, colunas in FEATURE_SETS.items():
        modelo = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=SEED),
        )
        modelo.fit(X_treino[:, colunas], y_treino)
        predito = modelo.predict(X_validacao[:, colunas])

        acuracia = accuracy_score(y_validacao, predito)
        f1 = f1_score(y_validacao, predito, average="macro")
        print(f"{nome:10s} {acuracia:10.3f} {f1:10.3f}")
        resultados.append({"prep": prep, "conjunto": nome,
                           "acuracia": round(acuracia, 4), "f1_macro": round(f1, 4)})

    with open(f"outputs/treino_{prep}.csv", "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo,
                                  fieldnames=["prep", "conjunto", "acuracia", "f1_macro"])
        escritor.writeheader()
        escritor.writerows(resultados)


if __name__ == "__main__":
    main()
