"""
Gera um CSV de predições no contrato do trabalho.
Treina no treino, prevê no manifesto pedido e grava
image_id,predicted_label,confidence.
"""
import csv
import sys

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dados import caminho_da_imagem, ler_manifesto
from models.features import caracteristicas
from models.perturbacoes import aplicar
from models.preprocess import carregar

SEED = 42


def carregar_features(prep, split):
    arquivo = np.load(f"outputs/features_{prep}_{split}.npz")
    return arquivo["X"], arquivo["y"]


def treinar(prep):
    X, y = carregar_features(prep, "train")
    modelo = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=SEED),
    )
    modelo.fit(X, y)
    return modelo


def features_da_robustez(prep):
    """Aplica a perturbação de cada linha e extrai as características."""
    preprocessar = carregar(prep)
    linhas = ler_manifesto("robustness")
    X = np.zeros((len(linhas), 263), dtype=np.float32)
    for i, linha in enumerate(linhas):
        imagem = cv2.imread(str(caminho_da_imagem(linha, "source_image_path")))
        if imagem is None:
            raise FileNotFoundError(linha["source_image_path"])
        perturbada = aplicar(imagem, linha["perturbation"],
                             linha["parameters"], linha["seed"])
        X[i] = caracteristicas(preprocessar(perturbada))
        if (i + 1) % 500 == 0:
            print(f"perturbando {i + 1}/{len(linhas)}", flush=True)
    return linhas, X


def escrever(caminho, linhas, modelo, X):
    probabilidades = modelo.predict_proba(X)
    classes = modelo.classes_
    with open(caminho, "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(["image_id", "predicted_label", "confidence"])
        for linha, probs in zip(linhas, probabilidades):
            indice = int(np.argmax(probs))
            escritor.writerow([linha["image_id"], classes[indice],
                               round(float(probs[indice]), 4)])


def main():
    prep = sys.argv[1]
    destino = sys.argv[2]
    robustez = "--robustez" in sys.argv

    modelo = treinar(prep)
    if robustez:
        linhas, X = features_da_robustez(prep)
    else:
        linhas = ler_manifesto("validation")
        X, _ = carregar_features(prep, "validation")

    escrever(destino, linhas, modelo, X)
    print(f"{len(linhas)} predições gravadas em {destino}")


if __name__ == "__main__":
    main()
