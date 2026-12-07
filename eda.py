""" Feito a mão """
from dados import ler_manifesto, caminho_da_imagem, CLASSES
import cv2
import matplotlib
import matplotlib.pyplot as plt
from collections import defaultdict
import numpy as np
import csv
from pathlib import Path

Path("outputs/eda").mkdir(parents=True, exist_ok=True)

matplotlib.use("Agg")

RAIZ = Path(__file__).resolve().parent
IMAGENS = RAIZ / "PathoShift-CRC-images"
MANIFESTOS = IMAGENS / "manifests"
CLASSES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
SEED = 15

por_classe = defaultdict(list)
linhas = ler_manifesto("train")

for linha in linhas:
    por_classe[linha["label"]].append(linha)

def estatisticas(bgr):
    cinza = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    b, g, r = bgr.reshape(-1, 3).mean(axis=0)
    db, dg, dr = bgr.reshape(-1, 3).std(axis=0)
    l, a, bb = lab.reshape(-1, 3).mean(axis=0)

    return {
        "B": b, "G": g, "R": r,
        "desvio_B": db, "desvio_G": dg, "desvio_R": dr,
        "L": l, "a": a - 128, "b": bb - 128,
        "saturacao": hsv[..., 1].mean(),
        "brilho": hsv[..., 2].mean(),
        "foco": cv2.Laplacian(cinza, cv2.CV_64F).var(),
        "fundo": ((hsv[..., 1] < 30) & (hsv[..., 2] > 200)).mean(),
    }


def legivel(d):
    return {k: round(float(v), 3) for k, v in d.items()}


# rng = np.random.default_rng(SEED)
# amostra = []
# for classe in CLASSES:
#     amostra += rng.choice(por_classe[classe], size=100, replace=False).tolist()

# # {'B': 240.938, 'G': 231.12, 'R': 233.005, ...}
# for classe in CLASSES:
#     linha = next(l for l in linhas if l["label"] == classe)
#     print(classe, legivel(estatisticas(cv2.imread(str(caminho_da_imagem(linha))))))


## Imagem por classes
fig, eixos = plt.subplots(3, 3, figsize=(9, 9))
for eixo, classe in zip(eixos.ravel(), CLASSES):
    da_classe = [l for l in linhas if l["label"] == classe]
    linha = da_classe[0]
    imagem = cv2.imread(str(caminho_da_imagem(linha)))
    eixo.imshow(cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB))
    eixo.set_title(classe)
    eixo.axis("off")

fig.tight_layout()
fig.savefig("outputs/eda/exemplos.png", dpi=110)


### Tabelas com as médias
with open("outputs/eda/medias.csv", "w", newline="", encoding="utf-8") as arquivo:
    escritor = csv.writer(arquivo)
    escritor.writerow(["classe", "L", "a", "b", "saturacao"])
    for classe in CLASSES:
        da_classe = [l for l in linhas if l["label"] == classe]
        linhas_classe = da_classe[:100]          # 100 primeiras
        valores = []
        for linha in linhas_classe:
            imagem = cv2.imread(str(caminho_da_imagem(linha)))
            lab = cv2.cvtColor(imagem, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(axis=0)
            hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)
            valores.append([lab[0], lab[1] - 128, lab[2] - 128, hsv[..., 1].mean()])
        media = np.mean(valores, axis=0)
        escritor.writerow([classe] + [round(float(x), 1) for x in media])