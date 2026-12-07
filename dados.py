import csv
from pathlib import Path

RAIZ = Path(__file__).resolve().parent

IMAGENS = RAIZ / "PathoShift-CRC-images"
MANIFESTOS = IMAGENS / "manifests"

CLASSES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")


def ler_manifesto(nome):
    """Devolve as linhas de train.csv, validation.csv, robustness.csv ou labels.csv."""
    with open(MANIFESTOS / f"{nome}.csv", encoding="utf-8", newline="") as arquivo:
        return list(csv.DictReader(arquivo))


def caminho_da_imagem(linha, coluna="image_path"):
    return IMAGENS / linha[coluna]
