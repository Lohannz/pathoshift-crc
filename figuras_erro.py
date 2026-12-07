"""
Figuras de acertos e erros para a análise de erros do relatório.

Só lê algumas dezenas de imagens — não abre o dataset em lote.
"""
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage

from dados import caminho_da_imagem, ler_manifesto
from models.perturbacoes import aplicar

Path("outputs/figuras").mkdir(parents=True, exist_ok=True)


def ler_predicoes(caminho):
    with open(caminho, encoding="utf-8") as arquivo:
        return {linha["image_id"]: (linha["predicted_label"], float(linha["confidence"]))
                for linha in csv.DictReader(arquivo)}


def salvar_grade(exemplos, caminho, titulo, colunas=3):
    """exemplos: lista de (imagem_bgr, texto)."""
    linhas = (len(exemplos) + colunas - 1) // colunas
    fig, eixos = plt.subplots(linhas, colunas, figsize=(3.2 * colunas, 3.2 * linhas))
    for eixo in eixos.ravel():
        eixo.axis("off")
    for eixo, (imagem, texto) in zip(eixos.ravel(), exemplos):
        eixo.imshow(cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB))
        eixo.set_title(texto, fontsize=9)
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(caminho, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- validação
pred_validacao = ler_predicoes("outputs/predictions_validation.csv")
validacao = ler_manifesto("validation")

acerto_por_classe = {}
erro_por_classe = {}
for linha in validacao:
    pred, conf = pred_validacao[linha["image_id"]]
    destino = acerto_por_classe if pred == linha["label"] else erro_por_classe
    destino.setdefault(linha["label"], (linha, pred, conf))

acertos = []
for classe in sorted(acerto_por_classe):
    linha, pred, conf = acerto_por_classe[classe]
    imagem = cv2.imread(str(caminho_da_imagem(linha)))
    acertos.append((imagem, f"{classe} (conf {conf:.2f})"))

erros = []
for classe in sorted(erro_por_classe):
    linha, pred, conf = erro_por_classe[classe]
    imagem = cv2.imread(str(caminho_da_imagem(linha)))
    erros.append((imagem, f"{classe} -> {pred} (conf {conf:.2f})"))

salvar_grade(acertos, "outputs/figuras/acertos_validacao.png",
             "Acertos na validação (1 exemplo por classe)")
salvar_grade(erros, "outputs/figuras/erros_validacao.png",
             "Erros na validação (1 exemplo por classe)")

# ---------------------------------------------------------------- robustez
pred_robustez = ler_predicoes("outputs/predictions_robustness.csv")
robustez = ler_manifesto("robustness")

por_perturbacao = {}
for linha in robustez:
    pred, conf = pred_robustez[linha["image_id"]]
    if pred != linha["label"]:
        por_perturbacao.setdefault(linha["perturbation"], []).append((linha, pred, conf))

exemplos_robustez = []
for perturbacao in sorted(por_perturbacao):
    for linha, pred, conf in por_perturbacao[perturbacao][:2]:
        original = cv2.imread(str(caminho_da_imagem(linha, "source_image_path")))
        perturbada = aplicar(original, linha["perturbation"],
                             linha["parameters"], linha["seed"])
        exemplos_robustez.append(
            (perturbada, f"{linha['label']} -> {pred}\n{perturbacao} (conf {conf:.2f})"))

salvar_grade(exemplos_robustez, "outputs/figuras/erros_robustez.png",
             "Erros na robustez (2 por perturbação)", colunas=4)

# Figura 1 do relatório: acertos e erros lado a lado.
acertos = PILImage.open("outputs/figuras/acertos_validacao.png").convert("RGB")
erros = PILImage.open("outputs/figuras/erros_validacao.png").convert("RGB")
combinada = PILImage.new(
    "RGB", (acertos.width + 40 + erros.width, max(acertos.height, erros.height)), "white")
combinada.paste(acertos, (0, 0))
combinada.paste(erros, (acertos.width + 40, 0))
combinada.save("outputs/figuras/figura1_validacao.png")

print("figuras gravadas em outputs/figuras/")
