# Verifica se as informações dos manifestos e dos dados estão corretas (numero de classes, quantidades de imagens etc).
import sys
from collections import Counter
import cv2
from dados import CLASSES, caminho_da_imagem, ler_manifesto

# Confere se os dados são o que o enunciado
falhas = []


def checar(condicao, descricao, detalhe=""):
    print(f"[{'OK  ' if condicao else 'FALHA'}] {descricao}"
          + (f" — {detalhe}" if detalhe else ""))
    if not condicao:
        falhas.append(descricao)


treino = ler_manifesto("train")
validacao = ler_manifesto("validation")
robustez = ler_manifesto("robustness")
rotulos = ler_manifesto("labels")

print(f"linhas: train={len(treino)} validation={len(validacao)} "
      f"robustness={len(robustez)} labels={len(rotulos)}\n")

# tamanho
checar(len(treino) == 9000, "train.csv tem 9.000 linhas", str(len(treino)))
checar(len(validacao) == 2250, "validation.csv tem 2.250 linhas", str(len(validacao)))
checar(len(robustez) == 2250, "robustness.csv tem 2.250 linhas", str(len(robustez)))

# classes e balanço
por_classe_treino = Counter(l["label"] for l in treino)
por_classe_validacao = Counter(l["label"] for l in validacao)
checar(set(por_classe_treino) == set(CLASSES),
       "train.csv tem exatamente as 9 classes", str(sorted(por_classe_treino)))
checar(set(por_classe_treino.values()) == {1000},
       "1.000 imagens por classe no treino", str(sorted(por_classe_treino.values())))
checar(set(por_classe_validacao.values()) == {250},
       "250 imagens por classe na validação", str(sorted(por_classe_validacao.values())))

# unicidade e sobreposição
ids_treino = [l["image_id"] for l in treino]
ids_validacao = [l["image_id"] for l in validacao]
checar(len(set(ids_treino)) == len(ids_treino), "image_id único no treino")
checar(len(set(ids_validacao)) == len(ids_validacao), "image_id único na validação")
checar(not set(ids_treino) & set(ids_validacao),
       "treino e validação não compartilham image_id")

caminhos_treino = {l["image_path"] for l in treino}
caminhos_validacao = {l["image_path"] for l in validacao}
checar(not caminhos_treino & caminhos_validacao,
       "treino e validação não compartilham imagem",
       f"{len(caminhos_treino & caminhos_validacao)} em comum")

# labels.csv coerente
rotulo_por_id = {l["image_id"]: l["label"] for l in rotulos}
checar(len(rotulo_por_id) == 11250, "labels.csv cobre as 11.250 imagens",
       str(len(rotulo_por_id)))
checar(all(rotulo_por_id.get(l["image_id"]) == l["label"] for l in treino + validacao),
       "rótulos de labels.csv iguais aos dos manifestos")

# robustez
fontes = [l["source_image_id"] for l in robustez]
checar(len(set(fontes)) == len(fontes), "cada imagem de validação é perturbada 1 vez",
       f"{len(fontes)} linhas, {len(set(fontes))} fontes")
checar(set(fontes) == set(ids_validacao), "as fontes da robustez são a validação")
checar(all(l["image_id"].startswith("robust_") for l in robustez),
       "image_id da robustez tem prefixo robust_")
checar(all(rotulo_por_id.get(l["source_image_id"]) == l["label"] for l in robustez),
       "rótulos da robustez iguais aos da validação")

contagem_perturbacao = Counter(l["perturbation"] for l in robustez)
checar(set(contagem_perturbacao) == {"brightness_contrast", "jpeg",
                                     "gaussian_blur", "gaussian_noise"},
       "as 4 perturbações esperadas aparecem", str(dict(contagem_perturbacao)))
checar(max(contagem_perturbacao.values()) - min(contagem_perturbacao.values()) <= 1,
       "perturbações equilibradas", str(dict(contagem_perturbacao)))

for perturbacao in sorted(contagem_perturbacao):
    parametros = {l["parameters"] for l in robustez
                  if l["perturbation"] == perturbacao}
    checar(len(parametros) == 1, f"parâmetros constantes em {perturbacao}",
           str(parametros))

# arquivos no disco
faltando = [l["image_path"] for l in treino + validacao
            if not caminho_da_imagem(l).exists()]
checar(not faltando, "todas as 11.250 imagens do manifesto existem em disco",
       f"{len(faltando)} faltando")

# Amostra estratificada: 30 imagens lidas de verdade (cabeçalho + pixels).
amostra = [treino[i] for i in range(0, len(treino), 300)]
formatos = Counter()
for linha in amostra:
    imagem = cv2.imread(str(caminho_da_imagem(linha)), cv2.IMREAD_COLOR)
    formatos[None if imagem is None else imagem.shape] += 1
checar(list(formatos) == [(224, 224, 3)],
       "amostra de 30 imagens lida como 224x224x3", str(dict(formatos)))

print()
if falhas:
    print(f"{len(falhas)} checagem(ns) falharam:")
    for f in falhas:
        print(f"  - {f}")
    sys.exit(1)

print("Todas as checagens passaram. Os manifestos são confiáveis.")
