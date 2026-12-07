from collections import Counter

from sklearn.metrics import accuracy_score, f1_score

from dados import CLASSES, ler_manifesto

validacao = ler_manifesto("validation")
y_real = [l["label"] for l in validacao]
contagem = Counter(y_real)
mais_comum = contagem.most_common(1)[0][0]
y_previsto = [mais_comum] * len(y_real)

print(f"classe mais frequente na validação: {mais_comum} "
      f"({contagem[mais_comum]} de {len(y_real)})")
print(f"acurácia : {accuracy_score(y_real, y_previsto):.4f}")
print(f"F1-macro : {f1_score(y_real, y_previsto, average='macro', zero_division=0):.4f}")
print(f"acaso    : {1 / len(CLASSES):.4f} (1/{len(CLASSES)})")
