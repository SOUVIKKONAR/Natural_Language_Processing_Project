from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

documents = [
    "I love machine learning",
    "Artificial intelligence is the future",
    "Deep learning models are powerful",
    "Cricket is a popular sport",
    "Python is widely used for AI"
]

model = SentenceTransformer('all-MiniLM-L6-v2')

doc_embeddings = model.encode(documents)

query = "sports game"
query_embedding = model.encode([query])

scores = cosine_similarity(query_embedding, doc_embeddings)[0]

ranked_indices = np.argsort(scores)[::-1]
ranked_docs = [documents[i] for i in ranked_indices]
ranked_scores = scores[ranked_indices]

for doc, score in zip(ranked_docs, ranked_scores):
    print(f"{doc} --> {score:.4f}")
    
threshold = 0.5
retrieved_relevance = [1 if s >= threshold else 0 for s in ranked_scores]

print(retrieved_relevance)

actual_relevant_docs = [
    "I love machine learning",
    "Artificial intelligence is the future",
    "Python is widely used for AI"
]

# Convert to binary relevance based on ranked results
actual_relevance = [1 if doc in actual_relevant_docs else 0 for doc in ranked_docs]

print(actual_relevance)

tp = sum(1 for r, a in zip(retrieved_relevance, actual_relevance) if r == 1 and a == 1)
fp = sum(1 for r, a in zip(retrieved_relevance, actual_relevance) if r == 1 and a == 0)

precision = tp / (tp + fp) if (tp + fp) > 0 else 0
print("Precision:", round(precision, 2))

fn = sum(1 for r, a in zip(retrieved_relevance, actual_relevance) if r == 0 and a == 1)

recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

print("Recall:", round(recall, 2))
print("F1 Score:", round(f1, 2))

mrr = 0
for i, rel in enumerate(actual_relevance):
    if rel == 1:
        mrr = 1 / (i + 1)
        break

print("MRR:", round(mrr, 2))