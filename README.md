# 🔍 Semantic Document Retrieval using Sentence Transformers

A simple Natural Language Processing (NLP) project that demonstrates **semantic document retrieval** using **Sentence Transformers** and **cosine similarity**. The project encodes documents and user queries into dense vector embeddings, retrieves the most semantically relevant documents, and evaluates the retrieval performance using common Information Retrieval (IR) metrics.

---

## 📌 Project Overview

Traditional keyword-based search relies on exact word matching, often failing to capture the actual meaning of a query. This project uses **Sentence-BERT (SBERT)** to generate semantic embeddings, allowing retrieval based on contextual meaning rather than keywords.

The workflow includes:

- Generating sentence embeddings for documents.
- Encoding user queries.
- Calculating cosine similarity.
- Ranking documents based on semantic similarity.
- Evaluating retrieval performance using Precision, Recall, F1-Score, and Mean Reciprocal Rank (MRR).

---

## 🚀 Features

- Semantic document retrieval using Sentence Transformers
- Dense vector embeddings with SBERT
- Cosine similarity-based ranking
- Document relevance thresholding
- Retrieval evaluation using:
  - Precision
  - Recall
  - F1 Score
  - Mean Reciprocal Rank (MRR)
- Easy to extend with custom datasets

---

## 🛠️ Technologies Used

- Python 3
- Sentence Transformers
- Hugging Face Transformers
- Scikit-learn
- NumPy

---

## 📂 Project Structure

```
Semantic-Document-Retrieval/
│
├── semantic_retrieval.py     # Main implementation
├── README.md                 # Project documentation
└── requirements.txt          # Project dependencies
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/semantic-document-retrieval.git
```

Navigate into the project directory:

```bash
cd semantic-document-retrieval
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install sentence-transformers scikit-learn numpy
```

---

## ▶️ Running the Project

Execute the Python script:

```bash
python semantic_retrieval.py
```

---

## 📖 How It Works

### 1. Create Document Collection

A small collection of sample documents is created.

```python
documents = [
    "I love machine learning",
    "Artificial intelligence is the future",
    "Deep learning models are powerful",
    "Cricket is a popular sport",
    "Python is widely used for AI"
]
```

---

### 2. Load Pre-trained Sentence Transformer

The project uses the lightweight and efficient SBERT model:

```
all-MiniLM-L6-v2
```

This model converts sentences into dense semantic embeddings.

---

### 3. Encode Documents

Each document is transformed into a high-dimensional embedding vector.

```python
doc_embeddings = model.encode(documents)
```

---

### 4. Encode User Query

Example query:

```
sports game
```

The query is encoded using the same embedding model.

---

### 5. Compute Cosine Similarity

Cosine similarity measures semantic closeness between the query embedding and each document embedding.

```python
scores = cosine_similarity(query_embedding, doc_embeddings)
```

---

### 6. Rank Documents

Documents are sorted from highest similarity score to lowest.

Example output:

```
Cricket is a popular sport  --> 0.71
Python is widely used for AI --> 0.35
Deep learning models are powerful --> 0.31
Artificial intelligence is the future --> 0.28
I love machine learning --> 0.22
```

*(Scores may vary depending on the model version.)*

---

### 7. Evaluate Retrieval Performance

The project computes several Information Retrieval metrics.

#### Precision

Measures the proportion of retrieved documents that are actually relevant.

```
Precision = TP / (TP + FP)
```

---

#### Recall

Measures how many relevant documents were successfully retrieved.

```
Recall = TP / (TP + FN)
```

---

#### F1 Score

The harmonic mean of Precision and Recall.

```
F1 = 2 × Precision × Recall / (Precision + Recall)
```

---

#### Mean Reciprocal Rank (MRR)

Evaluates how early the first relevant document appears in the ranked results.

```
MRR = 1 / Rank of First Relevant Document
```

---

## 📊 Example Output

```
Cricket is a popular sport --> 0.71
Python is widely used for AI --> 0.35
Deep learning models are powerful --> 0.31
Artificial intelligence is the future --> 0.28
I love machine learning --> 0.22

Retrieved Relevance:
[1, 0, 0, 0, 0]

Actual Relevance:
[0, 1, 0, 1, 1]

Precision: 0.00
Recall: 0.00
F1 Score: 0.00
MRR: 0.50
```

> **Note:** Results depend on the selected query, similarity threshold, and relevance labels.

---

## 📈 Future Improvements

- Support large document collections
- Top-K document retrieval
- FAISS vector database integration
- ChromaDB integration
- Hybrid Search (BM25 + Dense Retrieval)
- RAG (Retrieval-Augmented Generation)
- Interactive web interface using Streamlit
- Support PDF and text document indexing

---

## 🎯 Learning Outcomes

Through this project, you will understand:

- Sentence embeddings
- Semantic search
- Dense vector representations
- Cosine similarity
- Information Retrieval evaluation
- Precision, Recall, F1 Score
- Mean Reciprocal Rank (MRR)
- Sentence-BERT (SBERT)

---

## 📚 References

- Sentence Transformers Documentation
- Hugging Face Transformers
- Scikit-learn Documentation
- SBERT Research Paper
- Information Retrieval Evaluation Metrics

---

## 👨‍💻 Author

**Souvik Konar**

Aspiring AI & Full Stack Developer

- Python
- NLP
- Machine Learning
- Deep Learning
- Generative AI
