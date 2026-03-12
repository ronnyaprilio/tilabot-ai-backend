from sentence_transformers import SentenceTransformer
import faiss
import os
import pickle

embed_model = SentenceTransformer('all-MiniLM-L6-v2')

docs = []
for file in os.listdir('data'):
    if file.endswith('.txt'):
        with open(f'data/{file}', 'r', encoding='utf-8') as f:
            text = f.read()
            chunks = [text[i:i+500] for i in range(0, len(text), 500)]
            docs.extend(chunks)

embeddings = embed_model.encode(docs, convert_to_numpy=True)

dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)

faiss.write_index(index, 'embeddings/faiss.index')
with open('embeddings/docs.pkl', 'wb') as f:
    pickle.dump(docs, f)