# app/vectoriser.py
import os
from langchain.text_splitter import CharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ----------------- CONFIG -----------------
DATA_FOLDER = "data"
KB_FOLDER = os.path.join(DATA_FOLDER, "kb")
CHROMA_DIR = "chroma_db"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# ----------------- Charger KB -----------------
def load_kb_texts(kb_folder=KB_FOLDER):
    texts = []
    for filename in os.listdir(kb_folder):
        if filename.endswith(".txt"):
            path = os.path.join(kb_folder, filename)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    texts.append(content)
    return texts

# ----------------- Créer vecteurs et persister ChromaDB -----------------
def create_vectordb():
    print("📚 Chargement de la base de connaissances...")
    kb_texts = load_kb_texts()
    if not kb_texts:
        print("⚠️ Aucun fichier texte trouvé dans le dossier KB !")
        return None

    # Diviser en petits morceaux
    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    kb_chunks = []
    for t in kb_texts:
        kb_chunks.extend(splitter.split_text(t))

    print(f"📝 {len(kb_chunks)} chunks créés à partir des fichiers KB.")

    # Embeddings
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)

    # Création et sauvegarde ChromaDB
    vectordb = Chroma.from_texts(
        kb_chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )

    vectordb.persist()
    print(f"✅ Vectorisation terminée et sauvegardée dans '{CHROMA_DIR}/'")
    return vectordb


if __name__ == "__main__":
    create_vectordb()
