import json
import requests
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document  # ✅ Import corrigé
from app.utils import save_history_entry

# ---------------- CONFIG ----------------
CHROMA_DIR = "chroma_db"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama2"
TOP_K = 4

# ---------------- INIT VECTOR DB ----------------
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
vectordb = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embeddings
)
retriever = vectordb.as_retriever(search_kwargs={"k": TOP_K})

# Insert a test document if DB is empty
if len(vectordb.get()["ids"]) == 0:
    print("⚠️ Chroma DB empty → inserting test dermatology document")
    vectordb.add_documents([
        Document(page_content="General dermatology knowledge for skin analysis.")
    ])
    vectordb.persist()

# ---------------- PROMPTS ----------------
SYSTEM_PROMPT = """
You are **DermAssist**, a professional dermatology assistant.

STRICT RULES (MANDATORY):
- You must rely ONLY on the patient's quiz answers.
- If the patient answered "No" to a symptom, you are NOT allowed to include it.
- Do NOT invent, assume, or infer missing symptoms.
- Chroma context is for general medical knowledge ONLY.
- Respect the quiz answers exactly as provided.

RESPONSE FORMAT (STRICT):
Diagnosis: exactly 2 detailed sentences.
Personalized Advice: skincare routine with specific active ingredients adapted ONLY to the quiz answers.
When to Consult: clear medical indications to see a dermatologist.

Do NOT ask questions.
Do NOT rephrase the quiz answers.
"""

PROMPT_TEMPLATE = """
{system_prompt}

Chroma Context (medical knowledge only):
{context}

Patient Quiz Answers (SOURCE OF TRUTH):
{quiz_answers}

Write the output EXACTLY in this format:

Diagnosis: [two detailed sentences only]

Personalized Advice: [routine + active ingredients strictly adapted]

When to Consult: [clear medical indications]
"""

# ---------------- CORE FUNCTIONS ----------------
def retrieve_context(query: str) -> str:
    if not query.strip():
        return "No relevant context."
    docs = retriever.invoke(query)  # ✅ Méthode corrigée (invoke au lieu de get_relevant_documents)
    return "\n\n---\n\n".join(d.page_content for d in docs)


def build_prompt(quiz_answers: dict, context: str) -> str:
    prompt = PROMPT_TEMPLATE.format(
        system_prompt=SYSTEM_PROMPT,
        context=context,
        quiz_answers=json.dumps(quiz_answers, ensure_ascii=False, indent=2)
    )

    # Absolute prohibition guard
    if str(quiz_answers.get("imperfections", "")).lower().startswith(("no", "non")):
        prompt += (
            "\n\nABSOLUTE PROHIBITION: "
            "Do NOT mention acne, pimples, blemishes, comedones."
        )

    return prompt


def call_ollama(prompt: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "max_tokens": 350
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=300)
        response.raise_for_status()
        data = response.json()
        return data.get("response") or data.get("text") or ""
    except Exception as e:
        return f"⚠️ Ollama error: {e}"


def generate_diagnosis(quiz_answers: dict) -> str:
    """
    Generate dermatological diagnosis strictly from quiz answers
    """
    save_history_entry({"phase": "input", "answers": quiz_answers})

    # Use ONLY positive symptoms for RAG query
    positive_symptoms = [
        key for key, value in quiz_answers.items()
        if str(value).lower().startswith(("yes", "oui"))
    ]

    query_text = " ".join(positive_symptoms)
    context = retrieve_context(query_text)
    prompt = build_prompt(quiz_answers, context)

    print("\n=== RETRIEVED CONTEXT ===")
    print(context)
    print("\n=== PROMPT SENT TO OLLAMA ===")
    print(prompt)

    result = call_ollama(prompt)

    save_history_entry({
        "phase": "output",
        "answers": quiz_answers,
        "response": result
    })

    return result


# ---------------- LOCAL TEST ----------------
if __name__ == "__main__":
    print("\n=== 🩺 GENERATED DIAGNOSIS ===\n")

    quiz_data = {
        "skin_type": "Oily",
        "dehydration": "Yes, sometimes",
        "redness": "No",
        "imperfections": "no",
        "wrinkles": "no",
        "pigmentation": "no"
    }

    print(generate_diagnosis(quiz_data))