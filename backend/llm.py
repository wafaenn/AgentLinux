import sys

import ollama

from ingest import get_collection, embed

LLM_MODEL = "qwen2.5:7b"
TOP_K = 5
MAX_DISTANCE = 0.6   # au-delà, le passage n'est pas jugé pertinent

SYSTEM_PROMPT = """Tu es un assistant pédagogique qui aide des étudiants à apprendre Linux et le Shell.

RÈGLES :
1. Réponds UNIQUEMENT à partir des extraits de cours fournis dans le CONTEXTE.
2. Si l'information n'est pas dans le CONTEXTE, réponds exactement : "Je n'ai pas trouvé cette information dans les cours fournis." N'invente rien.
3. Réponds en français, de façon simple et claire, comme à un débutant.
4. Quand c'est utile, donne un petit exemple de commande dans un bloc de code.
5. Termine par les sources utilisées, au format : Source : nom_du_fichier, page X.
6. Tu n'exécutes jamais de commande. Si une commande est dangereuse (rm -rf, chmod -R, dd...), explique le risque avant de la montrer."""


def retrieve(question, k=TOP_K):
    """Cherche les passages les plus proches de la question."""
    collection = get_collection()
    result = collection.query(query_embeddings=embed([question]), n_results=k)
    passages = []
    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        if dist <= MAX_DISTANCE:
            passages.append({"text": doc, "source": meta["source"], "page": meta["page"]})
    return passages


def build_context(passages):
    blocks = []
    for i, p in enumerate(passages, start=1):
        blocks.append(f"[Extrait {i} | {p['source']} | page {p['page']}]\n{p['text']}")
    return "\n\n".join(blocks)


def answer(question):
    passages = retrieve(question)
    if not passages:
        return "Je n'ai pas trouvé cette information dans les cours fournis.", []

    user_message = f"CONTEXTE :\n{build_context(passages)}\n\nQUESTION : {question}"
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        options={"temperature": 0.2},
    )
    return response["message"]["content"], passages


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage : python backend/llm.py "ta question"')
        sys.exit(1)
    question = " ".join(sys.argv[1:])
    text, passages = answer(question)
    print("\n" + text + "\n")
    print("Passages utilisés :", [(p["source"], p["page"]) for p in passages])