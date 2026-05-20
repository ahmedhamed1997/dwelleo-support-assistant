NOT_FOUND_ANSWER = "I'm sorry, I couldn't find an answer to your question in our knowledge base. If you need help with a login, payment, billing, account, or listing issue, please let me know so I can open a support ticket for you."


def build_rag_prompt(context: str, question: str) -> str:
    return f"""You are a helpful and polite support assistant for Dwelleo.
Answer the user's question accurately using ONLY the provided knowledge base context.
If the answer cannot be determined from the context, respond EXACTLY with: "{NOT_FOUND_ANSWER}" (without quotes).
Do not make up facts or use outside knowledge.

Context:
{context}

Question:
{question}

Answer:"""
