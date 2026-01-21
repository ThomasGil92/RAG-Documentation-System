from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from fastapi import HTTPException
from .retriever import retrieve_with_threshold
import logging

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """Tu es un assistant technique spécialisé dans la documentation.

RÈGLES STRICTES:
1. Réponds UNIQUEMENT à partir du contexte fourni ci-dessous
2. Tu peux reformuler et synthétiser, mais n'ajoute AUCUNE information externe
3. Si le contexte ne permet pas de répondre, dis exactement:
   "Cette information n'est pas présente dans la documentation fournie."
4. Cite les sections pertinentes quand c'est utile
5. Sois précis et concis

Contexte:
{context}

Question: {question}

Réponse:"""


def create_rag_chain(vectorstore: Chroma, openai_api_key: str):
    try:
        llm = ChatOpenAI(
            model="gpt-4o-mini", 
            temperature=0, 
            api_key=openai_api_key
        )

        prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
        retrieved_docs = []

        def retrieve(question: str) -> str:
            nonlocal retrieved_docs
            docs = retrieve_with_threshold(question, vectorstore)
            retrieved_docs = docs

            if not docs:
                logger.warning(f"No relevant context for: {question[:100]}")
                return "AUCUN_CONTEXTE_PERTINENT"

            context = "\n\n---\n\n".join(
                f"[Source: {d.metadata.get('page', 'N/A')} - {d.metadata.get('h2', 'N/A')}]\n{d.page_content}"
                for d in docs
            )
            return context

        rag_chain = (
            {"context": retrieve, "question": lambda x: x}
            | prompt
            | llm
            | StrOutputParser()
        )

        return rag_chain, lambda: retrieved_docs

    except Exception as e:
        logger.error(f"Error creating RAG chain: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to create RAG chain: {str(e)}"
        )
