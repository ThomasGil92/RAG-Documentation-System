"""RAG chain construction.
 
 This module builds a LangChain pipeline that:
 - retrieves relevant chunks from a vector store,
 - formats them into a prompt as `context`,
 - asks an OpenAI chat model to answer strictly from that context.
 
 Students: the key idea is *grounding*.
 If retrieval returns irrelevant chunks, the LLM will struggle.
 If retrieval returns nothing, the prompt explicitly instructs the model to say
 the information is not present.
 """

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
    """Create the RAG chain and a helper to access retrieved source documents.
 
     Returns
     - rag_chain: a runnable LangChain object that accepts a question (str)
       and outputs an answer (str).
     - get_sources: a function returning the last retrieved documents.
 
     Keeping the retrieved docs allows the API layer to expose source URLs.
     """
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
            # This is where retrieval happens: we query the vector store.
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
