import requests
from bs4 import BeautifulSoup
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config_settings import settings
from fastapi import FastAPI

# Initialize FastAPI application
app = FastAPI(
    title="Movie SQL Agent API",
    description="Natural language to SQL query API for movie database",
    version="1.0.0",
)

# ---------------------------------------------------------
# 1. Fetch HTML
# ---------------------------------------------------------


def fetch_html(url: str) -> str:
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.text


# ---------------------------------------------------------
# 2. Parse HTML and build structured chunks
# ---------------------------------------------------------


def parse_doc_sections(html: str, url: str) -> List[Document]:
    soup = BeautifulSoup(html, "html.parser")

    # Titre principal
    h1 = soup.find("h1")
    page_title = h1.get_text(strip=True) if h1 else "Documentation"

    documents: List[Document] = []

    current_section = "Introduction"
    current_content: List[str] = []

    for tag in soup.find_all(["h2", "p", "li", "pre", "code"]):
        if tag.name == "h2":
            if current_content:
                documents.append(
                    Document(
                        page_content=f"{current_section}\n\n"
                        + "\n".join(current_content),
                        metadata={
                            "page": page_title,
                            "section": current_section,
                            "url": url,
                        },
                    )
                )
            current_section = tag.get_text(strip=True)
            current_content = []
        else:
            text = tag.get_text(" ", strip=True)
            if text:
                current_content.append(text)

    # dernière section
    if current_content:
        documents.append(
            Document(
                page_content=f"{current_section}\n\n" + "\n".join(current_content),
                metadata={"page": page_title, "section": current_section, "url": url},
            )
        )

    return documents


# ---------------------------------------------------------
# 3. Optional: refine chunk size if sections are too large
# ---------------------------------------------------------


def refine_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    return splitter.split_documents(documents)


# ---------------------------------------------------------
# 4. Build vector store
# ---------------------------------------------------------


def build_vectorstore(documents: List[Document]) -> Chroma:
    embeddings = OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY)
    vectorstore = Chroma.from_documents(
        documents=documents, embedding=embeddings, persist_directory="./doc_db"
    )
    vectorstore.persist()
    return vectorstore


# ---------------------------------------------------------
# 5. Create QA chain
# ---------------------------------------------------------

prompt = ChatPromptTemplate.from_template(
    """
Tu es un assistant technique.
Réponds uniquement à partir du contexte fourni.
Si l'information n'est pas présente, dis-le explicitement.

Contexte:
{context}

Question:
{question}
"""
)


def create_rag_chain(vectorstore: Chroma):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=settings.OPENAI_API_KEY)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    def format_docs(docs):
        return "\n\n".join(f"[{d.metadata['section']}]\n{d.page_content}" for d in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": lambda x: x}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


""" def create_qa_chain(vectorstore: Chroma) -> RetrievalQA:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=settings.OPENAI_API_KEY )

    retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": 5}
    )

    return RetrievalQA.from_chain_type(
        llm=llm, retriever=retriever, chain_type="stuff", return_source_documents=True
    )
 """

# ---------------------------------------------------------
# 6. Main
# ---------------------------------------------------------

@app.get("/")
async def root():
    DOC_URL = "https://nextjs.org/docs/app/getting-started/installation"
    print("!!!!!!!!", settings.OPENAI_API_KEY)
    print("Fetching documentation...")
    html = fetch_html(DOC_URL)

    print("Parsing and structuring content...")
    sections = parse_doc_sections(html, DOC_URL)

    print(f"Extracted {len(sections)} logical sections")

    print("Refining chunks...")
    chunks = refine_chunks(sections)

    print(f"Final chunks: {len(chunks)}")

    print("Building vector database...")
    vectorstore = build_vectorstore(chunks)

    print("Starting chat (type 'exit' to quit)")
    rag = create_rag_chain(vectorstore)

    while True:
        question = input("\nQuestion: ")
        if question.lower() in ["exit", "quit"]:
            break

        answer = rag.invoke(question)
        print("\nAnswer:")
        print(answer)

if __name__ == "__main__":
    DOC_URL = "https://nextjs.org/docs/app/getting-started/installation"

    print("Fetching documentation...")
    html = fetch_html(DOC_URL)

    print("Parsing and structuring content...")
    sections = parse_doc_sections(html, DOC_URL)

    print(f"Extracted {len(sections)} logical sections")

    print("Refining chunks...")
    chunks = refine_chunks(sections)

    print(f"Final chunks: {len(chunks)}")

    print("Building vector database...")
    vectorstore = build_vectorstore(chunks)

    print("Starting chat (type 'exit' to quit)")
    rag = create_rag_chain(vectorstore)

    while True:
        question = input("\nQuestion: ")
        if question.lower() in ["exit", "quit"]:
            break

        answer = rag.invoke(question)
        print("\nAnswer:")
        print(answer)
    """ while True:
        question = input("\nQuestion: ")
        if question.lower() in ["exit", "quit"]:
            break

        response = qa.invoke({"query": question})

        print("\nAnswer:")
        print(response["result"])

        print("\nSources:")
        for doc in response["source_documents"]:
            print(f"- {doc.metadata['section']} ({doc.metadata['url']})")
 """
