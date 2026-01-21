from bs4 import BeautifulSoup
from langchain_core.documents import Document
from typing import List
import logging

logger = logging.getLogger(__name__)


def parse_doc_sections(html: str, url: str) -> List[Document]:
    try:
        soup = BeautifulSoup(html, "html.parser")

        for tag in soup(["nav", "footer", "aside", "script", "style"]):
            tag.decompose()

        h1 = soup.find("h1")
        page_title = h1.get_text(strip=True) if h1 else "Documentation"

        documents: List[Document] = []
        current_h2 = None
        current_h3 = None
        current_h4 = None
        buffer: List[str] = []

        def flush_buffer():
            if not buffer:
                return
            content = "\n".join(buffer)
            if len(content.strip()) < 20:
                return

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "page": page_title,
                        "h2": current_h2 or "Introduction",
                        "h3": current_h3,
                        "h4": current_h4,
                        "url": url,
                    },
                )
            )
            buffer.clear()

        for tag in soup.find_all(["h2", "h3", "h4", "p", "li", "pre", "code"]):
            if tag.name == "h2":
                flush_buffer()
                current_h2 = tag.get_text(strip=True)
                current_h3 = None
                current_h4 = None
                buffer.append(f"Section: {current_h2}")
                continue

            if tag.name == "h3":
                current_h3 = tag.get_text(strip=True)
                current_h4 = None
                buffer.append(f"Subsection: {current_h3}")
                continue

            if tag.name == "h4":
                current_h4 = tag.get_text(strip=True)
                buffer.append(f"Sub-subsection: {current_h4}")
                continue

            if tag.name == "pre":
                code_text = tag.get_text()
                if code_text.strip():
                    buffer.append(f"Example:\n{code_text}")
                continue

            if tag.name == "code" and tag.parent.name != "pre":
                code_text = tag.get_text()
                if code_text.strip():
                    buffer.append(f"Code: {code_text}")
                continue

            if tag.name == "li":
                li_text = tag.get_text(strip=True)
                if li_text:
                    buffer.append(f"- {li_text}")
                continue

            text = tag.get_text(" ", strip=True)
            if text and len(text) > 10:
                buffer.append(text)

        flush_buffer()
        logger.info(f"Parsed {len(documents)} sections from {url}")
        return documents

    except Exception as e:
        logger.error(f"Error parsing HTML from {url}: {str(e)}")
        return []
