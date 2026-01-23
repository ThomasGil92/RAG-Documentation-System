"""HTML parsing utilities.
 
 This module turns a raw HTML page into a list of LangChain `Document` objects.
 
 Why this exists (students):
 - Vector databases work best when text is structured and labeled.
 - We extract semantic sections (page title + h2/h3/h4) and attach them as
   metadata so we can cite sources later.
 - We aggressively remove navigation/boilerplate so embeddings represent the
   actual documentation content.
 """

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from typing import List
import logging

logger = logging.getLogger(__name__)


def parse_doc_sections(html: str, url: str) -> List[Document]:
    """Parse a documentation HTML page into smaller `Document` sections.
 
     The algorithm is simple but effective:
     - Remove non-content tags (nav/footer/script/style...).
     - Walk through headings and content tags in DOM order.
     - Accumulate text in a buffer until we hit a new section heading.
     - Flush the buffer into a LangChain `Document` with helpful metadata.
 
     Returning multiple smaller documents (instead of one giant document) improves
     both retrieval accuracy and source attribution.
     """
    try:
        soup = BeautifulSoup(html, "html.parser")

        # Remove common non-content areas so we don't embed menus/footers.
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
            # Turn the current buffered lines into a `Document` + metadata.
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

        # We iterate in the order elements appear in the HTML.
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
                # `pre` blocks usually contain code examples; keep them as-is.
                code_text = tag.get_text()
                if code_text.strip():
                    buffer.append(f"Example:\n{code_text}")
                continue

            if tag.name == "code" and tag.parent.name != "pre":
                # Inline `code` (not inside `pre`) is still valuable context.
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
