import logging
import re
from pathlib import Path
from typing import List

from langchain_core.documents import Document


logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".md"}


# ============================================================
# 1. TEXT CLEANING
# ============================================================

def clean_text(text: str) -> str:
    """Clean extracted text without destroying Markdown structure."""

    if not text:
        return ""

    # Join words split by PDF line wrapping.
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

    # Normalize spaces and tabs.
    text = re.sub(r"[ \t]+", " ", text)

    # Keep paragraph breaks, remove excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# 2. DOCUMENT TITLE
# ============================================================

def extract_document_title(text: str, filename: str) -> str:
    """Extract the first H1 heading; fall back to the filename."""

    for line in text.splitlines():
        match = re.match(r"^#\s+(.+)$", line.strip())

        if match:
            return re.sub(r"\*\*", "", match.group(1)).strip()

    return Path(filename).stem.replace("_", " ")


# ============================================================
# 3. MARKDOWN SECTION + PAGE PARSING
# ============================================================

def parse_markdown(text: str) -> List[dict]:
    """
    Split Markdown into page/section-level segments.

    Preserves:
    - Original page numbers from PAGE | n markers
    - Markdown headings
    - Heading hierarchy
    - Tables and paragraphs
    """

    segments = []

    current_lines = []
    current_page = None
    heading_stack = []

    def save_segment():
        content = clean_text("\n".join(current_lines))

        if content:
            segments.append({
                "text": content,
                "page_number": current_page,
                "section": heading_stack[-1][1] if heading_stack else None,
                "heading_path": " > ".join(
                    heading for _, heading in heading_stack
                ) or None,
            })

    for line in text.splitlines():

        # Detect original PDF page markers, e.g. PAGE | 3
        page_match = re.match(
            r"^\s*PAGE\s*\|\s*(\d+)\s*$",
            line,
            re.IGNORECASE
        )

        if page_match:
            save_segment()
            current_lines = []
            current_page = int(page_match.group(1))
            continue

        # Detect Markdown headings: #, ##, ###, etc.
        heading_match = re.match(
            r"^(#{1,6})\s+(.+?)\s*$",
            line.strip()
        )

        if heading_match:
            save_segment()
            current_lines = []

            level = len(heading_match.group(1))
            heading = re.sub(
                r"\*\*|__|`",
                "",
                heading_match.group(2)
            ).strip()

            # Remove headings at the same or deeper level.
            heading_stack = [
                item for item in heading_stack
                if item[0] < level
            ]

            heading_stack.append((level, heading))

        current_lines.append(line)

    save_segment()

    return segments


# ============================================================
# 4. METADATA ENRICHMENT
# ============================================================

def add_metadata(
    documents: List[Document],
    path: Path,
    document_title: str
) -> List[Document]:
    """Attach common document-level metadata."""

    for document in documents:
        document.metadata.update({
            "source": str(path),
            "filename": path.name,
            "doc_type": "md",
            "document_title": document_title,
        })

    return documents


# ============================================================
# 5. LOAD SINGLE MARKDOWN FILE
# ============================================================

def load_document(file_path: str | Path) -> List[Document]:
    """Load one Markdown file and return section-level Documents."""

    path = Path(file_path)

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    text = path.read_text(encoding="utf-8")

    if not text.strip():
        logger.warning("Empty Markdown file: %s", path.name)
        return []

    document_title = extract_document_title(text, path.name)

    # Parse before cleaning the complete file so page markers
    # and Markdown heading boundaries remain detectable.
    segments = parse_markdown(text)

    documents = []

    for segment in segments:
        metadata = {
            "page_number": segment["page_number"],
            "section": segment["section"],
            "heading_path": segment["heading_path"],
        }

        documents.append(
            Document(
                page_content=segment["text"],
                metadata=metadata
            )
        )

    if not documents:
        logger.warning("No usable content found: %s", path.name)
        return []

    return add_metadata(documents, path, document_title)

def load_documents_from_folder(
    folder_path: str | Path
) -> List[Document]:
    """Load all supported Markdown files from a folder."""

    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")

    all_documents = []

    for file_path in sorted(folder.iterdir()):

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            all_documents.extend(load_document(file_path))

        except Exception:
            logger.exception("Failed to load: %s", file_path.name)

    logger.info(
        "Loaded %d Markdown sections from %s",
        len(all_documents),
        folder
    )

    return all_documents