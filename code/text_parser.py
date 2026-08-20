"""
文本解析与分块工具。
将上传的文档（PDF / DOCX / TXT / MD）解析为纯文本，再按指定参数切分为文本块。
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_text(file_path: str) -> str:
    """根据文件扩展名解析文档，返回纯文本。"""
    lower = file_path.lower()

    if lower.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    if lower.endswith(".docx"):
        from docx import Document
        doc = Document(file_path)
        return "\n".join(para.text for para in doc.paragraphs)

    # TXT / MD 直接读取
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def split_text(text: str, chunk_size: int = 800, chunk_overlap: int = 100) -> list[str]:
    """将文本按指定参数切分为块，返回字符串列表。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", "。", "！", "？", ".", " ", ""],
    )
    return splitter.split_text(text)


def parse_and_split(file_path: str, chunk_size: int = 800, chunk_overlap: int = 100) -> list[dict]:
    """
    解析文档并分块，返回分块列表。
    每个块包含 chunk_index、content、chars 三个字段。
    """
    text = load_text(file_path)
    chunks = split_text(text, chunk_size, chunk_overlap)
    return [
        {"chunk_index": idx, "content": chunk, "chars": len(chunk)}
        for idx, chunk in enumerate(chunks)
    ]
