import os
import zipfile
import tempfile
from pathlib import Path
from typing import List, Dict


class DocumentLoader:

    SUPPORTED = {".txt", ".pdf", ".docx", ".md"}

    def _load_txt(self, path: str) -> str:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    def _load_md(self, path: str) -> str:
        return self._load_txt(path)

    def _load_pdf(self, path: str) -> str:
        try:
            import PyPDF2
            pages = []
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        pages.append(text)
            return "\n".join(pages)
        except Exception:
            return ""

    def _load_docx(self, path: str) -> str:
        try:
            import docx
            doc = docx.Document(path)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception:
            return ""

    def load_file(self, filepath: str) -> List[Dict]:
        path = Path(filepath)

        if not path.exists():
            return []

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED:
            return []

        loaders = {
            ".txt": self._load_txt,
            ".md": self._load_md,
            ".pdf": self._load_pdf,
            ".docx": self._load_docx,
        }

        content = loaders[ext](str(path))

        if not content.strip():
            return []

        return [{
            "id": path.stem,
            "source": path.name,
            "content": content
        }]

    def load_folder(self, folder_path: str) -> List[Dict]:
        folder = Path(folder_path)

        if not folder.exists():
            return []

        docs = []

        for filepath in folder.iterdir():

            if filepath.suffix.lower() in self.SUPPORTED:
                docs.extend(self.load_file(str(filepath)))

            elif filepath.suffix.lower() == ".zip":
                with tempfile.TemporaryDirectory() as tmpdir:
                    with zipfile.ZipFile(filepath, "r") as zip_ref:
                        zip_ref.extractall(tmpdir)

                    for root, _, files in os.walk(tmpdir):
                        for f in files:
                            ext = Path(f).suffix.lower()
                            if ext in self.SUPPORTED:
                                full_path = os.path.join(root, f)
                                docs.extend(self.load_file(full_path))

        return docs


def load_documents(folder_path: str) -> List[Dict]:
    loader = DocumentLoader()
    return loader.load_folder(folder_path)