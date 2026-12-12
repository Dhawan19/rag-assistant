from config import MAX_MB

ALLOWED = (".csv", ".json", ".pdf", ".txt", ".md", ".html", ".htm", ".xlsx", ".xls", ".docx", ".pptx")


def validate(name, data):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("A filename is required")
    if not name.lower().endswith(ALLOWED):
        raise ValueError(f"{name}: unsupported file type")
    if not isinstance(data, (bytes, bytearray)) or not data or len(data) > MAX_MB * 1024 * 1024:
        raise ValueError(f"{name}: file is empty or over {MAX_MB} MB")
    if name.lower().endswith(".pdf") and not data.startswith(b"%PDF"):
        raise ValueError(f"{name}: not a real PDF")
    if name.lower().endswith((".xlsx", ".docx", ".pptx")) and not data.startswith(b"PK"):
        raise ValueError(f"{name}: file is not a valid Office document")
    if name.lower().endswith(".xls") and not data.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        raise ValueError(f"{name}: file is not a valid Excel workbook")
