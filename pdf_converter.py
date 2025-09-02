import fitz  # PyMuPDF
from pdf2image import convert_from_path
import google.generativeai as genai
from langchain.schema import Document
import json

genai.configure(api_key="")
vision_model = genai.GenerativeModel("models/gemini-2.5-flash")

from PIL import Image
def process_table_image(pil_img):
    """Send table image (PIL) to Gemini for JSON + summary extraction."""
    prompt = """
    You are given an image of a table extracted from a PDF.
    1. Extract the table in structured JSON (columns + rows).
    2. Provide a natural language summary of the table.
    3. Keep JSON concise and readable.
    """
    response = vision_model.generate_content([prompt, pil_img])
    return response.text


import io
from PIL import Image

def pixmap_to_pil(pix):
    """Convert PyMuPDF pixmap to a PIL Image (in memory)."""
    img_bytes = pix.tobytes("png")
    return Image.open(io.BytesIO(img_bytes))


def parse_pdf_with_tables(pdf_path):
    doc = fitz.open(pdf_path)
    docs = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()
        
        # crude heuristic: too many aligned tokens = table
        blocks = page.get_text("blocks")
        possible_table = any(len(b[4].split()) > 10 for b in blocks)

        # add text chunks
        if text:
            docs.append(Document(
                page_content=text,
                metadata={"page": page_num+1, "type": "text"}
            ))

        # handle tables
        if possible_table:
            pix = page.get_pixmap(dpi=200)
            pil_img = pixmap_to_pil(pix)   # 🔹 use helper

            table_info = process_table_image(pil_img)  # 🔹 pass PIL directly

            docs.append(Document(
                page_content=table_info,
                metadata={"page": page_num+1, "type": "table"}
            ))

    return docs

def save_docs(docs, filename="docs.json"):
    docs_as_dict = [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in docs
    ]
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(docs_as_dict, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    pdf_path = "Ultrasound.pdf"
    documents = parse_pdf_with_tables(pdf_path)
    save_docs(documents) 