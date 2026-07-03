"""
OCR utility: converts a scanned PDF (e.g. a photographed book) into plain text
using Tesseract OCR. Used to produce the raw text that was later structured
into data/fikh.xml.

Requirements:
    - Tesseract OCR installed (with the Arabic language pack: `ara`)
    - Poppler installed (required by pdf2image)

Usage:
    python -m src.ocr_pdf_to_text --pdf path/to/book.pdf --out path/to/output.txt
"""

import argparse
import numpy as np
import cv2
import pytesseract
from pdf2image import convert_from_path


def ocr_pdf(pdf_path: str, dpi: int = 300, lang: str = "ara") -> str:
    """Convert a PDF of scanned pages into a single text string."""
    pages = convert_from_path(pdf_path, dpi=dpi)

    full_text = ""
    for i, page in enumerate(pages):
        print(f"Processing page {i + 1}/{len(pages)}...")

        img = np.array(page)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

        text = pytesseract.image_to_string(gray, lang=lang)
        full_text += text + "\n"

    return full_text


def main():
    parser = argparse.ArgumentParser(description="OCR a scanned PDF into plain text.")
    parser.add_argument("--pdf", required=True, help="Path to the input PDF file")
    parser.add_argument("--out", required=True, help="Path to save the extracted text")
    parser.add_argument("--dpi", type=int, default=300, help="Rasterization DPI (default: 300)")
    parser.add_argument("--lang", default="ara", help="Tesseract language code (default: ara)")
    parser.add_argument(
        "--tesseract-cmd",
        default=None,
        help="Optional explicit path to the tesseract executable (Windows users may need this)",
    )
    parser.add_argument(
        "--poppler-path",
        default=None,
        help="Optional explicit path to the poppler /bin folder (Windows users may need this)",
    )
    args = parser.parse_args()

    if args.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd

    pages_kwargs = {"dpi": args.dpi}
    if args.poppler_path:
        pages_kwargs["poppler_path"] = args.poppler_path

    text = ocr_pdf(args.pdf, dpi=args.dpi, lang=args.lang)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Saved OCR output to {args.out}")


if __name__ == "__main__":
    main()
