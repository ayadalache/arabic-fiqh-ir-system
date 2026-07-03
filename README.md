# Arabic Fiqh Information Retrieval System

An end-to-end Information Retrieval (IR) system built over an Arabic Fiqh
(Islamic jurisprudence) text corpus. The project covers the full IR
pipeline — from OCR digitization of a scanned book, through Arabic NLP
preprocessing, to boolean/phrase/proximity search, TF-IDF ranked
retrieval, and a transformer-based topic classifier — wrapped in an
interactive Streamlit search app.

## Features

- **OCR digitization** — extracts text from a scanned PDF book using
  Tesseract OCR (`src/ocr_pdf_to_text.py`).
- **Arabic text preprocessing** — tokenization, Arabic-specific stopword
  removal, and stemming with `nltk`'s `ArabicStemmer`.
- **Positional inverted index** — supports exact phrase and proximity
  queries.
- **Boolean / phrase / proximity search** — supports `AND` / `OR` / `NOT`
  operators, exact phrase matching, and `/k` proximity queries.
- **Ranked retrieval** — TF-IDF weighted cosine similarity scoring.
- **Topic classification** — a fine-tuned transformer model
  (Hugging Face `transformers`) classifies text chunks into Fiqh topics
  (bab/chapter titles).
- **Streamlit web app** — a search interface combining all retrieval
  modes.

## Project structure

```
arabic-fiqh-ir-system/
├── app.py                        # Streamlit web app
├── main.py                       # CLI pipeline: index, search, classify
├── requirements.txt
├── data/
│   └── fikh.xml                  # Structured corpus (chapters/chunks)
├── queries/
│   └── queries.txt               # Example queries used for testing
├── results/                      # Sample outputs from a pipeline run
│   ├── fikh.txt
│   ├── positional_index.txt
│   ├── results.boolean.txt
│   ├── results.classification.txt
│   └── results.ranked.txt
└── src/
    ├── preprocessing.py          # Tokenization, stopwords, stemming
    ├── positional_index.py       # Positional inverted index construction
    ├── boolean_phrase_proximity.py
    ├── ranked_ir.py              # TF-IDF cosine similarity ranking
    ├── transformer_classifier.py # Transformer fine-tuning + inference
    └── ocr_pdf_to_text.py        # PDF -> text OCR utility
```

## Setup

```bash
git clone https://github.com/<your-username>/arabic-fiqh-ir-system.git
cd arabic-fiqh-ir-system
pip install -r requirements.txt
```

The first run downloads the NLTK `punkt` tokenizer automatically.

> The OCR step (`src/ocr_pdf_to_text.py`) additionally requires
> [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (with the
> Arabic `ara` language pack) and [Poppler](https://poppler.freedesktop.org/)
> installed on your system and available on your `PATH`.

## Usage

**Run the full pipeline** (indexing, search demos, ranking, classification):

```bash
python main.py
```

Outputs are written to `results/`.

**Launch the interactive search app:**

```bash
streamlit run app.py
```

**OCR a new scanned PDF into text:**

```bash
python -m src.ocr_pdf_to_text --pdf path/to/book.pdf --out path/to/output.txt
```

## Example queries

See `queries/queries.txt` for sample phrase, proximity, boolean, and
ranked queries used to validate the system, e.g.:

- Phrase: `"طهارة القلب"`
- Proximity: `الغسل /10 النفساء`
- Boolean: `طهارة و لا نجاسة`
- Ranked: `نجاسة الماء`

## Notes

- `data/fikh.xml` is a digitized excerpt of a Fiqh reference text,
  included here to demonstrate the pipeline. If you plan to make this
  repository public, double-check that you have the right to redistribute
  the source text, or swap in your own corpus.
- The transformer classifier fine-tunes a pretrained model on the fly;
  no trained weights are checked into the repo (see `.gitignore`).

## License

This project is released under the [MIT License](LICENSE) (code only —
see the note above regarding the corpus text).
