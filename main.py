"""
End-to-end pipeline for the Arabic Fiqh Information Retrieval system.

Runs, in order:
    1. Preprocessing (tokenization, stopword removal, Arabic stemming)
    2. Positional inverted index construction
    3. Boolean / phrase / proximity search demos
    4. Ranked (TF-IDF cosine similarity) retrieval demo
    5. Transformer-based topic classification demo

Usage:
    python main.py
"""

import os

from src.preprocessing import preprocess_xml, save_processed_docs, read_file_in_blocks, preprocess_text
from src.positional_index import build_positional_inverted_index, save_positional_index, print_index_summary
from src.boolean_phrase_proximity import boolean_search, phrase_search, proximity_search, save_results
from src.ranked_ir import ranked_retrieval
from src.transformer_classifier import train_transformer, predict_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
XML_PATH = os.path.join(BASE_DIR, "data", "fikh.xml")
PROCESSED_TXT_PATH = os.path.join(RESULTS_DIR, "fikh.txt")
INDEX_TXT_PATH = os.path.join(RESULTS_DIR, "positional_index.txt")

os.makedirs(RESULTS_DIR, exist_ok=True)


def main():
    # Preprocessing
    processed_docs, tokens_before, tokens_after = preprocess_xml(XML_PATH)
    save_processed_docs(processed_docs, PROCESSED_TXT_PATH)
    print(f"Processed fikh.txt saved at {PROCESSED_TXT_PATH}")

    # Positional inverted index
    positional_index = build_positional_inverted_index(processed_docs)
    save_positional_index(positional_index, INDEX_TXT_PATH)
    print_index_summary(positional_index)

    print("Indexing completed successfully")
    print(f"Tokens BEFORE: {tokens_before}")
    print(f"Tokens AFTER : {tokens_after}")

    # Boolean / Phrase / Proximity Search Examples
    results = {}

    phrase_queries = ["رفع الصلاة", "طهارة القلب", "طهارة"]
    for query_phrase in phrase_queries:
        tokens_phrase = preprocess_text(query_phrase)
        results[f'Phrase Search: "{query_phrase}"'] = phrase_search(tokens_phrase, positional_index)

    proximity_queries = [("الغسل", "النفساء", 10), ("رفع", "الحدث", 1)]
    for term1, term2, k in proximity_queries:
        t1 = preprocess_text(term1)[0]
        t2 = preprocess_text(term2)[0]
        results[f"Proximity Search: {term1} /{k} {term2}"] = proximity_search(t1, t2, k, positional_index)

    boolean_queries = [
        "طهارة و صلاة",
        "نجاسة أو حدث",
        "طهارة و لا نجاسة",
        "الحدث و لا الحدث",
        "طهارة أو طهارة",
        "طهارة و #1(رفع, الحدث)",
    ]
    for q in boolean_queries:
        tokens = q.split()
        results[f'Boolean Search: "{q}"'] = boolean_search(tokens, positional_index)

    save_results(results, os.path.join(RESULTS_DIR, "results.boolean.txt"))
    print("Boolean / Phrase / Proximity results saved successfully")

    # Ranked IR
    raw_docs, _, _ = read_file_in_blocks(XML_PATH)
    ranked_queries = ["طهارة الصلاة", "الغسل والحيض", "نجاسة الماء"]
    ranked_retrieval(
        queries=ranked_queries,
        index=positional_index,
        raw_docs=raw_docs,
        output_path=os.path.join(RESULTS_DIR, "results.ranked.txt"),
        top_k=5,
    )
    print("Ranked IR results saved")

    # Transformer Classification
    result = train_transformer(XML_PATH)

    classification_path = os.path.join(RESULTS_DIR, "results.classification.txt")
    with open(classification_path, "w", encoding="utf-8") as f:
        f.write(result["report"])
    print(f"Transformer classification report saved at {classification_path}")

    # Example predictions
    for question in ["ما حكم الطهارة من الحدث الأكبر؟", "تغطية الفم في الصلاة:"]:
        label = predict_text(question, result["model"], result["tokenizer"], result["label_encoder"])
        print(f"\nPredicted Topic for '{question}':", label)


if __name__ == "__main__":
    main()
