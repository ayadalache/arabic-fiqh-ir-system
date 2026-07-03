import math
from collections import Counter, defaultdict
from .preprocessing import preprocess_text


# Compute document vector lengths

def compute_doc_lengths(index, N):
    lengths = defaultdict(float)

    for term, docdict in index.items():
        df = len(docdict)
        if df == 0:
            continue
        idf = math.log10(N / df)

        for doc_id, positions in docdict.items():
            tf = len(positions)
            w_td = (1 + math.log10(tf)) * idf
            lengths[doc_id] += w_td ** 2

    for d in lengths:
        lengths[d] = math.sqrt(lengths[d])

    return lengths


# Cosine TF-IDF scoring

def cosine_score(query, index, doc_lengths, N):
    scores = defaultdict(float)
    

    q_tokens = preprocess_text(query)
    q_tf = Counter(q_tokens)

    for term, tf_tq in q_tf.items():
        if term not in index:
            continue

        df = len(index[term])
        if df == 0:
            continue
        idf = math.log10(N / df)
        w_tq = (1 + math.log10(tf_tq)) * idf

        for doc_id, positions in index[term].items():
            tf_td = len(positions)
            w_td = (1 + math.log10(tf_td)) * idf
            scores[doc_id] += w_td * w_tq
    # Cosine normalization       
    for d in scores:
        if doc_lengths[d] != 0:
            scores[d] /= doc_lengths[d]

    return scores


def ranked_retrieval(queries, index, raw_docs, output_path, top_k=10):
    # Number of documents
    doc_ids = set()
    for docdict in index.values():
        doc_ids.update(docdict.keys())
    N = len(doc_ids)

    doc_lengths = compute_doc_lengths(index, N)

    all_results = {}   

    with open(output_path, "w", encoding="utf-8") as out:
        qid = 1
        for query in queries:
            scores = cosine_score(query, index, doc_lengths, N)
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

            out.write(f"Query {qid}: {query}\n")
            out.write("-" * 40 + "\n")

            # Save for UI
            all_results[query] = ranked   

            if not ranked:
                out.write("No results\n\n")
                qid += 1
                continue

            for doc_id, score in ranked:
                text_snippet = raw_docs.get(doc_id, "")
                if isinstance(text_snippet, list):
                    text_snippet = " ".join(text_snippet)

                snippet = text_snippet[:120].replace("\n", " ")
                out.write(f"Doc {doc_id} | Score={score:.4f}\n")
                out.write(f"{snippet}\n\n")

            qid += 1

    return all_results   
