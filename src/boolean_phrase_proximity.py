import re
from .preprocessing import preprocess_text

# Helpers
def get_docs_for_term(term, positional_index):
    return set(positional_index.get(term, {}).keys())

def get_all_docs(positional_index):
    all_docs = set()
    for postings in positional_index.values():
        all_docs |= set(postings.keys())
    return all_docs

# Phrase Search
def phrase_search(query_tokens, positional_index):
    if not query_tokens:
        return set()
    first = query_tokens[0]
    if first not in positional_index:
        return set()
    candidate_docs = set(positional_index[first].keys())
    for term in query_tokens[1:]:
        if term not in positional_index:
            return set()
        candidate_docs &= set(positional_index[term].keys())

    results = set()
    for doc_id in candidate_docs:
        for pos in positional_index[first][doc_id]:
            match = True
            for i, term in enumerate(query_tokens[1:], start=1):
                if (pos + i) not in positional_index[term][doc_id]:
                    match = False
                    break
            if match:
                results.add(doc_id)
                break
    return results

# Proximity Search
def proximity_search(term1, term2, k, positional_index):
    if term1 not in positional_index or term2 not in positional_index:
        return set()
    docs = set(positional_index[term1]) & set(positional_index[term2])
    results = set()
    for doc_id in docs:
        p1 = positional_index[term1][doc_id]
        p2 = positional_index[term2][doc_id]
        i = j = 0
        while i < len(p1) and j < len(p2):
            if abs(p1[i] - p2[j]) <= k:
                results.add(doc_id)
                break
            if p1[i] < p2[j]:
                i += 1
            else:
                j += 1
    return results

# Proximity Token Parser
def parse_proximity_token(token):
    pattern = r"#(\d+)\(([^,]+),\s*([^)]+)\)"
    match = re.match(pattern, token)
    if match:
        k = int(match.group(1))
        term1 = match.group(2)
        term2 = match.group(3)
        return term1, term2, k
    return None

# Boolean Search
def boolean_search(query_tokens, positional_index):
    """
    Operators:
    AND = و
    OR  = أو
    NOT = لا
    """
    if not query_tokens:
        return set()
    result = None
    operator = None
    negate = False
    all_docs = get_all_docs(positional_index)
    i = 0
    while i < len(query_tokens):
        token = query_tokens[i]
        # NOT
        if token == "لا":
            negate = True
            i += 1
            continue
        # AND / OR
        if token in {"و", "أو"}:
            operator = token
            i += 1
            continue
        # Proximity or Term
        prox = parse_proximity_token(token)
        if prox:
            term1, term2, k = prox
            docs = proximity_search(term1, term2, k, positional_index)
        else:
            processed = preprocess_text(token)
            if not processed:
                docs = set()
            else:
                docs = get_docs_for_term(processed[0], positional_index)
        # Apply NOT       
        if negate:
            docs = all_docs - docs
            negate = False
        # Combine results   
        if result is None:
            result = docs
        else:
            if operator == "و":
                result &= docs
            elif operator == "أو":
                result |= docs
        i += 1
    return result if result is not None else set()

# Save Results
def save_results(results_dict, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for title, docs in results_dict.items():
            f.write(f"{title}\n")
            f.write("-" * len(title) + "\n")
            if docs:
                for d in sorted(docs):
                    f.write(f"Doc {d}\n")
            else:
                f.write("No results\n")
            f.write("\n")
