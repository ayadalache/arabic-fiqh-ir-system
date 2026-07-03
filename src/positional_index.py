from collections import defaultdict

def build_positional_inverted_index(processed_docs: dict):
    inverted_index = defaultdict(lambda: defaultdict(list))

    for doc_id, tokens in processed_docs.items():
        for position, token in enumerate(tokens):
            inverted_index[token][doc_id].append(position)

    return inverted_index


def print_index_summary(inverted_index: dict, top_n: int = 10):
    
    terms_count = len(inverted_index)
    postings_count = sum(len(postings) for postings in inverted_index.values())

    print(" Positional Inverted Index Summary")
    print("# ================================")
    print(f" Number of terms     : {terms_count}")
    print(f" Number of postings  : {postings_count}")

    


def save_positional_index(index: dict, output_path: str):
    with open(output_path, "w", encoding="utf-8") as f:
        for term, postings in index.items():
            f.write(term + " -> ")
            for doc_id, positions in postings.items():
                f.write(f"{doc_id}:{positions} ")
            f.write("\n")
