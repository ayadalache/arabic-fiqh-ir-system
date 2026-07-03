import xml.etree.ElementTree as ET
import nltk
from nltk.stem.snowball import ArabicStemmer

# Ensure tokenizer is available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

STOP_WORDS = set([
    "لعل","كي","منذ","مذ","حتى", "و","في","على","إلى","عن","من","مع",
    "هذا","هذه","ذلك","أو","أم","بل","لكن","لا",
    "هو","هي","هم","كان","كانت","يكون","تكون",
    "قال","قالوا","قوله","تعالى","النبي","صلى","الله",
    "عنها","عنه","رضي","عليه","وسلم","أما","منها","وهو","وهي",
    "إذا","إذ","لم","لن","ما","كيف","كل","قد","لأن","وعن",
    "هذان","هاتان","هؤلاء","ذاك","تلك","أولئك","هناك",
    "الذي","التي","اللذان","اللتان","الذين","اللاتي","اللائي",
    "فوق","تحت","أمام","خلف","وراء","إن","أن","ثم","فلا",
    "إنه","ومن","كما","وقد","عند","قبل","غير","لكل",
    "مما","بها","نحو","متى","وما","ممن","ومع","فيه",
    "إلا","ولا","فإن","فأن",
])

stemmer = ArabicStemmer()

def preprocess_text(text: str) -> list:
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha()]
    tokens = [t for t in tokens if t not in STOP_WORDS]
    stems = [stemmer.stem(t) for t in tokens]
    return stems

# Read XML in chunks(blocks)
def read_file_in_blocks(xml_path: str):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    documents = {}
    doc_id = 0
    total_tokens_before = 0

    for chunk in root.iter("chunk"):
        text_element = chunk.find("text")
        if text_element is not None and text_element.text:
            raw_text = text_element.text.strip()
            doc_id += 1
            documents[doc_id] = raw_text
            total_tokens_before += len(nltk.word_tokenize(raw_text))

    total_tokens_after = total_tokens_before  

    return documents, total_tokens_before, total_tokens_after

def preprocess_xml(xml_path: str):
    docs, total_tokens_before, total_tokens_after_dummy = read_file_in_blocks(xml_path)

    processed_docs = {}
    total_tokens_after = 0

    for doc_id, text in docs.items():
        processed_tokens = preprocess_text(text)
        processed_docs[doc_id] = processed_tokens
        total_tokens_after += len(processed_tokens)

    return processed_docs, total_tokens_before, total_tokens_after


# Save processed docs
def save_processed_docs(processed_docs: dict, output_path: str):
    """
    Save processed documents to text file.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        for doc_id, tokens in processed_docs.items():
            f.write(f"doc{doc_id}: ")
            f.write(" ".join(tokens) + "\n")