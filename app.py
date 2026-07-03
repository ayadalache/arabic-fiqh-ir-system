import streamlit as st
import os
from src.preprocessing import preprocess_xml, preprocess_text, save_processed_docs, read_file_in_blocks
from src.positional_index import build_positional_inverted_index
from src.boolean_phrase_proximity import boolean_search, phrase_search, proximity_search
from src.ranked_ir import ranked_retrieval
from src.transformer_classifier import train_transformer, predict_text

@st.cache_resource(show_spinner=True)
def load_transformer(xml_path):
    return train_transformer(xml_path)

st.set_page_config(
    page_title="كتاب الفقه ج 1 - نظام البحث الذكي.",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Tajawal:wght@300;400;500;700&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #f8f9fa 0%, #ffffff 100%);
    }
    
    .main-header {
        font-family: 'Amiri', serif;
        color: #7D1326;
        font-size: 3.5rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 2rem;
        padding: 1rem;
        background: linear-gradient(90deg, rgba(125,19,38,0.1) 0%, rgba(125,19,38,0.05) 100%);
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .section-header {
        font-family: 'Tajawal', sans-serif;
        color: #2D3748;
        font-size: 1.8rem;
        font-weight: 600;
        margin-top: 2rem;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #7D1326;
    }
    
    .card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08);
        margin-bottom: 1.5rem;
        border-left: 5px solid #7D1326;
        transition: transform 0.3s ease;
    }
    
    .card:hover {
        transform: translateY(-5px);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #7D1326 0%, #9A1E3A 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
        font-family: 'Tajawal', sans-serif;
    }
    
    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 0 6px 20px rgba(125, 19, 38, 0.3);
    }
    
    .result-box {
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 4px solid #7D1326;
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    
    .sidebar-header {
        color: white;
        font-family: 'Amiri', serif;
        font-size: 2rem;
        text-align: center;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)


st.markdown('<div class="main-header">كتاب الفقه ج 1 - نظام البحث الذكي</div>', unsafe_allow_html=True)


st.sidebar.markdown('<div class="sidebar-header">📚 كتاب الفقه</div>', unsafe_allow_html=True)
xml_file = st.sidebar.file_uploader("Upload Fiqh XML File", type=["xml"])
results_dir = "results"
os.makedirs(results_dir, exist_ok=True)

# Save uploaded file
if xml_file:
    xml_path = os.path.join("data", "fikh.xml")
    os.makedirs("data", exist_ok=True)
    with open(xml_path, "wb") as f:
        f.write(xml_file.getbuffer())
    st.sidebar.success("✅ XML file uploaded!")


tabs = st.tabs(["🏷 Preprocess & Index", "🔎 Search", "📊 Ranked IR", "🧠 Classification"])


# Preprocess & Index Tab

with tabs[0]:
    st.markdown('<div class="section-header">📌 Preprocess XML & Build Positional Index</div>', unsafe_allow_html=True)
    
    if st.button("Process XML & Build Index"):
        processed_docs, tokens_before, tokens_after = preprocess_xml(xml_path)
        save_processed_docs(processed_docs, os.path.join(results_dir, "fikh.txt"))
        positional_index = build_positional_inverted_index(processed_docs)

        st.success("✅ XML processed and index built successfully")
        st.info(f"Tokens BEFORE: {tokens_before} | Tokens AFTER: {tokens_after}")


#Search Tab

with tabs[1]:
    st.markdown('<div class="section-header">🔎 Boolean / Phrase / Proximity Search</div>', unsafe_allow_html=True)

    search_query = st.text_input("Enter your query")

    if st.button("Search"):
        try:
            raw_docs, _, _ = read_file_in_blocks(xml_path)
            positional_index
        except NameError:
            processed_docs, _, _ = preprocess_xml(xml_path)
            positional_index = build_positional_inverted_index(processed_docs)
            raw_docs, _, _ = read_file_in_blocks(xml_path)

        tokens = search_query.split()

        if "#" in search_query:
            term1 = tokens[0].split("(")[1].split(",")[0]
            term2 = tokens[0].split(",")[1].replace(")", "").strip()
            k = int(tokens[0].split("(")[0][1:])
            results = proximity_search(term1, term2, k, positional_index)

        elif any(op in tokens for op in ["و", "أو", "لا"]):
            results = boolean_search(tokens, positional_index)

        else:
            tokens_phrase = preprocess_text(search_query)
            results = phrase_search(tokens_phrase, positional_index)

        st.markdown('<div class="section-header">Results</div>', unsafe_allow_html=True)

        if results:
            for doc_id in sorted(results):
                st.markdown(f"""
                <div class="result-box">
                    <strong>Doc {doc_id}</strong><br>
                    {raw_docs[doc_id][:300]}...
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("No results found!")


# Ranked IR Tab
with tabs[2]:
    st.markdown('<div class="section-header">📊 Ranked IR – TF-IDF</div>', unsafe_allow_html=True)

    ranked_query = st.text_input("Enter query for ranked retrieval")

    if st.button("Retrieve Ranked Documents"):
        raw_docs, _, _ = read_file_in_blocks(xml_path)
        processed_docs, _, _ = preprocess_xml(xml_path)
        positional_index = build_positional_inverted_index(processed_docs)

        queries = [ranked_query] if ranked_query else [
            "طهارة الصلاة",
            "الغسل والحيض",
            "نجاسة الماء"
        ]

        ranked_results = ranked_retrieval(
            queries=queries,
            index=positional_index,
            raw_docs=raw_docs,
            output_path=os.path.join(results_dir, "results.ranked.txt"),
            top_k=5
        )

        st.markdown('<div class="section-header">Results</div>', unsafe_allow_html=True)

        for query, results in ranked_results.items():
            st.markdown(f"### 🔍 Query: {query}")

            if results:
                for doc_id, score in results:
                    st.markdown(f"""
                    <div class="result-box">
                        <strong>Doc {doc_id}</strong>
                        <span style="float:right;">Score: {score:.4f}</span><br>
                        {raw_docs[doc_id][:300]}...
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning("No ranked results found")




# Transformer Classification Tab
with tabs[3]:
    st.header("🧠 Transformer Classifier")

    # Load model ONCE (cached & in eval mode)
    result = load_transformer(xml_path)

    text_to_classify = st.text_area(
        "Enter text to classify",
        key="clf_input",
        height=120
    )

    if st.button("Classify Text", key="clf_btn"):
        if not text_to_classify.strip():
            st.warning("⚠️ Please enter text to classify.")
        else:
            #Ensure inference-only mode
            label = predict_text(
                text_to_classify.strip(),
                result["model"],
                result["tokenizer"],
                result["label_encoder"]
            )

            st.success(f"✅ Predicted Topic: **{label}**")
