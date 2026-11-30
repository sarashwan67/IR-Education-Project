import streamlit as st
import pandas as pd
import ast
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

st.set_page_config(page_title="IR Education Project", layout="wide", page_icon="🎓")


custom_css = """
<style>
    :root {
        --ink: #0D1B2A;
        --navy: #1B263B;
        --blue: #415A77;
        --sage: #778D7A;
        --sand: #D4C4A8;
        --cream: #F4F1DE;
    }

    /* App canvas */
    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(65, 90, 119, .28), transparent 30%),
            linear-gradient(145deg, #0D1B2A 0%, #152238 48%, #1B263B 100%);
        color: var(--cream);
    }
    [data-testid="stHeader"] { background: rgba(13, 27, 42, .78); }
    section[data-testid="stSidebar"] { display: none; }

    .block-container {
        max-width: 1440px;
        padding: 2.2rem 3rem 3rem;
    }

    /* Typography */
    h1, h2, h3, h4, p, label, span {
        font-family: Inter, "Segoe UI", sans-serif;
    }
    h1 {
        color: var(--cream);
        font-size: clamp(2rem, 4vw, 3rem) !important;
        font-weight: 800 !important;
        letter-spacing: -1.4px;
        text-align: left;
        margin: 0 0 .35rem 0;
        border: 0;
    }
    h2 {
        color: var(--cream);
        font-weight: 750 !important;
        letter-spacing: -.5px;
        margin-top: .4rem;
    }
    h3, h4 {
        color: var(--sand);
        font-weight: 700 !important;
        border-left: none !important;
        padding-left: 0 !important;
    }
    [data-testid="stMarkdown"] p {
        color: rgba(244, 241, 222, .76);
        line-height: 1.65;
    }

    /* Top hero */
    .hero {
        background: linear-gradient(115deg, rgba(27, 38, 59, .98), rgba(65, 90, 119, .78));
        border: 1px solid rgba(212, 196, 168, .22);
        border-radius: 24px;
        padding: 30px 34px;
        margin: 0 0 26px 0;
        box-shadow: 0 18px 45px rgba(0, 0, 0, .22);
        position: relative;
        overflow: hidden;
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 220px;
        height: 220px;
        right: -55px;
        top: -95px;
        border: 1px solid rgba(244, 241, 222, .18);
        border-radius: 50%;
        box-shadow: 0 0 0 22px rgba(244,241,222,.035), 0 0 0 48px rgba(244,241,222,.025);
    }
    .eyebrow {
        color: #D4C4A8;
        font-size: .76rem;
        font-weight: 800;
        letter-spacing: 2.4px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .hero-title {
        color: #F4F1DE;
        font-size: clamp(1.8rem, 3.5vw, 2.7rem);
        line-height: 1.12;
        font-weight: 850;
        letter-spacing: -1px;
        margin-bottom: 10px;
    }
    .hero-subtitle {
        color: rgba(244,241,222,.76);
        font-size: 1rem;
        max-width: 720px;
    }

    /* Tabs */
    div[data-testid="stTabs"] > div[role="tablist"] {
        gap: 9px;
        background: rgba(13, 27, 42, .58);
        border: 1px solid rgba(212,196,168,.13);
        border-radius: 15px;
        padding: 8px;
        margin: 12px 0 24px;
    }
    button[data-baseweb="tab"] {
        color: rgba(244,241,222,.72) !important;
        background: transparent !important;
        border-radius: 10px !important;
        padding: 12px 18px !important;
        font-weight: 700 !important;
        border: 1px solid transparent !important;
    }
    button[data-baseweb="tab"]:hover {
        color: var(--cream) !important;
        background: rgba(65,90,119,.35) !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--cream) !important;
        background: var(--blue) !important;
        border: 1px solid rgba(244,241,222,.16) !important;
    }
    div[data-testid="stTabContent"] { padding-top: 10px; }

    /* Nested matrix tabs */
    div[data-testid="stTabs"] div[data-testid="stTabs"] > div[role="tablist"] {
        background: rgba(27,38,59,.58);
        border-radius: 12px;
    }
    div[data-testid="stTabs"] div[data-testid="stTabs"] div[role="tablist"] button {
        padding: 9px 13px !important;
        font-size: .88rem !important;
    }

    /* Data tables */
    div[data-testid="stDataFrame"], div[data-testid="stTable"] {
        border: 1px solid rgba(212,196,168,.22);
        border-radius: 14px;
        overflow: hidden;
        background: rgba(27,38,59,.8);
        box-shadow: 0 8px 24px rgba(0,0,0,.13);
    }
    div[data-testid="stDataFrame"] [role="grid"] {
        border-radius: 14px;
    }

    /* Inputs */
    .stTextInput input, .stSelectbox [data-baseweb="select"] > div,
    .stTextArea textarea {
        background: rgba(13,27,42,.78) !important;
        color: var(--cream) !important;
        border: 1px solid rgba(119,141,122,.65) !important;
        border-radius: 11px !important;
        min-height: 44px;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: var(--sand) !important;
        box-shadow: 0 0 0 2px rgba(212,196,168,.15) !important;
    }
    div[data-testid="stRadio"] label {
        color: var(--cream) !important;
    }
    div[data-testid="stRadio"] > div {
        gap: 10px;
    }

    /* Sage-green selection and active control accents */
    ::selection {
        background: rgba(119, 141, 122, .85);
        color: #F4F1DE;
    }
    input, button, [role="radio"], [role="checkbox"], [role="option"] {
        accent-color: #778D7A !important;
    }
    div[data-testid="stRadio"] [data-baseweb="radio"] svg {
        color: #778D7A !important;
    }
    div[data-testid="stRadio"] [data-baseweb="radio"] svg circle {
        fill: #778D7A !important;
        stroke: #778D7A !important;
    }
    div[data-testid="stCheckbox"] svg {
        color: #778D7A !important;
    }
    div[data-testid="stSlider"] [role="slider"] {
        background: #778D7A !important;
        border-color: #778D7A !important;
    }
    div[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
        background: #778D7A !important;
    }
    .stSelectbox [aria-selected="true"],
    [role="option"][aria-selected="true"] {
        background: rgba(119,141,122,.28) !important;
        color: #F4F1DE !important;
    }

    /* Buttons */
    .stButton > button {
        color: var(--ink) !important;
        background: linear-gradient(135deg, #D4C4A8, #F4F1DE) !important;
        border: 0 !important;
        border-radius: 11px !important;
        min-height: 44px;
        padding: 0 20px;
        font-weight: 800 !important;
        transition: transform .18s ease, box-shadow .18s ease;
        box-shadow: 0 6px 18px rgba(0,0,0,.18);
    }
    .stButton > button:hover {
        color: var(--ink) !important;
        transform: translateY(-2px);
        box-shadow: 0 10px 22px rgba(0,0,0,.25);
        border: 0 !important;
    }

    /* Alerts and separators */
    div[data-testid="stAlert"] {
        border-radius: 12px;
        border: 1px solid rgba(119,141,122,.55);
        background: rgba(27,38,59,.85);
        color: var(--cream);
    }
    hr {
        border-color: rgba(212,196,168,.18) !important;
        margin: 1.4rem 0 !important;
    }
    code {
        color: var(--sand) !important;
        background: rgba(13,27,42,.8) !important;
    }

    @media (max-width: 800px) {
        .block-container { padding: 1.2rem 1rem 2rem; }
        .hero { padding: 24px 22px; }
        button[data-baseweb="tab"] { padding: 9px 11px !important; }
    }
</style>
"""

st.markdown(custom_css, unsafe_allow_html=True)

@st.cache_data
def load_csv(filename):
    filepath = OUTPUT_DIR / filename
    if filepath.exists():
        return pd.read_csv(filepath)
    return None

@st.cache_data
def load_and_parse_data():
    pos_df = load_csv("positional_index.csv")
    positional_dict = {}
    if pos_df is not None:
        for _, row in pos_df.iterrows():
            term = row["term"]
            postings = ast.literal_eval(row["postings"])
            positional_dict[term] = {}
            for posting in postings:
                positional_dict[term][posting["doc_id"]] = posting["positions"]

    idf_df = load_csv("df_idf_matrix.csv")
    idf_dict = dict(zip(idf_df["term"], idf_df["idf"])) if idf_df is not None else {}

    norm_df = load_csv("normalized_tfidf_matrix.csv")
    document_vectors = {}
    doc_columns = [f"d{i}" for i in range(1, 11)]
    if norm_df is not None:
        for _, row in norm_df.iterrows():
            term = row["term"]
            for doc in doc_columns:
                weight = float(row[doc])
                if doc not in document_vectors:
                    document_vectors[doc] = {}
                document_vectors[doc][term] = weight

    return positional_dict, idf_dict, document_vectors, doc_columns


def get_phrase_matches(phrase, positional_dict):
    tokens = phrase.lower().split()
    if len(tokens) != 2: return {}, {}
    term1, term2 = tokens
    if term1 not in positional_dict or term2 not in positional_dict: return {}, {}
    
    docs1 = positional_dict[term1]
    docs2 = positional_dict[term2]
    common_docs = set(docs1.keys()) & set(docs2.keys())
    
    matched_docs = {}
    for doc in common_docs:
        positions1 = docs1[doc]
        positions2 = set(docs2[doc])
        starting_positions = [p for p in positions1 if (p + 1) in positions2]
        if starting_positions:
            matched_docs[doc] = sorted(starting_positions)
    return matched_docs, tokens

positional_dict, idf_dict, document_vectors, doc_columns = load_and_parse_data()

st.markdown("""
<div style="display:flex; gap:10px; flex-wrap:wrap; margin: 0 0 22px 0;">
  <div style="background:rgba(27,38,59,.72); border:1px solid rgba(212,196,168,.18);
              border-radius:12px; padding:10px 15px; color:#F4F1DE;">
    <span style="color:#D4C4A8; font-size:.72rem; letter-spacing:1px;">COLLECTION</span><br>
    <b>10 Documents</b>
  </div>
  <div style="background:rgba(27,38,59,.72); border:1px solid rgba(212,196,168,.18);
              border-radius:12px; padding:10px 15px; color:#F4F1DE;">
    <span style="color:#D4C4A8; font-size:.72rem; letter-spacing:1px;">INDEX</span><br>
    <b>Positional</b>
  </div>
  <div style="background:rgba(27,38,59,.72); border:1px solid rgba(212,196,168,.18);
              border-radius:12px; padding:10px 15px; color:#F4F1DE;">
    <span style="color:#D4C4A8; font-size:.72rem; letter-spacing:1px;">RETRIEVAL</span><br>
    <b>Phrase · Term · Boolean</b>
  </div>
</div>
""", unsafe_allow_html=True)


st.markdown("""
<div class="hero">
    <div class="eyebrow">Information Retrieval · Course Project</div>
    <div class="hero-title">Explore. Retrieve. Rank.</div>
    <div class="hero-subtitle">
        An interactive workspace for positional indexing, TF-IDF analysis,
        and query processing across your document collection.
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Part A: Positional Index", "Part B: TF & IDF Matrices", "Part C: Query Processing"])

with tab1:
    st.header("Positional Index")
    st.markdown("Displaying each term with the document IDs and 1-based token positions.")
    
    if positional_dict:
        formatted_data = []
        for term in sorted(positional_dict.keys()):
            docs = positional_dict[term]
            doc_strs = []
            for doc_id in sorted(docs.keys(), key=lambda x: int(x[1:])):
                positions = ", ".join(map(str, docs[doc_id]))
                doc_strs.append(f"{doc_id}: {positions}")
            formatted_data.append({"Term": term, "Document IDs and 1-based positions": "; ".join(doc_strs)})
        
        df_pos = pd.DataFrame(formatted_data)
        st.dataframe(df_pos, use_container_width=True, height=600)

with tab2:
    st.header("Term Statistics & Matrices")
    
    m_tab1, m_tab2, m_tab3, m_tab4, m_tab5, m_tab6 = st.tabs([
        "Raw TF", "Weighted TF", "DF & IDF", "TF-IDF", "Doc Vector Lengths", "Normalized TF-IDF"
    ])
    
    with m_tab1: st.subheader("Raw Term Frequency (TF) Matrix"); st.dataframe(load_csv("tf_matrix.csv"), use_container_width=True)
    with m_tab2: st.subheader("Weighted TF: 1 + log10(TF)"); st.dataframe(load_csv("weighted_tf_matrix.csv"), use_container_width=True)
    with m_tab3: st.subheader("Document Frequency (DF) and Inverse Document Frequency (IDF)"); st.dataframe(load_csv("df_idf_matrix.csv"), use_container_width=True)
    with m_tab4: st.subheader("TF-IDF Matrix"); st.dataframe(load_csv("tfidf_matrix.csv"), use_container_width=True)
    with m_tab5: st.subheader("Document Vector Lengths"); st.dataframe(load_csv("document_vector_lengths.csv"), use_container_width=True)
    with m_tab6: st.subheader("Normalized TF-IDF Matrix"); st.dataframe(load_csv("normalized_tfidf_matrix.csv"), use_container_width=True)

with tab3:
    st.header("Retrieval and Ranking")
    
    query_type = st.radio("Select Query Type", ["Phrase Query", "Term Query", "Boolean Query"], horizontal=True)
    st.markdown("---")

    if query_type == "Phrase Query":
        st.subheader("Phrase Query")
        col1, col2 = st.columns([3, 1])
        with col1: phrase = st.text_input("Enter a 2-word phrase:", value="online learning")
        with col2: st.write("") # Spacer
        if st.button("Run Phrase Query"):
            matched_docs, tokens = get_phrase_matches(phrase, positional_dict)
            if not matched_docs:
                st.warning("No documents found for this phrase.")
            else:
                st.markdown(f"#### Phrase query: \"{phrase}\"")
                match_data = []
                for doc in sorted(matched_docs.keys(), key=lambda x: int(x[1:])):
                    positions = matched_docs[doc]
                    pos_str = ", ".join(map(str, positions))
                    ranges = ", ".join([f"{p}-{p+1}" for p in positions])
                    match_data.append({"Matched document": doc, "Starting positions": pos_str, "Phrase token ranges": ranges})
                st.dataframe(pd.DataFrame(match_data), use_container_width=True)
                
                query_tfidf = {t: 1.0 * idf_dict.get(t, 0) for t in tokens}
                q_length = math.sqrt(sum(val**2 for val in query_tfidf.values()))
                norm_q_weights = {t: val / q_length for t, val in query_tfidf.items()}
                
                similarities = []
                for doc in matched_docs.keys():
                    doc_vec = document_vectors.get(doc, {})
                    score = sum(norm_q_weights[t] * doc_vec.get(t, 0) for t in tokens)
                    similarities.append((doc, round(score, 4)))
                similarities.sort(key=lambda item: (-item[1], int(item[0][1:])))
                
                st.markdown(f"#### Query vector length = {q_length:.6f}")
                vec_data = [{"Query term": t, "Weighted TF": 1.0000, "Query TF-IDF": round(query_tfidf[t], 4), "Normalized query weight": round(norm_q_weights[t], 4)} for t in tokens]
                st.dataframe(pd.DataFrame(vec_data), use_container_width=True)
                
                sim_data = [{"Matched document": doc, "Similarity": score} for doc, score in similarities]
                st.dataframe(pd.DataFrame(sim_data), use_container_width=True)
                
                ranking_str = " > ".join([doc for doc, score in similarities])
                st.success(f"**Ranking (highest similarity first):** {ranking_str}")

    elif query_type == "Term Query":
        st.subheader("Term Query")
        col1, col2 = st.columns([3, 1])
        with col1: term = st.text_input("Enter a single term:", value="online")
        with col2: st.write("")
        if st.button("Run Term Query"):
            term = term.lower()
            if term not in idf_dict:
                st.warning(f"Term '{term}' not found in the collection.")
            else:
                st.markdown(f"#### Term query: \"{term}\"")
                idf_val = idf_dict[term]
                q_length = idf_val
                
                st.markdown(f"#### Query vector length = {q_length:.6f}")
                vec_data = [{"Query term": term, "Weighted TF": 1.0000, "Query TF-IDF": round(idf_val, 4), "Normalized query weight": 1.0000}]
                st.dataframe(pd.DataFrame(vec_data), use_container_width=True)
                
                similarities = []
                for doc in doc_columns:
                    weight = document_vectors.get(doc, {}).get(term, 0)
                    if weight > 0: similarities.append((doc, round(weight, 4)))
                similarities.sort(key=lambda item: (-item[1], int(item[0][1:])))
                
                sim_data = [{"Matched document": doc, "Similarity": score} for doc, score in similarities]
                st.dataframe(pd.DataFrame(sim_data), use_container_width=True)
                
                ranking_str = " > ".join([doc for doc, score in similarities])
                st.success(f"**Ranking (highest similarity first):** {ranking_str}")

    elif query_type == "Boolean Query":
        st.subheader("Boolean Query")
        col1, col2, col3 = st.columns([2, 1, 2])
        with col1: phrase1 = st.text_input("Phrase 1", value="online learning")
        with col2: operator = st.selectbox("Operator", ["AND", "AND NOT"])
        with col3: phrase2 = st.text_input("Phrase 2", value="student assessment")
            
        if st.button("Run Boolean Query"):
            matches1, tokens1 = get_phrase_matches(phrase1, positional_dict)
            matches2, tokens2 = get_phrase_matches(phrase2, positional_dict)
            set1 = set(matches1.keys())
            set2 = set(matches2.keys())
            
            if operator == "AND":
                result_docs = set1.intersection(set2)
                query_tokens = list(dict.fromkeys(tokens1 + tokens2))
            else:
                result_docs = set1 - set2
                query_tokens = tokens1
            
            if not result_docs:
                st.warning("No documents found for this boolean query.")
            else:
                st.markdown(f"#### Boolean {operator}: \"{phrase1}\" {operator} \"{phrase2}\"")
                st.markdown(f"**Matching Documents:** {sorted(result_docs, key=lambda x: int(x[1:]))}")
                
                query_tfidf = {t: 1.0 * idf_dict.get(t, 0) for t in query_tokens}
                q_length = math.sqrt(sum(val**2 for val in query_tfidf.values()))
                norm_q_weights = {t: val / q_length for t, val in query_tfidf.items()}
                
                similarities = []
                for doc in result_docs:
                    doc_vec = document_vectors.get(doc, {})
                    score = sum(norm_q_weights[t] * doc_vec.get(t, 0) for t in query_tokens)
                    similarities.append((doc, round(score, 4)))
                similarities.sort(key=lambda item: (-item[1], int(item[0][1:])))
                
                st.markdown(f"#### Query vector length = {q_length:.6f}")
                vec_data = [{"Query term": t, "Weighted TF": 1.0000, "Query TF-IDF": round(query_tfidf[t], 4), "Normalized query weight": round(norm_q_weights[t], 4)} for t in query_tokens]
                st.dataframe(pd.DataFrame(vec_data), use_container_width=True)
                
                sim_data = [{"Matched document": doc, "Similarity": score} for doc, score in similarities]
                st.dataframe(pd.DataFrame(sim_data), use_container_width=True)
                
                ranking_str = " > ".join([doc for doc, score in similarities])
                st.success(f"**Ranking (highest similarity first):** {ranking_str}")