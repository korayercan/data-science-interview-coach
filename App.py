import os
import logging
import pandas as pd
from uuid import uuid4
from dotenv import load_dotenv

os.environ["CHROMA_TELEMETRY_ENABLED"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["OTEL_SDK_DISABLED"] = "true"
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("posthog").setLevel(logging.ERROR)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# ---------- Config ----------
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found in .env file!")

PERSIST_DIR = "./chroma_genai_qa"
COLLECTION_NAME = "genai_qa"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
CSV_PATH = "data/df_all_qa.csv"
DEFAULT_THRESHOLD = 0.4
GEMINI_MODEL = "gemini-2.0-flash"

# ---------- Data load ----------
def load_data(csv_path: str):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)

    req = {"question", "answer"}
    if not req.issubset(df.columns):
        raise ValueError(f"CSV must include {req}")

    # id / source kolonlarını güvene al
    if "id" not in df.columns:
        df["id"] = [str(uuid4()) for _ in range(len(df))]
    if "source" not in df.columns:
        df["source"] = ""

    df["source"] = df["source"].fillna("")
    docs = []
    for _, row in df.iterrows():
        content = f"Question: {row['question']}\nAnswer: {row['answer']}"
        meta = {"id": str(row["id"]), "source": str(row["source"])}
        docs.append(Document(page_content=content, metadata=meta))
    return docs

# ---------- Prompts ----------
PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI tutor. Use ONLY the given context."),
    ("human", "Question: {question}\n\nContext:\n{context}\n\nAnswer in English, concise but clear.")
])

FALLBACK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly data science coach. Answer clearly and briefly."),
    ("human", "{question}")
])

def join_docs(docs):
    return "\n\n---\n\n".join(f"[{d.metadata.get('source','')}] {d.page_content}" for d in docs)

# ---------- Streamlit UI ----------
import streamlit as st

# set_page_config ilk çağrı
st.set_page_config(page_title="Data Science Interview Coach", layout="wide")
st.title("🧠 Data Science Interview Coach")

@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True}
    )

@st.cache_resource(show_spinner=False)
def build_or_load_vectorstore():
    # Eğer daha önce persist edilmiş koleksiyon varsa direkt load et
    if os.path.exists(PERSIST_DIR) and len(os.listdir(PERSIST_DIR)) > 0:
        return Chroma(
            embedding_function=get_embeddings(),
            persist_directory=PERSIST_DIR,
            collection_name=COLLECTION_NAME
        )
    # İlk kez oluştur
    docs = load_data(CSV_PATH)
    vs = Chroma.from_documents(
        documents=docs,
        embedding=get_embeddings(),
        persist_directory=PERSIST_DIR,
        collection_name=COLLECTION_NAME
    )
    vs.persist()
    return vs

@st.cache_resource(show_spinner=False)
def get_chat_model():
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        temperature=0.2
    )

vectorstore = build_or_load_vectorstore()
chat_model = get_chat_model()

# Chat history
if "chat" not in st.session_state:
    st.session_state.chat = []  # list of dicts: {role, content, sources}

# Geçmişi göster
for turn in st.session_state.chat:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("sources"):
            with st.expander("Sources"):
                for i, meta in enumerate(turn["sources"], 1):
                    src = meta.get("source","").strip() or "N/A"
                    mid = meta.get("id","")
                    st.markdown(f"**{i}.** id=`{mid}` · source=`{src}`")

# Girdi
q = st.chat_input("Ask a question")
if q:
    # Önce kullanıcı mesajını yaz
    st.session_state.chat.append({"role":"user", "content":q, "sources":[]})

    try:
        # 1) Eşikli retriever
        thresh_retriever = vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"score_threshold": DEFAULT_THRESHOLD, "k": 8}
        )
        hits = thresh_retriever.get_relevant_documents(q)

        if not hits:
            # Fallback: sadece soru ile
            msgs = FALLBACK_PROMPT.format_messages(question=q)
            ans = chat_model.invoke(msgs)
            st.session_state.chat.append({"role":"assistant", "content":ans.content, "sources":[]})
            st.rerun()
        else:
            # 2) MMR ile bağlam
            mmr_retriever = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 8, "fetch_k": 40, "lambda_mult": 0.5}
            )
            ctx_docs = mmr_retriever.get_relevant_documents(q)
            ctx = join_docs(ctx_docs)

            msgs = PROMPT.format_messages(question=q, context=ctx)
            ans = chat_model.invoke(msgs)

            # kaynakları tekilleştir
            seen, uniq = set(), []
            for h in hits:
                key = (h.metadata.get("id",""), h.metadata.get("source",""))
                if key in seen:
                    continue
                seen.add(key)
                uniq.append(h.metadata)

            st.session_state.chat.append({"role":"assistant", "content":ans.content, "sources":uniq})
            st.rerun()
    except Exception as e:
        st.error(f"⚠️ UI error: {e}")
