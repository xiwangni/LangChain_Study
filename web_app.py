import streamlit as st
import os
import shutil

# --- 1. 基础配置 ---
st.set_page_config(page_title="HarmonyOS 智能助手", page_icon="🤖", layout="wide")

# 强制清空代理，防止 SSL 报错
os.environ['HTTP_PROXY'] = ''
os.environ['HTTPS_PROXY'] = ''
os.environ['ALL_PROXY'] = ''

# 🔴 请确保 Key 是正确的
os.environ["DASHSCOPE_API_KEY"] = "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 定义存储路径
DB_PATH = "faiss_index_store"
UPLOAD_FOLDER = "uploaded_files"

# 确保上传文件夹存在
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


# --- 2. 核心函数：处理上传的文件 ---
def process_uploaded_file(uploaded_file):
    # 保存文件到本地
    file_path = os.path.join(UPLOAD_FOLDER, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.toast(f"正在读取 {uploaded_file.name}...", icon="📖")

    # 使用 PyMuPDF 读取
    try:
        loader = PyMuPDFLoader(file_path)
        docs = loader.load()
    except Exception as e:
        st.error(f"❌ 文件读取失败: {e}")
        return None

    # 安全检查：防止空文件或扫描件导致崩溃
    if not docs or len(docs) == 0:
        st.error("⚠️ 警告：无法从该 PDF 中提取文字！\n可能原因：它是纯图片的扫描件，或文件为空。")
        return None

    # 切分文档
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=100, separators=["\n\n", "\n", "。", "！", "？"]
    )
    splitted_docs = text_splitter.split_documents(docs)

    # 二次检查：防止切分后为空
    if not splitted_docs:
        st.error("⚠️ 警告：文档内容过短，无法处理。")
        return None

    # 向量化并保存
    st.toast("正在构建知识库...", icon="💾")
    embeddings = DashScopeEmbeddings(model="text-embedding-v1")
    vector_store = FAISS.from_documents(splitted_docs, embeddings)
    vector_store.save_local(DB_PATH)

    return vector_store


# --- 3. 获取 Chain (带缓存) ---
def get_chain(vector_store=None):
    embeddings = DashScopeEmbeddings(model="text-embedding-v1")

    # 如果没传 vector_store，尝试加载本地的
    if vector_store is None:
        if os.path.exists(DB_PATH):
            vector_store = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
        else:
            return None

    retriever = vector_store.as_retriever()

    template = """
    你是一个智能文档助手。请基于【上下文】回答问题。

    【上下文】：
    {context}

    【用户问题】：
    {question}
    """
    prompt = ChatPromptTemplate.from_template(template)
    model = ChatTongyi(model="qwen-turbo")

    chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | model
            | StrOutputParser()
    )
    return chain


# --- 4. 界面布局 ---
st.title("🤖 HarmonyOS 论文问答助手 v3.0")

# 侧边栏
with st.sidebar:
    st.header("📂 文档上传")
    uploaded_file = st.file_uploader("上传 PDF 论文", type=["pdf"])

    if uploaded_file:
        if st.button("开始学习该文档"):
            with st.spinner("AI 正在阅读中..."):
                vector_store = process_uploaded_file(uploaded_file)
                if vector_store:
                    st.success("学习完成！")
                    st.rerun()  # 强制刷新页面以加载新知识库

# 主聊天界面
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "你好！请在左侧上传 PDF，然后问我问题吧！"}]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

chain = get_chain()

if prompt := st.chat_input():
    if not chain:
        st.error("❌ 请先在左侧上传一个 PDF 文件！")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            stream_res = chain.stream(prompt)
            full_res = ""
            for chunk in stream_res:
                full_res += chunk
                placeholder.markdown(full_res + "▌")
            placeholder.markdown(full_res)

        st.session_state.messages.append({"role": "assistant", "content": full_res})