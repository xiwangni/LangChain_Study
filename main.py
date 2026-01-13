import os
import time

# --- 1. 网络环境修正 ---
os.environ['HTTP_PROXY'] = ''
os.environ['HTTPS_PROXY'] = ''
os.environ['ALL_PROXY'] = ''

# --- 2. 导入依赖 ---
# 🔴 修改点1：改用更强大的 PyMuPDFLoader
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ================= 配置区域 =================
# 🔴 记得确认 Key 是否填好
os.environ["DASHSCOPE_API_KEY"] = "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

DB_INDEX_PATH = "faiss_index_store"


# ===========================================

def load_and_process_documents():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_path = os.path.join(current_dir, "knowledge.pdf")
    txt_path = os.path.join(current_dir, "knowledge.txt")

    docs = []
    if os.path.exists(pdf_path):
        print(f"📄 发现 PDF 文件: {pdf_path}")
        # 🔴 修改点2：使用 PyMuPDFLoader 读取，它不会报那个 ignored 错误
        loader = PyMuPDFLoader(pdf_path)
        docs = loader.load()
    elif os.path.exists(txt_path):
        print(f"📄 发现 TXT 文件: {txt_path}")
        loader = TextLoader(txt_path, encoding='utf-8')
        docs = loader.load()
    else:
        print("❌ 错误：目录下没有找到 knowledge.pdf 或 knowledge.txt！")
        return None

    print(f"✅ 成功读取文档，共 {len(docs)} 页/部分")

    print("✂️ 正在智能切分文档...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", "！", "？", "，"]
    )
    return text_splitter.split_documents(docs)


def get_vector_store():
    embeddings = DashScopeEmbeddings(model="text-embedding-v1")

    if os.path.exists(DB_INDEX_PATH):
        print("💾 发现本地向量数据库，正在加载...")
        return FAISS.load_local(DB_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)

    else:
        print("🚀 第一次运行，正在初始化知识库 (需要联网)...")
        splitted_docs = load_and_process_documents()

        if not splitted_docs:
            return None

        # 增加一个进度提示
        print(f"📡 正在调用 DashScope 进行向量化 (文档块数: {len(splitted_docs)})...")
        print("⏳ 请耐心等待，如果文档较大可能需要 1-2 分钟...")

        vector_store = FAISS.from_documents(splitted_docs, embeddings)
        vector_store.save_local(DB_INDEX_PATH)
        print("✅ 数据库已保存！")
        return vector_store


def run_chat_loop():
    print("\n🤖 === 通义千问 v2.0 知识库助手 (PyMuPDF版) ===")

    vector_store = get_vector_store()
    if not vector_store:
        return

    retriever = vector_store.as_retriever()

    template = """
    你是一个专业的文档助手。
    请基于以下【上下文】回答用户的问题。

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

    print("✅ 系统就绪！(输入 'exit' 退出)")

    while True:
        question = input("\n🙋 请提问: ").strip()
        if question.lower() in ['exit', 'quit', '退出']:
            break
        if not question:
            continue

        try:
            print("⏳ ...", end="", flush=True)
            response = chain.invoke(question)
            print(f"\r🤖 回答: \n{response}")
        except Exception as e:
            print(f"\n❌ 错误: {e}")


if __name__ == "__main__":
    run_chat_loop()