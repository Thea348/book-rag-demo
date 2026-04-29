import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings


PDF_PATH = "book.pdf"


def format_docs(docs):
    parts = []
    for doc in docs:
        page = doc.metadata.get("page", None)
        page_text = f"第 {page + 1} 页" if page is not None else "未知页"
        parts.append(f"[{page_text}]\n{doc.page_content}")
    return "\n\n".join(parts)


def build_retriever(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    print(f"读取到 {len(docs)} 页")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(docs)

    print(f"切分得到 {len(chunks)} 个文本块")

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore.as_retriever(search_kwargs={"k": 4})


def build_llm():
    return ChatOpenAI(
        model="tencent/hy3-preview:free",
        temperature=0,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        default_headers={
            "HTTP-Referer": "http://localhost:3000",
            "X-OpenRouter-Title": "book-demo",
        },
    )


def answer_question(llm, retriever, question: str):
    docs = retriever.invoke(question)
    context = format_docs(docs)

    prompt = f"""
你是一个阅读助手。请严格根据提供的上下文回答问题。
如果上下文中没有答案，就直接说：“我无法从这本书的已检索内容中确定答案。”

问题：
{question}

上下文：
{context}
"""

    result = llm.invoke(prompt)

    print("\n命中的页码：")
    for doc in docs:
        page = doc.metadata.get("page", None)
        if page is not None:
            print(f"- 第 {page + 1} 页")

    return result.content


def main():
    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError("请先设置 OPENROUTER_API_KEY")

    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"找不到文件: {PDF_PATH}")

    retriever = build_retriever(PDF_PATH)
    llm = build_llm()

    print("书籍已载入，可以开始提问。输入 quit 退出。")

    while True:
        question = input("\n你的问题：").strip()

        if question.lower() in {"quit", "exit"}:
            break

        answer = answer_question(llm, retriever, question)

        print("\n回答：")
        print(answer)


if __name__ == "__main__":
    main()
