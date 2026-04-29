# Book RAG Demo

这是一个基于 LangChain、FAISS 和 OpenRouter 的 PDF 问书 Demo。

## 功能

- 读取本地 PDF
- 将 PDF 内容切分成文本块
- 使用本地 embedding 建立 FAISS 向量索引
- 根据用户问题检索相关内容
- 调用 OpenRouter 模型生成回答

## 项目结构

```text
book-agent-demo/
├── ask_book.py
├── requirements.txt
├── README.md
└── .gitignore
