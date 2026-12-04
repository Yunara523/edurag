# EduRAG 智能问答系统

基于 FastAPI 的教育领域智能问答系统，融合 FAQ 精确检索与 RAG 检索增强生成，支持多路召回、重排序、流式输出和知识库在线维护。

## 功能

- FAQ 问答：MySQL 存储问答对，BM25 检索召回
- RAG 问答：Milvus 向量检索，支持 BGE-M3 嵌入与 BGE Reranker 精排
- 意图识别与策略路由：根据问题类型自动选择 FAQ 或 RAG
- 多路召回融合：向量检索、BM25 与重排序结果融合
- 会话管理：Redis 保存会话历史并支持缓存
- 知识库管理：在线上传、删除文档并重建索引
- 流式输出：WebSocket 与 SSE 逐步返回答案
- 容器化部署：Docker Compose 一键启动应用、MySQL、Redis 与 Milvus

## 技术栈

- Python 3.10 / FastAPI / Uvicorn
- LangChain / OpenAI SDK
- Milvus / MySQL / Redis
- BGE-M3 / BGE Reranker
- Docker / Docker Compose

## 目录结构

```text
.
├── app.py
├── main.py
├── base/
├── cache/
├── mysql_qa/
├── rag_qa/
├── static/
├── test_code/
├── config.ini
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## 快速开始

1. 复制环境变量模板并填写配置：

```bash
cp .env.example .env
```

2. 启动服务：

```bash
docker compose up -d --build
```

3. 访问 `http://localhost:8090`。

## 配置说明

- `config.ini`：数据库、向量库、检索参数、LLM 与应用配置
- `.env`：容器编排使用的环境变量，覆盖默认配置
- `rag_qa/models/`：嵌入与重排序模型目录，需自行下载模型权重
- `rag_qa/ai_data/`：知识库文档目录
