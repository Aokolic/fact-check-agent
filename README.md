# Fact-Check Agent

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![MCP](https://img.shields.io/badge/MCP-Server-6B46C1)](https://modelcontextprotocol.io/)
[![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant-DC244C)](https://qdrant.tech/)
[![Redis](https://img.shields.io/badge/Cache-Redis%207-DC382D?logo=redis&logoColor=white)](https://redis.io/)

面向中文新闻与舆情场景的多源事实核查 Agent 后端系统。系统结合 **两阶段 Hybrid RAG（BM25 + Qdrant + RRF + BGE-Reranker）**、**LangGraph 多步 Tool Calling 编排**、**标准 MCP Server（stdio / Streamable HTTP）**、**三维可信度与高权威冲突检测**、**Redis 检索缓存** 及 **SSE 流式引用溯源**，并提供完整可复现的检索、生成与延迟自动化评测套件。

---

## 系统架构

```mermaid
flowchart LR
    U[Client / Web Console] -->|POST /api/v1/fact-check/stream| API[FastAPI Async API]
    API --> N1[Node 1: decompose_claims\n拆解原子待核查主张]
    N1 --> N2[Node 2: gather_evidence\nLangGraph Tool Calling 循环]
    N2 --> T1[Tool: search_local_news_rag]
    N2 --> T2[Tool: web_search\nTavily / DuckDuckGo]
    T1 --> RC[(Redis 7 Cache)]
    RC -->|Cache Miss| HR[Hybrid RAG Engine\njieba BM25 + Qdrant Dense\n→ RRF k=60 → BGE-Reranker]
    HR --> QD[(Qdrant Vector Store)]
    N2 --> N3[Node 3: verify_and_score\n立场交叉比对 + 三维可信度 + 冲突预警]
    N3 --> N4[Node 4: synthesize_report\n强制引用溯源约束流式生成]
    N4 -->|SSE Events: stage / evidence / credibility / token / done| U
```

---

## 核心特性

* **两阶段 Hybrid RAG 检索引擎**：融合 `jieba` 词法稀疏检索（`BM25Okapi`）与 `shibing624/text2vec-base-chinese`（768 维 L2 归一化向量 + Qdrant 余弦检索），经 **RRF（Reciprocal Rank Fusion, $k=60$）** 合并候选，再由 **`BAAI/bge-reranker-base`** 交叉编码器精排 Top-5；支持本地模型优先加载（`local_files_only`）与优雅降级。
* **LangGraph 多步 Agent 与 Tool Calling**：基于 `StateGraph` 编排主张拆解、有界工具调用循环（`MAX_AGENT_STEPS` 防死循环）、多源证据去重编号（`[1]..[n]`）与立场交叉验证；通过统一 LLM 工厂支持 **DeepSeek** 与 **Google Gemini** 一键切换。
* **三维可信度模型与分歧预警**：综合 **来源权威性（40%，含虚假历史 50% 惩罚）**、**时效衰减（20%，每日衰减 5 分）** 与 **多源交叉验证（40%）** 输出 0–100 量化评分；当 $\ge 2$ 个高权威来源出现立场冲突时自动触发分歧预警并封顶总分。
* **实时 SSE 流式溯源与 Redis 缓存**：`POST /api/v1/fact-check/stream` 按阶段实时推送 `stage`、`claims`、`evidence`、`credibility`、`token`、`done` 事件并附带 TTFT 与引用合法性审计；异步 Redis 层对高频 Hybrid RAG 检索结果进行 SHA-256 归一化缓存。
* **标准 MCP Server 工具暴露（`app/mcp_server.py`）**：基于官方 Python `mcp` SDK 封装 `search_news_evidence`、`score_evidence_credibility`、`verify_claim` 三个 MCP Tool 与 `corpus://stats` Resource，支持 `stdio`（直接接入 Claude Desktop / Cursor / Antigravity）与 `streamable-http` 双传输协议。
* **可复现评测体系**：内置语料构建、4 路检索消融、LLM-as-a-Judge 生成幻觉与忠实度消融、Redis 冷/热延迟与 SSE TTFT 压测脚本。

---

## 评测与性能基准

> 测试环境：150 篇多源实时中文新闻语料 + 80 条正反事实核查测试集（`eval/dataset.jsonl`），Docker Redis 7 + Qdrant，`shibing624/text2vec-base-chinese` + `BAAI/bge-reranker-base`（CPU），`deepseek-chat`。

### 1. 检索消融（`eval/eval_retrieval.py`，80 Queries）

| Retrieval Mode | Recall@1 | Recall@5 | MRR@5 | Avg Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25_only` (`jieba` + BM25Okapi) | 91.2% | 100.0% | 0.9463 | 2.55 | 4.65 |
| `vector_only` (`text2vec-base-chinese`) | 95.0% | 100.0% | 0.9708 | 335.71 | 603.80 |
| `hybrid_rrf` (BM25 + Vector, RRF k=60) | 91.2% | 100.0% | 0.9531 | 247.75 | 512.75 |
| `hybrid_rerank` (RRF + `bge-reranker-base`) | **93.8%** | **100.0%** | **0.9667** | 3568.93 | 7844.70 |

* **工程洞察**：BGE-Reranker 将等权 RRF 的 Recall@1 从 `91.2%` 拉升至 **`93.8%`**（MRR@5 `0.9531 → 0.9667`）；同时量化暴露了 CPU 端 CrossEncoder 单次 ~3.5s 的计算瓶颈，直接指导了下方 Redis 检索缓存落地。

### 2. 引用溯源约束消融（`eval/eval_generation.py`，20 Queries，LLM-as-a-Judge）

| Prompt Setting | Citation Precision | Faithfulness | Hallucination Rate | Verdict Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| `baseline_prompt` | 100.0% | 74.5% | 95.0% | 65.0% |
| `strict_citation_grounded` | **100.0%** | **87.8% (+13.3 pp)** | **85.0% (-10.0 pp)** | **80.0% (+15.0 pp)** |

### 3. Redis 缓存与 SSE 延迟基准（`eval/bench_latency.py`，Docker Redis 7）

| Benchmark Item | P50 | P95 | Engineering Takeaway |
| :--- | :---: | :---: | :--- |
| Hybrid RAG Cold Miss (`hybrid_rerank`, 20q) | `2,243.99 ms` | `2,522.23 ms` | Embedding + Qdrant + CPU Reranker |
| Hybrid RAG Warm Hit (Redis 7, 20q) | **`2.46 ms`** | **`3.41 ms`** | **P50 提速 912×（延迟降 99.89%），P95 提速 740×** |
| LangGraph 4-Node SSE Agent (5q) | 报告首字 `44.3 s` / E2E `47.4 s` | 报告首字 `61.5 s` / E2E `64.0 s` | 流式正文输出仅 ~2.5–3.5s；主要耗时在上游 3 次串行 LLM 节点调用 |

---

## API 接口概览

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | 服务探活、Qdrant 后端类型、语料规模与 Redis 命中率统计 |
| `POST` | `/api/v1/ingest/rss` | 异步并发抓取内置多源中文 RSS 并增量重建 BM25 + Qdrant 索引 |
| `POST` | `/api/v1/search` | Hybrid RAG 检索（支持切换 `bm25_only`/`vector_only`/`hybrid_rrf`/`hybrid_rerank` 与缓存开关） |
| `POST` | `/api/v1/fact-check` | 同步 JSON 返回完整核查结论、三维可信度、工具轨迹与引用审计 |
| `POST` | `/api/v1/fact-check/stream` | **SSE 流式核查**（实时推送节点进度、证据卡片、可信度与逐字流式报告） |

---

## 快速开始

### 1. 启动依赖中间件（Redis + Qdrant）

```bash
docker compose up -d
```

### 2. 配置环境变量与安装依赖

```bash
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY 或 GEMINI_API_KEY（通过 LLM_PROVIDER=deepseek|gemini 切换）
uv sync --extra dev
```

### 3. 启动服务与流式演示台

```bash
uv run uvicorn app.main:app --reload --port 8000
```

打开 `http://127.0.0.1:8000/` 即可体验流式核查工作台，Swagger 文档位于 `http://127.0.0.1:8000/docs`。

### 4. 作为 MCP Server 接入外部 Agent（Claude Desktop / Cursor）

```bash
# stdio 模式（供本地 MCP Client 直接拉起）
uv run python -m app.mcp_server

# Streamable HTTP 模式
uv run python -m app.mcp_server --transport streamable-http --port 8001
```

暴露工具：`search_news_evidence`（Hybrid RAG + Redis 缓存检索）、`score_evidence_credibility`（三维可信度与高权威冲突检测）、`verify_claim`（LangGraph 完整四节点核查），以及 `corpus://stats` 资源端点。

### 5. 运行测试与复现评测

```bash
# 单元测试
uv run pytest -v

# 构建评测集并复现 3 组基准
uv run python -m eval.build_dataset --fetch-rss --num-docs 40
uv run python -m eval.eval_retrieval --dataset eval/dataset.jsonl
uv run python -m eval.eval_generation --dataset eval/dataset.jsonl --limit 20
uv run python -m eval.bench_latency --dataset eval/dataset.jsonl --search-queries 20 --agent-queries 5
```

---

## 目录结构

```text
fact-check-agent/
├── docker-compose.yml        # Redis 7 + Qdrant 编排
├── pyproject.toml            # uv 依赖与 pytest 配置
├── app/
│   ├── main.py               # FastAPI 路由与 SSE StreamingResponse
│   ├── mcp_server.py         # 标准 MCP Server（stdio / Streamable HTTP）
│   ├── core/                 # 配置、DeepSeek/Gemini 工厂、异步 Redis 缓存
│   ├── ingest/               # 多源异步 RSS 采集与 jieba 实体抽取
│   ├── rag/                  # BM25 + Qdrant + RRF + BGE-Reranker 混合检索
│   ├── credibility/          # 三维可信度量化与高权威冲突检测
│   └── agent/                # LangGraph StateGraph 编排与 Tool Calling
├── eval/                     # 评测集构建、检索/生成消融与延迟压测脚本
├── static/                   # 零构建 SSE 流式核查演示前端
└── tests/                    # pytest 单元与契约测试
```

---

## Roadmap

- [ ] 合并 `decompose_claims` 与 Tool Calling 为单轮 ReAct 规划，压缩端到端 Agent 延迟至 `<10s`
- [ ] 引入加权 RRF（Vector/BM25 动态权重）与同主题 Hard Negative 评测集
- [ ] 接入语义缓存（Semantic Cache）以对语义等价核查请求实现毫秒级复用
