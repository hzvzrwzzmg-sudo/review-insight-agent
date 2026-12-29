# 商品评论洞察与知识库 Agent

个人展示项目，作者：张梦娇。  
面向 AI 应用 / Agent 开发岗位面试，用来演示：评论分析流水线、LangGraph 编排、结构化输出校验、RAG 知识库问答。

这不是某家公司的生产系统，也不包含真实业务指标。示例评论和售后规则均为自编模拟数据。

---

## 项目背景

电商和零售团队每天会收到大量商品评论。人工翻评论效率低，而且很难同时回答这些问题：

- 这批评论整体是好评还是差评？
- 用户反复提到的优点、缺点是什么？
- 问题出在商品本身，还是物流、价格、售后？
- 分析完之后，运营能不能直接追问：“耳机断连应该怎么处理？”

本项目把上述流程做成一个可演示的 Agent：

1. 读入评论（示例数据 / 粘贴 / 上传）
2. 清洗去重
3. 情感分类
4. 提取核心观点和产品优缺点
5. 按商品、物流、价格、售后、服务做方面级情感分析
6. 生成分析报告
7. 把分析结果和业务知识写入向量库，支持针对这批评论提问

没有 API Key 时自动进入**演示模式**，面试官可以直接打开页面看完整流程。

---

## 功能一览

| 能力 | 说明 |
| --- | --- |
| 多种输入 | 内置示例、粘贴文本、上传 CSV / TXT / JSON |
| 清洗去重 | Pandas 去空白、过短文本，按内容指纹去重 |
| 情感分类 | 正面 / 中性 / 负面 |
| 观点提取 | 核心观点、产品优点、产品缺点 |
| 方面级分析 | 商品、物流、价格、售后、服务 |
| 分析报告 | 概览、关键发现、建议，可下载 Markdown |
| LangGraph 编排 | 每个步骤是一个节点，状态在节点间传递 |
| 结构化校验 | JSON Schema + Pydantic，格式不对自动重试 |
| 知识库问答 | 检索分析结果 + 业务知识后回答 |
| 演示模式 | 无 Key 可跑通全流程 |
| 网页界面 | Streamlit 展示输入、节点过程、图表、报告、问答 |
| API | FastAPI 提供 `/health` `/analyze` `/ask` |

---

## 技术栈

与简历中的应用开发栈对齐，并在本仓库里真正用到：

- **Python / Pandas / Pydantic / JSON Schema**：数据处理与结构化校验
- **Prompt Engineering / Function Calling**：在线模式约束模型按 Schema 输出
- **Qwen（DashScope OpenAI 兼容接口）**：默认大模型入口，也可换成其他兼容服务
- **LangChain / LangGraph**：模型调用封装与多节点编排、失败重试
- **RAG / Embedding**：分析结果与业务知识入库后检索问答
- **FastAPI / Streamlit**：接口与演示页面
- **Docker**：一条命令启动演示环境

关于简历中的 **BGE / Milvus / Elasticsearch**：

- 当前默认为了方便本地和免费演示，使用 **Chroma + 本地哈希向量**（演示模式）或 **兼容接口 Embedding**（在线模式）。
- 生产替换方式见下文「向量库与 Embedding 替换」。BGE 可作为本地 Embedding 模型；Milvus 可替换 Chroma；Elasticsearch 可替换当前的关键词重合重排。

---

## 架构图

```mermaid
flowchart LR
    subgraph UI["展示层"]
        ST["Streamlit 页面"]
        API["FastAPI"]
    end

    subgraph Graph["LangGraph 分析图"]
        N1["读取评论"]
        N2["清洗去重"]
        N3["情感分类"]
        N4["观点提取"]
        N5["方面级情感"]
        N6["生成报告"]
        N7["构建知识库"]
        N1 --> N2 --> N3 --> N4 --> N5 --> N6 --> N7
    end

    subgraph Model["模型与校验"]
        DEMO["演示模式：本地规则"]
        LLM["在线模式：Qwen 兼容接口"]
        VAL["JSON Schema + Pydantic"]
        DEMO --> VAL
        LLM --> VAL
    end

    subgraph KB["知识库"]
        EMB["Embedding"]
        VS["Chroma 本地向量库"]
        DOC["业务知识 + 分析结果"]
        DOC --> EMB --> VS
    end

    ST --> Graph
    API --> Graph
    N3 --> Model
    N4 --> Model
    N5 --> Model
    N6 --> Model
    N7 --> KB
    ST --> QA["知识库问答"]
    QA --> VS
```

---

## LangGraph 节点说明

状态 `ReviewInsightState` 会保存原始输入、清洗结果、各步模型输出、节点事件和知识库条数。页面上的「节点过程」就是这些事件。

| 节点 | 做什么 | 失败时 |
| --- | --- | --- |
| `ingest` | 读取示例 CSV，或解析粘贴/上传内容 | 没有评论则直接报错，不重试 |
| `clean_dedupe` | 去空、去过短、按指纹去重 | 清洗后为空则报错 |
| `sentiment_classify` | 逐条判断正面/中性/负面 | 网络或结构化失败可重试 |
| `extract_opinions` | 抽核心观点、优点、缺点 | 同上 |
| `aspect_sentiment` | 五个方面的提及次数和情感计数 | 同上 |
| `generate_report` | 汇总成可读报告 | 同上 |
| `build_knowledge` | 把评论、结论、业务知识写入向量库 | 向量库异常可重试 |

调用大模型的节点配置了 `RetryPolicy(max_attempts=3)`。  
注意：LangGraph 默认**不会**重试 `ValueError`。因此本项目把「JSON 解析失败 / Pydantic 校验失败」包装成 `StructuredOutputError`，这样节点级重试才会生效。

---

## 结构化输出校验与重试

在线模式不会直接相信模型返回的一段自由文本，流程是：

1. 用 Pydantic 模型导出 JSON Schema，写进 Prompt。
2. 优先尝试 Function Calling / `with_structured_output`。
3. 如果服务端不支持，再让模型输出 JSON 文本。
4. 本地用 Pydantic 做最终校验：字段缺失、枚举值不对、分数越界都会失败。
5. 失败时把错误原因塞回 Prompt，要求模型按 Schema 重出。
6. 超过重试次数后，节点失败，页面能看到失败信息。

对应代码：`src/review_insight/structured.py`、`src/review_insight/models.py`。

---

## 知识库检索设计

分析结束后，`build_knowledge` 会写入这些片段：

- 每条清洗后的评论（含情感标签）
- 核心观点、优点、缺点
- 五个方面的统计摘要
- 完整报告
- `data/business_knowledge.md` 里的模拟商品说明、物流、价格、售后规则

检索步骤：

1. 把用户问题做成向量
2. 在 Chroma 中取 Top-K
3. 用关键词重合做轻量重排（弥补演示向量语义能力有限）
4. 演示模式：把命中片段整理成回答
5. 在线模式：把命中片段交给大模型，要求只根据资料作答

问答入口在页面第 5 个页签，也可以调 `POST /ask`。

### 向量库与 Embedding 替换

| 当前实现 | 可替换为 | 原因 |
| --- | --- | --- |
| 本地哈希向量（演示） | BGE-small-zh 等中文 Embedding | 演示模式不能依赖下载大模型或外网 |
| OpenAI 兼容 Embedding（在线） | BGE 服务 / 其他 Embedding API | 与现有兼容接口并列即可 |
| Chroma 本地文件 | Milvus | 单机演示用 Chroma 更轻；多实例、大规模数据再上 Milvus |
| 关键词重合重排 | Elasticsearch | 评论量大、需要复杂过滤和全文检索时更合适 |

---

## 演示模式说明

满足任一条件即进入演示模式：

- `.env` 中 `DEMO_MODE=true`
- 没有配置 `OPENAI_API_KEY` / `DASHSCOPE_API_KEY`

演示模式特点：

- **不调用大模型，不需要 API Key**
- 情感、观点、方面分析走本地词典规则
- Embedding 走本地哈希向量
- 问答返回检索摘要，而不是模型改写
- 页面侧边栏会标明当前是演示模式

演示模式用来证明流程、状态、校验、检索和界面是通的。它不能代表 Qwen 的真实分析效果。配置 Key 并设置 `DEMO_MODE=false` 后，才会走在线模型。

---

## 本地运行

环境：Python 3.11+。

### 一条命令启动页面

```bash
bash run.sh
```

浏览器打开 [http://127.0.0.1:8501](http://127.0.0.1:8501)。  
默认 `DEMO_MODE=true`，无需 Key。

如果已经装好依赖，也可以：

```bash
make run
```

### 在线模式（可选）

```bash
cp .env.example .env
# 编辑 .env：填入自己的 Key，并把 DEMO_MODE 改为 false
```

默认请求：

- `OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`
- `OPENAI_MODEL=qwen-plus`

密钥只放在本地 `.env`，该文件已被 `.gitignore` 忽略。

### 跑测试

```bash
make test
```

### 启动 FastAPI（可选）

```bash
make api
```

文档地址：[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Docker

```bash
docker build -t review-insight-agent .
docker run --rm -p 8501:8501 review-insight-agent
```

镜像默认演示模式。若要在线模式，运行时再传入环境变量，不要把 Key 写进镜像。

---

## 免费公开演示部署

下面两种方式都可以在不购买服务器的情况下公开访问。需要你自己的平台账号，本仓库不会、也无法代为注册。

### Streamlit Community Cloud

1. 把本仓库推到 GitHub（公开）。
2. 打开 [https://share.streamlit.io](https://share.streamlit.io) ，用 GitHub 登录。
3. New app，选择本仓库、分支，Main file 填 `streamlit_app.py`。
4. 在 Advanced settings 里可加环境变量：`DEMO_MODE=true`。
5. 部署完成后会得到一个 `*.streamlit.app` 链接，可发给面试官。

依赖以仓库根目录的 `requirements.txt` 为准。演示模式不需要在云端配置任何密钥。

### Hugging Face Spaces

1. 新建 Space，SDK 选 **Streamlit**。
2. 把本仓库文件同步到 Space（至少包含 `streamlit_app.py`、`requirements.txt`、`src/`、`data/`）。
3. 在 Space 设置中可添加 `DEMO_MODE=true`。
4. 等待构建完成后，用 Space 的公开链接演示。

如果平台构建超时，优先确认没有把 `.chroma/`、虚拟环境或截图以外的大文件传上去。

---

## 界面截图

以下截图均在演示模式下截取，数据为内置模拟评论。

### 输入与示例数据

![输入页](docs/screenshots/01_input.png)

### 节点执行过程

![节点过程](docs/screenshots/02_pipeline.png)

### 统计图表

![统计图表](docs/screenshots/03_stats.png)

### 分析报告

![分析报告](docs/screenshots/04_report.png)

### 知识库问答

![知识库问答](docs/screenshots/05_qa.png)

---

## 目录结构

```text
.
├── streamlit_app.py          # 演示页面
├── src/review_insight/
│   ├── graph.py              # LangGraph 节点与重试
│   ├── structured.py         # JSON Schema + Pydantic + 重试
│   ├── demo_engine.py        # 无 Key 演示规则
│   ├── knowledge.py          # 向量检索
│   ├── api.py                # FastAPI
│   └── ...
├── data/
│   ├── sample_reviews.csv    # 模拟评论
│   └── business_knowledge.md # 模拟业务知识
├── tests/
├── docs/面试讲解.md
├── Dockerfile
└── run.sh
```

---

## 面试时建议怎么演示

1. 先说明这是个人项目，数据是模拟的。
2. 打开页面，强调当前是演示模式，没有使用任何密钥。
3. 用内置示例跑一遍，指出示例里故意放了重复评论和空行。
4. 按节点讲：清洗 → 情感 → 观点 → 方面 → 报告 → 入库。
5. 打开问答，问「耳机单耳没声音怎么走售后」，展示检索到了评论和售后规则。
6. 如果面试官关心模型效果，再说明在线模式如何接 Qwen，以及结构化失败如何重试。

更完整的讲解稿和追问参考见 [docs/面试讲解.md](docs/面试讲解.md)。
