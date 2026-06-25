# MiniCode-Lite

MiniCode-Lite 是一个本地 AI Coding Agent 运行时。它不是简单封装 LLM API，而是围绕真实代码仓库中的 Agent 执行问题，拆解并实现模型适配、工具调用、权限审查、工作区隔离、快照回滚、项目记忆、代码图谱和控制平面等核心能力。

这个项目的目标是把 Coding Agent 背后的运行机制做清楚、做可控、做可扩展，而不是追求一个完整 IDE 产品。

## 仓库说明

这个仓库发布为 **MiniCode-Agent**，Python 包名为 `minicode-agent`，运行时包名为 `minicode_lite`。

- 默认运行只依赖 Python 标准库。
- 向量记忆是可选能力，需要额外安装 `numpy`、`onnxruntime` 和 `tokenizers`。
- `.env`、运行时数据库、沙箱、快照、IDE 配置、缓存和本地模型权重不会提交到仓库。
- `bge-small-zh-v1.5/` 是本地可选嵌入模型目录；如需向量检索，请自行准备对应 ONNX 模型文件。

## 安装

建议使用 Python 3.9+。

```bash
git clone https://github.com/nova-chaser/MiniCode-Agent.git
cd MiniCode-Agent
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
```

如需启用向量记忆：

```bash
pip install -e ".[vector]"
```

复制 `.env.example` 为 `.env`，填入 OpenAI、DeepSeek 或 Anthropic 的 API Key 后即可运行：

```bash
python -m minicode_lite.main
# 或安装后直接运行
minicode
```

## 核心能力

- 多轮 Agent Loop 与函数工具调用
- OpenAI-compatible、DeepSeek、Anthropic 模型适配
- CLI 会话保存与恢复
- 工具自动发现与 JSON Schema 暴露
- 只读工具并发执行，写入类工具串行执行
- Human-in-the-loop 权限审查
- 按工作区持久化 allow / deny 决策
- 工作区副本沙箱，用于风险修改和测试运行
- 写文件前快照与回滚
- 用户偏好记忆、项目级记忆和 CodeGraph 三层记忆架构
- 基于 Python AST 的项目级代码图谱
- 上下文压缩、反馈控制和自愈机制
- 可选 MCP 外部工具接入
- 可选 Sub-Agent 任务委派
- Skills 发现与懒加载

## 为什么做这个项目

很多轻量 Coding Agent 项目停留在“把用户问题发给 LLM，然后执行命令”的阶段。但一旦 Agent 被允许操作真实本地仓库，就会遇到一批工程问题：

- 如何隔离不同模型供应商的 API 差异？
- 如何执行多个工具调用，同时避免并发写文件导致状态污染？
- 如何防止 Agent 静默执行危险命令？
- 如何让 Agent 记住项目规则、设计决策和用户偏好？
- 如何减少 Agent 对代码仓库的盲目搜索？
- 如何在长上下文和多步任务中保持稳定？
- 如何在写错文件、测试失败或用户要求撤销时恢复状态？

MiniCode-Lite 将这些问题拆成独立模块，让每个部分都可以单独测试、替换和扩展。

## 架构概览

```text
main.py
  |
  v
agent.py
  |
  +-- model/              模型适配层
  +-- tools/              工具注册、工具 schema、工具调度
  +-- permissions.py      权限审查与持久化决策
  +-- memory/             用户记忆、项目记忆、CodeGraph
  +-- compact/            上下文估算与压缩
  +-- control_plane/      反馈控制、监督与自愈
  +-- mcp/                MCP 外部工具接入
  +-- sub_agent.py        子 Agent 任务执行
  +-- snapshots.py        文件快照与回滚
  +-- workspace_sandbox.py 工作区副本沙箱
```

更详细的设计说明见 [docs/architecture.md](docs/architecture.md)。

## 核心设计

### Agent 主循环

`agent.py` 负责运行时主循环：

1. 根据用户输入、会话历史、记忆和技能摘要构建消息。
2. 调用当前模型适配器。
3. 解析普通回复或工具调用。
4. 对工具调用进行权限审查。
5. 通过工具调度器执行工具。
6. 将工具结果反馈给模型。
7. 在任务结束后沉淀交互记忆和项目级记忆。

这样可以让 Agent 行为、模型供应商、工具实现和记忆系统保持相对独立。

### 工具系统

`tools/` 目录中的工具会被自动发现，并以函数调用 schema 暴露给模型。内置工具包括文件读取、文件写入、命令执行、网页抓取、任务规划、任务委派、代码审查、JSON 工具、CodeGraph 查询、项目记忆、回滚和工作区沙箱。

`tools/scheduler.py` 根据工具能力标签进行调度：

- 只读工具和并发安全工具可以并发执行。
- 写入类和破坏性工具必须串行执行。
- 同一批次内重复读取相同文件会去重和缓存。
- 写入成功后会让对应读取缓存失效。

这相当于为 Agent 工具执行实现了一层简单的共享/排他访问模型。

### 权限审查

`permissions.py` 在风险操作执行前加入人工确认层。它会识别递归删除、权限提升、破坏性 Git 操作、强制推送、包发布、解释器执行等风险模式。

用户可以选择一次性允许/拒绝，也可以将决策持久化到当前工作区。这样不同项目之间不会共享信任边界。

### 工作区副本沙箱

`workspace_sandbox.py` 会在 `.minicode/sandboxes/<id>/workspace` 下创建当前项目的隔离副本。Agent 可以在副本里写文件、运行命令、查看 diff，然后选择应用到真实工作区或丢弃沙箱。

应用沙箱变更前会先创建文件快照，因此流程是：

```text
创建沙箱 -> 在副本中修改和测试 -> 查看 diff -> 应用或丢弃 -> 必要时回滚
```

第一版工作区沙箱会排除 `.git`、`.minicode`、虚拟环境、缓存目录、`node_modules` 和大模型文件。

### 快照与回滚

`write_file` 在修改真实工作区文件前会创建文件快照。快照存放在：

```text
.minicode/snapshots/
```

`rollback` 工具可以列出快照，也可以恢复最新或指定快照。对于原本不存在的新文件，回滚时会删除该文件；对于原本存在的文件，回滚时会恢复旧内容。

### 三层记忆系统

当前记忆系统由三层组成：

- 用户偏好 / 历史交互记忆：记录稳定用户习惯和历史任务。
- 项目级记忆：记录项目规则、设计决策、业务约定和安全规则。
- CodeGraph 记忆：自动从源码中提取文件、类、函数、方法、导入和调用关系。

`MemoryInjector` 会在构建 prompt 时合并这三层信息，让 Agent 同时知道“为什么这样设计”和“相关代码在哪里”。

### 项目级记忆

项目级记忆存储在：

```text
.minicode-memory/project.md
```

它适合记录稳定知识，例如：

- 工具执行必须经过调度器和权限审查。
- 风险操作需要人工确认。
- CodeGraph 应在大范围搜索前优先使用。
- 项目状态应放在 `.minicode` 或 `.minicode-memory` 下。

项目级记忆会保守自动沉淀：只有用户明确表达项目规则、设计决策，或者一次交互明显完成了稳定工程能力时才会写入。失败、API 错误、达到最大步数和普通闲聊不会写入。

### CodeGraph 记忆

`memory/code_graph.py` 使用 Python 标准库 `ast` 解析 Python 源码，并将结构化代码信息存入 SQLite。图谱包含：

- 文件
- 导入
- 类
- 函数
- 方法
- 外部调用目标

关系包括：

- `CONTAINS`：文件包含类/函数，类包含方法
- `IMPORTS`：文件导入模块或符号
- `CALLS`：函数或方法调用另一个目标

CodeGraph 是懒索引：

- `read_file` 读取 `.py` 文件后会索引该文件。
- `write_file` 写入 `.py` 文件后会重新索引该文件。
- `codegraph` 工具查询前会确保工作区图谱足够新。

Agent 可以使用：

- `codegraph search` 查找符号
- `codegraph impact` 一次获取定义、调用方、被调用方、相关文件和文件大纲
- `codegraph outline` 查看文件结构
- `codegraph callers` 查找调用方
- `codegraph callees` 查找被调用方

配合 `read_file` 的 `start_line` / `end_line` 参数，Agent 可以先通过 CodeGraph 定位行号，再只读取相关代码片段，减少无效搜索和上下文浪费。

### 控制平面

`control_plane/` 负责运行稳定性：

- 在模型调用前估算上下文压力。
- 截断过长工具输出。
- 在上下文压力过高时压缩历史消息。
- 记录错误率和振荡指数。
- 调整 PID 风格控制参数。
- 应用反馈规则和自愈动作。
- 通过 supervisor 记录健康信息。

核心想法是：把 Agent 运行时当作反馈控制系统，而不是一次性的 prompt 调用。

## 快速开始

### 1. 配置 API Key

可以创建 `.env` 文件，也可以直接设置环境变量：

```bash
DEEPSEEK_API_KEY=sk-...
```

支持的环境变量：

| 变量 | 用途 |
| --- | --- |
| `DEEPSEEK_API_KEY` | DeepSeek 或 OpenAI-compatible API Key |
| `OPENAI_API_KEY` | OpenAI API Key |
| `OPENAI_BASE_URL` | 自定义 OpenAI-compatible endpoint |
| `ANTHROPIC_API_KEY` | Anthropic API Key |
| `MINICODE_MODEL` | 指定模型名称 |
| `MINICODE_MODEL_ROUTING` | 是否启用模型路由 |
| `MINICODE_SESSION_ENABLED` | 是否启用会话持久化 |
| `MINICODE_SKILLS_ENABLED` | 是否启用技能发现 |

### 2. 运行 CLI

从父级包目录运行：

```bash
python -m minicode_lite.main
```

或者在当前仓库目录运行：

```bash
python main.py
```

### 3. 常用命令

```text
/sessions       列出已保存会话
/resume [id]    恢复会话，不传 id 时恢复最新会话
/new            开启新会话
/save           保存当前会话
/help           查看帮助
/exit           保存并退出
```

## 面试演示建议

一个简洁的演示可以覆盖这些点：

1. 让 Agent 阅读一个 Python 文件并解释 bug。
2. 让 Agent 使用 CodeGraph impact 定位相关函数和影响范围。
3. 让 Agent 只读取相关行号范围。
4. 在工作区副本沙箱中修改并运行测试。
5. 查看 sandbox diff，确认后应用到真实工作区。
6. 展示写前快照和 rollback。
7. 恢复会话，展示项目记忆和历史上下文。

这能体现它不是普通聊天机器人，而是一个带安全边界、记忆和代码结构理解能力的本地 Agent Runtime。

## 项目结构

```text
agent.py                 Agent 主循环
main.py                  CLI 入口
config.py                环境变量和模型配置
core_types.py            核心数据结构
router.py                模型路由
session.py               会话持久化
permissions.py           权限审查
pipeline.py              高层工作流辅助
snapshots.py             文件快照与回滚
workspace_sandbox.py     工作区副本沙箱

model/                   模型适配层
tools/                   工具注册与内置工具
memory/                  用户记忆、项目记忆和 CodeGraph
compact/                 上下文压缩
control_plane/           反馈控制与监督
healing/                 自愈动作
intelligence/            错误分类与提示生成
mcp/                     MCP 外部工具接入
```

## 后续优化方向

- 为权限分类、工具调度、模型响应解析、CodeGraph 和回滚补充单元测试。
- 使用 fake model adapter 构造稳定的端到端 Agent 测试。
- 完善分级模型路由，接入本地小模型、低成本远程模型和强推理模型。
- 增加结构化事件日志和 health report。
- 强化命令解析，识别 shell 管道、重定向和跨目录操作。
- 使用 `pyproject.toml` 打包成可安装 CLI。

## 简历概括

MiniCode-Lite 可以概括为：

> 一个本地 AI Coding Agent 运行时，支持工具调用、三层记忆、代码图谱、权限审查、工作区隔离、快照回滚、MCP 扩展和反馈控制。
