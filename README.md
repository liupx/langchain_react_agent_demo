# LangChain ReAct Agent Demo

一个典型的 **ReAct (Reason + Act) Agent** 实现，使用 LangGraph 框架，演示如何让 LLM 调用工具并形成循环。

## 特性

- 🔄 **工具调用循环**: LLM 根据用户输入决定是否调用工具
- 🧮 **内置工具**: 提供加、乘、除三个数学工具
- 🔀 **条件边**: 使用 `add_conditional_edges` 实现循环逻辑
- 📡 **多种调用方式**: 支持同步、异步、流式调用
- 🤖 **兼容多模型**: 支持 DeepSeek、OpenAI 等多种 LLM

## 架构

```
                        ┌─────────────────────┐
                        │     tool_node       │
                        │  (执行工具，返回结果)  │
                        └──────────┬──────────┘
                                   │
                                   ▼
┌──────┐    ┌───────────┐    ┌──────────────┐    ┌────────────┐
│START │───▶│  llm_call │───▶│should_continue│───▶│    END     │
└──────┘    └───────────┘    └──────┬───────┘    └────────────┘
                                     │
                        ┌────────────┴────────────┐
                        │                         │
                   有 tool_calls             无 tool_calls
                        │                         │
                        ▼                         │
                   ┌───────────┐                  │
                   │tool_node  │──────────────────┘
                   └───────────┘
```

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/yourusername/langchain_react_agent_demo.git
cd langchain_react_agent_demo
```

### 2. 安装依赖

需要先安装 [uv](https://github.com/astral-sh/uv)（推荐）或使用 pip：

```bash
# 使用 uv（推荐）
uv sync

# 或使用 pip
pip install -e .
```

### 3. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入你的 DeepSeek API Key
```

### 4. 运行演示

```bash
uv run python main.py
```

## 环境变量

| 变量名              | 说明             | 默认值                        |
| ------------------- | ---------------- | ----------------------------- |
| `DEEPSEEK_API_KEY`  | DeepSeek API Key | -                             |
| `DEEPSEEK_BASE_URL` | API 基础 URL     | `https://api.deepseek.com/v1` |
| `DEEPSEEK_MODEL`    | 模型名称         | `deepseek-chat`               |

如需使用 OpenAI，请设置以下变量：

| 变量名            | 说明           | 默认值                      |
| ----------------- | -------------- | --------------------------- |
| `OPENAI_API_KEY`  | OpenAI API Key | -                           |
| `OPENAI_BASE_URL` | API 基础 URL   | `https://api.openai.com/v1` |
| `OPENAI_MODEL`    | 模型名称       | `gpt-4o-mini`               |

## 代码结构

```
langchain_react_agent_demo/
├── main.py                 # 主入口，包含同步/异步/流式调用演示
├── pyproject.toml          # 项目配置和依赖
├── .env.example            # 环境变量示例
├── .gitignore              # Git 忽略文件
├── README.md               # 本文件
└── src/
    └── agent/
        ├── __init__.py     # 包初始化
        ├── state.py        # Agent 状态定义
        ├── model.py        # 模型初始化和工具绑定
        ├── tools.py        # 工具定义（add, multiply, divide）
        ├── nodes.py        # 节点定义（llm_call, tool_node, should_continue）
        └── graph.py        # LangGraph 图构建
```

## 核心概念

### 1. 工具定义

使用 `@tool` 装饰器定义工具：

```python
from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """Adds `a` and `b`."""
    return a + b
```

### 2. 模型绑定工具

```python
model_with_tools = model.bind_tools(tools)
```

### 3. 条件边

```python
def should_continue(state):
    if state["messages"][-1].tool_calls:
        return "tool_node"
    return "end"

builder.add_conditional_edges(
    "llm_call",
    should_continue,
    {"tool_node": "tool_node", "end": END}
)
```

## 运行测试

项目内置了多个测试用例：

```bash
uv run python main.py
```

输出示例：

```
============================================================
Test 1: Add 3 and 4.
============================================================
LLM calls: 2
tool: 7
ai: 3 + 4 = 7
```

## 依赖

- `langchain >= 0.3.0`
- `langchain-core >= 0.3.0`
- `langchain-openai >= 0.2.0`
- `langgraph >= 0.2.0`
- `python-dotenv >= 1.0.0`

## License

MIT
