"""
图构建模块

本模块使用 LangGraph 构建 ReAct Agent 的工作流图。

关键概念：
- StateGraph: 状态图，是 LangGraph 的核心组件
- 节点（Node）: 执行特定任务的函数
- 边（Edge）: 连接节点的路径
- 条件边（Conditional Edge）: 根据条件决定下一步走哪个分支
- START / END: 特殊节点，表示工作流的开始和结束

工作流图结构：
┌─────────────────────────────────────────────┐
│                                             │
│    ┌──────────┐                            │
│    │  START   │                            │
│    └────┬─────┘                            │
│         │                                   │
│         ▼                                   │
│    ┌──────────┐      tool_calls?           │
│    │ llm_call │ ─────────────────┐         │
│    └────┬─────┘                   │         │
│         │                         ▼         │
│         │                   ┌──────────┐    │
│         │                   │  END     │    │
│         │                   └──────────┘    │
│         │                         ▲         │
│         │                         │         │
│         │ no tool_calls           │         │
│         │                         │         │
│         ▼                         │         │
│  ┌────────────┐                  │         │
│  │should_     │──────────────────┘         │
│  │continue    │                             │
│  └─────┬──────┘                             │
│        │                                    │
│        │ has tool_calls                     │
│        │                                    │
│        ▼                                    │
│   ┌──────────┐                             │
│   │tool_node │─────────────────────────────┤
│   └──────────┘                             │
│        │                                    │
│        └────────────────────────────────────┘
│                      (循环回去)
"""

from langgraph.graph import StateGraph, START, END
from .state import AgentState
from .nodes import llm_call, tool_node, should_continue


# ============== 创建工作流图 ==============

# 创建状态图，指定状态类型为 AgentState
# 这就是我们的工作流"蓝图"
agent_builder = StateGraph(AgentState)


# ============== 添加节点 ==============

# 节点是工作流中的执行单元
# 每个节点需要有一个唯一的名称和一个对应的函数

# 添加 LLM 决策节点
# - 名称: "llm_call"（可以任意取名）
# - 函数: llm_call 函数（定义在 nodes.py 中）
agent_builder.add_node("llm_call", llm_call)

# 添加工具执行节点
# - 名称: "tool_node"
# - 函数: tool_node 函数
agent_builder.add_node("tool_node", tool_node)


# ============== 添加边（连接节点） ==============

# 边定义了节点之间的执行顺序

# 1. 添加开始边：从 START 到第一个节点
# 这表示工作流从 llm_call 开始
agent_builder.add_edge(START, "llm_call")


# 2. 添加条件边：根据条件决定下一步
# 这是实现 ReAct 循环的关键！
#
# 参数说明：
# - "llm_call": 从 llm_call 节点出发
# - should_continue: 条件函数，根据返回值决定下一步
# - {"tool_node": "tool_node", "end": END}: 路由映射
#   - 如果 should_continue 返回 "tool_node"，则跳转到 tool_node
#   - 如果返回 "end"，则结束流程
agent_builder.add_conditional_edges(
    "llm_call",           # 从 llm_call 节点出发
    should_continue,      # 调用这个函数决定下一步
    {
        "tool_node": "tool_node",  # 返回 "tool_node" -> 跳转到 tool_node
        "end": END                  # 返回 "end" -> 结束流程
    }
)


# 3. 添加循环边：从 tool_node 回到 llm_call
# 执行完工具后，需要把结果发回给 LLM，让它生成最终答案
# 这就是 ReAct 的"循环"逻辑
agent_builder.add_edge("tool_node", "llm_call")


# ============== 编译 Agent ==============

# 编译工作流图，生成可执行的 Agent
# 编译后，agent 就是一个可以接收输入并执行整个工作流的函数
agent = agent_builder.compile()


# 使用示例：
# result = agent.invoke({"messages": [HumanMessage(content="3 + 4 等于多少")]})
# 这会触发整个工作流：
# 1. llm_call: LLM 决定调用 add 工具
# 2. should_continue: 检测到 tool_calls，返回 "tool_node"
# 3. tool_node: 执行 add(3, 4) = 7，返回 ToolMessage
# 4. llm_call: LLM 收到工具结果，生成最终答案
# 5. should_continue: 没有新的 tool_calls，返回 "end"
# 流程结束
