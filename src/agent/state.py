"""
状态定义模块

本模块定义了 Agent 的状态结构。
在 LangGraph 中，状态是在整个工作流中传递的数据容器。

关键概念：
- TypedDict: 类型提示字典，让代码更易读和易维护
- Annotated: 允许为类型添加元数据
- operator.add: 一个"累加器"，每当节点返回新消息时，会追加到现有消息列表中，而不是替换
"""

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
import operator


class AgentState(TypedDict):
    """
    Agent 状态定义

    这是整个 Agent 的"内存"，包含了在节点之间传递的所有信息。

    属性:
        messages: 对话历史列表。
                 - 使用 Annotated[list, operator.add] 可以让每次节点返回的消息
                   自动追加到列表中，而不是覆盖整个列表。
                 - 可以存储多种类型的消息：HumanMessage（用户消息）、AIMessage（AI回复）、
                   ToolMessage（工具执行结果）等
        llm_calls: LLM 调用的次数，用于追踪 Agent 思考了多少轮
    """
    # 对话消息列表，使用 operator.add 作为累加器
    # 每次有新的消息时，会追加到列表末尾，而不是替换整个列表
    messages: Annotated[list[AnyMessage], operator.add]

    # LLM 调用的总次数
    llm_calls: int
