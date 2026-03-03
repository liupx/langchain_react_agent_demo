"""
节点定义模块

本模块定义了 LangGraph 工作流中的各个"节点"。

什么是节点（Node）？
- 节点是工作流中的基本执行单元
- 每个节点接收当前状态（state），处理后返回新的状态
- 节点可以是：调用 LLM、执行工具、做判断等

本 Agent 包含三个节点：
1. llm_call - 让 LLM 决定如何回答（是否调用工具）
2. tool_node - 执行 LLM 指定的工具
3. should_continue - 判断是否需要继续循环
"""

from typing import Literal

from langchain_core.messages import SystemMessage, ToolMessage
from .model import model_with_tools
from .tools import tools_by_name
from .state import AgentState


def llm_call(state: AgentState):
    """
    LLM 决策节点：让 LLM 根据用户输入决定如何回答

    这是 Agent 的"大脑"，负责：
    1. 将对话历史（包含用户问题和之前的工具结果）发送给 LLM
    2. 让 LLM 决定是直接回答，还是调用工具

    参数:
        state (AgentState): 当前状态，包含 messages 对话历史

    返回:
        dict: 更新后的状态，包含：
        - messages: 新的 LLM 回复（可能是普通回复或包含 tool_calls 的请求）
        - llm_calls: 调用次数 +1

    工作流程：
    1. 准备系统提示（SystemMessage）：告诉 LLM 它的角色是数学助手
    2. 准备对话历史：系统提示 + 用户之前的所有消息
    3. 调用模型：将对话历史发送给绑定了工具的模型
    4. 模型可能返回：
       - 普通文本回复（不需要工具）
       - 包含 tool_calls 的回复（需要调用工具）
    """
    # 构建对话上下文：
    # SystemMessage 告诉 LLM 它的身份和任务
    # state["messages"] 包含之前所有的对话（用户问题 + 工具结果）
    #
    # 示例对话历史：
    # [HumanMessage("3 + 4 等于多少"), ToolMessage("7"), ...]
    response = model_with_tools.invoke(
        [
            SystemMessage(
                content="你是一个擅长数学计算的助手。当用户提出计算问题时，你应该使用提供的工具（加法、乘法、除法）来计算结果。"
            )
        ]
        + state["messages"]  # 追加之前的对话历史
    )

    # 返回更新后的状态
    # - messages: 添加 LLM 的新回复
    # - llm_calls: 增加调用计数，用于追踪 LLM 思考了多少轮
    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }


def tool_node(state: AgentState):
    """
    工具执行节点：执行 LLM 指定的工具

    当 LLM 返回 tool_calls 时，这个节点负责：
    1. 解析 LLM 返回的工具调用请求（工具名、参数、调用 ID）
    2. 查找并执行对应的工具函数
    3. 将工具执行结果转换为 ToolMessage 格式
    4. 返回结果，供下一轮 LLM 决策使用

    参数:
        state (AgentState): 当前状态，最后一条消息包含 tool_calls

    返回:
        dict: 更新后的状态，包含 ToolMessage（工具执行结果）

    注意：
    - 一个回复可能包含多个工具调用（例如 "3*4+5" 可能需要先乘法后加法）
    - 工具执行是按顺序进行的
    """
    result = []  # 存储工具执行结果

    # 获取最后一条消息（应该包含 tool_calls）
    last_message = state["messages"][-1]

    # 遍历 LLM 请求的每个工具调用
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]      # 工具名称（如 "add"）
        tool_args = tool_call["args"]       # 工具参数（如 {"a": 3, "b": 4}）
        tool_call_id = tool_call["id"]     # 唯一标识符，用于将结果关联到调用

        # 从工具映射表中查找并执行对应的工具函数
        # tools_by_name = {"add": add函数, "multiply": multiply函数, "divide": divide函数}
        tool_func = tools_by_name[tool_name]

        # 执行工具函数，获取结果
        # 例如：add.invoke({"a": 3, "b": 4}) 返回 7
        observation = tool_func.invoke(tool_args)

        # 将工具执行结果包装成 ToolMessage
        # ToolMessage 是 LangChain 中表示工具返回结果的消息类型
        # - content: 工具返回的结果（转为字符串）
        # - tool_call_id: 关联到本次工具调用
        result.append(
            ToolMessage(
                content=str(observation),  # 将结果转为字符串
                tool_call_id=tool_call_id   # 告诉 LLM 这个结果对应哪个调用
            )
        )

    # 返回包含工具结果的状态
    # 这些 ToolMessage 会自动追加到 messages 列表中
    return {"messages": result}


def should_continue(state: AgentState) -> Literal["tool_node", "end"]:
    """
    判断节点：决定是否继续调用工具

    这是 ReAct 循环的关键！
    - 如果 LLM 返回了 tool_calls，说明还需要工具，返回 "tool_node"
    - 如果 LLM 没有返回 tool_calls，说明已经得到答案，返回 "end"

    这个函数决定了工作流的走向，形成循环逻辑：
    llm_call -> should_continue -> (有工具调用?) -> tool_node -> llm_call
                                                    -> (没有?) -> end

    参数:
        state (AgentState): 当前状态

    返回:
        Literal["tool_node", "end"]:
        - "tool_node": 需要继续执行工具
        - "end": 流程结束
    """
    messages = state["messages"]
    last_message = messages[-1]

    # 检查最后一条 LLM 回复是否包含工具调用请求
    if last_message.tool_calls:
        # 有 tool_calls：需要执行工具 -> 继续循环
        return "tool_node"
    else:
        # 没有 tool_calls：LLM 已经给出最终答案 -> 结束
        return "end"
