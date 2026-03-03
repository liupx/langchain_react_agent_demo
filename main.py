"""
主入口模块

本模块演示了如何使用 LangGraph ReAct Agent 的三种调用方式：
1. 同步调用（invoke）：等待完整结果
2. 流式调用（stream）：逐步获取结果
3. 异步调用（ainvoke）：异步等待完整结果

关键概念：
- invoke: 同步调用，等待完整结果返回
- stream: 流式调用，逐步获取输出（像打字机效果）
- ainvoke: 异步调用，非阻塞等待结果
- HumanMessage: 表示用户输入的消息类型
"""

import asyncio

from langchain_core.messages import HumanMessage
from src.agent.graph import agent


def run_demo():
    """
    同步调用演示

    invoke() 是最基本的调用方式：
    - 调用 Agent
    - 等待整个工作流执行完成
    - 返回完整结果

    适用场景：
    - 命令行工具
    - 需要等结果才能继续的流程
    - 简单的脚本调用
    """
    print("=" * 60)
    print("LangGraph ReAct Agent Demo - 同步调用模式")
    print("=" * 60)

    # 准备测试用例：不同类型的数学问题
    test_cases = [
        "Add 3 and 4.",              # 简单加法
        "Multiply 5 and 6.",         # 简单乘法
        "Divide 20 by 4.",           # 简单除法
        "What is 2 + 3? Just give me the answer.",  # 直接问答案
        "Calculate (3 + 5) * 2.",   # 复合计算（需要多轮工具调用）
    ]

    # 遍历每个测试用例
    for i, question in enumerate(test_cases, 1):
        print(f"\n{'=' * 60}")
        print(f"Test {i}: {question}")
        print("=" * 60)

        # 创建用户消息
        # HumanMessage 是 LangChain 中表示用户消息的类型
        messages = [HumanMessage(content=question)]

        # 调用 Agent（同步等待结果）
        # agent.invoke() 接收一个字典，包含：
        # - messages: 消息列表
        # 返回也是一个字典，包含：
        # - messages: 完整的对话历史（包含用户消息、LLM回复、工具调用、工具结果）
        # - llm_calls: LLM 调用的次数
        result = agent.invoke({"messages": messages})

        # 打印结果
        print("\n--- 对话详情 ---")
        for msg in result["messages"]:
            # 打印每条消息的内容或工具调用信息
            if hasattr(msg, "content") and msg.content:
                # content 属性存储消息的实际内容
                # msg.type 可以是 "human", "ai", "tool" 等
                print(f"[{msg.type}]: {msg.content}")
            elif hasattr(msg, "tool_calls"):
                # 如果是 AI 消息且包含工具调用，显示工具调用信息
                print(f"[ai] 工具调用: {msg.tool_calls}")

        # 打印 LLM 调用次数（可以看到有些问题需要多轮调用）
        print(f"\nLLM 调用次数: {result.get('llm_calls', 0)}")


def run_stream():
    """
    流式调用演示

    stream() 是一种"流式"获取结果的方式：
    - 不是等待完整结果
    - 而是像水流一样，逐步获取每一步的输出
    - 适合需要实时显示进场的场景（如聊天机器人）

    返回值是生成器（Generator），每次迭代返回一个"片段"

    适用场景：
    - 实时聊天界面
    - 需要显示思考过程
    - 长文本生成时显示进度
    """
    print("\n" + "=" * 60)
    print("LangGraph ReAct Agent Demo - 流式调用模式")
    print("=" * 60)

    question = "Add 10 and 20."
    messages = [HumanMessage(content=question)]

    print(f"\n问题: {question}")
    print("\n--- 流式输出（每个 | 代表一个输出片段）---")

    # 使用 stream() 逐步获取结果
    # 每次迭代返回当前步骤的输出
    # 格式是字典，包含节点名称和该节点的输出
    for chunk in agent.stream({"messages": messages}):
        # chunk 可能包含：
        # - {"llm_call": {...}}: LLM 的输出
        # - {"tool_node": {...}}: 工具执行的结果
        # - {"__root__": ...}: 其他类型的结果
        print(chunk, end="|", flush=True)

    print("\n\n提示：流式调用可以让你实时看到 Agent 的每一步思考！")


async def run_async():
    """
    异步调用演示

    ainvoke() 是异步版本的 invoke()：
    - 使用 async/await 语法
    - 不会阻塞当前线程
    - 适合在异步应用中使用（如 FastAPI）

    注意：
    - async def 定义异步函数
    - await 等待异步操作完成
    - 需要使用 asyncio.run() 来运行

    适用场景：
    - Web 服务器（如 FastAPI、Flask）
    - 并发执行多个任务
    - 需要保持响应的 UI 应用
    """
    print("\n" + "=" * 60)
    print("LangGraph ReAct Agent Demo - 异步调用模式")
    print("=" * 60)

    question = "Multiply 7 and 8."
    messages = [HumanMessage(content=question)]

    print(f"\n问题: {question}")

    # 使用 await 等待异步调用完成
    # agent.ainvoke() 不会阻塞主线程
    result = await agent.ainvoke({"messages": messages})

    print("\n--- 响应内容 ---")
    for msg in result["messages"]:
        if hasattr(msg, "content") and msg.content:
            print(f"[{msg.type}]: {msg.content}")


if __name__ == "__main__":
    """
    程序入口

    运行三种调用方式的演示：
    1. 同步调用 - 最简单直接
    2. 流式调用 - 实时显示进度
    3. 异步调用 - 适合 Web 应用
    """

    # 1. 运行同步演示
    # 这是最常用的方式
    run_demo()

    # 2. 运行流式演示
    # 可以看到 Agent 的思考过程
    run_stream()

    # 3. 运行异步演示
    # 使用 asyncio.run() 启动异步函数
    asyncio.run(run_async())

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)
