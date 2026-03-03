"""
工具定义模块

本模块定义了 Agent 可以调用的工具函数。

关键概念：
- @tool 装饰器: LangChain 提供的装饰器，将普通函数转换为 LLM 可以调用的工具
- 工具描述: 函数的文档字符串（docstring）会被 LLM 用来理解何时应该调用这个工具
- 工具参数: 函数的参数类型和描述会被 LLM 用来提取调用参数

工作流程：
1. 定义工具函数（使用 @tool 装饰器）
2. 将工具列表绑定到模型上（model.bind_tools）
3. LLM 根据用户输入决定是否调用工具，并提取参数
4. Agent 执行工具并将结果返回给 LLM
"""

from langchain_core.tools import tool


@tool
def multiply(a: int, b: int) -> int:
    """
    乘法工具 - 计算两个数的乘积

    当用户请求计算乘法时（例如 "5 乘以 6"、"5 * 6"），LLM 会调用此工具。

    参数说明:
        a (int): 第一个乘数
        b (int): 第二个乘数

    返回:
        int: 两个数的乘积 (a * b)

    示例:
        multiply(3, 4) -> 12
    """
    return a * b


@tool
def add(a: int, b: int) -> int:
    """
    加法工具 - 计算两个数的和

    当用户请求计算加法时（例如 "3 加上 4"、"3 + 4"），LLM 会调用此工具。

    参数说明:
        a (int): 第一个加数
        b (int): 第二个加数

    返回:
        int: 两个数的和 (a + b)

    示例:
        add(3, 4) -> 7
    """
    return a + b


@tool
def divide(a: int, b: int) -> float:
    """
    除法工具 - 计算两个数的商

    当用户请求计算除法时（例如 "20 除以 4"、"20 / 4"），LLM 会调用此工具。

    参数说明:
        a (int): 被除数
        b (int): 除数（不能为零）

    返回:
        float: 两个数的商 (a / b)

    异常:
        ValueError: 当除数为零时抛出

    示例:
        divide(20, 4) -> 5.0
    """
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b


# ============== 工具注册 ==============

# 工具列表：将所有定义的工具放入列表，供模型绑定使用
# 注意：LLM 只能调用列表中的工具
tools = [add, multiply, divide]

# 工具名称映射：创建一个字典，通过工具名称快速查找对应的工具函数
# 格式: {"工具名": 工具函数}
# 例如: {"add": add函数, "multiply": multiply函数, "divide": divide函数}
# 这样在 tool_node 中可以根据 LLM 返回的工具名快速找到对应的函数并执行
tools_by_name = {tool.name: tool for tool in tools}
