"""
模型初始化模块

本模块负责初始化 LLM 模型，并将工具绑定到模型上。

关键概念：
- ChatOpenAI: OpenAI 兼容的聊天模型接口，支持 DeepSeek、OpenAI 等
- bind_tools(): 将工具"绑定"到模型上，让模型知道有哪些工具可用
  - 绑定后，模型不仅可以生成文本回复，还可以选择调用工具
  - 当模型决定调用工具时，返回的不是普通文本，而是包含 tool_calls 的特殊响应

为什么要延迟导入 tools？
- 这里使用 from .tools import tools 是为了避免循环导入
- 如果在模块顶部直接导入，tools.py 会尝试导入 model.py，而 model.py 又导入 tools.py
- 这会导致循环导入错误
"""

import os
import dotenv

from langchain_openai import ChatOpenAI

# 加载 .env 文件中的环境变量
# 这样可以在 .env 文件中配置 API Key 等敏感信息，而不需要写在代码里
dotenv.load_dotenv()


def get_model():
    """
    创建并返回绑定了工具的模型实例

    这个函数做了两件事：
    1. 创建 ChatOpenAI 模型实例（支持 DeepSeek、OpenAI 等兼容 API）
    2. 将工具列表绑定到模型上

    返回:
        绑定了工具的模型实例。当调用这个模型时，它可以选择：
        - 返回普通文本回复
        - 返回工具调用请求（tool_calls）
    """
    # 延迟导入 tools：避免循环导入问题
    # 注意：这里的 tools 是从 tools.py 导入的，包含 add, multiply, divide 三个函数
    from .tools import tools

    # 创建 LLM 模型实例
    # 配置说明：
    # - model: 使用的模型名称，默认使用 DeepSeek 的 deepseek-chat
    # - api_key: 从环境变量读取 API Key
    # - base_url: API 服务器地址，DeepSeek 默认是 https://api.deepseek.com/v1
    # - temperature: 温度参数，控制输出的随机性
    #   - 0 = 最确定性输出，适合需要精确答案的场景
    #   - 1 = 更有创意，适合需要创意写作的场景
    model = ChatOpenAI(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        temperature=0,  # 设置为 0，让数学计算结果更确定
    )

    # 关键步骤：将工具列表绑定到模型上
    # 绑定后，模型会"知道"这些工具的存在
    # 当用户的问题需要计算时，模型可以选择：
    # 1. 直接回答（如果问题不需要工具）
    # 2. 返回 tool_calls 请求调用工具（如果需要计算）
    #
    # 例如：
    # - 用户问 "你好" -> 模型直接回复
    # - 用户问 "3 + 4 等于多少" -> 模型返回 tool_calls 请求调用 add 工具
    return model.bind_tools(tools)


# 模块级别的模型实例
# 当其他模块导入 model_with_tools 时，会自动执行 get_model() 创建模型
# 这样可以确保模型只被创建一次（单例模式）
model_with_tools = get_model()
