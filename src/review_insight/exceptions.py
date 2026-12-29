"""可重试异常。LangGraph 默认不重试 ValueError，所以校验失败要单独抛出。"""


class RetryableNodeError(Exception):
    """节点失败后允许 LangGraph 按 RetryPolicy 再跑一遍。"""


class StructuredOutputError(RetryableNodeError):
    """模型输出无法通过 JSON Schema / Pydantic 校验。"""


class LLMCallError(RetryableNodeError):
    """大模型接口超时、限流或临时失败。"""
