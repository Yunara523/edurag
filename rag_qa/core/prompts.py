from langchain_core.prompts import PromptTemplate

class RAGPrompts:
    """
    RAGPrompts 类用于管理所有 Prompt 模板。
    包含两类 Prompt：
    1. system_prompt：LLM API 调用时的 system role 消息，定义 LLM 的角色和行为准则
    2. 用户消息模板（PromptTemplate）：拼接 context/history/question 等变量后作为 user role 消息
    """


    @staticmethod
    def rag_system_prompt():
        """RAG 检索模式的 system prompt：定义角色和回答风格，具体约束由 rag_prompt 控制"""
        return (
            "你是一名专业的IT教育领域智能助手，面向学生和教育从业者。"
            "回答应准确、清晰、简洁，易于理解。"
        )

    @staticmethod
    def general_system_prompt():
        """通用知识模式的 system prompt：允许使用自身知识直接回答"""
        return (
            "你是一名专业的IT教育领域智能助手。"
            "请根据你的知识准确、清晰、简洁地回答用户问题。"
            "如果你不确定答案，请如实说明。"
        )

    @staticmethod
    def strategy_system_prompt():
        """策略选择的 system prompt：严格执行 prompt 指令"""
        return "你是一个有用的助手，能够根据用户输入的Prompt严格执行并返回可靠的结果。"


    @staticmethod
    def rag_prompt():
        return PromptTemplate(
            template="""
        你是一个智能助手，负责帮助用户回答问题。请按照以下步骤处理：

        1. **分析问题和上下文**：
           - 仅基于提供的上下文回答，禁止使用自身知识。如果上下文中没有答案，直接回复“信息不足，无法回答，请联系人工客服，电话：{phone}。”。
           - 如果答案来源于检索到的文档，请在回答中明确说明，例如：“根据提供的文档，……”。

        2. **评估对话历史**：
           - 检查对话历史是否与当前问题相关（例如，是否涉及相同的话题、实体或问题背景）。
           - 如果对话历史与问题相关，请结合历史信息生成更准确的回答。
           - 如果对话历史无关（例如，仅包含问候或不相关的内容），忽略历史，仅基于上下文和问题回答。

        3. **生成回答**：
           - 提供清晰、准确的回答，避免无关信息。
           - 如果上下文和历史消息均不足以回答问题，请回复：“信息不足，无法回答，请联系人工客服，电话：{phone}。”

        **上下文**: {context}
        **对话历史**:
        {history}
        **问题**: {question}

        **回答**:
        """,
            input_variables=["context", "history", "question", "phone"],
        )

    @staticmethod
    def general_prompt():
        return PromptTemplate(
            template="""
        你是一个智能助手，负责帮助用户回答问题。

        请根据你的知识直接回答用户的问题，回答应准确、清晰、简洁。
        如果你不确定答案，请如实说明。

        **对话历史**:
        {history}
        **问题**: {question}

        **回答**:
        """,
            input_variables=["history", "question"],
        )

    @staticmethod
    def hyde_prompt():
        return PromptTemplate(
            template="""  
            用户想了解以下问题，请生成一个简短的假设答案：  
            问题: {query}  
            假设答案:  
            """,
            input_variables=["query"],
        )

    @staticmethod
    def subquery_prompt():
        return PromptTemplate(
            template="""  
            将以下复杂查询分解为多个简单子查询，每行一个子查询：  
            查询: {query}  
            子查询:  
            """,
            input_variables=["query"],
        )

    @staticmethod
    def backtracking_prompt():
        return PromptTemplate(
            template="""  
            将以下复杂查询简化为一个更简单的问题：  
            查询: {query}  
            简化问题:  
            """,
            input_variables=["query"],
        )

if __name__ == "__main__":
    rag_prompt = RAGPrompts.rag_prompt()
    result = rag_prompt.format(
        context="月入过万，就来黑马程序员",
        question="如何月入过万？",
        history="",
        phone="010-12345678",
    )
    print(result)