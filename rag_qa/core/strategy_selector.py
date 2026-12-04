
from langchain_core.prompts import PromptTemplate
from base.logger import logger
from base.config import config
from openai import OpenAI
from rag_qa.core.prompts import RAGPrompts

class StrategySelector:
    def __init__(self):
        self.client = OpenAI(
            api_key=config.DASHSCOPE_API_KEY,
            base_url=config.DASHSCOPE_BASE_URL
        )

        self.prompt = self._get_strategy_prompt()

    def _get_strategy_prompt(self):
        return PromptTemplate(
            template="""
                       你是一个智能助手，负责分析用户查询 {query}，并从以下四种检索增强策略中选择一个最适合的策略，直接返回策略名称，不需要解释过程。

                       以下是几种检索增强策略及其适用场景：

                       1.  **直接检索**
                           * 描述：对用户查询直接进行检索，不进行任何增强处理。
                           * 适用场景：适用于查询意图明确，需要从知识库中检索**特定信息**的问题，例如：
                               * 示例：
                                   * 查询：AI 学科学费是多少？
                                   * 策略：直接检索
                               * 查询：JAVA的课程大纲是什么？
                                   * 策略：直接检索
                       2.  **假设问题检索**
                           * 描述：使用 LLM 生成一个假设的答案，然后基于假设答案进行检索。
                           * 适用场景：适用于查询较为抽象，直接检索效果不佳的问题，例如：
                               * 示例：
                                   * 查询：人工智能在教育领域的应用有哪些？
                                   * 策略：假设问题检索
                       3.  **子查询检索**
                           * 描述：将复杂的用户查询拆分为多个简单的子查询，分别检索并合并结果。
                           * 适用场景：适用于查询涉及多个实体或方面，需要分别检索不同信息的问题，例如：
                               * 示例：
                                   * 查询：比较 Milvus 和 Faiss 的优缺点。
                                   * 策略：子查询检索
                       4.  **回溯问题检索**
                           * 描述：将复杂的用户查询转化为更基础、更易于检索的问题，然后进行检索。
                           * 适用场景：适用于查询较为复杂，需要简化后才能有效检索的问题，例如：
                               * 示例：
                                   * 查询：我有一个包含 100 亿条记录的数据集，想把它存储到 Milvus 中进行查询。可以吗？
                                   * 策略：回溯问题检索

                       根据用户查询 {query}，直接返回最适合的策略名称，例如 "直接检索"。不要输出任何分析过程或其他内容。
                       """
            ,
            input_variables=["query"],
        )

    def _call_ai(self, prompt):

        try:
            response = self.client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": RAGPrompts.strategy_system_prompt()},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1
            )

            return response.choices[0].message.content if response.choices else '直接检索'
        except Exception as e:
            logger.error(f"调用大模型失败：{e}")
            return "直接检索"

    def select_strategy(self, original_user_query):
        final_prompt = self.prompt.format(query=original_user_query)

        return self._call_ai(final_prompt)

if __name__ == '__main__':
    selector = StrategySelector()
    strategy = selector.select_strategy(original_user_query="目前就业市场不好，我的大学同学都在家待着，今天的天气不错可以出去玩，又想到中午要吃啥了，市场不好，请问我可以学个什么去找到工作")
    print(strategy)
