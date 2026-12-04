import os
import time

from openai import OpenAI

from base.config import config
from base.logger import logger
from rag_qa.core.prompts import RAGPrompts
from rag_qa.core.query_classifier import QueryClassifier
from rag_qa.core.strategy_selector import StrategySelector
from rag_qa.core.vector_store import VectorStore


class RAGSystem:
    def __init__(self, vector_store:VectorStore, llm):
        self.vector_store = vector_store

        self.llm = llm

        self.rag_prompt = RAGPrompts.rag_prompt()

        self.query_classifier = QueryClassifier(post_train_model_path=os.path.join(config.MODELS_DIR,"bert_query_classifier"))

        self.strategy_selector = StrategySelector()

    def _retrieve_with_direct(self, original_user_query, source):
        try:
            result = self.vector_store.hybrid_search_with_rerank(original_user_query, source=source,
                                                                 top_k=config.RETRIEVAL_K)
            return result,original_user_query
        except Exception as e:
            logger.error(f"检索：直接检索问题失败：{e}，用户的问题是：{original_user_query}")
            return []

    def _retrieve_with_hyde(self,original_user_query,source):
        try:
            prompt_template = RAGPrompts.hyde_prompt()

            hyde_answer = ''.join(self.llm(prompt_template.format(query=original_user_query))).strip()

            result = self.vector_store.hybrid_search_with_rerank(hyde_answer, source=source, top_k=config.RETRIEVAL_K)
            return result,hyde_answer
        except Exception as e:
            logger.error(f"检索：假设性问题失败：{e}，用户的问题是：{original_user_query}")
            return []

    def _retrieve_with_subqueries(self,original_user_query,source):
        try:
            prompt_template = RAGPrompts.subquery_prompt()

            sub_user_query_str = ''.join(self.llm(prompt_template.format(query=original_user_query))).strip()
            """
                sub_user_query_list = []
                for q in sub_user_query_str.split("\n"):
                    if q.strip():
                        sub_user_query_list.append(q.strip())
            """
            sub_user_query_list = [q.strip() for q in sub_user_query_str.split("\n") if q.strip()]
            logger.info(f"复杂问题：{original_user_query}拆解为{len(sub_user_query_list)}个子问题")

            all_doc_list = []
            for sub_query in sub_user_query_list:
                doc_list = self.vector_store.hybrid_search_with_rerank(
                    optimized_user_query=sub_query,
                    source=source,
                    top_k=config.RETRIEVAL_K
                )

                all_doc_list.extend(doc_list)

            unique_doc_dict = {doc.page_content: doc for doc in all_doc_list}
            unique_doc_list = list(unique_doc_dict.values())

            logger.info(f"检索：复杂问题拆解为多个子问题，最终检索结果的文档个数：{len(unique_doc_list)}")

            return unique_doc_list,sub_user_query_str
        except Exception as e:
            logger.error(f"检索：复杂问题拆解为多个子问题失败，原因：{e}，用户的问题是：{original_user_query}")
            return []

    def _retrieve_with_backtracking(self,original_user_query, source):
        try:
            prompt_template = RAGPrompts.backtracking_prompt()

            simple_query = ''.join(self.llm(prompt_template.format(query=original_user_query))).strip()

            result = self.vector_store.hybrid_search_with_rerank(simple_query, source=source, top_k=config.RETRIEVAL_K)
            return result,simple_query
        except Exception as e:
            logger.error(f"检索：回溯问题检索失败：{e}，用户的问题是：{original_user_query}")
            return []

    def retrieve_and_merge(self,original_user_query, source):
        strategy = self.strategy_selector.select_strategy(original_user_query)
        logger.info(f"用户问题：{original_user_query}，检索策略选择结果是：{strategy}")

        if strategy=="假设问题检索":
            retrieve_result,optimized_user_query = self._retrieve_with_hyde(original_user_query,source)
        elif strategy=="子查询检索":
            retrieve_result,optimized_user_query = self._retrieve_with_subqueries(original_user_query,source)
        elif strategy=="回溯问题检索":
            retrieve_result,optimized_user_query = self._retrieve_with_backtracking(original_user_query,source)
        else:
            retrieve_result,optimized_user_query = self._retrieve_with_direct(original_user_query, source)

        doc_num = config.CANDIDATE_M * 2 if strategy=="子查询检索" else config.CANDIDATE_M

        result = [doc.page_content for doc in retrieve_result if doc.page_content]
        return result[:doc_num],optimized_user_query

    def generate_answer(self,original_user_query, source, history:list):
        start_time = time.time()

        category = self.query_classifier.predict_category(original_user_query)
        logger.info(f"问题：{original_user_query}，分类结果：{category}")

        if category=="通用知识":
            prompt = RAGPrompts.general_prompt().format(history="",question=original_user_query)
            try:
                yield from self.llm(prompt)
            except Exception as e:
                logger.error(f"问题：{original_user_query}，回答失败：{e}")
                yield f"抱歉，我无法回答您的问题。请联系人工客服: {config.CUSTOMER_SERVICE_PHONE}"

            process_time = time.time() - start_time
            logger.info(f"通用问题的回答耗时：{round(process_time,3)}秒")
            return

        content_list,optimized_user_query = self.retrieve_and_merge(original_user_query,source)
        if content_list:
            context = "\n\n".join(content_list)
        else:
            context = ""

        if history and not isinstance(history, list):
            logger.warning(f"无效的历史格式: {type(history)}，忽略历史")
            history_str = ""
        elif history:
            history_str = "\n\n".join(f"human:{row['question']}; ai:{row['answer']}" for row in history)
        else:
            history_str = ""

        llm_prompt = self.rag_prompt.format(
            context=context,
            history=history_str,
            question=optimized_user_query,
            phone=config.CUSTOMER_SERVICE_PHONE
        )

        try:
            yield from self.llm(llm_prompt)
        except Exception as e:
            logger.error(f"问题：{original_user_query}，回答失败：{e}")
            yield f"抱歉，我无法回答您的问题。请联系人工客服: {config.CUSTOMER_SERVICE_PHONE}"

        process_time = time.time() - start_time
        logger.info(f"专业问题的回答耗时：{round(process_time, 3)}秒")
        return


