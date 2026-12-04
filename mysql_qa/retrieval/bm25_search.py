"""
    Redis的作用如下：
        1- 存储原始、分词的数据
        2- 将FAQ(462)问题缓存到Redis中
        3- 将用户曾经问过的问题缓存
"""
import numpy as np
from base.logger import logger
from base.config import config
from cache.redis_client import RedisClient
from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.utils.preprocess import preprocess_text
from rank_bm25 import BM25Okapi
from langchain_text_splitters import RecursiveCharacterTextSplitter

ORIGIN_QUESTION_KEY = "edurag:origin_questions"
JIEBA_QUESTION_KEY = "edurag:jieba_questions"

class BM25Search:
    def __init__(self, redis:RedisClient, mysql:MySQLClient):

        self.redis = redis
        self.mysql = mysql
        self.bm25:BM25Okapi = None

        self.original_question_list = None
        self.jieba_question_list = None

        self._load_data()

    def _load_data(self):
        """
        将MySQL中的数据同步一份到Redis，同时分词训练得到BM25
        :return:
        """

        original_question_list = self.redis.get_data(key=ORIGIN_QUESTION_KEY)
        jieba_question_list = self.redis.get_data(key=JIEBA_QUESTION_KEY)

        if not original_question_list or not jieba_question_list:
            logger.info("第一次启动项目：Redis中没有数据")

            if not original_question_list:
                original_question_list = self.mysql.fetch_questions()
            self.redis.set_data(key=ORIGIN_QUESTION_KEY, value=original_question_list)

            jieba_question_list = [preprocess_text(oq) for oq in original_question_list]
            self.redis.set_data(key=JIEBA_QUESTION_KEY,value=jieba_question_list)

            logger.info("第一次启动项目：MySQL数据同步到Redis中成功")

        self.original_question_list = original_question_list
        self.jieba_question_list = jieba_question_list

        self.bm25 = BM25Okapi(self.jieba_question_list)
        logger.info("构建BM25算法成功")

    def query(self, user_query, threshold=(0.85,10)):
        """
            实现 FQA 查询：用户输入一个query,进行bm25相似度检索，返回相似度超过双重阈值的问题对应的答案
            1. 判断query是否合法，非空字符串
            2. 先查redis中是否有一样的问题
            3. 对query分词
            4. 用bm25计算query和所有问题的相似度
            5. 对相似度分数进行softmax归一化
            6. 取最大相似度分数，包括 原始分数 和 归一化分数
            7. 双重阈值判断。包括 相对阈值0.85 和 绝对阈值10.0
            8. 查看redis中是否有该问题的答案
            9. 查看mysql中是否有该问题的答案
            10. 返回答案，并写入redis
            :param query: 用户输入问题
            :param threshold: 阈值，包含相对阈值和绝对阈值
            :return: 元组，(问题的答案, 是否需要查询RAG), True/False, 最相似的问题对应的答案, 是否调用RAG系统
        """

        if not isinstance(user_query, str) or not user_query.strip():
            logger.info(f"用户输入的问题有误：{user_query}")
            return None, False

        answer = self.redis.get_answer(user_query)
        if answer:
            logger.info(f"缓存Redis中检索到了答案，{user_query}")
            return answer,False

        user_query_token = preprocess_text(user_query)

        bm25_score_arr = self.bm25.get_scores(user_query_token)

        scores = self._soft_max(bm25_score_arr)

        best_index = scores.argmax()
        best_score = bm25_score_arr[best_index]
        best_score_softmax = scores[best_index]
        best_question = self.original_question_list[best_index]
        logger.info(f"用户问题：{user_query}，高相关性的原始问题：{best_question}，原始最高分数：{best_score}，归一化最高分数：{best_score_softmax}")

        if best_score_softmax>=threshold[0] and best_score>=threshold[1]:
            logger.info(f"用户的问题属于高相关性{user_query}")

            answer = self.redis.get_answer(user_query)
            if answer:
                return answer, False

            answer = self.mysql.get_answer(best_question)

            if answer:
                self.redis.set_data(f"answer:{user_query}",answer)
                logger.info(f"Redis缓存没有数据，查MySQL。{user_query}")
                return answer, False
            else:
                logger.warning(f"高相关性，但是Redis、MySQL都没有数据。走RAG。{user_query}")
                return None, True

        return None, True

    def _soft_max(self, bm25_score_arr):
        value = np.exp(bm25_score_arr - np.max(bm25_score_arr))

        return value / np.sum(value)

