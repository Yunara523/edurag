import time

from base.logger import logger
from base.config import config
from cache.redis_client import RedisClient
from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.retrieval.bm25_search import BM25Search

class FAQ:
    def __init__(self):
        self.redis = RedisClient()

        self.mysql = MySQLClient()

        self.bm25 = BM25Search(self.redis, self.mysql)

    def query(self,user_query):
        """
        根据用户问题查询对应的答案
        :param user_query: 用户问题
        :return: 对应的答案
        """

        start_time = time.time()

        answer,rag_flag = self.bm25.query(user_query,threshold=config.BM25_THRESHOLD)
        if not answer:
            logger.info(f"FAQ系统没有查到用户问题对应的答案，用户的问题是：{user_query}")
            answer = "FAQ系统没有查到答案"

        use_time = time.time() - start_time
        logger.info(f"FAQ系统查询用户问题的耗时：{round(use_time, 4)}秒")

        return answer,rag_flag


if __name__ == '__main__':
    mysql_system = FAQ()

    try:
        print("\n欢迎使用 MySQL 问答系统！")
        print("输入查询进行问答，输入 'exit' 退出。")

        while True:
            query = input("\n输入查询: ").strip()
            if query.lower() == "exit":
                logger.info("退出 MySQL 系统")
                print("再见！")
                break

            answer = mysql_system.query(query)

            print(f"\n答案: {answer}")

    except Exception as e:
        logger.error(f"系统错误: {e}")
        print(f"发生错误: {e}")
    finally:
        mysql_system.mysql.close()
