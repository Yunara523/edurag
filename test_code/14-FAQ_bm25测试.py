from mysql_qa.retrieval.bm25_search import BM25Search
from cache.redis_client import RedisClient
from mysql_qa.db.mysql_client import MySQLClient

if __name__ == '__main__':
    redis = RedisClient()
    mysql = MySQLClient()

    obj = BM25Search(redis,mysql)

    print(obj.query("关联子查询的执行顺序是啥?"))

