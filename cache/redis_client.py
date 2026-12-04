import json

import redis
from base.logger import logger
from base.config import config

class RedisClient:

    def __init__(self):
        try:
            self.client = redis.StrictRedis(
                host=config.REDIS_HOST,
                port=config.REDIS_PORT,
                password=config.REDIS_PASSWORD,
                db=config.REDIS_DB,
                decode_responses=True
            )
            logger.info("连接Redis成功")
        except Exception as e:
            logger.error(f"连接Redis报错了：{e}")
            raise

    def set_data(self,key,value):
        try:
            self.client.set(key, json.dumps(value, ensure_ascii=False))
            logger.info("数据添加到Redis成功")
        except Exception as e:
            logger.error(f"数据添加到Redis失败：{e}")

    def get_data(self,key):
        try:
            result = self.client.get(key)
            return json.loads(result) if result else None
        except Exception as e:
            logger.error(f"查询Redis失败，key={key}，{e}")
            return None

    def get_answer(self,query):
        """
        查询数据：根据问题查询答案
        :param query: 用户问题
        :return: 问题对应的答案
        """

        try:
            """
                为什么key要写成 answer:{query}？
                答：不是必须的，可以自定义
            """

            answer = self.client.get(f"answer:{query}")

            if answer:
                return answer
            return None
        except Exception as e:
            logger.error(f"查询Redis失败，key={query}，{e}")
            return None

    def show_all_data(self):

        try:
            keys = self.client.keys("*")
            if not keys:
                print("Redis 中无数据")
                logger.info("Redis 中无数据")
                return

            print(f"\n{'=' * 60}")
            print(f"Redis 中共有 {len(keys)} 个键值对:")
            print(f"{'=' * 60}")

            for key in keys:
                value = self.client.get(key)
                try:
                    parsed_value = json.loads(value) if value else None
                    print(f"键: {key}")
                    print(f"值: {json.dumps(parsed_value, indent=2, ensure_ascii=False)}")
                except (json.JSONDecodeError, TypeError):
                    print(f"键: {key}")
                    print(f"值: {value}")
                print("-" * 60)

            logger.info(f"成功展示 Redis 数据，共 {len(keys)} 个键值对")
        except redis.RedisError as e:
            print(f"查看数据失败: {e}")
            logger.error(f"查看 Redis 数据失败: {e}")