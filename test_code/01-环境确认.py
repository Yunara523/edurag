import redis
import pymysql
from pymilvus import connections, utility

def milvus_test():
    connections.connect(host="localhost", port="19530")

    print(f"Milvus version: {utility.get_server_version()}")

def redis_test():
    client = redis.Redis(host="localhost", port=6379, password="1234", decode_responses=True)

    client.set("test_key", "Hello, Redis!")
    value = client.get("test_key")
    print(f"Redis value: {value}")

def mysql_test():
    try:
        conn = pymysql.connect(
            host="localhost",
            port=3307,
            user="root",
            password="123456",
            database="subjects_kg",
            charset="utf8mb4"
        )
        with conn.cursor() as cursor:
            cursor.execute("SELECT VERSION();")
            version = cursor.fetchone()[0]
            print(f"MySQL 连接成功，版本: {version}")
    except Exception as e:
        print(f"MySQL 连接失败: {e}")
    finally:
        try:
            conn.close()
        except:
            pass

if __name__ == '__main__':
    milvus_test()
    redis_test()
    mysql_test()