from cache.redis_client import RedisClient

if __name__ == '__main__':
    client = RedisClient()

    client.set_data("aa","666")

    client.show_all_data()

    print("="*30)

    print(client.get_data("aa"))
    print(client.get_data("xxxxx"))

    client.set_data(key="answer:红马程序员的AI大模型课程学费是多少",value="666000元")

    print("=" * 30)
    print(client.get_answer("红马程序员的AI大模型课程学费是多少"))

    client.show_all_data()