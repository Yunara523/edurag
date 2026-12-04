from pymilvus import MilvusClient

if __name__ == '__main__':
    client = MilvusClient(uri="http://127.0.0.1:19530")
    print(f"client-->{client}")

    db_list = client.list_databases()
    print(f"当前有的数据库：{db_list}")

    if "db_demo_1" not in db_list:
        client.create_database("db_demo_1")
    db_list = client.list_databases()
    print(f"当前有的数据库：{db_list}")

    client.drop_database("db_demo_1")
    db_list = client.list_databases()
    print(f"当前有的数据库：{db_list}")
