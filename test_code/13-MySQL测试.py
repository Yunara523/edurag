from mysql_qa.db.mysql_client import MySQLClient
from pathlib import Path

if __name__ == '__main__':
    client = MySQLClient()



    print(client.get_answer("aaa"))
    print(client.get_answer("Ubuntu上Navicat for MySQL 显示乱码"))


    client.close()
