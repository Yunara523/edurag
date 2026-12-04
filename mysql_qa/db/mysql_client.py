"""
    在核心的代码基础上增加日志代码的思路有如下两种：
        第一种：一边写核心代码，一边顺手把日志也加上
        第二种：先把核心代码写完，写完以后，再酌情增加日志功能
"""

"""
    该代码负责如下的功能
        1- 建立与MySQL的连接
        2- 创建数据库
        3- 创建数据表，用来存储FAQ的完整数据
        4- 将FAQ的完整数据写入到表中
        5- 根据问题查询对应的答案
        6- 查询出所有的问题题目，用来构建BM25算法
"""
import pandas as pd
import pymysql
from base.config import config
from base.logger import logger

class MySQLClient:

    def __init__(self):
        """
        建立与MySQL的连接
        """

        try:
            self.conn = pymysql.connect(
                host=config.MYSQL_HOST,
                port=config.MYSQL_PORT,
                user=config.MYSQL_USER,
                password=config.MYSQL_PASSWORD,
                charset=config.MYSQL_CHARSET
            )

            self.cursor = self.conn.cursor()

            self.create_database()

            logger.info("初始化数据库成功")
        except Exception as e:
            logger.error(f"初始化数据库连接失败：{e}")
            raise

    def create_database(self):

        try:
            sql = f"create database if not exists {config.MYSQL_DATABASE} charset='utf8'"
            self.cursor.execute(sql)

            self.cursor.execute(f"use {config.MYSQL_DATABASE}")

            logger.info(f"创建数据库 {config.MYSQL_DATABASE} 成功")
        except Exception as e:
            logger.error(f"创建数据库 {config.MYSQL_DATABASE} 失败：{e}")
            raise

    def create_table(self):

        """
            subject_name：学科名称。ai、java、ui
            注意：问题不能重复
        """
        sql = """
            CREATE TABLE IF NOT EXISTS jpkb 
            (
                id     INT AUTO_INCREMENT PRIMARY KEY,
                subject_name    VARCHAR(20),
                question        VARCHAR(500) UNIQUE,
                answer          TEXT
            )
            """

        try:
            self.cursor.execute(sql)

            self.conn.commit()
            logger.info("创建高频问答数据表 成功")

        except Exception as e:
            logger.error(f"创建高频问答数据表 失败: {e}")
            raise

    def insert_data(self, file_path):
        faq_df = pd.read_csv(file_path, encoding="UTF-8")
        data_cnt = len(faq_df)

        try:

            for index, row in faq_df.iterrows():
                subject_name = row["学科名称"]
                question = row["问题"]
                answer = row["答案"]

                sql = """
                            insert into jpkb (subject_name,question,answer) values (%s, %s, %s)
                            on duplicate key update 
                            subject_name=values(subject_name), answer=values(answer)
                        """

                self.cursor.execute(sql, (subject_name, question, answer))

                self.conn.commit()

            logger.info(f"批量添加FAQ数据成功，添加了{data_cnt}条数据")
        except Exception as e:
            logger.error(f"批量添加FAQ数据失败：{e}")

            self.conn.rollback()
            raise

    def get_answer(self, user_query):
        """
        根据用户问题查询对应的答案
        :param user_query: 用户的原始问题
        :return: 对应的答案
        """

        try:

            sql = "select answer from jpkb where question=%s"
            self.cursor.execute(sql, (user_query,))
            result = self.cursor.fetchone()

            if result:
                answer = result[0]
                logger.info("根据用户问题查询对应的答案成功")
                return answer
            else:
                logger.info(f"根据用户问题查询对应的答案，结果为空，用户问题是：{user_query}")
                return None

        except Exception as e:
            logger.error(f"根据用户问题查询对应的答案失败，用户问题是：{user_query}，异常信息：{e}")
            raise

    def fetch_questions(self):

        try:
            sql = "select question from jpkb"
            self.cursor.execute(sql)

            result = self.cursor.fetchall()

            all_question = [q[0] for q in result]
            logger.info(f"查询MySQL中所有的问题成功，数据条数 {len(all_question)}")
            return all_question

        except Exception as e:
            logger.error(f"查询MySQL中所有的问题失败：{e}")
            raise

    def close(self):
        try:
            self.cursor.close()
            self.conn.close()

            logger.info(f"关闭数据库 {config.MYSQL_DATABASE} 成功")
        except Exception as e:
            logger.error(f"关闭数据库 {config.MYSQL_DATABASE} 连接失败：{e}")
            raise