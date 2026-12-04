import time
import uuid

import pymysql
from openai import OpenAI

from mysql_qa.db.mysql_client import MySQLClient
from cache.redis_client import RedisClient
from mysql_qa.retrieval.bm25_search import BM25Search
from rag_qa.core.prompts import RAGPrompts
from rag_qa.core.rag_system import RAGSystem
from base.logger import logger
from base.config import config
from rag_qa.core.vector_store import VectorStore

class IntegratedQASystem:
    def __init__(self):
        self.mysql_client = MySQLClient()
        self.redis_client = RedisClient()
        self.faq = BM25Search(redis=self.redis_client, mysql=self.mysql_client)
        self.rag = RAGSystem(
            vector_store=VectorStore(),
            llm=self.call_dashscope_api,
        )
        self.client = OpenAI(
            api_key=config.DASHSCOPE_API_KEY,
            base_url=config.DASHSCOPE_BASE_URL
        )
        self.logger = logger
        self.config = config
        self.init_conversations_table()

    def call_dashscope_api(self, prompt, system_prompt=None):
        try:
            if system_prompt is None:
                system_prompt = RAGPrompts.rag_system_prompt()

            completion = self.client.chat.completions.create(
                model=self.config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                timeout=30,
                stream=True
            )
            collected_content = ""
            for chunk in completion:
                if chunk.choices and chunk.choices[0].delta.content:
                    collected_content += chunk.choices[0].delta.content
                    yield chunk.choices[0].delta.content
            return collected_content

        except Exception as e:
            logger.error(f"调用 DashScope API 异常: {e}")
            yield f"出问题了,请联系客服: {config.CUSTOMER_SERVICE_PHONE}!"

    def init_conversations_table(self):
        try:
            self.mysql_client.cursor.execute("""
                                                 CREATE TABLE IF NOT EXISTS conversations
                                                 (
                                                     id          BIGINT AUTO_INCREMENT PRIMARY KEY,
                                                     session_id  VARCHAR(36)           NOT NULL,
                                                     question    TEXT                  NOT NULL,
                                                     answer      TEXT                  NOT NULL,
                                                     timestamp   DATETIME              NOT NULL,
                                                     _is_deleted BOOLEAN DEFAULT FALSE NOT NULL,
                                                     INDEX idx_session_id (session_id)
                                                 )
                                                 """)
            self.mysql_client.conn.commit()
            self.logger.info("对话历史表初始化成功")
        except pymysql.MySQLError as e:
            self.logger.error(f"初始化对话历史表失败: {e}")
            raise

    def get_session_history(self,session_id):
        """
        为什么SQL中要desc降序；而外面处理完后又升序排？
        答：
            SQL中要desc降序 的目的 取最近/最新的 n轮对话
            处理完后又升序排 的目的 语义顺序调整回正常的顺序，保证语义信息完整
        """
        sql = """
            select 
                question,answer
            from conversations
            where session_id=%s and _is_deleted=FALSE
            order by timestamp desc
            limit %s
        """

        try:
            self.mysql_client.cursor.execute(sql, (session_id, 5))
            result = self.mysql_client.cursor.fetchall()
            history = [{"question": row[0], "answer": row[1]} for row in result if row]
            logger.info(f"history-->{history}")

            return history[::-1]

        except Exception as e:
            logger.error(f"获取历史对话失败：{e}")
            return []

    def update_session_history(self, session_id: str, question: str, answer: str) -> list:
        try:
            self.mysql_client.cursor.execute("""
                                             INSERT INTO conversations (session_id, question, answer, timestamp)
                                             VALUES (%s, %s, %s, NOW())
                                             """, (session_id, question, answer))
            history = self.get_session_history(session_id)
            
            self.mysql_client.conn.commit()
            self.logger.info(f"对话 {session_id} 历史更新成功")
            return history
        except pymysql.MySQLError as e:
            self.logger.error(f"更新对话历史失败: {e}")
            self.mysql_client.conn.rollback()
            raise
        except Exception as e:
            self.logger.error(f"更新对话历史意外错误: {e}")
            self.mysql_client.conn.rollback()
            raise

    def clear_session_history(self, session_id: str) -> bool:

        """
        _is_deleted
            逻辑删除：实际工作中经常使用。数据还在，只是通过一个额外的指标标记该数据用不到了
            物理删除：真正的删除数据，表中不在有这个数据
        """
        try:
            new_sql = """
                      update conversations
                      set _is_deleted = True
                      WHERE session_id = %s \
                      """
            self.mysql_client.cursor.execute(new_sql, (session_id,))
            self.mysql_client.conn.commit()
            self.logger.info(f"对话 {session_id} 历史已清除")
            return True
        except pymysql.MySQLError as e:
            self.logger.error(f"清除对话历史失败: {e}")
            self.mysql_client.conn.rollback()
            return False

    def query(self,user_query,source,session_id):
        if not user_query:
            yield "请输入问题!", True
            return

        start_time = time.time()

        history_list = self.get_session_history(session_id)

        answer,is_need_rag = self.faq.query(user_query,threshold=config.BM25_THRESHOLD)

        if answer:
            duration = time.time() - start_time
            logger.info("在 FQA 模块获取到了答案，执行时间: {}".format(duration))

            if session_id:
                self.update_session_history(session_id,user_query,answer)
                self.redis_client.set_data(user_query,answer)
            yield answer, True
            return

        if is_need_rag:
            all_answer = ''
            for delta_content in self.rag.generate_answer(user_query,source,history_list):
                all_answer += delta_content
                yield delta_content, False

            if session_id:
                self.update_session_history(session_id, user_query, all_answer)

            duration = time.time() - start_time
            logger.info("在 RAG 系统中获取到了答案，执行时间: {}".format(duration))
            self.redis_client.set_data(user_query, all_answer)
            yield '', True

def main():
    qa_system = IntegratedQASystem()
    session_id = str(uuid.uuid4())
    print("\n欢迎使用集成问答系统！")
    print(f"对话ID: {session_id}")
    print(f"支持的学科类别：{qa_system.config.VALID_SOURCES}")
    print("输入查询进行问答，输入 'exit' 退出。")
    try:
        while True:
            time.sleep(1)
            query = input("\n输入查询: ").strip()
            if query.lower() == "exit":
                logger.info("退出系统")
                print("再见！")
                break
            source_filter = input(f"请输入学科类别 ({'/'.join(qa_system.config.VALID_SOURCES)}) (直接回车默认不过滤): ").strip()
            if source_filter and source_filter not in qa_system.config.VALID_SOURCES:
                logger.warning(f"无效的学科类别 '{source_filter}'，将不过滤")
                source_filter = None
            print("\n答案: ", end="", flush=True)
            answer = ""
            for token, is_complete in qa_system.query(query, source=source_filter, session_id=session_id):
                if token:
                    print(token, end="", flush=True)
                    answer += token
                if is_complete:
                    print()
                    break
            history = qa_system.get_session_history(session_id)
            print("\n最近对话历史:")
            for idx, entry in enumerate(history, 1):
                print(f"{idx}. 问: {entry['question']}\n   答: {entry['answer']}")
    except Exception as e:
        logger.error(f"系统错误: {e}")
        print(f"发生错误: {e}")
    finally:
        qa_system.mysql_client.close()

if __name__ == '__main__':
    main()