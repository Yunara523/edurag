import os
from base.config import config
from base.logger import logger
from rag_qa.core.document_processor import process_documents
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.rag_system import RAGSystem
from rag_qa.core.prompts import RAGPrompts
from openai import OpenAI


class EduRAGApp:
    def __init__(self, query_mode=True, directory_path="./ai_data"):
        self.query_mode = query_mode
        self.directory_path = directory_path
        self.valid_sources = config.VALID_SOURCES

        self.client = self._init_openai_client()
        if self.query_mode and self.client is None:
            raise RuntimeError("查询模式需要语言模型客户端，但初始化失败。")

        self.vector_store = self._init_vector_store()
        if self.vector_store is None:
            raise RuntimeError("无法连接到向量数据库，程序无法继续。")

        self.rag_system = None
        if self.query_mode:
            try:
                self.rag_system = RAGSystem(self.vector_store, self._call_llm)
            except Exception as e:
                logger.error(f"初始化 RAGSystem 失败: {e}")
                raise RuntimeError("初始化 RAGSystem 失败")

    def _init_openai_client(self):
        """
        初始化 DashScope API 客户端 (通过 OpenAI 接口)。
        确保环境变量 DASHSCOPE_API_KEY 和 DASHSCOPE_BASE_URL 已设置。
        """
        try:
            return OpenAI(
                api_key=config.DASHSCOPE_API_KEY,
                base_url=config.DASHSCOPE_BASE_URL,
            )
        except Exception as e:
            logger.error(f"初始化 OpenAI 客户端失败 (请检查 API Key 和 Base URL): {e}")
            return None

    def _init_vector_store(self):
        """初始化 VectorStore。"""
        try:
            return VectorStore(
                collection_name=config.MILVUS_COLLECTION_NAME,
                host=config.MILVUS_HOST,
                port=config.MILVUS_PORT,
                database=config.MILVUS_DATABASE_NAME,
            )
        except Exception as e:
            logger.error(f"初始化 VectorStore 失败 (请检查 Milvus 连接配置): {e}")
            return None

    def _call_llm(self, prompt, system_prompt=None):
        """调用 LLM。"""
        if not self.client:
            logger.error("LLM 客户端未初始化，无法调用 call_dashscope")
            return "错误: LLM客户端不可用"

        try:
            if system_prompt is None:
                system_prompt = RAGPrompts.rag_system_prompt()

            completion = self.client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ]
            )

            if completion.choices and completion.choices[0].message:
                return completion.choices[0].message.content

            logger.error("LLM API 调用返回无效响应或空消息")
            return "错误: LLM返回无效响应"
        except Exception as e:
            logger.error(f"LLM API (call_dashscope) 调用失败: {e}")
            return f"错误: 调用LLM失败 - {e}"

    def run(self):
        """根据模式执行不同操作。"""
        if not self.query_mode:
            self._process_data_mode()
        else:
            self._run_query_mode()

    def _process_data_mode(self):
        """数据处理模式。"""
        logger.info("进入数据处理模式...")
        total_chunks_added = 0

        for source_dir in self.valid_sources:
            dir_path = os.path.join(self.directory_path, f"{source_dir}_data")
            if os.path.exists(dir_path):
                logger.info(f"开始处理目录: {dir_path}")
                try:
                    chunks = process_documents(
                        dir_path,
                        config.PARENT_CHUNK_SIZE,
                        config.CHILD_CHUNK_SIZE,
                        config.CHUNK_OVERLAP,
                    )
                    if chunks:
                        self.vector_store.add_documents(chunks)
                        total_chunks_added += len(chunks)
                        logger.info(f"成功处理目录 {dir_path}，添加了 {len(chunks)} 个文档块")
                    else:
                        logger.info(f"目录 {dir_path} 未发现有效文档或处理结果为空")
                except Exception as e:
                    logger.error(f"处理目录 {dir_path} 时出错: {e}")
            else:
                logger.warning(f"目录 {dir_path} 不存在，跳过处理")

        logger.info(f"数据处理完成，共添加了 {total_chunks_added} 个文档块到向量存储")

    def _run_query_mode(self):
        """交互式查询模式。"""
        if not self.client:
            print("错误：查询模式需要语言模型客户端，但初始化失败。")
            return

        logger.info("进入交互式查询模式...")

        print("\n欢迎使用 EduRAG 交互式查询系统！")
        print(f"支持的学科类别：{self.valid_sources}")
        print("输入您的问题，或输入 'exit' 退出。")

        while True:
            query = input("\n请输入您的问题：")
            if query.lower() == "exit":
                logger.info("用户退出查询模式")
                print("再见！")
                break

            if not query.strip():
                print("用户问题为空，无法回答")
                continue

            source_filter_input = input(
                f"请输入学科类别 ({'/'.join(self.valid_sources)}) (直接回车默认不过滤)："
            ).strip()

            source_filter = None
            if source_filter_input:
                if source_filter_input in self.valid_sources:
                    source_filter = source_filter_input
                    logger.info(f"用户选择了学科过滤: {source_filter}")
                else:
                    logger.warning(f"无效的学科类别 '{source_filter_input}'，将不过滤")
                    print(f"提示：输入的学科 '{source_filter_input}' 无效，将不过滤。")

            try:
                print("正在生成答案，请稍候...")
                answer = "".join(
                    self.rag_system.generate_answer(query, source=source_filter,history=[])
                )
                print("-" * 30)
                print(f"问题: {query}")
                print(f"回答: {answer}")
                print("-" * 30)
            except Exception as e:
                logger.error(f"处理查询 '{query}' 时失败: {str(e)}")


def main(query_mode=True, directory_path="./ai_data"):
    try:
        app = EduRAGApp(query_mode=query_mode, directory_path=directory_path)
        app.run()
    except RuntimeError:
        return


if __name__ == "__main__":

    main(query_mode=True, directory_path="./ai_data")

