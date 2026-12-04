"""
    本文件的核心作用有如下两个：
        1- 离线：子块向量化，存储到Milvus
        2- 在线：稀疏、稠密向量混合检索，检索结果粗排、精排
"""
import hashlib
import os

import torch
from langchain_core.documents import Document
from milvus_model.hybrid import BGEM3EmbeddingFunction
from pymilvus import MilvusClient, DataType, AnnSearchRequest, RRFRanker
from sentence_transformers import CrossEncoder

from base.logger import logger
from base.config import config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class VectorStore:
    def __init__(
            self,
            collection_name=config.MILVUS_COLLECTION_NAME,
            host=config.MILVUS_HOST,
            port=config.MILVUS_PORT,
            database = config.MILVUS_DATABASE_NAME
    ):
        """
        初始化 Milvus
        1.构造 milvus连接参数
        2.创建 milvus客户端
        3.加载 embedding模型
        4.加载 rerank重排模型
        5.创建或加载 milvus集合

        :param collection_name: milvus集合名称
        :param host: milvus服务器地址
        :param port: milvus端口
        :param database: milvus数据库名称
        """

        self.collection_name = collection_name
        self.host = host
        self.port = port
        self.database = database

        self.client = MilvusClient(
            uri = f"http://{self.host}:{self.port}", db_name="default",
        )

        bge_m3_model_path = os.path.join(config.MODELS_DIR, "bge-m3")

        self.embedding_function = BGEM3EmbeddingFunction(
            model_name_or_path=bge_m3_model_path,
            use_fp16=False,
            device=DEVICE,
        )

        self.dense_dim = self.embedding_function.dim['dense']

        rerank_model_path = os.path.join(config.MODELS_DIR, "bge-reranker-large")

        self.reranker = CrossEncoder(
            model_name=rerank_model_path,
            device=DEVICE
        )

        self._create_or_load_collection()

    def _create_or_load_collection(self):
        """
        创建或加载 database 和 collection
        1.创建并切换到指定database
        2.创建集合：如果集合不存在，创建字段与索引
        3.加载集合：如果集合已经存在
        :return: None
        """
        if self.database not in self.client.list_databases():
            self.client.create_database(self.database)
            logger.info(f"创建数据库 {self.database} 成功")

        self.client.use_database(self.database)
        logger.info(f"切换到数据库 {self.database}")

        collection_exists = self.client.has_collection(self.collection_name)
        if collection_exists:
            stats = self.client.get_collection_stats(self.collection_name)
            row_count = int(stats.get("row_count", 0))
            if row_count > 0:
                logger.info(f"集合 {self.collection_name} 已存在且有 {row_count} 条数据，直接加载")
            else:
                self.client.drop_collection(self.collection_name)
                logger.info(f"已删除空集合: {self.collection_name}")
                collection_exists = False

        if not collection_exists:
            schema = self.client.create_schema(
                auto_id=False,
                enable_dynamic_field=True,
            )

            schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=100)
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            schema.add_field(field_name="parent_id", datatype=DataType.VARCHAR, max_length=100)
            schema.add_field(field_name="parent_content", datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=50)
            schema.add_field(field_name="timestamp", datatype=DataType.VARCHAR, max_length=50)

            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_index",
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 16}
            )

            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"drop_ratio_build" :0.2}
            )

            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params
            )
            logger.info(f"创建集合 {self.collection_name} 成功")

        else:
            logger.info(f"集合 {self.collection_name} 已经存在")

        self.client.load_collection(self.collection_name)
        logger.info(f"加载集合 {self.collection_name} 成功")

    def add_documents(self,documents,batch_size=1000):
        """
        对子块列表进行向量化处理，然后存储到Milvus中
        :param documents: 子块列表，List类型
        :param batch_size: 批次大小
        :return:
        """

        total_chunk_cnt = len(documents)
        logger.info(f"将子块存储到Milvus，子块个数{total_chunk_cnt}")

        for start_index in range(0, total_chunk_cnt, batch_size):
            end_index = min(start_index+batch_size, total_chunk_cnt)
            batch_docs = documents[start_index:end_index]

            self._process_document_batch(batch_docs, start_index, end_index)

        self._refresh_collection_after_upsert()
        logger.info("将子块存储到Milvus，并且重新加载集合成功")

    def _process_document_batch(self,batch_docs, start_index, end_index):
        try:
            texts = [doc.page_content for doc in batch_docs]

            embedds = self.embedding_function(texts)

            entity_list = self._build_milvus_data(batch_docs, embedds)

            self._upsert_batch_data(entity_list)
        except Exception as e:
            logger.error(f"针对每一批chunk进行处理失败，失败范围[{start_index}:{end_index}]，错误信息：{e}")

    def _build_milvus_data(self,batch_docs, embedds):

        entity_list = []

        for i,child_doc in enumerate(batch_docs):
            id = hashlib.md5(child_doc.page_content.encode("utf-8")).hexdigest()

            dense_vector = embedds["dense"][i].tolist()

            sparse = embedds["sparse"][i]

            sparse_vector = self._build_sparse_vector(sparse)

            entity_list.append({
                "id":id,
                "text":child_doc.page_content,
                "dense_vector":dense_vector,
                "sparse_vector":sparse_vector,
                "parent_id":child_doc.metadata["parent_id"],
                "parent_content":child_doc.metadata["parent_content"],
                "source":child_doc.metadata["source"],
                "timestamp":child_doc.metadata["timestamp"],
                "child_id":child_doc.metadata["child_id"]
            })

        return entity_list

    def _build_sparse_vector(self,sparse):

        sparse_vector = {}

        token_id_list = sparse.col
        token_weighted_list = sparse.data

        for id,weighted in zip(token_id_list,token_weighted_list):
            sparse_vector[int(id)] = float(weighted)

        return sparse_vector

    def _upsert_batch_data(self,entity_list):
        if entity_list:
            self.client.upsert(collection_name=self.collection_name, data=entity_list)

    def _refresh_collection_after_upsert(self):
        self.client.flush(self.collection_name)
        self.client.release_collection(self.collection_name)
        self.client.load_collection(self.collection_name)

    def hybrid_search_with_rerank(self,optimized_user_query,source,top_k=config.RETRIEVAL_K):
        """
        混合检索、粗排、精排
        :param optimized_user_query: 优化后的用户问题
        :param source: 学科。例如：ai、java、ui
        :param top_k: 精排后返回的结果条数
        :return:
        """

        user_query_embedd = self.embedding_function([str(optimized_user_query)])

        dense_vector = user_query_embedd["dense"][0]
        sparse_array = self._build_sparse_vector(user_query_embedd["sparse"][0])

        expr = f"source=='{source}'" if source else None

        dense_search = AnnSearchRequest(
            data=[dense_vector],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"nprobe": 4}},
            limit=top_k,
            expr=expr
        )

        sparse_search = AnnSearchRequest(
            data=[sparse_array],
            anns_field="sparse_vector",
            param={"metric_type": "IP", "params": {"nprobe": 4}},
            limit=top_k,
            expr=expr
        )

        ranker = RRFRanker()

        search_result = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_search, sparse_search],
            ranker=ranker,
            limit=top_k,
            output_fields=["id", "text", "parent_id", "parent_content", "source", "timestamp"]
        )

        return self._rerank_result(search_result[0],optimized_user_query)

    def _rerank_result(self,result_list,optimized_user_query):
        child_chunk_list = [self._transform_2_document(data_dict["entity"]) for data_dict in result_list]

        unique_parent_doc_list = self._get_unique_parent_docs(child_chunk_list)

        rerank_doc_list = []
        if unique_parent_doc_list:
            if len(unique_parent_doc_list)<2:
                return unique_parent_doc_list

            query_parent_pairs = [[optimized_user_query,doc.page_content] for doc in unique_parent_doc_list]

            scores = self.reranker.predict(query_parent_pairs)

            rerank_doc_list = [doc for score,doc in sorted(zip(scores, unique_parent_doc_list), reverse=True)]
        else:
            return []

        return rerank_doc_list[:config.CANDIDATE_M]

    def _transform_2_document(self,entity_dict):

        return Document(
            page_content=entity_dict["text"],
            metadata={
                "parent_id":entity_dict["parent_id"],
                "parent_content":entity_dict["parent_content"],
                "source":entity_dict["source"],
                "timestamp":entity_dict["timestamp"]
            }
        )

    def _get_unique_parent_docs(self,child_chunk_list):

        parent_content_set = set()

        unique_parent_docs = []

        for child_chunk in child_chunk_list:
            parent_content = child_chunk.metadata.get("parent_content", child_chunk.page_content)

            if parent_content and parent_content not in parent_content_set:
                unique_parent_docs.append(
                    Document(
                        page_content=parent_content,
                        metadata=child_chunk.metadata
                    )
                )

                parent_content_set.add(parent_content)

        return unique_parent_docs

    @staticmethod
    def _escape_value(value):
        r"""
        转义字符串值中的 \ 和 " ，避免文件名里的特殊字符破坏过滤表达式（表达式注入）
        比如文件名是 a"b.pdf，不转义就会拼成 file_name == "a"b.pdf"，表达式直接语法报错
        """
        return str(value).replace("\\", "\\\\").replace('"', '\\"')

    def _build_file_filter(self, source, file_name):
        """
        构造按文件过滤的表达式，用于精确删除/统计某个文件的所有向量块
        Milvus 的 delete / query 都支持用标量字段做过滤，语法类似 SQL 的 where 条件。
        :param source: 学科名称，比如 ai
        :param file_name: 文件名，比如 LLM基础知识.pdf
        :return: 过滤表达式字符串
        """
        return f'source == "{self._escape_value(source)}" and file_name == "{self._escape_value(file_name)}"'

    def count_by_file(self, source, file_name):
        """
        统计某个文件在 Milvus 中的向量块数量
        用途：
            1.删除文件后校验是否"删干净了"；
            2.同名覆盖后校验是否"有旧块残留"（块数应该正好等于新文件切出来的块数）；
            3.知识库管理页展示每个文件已建索引的块数。
        注意：不能用 get_collection_stats 的 row_count 来校验删除结果。
             Milvus 的 delete 是"标记删除"，row_count 不会立刻减少，空间靠后台 compaction 回收，
             只有带 filter 的 count(*) 查询结果才是准确的。
        :param source: 学科名称
        :param file_name: 文件名
        :return: 该文件的向量块数量，文件不存在时返回 0
        """
        res = self.client.query(
            collection_name=self.collection_name,
            filter=self._build_file_filter(source, file_name),
            output_fields=["count(*)"],
        )
        return int(res[0]["count(*)"]) if res else 0

    def delete_by_file(self, source, file_name):
        """
        删除某个文件在 Milvus 中的所有向量块

        为什么能一次删掉一个文件的所有块？
            因为写入时每个块都打了 source（学科）+ file_name（文件名）两个标签，
            用过滤表达式就能把这个文件的所有块一次选中删除，不需要知道具体的主键ID。

        为什么删除后只需要 flush，不需要 release + load？
            delete 只是给数据打删除标记，索引结构本身没有变化，
            不存在"索引在空集合上训练"的问题，所以不用重新加载集合。
        :param source: 学科名称
        :param file_name: 文件名
        :return: 删除掉的块数量（用于日志与前端反馈）
        """
        deleted_count = self.count_by_file(source, file_name)
        if deleted_count == 0:
            logger.info(f"文件 {source}/{file_name} 在集合 {self.collection_name} 中没有向量块，跳过删除")
            return 0

        self.client.delete(
            collection_name=self.collection_name,
            filter=self._build_file_filter(source, file_name),
        )

        self.client.flush(self.collection_name)

        remain_count = self.count_by_file(source, file_name)
        logger.info(
            f"按文件删除完成：{source}/{file_name}，删除 {deleted_count} 块，剩余 {remain_count} 块"
        )
        return deleted_count

    def list_indexed_files(self, limit=10000):
        """
        列出 Milvus 中已经建好索引的所有文件（按 学科 + 文件名 去重）
        用途：一致性巡检。知识库列表以磁盘目录为"真相源"，再和这里的结果比对，
             就能发现"孤儿数据"（磁盘上文件已经没了，但向量还在库里）。
             孤儿数据会让用户检索到早已删除的内容，是真实系统里很常见的一类 bug。
        :param limit: 最多扫描多少个向量块（教学项目规模小，默认值足够）
        :return: list[dict]，每项包含 source / file_name / chunk_count
        """
        rows = self.client.query(
            collection_name=self.collection_name,
            filter='file_name != ""',
            output_fields=["source", "file_name"],
            limit=limit,
        )
        counter = {}
        for row in rows:
            key = (row.get("source", "unknown"), row.get("file_name", "unknown"))
            counter[key] = counter.get(key, 0) + 1
        return [
            {"source": source, "file_name": file_name, "chunk_count": count}
            for (source, file_name), count in sorted(counter.items())
        ]

    def _collection_row_count(self):
        """
        获取集合当前的总行数（近似值：标记删除但未 compaction 的数据可能仍被计入）
        用途：判断本次写入是不是"首次建库"，只有首次建库才需要 release + reload 集合
        :return: 行数，集合为空时返回 0
        """
        stats = self.client.get_collection_stats(self.collection_name)
        return int(stats.get("row_count", 0))

    def _check_schema_version(self):
        """
        校验已有集合是否包含 file_name 字段（知识库在线维护功能依赖该字段）

        Milvus 不支持给已存在的集合直接新增字段，只能重建集合。
        这里选择"明确报错"而不是"静默删库重建"：
            静默重建会丢掉全部向量数据且用户完全不知情，属于危险行为；
            明确报错 + 提示执行 init_data.py，把"是否重建"的决定权交给使用者。
        :return: None（schema 不匹配时抛 RuntimeError）
        """
        desc = self.client.describe_collection(self.collection_name)
        field_names = [field.get("name") for field in desc.get("fields", [])]
        if "file_name" not in field_names:
            raise RuntimeError(
                f"集合 {self.collection_name} 是旧版本 schema（缺少 file_name 字段），"
                f"无法支持知识库按文件增删。请执行 python init_data.py 重建向量库"
                f"（脚本会自动删除旧集合再全量重建），或在 config.ini 中换一个新的 collection_name。"
            )


if __name__ == '__main__':
    vs = VectorStore()
    result = vs.hybrid_search_with_rerank("黑马程序员的AI课程学费是多少",source="ai")
    print(result)
    print(len(result))