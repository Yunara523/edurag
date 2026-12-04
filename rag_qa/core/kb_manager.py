"""
知识库在线维护模块（RAG 层：文档的动态增删）

一句话设计原则：
    在 RAG 里"一个文件 = 一批向量块"，文件是知识库的最小操作单位。
    所有增删操作都在做同一件事：让【磁盘上的文件】和【Milvus 里的向量块】保持一致。

三种操作的逻辑：
    1.新增文件（该学科下没有同名文件）
        落盘 -> 解析(含OCR) -> 父子分块 -> bge-m3 向量化 -> upsert 写入 Milvus
        只写这一个文件的块，不动知识库里其他文件的向量，所以是"增量建库"，不是全量重建。

    2.删除文件
        先删向量 -> 再删磁盘文件
        顺序不能反：先删向量，用户立刻检索不到（业务上马上生效）；
                   磁盘文件后删，万一失败还能重试，不会出现"文件没了但向量还在"的孤儿数据。

    3.同名文件（覆盖更新）
        先按"学科 + 文件名"删掉旧向量 -> 再写入新向量，不保留历史版本。
        为什么不能直接 upsert 覆盖？
            主键是"文件名 + 块序号"的哈希，新版本分块数变少时（旧100块、新80块），
            upsert 只覆盖前80块，第81~100块的旧向量会永久残留、继续被检索到，导致答案新旧混杂。
        所以实现上把"新增"和"覆盖"合并成同一条路径：索引前先无条件 delete_by_file 清一次。
            新增文件时这次删除是空操作（0 块）；覆盖时它正好清掉旧版本 —— 不需要写分支判断。

        这也是主流 RAG 平台（Dify / FastGPT / RAGFlow）的做法：文档级覆盖重建，不做块级 diff。
        块级 diff 的收益接近于零：文件改一个段落，分块边界整体位移，几乎所有块都变了。
        版本管理应该交给 Git / 对象存储，向量库只保存"当前生效版本"。

两个必须理解的工程细节：
    1.为什么用后台队列串行处理，而不是在接口里同步执行？
        - 解析 + OCR + 向量化是分钟级操作，同步执行会让 HTTP 请求超时；
        - Milvus 的 flush / release / load 都是集合级操作，两个任务并发执行会互相干扰，
          期间线上检索可能查不到数据。
        所以用"单 worker 串行消费队列"，最简单也最安全（生产环境换成 Celery / MQ，思路完全一致）。
        接口只做 校验 + 落盘 + 入队 就立即返回，前端轮询列表接口看状态。
        状态机：pending(排队中) -> indexing(索引中) -> ready(成功) / failed(失败)

    2.为什么文件列表以磁盘目录为"真相源"？
        - 磁盘上是"应该有什么"，Milvus 里是"实际索引了什么"，两边一比对就能发现不一致：
            有文件、没索引 -> 页面显示"未索引"，给"重建"入口；
            有索引、没文件 -> 孤儿数据，给"清理"入口。
        - 这样即使进程中途崩溃，重启后也能自愈，不需要额外维护一张状态表。

范围说明（教学项目的刻意取舍，不是遗漏）：
    1.只维护 RAG 层的文档知识库；FQA 层（MySQL 问答库 + 内存 BM25 索引）仍然走 init_data.py 重建。
      原因：BM25 索引是服务启动时在内存里一次性构建的，在线改动还需要"重建 BM25 + 清 Redis 答案缓存"，
      那是另一个知识点（缓存与索引的双源一致性），不混在这一课里。
    2.只允许上传到已有的学科目录（config.ini 的 valid_sources）。
      新增学科会牵动意图分类模型的标签体系和前端下拉框，是另一条完整链路。

常见的面试题：
Q1：知识库新增一个文档，是增量写入还是重建整个索引？
A：增量写入，只处理这一个文件。只有换 embedding 模型、改分块策略、改集合 schema 才需要全量重建，
   生产环境全量重建用"影子集合 + alias 别名切换"实现零停机。

Q2：怎么删除一个文档的所有向量？
A：写入时给每个块打上 source + file_name 标签，删除时用标量过滤表达式一次删掉。
   注意 Milvus 的 delete 是标记删除，校验结果要用带 filter 的 count(*)，不能看 row_count。

Q3：上传大文件建索引很慢，接口怎么设计？
A：接口只做校验 + 落盘 + 入队就立即返回，解析和向量化交给后台任务，前端轮询状态。
   失败要回滚（删掉该文件已写入的向量），宁可有文件没索引（可重试），也不能留半截脏数据。

Q4：怎么保证向量库和源文件的一致性？
A：以磁盘目录为真相源做双向比对，检测"未索引"和"孤儿数据"两类不一致，页面上提供重建/清理入口。
   更进一步可以用定时巡检任务自动修复。
"""

import os
import re
import threading
import queue
from datetime import datetime

from base.config import config
from base.logger import logger
from rag_qa.core.document_processor import process_documents, document_loaders


SUPPORTED_EXTENSIONS = tuple(document_loaders.keys())

MAX_FILE_SIZE_MB = 50

MAX_FILE_NAME_LEN = 60

FILE_NAME_PATTERN = re.compile(r'^[\u4e00-\u9fa5A-Za-z0-9_\-. ]+$')

STATUS_PENDING = "pending"
STATUS_INDEXING = "indexing"
STATUS_READY = "ready"
STATUS_FAILED = "failed"
STATUS_DELETING = "deleting"


class KBManager:
    """
    知识库在线维护：文件的上传（新增/同名覆盖）、删除、列表、一致性巡检
    复用 app 启动时已经加载好的 VectorStore 实例（bge-m3 与 reranker 模型约 6G，绝不能重复加载）
    """

    def __init__(self, vector_store):
        """
        :param vector_store: 已经初始化好的 VectorStore 实例（与问答链路共用同一个）
        """
        self.vector_store = vector_store
        self.logger = logger
        self.data_root = os.path.join(config.PROJECT_ROOT, "rag_qa")

        self._task_queue = queue.Queue()
        self._tasks = {}
        self._lock = threading.Lock()

        self._worker_thread = threading.Thread(target=self._worker, name="kb-index-worker", daemon=True)
        self._worker_thread.start()
        self.logger.info("知识库维护模块初始化完成，后台索引线程已启动")

    def _source_dir(self, source):
        """
        学科名称 -> 知识库目录路径，比如 ai -> rag_qa/ai_data
        与 document_processor 中"目录名去掉 _data 就是学科名"的规则保持一致
        :param source: 学科名称
        :return: 目录完整路径
        """
        return os.path.join(self.data_root, f"{source}_data")

    def _set_task(self, source, file_name, status, chunk_count=0, error=""):
        """
        记录/更新一个文件的任务状态，供前端轮询展示
        :param source: 学科名称
        :param file_name: 文件名
        :param status: 任务状态
        :param chunk_count: 已建索引的块数量
        :param error: 失败原因
        """
        with self._lock:
            self._tasks[f"{source}/{file_name}"] = {
                "source": source,
                "file_name": file_name,
                "status": status,
                "chunk_count": chunk_count,
                "error": error,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }

    def _get_task(self, source, file_name):
        """获取一个文件的任务状态，没有则返回 None"""
        with self._lock:
            return self._tasks.get(f"{source}/{file_name}")

    def _remove_task(self, source, file_name):
        """移除任务状态（文件删除成功后调用，避免状态表无限增长）"""
        with self._lock:
            self._tasks.pop(f"{source}/{file_name}", None)

    def _validate_upload(self, source, file_name, content):
        """
        上传前的四道校验：学科、文件名、后缀、大小
        校验不通过直接抛 ValueError，由接口层转成 400 返回给前端
        :param source: 学科名称
        :param file_name: 文件名
        :param content: 文件二进制内容
        :return: 清洗后的文件名（去掉浏览器可能带上的路径部分）
        """
        if source not in config.VALID_SOURCES:
            raise ValueError(f"不支持的学科：{source}，可选值：{config.VALID_SOURCES}")

        file_name = os.path.basename(str(file_name).replace("\\", "/")).strip()

        if not file_name:
            raise ValueError("文件名不能为空")
        if not FILE_NAME_PATTERN.match(file_name):
            raise ValueError("文件名只能包含中文、字母、数字、下划线、横线、点和空格")
        if len(file_name) > MAX_FILE_NAME_LEN:
            raise ValueError(f"文件名过长（最多 {MAX_FILE_NAME_LEN} 个字符），请重命名后再上传")

        extension = os.path.splitext(file_name)[-1].lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"不支持的文件类型：{extension}，可选值：{list(SUPPORTED_EXTENSIONS)}")

        if not content:
            raise ValueError("文件内容为空")
        if len(content) > MAX_FILE_SIZE_MB * 1024 * 1024:
            raise ValueError(f"文件过大（最多 {MAX_FILE_SIZE_MB} MB）")

        return file_name

    def save_upload(self, source, file_name, content, overwrite=False):
        """
        保存上传的文件并投递索引任务，立即返回（不等待索引完成）

        :param source: 学科名称
        :param file_name: 原始文件名
        :param content: 文件二进制内容
        :param overwrite: 同名文件是否覆盖。False 时同名直接报错，防止误覆盖
        :return: dict，包含落盘结果与任务状态
        """
        file_name = self._validate_upload(source, file_name, content)
        target_path = os.path.join(self._source_dir(source), file_name)

        is_overwrite = os.path.exists(target_path)
        if is_overwrite and not overwrite:
            raise FileExistsError(f"文件 {file_name} 已存在，如需更新请勾选『同名覆盖』")

        os.makedirs(os.path.dirname(target_path), exist_ok=True)

        tmp_path = target_path + ".uploading"
        try:
            with open(tmp_path, "wb") as f:
                f.write(content)
            os.replace(tmp_path, target_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

        self._submit("index", source, file_name)
        self.logger.info(f"文件已落盘并加入索引队列：{source}/{file_name}，是否覆盖：{is_overwrite}")

        return {
            "source": source,
            "file_name": file_name,
            "is_overwrite": is_overwrite,
            "status": STATUS_PENDING,
            "message": "文件已保存，正在后台建立索引，请稍后刷新列表查看状态",
        }

    def delete_file(self, source, file_name):
        """
        删除一个知识库文件（向量 + 磁盘文件）
        同样走后台队列：删除本身很快，但排队时前面可能有正在进行的索引任务，
        统一走队列可以保证"删除"和"索引"不会并发操作 Milvus。
        :param source: 学科名称
        :param file_name: 文件名
        :return: dict，任务状态
        """
        if source not in config.VALID_SOURCES:
            raise ValueError(f"不支持的学科：{source}")
        file_name = os.path.basename(str(file_name).replace("\\", "/")).strip()
        if not file_name or not FILE_NAME_PATTERN.match(file_name):
            raise ValueError("文件名非法")

        self._submit("delete", source, file_name)
        return {
            "source": source,
            "file_name": file_name,
            "status": STATUS_PENDING,
            "message": "已加入删除队列，请稍后刷新列表确认",
        }

    def rebuild_file(self, source, file_name):
        """
        重新为某个已存在的文件建立索引
        场景：文件在磁盘上但向量块数为 0（上次索引失败/进程中途崩溃），页面上点"重建"即可修复
        :param source: 学科名称
        :param file_name: 文件名
        :return: dict，任务状态
        """
        file_path = os.path.join(self._source_dir(source), file_name)
        if not os.path.exists(file_path):
            raise ValueError(f"文件不存在：{source}/{file_name}")
        self._submit("index", source, file_name)
        return {"source": source, "file_name": file_name, "status": STATUS_PENDING}

    def clean_orphan(self, source, file_name):
        """
        只删向量、不删磁盘文件（因为磁盘上本来就没有这个文件）
        场景：文件被手工从目录里删掉了，但向量还在库里，用户仍能检索到已删除的内容
        :param source: 学科名称
        :param file_name: 文件名
        :return: dict，删除掉的块数量
        """
        deleted = self.vector_store.delete_by_file(source, file_name)
        return {"source": source, "file_name": file_name, "deleted_count": deleted}

    def list_files(self):
        """
        返回知识库文件列表与孤儿数据列表

        files 中每一项的 status 含义：
            pending / indexing / deleting / failed -> 来自后台任务状态（正在进行或刚失败）
            ready    -> 已建索引（chunk_count > 0）
            unindexed-> 磁盘上有文件，但向量库里一块都没有（需要点"重建"）
        orphans 中每一项：向量库里有块，但磁盘上已经没有对应文件（需要点"清理"）

        :return: dict，{"sources": [...], "files": [...], "orphans": [...]}
        """
        files = []
        disk_keys = set()
        for source in config.VALID_SOURCES:
            dir_path = self._source_dir(source)
            if not os.path.exists(dir_path):
                continue
            for name in sorted(os.listdir(dir_path)):
                file_path = os.path.join(dir_path, name)
                if not os.path.isfile(file_path):
                    continue
                if os.path.splitext(name)[-1].lower() not in SUPPORTED_EXTENSIONS:
                    continue

                disk_keys.add(f"{source}/{name}")

                try:
                    chunk_count = self.vector_store.count_by_file(source, name)
                except Exception as e:
                    self.logger.error(f"统计文件块数失败：{source}/{name}, error: {e}")
                    chunk_count = -1

                task = self._get_task(source, name)
                if task and task["status"] in (STATUS_PENDING, STATUS_INDEXING, STATUS_DELETING, STATUS_FAILED):
                    status = task["status"]
                    error = task["error"]
                elif chunk_count > 0:
                    status = STATUS_READY
                    error = ""
                else:
                    status = "unindexed"
                    error = ""

                stat = os.stat(file_path)
                files.append({
                    "source": source,
                    "file_name": name,
                    "size_kb": round(stat.st_size / 1024, 1),
                    "updated_at": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "chunk_count": chunk_count,
                    "status": status,
                    "error": error,
                })

        orphans = []
        try:
            for item in self.vector_store.list_indexed_files():
                key = f"{item['source']}/{item['file_name']}"
                if key not in disk_keys:
                    orphans.append(item)
        except Exception as e:
            self.logger.error(f"查询已索引文件列表失败：{e}")

        return {"sources": list(config.VALID_SOURCES), "files": files, "orphans": orphans}

    def _submit(self, action, source, file_name):
        """
        把任务放进队列，并把状态置为 pending
        :param action: 任务类型，index（建索引）或 delete（删除）
        :param source: 学科名称
        :param file_name: 文件名
        """
        self._set_task(source, file_name, STATUS_PENDING)
        self._task_queue.put((action, source, file_name))

    def _worker(self):
        """
        死循环从队列取任务并执行
        为什么必须串行（单线程）？
            Milvus 的 flush / release / load 是集合级操作，
            两个索引任务并发执行时会互相干扰，期间线上检索可能查不到数据。
            串行执行牺牲一点吞吐，换来行为可预测 —— 在教学和中小规模场景下是正确取舍。
        """
        while True:
            action, source, file_name = self._task_queue.get()
            try:
                if action == "index":
                    self._do_index(source, file_name)
                elif action == "delete":
                    self._do_delete(source, file_name)
                else:
                    self.logger.warning(f"未知任务类型：{action}")
            except Exception as e:
                self.logger.error(f"知识库任务执行异常：{action} {source}/{file_name}, error: {e}")
                self._set_task(source, file_name, STATUS_FAILED, error=str(e))
            finally:
                self._task_queue.task_done()

    def _do_index(self, source, file_name):
        """
        解析 -> 分块 -> 向量化 -> 写入 Milvus

        关键设计：写入前先无条件 delete_by_file 清一次该文件的旧向量。
            - 新增文件时：库里本来就没有这个文件的块，删除是空操作（0 块）；
            - 同名覆盖时：正好清掉旧版本，避免"新版本块数变少导致旧块残留"。
          这样新增和覆盖共用一条路径，不需要写 if 分支，也就不会出现"某个分支忘了清理"的 bug。
        """
        file_path = os.path.join(self._source_dir(source), file_name)
        self._set_task(source, file_name, STATUS_INDEXING)
        self.logger.info(f"开始建立索引：{source}/{file_name}")

        try:
            if not os.path.exists(file_path):
                raise ValueError(f"文件不存在：{file_path}")

            self.vector_store.delete_by_file(source, file_name)

            chunks = process_documents(
                file_path,
                config.PARENT_CHUNK_SIZE,
                config.CHILD_CHUNK_SIZE,
                config.CHUNK_OVERLAP,
            )
            if not chunks:
                raise ValueError("文档解析结果为空（可能是扫描版文件且 OCR 未识别到文字）")

            self.vector_store.add_documents(chunks)

            actual_count = self.vector_store.count_by_file(source, file_name)
            if actual_count != len(chunks):
                self.logger.warning(
                    f"块数不一致：期望 {len(chunks)}，实际 {actual_count}（{source}/{file_name}）"
                )

            self._set_task(source, file_name, STATUS_READY, chunk_count=actual_count)
            self.logger.info(f"索引建立完成：{source}/{file_name}，共 {actual_count} 块")

        except Exception as e:
            self.logger.error(f"索引建立失败：{source}/{file_name}, error: {e}")
            try:
                self.vector_store.delete_by_file(source, file_name)
            except Exception as rollback_error:
                self.logger.error(f"索引失败后回滚也失败：{source}/{file_name}, error: {rollback_error}")
            self._set_task(source, file_name, STATUS_FAILED, error=str(e))

    def _do_delete(self, source, file_name):
        """
        先删向量 -> 再删磁盘文件

        顺序原因：
            先删向量，用户立刻检索不到，业务上马上生效；
            磁盘文件后删，万一删除失败还能重试，不会出现"文件没了但向量还在"的孤儿数据。
        """
        self._set_task(source, file_name, STATUS_DELETING)
        self.logger.info(f"开始删除文件：{source}/{file_name}")
        try:
            deleted_count = self.vector_store.delete_by_file(source, file_name)

            file_path = os.path.join(self._source_dir(source), file_name)
            if os.path.exists(file_path):
                os.remove(file_path)

            self._remove_task(source, file_name)
            self.logger.info(f"删除完成：{source}/{file_name}，共删除 {deleted_count} 块")
        except Exception as e:
            self.logger.error(f"删除失败：{source}/{file_name}, error: {e}")
            self._set_task(source, file_name, STATUS_FAILED, error=str(e))


if __name__ == '__main__':
    from rag_qa.core.vector_store import VectorStore

    kb = KBManager(vector_store=VectorStore())

    result = kb.list_files()
    for row in result["files"]:
        print(row)
    print(f"孤儿数据：{result['orphans']}")

    kb._task_queue.join()