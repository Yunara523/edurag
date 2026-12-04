"""
    该文件负责两大功能
        1- 加载：各种格式文档的加载
        2- 切分：将文件切分为父块；父块切分为子块
"""

"""
RAG系统的文档处理模块，实现功能：
1.定义文档加载器，根据不同的后缀名指定不同的文档加载器
2.文档加载：从指定文件夹加载多种类型文件并添加元数据
    1.遍历目录下的文件
    2.过滤文件类型，并加载文件
        2.1 根据文件类型来构造文档加载器。如果是 txt, csv,需要指定编码为 utf-8
        2.2 加载文件 并转为 Document
    3.给每个文档添加元数据：学科、路径、时间戳
3.文档分割：处理文档并进行两层切分，返回子块结果
    1.获取所有的Document
    2.初始化文档分割器
        2.1 对于markdown格式，使用MarkdownTextSplitter
        2.2 对于其他格式，使用自定义的 ChineseRecursiveTextSplitter
    3.把文件分割成多个子块
        3.1 把一个文档分割为多个父块chunk
        3.2 把每一个父块chunk 分割成多个子块sub_chunk
        3.3 给每个子块添加元数据，包括 parent_id, id, parent_content
"""

import os
from datetime import datetime

from langchain_core.documents import Document

from base.config import config
from base.logger import logger

from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders.markdown import UnstructuredMarkdownLoader
from langchain_text_splitters import MarkdownTextSplitter

from rag_qa.edu_text_spliter.edu_chinese_recursive_text_splitter import ChineseRecursiveTextSplitter
from rag_qa.edu_document_loaders.edu_pdfloader import OCRPDFLoader
from rag_qa.edu_document_loaders.edu_docloader import OCRDOCLoader
from rag_qa.edu_document_loaders.edu_pptloader import OCRPPTLoader
from rag_qa.edu_document_loaders.edu_imgloader import OCRIMGLoader

document_loaders = {
    ".txt": TextLoader,
    ".pdf": OCRPDFLoader,
    ".docx": OCRDOCLoader,
    ".ppt": OCRPPTLoader,
    ".pptx": OCRPPTLoader,
    ".jpg": OCRIMGLoader,
    ".png": OCRIMGLoader,
    ".md": UnstructuredMarkdownLoader
}

def load_documents_from_directory(directory_path):
    documents = []

    supported_extensions = document_loaders.keys()

    if os.path.isfile(directory_path):
        source = os.path.dirname(directory_path).replace("_data", "")
        documents.extend(handle_file_or_directory(directory_path, source, supported_extensions))
    else:
        source = os.path.basename(directory_path).replace("_data", "")

        for root, _, files in os.walk(directory_path):

            for file in files:
                documents.extend(handle_file_or_directory(os.path.join(root, file), source, supported_extensions))

    return documents


def handle_file_or_directory(file_path, source, supported_extensions):
    file_extension = os.path.splitext(file_path)[1].lower()
    if file_extension in supported_extensions:

        try:

            loader_class = document_loaders[file_extension]

            if file_extension == ".txt":
                loader = loader_class(file_path, encoding="utf-8")
            else:
                loader = loader_class(file_path)

            loaded_docs = loader.load()

            for doc in loaded_docs:
                doc.metadata["source"] = source
                doc.metadata["file_path"] = file_path
                doc.metadata["timestamp"] = datetime.now().isoformat()

            logger.info(f"成功加载文件: {file_path}")

            return loaded_docs

        except Exception as e:
            logger.error(f"加载文件 {file_path} 失败: {str(e)}")
            return []

    else:
        logger.warning(f"不支持的文件类型: {file_path}")
        return []


def _create_text_splitters(parent_chunk_size, child_chunk_size, chunk_overlap):
    """
    创建文档切分器
    :param parent_chunk_size: 父块的大小
    :param child_chunk_size: 子块的大小
    :param chunk_overlap: 块和块之间重合的字符个数
    :return: 切分器
    """

    md_parent_spliter = MarkdownTextSplitter(chunk_size=parent_chunk_size,chunk_overlap=chunk_overlap)
    md_child_spliter = MarkdownTextSplitter(chunk_size=child_chunk_size,chunk_overlap=chunk_overlap)

    common_parent_spliter = ChineseRecursiveTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap)
    common_child_spliter = ChineseRecursiveTextSplitter(chunk_size=child_chunk_size, chunk_overlap=chunk_overlap)

    return md_parent_spliter,md_child_spliter, common_parent_spliter,common_child_spliter

def _select_document_splitters(document_obj:Document,md_parent_spliter,md_child_spliter, common_parent_spliter,common_child_spliter):
    """
    根据文档后缀获得对应的文档切分器
    :param document_obj: 为了得到文档后缀
    :return: md或者common的切分器
    """

    file_info = os.path.splitext(document_obj.metadata["file_path"])
    file_extension = file_info[-1].lower()

    if file_extension==".md":
        return md_parent_spliter,md_child_spliter

    return common_parent_spliter,common_child_spliter

def _split_document_into_child_chunks(doc_id,doc_obj,parent_spliter, child_spliter):
    tmp_child_chunk_list = []

    parent_chunks = parent_spliter.split_documents([doc_obj])

    for parent_chunk_id,parent_chunk in enumerate(parent_chunks):
        meta_parent_id = f"doc_{doc_id}_parent_{parent_chunk_id}"

        parent_chunk.metadata["parent_id"] = meta_parent_id
        parent_chunk.metadata["parent_content"] = parent_chunk.page_content

        child_chunks = child_spliter.split_documents([parent_chunk])

        for child_chunk_id,child_chunk in enumerate(child_chunks):
            meta_child_id = f"{meta_parent_id}_child_{child_chunk_id}"

            child_chunk.metadata["parent_id"] = meta_parent_id
            child_chunk.metadata["child_id"] = meta_child_id

            tmp_child_chunk_list.append(child_chunk)

    return tmp_child_chunk_list

def process_documents(directory_path, parent_chunk_size, child_chunk_size, chunk_overlap):
    document_list = load_documents_from_directory(directory_path)

    md_parent_spliter,md_child_spliter, common_parent_spliter,common_child_spliter = _create_text_splitters(parent_chunk_size, child_chunk_size, chunk_overlap)

    child_chunk_list = []

    for doc_id,doc_obj in enumerate(document_list):
        parent_spliter, child_spliter = _select_document_splitters(
            doc_obj, md_parent_spliter, md_child_spliter, common_parent_spliter, common_child_spliter)

        child_chunks = _split_document_into_child_chunks(doc_id,doc_obj,parent_spliter, child_spliter)
        child_chunk_list.extend(child_chunks)

    return child_chunk_list

if __name__ == '__main__':

    child_chunk_list = process_documents(r"D:\上课\广州AI_10期\EduRAG项目\04-代码\integrated_qa_system\rag_qa\ai_data\人工智能面试宝典_V6.6.pdf",config.PARENT_CHUNK_SIZE,config.CHILD_CHUNK_SIZE,config.CHUNK_OVERLAP)
    print(len(child_chunk_list))
    print(child_chunk_list)