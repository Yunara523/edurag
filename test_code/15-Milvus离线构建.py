from rag_qa.core.document_processor import process_documents
from rag_qa.core.vector_store import VectorStore
from base.config import config

if __name__ == '__main__':
    child_chunk_list = process_documents(r"D:\上课\广州AI_10期\EduRAG项目\04-代码\integrated_qa_system\rag_qa\ai_data",config.PARENT_CHUNK_SIZE,config.CHILD_CHUNK_SIZE,config.CHUNK_OVERLAP)

    vs = VectorStore()
    vs.add_documents(child_chunk_list)