from rank_bm25 import BM25L
import jieba

class BM25Search:
    def __init__(self, document_list):
        """
            构建得到BM25算法
        """

        self.document_list = document_list

        self.doc_token_list = [jieba.lcut(doc) for doc in document_list]

        self.bm25 = BM25L(self.doc_token_list)

    def search(self, query):
        """
        计算得到BM25分数
        :param query: 用户原始问题
        :return: 元组。(最相关的文档内容, BM25分数)
        """

        query_token_list = jieba.lcut(query)

        score_array = self.bm25.get_scores(query_token_list)

        best_index = score_array.argmax()
        best_score = score_array[best_index]
        best_doc = self.document_list[best_index]

        return best_doc, best_score


if __name__ == '__main__':
    document_list = ['我喜欢编程', '编程很有趣']
    query = '他喜欢编程'

    bm25obj = BM25Search(document_list)
    best_doc, best_score = bm25obj.search(query)
    print(f"最相关的文档内容：{best_doc}，BM25分数：{best_score}")




