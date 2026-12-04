"""
    如下情况会调用数据预处理的方法
        1- 用户问题分词
        2- 训练BM25的时候

    处理
        1- 全部转小写
        2- jieba分词
"""
import jieba
from base.logger import logger

def preprocess_text(text:str):
    try:
        return jieba.lcut(text.lower())
    except Exception as e:
        logger.error(f"文本预处理失败：{e}，处理的文本是：{text}")

        return []

if __name__ == '__main__':
    result = preprocess_text(None)
    print(result.clear())














