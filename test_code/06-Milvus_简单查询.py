import json

from pymilvus import MilvusClient

if __name__ == '__main__':
    client = MilvusClient(uri="http://127.0.0.1:19530")

    """
        参数解释：
            collection_name：查询的表名称
            data：查询问题的向量化表示。注意，需要是两层嵌套列表
            limit：返回相似性最高的前n个
            output_fields：返回的字段内容
            search_params：查询的其他参数配置。{"metric_type": "COSINE"}指定相似度的度量方式，如果建表的时候设置了，这里可以不用指定
    """
    result = client.search(
        collection_name="coll_2",
        data=[[0.19886812562848388, 0.06023560599112088, 0.6976963061752597, 0.2614474506242501, 0.838729485096104]],
        limit=3,
        output_fields=["id","vector_f1"],
        search_params={"metric_type": "COSINE"}
    )
    print(f"查询结果1：{result}")

    """
        json.dumps：将Python容器数据类型，转成JSON字符串
        ensure_ascii=False：中文不转成ASCII码表
        indent=4：前面加上4个空格
    """
    print(f"查询结果1：{json.dumps(result,ensure_ascii=False, indent=4)}")


    result = client.search(
        collection_name="coll_2",
        data=[
            [0.19886812562848388, 0.06023560599112088, 0.6976963061752597, 0.2614474506242501, 0.838729485096104],
            [0.3172005263489739, 0.9719044792798428, -0.36981146090600725, -0.4860894583077995, 0.95791889146345]
        ],
        limit=3,
        output_fields=["id", "vector_f1"],
        search_params={"metric_type": "COSINE"}
    )
    print(f"查询结果2：{json.dumps(result, ensure_ascii=False, indent=4)}")


    result = client.search(
        collection_name="coll_2",
        data=[
            [0.19886812562848388, 0.06023560599112088, 0.6976963061752597, 0.2614474506242501, 0.838729485096104]
        ],
        limit=3,
        output_fields=["id", "vector_f1"],
        search_params={"metric_type": "COSINE"},
        partition_names=["my_part_1"]
    )
    print(f"查询结果3：{json.dumps(result, ensure_ascii=False, indent=4)}")

    result = client.search(
        collection_name="coll_2",
        data=[
            [0.19886812562848388, 0.06023560599112088, 0.6976963061752597, 0.2614474506242501, 0.838729485096104]
        ],
        limit=3,
        output_fields=["id", "vector_f1", "color"],
        search_params={"metric_type": "COSINE"},
        filter="color like 'red%'"
    )
    print(f"查询结果-模糊查询：{json.dumps(result, ensure_ascii=False, indent=4)}")

    search_params = {
        "metric_type": "COSINE",
        "params": {
            "radius": 0.7,
            "range_filter": 1,
        }
    }

    result = client.search(
        collection_name="coll_2",
        data=[
            [0.19886812562848388, 0.06023560599112088, 0.6976963061752597, 0.2614474506242501, 0.838729485096104]
        ],
        limit=3,
        output_fields=["id", "vector_f1"],
        search_params=search_params
    )
    print(f"查询结果-范围查询：{json.dumps(result, ensure_ascii=False, indent=4)}")


