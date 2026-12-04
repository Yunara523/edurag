"""
    nlist和nprobe的区别
        1- nlist
            作用：建表的时候，设置Collection中的数据最多划分成多少个桶/簇
            使用：建表的时候指定
            取值：128、256...1024...4096

        2- nprobe
            作用：查询的时候，返回距离最近的多少个簇
            使用：查询Collection中数据的时候使用
            取值：16、32、64
"""
import json
import random
from pymilvus import MilvusClient, DataType, AnnSearchRequest,WeightedRanker,RRFRanker

def prepare_data():
    client = MilvusClient(uri="http://127.0.0.1:19530")

    schema = client.create_schema(enable_dynamic_field=False)
    schema.add_field(field_name="film_id", datatype=DataType.INT64, is_primary=True, auto_id=False)
    schema.add_field(field_name="film_vector", datatype=DataType.FLOAT_VECTOR, dim=5)
    schema.add_field(field_name="poster_vector", datatype=DataType.FLOAT_VECTOR, dim=5)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="film_vector",
        index_type="IVF_FLAT",
        metric_type="COSINE",
        params={"nlist": 32}
    )
    index_params.add_index(
        field_name="poster_vector",
        index_type="IVF_FLAT",
        metric_type="COSINE",
        params={"nlist": 32}
    )

    if client.has_collection("demo_v3"):
        client.drop_collection("demo_v3")
    client.create_collection(collection_name="demo_v3",schema=schema,index_params=index_params)

    entities = []
    random.seed(7)
    for i in range(1000):
        film_id = i
        film_vector = [random.random() for _ in range(5)]
        poster_vector = [random.random() for _ in range(5)]
        entity = {
            "film_id": film_id,
            "film_vector": film_vector,
            "poster_vector": poster_vector,
        }
        entities.append(entity)

    client.insert(
        collection_name="demo_v3",
        data=entities,
    )
    client.flush(collection_name="demo_v3")
    print(f"插入数据成功，数量为：{len(entities)}")

def complex_search():
    client = MilvusClient(uri="http://127.0.0.1:19530")

    """
        参数解释：
            data：用户查询问题的向量化形式
            anns_field：要查询的字段。会与data计算相似性
            param：查询参数。metric_type：向量相似性度量方式；nprobe：返回最近的多个少簇
            limit：单个查询返回的数据条数
    """
    request_1 = AnnSearchRequest(
        data=[[0.8896863042430693, 0.370613100114602, 0.23779315077113428, 0.38227915951132996, 0.5997064603128835]],
        anns_field="film_vector",
        param={"metric_type":"COSINE","nprobe":16},
        limit=2
    )

    request_2 = AnnSearchRequest(
        data=[[0.02550758562349764, 0.006085637357292062, 0.5325251250159071, 0.7676432650114147, 0.5521074424751443]],
        anns_field="poster_vector",
        param={"metric_type": "COSINE", "nprobe": 16},
        limit=2
    )

    request_list = [request_1, request_2]


    ranker = RRFRanker(k=60)

    """
        参数解释：
            reqs：查询请求列表。类型要求是List
            ranker：重排序策略类的实例对象。推荐使用RRFRanker
            limit: 重排以后最终返回的数据条数
            output_fields: 输出的字段列表
    """
    result = client.hybrid_search(
        collection_name="demo_v3",
        reqs=request_list,
        ranker=ranker,
        limit=2,
        output_fields=["film_id","film_vector","poster_vector"]
    )

    print(json.dumps(result,ensure_ascii=False,indent=4))

if __name__ == '__main__':
    complex_search()