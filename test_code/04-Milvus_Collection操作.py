from pymilvus import MilvusClient
from pymilvus import DataType

if __name__ == '__main__':
    client = MilvusClient(uri="http://127.0.0.1:19530")

    schema = client.create_schema(
        auto_id=False,
        enable_dynamic_field=True
    )

    """
        参数解释：
            field_name：字段名称。自定义
            datatype：数据类型
            is_primary：是否是主键。一个Collection最多一个主键
            dim：向量维度。如果是类型是向量，必须给该参数
            max_length：字符串类型的长度上限
    """
    schema.add_field(field_name="id",datatype=DataType.INT64,is_primary=True)
    schema.add_field(field_name="vector_f1",datatype=DataType.FLOAT_VECTOR,dim=5)
    schema.add_field(field_name="scalar_f1",datatype=DataType.VARCHAR,max_length=10)

    coll_list = client.list_collections()
    print(f"创建前的Collection：{coll_list}")

    if "coll_1" in coll_list:
        client.drop_collection("coll_1")
    client.create_collection(collection_name="coll_1",schema=schema)

    coll_list = client.list_collections()
    print(f"创建后的Collection：{coll_list}")



    index_obj = client.prepare_index_params()
    index_obj.add_index(
        field_name="vector_f1",
        index_type="IVF_FLAT",
        index_name="vector_f1_index",
        metric_type="COSINE",
        nlist=2
    )
    client.create_index(collection_name="coll_1",index_params=index_obj)



    index_obj = client.prepare_index_params()
    index_obj.add_index(
        field_name="scalar_f1",
        index_type='AUTOINDEX',
        index_name="scalar_f1_index",
    )
    client.create_index(collection_name="coll_1", index_params=index_obj)


    print("集合中索引的列表信息：",client.list_indexes(collection_name="coll_1"))
    print("索引详情：",client.describe_index(collection_name="coll_1", index_name="vector_f1_index"))

    print("加载前的状态：",client.get_load_state(collection_name="coll_1"))
    client.load_collection(collection_name="coll_1")
    print("加载后的状态：",client.get_load_state(collection_name="coll_1"))

    print("释放前的状态：", client.get_load_state(collection_name="coll_1"))
    client.release_collection(collection_name="coll_1")
    print("释放后的状态：", client.get_load_state(collection_name="coll_1"))

    client.drop_index(collection_name="coll_1",index_name="vector_f1_index")
    print("集合中索引的列表信息：", client.list_indexes(collection_name="coll_1"))



