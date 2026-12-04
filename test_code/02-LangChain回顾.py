"""
    配置文件总结：
        可以使用如下的几种方式管理配置文件
        1- config.py代码文件：适合小型项目
        2- .env、config.yml、config.ini：适合中大型项目。配置项单独使用一个文件进行管理，方便调整
            企业中的环境，至少有2套。测试环境test、生产环境prod
"""
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
from pathlib import Path

path = Path(__file__).parent.parent
print(path)

load_dotenv(dotenv_path=path)

def base_demo():
    model = ChatOpenAI(
        base_url=os.environ.get('DASHSCOPE_BASE_URL','https://dashscope.aliyuncs.com/compatible-mode/v1'),
        model=os.environ.get('LLM_MODEL','qwen-plus'),
        openai_api_key=os.environ.get('DASHSCOPE_API_KEY','sk-XXXXXX'),
        max_tokens=1000,
        temperature=0
    )

    result = model.invoke("帮我讲个笑话吧")
    print(result.content)

def parser_comma():
    from langchain_core.output_parsers import CommaSeparatedListOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    model = ChatOpenAI(
        base_url=os.environ.get('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1'),
        model=os.environ.get('LLM_MODEL', 'qwen-plus'),
        openai_api_key=os.environ.get('DASHSCOPE_API_KEY', 'sk-XXXXXX'),
        max_tokens=1000,
        temperature=0
    )

    parser = CommaSeparatedListOutputParser()

    format_instructions = parser.get_format_instructions()
    prompt = ChatPromptTemplate.from_template(
        "用中文列出{topic}的五个最重要特点。\n{format_instructions}"
    )

    chain = prompt | model | parser

    result = chain.invoke({
        "topic": "大模型",
        "format_instructions": format_instructions
    })
    print(result)

def parser_json():
    from langchain_core.output_parsers import JsonOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    model = ChatOpenAI(
        base_url=os.environ.get('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1'),
        model=os.environ.get('LLM_MODEL', 'qwen-plus'),
        openai_api_key=os.environ.get('DASHSCOPE_API_KEY', 'sk-XXXXXX'),
        max_tokens=1000,
        temperature=0
    )

    json_parser = JsonOutputParser()

    json_format_instructions = json_parser.get_format_instructions()
    json_prompt = ChatPromptTemplate.from_template(
        "生成一个包含{person}基本信息的JSON。应包括姓名、职业、年龄和技能列表, 不要包含任何注释或额外说明。\n{format_instructions}"
    )

    json_chain = json_prompt | model | json_parser

    result = json_chain.invoke({
        "person": "雷军",
        "format_instructions": json_format_instructions
    })

    print(result)

def parser_pydantic():
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import PydanticOutputParser
    from pydantic import BaseModel, Field
    from typing import List

    model = ChatOpenAI(
        base_url=os.environ.get('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1'),
        model=os.environ.get('LLM_MODEL', 'qwen-plus'),
        openai_api_key=os.environ.get('DASHSCOPE_API_KEY', 'sk-XXXXXX'),
        max_tokens=1000,
        temperature=0
    )

    class Movie(BaseModel):
        title: str = Field(default='星际穿越',description="电影标题")
        director: str = Field(description="导演姓名")
        year: int = Field(description="上映年份")
        genre: List[str] = Field(description="电影类型")
        rating: float = Field(description="评分（1-10）")

    pydantic_parser = PydanticOutputParser(pydantic_object=Movie)

    format_instructions = pydantic_parser.get_format_instructions()
    pydantic_prompt = ChatPromptTemplate.from_template(
        "生成一部{genre}电影的信息。\n{format_instructions}"
    )

    pydantic_chain = pydantic_prompt | model | pydantic_parser

    movie_data = pydantic_chain.invoke({
        "genre": "科幻",
        "format_instructions": format_instructions
    })
    print(movie_data)

def text_loader():
    from langchain_community.document_loaders import TextLoader

    file_path = Path(__file__).parent.parent / "data/纯文本.txt"
    print(file_path)

    loader = TextLoader(file_path,encoding="utf8")
    docs = loader.load()
    print(f"{type(docs)}-->{docs}")
    print(f"长度：{len(docs)}")
    print(f"{docs[0].page_content}")

if __name__ == '__main__':


    text_loader()