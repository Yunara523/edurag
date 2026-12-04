from openai import OpenAI
from base.config import config

client = OpenAI(
    api_key=config.DASHSCOPE_API_KEY,
    base_url=config.DASHSCOPE_BASE_URL
)

completion = client.chat.completions.create(
    model=config.LLM_MODEL,
    messages=[
        {"role": "user", "content": "广州有什么好吃的"},
    ],
    stream=True
)

for chunk in completion:
    print(chunk)

