import  asyncio

import os
from openai import OpenAI,AsyncOpenAI
import time

#1. 定义同/异步客户端
#定义同步openai Client
client_sync = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url= "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
#定义异步openai Client
client_async = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url= "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
#定义model
MODEL = "qwen3.5-plus"

#定义测试案例
case_test = [
    {
        "id":"case_1",
        "text":"我有2000的预算，请你给我推荐此价位的手机"
    },
    {
        "id":"case_2",
        "text":"我是一个大学生，钱不多，给我推荐好用的国产手机"
    },
    {
        "id":"case_3",
        "text":"我有&&&5000（（（的预算，请你给我推荐此价位的手机"
    },
    {
        "id":"case_4",
        "text":"我的预算不足1000，可以买手机吗，请你给我推荐此价位的手机"
    },
    {
        "id":"case_5",
        "text":"手机买还是不买呢，换还是不换呢，算了，还是凑合着呢"
    },
]


###################同步调用大模型####################################
def sync_client(user_content):
    completion = client_sync.chat.completions.create(
        model = MODEL,
        messages=[
            {
                "role":"system",
                "content":"你是一经验丰富的数码博主，尤其精通手机方面",
            },
            {
                "role":"user",
                "content":user_content,
            }
        ],
        temperature=0
    )
    return completion.model_dump_json()

def get_sync_client():
    start_time = time.time()
    for case in case_test:
        return_json = sync_client(case["text"])
        print(f"这是案例{case['id']}请求返回的内容：{return_json}")
    end_time = time.time()
    print(f"同步版本调用五次大模型接口，总耗时：{end_time-start_time}秒")
#########################################################################

##################异步调取大模型接口#########################################

async def async_client(user_content):
    completion = await client_async.chat.completions.create(
        model = MODEL,
        messages=[{
            "role":"system",
            "content":"你是一经验丰富的数码博主，尤其精通手机方面",
        },{
            "role":"user",
            "content":user_content
        }],
        temperature=0
    )
    return completion.model_dump_json()

async def get_async_client():
    start_time = time.time()
    tasks = [async_client(case["text"]) for case in case_test]
    results = await asyncio.gather(*tasks)
    for i,result in enumerate(results):
        case_id = case_test[i]["id"]
        print(f"这是案例{case_id}请求返回的内容：{result[:100]}...")
    end_time = time.time()
    print(f"异步版本调用五次大模型接口，总耗时：{end_time-start_time}秒")

if __name__ == "__main__":
    #get_sync_client()
    asyncio.run(get_async_client())



