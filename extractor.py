import os
import asyncio
import json
import json_repair  #用于修复模型可能输出的不合法JSON
from openai import AsyncClient


#1、初始化客户端
client = AsyncClient(
    api_key= os.getenv("OPENAI_API_KEY"),
    base_url= "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
model = "qwen3.5-plus"

#2、定义我们要提取的目标结构（Schema）
# 我们告诉模型：必须输出这个格式
TARGET_SCHEMA = """
{
    "user_intent": "字符串，用户的真实意图，如‘投诉’，‘咨询’，‘退款’",
    "sentiment": "字符串，只能是 'positive'，'neutral'，'negative'之一",
    "entities": [
      {
        "type": "字符串，实体类型，如‘订单号’，‘产品名’，‘时间’",
        "value": "字符串，实体的具体内容"
      }
    ]
}
"""

#3、定义系统提示词（System Prompt）
SYSTEM_PROMPT = f"""
你是一个专业的数据提取助手。
你的任务是从用户的对话中提取关键信息，并严格按照以下JSON Schema格式输出。
【重要规则】：
1. 只输出纯 JSON 字符串，不要包含 markdown 标记（如 ```json ... ```）。
2. 不要输出任何解释性文字、前言或后语。
3. 如果对话中缺少某些信息，对应字段请填写 null 或空列表，不要编造。
4. 确保输出是合法的 JSON 格式。

目标格式示例：
{TARGET_SCHEMA}
"""

#4、准备测试数据（包含3个边缘案例）
test_cases = [
    #案例1：正常清晰的对话
    {
        "id": "case_1_normal",
        "text": "你好，我上周买的咖啡机坏了，订单号是123456，我想申请退款"
    },
    #案例2：边缘案例-包含特殊字符和混乱的表达
    {
        "id": "case_2_special_chars",
        "text": "气死我了！！！那个<破>手机...才用了 3 天就黑屏@@#￥%……&*（订单：#998877），你们怎么搞的？？？我要曝光你们！！！"
    },
    #案例3：边缘案例 - 逻辑矛盾/信息缺失
    {
        "id": "case_3_ambiguous",
        "text": "那个东西挺好的，但是我又有点不想要了。哦对了，我没下单，就是问问如果下单了能不能退。"
    },
]


# 5. 定义提取函数
async def extract_info(text):
    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"请分析以下对话：\n{text}"}
            ],
            temperature=0,  # 温度设为 0，让输出最稳定、最确定
            response_format={"type": "json_object"}  # 【关键】强制开启 JSON 模式 (部分模型支持)
        )

        raw_content = response.choices[0].message.content

        # 尝试解析 JSON
        try:
            # 先尝试直接加载
            data = json.loads(raw_content)
        except json.JSONDecodeError:
            # 如果失败，使用 json_repair 尝试修复 (处理模型偶尔多加逗号或引号的情况)
            print(f"⚠️ 原始输出不是合法 JSON，正在尝试修复...")
            data = json_repair.repair_json(raw_content, return_objects=True)

        return {"status": "success", "data": data, "raw": raw_content}

    except Exception as e:
        return {"status": "error", "message": str(e)}


# 6. 主执行流程
async def main():
    print(f"🚀 开始运行提取任务，使用模型：{model} ...\n")

    tasks = [extract_info(case["text"]) for case in test_cases]

    results = await asyncio.gather(*tasks)

    for i,result in enumerate(results):
        print(f"--- 测试案例：{test_cases[i]['id']} ---")
        print(f"输入文本：{test_cases[i]['text']}...")

        if result['status'] == 'success':
            print("✅ 提取成功！结果如下：")
            # 漂亮地打印 JSON
            print(json.dumps(result['data'], indent=2, ensure_ascii=False))
        else:
            print(f"❌ 发生错误：{result['message']}")

        print("\n")

if __name__ == "__main__":
    asyncio.run(main())