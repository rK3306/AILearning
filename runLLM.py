import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. 核心改变：这里不再填网上的名字，而是直接填你本地模型文件夹的绝对或相对路径
local_model_path = "../QWen-2.5"

print("正在从本地硬盘读取 Tokenizer...")
# 从本地路径加载分词器
tokenizer = AutoTokenizer.from_pretrained(local_model_path, local_files_only=True)

print("正在从本地硬盘将权重加载到内存/显存...")
# 从本地路径加载模型本体，local_files_only=True 强制要求系统绝不尝试联网查找
model = AutoModelForCausalLM.from_pretrained(
    local_model_path,
    dtype=torch.float16,
    device_map="auto",
    local_files_only=True
)

# 开始对话测试
prompt = "告诉我你的模型名称和功能"
messages = [
    # {"role": "system", "content": "你是一个专业的AI算法助手。"},
    {"role": "user", "content": prompt}
]

# 组装 Prompt
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

print("本地计算推理中...\n")
# 执行张量计算（生成回复）
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=512
)

# 剥离输入部分，只保留 AI 新生成的 Token 并解码
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

print(">>> AI 回答：")
print(response)