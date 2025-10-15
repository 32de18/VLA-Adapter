import base64
import random
from openai import OpenAI

# set your DASHSCOPE_API_KEY here
DASHSCOPE_API_KEY = "sk-fa43a862f9534ad094b461ce4832dc34"

client = OpenAI(
    api_key=DASHSCOPE_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
#  编码函数： 将本地文件转换为 Base64 编码的字符串
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")
def get_different_prompt(skill_description,object_id,head_image):
    object_id=["_".join(o.split("_")[:-1]) for o in object_id]
    completion = client.chat.completions.create(
    model="qwen3-vl-30b-a3b-instruct",#qwen3-vl-30b-a3b-instruct  qwen3-vl-30b-a3b-thinking
    messages=[
        {"role":"system","content":f"\
            You are a robot that has moveable base and has two arms.\
            your task is to turn on radio.you have to complete the task in the order of the subtask.\
            move to: move to the target object as close as possible.\
            place on: place the object on the target object.\
            pick up from: pick up the object from the target object.\
            press: press the object.\
            your current subtask is {skill_description}.\
            your current subtask object is {object_id}.\
            you need to generate 5 different prompt for the current subtask. \
            generate prompt based on the current image and the current subtask.\
            the prompt should be in the format of 'action:[please fill in]'"},
        {"role":"user","content":[{"type": "text", "text": " \
            your current image is "},{"type": "image_url", "image_url": {"url": f"data:image/jpg;base64,{head_image}"}}]},
    ],
    )
    prompts=completion.choices[0].message.content.split("\n")
    return random.choice(prompts).split(":")[1]

if __name__ == "__main__":
    skill_description="move to"
    object_id=["radio_89"]
    head_image=encode_image("/home/lijiawei/VLA-Adapter/images/1.png")
    print(get_different_prompt(skill_description,object_id,head_image))