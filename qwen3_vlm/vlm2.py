import base64
from PIL import Image
from openai import OpenAI
import numpy as np
from io import BytesIO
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

def encode_np_image(image):
    #image是numpy,image转换为base64
    # 确保图像是uint8类型
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
    
    pil_image = Image.fromarray(image)
    buffered = BytesIO()
    pil_image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

# 将xxxx/eagle.png替换为你本地图像的绝对路径
# iamge1 = encode_image("/home/lijiawei/VLA-Adapter/images/1.png")
# iamge2 = encode_image("/home/lijiawei/VLA-Adapter/images/2.png")
# iamge3 = encode_image("/home/lijiawei/VLA-Adapter/images/3.png")
# iamge4 = encode_image("/home/lijiawei/VLA-Adapter/images/4.png")
iamge5 = encode_image("/home/lijiawei/VLA-Adapter/images/5.png")
iamge6 = encode_image("/home/lijiawei/VLA-Adapter/images/6.png")
iamge7 = encode_image("/home/lijiawei/VLA-Adapter/images/7.png")
def get_instruction(images,history):

    base64_image = [encode_np_image(image) for image in images]
    if len(base64_image)<4:
        base64_image = base64_image + [base64_image[-1]]*(4-len(base64_image))
    else:
        base64_image = base64_image[len(base64_image)-4:]
    messages=[
            {"role":"system","content":"\
                You are a robot that has moveable base and has two arms.\
                your task is to turn on radio.\
                your action's choices are [move to, place on, pick up from, press].\
                move to: move to the target object as close as possible.\
                place on: place the object on the target object.\
                pick up from: pick up the object from the target object.\
                press: press the object.\
                Before your next action is choosed,check if current image closes to the complete signal.\
                if you have closed to the complete signal,then notify your next action. \
                if you have not closed to the complete signal,then repeat your previous action."},
            {"role":"user","content":[{"type": "text", "text": " \
                `move to` complete signal is shown as"},{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{iamge5}"}}]},
            {"role":"user","content":[{"type": "text", "text": " \
                `pick up from` complete signal is shown as"},{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{iamge6}"}}]},
            {"role":"user","content":[{"type": "text", "text": " \
                `press` complete signal is shown as"},{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{iamge7}"}}]},
        # {"role": "user", 
        # "content": [
        #     {"type": "image_url",
        #       "image_url": {"url": f"data:image/png;base64,{iamge1}"},},
        #     {"type": "text", "text": "base on the current image,you need to notify your next action you need to take .eg:action:[please fill in]"},
        # ]},
        # {
        #     "role":"assistant",
        #     "content":"action: move to the table"
        # },
        
        ]
    query={
                "role": "user",
                "content": [
                    {"type": "video",
                    "video":[f"data:image/png;base64,{base64_image[0]}",f"data:image/png;base64,{base64_image[1]}",f"data:image/png;base64,{base64_image[2]}",f"data:image/png;base64,{base64_image[3]}"]},
                    #"total_pixels": 16384*32*32, "min_pixels": 256*32*32
                    {"type": "text", "text": "base on the video,you need to notify your next action you need to take .eg:action:[please fill in]"},
                ]
        }
    completion = client.chat.completions.create(
        model="qwen3-vl-30b-a3b-instruct",#qwen3-vl-30b-a3b-instruct  qwen3-vl-30b-a3b-thinking
        messages=messages+history+[query]
    )
    instruction=completion.choices[0].message.content
    temp_chat=[query,{
        "role":"assistant",
        "content":instruction
    }]
    print(instruction)
    return instruction.split(":")[1].strip(),temp_chat

if __name__ == "__main__":
    images = [np.random.randint(0, 255, (32, 32, 3)) for _ in range(4)]
    history = []
    instruction = get_instruction(images,history)
    print(instruction)