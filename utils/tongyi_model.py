import os
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage
from utils.config_reader import get_config_value

def get_tongyi_model():
    """
    初始化并返回一个通义千问模型实例。
    从 config.ini 文件中读取 DASHSCOPE_API_KEY。
    """
    api_key = get_config_value('DASHSCOPE_API_KEY')
    
    if api_key == "YOUR_DASHSCOPE_API_KEY_HERE" or not api_key:
        raise ValueError("请在 config.ini 文件中设置你的 DASHSCOPE_API_KEY。")

    # 将API Key设置为环境变量，供dashscope库使用
    os.environ["DASHSCOPE_API_KEY"] = api_key
    
    # 初始化通义千问模型
    # model_name 可以是 'qwen-turbo', 'qwen-plus', 'qwen-max' 等
    # temperature 用于控制生成文本的随机性，值越大越随机
    model = ChatTongyi(model_name="qwen-turbo", temperature=0.7)
    return model

if __name__ == "__main__":
    # 这是一个示例，展示如何使用通义千问模型
    try:
        tongyi_chat_model = get_tongyi_model()
        
        messages = [
            HumanMessage(
                content="你好，请问你是谁？"
            )
        ]
        
        print("正在调用通义千问模型...")
        response = tongyi_chat_model.invoke(messages)
        print("模型响应：")
        print(response.content)

    except ValueError as e:
        print(f"错误：{e}")
        print("请确保你已从阿里云灵积平台获取API Key，并将其设置在 config.ini 文件中。")
    except Exception as e:
        print(f"发生了一个错误: {e}")