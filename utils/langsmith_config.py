"""
LangSmith配置脚本
用于启用LangSmith来监控和调试LangGraph应用
"""

import os
import configparser

def configure_langsmith():
    """配置LangSmith环境变量"""

    # 从环境变量获取 API Key，如果没有则跳过配置
    LANGSMITH_API_KEY = os.environ.get("LANGSMITH_API_KEY")
    if not LANGSMITH_API_KEY:
        print("⚠️ 未找到 LANGSMITH_API_KEY，跳过 LangSmith 配置")
        return

    # 设置环境变量
    os.environ["LANGSMITH_TRACING"] = "true"  # 启用追踪

    # 项目名称 - 可根据需要修改
    project_name = os.environ.get("LANGSMITH_PROJECT", "langgraph-mapreduce-demo")
    os.environ["LANGSMITH_PROJECT"] = project_name

    # 可选：设置项目环境 (development, staging, production)
    if not os.environ.get("LANGSMITH_PROJECT_ENV"):
        os.environ["LANGSMITH_PROJECT_ENV"] = "development"

    # 可选：设置应用名称
    if not os.environ.get("LANGSMITH_APP_NAME"):
        os.environ["LANGSMITH_APP_NAME"] = "langgraph-mapreduce-app"

    # 可选：启用采样控制 (0-1之间，1表示100%采样)
    if not os.environ.get("LANGSMITH_SAMPLE_RATE"):
        os.environ["LANGSMITH_SAMPLE_RATE"] = "1.0"

    print("✅ LangSmith环境变量配置完成!")
    print(f"📁 项目名称: {project_name}")
    print(f"🌍 环境设置: {os.environ['LANGSMITH_PROJECT_ENV']}")
    print(f"📊 采样率: {os.environ['LANGSMITH_SAMPLE_RATE']}")

def update_config_file():
    """更新config.ini文件，添加LangSmith配置"""

    config = configparser.ConfigParser()

    # 读取现有配置
    if os.path.exists('config.ini'):
        config.read('config.ini')

    # 添加或更新LangSmith配置
    if 'LANGSMITH' not in config:
        config.add_section('LANGSMITH')

    # 仅当环境变量存在时才写入配置文件（避免写入空值或默认值）
    api_key = os.environ.get("LANGSMITH_API_KEY", "")
    if api_key:
         config.set('LANGSMITH', 'API_KEY', api_key)
    
    config.set('LANGSMITH', 'PROJECT', 'langgraph-mapreduce-demo')
    config.set('LANGSMITH', 'ENVIRONMENT', 'development')
    config.set('LANGSMITH', 'ENABLED', 'true')

    # 保存配置文件
    with open('config.ini', 'w', encoding='utf-8') as configfile:
        config.write(configfile)

    print("✅ config.ini文件已更新!")

def create_example():
    """创建一个使用LangSmith监控的示例代码"""

    example_code = '''"""
LangSmith监控示例 - 展示如何启用LangSmith追踪
"""

import os
from utils.config_reader import get_config_value
from tongyi_model import get_tongyi_model
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool

# ==============================
# LangSmith 配置
# ==============================
def setup_langsmith():
    """设置LangSmith配置"""
    try:
        # 设置环境变量 - 建议从环境变量获取
        # 在运行前请确保 export LANGSMITH_API_KEY="..."
        api_key = os.environ.get("LANGSMITH_API_KEY")
        if not api_key:
             print("⚠️ 未检测到 LANGSMITH_API_KEY 环境变量，请先设置")
             return
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_PROJECT"] = "langgraph-mapreduce-demo"
        os.environ["LANGSMITH_PROJECT_ENV"] = "development"
        os.environ["LANGSMITH_SAMPLE_RATE"] = "1.0"

        print("🔍 LangSmith已启用 - 项目: langgraph-mapreduce-demo")

    except Exception as e:
        print(f"⚠️ LangSmith配置失败: {e}")

# ==============================
# 工具定义
# ==============================
@tool
def search_weather(location: str):
    """Search weather for a location."""
    return f"Current weather in {location} is 72F"

@tool
def search_time(timeZone: str):
    """根据时区查询当前时间"""
    import datetime
    if timeZone =='东八区':
        return f'当前时间是{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
    return '当前时间不知道'

# ==============================
# 主程序
# ==============================
def main():
    """主函数 - 启用LangSmith监控"""

    # 1. 设置LangSmith
    setup_langsmith()

    try:
        # 2. 初始化模型
        model = get_tongyi_model()

        # 3. 创建Agent - 这个过程会被LangSmith追踪
        agent = create_react_agent(
            model=model,
            tools=[search_weather, search_time],
            prompt="你是一个智能助手，可以根据用户的提问来调用对应的工具"
        )

        # 4. 执行Agent调用 - 这个过程也会被追踪
        print("\\n🤖 测试1: 查询天气")
        response1 = agent.invoke({
            "messages": [{"role": "user", "content": "上海今天天气怎么样"}]}
        )
        print(f"💬 回答: {response1['messages'][-1].content}")

        print("\\n🤖 测试2: 查询时间")
        response2 = agent.invoke({
            "messages": [{"role": "user", "content": "现在几点了？"}]}
        )
        print(f"💬 回答: {response2['messages'][-1].content}")

        print("\\n🤖 测试3: 组合查询")
        response3 = agent.invoke({
            "messages": [{"role": "user", "content": "查询北京天气和当前时间"}]}
        )
        print(f"💬 回答: {response3['messages'][-1].content}")

        print("\\n📊 所有执行过程已记录到LangSmith，请登录LangSmith查看详细追踪信息")

    except Exception as e:
        print(f"❌ 程序执行出错: {e}")

if __name__ == "__main__":
    main()
'''

    # 保存示例代码
    with open('langsmith_example.py', 'w', encoding='utf-8') as f:
        f.write(example_code)

    print("✅ LangSmith示例代码已生成: langsmith_example.py")



def main():
    """主配置函数"""
    print("=" * 60)
    print("🔍 LangSmith 配置向导")
    print("=" * 60)

    # 1. 配置环境变量
    print("\n📝 步骤1: 配置LangSmith环境变量")
    configure_langsmith()

    # 2. 更新配置文件
    print("\n📄 步骤2: 更新配置文件")
    update_config_file()

    # 3. 创建示例代码
    print("\n💻 步骤3: 创建示例代码")
    create_example()

    print("\n" + "=" * 60)
    print("🎉 LangSmith配置完成！")
    print("=" * 60)

    print("\n📋 接下来的步骤:")
    print("1. 运行示例代码测试: python langsmith_example.py")
    print("2. 访问 https://smith.langchain.com 查看追踪数据")
    print("3. 登录后可以查看详细的执行日志、性能指标等")

    print("\n🔧 配置说明:")
    print("• 所有LangGraph执行都会被自动追踪")
    print("• 包含模型调用、工具使用、状态流转等信息")
    print("• 可以用于调试、性能优化和问题排查")

    print("\n📊 监控内容:")
    print("• Agent决策过程")
    print("• 工具调用记录")
    print("• 模型输入输出")
    print("• 执行时间统计")
    print("• 错误信息记录")

if __name__ == "__main__":
    main()