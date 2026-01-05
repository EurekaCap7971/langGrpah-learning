# 导入langGraph检查点，用于持久化状态
import datetime
from tabnanny import check
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
# 导入状态图和状态
from langgraph.graph import END, StateGraph, MessagesState
# 导入工具节点
from langgraph.prebuilt import ToolNode

from tongyi_model import get_tongyi_model


@tool
def search_weather(location: str):
    """Search weather for a location."""
    return f"Current weather in {location} is 72F"

@tool
def search_time(timeZone: str):
    """根据时区查询当前时间"""
    if timeZone =='东八区':
        return f'当前时间是{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
    return '当前时间不知道'

tools=[search_weather, search_time]

tool_node = ToolNode(tools)

model= get_tongyi_model().bind_tools(tools)

# 定义函数，决定是否继续执行
def should_continue(state: MessagesState):
    message = state['messages']
    last_message = message[-1]
    # 如果LLM调用了工具，则转到tools节点
    if last_message.tool_calls:
        return "tools"
    return END

# 调用模型
def call_model(state: MessagesState):
    messages = state['messages']
    response = model.invoke(messages)
    return {"messages": [response]}

# 初始化一个状态图，定义一个全新的状态图
workflow = StateGraph(MessagesState)
# 开始将节点添加到状态图中
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

# 添加对应入口
workflow.set_entry_point("agent")

# 添加状态边，根据path来判断实际要走哪个节点
workflow.add_conditional_edges(
    "agent",
    should_continue
)

# 添加普通边，直接指定开始和结束节点
workflow.add_edge(
    "tools",
    "agent"
)

# 初始化内存，用于在图运行之中持久化状态
checkpointer = MemorySaver()

# 编译--预检查
app = workflow.compile(checkpointer=checkpointer)

final_state = app.invoke(
    {"messages": [HumanMessage(content="今天上海的天气怎么样")]},
    config={"configurable": {"thread_id": 42}}
)

result = final_state['messages'][-1].content
print(result)

final_state = app.invoke(
    {"messages" : [HumanMessage(content="那深圳呢？")]},
    config = {"configurable": {"thread_id":41}}
)
result = final_state['messages'][-1].content
print(result)

final_state = app.invoke(
    {"messages" : [HumanMessage(content="我在东八区，现在是几点？")]},
    config = {"configurable": {"thread_id":42}}
)
result = final_state['messages'][-1].content
print(result)
