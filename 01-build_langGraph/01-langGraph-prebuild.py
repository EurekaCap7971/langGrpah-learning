import asyncio
import datetime
from operator import add
import os
import sys
from typing import Annotated, List, Literal, Tuple, TypedDict, Union
import warnings

from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

# Add the parent directory to the path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.model_utils import build_graph_png, setup_langsmith
from utils.tongyi_model import get_tongyi_model

# 禁用 create_react_agent 的弃用警告
warnings.filterwarnings("ignore", category=DeprecationWarning)


setup_langsmith()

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

# 初始化通义千问模型
model = get_tongyi_model()


# 使用 create_react_agent 创建执行器
agnet_executor = create_react_agent(model, tools=[search_weather, search_time])


class PlanExecute(TypedDict):
    input: str
    plan: List[str]
    past_steps: Annotated[List[Tuple], add]
    response: str

class Plan(BaseModel):
    """
    未来要执行的计划
    """
    steps: List[str] = Field(description="要执行的计划步骤,应该按顺序排列")


planner_prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
        """
        对于给定的目标，提出一个简单的逐步计划。这个计划应该包含独立的任务。
        如果正确执行，将得出正确的答案。不要添加任何多余的步骤。最后一步的结果应该是最终答案。
        确保每一步都有所有必要的信息 - 不要跳过步骤。
        """),
        ("user", "{message}")
    ]
)

planner = planner_prompt | model.with_structured_output(Plan)

class Response(BaseModel):
    """
    最终的响应
    """
    response: str

# 定义一个行为模型类，用于描述要执行的行为。继承自BaseModel
# 类中有一个属性action，类型为Union[Response, Plan]
# action 属性的描述为： 要执行的行为。如果要回应，就是Response，要进一步调用工具，就是Plan
class Act(BaseModel):
    action: Union[Response, Plan] = Field(
        description="要执行的行为。如果要回应，就是Response，要进一步调用工具，就是Plan"
    )

replanner_prompt = ChatPromptTemplate.from_template(
    """
    对于给定的目标，提出一个简单的逐步计划。这个计划应该包含独立的任务，如果正确执行将得出正确的答案。
    不要添加任何多余的步骤。
    最后一步应该为最终答案。确保每一步都有所有的信息，不要跳过任何步骤。

    你的目标是：{input}

    你的原计划是：{plan}

    你目前已经完成的步骤是：{past_steps}

    相应地更新你的计划。
    如果不需要更多步骤且可以返回给用户，那么就这么回答。如果需要，填写计划。只添加仍然需要完成的步骤，不要返回已完成的步骤。
    """
)

replanner = replanner_prompt | model.with_structured_output(Act)

async def main():
    async def plan_step(state: PlanExecute):
        plan = await planner.ainvoke({"message": [("user", state["input"])]})
        return {"plan": plan.steps}

    async def execute_step(state: PlanExecute):
        plan = state["plan"]
        plan_str = "\n".join(f"{i + 1}. {step}" for i, step in enumerate(plan))
        task = plan[0]
        task_formatted = f"""
        对于以下计划: {plan_str}
        你的任务是执行第{1}步，{task}.
        """
        # 使用agentExecutor
        agent_response = await agnet_executor.ainvoke({"messages": [("user", task_formatted)]})

        return {
            "past_steps": state["past_steps"] + [(task, agent_response["messages"][-1].content)]
        }

    async def replan_step(state: PlanExecute):
        output = await replanner.ainvoke(state)
        if isinstance(output.action, Response):
            return {"response": output.action.response}
        return {"plan": output.action.steps}

    def should_end(state: PlanExecute) -> Literal["agent", "__end__"]:
        if "response" in state and state["response"]:
            return "__end__"
        else:
            return "agent"

    def human_input(state: PlanExecute):
        result = interrupt(
            "请你给出一句话，大模型会将其进行总结分析"
        )

        return {"llm_generated_summary": result}

    
    workflow = StateGraph(PlanExecute)

    workflow.add_node("planner", plan_step)
    workflow.add_node("agent", execute_step)
    workflow.add_node("replan", replan_step)
    workflow.add_node("human_input", human_input)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "agent")
    workflow.add_edge("agent", "replan")
    workflow.add_edge("replan", "human_input")

    workflow.add_conditional_edges("replan", should_end)
    
    app = workflow.compile()

    build_graph_png(app)

    config = {"recursion_limit": 50}

    inputs = {"input": "北京现在天气怎么样，深圳现在几点？"}

    async for event in app.astream(inputs, config=config):
        for k, v in event.items():
            if k != "__end__":
                print(v)

asyncio.run(main())
    
    
