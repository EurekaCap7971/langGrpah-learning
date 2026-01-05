"""
真正的LangGraph Map-Reduce模式示例
演示如何在LangGraph中实现标准的Map-Reduce并行处理模式
"""

import time
import datetime
from typing import List, Dict, Any, Iterator
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph, MessagesState


# 工具定义
@tool
def get_weather(location: str):
    """获取指定地点的天气信息"""
    print(f"🌤️ Map任务: 获取{location}天气")
    time.sleep(1)  # 模拟网络延迟
    weather_data = {
        "location": location,
        "temperature": 25,
        "condition": "晴朗",
        "humidity": 65
    }
    return weather_data

@tool
def get_time(timezone: str):
    """获取指定时区的时间信息"""
    print(f"⏰ Map任务: 获取{timezone}时间")
    time.sleep(1)  # 模拟网络延迟
    time_data = {
        "timezone": timezone,
        "current_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "day_of_week": datetime.datetime.now().strftime("%A")
    }
    return time_data

@tool
def get_stock_price(stock_code: str):
    """获取股票价格信息"""
    print(f"📈 Map任务: 获取{stock_code}股价")
    time.sleep(1)  # 模拟网络延迟
    stock_data = {
        "stock_code": stock_code,
        "price": 128.50,
        "change": 2.3,
        "volume": 1200000
    }
    return stock_data


# Map-Reduce状态定义
class MapReduceState(MessagesState):
    """Map-Reduce处理状态"""
    # Map阶段
    map_tasks: List[Dict[str, Any]]      # 待执行的Map任务列表
    map_results: List[Dict[str, Any]]    # Map阶段的结果

    # Reduce阶段
    reduced_result: Dict[str, Any]       # Reduce阶段聚合结果
    final_summary: str                   # 最终汇总信息


# Map阶段任务分发器
def create_map_tasks(state: MapReduceState) -> MapReduceState:
    """Map阶段: 根据用户输入创建并行任务"""
    user_input = state["messages"][-1].content.lower()

    map_tasks = []

    # 解析用户意图，创建Map任务
    if "天气" in user_input:
        # 从输入中提取地点，默认为北京
        location = "北京"
        for word in user_input.split():
            if word in ["北京", "上海", "广州", "深圳", "杭州"]:
                location = word
                break

        map_tasks.append({
            "id": f"weather_{location}",
            "type": "weather",
            "tool": "get_weather",
            "args": {"location": location},
            "description": f"查询{location}天气"
        })

    if "时间" in user_input or "几点" in user_input:
        # 提取时区，默认为东八区
        timezone = "东八区"
        if "东八区" in user_input:
            timezone = "东八区"
        elif "东京" in user_input:
            timezone = "东京时间"
        elif "纽约" in user_input:
            timezone = "纽约时间"

        map_tasks.append({
            "id": f"time_{timezone}",
            "type": "time",
            "tool": "get_time",
            "args": {"timezone": timezone},
            "description": f"查询{timezone}时间"
        })

    if "股票" in user_input or "股价" in user_input:
        # 提取股票代码，默认为AAPL
        stock_code = "AAPL"
        for word in user_input.split():
            if word.isupper() and len(word) <= 5:
                stock_code = word
                break

        map_tasks.append({
            "id": f"stock_{stock_code}",
            "type": "stock",
            "tool": "get_stock_price",
            "args": {"stock_code": stock_code},
            "description": f"查询{stock_code}股价"
        })

    print(f"🗺️ Map阶段: 创建了 {len(map_tasks)} 个并行任务")
    for task in map_tasks:
        print(f"  - {task['description']}")

    return {"map_tasks": map_tasks}


# Map阶段执行器 - 单个任务处理器
def execute_map_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """执行单个Map任务"""
    print(f"🔧 执行Map任务: {task['description']}")

    start_time = time.time()

    # 根据任务类型执行相应工具
    if task["tool"] == "get_weather":
        result = get_weather(task["args"]["location"])
    elif task["tool"] == "get_time":
        result = get_time(task["args"]["timezone"])
    elif task["tool"] == "get_stock_price":
        result = get_stock_price(task["args"]["stock_code"])
    else:
        result = {"error": f"未知任务类型: {task['tool']}"}

    end_time = time.time()

    # 包装Map结果
    map_result = {
        "task_id": task["id"],
        "task_type": task["type"],
        "task_description": task["description"],
        "data": result,
        "execution_time": end_time - start_time,
        "timestamp": time.time()
    }

    print(f"✅ Map任务完成: {task['description']} (耗时: {map_result['execution_time']:.2f}s)")

    return map_result


# 并行Map执行器 - 使用线程池实现真正的并行执行
def parallel_map_executor(state: MapReduceState) -> MapReduceState:
    """Map阶段: 使用线程池实现真正的并行执行"""
    import concurrent.futures

    map_tasks = state["map_tasks"]

    print(f"🚀 Map阶段: 并行执行 {len(map_tasks)} 个任务")
    start_time = time.time()

    # 使用线程池实现并行执行
    map_results = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(map_tasks)) as executor:
        # 提交所有任务
        future_to_task = {
            executor.submit(execute_map_task, task): task
            for task in map_tasks
        }

        # 收集结果
        for future in concurrent.futures.as_completed(future_to_task):
            task = future_to_task[future]
            try:
                result = future.result()
                map_results.append(result)
                print(f"✅ 任务完成: {task['description']}")
            except Exception as e:
                print(f"❌ 任务失败: {task['description']} - {e}")
                # 创建错误结果
                error_result = {
                    "task_id": task["id"],
                    "task_type": task["type"],
                    "task_description": task["description"],
                    "data": {"error": str(e)},
                    "execution_time": 0,
                    "success": False
                }
                map_results.append(error_result)

    total_time = time.time() - start_time

    print(f"📊 Map阶段完成: 共{len(map_results)}个任务，总耗时{total_time:.2f}s")

    return {
        "map_results": map_results,
        "total_map_time": total_time
    }








# 直接返回Map结果
def return_map_results(state: MapReduceState) -> MapReduceState:
    """直接返回Map结果，直接进入Reduce阶段"""
    map_results = state.get("map_results", [])
    print(f"📊 准备进入Reduce阶段，已收集 {len(map_results)} 个结果")
    return {"map_results": map_results}


# Reduce阶段: 聚合Map结果
def reduce_results(state: MapReduceState) -> MapReduceState:
    """Reduce阶段: 聚合所有Map结果"""
    map_results = state.get("map_results", [])

    print(f"📊 Reduce阶段: 开始聚合 {len(map_results)} 个Map结果")

    # 按类型组织结果
    aggregated_data = {
        "weather": [],
        "time": [],
        "stock": [],
        "other": []
    }

    total_execution_time = 0
    successful_tasks = 0

    for result in map_results:
        task_type = result["task_type"]
        data = result["data"]

        if task_type in aggregated_data:
            aggregated_data[task_type].append(data)
        else:
            aggregated_data["other"].append(data)

        total_execution_time += result["execution_time"]
        if result.get("success", False):
            successful_tasks += 1

    # 生成汇总信息
    summary_parts = []

    if aggregated_data["weather"]:
        for weather in aggregated_data["weather"]:
            summary_parts.append(f"{weather['location']}: {weather['condition']} {weather['temperature']}°C")

    if aggregated_data["time"]:
        for time_info in aggregated_data["time"]:
            summary_parts.append(f"{time_info['timezone']}: {time_info['current_time']}")

    if aggregated_data["stock"]:
        for stock in aggregated_data["stock"]:
            change_symbol = "+" if stock["change"] > 0 else ""
            summary_parts.append(f"{stock['stock_code']}: ¥{stock['price']} ({change_symbol}{stock['change']}%)")

    final_summary = " | ".join(summary_parts)

    reduced_result = {
        "aggregated_data": aggregated_data,
        "summary": final_summary,
        "statistics": {
            "total_tasks": len(map_results),
            "successful_tasks": successful_tasks,
            "total_map_execution_time": total_execution_time,
            "average_task_time": total_execution_time / len(map_results) if map_results else 0
        }
    }

    print(f"✅ Reduce阶段完成")
    print(f"  - 总任务数: {reduced_result['statistics']['total_tasks']}")
    print(f"  - 成功任务数: {reduced_result['statistics']['successful_tasks']}")
    print(f"  - 平均任务时间: {reduced_result['statistics']['average_task_time']:.2f}s")
    print(f"  - 汇总结果: {final_summary}")

    return {
        "reduced_result": reduced_result,
        "final_summary": final_summary
    }


# 生成最终响应
def generate_final_response(state: MapReduceState) -> MapReduceState:
    """生成最终用户响应"""
    final_summary = state.get("final_summary", "")
    reduced_result = state.get("reduced_result", {})

    # 构建详细的响应消息
    if final_summary:
        response = f"📋 查询结果汇总:\n{final_summary}"

        # 添加统计信息
        stats = reduced_result.get("statistics", {})
        if stats.get("successful_tasks", 0) > 0:
            response += f"\n\n📊 处理统计: 共执行{stats.get('total_tasks', 0)}个任务，成功{stats.get('successful_tasks', 0)}个"
    else:
        response = "抱歉，未能获取到相关信息"

    # 添加到消息列表
    messages = state["messages"] + [AIMessage(content=response)]

    return {"messages": messages}


# 判断是否需要Map-Reduce处理
def should_use_mapreduce(state: MapReduceState) -> str:
    """判断是否需要使用Map-Reduce模式"""
    user_input = state["messages"][-1].content.lower()

    # 简单的关键词匹配，判断是否包含多个查询意图
    query_types = 0
    if "天气" in user_input:
        query_types += 1
    if "时间" in user_input or "几点" in user_input:
        query_types += 1
    if "股票" in user_input or "股价" in user_input:
        query_types += 1

    if query_types >= 2:
        print(f"🎯 检测到{query_types}种查询类型，使用Map-Reduce模式")
        return "mapreduce"
    else:
        print("🎯 单一查询类型，使用普通处理模式")
        return "normal"


# 普通处理模式（单任务）
def normal_handler(state: MapReduceState) -> MapReduceState:
    """普通处理模式，处理单一任务"""
    user_input = state["messages"][-1].content

    print("🔧 使用普通模式处理单一任务")

    # 简单回复
    if "天气" in user_input:
        response = "今天天气晴朗，温度适宜"
    elif "时间" in user_input or "几点" in user_input:
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        response = f"当前时间: {current_time}"
    elif "股票" in user_input:
        response = "AAPL股票当前价格: $128.50 (+2.3%)"
    else:
        response = "抱歉，我无法处理这个请求"

    messages = state["messages"] + [AIMessage(content=response)]
    return {"messages": messages}


# 构建Map-Reduce工作流
def build_mapreduce_workflow():
    """构建支持Map-Reduce的工作流"""

    # 创建工作流
    workflow = StateGraph(MapReduceState)

    # 添加节点
    workflow.add_node("create_map_tasks", create_map_tasks)      # 创建Map任务
    workflow.add_node("parallel_map_executor", parallel_map_executor)  # 并行Map执行器
    workflow.add_node("return_map_results", return_map_results)  # 返回Map结果
    workflow.add_node("reduce_results", reduce_results)         # Reduce阶段
    workflow.add_node("generate_final_response", generate_final_response)  # 生成响应
    workflow.add_node("normal_handler", normal_handler)         # 普通处理

    # 设置入口点
    workflow.set_entry_point("create_map_tasks")

    # 添加条件边：判断是否使用Map-Reduce
    workflow.add_conditional_edges(
        "create_map_tasks",
        should_use_mapreduce,
        {
            "mapreduce": "parallel_map_executor",
            "normal": "normal_handler"
        }
    )

    # 普通流程
    workflow.add_edge("normal_handler", END)

    # Map-Reduce流程
    workflow.add_edge("parallel_map_executor", "return_map_results")  # Map执行 → 返回结果
    workflow.add_edge("return_map_results", "reduce_results")        # 返回结果 → Reduce聚合
    workflow.add_edge("reduce_results", "generate_final_response")  # 生成响应
    workflow.add_edge("generate_final_response", END)                # 结束

    return workflow


def main():
    """主函数 - 演示Map-Reduce模式"""
    print("=" * 60)
    print("🗺️ 真正的LangGraph Map-Reduce模式演示")
    print("=" * 60)

    # 构建工作流
    workflow = build_mapreduce_workflow()
    app = workflow.compile(checkpointer=MemorySaver())

    # 测试用例
    test_cases = [
        "今天天气怎么样？",  # 单一查询
        "现在几点了？",     # 单一查询
        "查询北京天气和当前时间",  # 多查询 - Map-Reduce
        "我想知道天气、时间和AAPL股票价格",  # 多查询 - Map-Reduce
    ]

    for i, user_input in enumerate(test_cases, 1):
        print(f"\n🧪 测试 {i}: {user_input}")
        print("-" * 50)

        # 执行工作流
        state = {
            "messages": [HumanMessage(content=user_input)]
        }

        start_time = time.time()
        result = app.invoke(state, config={"configurable": {"thread_id": f"mapreduce_test_{i}"}})
        total_time = time.time() - start_time

        # 显示结果
        final_message = result["messages"][-1]
        print(f"\n💬 最终回答:")
        print(final_message.content)
        print(f"\n⏱️ 总执行时间: {total_time:.2f}秒")

        print("\n" + "=" * 50)


if __name__ == "__main__":
    main()