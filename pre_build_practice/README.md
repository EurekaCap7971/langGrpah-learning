# LangGraph 基础示例

本文档介绍了 `langgraph_base.py` 文件中的 LangGraph 基础实现，这是一个使用通义千问模型和工具调用功能的简单对话代理示例。

## 项目概述

该项目实现了一个基于 LangGraph 的智能对话代理，具备以下功能：
- 天气查询工具
- 时间查询工具
- 状态持久化和记忆功能
- 条件路由和工具调用

## 核心组件

### 1. 工具定义 (Tools)

#### 天气查询工具
```python
@tool
def search_weather(location: str):
    """Search weather for a location."""
    return f"Current weather in {location} is 72F"
```

#### 时间查询工具
```python
@tool
def search_time(timeZone: str):
    """根据时区查询当前时间"""
    if timeZone =='东八区':
        return f'当前时间是{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
    return '当前时间不知道'
```

### 2. 核心函数

#### 条件判断函数 (`should_continue`)
- **功能**: 决定对话流程的下一步
- **逻辑**: 检查最后一条消息是否包含工具调用
- **返回**:
  - `"tools"` - 如果需要调用工具
  - `END` - 如果对话结束

#### 模型调用函数 (`call_model`)
- **功能**: 调用通义千问模型处理消息
- **输入**: 当前对话状态
- **输出**: 模型响应消息

### 3. 状态图构建

#### 节点定义
- `"agent"`: 主要的对话代理节点，负责处理用户输入和生成响应
- `"tools"`: 工具执行节点，处理具体的工具调用

#### 边定义
1. **入口点**: `workflow.set_entry_point("agent")`
2. **条件边**: 从 `"agent"` 节点根据 `should_continue` 函数决定流向
3. **普通边**: 工具执行完毕后返回 `"agent"` 节点

### 4. 状态持久化

使用 `MemorySaver` 作为检查点存储器，支持：
- 对话历史保存
- 线程级别的状态隔离
- 上下文 continuity

## 使用示例

### 示例 1: 天气查询
```python
final_state = app.invoke(
    {"messages": [HumanMessage(content="今天上海的天气怎么样")]},
    config={"configurable": {"thread_id": 42}}
)
```

### 示例 2: 连续对话
```python
final_state = app.invoke(
    {"messages": [HumanMessage(content="那深圳呢？")]},
    config={"configurable": {"thread_id": 42}}  # 相同的 thread_id 保持上下文
)
```

### 示例 3: 时间查询
```python
final_state = app.invoke(
    {"messages": [HumanMessage(content="我在东八区，现在是几点？")]},
    config={"configurable": {"thread_id": 42}}
)
```

## 技术架构

### 依赖项
- `langchain_core`: 核心消息和工具接口
- `langgraph`: 状态图构建和执行框架
- `tongyi_model`: 通义千问模型集成

### 工作流程
1. 用户输入通过 `HumanMessage` 传入
2. Agent 节点处理输入，调用通义千问模型
3. 模型决定是否需要使用工具
4. 如需工具调用，转到 Tools 节点执行
5. 工具结果返回给 Agent 节点继续处理
6. 最终响应返回给用户

### 关键特性
- **状态管理**: 使用 `MessagesState` 管理对话历史
- **工具集成**: 支持多个工具的绑定和调用
- **记忆功能**: 通过 `thread_id` 维护对话上下文
- **条件路由**: 智能决策对话流程

## 运行说明

1. 确保安装所需依赖：
```bash
pip install langchain langgraph
```

2. 配置通义千问模型 API

3. 运行脚本：
```bash
python langgraph_base.py
```

## 扩展建议

1. **添加更多工具**: 可以集成更多外部 API 工具
2. **错误处理**: 增强工具调用的错误处理机制
3. **持久化存储**: 使用数据库替代内存存储
4. **并发处理**: 支持多用户并发对话
5. **日志记录**: 添加详细的执行日志

## 注意事项

- 当前使用模拟数据，实际应用需要连接真实的天气 API
- 时间查询仅支持东八区，可扩展支持更多时区
- 内存存储在程序重启后会丢失，生产环境建议使用持久化存储