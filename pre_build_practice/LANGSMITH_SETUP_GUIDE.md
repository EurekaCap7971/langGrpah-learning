# LangSmith 配置指南

## 🎯 配置完成状态

✅ **LangSmith已成功配置！**

### 🔑 API Key配置
- **API Key**: `请配置到环境变量 LANGSMITH_API_KEY`
- **项目名称**: `langgraph-mapreduce-demo`
- **环境**: `development`
- **采样率**: 100%

## 📁 生成的文件

### 1. 配置文件
- **`config.ini`**: 已更新，包含LangSmith配置
- **环境变量**: 已设置LangSmith相关环境变量

### 2. 示例代码
- **`langsmith_example.py`**: 完整的LangSmith监控示例

## 🚀 使用方法

### 方法1: 直接运行示例
```bash
export LANGSMITH_API_KEY="您的API_KEY"
python langsmith_example.py
```

### 方法2: 在现有代码中启用LangSmith

在您的Python代码开头添加以下配置：

```python
import os

# 配置LangSmith
# 建议从环境变量读取
api_key = os.environ.get("LANGSMITH_API_KEY")
if api_key:
    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = "langgraph-mapreduce-demo"
    os.environ["LANGSMITH_PROJECT_ENV"] = "development"
    os.environ["LANGSMITH_SAMPLE_RATE"] = "1.0"
```

## 📊 监控内容

LangSmith会自动追踪以下内容：

### Agent执行过程
- ✅ 决策逻辑和推理步骤
- ✅ 工具调用记录
- ✅ 状态流转信息
- ✅ 模型输入/输出

### 性能指标
- ⏱️ 各步骤执行时间
- 📈 模型响应时间
- 🔧 工具调用耗时
- 📊 整体执行效率

### 调试信息
- 🐛 错误日志和异常信息
- 📝 详细的调用链
- 🎯 参数传递记录
- 💭 思考过程

## 🔍 访问LangSmith控制台

1. **访问地址**: https://smith.langchain.com
2. **登录**: 使用您的LangChain账户
3. **查找项目**: `langgraph-mapreduce-demo`
4. **查看数据**: 在`Runs`标签页查看追踪数据

## 📈 监控场景示例

### 场景1: 查询天气
```
🤖 用户输入: "上海今天天气怎么样"
🔍 LangSmith追踪:
  - Agent解析用户意图
  - 工具调用: search_weather("上海")
  - 模型生成回复
  - 返回结果给用户
```

### 场景2: 组合查询
```
🤖 用户输入: "查询北京天气和当前时间"
🔍 LangSmith追踪:
  - 识别多意图查询
  - 并行调用工具:
    - search_weather("北京")
    - search_time("东八区")
  - 聚合结果
  - 生成统一回复
```

## 🔧 高级配置

### 修改项目名称
```python
os.environ["LANGSMITH_PROJECT"] = "your-new-project-name"
```

### 调整采样率
```python
# 50%采样 (减少API调用)
os.environ["LANGSMITH_SAMPLE_RATE"] = "0.5"
```

### 环境设置
```python
# staging环境
os.environ["LANGSMITH_PROJECT_ENV"] = "staging"
# 或生产环境
os.environ["LANGSMITH_PROJECT_ENV"] = "production"
```

## 📋 最佳实践

### 1. 启用条件
```python
def setup_langsmith():
    """仅在开发/调试环境启用LangSmith"""
    import os

    if os.environ.get("ENVIRONMENT") == "development":
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_SAMPLE_RATE"] = "1.0"
    else:
        # 生产环境降低采样率
        os.environ["LANGSMITH_SAMPLE_RATE"] = "0.1"
```

### 2. 错误追踪
```python
try:
    result = agent.invoke(input)
except Exception as e:
    # LangSmith会自动记录错误
    print(f"执行失败: {e}")
    raise
```

### 3. 性能监控
```python
import time

start_time = time.time()
result = agent.invoke(input)
duration = time.time() - start_time
print(f"执行耗时: {duration:.2f}秒")
# LangSmith也会记录这个时间
```

## 🎉 配置完成清单

- [x] LangSmith API Key配置
- [x] 环境变量设置
- [x] 配置文件更新
- [x] 示例代码生成
- [x] 测试运行成功
- [x] 监控内容验证

## 📞 故障排除

### 问题1: 无法追踪数据
**解决方案**: 检查环境变量是否正确设置
```bash
echo $LANGSMITH_API_KEY
echo $LANGSMITH_PROJECT
```

### 问题2: API Key错误
**解决方案**: 确认API Key正确无误
```python
print(os.environ["LANGSMITH_API_KEY"])  # 应该显示您的API Key
```

### 问题3: 项目不存在
**解决方案**: LangSmith会自动创建项目，等待几分钟即可

---

**🎊 恭喜！您的LangGraph应用现在已完全集成LangSmith监控！**