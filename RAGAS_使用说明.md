# RAGAS评估系统使用说明

RAGAS（Retrieval Augmented Generation Assessment System）是一个专门用于评估检索增强生成系统质量的框架。本系统提供了多个评估指标，帮助您全面评估RAG系统的性能。

## 主要特性

### 🎯 评估指标

系统提供了5个核心评估指标：

1. **Relevancy（相关性）**：评估检索到的文档与查询的相关性
2. **Context Precision（上下文精确率）**：评估检索到的文档中相关信息占比
3. **Context Recall（上下文召回率）**：评估检索到的文档对真实文档的覆盖率
4. **Faithfulness（忠实度）**：评估生成回答是否忠实于检索到的文档
5. **Answer Similarity（答案相似度）**：评估生成回答与参考回答的相似度

### 🚀 主要功能

- 批量评估：支持批量处理多个查询-文档对
- 并发处理：使用多线程提高评估效率
- 详细报告：生成包含统计信息和改进建议的评估报告
- LangGraph集成：可直接集成到LangGraph项目中
- 灵活配置：可选择需要的评估指标
- 性能基准：提供系统性能基准测试功能

## 快速开始

### 1. 基础使用

```python
from ragas_evaluator import RAGASEvaluator, QueryDocument, MetricType

# 创建评估器
evaluator = RAGASEvaluator()

# 准备数据
query_doc = QueryDocument(
    query="什么是人工智能？",
    retrieved_docs=[
        "人工智能是计算机科学的一个分支...",
        "AI系统可以学习、推理和解决问题..."
    ],
    ground_truth_docs=["人工智能是研究、开发用于模拟人类智能的理论..."],
    generated_answer="人工智能是计算机科学的一个分支，致力于创建能够模拟人类智能的系统...",
    reference_answer="人工智能是研究、开发用于模拟人类智能的理论..."
)

# 执行评估
results = evaluator.evaluate([query_doc],
                           metrics=[MetricType.RELEVANCY, MetricType.CONTEXT_PRECISION])

# 生成报告
report = evaluator.generate_report(results, "evaluation_report.json")
```

### 2. 批量评估

```python
from ragas_evaluator import create_sample_data

# 创建示例数据
sample_data = create_sample_data()

# 执行所有指标评估
results = evaluator.evaluate(sample_data)

# 生成报告
report = evaluator.generate_report(results)
```

### 3. LangGraph集成评估

```python
from ragas_integration import LangGraphRAGASEvaluator

# 创建评估器
evaluator = LangGraphRAGASEvaluator(use_llm=False)

# 准备查询列表
queries = [
    "LangGraph的主要功能是什么？",
    "如何优化RAG系统的检索效果？"
]

# 真实答案（可选）
ground_truths = [
    "LangGraph是一个用于构建多步推理AI应用的框架...",
    "优化RAG系统检索效果的方法包括..."
]

# 执行评估
evaluation_results = await evaluator.evaluate_rag_system(
    queries=queries,
    ground_truths=ground_truths
)
```

## 详细说明

### 数据结构

#### QueryDocument类
```python
@dataclass
class QueryDocument:
    query: str                    # 用户查询
    retrieved_docs: List[str]     # 检索到的文档列表
    ground_truth_docs: List[str] = None  # 真实文档（用于召回率评估）
    generated_answer: str = None  # 生成回答
    reference_answer: str = None   # 参考回答
```

### 评估指标详解

#### 1. Relevancy（相关性）

**评估目标**：检索到的文档是否与查询相关

**计算方法**：
- 关键词重叠度
- 查询关键词在文档中的出现频率
- 语义相似度（如使用嵌入模型）

**得分范围**：0.0 - 1.0，越高表示相关性越好

#### 2. Context Precision（上下文精确率）

**评估目标**：检索到的文档中相关信息占比

**计算方法**：
- 计算每个检索文档的重要性分数
- 考虑文档的独特性和冗余性
- 使用加权平均考虑文档顺序

**得分范围**：0.0 - 1.0，越高表示精确率越好

#### 3. Context Recall（上下文召回率）

**评估目标**：检索到的文档是否包含了所有必要信息

**计算方法**：
- 计算每个真实文档的覆盖率
- 寻找最佳匹配的检索文档
- 计算平均覆盖率

**得分范围**：0.0 - 1.0，越高表示召回率越好

#### 4. Faithfulness（忠实度）

**评估目标**：生成回答是否忠实于检索到的文档

**计算方法**：
- 提取生成回答中的事实声明
- 检查每个声明是否在检索文档中有支持
- 计算有支持的声明比例

**得分范围**：0.0 - 1.0，越高表示忠实度越好

#### 5. Answer Similarity（答案相似度）

**评估目标**：生成回答与参考回答的相似度

**计算方法**：
- 词重叠度
- 语义相似度
- 结构相似度

**得分范围**：0.0 - 1.0，越高表示相似度越好

### 报告解读

生成的评估报告包含以下部分：

```json
{
  "summary": {
    "metric_name": {
      "mean_score": 0.85,      // 平均得分
      "std_score": 0.10,       // 标准差
      "min_score": 0.60,       // 最低分
      "max_score": 1.00,       // 最高分
      "total_evaluations": 10, // 总评估数
      "good_evaluations": 8,   // 优秀评估数
      "poor_evaluations": 2     // 较差评估数
    }
  },
  "recommendations": [
    "检索相关度较低，建议改进检索算法或增加相关文档",
    "上下文精确率不高，建议优化文档排序和过滤机制"
  ]
}
```

## 最佳实践

### 1. 数据准备

- 确保测试数据覆盖各种场景
- 包含边界情况（如空文档、不相关文档）
- 真实答案应具有代表性

### 2. 指标选择

- 基础评估：Relevancy + Context Precision
- 完整评估：所有5个指标
- 定期监控：选择关键指标进行持续监控

### 3. 性能优化

- 使用批量评估提高效率
- 对于大规模数据，分批处理
- 考虑使用嵌入模型提高语义相似度计算精度

### 4. 结果分析

- 关注平均得分和标准差
- 分析优秀和较差案例的特点
- 根据建议持续改进系统

## 高级功能

### 自定义评估指标

```python
class CustomEvaluator(RAGASEvaluator):
    def _calculate_custom_metric(self, query_doc: QueryDocument) -> Tuple[float, Dict[str, Any], str]:
        # 实现自定义评估逻辑
        score = 0.8
        details = {"custom_metric": score}
        explanation = "自定义指标评估结果"
        return score, details, explanation

    def evaluate_with_custom_metric(self, query_documents: List[QueryDocument]) -> List[EvaluationResult]:
        # 添加自定义指标
        self.metrics[CustomMetric] = self._calculate_custom_metric
        return self.evaluate(query_documents)
```

### 与其他系统集成

```python
# 与向量数据库集成
class VectorDBEvaluator:
    def __init__(self, vector_db):
        self.vector_db = vector_db
        self.evaluator = RAGASEvaluator()

    def evaluate_retrieval(self, queries: List[str]) -> List[EvaluationResult]:
        results = []
        for query in queries:
            # 从向量数据库检索
            retrieved_docs = self.vector_db.search(query, top_k=5)

            query_doc = QueryDocument(
                query=query,
                retrieved_docs=retrieved_docs
            )

            result = self.evaluator._calculate_relevancy(query_doc)
            results.append(result)

        return results
```

## 注意事项

1. **数据质量**：评估结果依赖于测试数据的质量
2. **指标权重**：不同指标的重要性可能因应用场景而异
3. **持续监控**：定期进行评估以监控系统性能变化
4. **性能权衡**：高精度评估可能需要更多计算资源

## 故障排除

### 常见问题

1. **相关性得分为0**
   - 检查查询和文档的文本内容
   - 确保使用了适当的文本预处理

2. **评估速度慢**
   - 减少批量大小
   - 考虑使用更简单的相似度计算方法

3. **内存不足**
   - 分批处理大规模数据
   - 清理中间结果

### 调试技巧

```python
# 查看详细的评估过程
for result in results:
    print(f"{result.metric_type.value}: {result.score}")
    print(f"详情: {result.details}")
    print(f"解释: {result.explanation}")
```

## 更新日志

### v1.0.0
- 初始版本发布
- 支持5个核心评估指标
- 集成LangGraph
- 支持批量评估和报告生成

## 贡献

欢迎提交Issue和Pull Request来改进这个项目。

## 许可证

本项目采用MIT许可证。