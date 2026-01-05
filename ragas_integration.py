"""
RAGAS评估系统与LangGraph的集成
用于评估LangGraph检索增强生成的质量
"""

import asyncio
from typing import List, Dict, Any, Optional
from langgraph_base import agent, tools  # 导入LangGraph相关组件
from ragas_evaluator import RAGASEvaluator, QueryDocument, MetricType
from tongyi_model import TongyiModel  # 导入Tongyi模型
import time


class LangGraphRAGASEvaluator:
    """LangGraph与RAGAS集成的评估器"""

    def __init__(self, use_llm: bool = True):
        """
        初始化LangGraph RAGAS评估器

        Args:
            use_llm: 是否使用LLM进行高级评估
        """
        self.ragas_evaluator = RAGASEvaluator()
        self.tongyi_model = TongyiModel() if use_llm else None
        self.use_llm = use_llm

    async def evaluate_rag_system(self,
                                 queries: List[str],
                                 ground_truths: Optional[List[str]] = None,
                                 evaluation_metrics: List[MetricType] = None) -> Dict[str, Any]:
        """
        评估整个RAG系统的性能

        Args:
            queries: 查询列表
            ground_truths: 真实答案列表（可选）
            evaluation_metrics: 要使用的评估指标

        Returns:
            评估结果字典
        """
        if evaluation_metrics is None:
            evaluation_metrics = [
                MetricType.RELEVANCY,
                MetricType.CONTEXT_PRECISION,
                MetricType.CONTEXT_RECALL,
                MetricType.FAITHFULNESS,
                MetricType.ANSWER_SIMILARITY
            ]

        query_documents = []
        process_times = []

        print(f"开始评估{len(queries)}个查询...")

        # 并发处理查询
        tasks = []
        for i, query in enumerate(queries):
            task = self._process_single_query(
                query,
                ground_truths[i] if ground_truths and i < len(ground_truths) else None,
                i
            )
            tasks.append(task)

        # 等待所有查询处理完成
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理结果
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"查询 {i+1} 处理失败: {str(result)}")
                continue

            query, retrieved_docs, generated_answer, process_time = result
            query_documents.append(QueryDocument(
                query=query,
                retrieved_docs=retrieved_docs,
                ground_truth_docs=[ground_truths[i]] if ground_truths and i < len(ground_truths) else None,
                generated_answer=generated_answer,
                reference_answer=ground_truths[i] if ground_truths and i < len(ground_truths) else None
            ))
            process_times.append(process_time)

        # 执行RAGAS评估
        print("\n执行RAGAS评估...")
        ragas_results = self.ragas_evaluator.evaluate(query_documents, evaluation_metrics)

        # 生成报告
        report = self.ragas_evaluator.generate_report(ragas_results)

        # 添加系统性能指标
        report["performance"] = {
            "total_queries": len(queries),
            "successful_queries": len(query_documents),
            "average_process_time": sum(process_times) / len(process_times) if process_times else 0,
            "total_process_time": sum(process_times),
            "queries_per_second": len(queries) / (sum(process_times) if sum(process_times) > 0 else 1)
        }

        return report

    async def _process_single_query(self,
                                  query: str,
                                  ground_truth: Optional[str] = None,
                                  query_id: int = 0) -> tuple:
        """
        处理单个查询并返回相关信息

        Returns:
            (query, retrieved_docs, generated_answer, process_time)
        """
        start_time = time.time()

        print(f"处理查询 {query_id + 1}/{len(self.queries) if hasattr(self, 'queries') else 'N/A'}: {query[:50]}...")

        try:
            # 使用LangGraph agent处理查询
            result = await agent.ainvoke({
                "messages": [
                    {"role": "user", "content": query}
                ]
            })

            # 提取生成的回答
            generated_answer = ""
            if result and "messages" in result:
                for msg in reversed(result["messages"]):
                    if msg.get("role") == "assistant":
                        generated_answer = msg.get("content", "")
                        break

            # 提取检索到的文档（如果agent支持的话）
            retrieved_docs = []
            if hasattr(agent, 'get_retrieved_docs'):
                retrieved_docs = agent.get_retrieved_docs() or []
            else:
                # 如果agent没有提供检索文档接口，从上下文中提取
                retrieved_docs = self._extract_retrieved_docs_from_context(result)

            process_time = time.time() - start_time

            return query, retrieved_docs, generated_answer, process_time

        except Exception as e:
            print(f"查询处理失败: {str(e)}")
            process_time = time.time() - start_time
            return query, [], "", process_time

    def _extract_retrieved_docs_from_context(self, result: Dict[str, Any]) -> List[str]:
        """从结果中提取检索到的文档"""
        retrieved_docs = []

        # 尝试从消息中提取文档引用
        if result and "messages" in result:
            for msg in result["messages"]:
                if msg.get("role") == "assistant":
                    content = msg.get("content", "")
                    # 假设文档以特定格式引用
                    # 这里需要根据实际的LangGraph实现进行调整
                    docs = self._parse_document_references(content)
                    retrieved_docs.extend(docs)

        return retrieved_docs

    def _parse_document_references(self, content: str) -> List[str]:
        """解析文档引用"""
        # 简单的实现：假设文档包含在特定的标记中
        # 实际实现需要根据LangGraph的具体输出格式调整
        docs = []

        # 示例解析逻辑
        import re
        # 查找可能的文档引用模式
        doc_patterns = [
            r'文档\[([^\]]+)\]',  # 文档[内容]
            r'参考信息：([^\n]+)',  # 参考信息：内容
            r'根据([^""]+)',  # 根据"内容"
        ]

        for pattern in doc_patterns:
            matches = re.findall(pattern, content)
            docs.extend(matches)

        return docs

    def evaluate_tool_usage(self,
                          tool_calls: List[Dict[str, Any]],
                          expected_tools: List[str] = None) -> Dict[str, Any]:
        """
        评估工具使用情况

        Args:
            tool_calls: 工具调用列表
            expected_tools: 期望使用的工具列表

        Returns:
            工具使用评估结果
        """
        results = {
            "total_calls": len(tool_calls),
            "unique_tools": len(set(call.get("name", "") for call in tool_calls)),
            "tool_usage": {},
            "efficiency": {}
        }

        # 统计各工具使用次数
        for call in tool_calls:
            tool_name = call.get("name", "unknown")
            results["tool_usage"][tool_name] = results["tool_usage"].get(tool_name, 0) + 1

        # 评估工具使用效率
        if expected_tools:
            expected_set = set(expected_tools)
            actual_set = set(results["tool_usage"].keys())

            results["efficiency"]["expected_tools"] = expected_set
            results["efficiency"]["actual_tools"] = actual_set
            results["efficiency"]["coverage"] = len(expected_set & actual_set) / len(expected_set)
            results["efficiency"]["unused_tools"] = list(expected_set - actual_set)
            results["efficiency"]["extra_tools"] = list(actual_set - expected_set)

        return results

    def benchmark_performance(self,
                            queries: List[str],
                            iterations: int = 3) -> Dict[str, Any]:
        """
        性能基准测试

        Args:
            queries: 查询列表
            iterations: 测试迭代次数

        Returns:
            性能测试结果
        """
        print(f"开始性能基准测试，迭代次数: {iterations}")

        iteration_results = []

        for iteration in range(iterations):
            print(f"执行第 {iteration + 1}/{iterations} 次迭代...")

            start_time = time.time()
            query_times = []

            for i, query in enumerate(queries):
                query_start = time.time()

                # 执行查询
                try:
                    result = agent.invoke({
                        "messages": [
                            {"role": "user", "content": query}
                        ]
                    })

                    query_time = time.time() - query_start
                    query_times.append(query_time)

                except Exception as e:
                    print(f"查询失败: {str(e)}")
                    query_times.append(0)

            total_time = time.time() - start_time
            avg_query_time = sum(query_times) / len(query_times) if query_times else 0

            iteration_results.append({
                "iteration": iteration + 1,
                "total_time": total_time,
                "average_query_time": avg_query_time,
                "queries_per_second": len(queries) / total_time if total_time > 0 else 0,
                "query_times": query_times
            })

        # 计算统计数据
        all_query_times = [time for result in iteration_results for time in result["query_times"]]

        benchmark_report = {
            "iterations": iterations,
            "total_queries": len(queries) * iterations,
            "average_total_time": sum(r["total_time"] for r in iteration_results) / iterations,
            "average_query_time": sum(all_query_times) / len(all_query_times) if all_query_times else 0,
            "average_qps": sum(r["queries_per_second"] for r in iteration_results) / iterations,
            "min_query_time": min(all_query_times) if all_query_times else 0,
            "max_query_time": max(all_query_times) if all_query_times else 0,
            "std_query_time": (sum((t - sum(all_query_times)/len(all_query_times))**2 for t in all_query_times) / len(all_query_times))**0.5 if all_query_times else 0,
            "iteration_results": iteration_results
        }

        return benchmark_report


async def demo_evaluation():
    """演示RAGAS评估系统"""
    print("=== LangGraph RAGAS 评估演示 ===\n")

    # 创建评估器
    evaluator = LangGraphRAGASEvaluator(use_llm=False)

    # 测试查询
    test_queries = [
        "LangGraph的主要功能是什么？",
        "如何优化RAG系统的检索效果？",
        "向量数据库在AI系统中的作用是什么？",
        "什么是意图分类？",
        "Tongyi Qianwen模型有什么特点？"
    ]

    # 对应的真实答案（可选）
    ground_truths = [
        "LangGraph是一个用于构建多步推理AI应用的框架，主要功能包括状态管理、工作流控制、工具集成等。",
        "优化RAG系统检索效果的方法包括：使用更好的嵌入模型、优化文档预处理、改进检索算法、调整相似度阈值等。",
        "向量数据库用于存储和查询高维向量，支持高效的相似性搜索，是现代AI系统的核心基础设施之一。",
        "意图分类是识别用户查询目的的技术，帮助系统理解用户需求并提供合适的响应。",
        "Tongyi Qianwen是阿里巴巴开发的大语言模型，具有中文理解能力强、知识面广等特点。"
    ]

    # 执行评估
    print("开始系统评估...")
    evaluation_results = await evaluator.evaluate_rag_system(
        queries=test_queries,
        ground_truths=ground_truths
    )

    # 打印结果
    print("\n=== 评估结果 ===")
    print(f"总查询数: {evaluation_results['performance']['total_queries']}")
    print(f"成功查询数: {evaluation_results['performance']['successful_queries']}")
    print(f"平均处理时间: {evaluation_results['performance']['average_process_time']:.2f}秒")
    print(f"吞吐量: {evaluation_results['performance']['queries_per_second']:.2f} 查询/秒")

    print("\n=== 指标详情 ===")
    for metric, stats in evaluation_results["summary"].items():
        print(f"{metric}:")
        print(f"  平均分: {stats['mean_score']:.3f}")
        print(f"  标准差: {stats['std_score']:.3f}")
        print(f"  优秀比例: {stats['good_evaluations']}/{stats['total_evaluations']}")

    print("\n=== 改进建议 ===")
    for recommendation in evaluation_results["recommendations"]:
        print(f"- {recommendation}")

    # 性能基准测试
    print("\n=== 性能基准测试 ===")
    benchmark_results = evaluator.benchmark_performance(test_queries[:3], iterations=2)
    print(f"平均查询时间: {benchmark_results['average_query_time']:.3f}秒")
    print(f"平均吞吐量: {benchmark_results['average_qps']:.2f} 查询/秒")

    return evaluation_results, benchmark_results


if __name__ == "__main__":
    # 运行演示
    asyncio.run(demo_evaluation())