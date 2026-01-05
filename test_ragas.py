"""
RAGAS评估系统的测试用例
"""

import unittest
import sys
import os

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ragas_evaluator import RAGASEvaluator, QueryDocument, MetricType
import json
from pathlib import Path


class TestRAGASEvaluator(unittest.TestCase):
    """RAGAS评估器测试类"""

    def setUp(self):
        """测试前准备"""
        self.evaluator = RAGASEvaluator()
        self.sample_data = self._create_test_data()

    def _create_test_data(self) -> list:
        """创建测试数据"""
        return [
            QueryDocument(
                query="什么是人工智能？",
                retrieved_docs=[
                    "人工智能是计算机科学的一个分支，旨在创建能够执行通常需要人类智能的任务的系统。",
                    "AI系统可以学习、推理、感知和解决问题。",
                    "现代AI包括机器学习、深度学习等技术。"
                ],
                ground_truth_docs=["人工智能是研究、开发用于模拟、延伸和扩展人的智能的理论、方法、技术及应用系统的一门新的技术科学。"],
                generated_answer="人工智能是计算机科学的一个分支，致力于创建能够模拟人类智能的系统，包括学习、推理和解决问题的能力。",
                reference_answer="人工智能是研究、开发用于模拟、延伸和扩展人的智能的理论、方法、技术及应用系统的一门新的技术科学。"
            ),
            QueryDocument(
                query="Python语言有什么特点？",
                retrieved_docs=[
                    "Python是一种高级编程语言，以其简洁的语法而闻名。",
                    "它支持多种编程范式，包括面向对象、命令式和函数式编程。",
                    "Python拥有丰富的标准库和第三方库生态系统。"
                ],
                ground_truth_docs=["Python是一种解释型、高级和通用的编程语言。Python的设计哲学强调代码的可读性和简洁的语法。"],
                generated_answer="Python是一种高级编程语言，语法简洁，支持多种编程范式，拥有丰富的库生态系统。",
                reference_answer="Python是一种解释型、高级和通用的编程语言。Python的设计哲学强调代码的可读性和简洁的语法。"
            )
        ]

    def test_relevancy_evaluation(self):
        """测试相关性评估"""
        print("\n=== 测试相关性评估 ===")

        for i, query_doc in enumerate(self.sample_data):
            print(f"\n测试案例 {i+1}: {query_doc.query}")

            score, details, explanation = self.evaluator._calculate_relevancy(query_doc)

            print(f"相关性得分: {score:.3f}")
            print(f"解释: {explanation}")

            # 检查结果合理性
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            self.assertIsInstance(details, dict)
            self.assertIsInstance(explanation, str)

            # 打印详细信息
            for doc_key, doc_detail in details.items():
                print(f"  {doc_key}: {doc_detail}")

    def test_context_precision(self):
        """测试上下文精确率评估"""
        print("\n=== 测试上下文精确率评估 ===")

        for i, query_doc in enumerate(self.sample_data):
            print(f"\n测试案例 {i+1}: {query_doc.query}")

            score, details, explanation = self.evaluator._calculate_context_precision(query_doc)

            print(f"上下文精确率: {score:.3f}")
            print(f"解释: {explanation}")

            # 检查结果合理性
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            self.assertIsInstance(details, dict)
            self.assertIsInstance(explanation, str)

    def test_context_recall(self):
        """测试上下文召回率评估"""
        print("\n=== 测试上下文召回率评估 ===")

        # 只包含有ground truth的测试案例
        test_cases = [doc for doc in self.sample_data if doc.ground_truth_docs]

        for i, query_doc in enumerate(test_cases):
            print(f"\n测试案例 {i+1}: {query_doc.query}")

            score, details, explanation = self.evaluator._calculate_context_recall(query_doc)

            print(f"上下文召回率: {score:.3f}")
            print(f"解释: {explanation}")

            # 检查结果合理性
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            self.assertIsInstance(details, dict)
            self.assertIsInstance(explanation, str)

    def test_faithfulness(self):
        """测试忠实度评估"""
        print("\n=== 测试忠实度评估 ===")

        for i, query_doc in enumerate(self.sample_data):
            print(f"\n测试案例 {i+1}: {query_doc.query}")

            score, details, explanation = self.evaluator._calculate_faithfulness(query_doc)

            print(f"忠实度: {score:.3f}")
            print(f"解释: {explanation}")

            # 检查结果合理性
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            self.assertIsInstance(details, dict)
            self.assertIsInstance(explanation, str)

    def test_answer_similarity(self):
        """测试答案相似度评估"""
        print("\n=== 测试答案相似度评估 ===")

        for i, query_doc in enumerate(self.sample_data):
            print(f"\n测试案例 {i+1}: {query_doc.query}")

            score, details, explanation = self.evaluator._calculate_answer_similarity(query_doc)

            print(f"答案相似度: {score:.3f}")
            print(f"解释: {explanation}")

            # 检查结果合理性
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            self.assertIsInstance(details, dict)
            self.assertIsInstance(explanation, str)

    def test_evaluate_all_metrics(self):
        """测试所有指标的联合评估"""
        print("\n=== 测试所有指标联合评估 ===")

        results = self.evaluator.evaluate(
            self.sample_data,
            metrics=[MetricType.RELEVANCY, MetricType.CONTEXT_PRECISION, MetricType.CONTEXT_RECALL, MetricType.FAITHFULNESS, MetricType.ANSWER_SIMILARITY]
        )

        print(f"\n总共评估了 {len(results)} 个结果")

        # 按指标分组显示结果
        metric_results = {}
        for result in results:
            metric = result.metric_type.value
            if metric not in metric_results:
                metric_results[metric] = []
            metric_results[metric].append(result)

        for metric, metric_res_list in metric_results.items():
            print(f"\n{metric} 指标:")
            scores = [res.score for res in metric_res_list]
            print(f"  平均分: {sum(scores)/len(scores):.3f}")
            print(f"  得分范围: {min(scores):.3f} - {max(scores):.3f}")

            for res in metric_res_list:
                print(f"    案例: {res.score:.3f} - {res.explanation}")

    def test_report_generation(self):
        """测试报告生成"""
        print("\n=== 测试报告生成 ===")

        # 执行评估
        results = self.evaluator.evaluate(self.sample_data)

        # 生成报告
        report = self.evaluator.generate_report(results, "test_report.json")

        # 验证报告结构
        self.assertIn("summary", report)
        self.assertIn("metric_details", report)
        self.assertIn("recommendations", report)

        print(f"\n报告已生成，包含 {len(report['summary'])} 个指标摘要")
        print(f"生成了 {len(report['recommendations'])} 条建议")

        # 打印报告摘要
        for metric, stats in report["summary"].items():
            print(f"\n{metric}:")
            print(f"  平均分: {stats['mean_score']:.3f}")
            print(f"  标准差: {stats['std_score']:.3f}")
            print(f"  最小值: {stats['min_score']:.3f}")
            print(f"  最大值: {stats['max_score']:.3f}")

    def test_edge_cases(self):
        """测试边界情况"""
        print("\n=== 测试边界情况 ===")

        # 测试空文档
        empty_doc = QueryDocument(query="test", retrieved_docs=[])
        score, details, explanation = self.evaluator._calculate_relevancy(empty_doc)
        print(f"空文档相关性: {score:.3f}")
        self.assertEqual(score, 0.0)

        # 测试不相关文档
        irrelevant_doc = QueryDocument(
            query="机器学习",
            retrieved_docs=["今天天气很好，适合出去散步。"],
            generated_answer="机器学习是人工智能的一个分支。",
            reference_answer="机器学习使计算机能够从数据中学习。"
        )

        score, _, _ = self.evaluator._calculate_relevancy(irrelevant_doc)
        print(f"不相关文档得分: {score:.3f}")
        self.assertLess(score, 0.5)

        # 测试完全匹配文档
        perfect_doc = QueryDocument(
            query="Python",
            retrieved_docs=["Python是一种高级编程语言。"],
            generated_answer="Python是一种高级编程语言。",
            reference_answer="Python是一种高级编程语言。"
        )

        score, _, _ = self.evaluator._calculate_answer_similarity(perfect_doc)
        print(f"完全匹配相似度: {score:.3f}")
        self.assertGreater(score, 0.9)

    def test_performance_with_large_dataset(self):
        """测试大数据集性能"""
        print("\n=== 测试大数据集性能 ===")

        # 创建更多测试数据
        large_dataset = []
        base_queries = [
            "什么是数据科学？",
            "如何学习深度学习？",
            "云计算的优势是什么？",
            "区块链技术原理",
            "物联网应用场景"
        ]

        for i in range(20):  # 创建20个测试案例
            query = base_queries[i % len(base_queries)]
            variation_query = f"{query} 第{i+1}次询问"

            doc = QueryDocument(
                query=variation_query,
                retrieved_docs=[f"这是关于{query}的文档内容 {i+1}。"],
                ground_truth_docs=[f"{query}的详细解释 {i+1}。"],
                generated_answer=f"这是关于{query}的回答 {i+1}。",
                reference_answer=f"{query}的标准答案 {i+1}。"
            )
            large_dataset.append(doc)

        print(f"测试数据集大小: {len(large_dataset)}")

        # 测试批量评估
        import time
        start_time = time.time()

        results = self.evaluator.evaluate(
            large_dataset,
            metrics=[MetricType.RELEVANCY, MetricType.CONTEXT_PRECISION]
        )

        end_time = time.time()

        print(f"评估完成，耗时: {end_time - start_time:.2f}秒")
        print(f"平均每个案例耗时: {(end_time - start_time) / len(large_dataset):.4f}秒")
        print(f"吞吐量: {len(large_dataset) / (end_time - start_time):.2f} 案例/秒")


def run_all_tests():
    """运行所有测试"""
    print("开始运行 RAGAS 评估系统测试...\n")

    # 创建测试套件
    suite = unittest.TestLoader().loadTestsFromTestCase(TestRAGASEvaluator)

    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # 输出测试结果摘要
    print(f"\n=== 测试结果摘要 ===")
    print(f"运行测试: {result.testsRun}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    print(f"成功率: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")

    if result.failures:
        print("\n失败的测试:")
        for test, traceback in result.failures:
            print(f"- {test}: {traceback}")

    if result.errors:
        print("\n错误的测试:")
        for test, traceback in result.errors:
            print(f"- {test}: {traceback}")


if __name__ == "__main__":
    # 运行测试
    run_all_tests()