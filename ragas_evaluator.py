"""
RAGAS评估系统 - 用于评估检索增强生成系统的质量
主要评估检索文本的准确性和相关性
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
import asyncio
from concurrent.futures import ThreadPoolExecutor
import re


class MetricType(Enum):
    """评估指标类型"""
    RELEVANCY = "relevancy"          # 检索到的文档是否与查询相关
    FAITHFULNESS = "faithfulness"      # 生成的回答是否忠实于检索到的文档
    CONTEXT_RECALL = "context_recall"  # 检索到的文档是否包含了所有必要信息
    CONTEXT_PRECISION = "context_precision"  # 检索到的文档中相关信息占比
    ANSWER_SIMILARITY = "answer_similarity"    # 生成回答与参考回答的相似度


@dataclass
class EvaluationResult:
    """评估结果"""
    metric_type: MetricType
    score: float
    details: Dict[str, Any]
    explanation: str


@dataclass
class QueryDocument:
    """查询-文档对"""
    query: str
    retrieved_docs: List[str]
    ground_truth_docs: List[str] = None
    generated_answer: str = None
    reference_answer: str = None


class RAGASEvaluator:
    """RAGAS评估器主类"""

    def __init__(self, embedding_model=None, llm_model=None):
        """
        初始化评估器

        Args:
            embedding_model: 用于文本相似度计算的嵌入模型
            llm_model: 用于某些指标评估的LLM模型
        """
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.metrics = {
            MetricType.RELEVANCY: self._calculate_relevancy,
            MetricType.CONTEXT_PRECISION: self._calculate_context_precision,
            MetricType.CONTEXT_RECALL: self._calculate_context_recall,
            MetricType.FAITHFULNESS: self._calculate_faithfulness,
            MetricType.ANSWER_SIMILARITY: self._calculate_answer_similarity
        }

    def evaluate(self,
                 query_documents: List[QueryDocument],
                 metrics: List[MetricType] = None,
                 batch_size: int = 10) -> List[EvaluationResult]:
        """
        评估查询-文档对

        Args:
            query_documents: 查询-文档对列表
            metrics: 要计算的指标列表，默认计算所有指标
            batch_size: 批处理大小

        Returns:
            评估结果列表
        """
        if metrics is None:
            metrics = list(self.metrics.keys())

        results = []

        # 批处理评估
        for i in range(0, len(query_documents), batch_size):
            batch = query_documents[i:i + batch_size]
            batch_results = self._evaluate_batch(batch, metrics)
            results.extend(batch_results)

        return results

    def _evaluate_batch(self,
                       query_documents: List[QueryDocument],
                       metrics: List[MetricType]) -> List[EvaluationResult]:
        """批量评估"""
        results = []

        # 使用线程池并行计算
        with ThreadPoolExecutor() as executor:
            future_to_metric = {}

            for metric_type in metrics:
                for query_doc in query_documents:
                    future = executor.submit(
                        self.metrics[metric_type],
                        query_doc
                    )
                    future_to_metric[future] = (metric_type, query_doc)

            for future in future_to_metric:
                metric_type, query_doc = future_to_metric[future]
                try:
                    score, details, explanation = future.result()
                    results.append(EvaluationResult(
                        metric_type=metric_type,
                        score=score,
                        details=details,
                        explanation=explanation
                    ))
                except Exception as e:
                    print(f"Error calculating {metric_type.value}: {str(e)}")
                    results.append(EvaluationResult(
                        metric_type=metric_type,
                        score=0.0,
                        details={"error": str(e)},
                        explanation=f"Error: {str(e)}"
                    ))

        return results

    def _calculate_relevancy(self, query_doc: QueryDocument) -> Tuple[float, Dict[str, Any], str]:
        """
        计算检索相关度 - 检索到的文档与查询的相关性

        使用关键词重叠、语义相似度等方法
        """
        query = query_doc.query
        retrieved_docs = query_doc.retrieved_docs

        if not retrieved_docs:
            return 0.0, {"total_docs": 0}, "没有检索到文档"

        scores = []
        details = {}

        for doc in retrieved_docs:
            # 1. 关键词重叠度
            query_words = set(re.findall(r'\w+', query.lower()))
            doc_words = set(re.findall(r'\w+', doc.lower()))
            if query_words:
                overlap = len(query_words & doc_words) / len(query_words)
            else:
                overlap = 0

            # 2. 查询关键词在文档中的出现频率
            keyword_freq = sum(1 for word in query_words if word in doc_words) / max(len(query_words), 1)

            # 3. 简单的语义相似度（基于重叠词的权重）
            # 如果有嵌入模型，可以使用更复杂的相似度计算
            if self.embedding_model:
                similarity = self._calculate_embedding_similarity(query, doc)
            else:
                similarity = overlap

            # 综合得分
            doc_score = 0.4 * overlap + 0.3 * keyword_freq + 0.3 * similarity
            scores.append(doc_score)

            details[f"doc_{len(scores)}"] = {
                "overlap": round(overlap, 3),
                "keyword_freq": round(keyword_freq, 3),
                "similarity": round(similarity, 3),
                "score": round(doc_score, 3)
            }

        # 平均相关度
        avg_score = np.mean(scores)

        explanation = f"基于{len(retrieved_docs)}个检索文档，平均相关度为{avg_score:.3f}"

        return avg_score, details, explanation

    def _calculate_context_precision(self, query_doc: QueryDocument) -> Tuple[float, Dict[str, Any], str]:
        """
        计算上下文精确率 - 检索到的文档中相关信息占比
        """
        retrieved_docs = query_doc.retrieved_docs
        ground_truth_docs = query_doc.ground_truth_docs or []

        if not retrieved_docs:
            return 0.0, {"total_docs": 0}, "没有检索到文档"

        # 计算每个检索文档的重要性
        doc_scores = []
        details = {}

        for i, doc in enumerate(retrieved_docs):
            # 计算与真实文档的重叠度
            if ground_truth_docs:
                max_overlap = 0
                for gt_doc in ground_truth_docs:
                    overlap = self._calculate_text_overlap(doc, gt_doc)
                    max_overlap = max(max_overlap, overlap)

                # 考虑文档的独特性
                uniqueness = self._calculate_doc_uniqueness(doc, retrieved_docs[:i] + retrieved_docs[i+1:])

                score = 0.7 * max_overlap + 0.3 * uniqueness
            else:
                # 如果没有真实文档，基于查询内容评估
                score = self._calculate_relevance_to_query(doc, query_doc.query)

            doc_scores.append(score)
            details[f"doc_{i+1}"] = {
                "score": round(score, 3),
                "length": len(doc.split())
            }

        # 加权平均，考虑文档顺序（前面的文档通常更重要）
        weights = np.exp(-np.arange(len(doc_scores)) * 0.2)
        weights = weights / weights.sum()
        weighted_score = np.average(doc_scores, weights=weights)

        explanation = f"上下文精确率: {weighted_score:.3f}（基于{len(retrieved_docs)}个文档）"

        return weighted_score, details, explanation

    def _calculate_context_recall(self, query_doc: QueryDocument) -> Tuple[float, Dict[str, Any], str]:
        """
        计算上下文召回率 - 检索到的文档覆盖率
        """
        retrieved_docs = query_doc.retrieved_docs
        ground_truth_docs = query_doc.ground_truth_docs or []

        if not ground_truth_docs:
            return 0.0, {"total_gt_docs": 0}, "没有真实文档用于对比"

        # 计算每个真实文档的覆盖率
        coverage_scores = []
        details = {}

        for i, gt_doc in enumerate(ground_truth_docs):
            max_coverage = 0
            best_match_idx = -1

            for j, ret_doc in enumerate(retrieved_docs):
                coverage = self._calculate_text_overlap(gt_doc, ret_doc)
                if coverage > max_coverage:
                    max_coverage = coverage
                    best_match_idx = j

            coverage_scores.append(max_coverage)
            details[f"gt_doc_{i+1}"] = {
                "coverage": round(max_coverage, 3),
                "best_match_doc": best_match_idx + 1 if best_match_idx >= 0 else None
            }

        # 召回率 = 平均覆盖率
        recall = np.mean(coverage_scores)

        explanation = f"上下文召回率: {recall:.3f}（覆盖了{sum(c > 0.5 for c in coverage_scores)}/{len(ground_truth_docs)}个真实文档）"

        return recall, details, explanation

    def _calculate_faithfulness(self, query_doc: QueryDocument) -> Tuple[float, Dict[str, Any], str]:
        """
        计算忠实度 - 生成回答是否忠实于检索到的文档
        """
        if not query_doc.generated_answer:
            return 0.0, {"error": "没有生成回答"}, "没有生成回答用于评估"

        if not query_doc.retrieved_docs:
            return 0.0, {"error": "没有检索文档"}, "没有检索文档用于忠实度评估"

        generated_answer = query_doc.generated_answer
        retrieved_docs = query_doc.retrieved_docs

        # 提取生成回答中的事实陈述
        claims = self._extract_claims_from_answer(generated_answer)

        if not claims:
            return 0.0, {"claims": 0}, "没有在回答中找到事实陈述"

        # 检查每个声明是否在检索文档中有支持
        supported_claims = 0
        claim_details = {}

        for i, claim in enumerate(claims):
            # 在检索文档中寻找支持证据
            best_support_score = 0
            support_details = {}

            for j, doc in enumerate(retrieved_docs):
                support_score, evidence = self._calculate_claim_support(claim, doc)
                if support_score > best_support_score:
                    best_support_score = support_score
                    support_details = {
                        "doc_index": j,
                        "score": round(support_score, 3),
                        "evidence": evidence[:100] + "..." if len(evidence) > 100 else evidence
                    }

            if best_support_score > 0.3:  # 阈值
                supported_claims += 1

            claim_details[f"claim_{i+1}"] = {
                "claim": claim[:100] + "..." if len(claim) > 100 else claim,
                "supported": best_support_score > 0.3,
                "support_score": round(best_support_score, 3),
                "support_details": support_details
            }

        # 忠实度得分
        faithfulness_score = supported_claims / len(claims)

        explanation = f"忠实度: {faithfulness_score:.3f}（{supported_claims}/{len(claims)}个声明有支持）"

        return faithfulness_score, {
            "total_claims": len(claims),
            "supported_claims": supported_claims,
            "claim_details": claim_details
        }, explanation

    def _calculate_answer_similarity(self, query_doc: QueryDocument) -> Tuple[float, Dict[str, Any], str]:
        """
        计算答案相似度 - 生成回答与参考回答的相似度
        """
        if not query_doc.generated_answer or not query_doc.reference_answer:
            return 0.0, {"error": "缺少生成回答或参考回答"}, "缺少必要的信息"

        gen_answer = query_doc.generated_answer
        ref_answer = query_doc.reference_answer

        # 1. 词重叠度
        words_gen = set(re.findall(r'\w+', gen_answer.lower()))
        words_ref = set(re.findall(r'\w+', ref_answer.lower()))
        overlap = len(words_gen & words_ref) / max(len(words_gen), len(words_ref), 1)

        # 2. 语义相似度
        if self.embedding_model:
            semantic_sim = self._calculate_embedding_similarity(gen_answer, ref_answer)
        else:
            # 基于n-gram的重叠
            semantic_sim = self._calculate_ngram_similarity(gen_answer, ref_answer)

        # 3. 结构相似度（句子结构）
        structure_sim = self._calculate_structure_similarity(gen_answer, ref_answer)

        # 综合得分
        final_score = 0.4 * overlap + 0.4 * semantic_sim + 0.2 * structure_sim

        details = {
            "word_overlap": round(overlap, 3),
            "semantic_similarity": round(semantic_sim, 3),
            "structure_similarity": round(structure_sim, 3),
            "gen_answer_length": len(gen_answer.split()),
            "ref_answer_length": len(ref_answer.split())
        }

        explanation = f"答案相似度: {final_score:.3f}（词汇重叠:{overlap:.3f}, 语义:{semantic_sim:.3f}, 结构:{structure_sim:.3f}）"

        return final_score, details, explanation

    def _calculate_text_overlap(self, text1: str, text2: str) -> float:
        """计算两个文本的重叠度"""
        words1 = set(re.findall(r'\w+', text1.lower()))
        words2 = set(re.findall(r'\w+', text2.lower()))

        if not words1 and not words2:
            return 1.0
        if not words1 or not words2:
            return 0.0

        return len(words1 & words2) / len(words1 | words2)

    def _calculate_doc_uniqueness(self, doc: str, other_docs: List[str]) -> float:
        """计算文档的独特性"""
        doc_words = set(re.findall(r'\w+', doc.lower()))

        if not doc_words:
            return 0.0

        total_overlap = 0
        for other_doc in other_docs:
            other_words = set(re.findall(r'\w+', other_doc.lower()))
            if other_words:
                overlap = len(doc_words & other_words) / len(doc_words)
                total_overlap += overlap

        return 1 - (total_overlap / max(len(other_docs), 1))

    def _calculate_relevance_to_query(self, doc: str, query: str) -> float:
        """计算文档与查询的相关性"""
        query_words = set(re.findall(r'\w+', query.lower()))
        doc_words = set(re.findall(r'\w+', doc.lower()))

        if not query_words:
            return 0.0

        return len(query_words & doc_words) / len(query_words)

    def _extract_claims_from_answer(self, answer: str) -> List[str]:
        """从回答中提取事实声明"""
        # 简单的实现：提取包含关键信息的句子
        sentences = re.split(r'[.!?]', answer)
        claims = []

        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 20 and any(word in sentence.lower() for word in ['是', '有', '在', '为', '达', '实现', '超过', '少于']):
                claims.append(sentence)

        return claims

    def _calculate_claim_support(self, claim: str, doc: str) -> Tuple[float, str]:
        """计算声明在文档中的支持度"""
        # 计算词汇重叠
        claim_words = set(re.findall(r'\w+', claim.lower()))
        doc_words = set(re.findall(r'\w+', doc.lower()))

        if not claim_words:
            return 0.0, ""

        overlap = len(claim_words & doc_words) / len(claim_words)

        # 寻找最相关的句子
        sentences = re.split(r'[.!?]', doc)
        best_sentence = ""
        best_score = 0

        for sentence in sentences:
            sentence_words = set(re.findall(r'\w+', sentence.lower()))
            sentence_score = len(claim_words & sentence_words) / len(claim_words)

            if sentence_score > best_score:
                best_score = sentence_score
                best_sentence = sentence.strip()

        # 返回支持度证据
        evidence = best_sentence if best_sentence else "未找到直接支持证据"

        return max(overlap, best_score * 0.8), evidence  # 综合考虑整体和局部匹配

    def _calculate_embedding_similarity(self, text1: str, text2: str) -> float:
        """计算基于嵌入的相似度"""
        # 这里需要实际的嵌入模型
        # 暂时返回基于词汇重叠的相似度
        return self._calculate_text_overlap(text1, text2)

    def _calculate_ngram_similarity(self, text1: str, text2: str, n: int = 2) -> float:
        """计算n-gram相似度"""
        def get_ngrams(text, n):
            words = re.findall(r'\w+', text.lower())
            return set([' '.join(words[i:i+n]) for i in range(len(words)-n+1)])

        ngrams1 = get_ngrams(text1, n)
        ngrams2 = get_ngrams(text2, n)

        if not ngrams1 and not ngrams2:
            return 1.0
        if not ngrams1 or not ngrams2:
            return 0.0

        return len(ngrams1 & ngrams2) / len(ngrams1 | ngrams2)

    def _calculate_structure_similarity(self, text1: str, text2: str) -> float:
        """计算文本结构相似度"""
        # 比较句子数量、段落结构等
        sentences1 = [s.strip() for s in re.split(r'[.!?]', text1) if s.strip()]
        sentences2 = [s.strip() for s in re.split(r'[.!?]', text2) if s.strip()]

        if not sentences1 or not sentences2:
            return 0.0

        # 句子数量比例
        length_ratio = min(len(sentences1), len(sentences2)) / max(len(sentences1), len(sentences2))

        return length_ratio

    def generate_report(self,
                       results: List[EvaluationResult],
                       output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        生成评估报告

        Args:
            results: 评估结果列表
            output_path: 报告输出路径

        Returns:
            报告字典
        """
        # 按指标类型分组
        metric_groups = {}
        for result in results:
            metric_type = result.metric_type.value
            if metric_type not in metric_groups:
                metric_groups[metric_type] = []
            metric_groups[metric_type].append(result)

        # 计算各指标的统计信息
        report = {
            "summary": {},
            "metric_details": {},
            "recommendations": []
        }

        for metric_type, metric_results in metric_groups.items():
            scores = [r.score for r in metric_results]

            report["summary"][metric_type] = {
                "mean_score": np.mean(scores),
                "std_score": np.std(scores),
                "min_score": np.min(scores),
                "max_score": np.max(scores),
                "total_evaluations": len(scores),
                "good_evaluations": sum(1 for s in scores if s > 0.7),
                "poor_evaluations": sum(1 for s in scores if s < 0.3)
            }

            report["metric_details"][metric_type] = [
                {
                    "score": r.score,
                    "details": r.details,
                    "explanation": r.explanation
                }
                for r in metric_results
            ]

        # 生成建议
        report["recommendations"] = self._generate_recommendations(report["summary"])

        # 保存报告
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"评估报告已保存到: {output_path}")

        return report

    def _generate_recommendations(self, summary: Dict[str, Any]) -> List[str]:
        """生成改进建议"""
        recommendations = []

        for metric, stats in summary.items():
            mean_score = stats["mean_score"]
            poor_ratio = stats["poor_evaluations"] / stats["total_evaluations"]

            if metric == "relevancy":
                if mean_score < 0.6:
                    recommendations.append("检索相关度较低，建议改进检索算法或增加相关文档")
            elif metric == "context_precision":
                if mean_score < 0.7:
                    recommendations.append("上下文精确率不高，建议优化文档排序和过滤机制")
            elif metric == "context_recall":
                if mean_score < 0.6:
                    recommendations.append("上下文召回率较低，建议扩大检索范围或改进检索策略")
            elif metric == "faithfulness":
                if mean_score < 0.8:
                    recommendations.append("生成回答的忠实度不足，建议改进生成模型或加强对检索内容的约束")
            elif metric == "answer_similarity":
                if mean_score < 0.7:
                    recommendations.append("答案相似度较低，建议优化生成策略或改进参考回答质量")

        # 通用建议
        if not recommendations:
            recommendations.append("整体表现良好，建议持续监控各项指标")

        return recommendations


def create_sample_data() -> List[QueryDocument]:
    """创建示例数据用于测试"""
    return [
        QueryDocument(
            query="LangGraph的主要特点是什么？",
            retrieved_docs=[
                "LangGraph是一个基于LangChain的框架，用于构建多步推理的AI应用。",
                "它支持状态管理和工作流程，使AI能够进行复杂的多步推理。",
                "LangGraph提供了丰富的工具和组件，支持构建各种智能应用。"
            ],
            ground_truth_docs=[
                "LangGraph是一个用于构建多步推理AI应用的框架，基于LangChain开发。",
                "主要特点包括状态管理、工作流程控制、工具集成等。"
            ],
            generated_answer="LangGraph是一个基于LangChain的框架，支持状态管理和多步推理，可以构建复杂的AI应用。",
            reference_answer="LangGraph的主要特点是：1) 基于LangChain开发；2) 支持状态管理；3) 提供多步推理能力；4) 丰富的工具集成。"
        ),
        QueryDocument(
            query="如何提高RAG系统的检索质量？",
            retrieved_docs=[
                "提高RAG系统质量的关键是改进检索算法和优化文档处理流程。",
                "使用更好的嵌入模型可以提高语义理解能力。",
                "优化文档分割和索引策略也很重要。"
            ],
            ground_truth_docs=[
                "提高RAG系统检索质量的方法：1) 使用先进的嵌入模型；2) 优化文档预处理和索引；3) 改进检索算法；4) 增加查询理解能力。"
            ],
            generated_answer="要提高RAG系统质量，需要改进检索算法、使用更好的嵌入模型，并优化文档处理流程。",
            reference_answer="提高RAG系统检索质量的策略包括：使用先进的嵌入模型、优化文档预处理、改进检索算法、增强查询理解能力。"
        ),
        QueryDocument(
            query="什么是向量数据库？",
            retrieved_docs=[
                "向量数据库是专门用于存储和查询向量数据的数据库系统。",
                "它们支持高效的相似性搜索，是现代AI应用的重要组成部分。",
                "常见的向量数据库包括Milvus、FAISS、Pinecone等。"
            ],
            ground_truth_docs=[
                "向量数据库是一种专门设计用于存储、管理和查询向量数据的数据库系统。",
                "主要特点：支持高维向量存储、高效的相似性搜索、支持大规模数据处理。"
            ],
            generated_answer="向量数据库是专门用于存储和查询向量数据的数据库系统，支持高效的相似性搜索。",
            reference_answer="向量数据库是专门用于存储和查询向量数据的数据库系统，支持高维向量的高效相似性搜索，是AI应用的重要基础设施。"
        )
    ]


if __name__ == "__main__":
    # 创建示例评估器
    evaluator = RAGASEvaluator()

    # 创建示例数据
    sample_data = create_sample_data()

    # 执行评估
    print("开始RAGAS评估...")
    results = evaluator.evaluate(sample_data)

    # 生成报告
    report = evaluator.generate_report(results, "ragas_evaluation_report.json")

    # 打印结果摘要
    print("\n=== 评估结果摘要 ===")
    for metric, stats in report["summary"].items():
        print(f"{metric}: 平均分={stats['mean_score']:.3f}, 标准差={stats['std_score']:.3f}")

    print("\n=== 改进建议 ===")
    for rec in report["recommendations"]:
        print(f"- {rec}")