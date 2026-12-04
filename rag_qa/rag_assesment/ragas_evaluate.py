"""
用 RAGAS 对 RAG 系统做自动化评估。

流程说明（7步）：
1. 读取评估数据（JSON 文件，RAG 系统真实输出；不存在则先实时生成）
2. 空上下文条目处理：context 类指标剔除后评估，全量指标仍计入
3. 初始化评估所需模型（裁判 LLM + Embedding，裁判与被测模型分离）
4. 第一组指标：Faithfulness/AnswerRelevancy/ContextPrecision/ContextRecall（非空上下文）
5. 第二组指标：AnswerCorrectness（全量，端到端答案正确性）
6. 逐题明细结果落盘（result.to_pandas()，替代旧版损坏的对象序列化）
7. NaN 感知聚合，输出指标汇总表（均值/NaN数/有效样本数，均值来源可追溯）

设计要点：
- 裁判模型与被测系统分离（JUDGE_MODEL 默认 qwen3.7-max，被测系统为 qwen-plus），
  避免"自己给自己打分"的自评偏倚；
- 第一组四个指标在非空上下文子集上评估，与 README 基线口径保持一致、可比；
- AnswerCorrectness 在全量数据集上评估：检索失败（空上下文/空答案）的题
  以低分计入而非被静默丢弃，反映端到端真实正确率；
- 所有逻辑封装在 main() 中，import 本模块不触发任何评估与 API 调用。
- 答案逐行归一化句末标点（normalize_answer）+ Faithfulness 自定义分句器
  （ListAwareSegmenter）：规避 ragas 0.2.6 只保留以 .。!！ 结尾句子、
  导致 Markdown 列表式答案 faithfulness 恒为 NaN 的缺陷（系统性缺失而非随机噪声）。
"""

import json
import os
import sys

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    AnswerCorrectness,
)
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from base.config import config
from rag_qa.rag_assesment.generate_eval_data import generate_rag_eval_data

JUDGE_MODEL = "qwen3.8-max-0902"

EVAL_RUN_CONFIG = RunConfig(timeout=600)

METRIC_COLUMNS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
]

RAGAS_COLUMN_MAP = {
    "user_input": "question",
    "response": "answer",
    "retrieved_contexts": "contexts",
    "reference": "ground_truth",
}

SOLUTION_NAME = "rerank_threshold_rrf_0.0"

def result_to_dataframe(result):
    """把 ragas.Result 转为逐题 DataFrame，并还原数据集列名。"""
    df = result.to_pandas()
    return df.rename(
        columns={k: v for k, v in RAGAS_COLUMN_MAP.items() if k in df.columns}
    )


def load_eval_data(data_file):
    """读取评估数据；文件不存在时先调用真实 RAG 系统生成。"""
    if not os.path.exists(data_file):
        print(f"评估数据不存在，开始调用真实 RAG 系统生成: {data_file}")
        generate_rag_eval_data(output_file=data_file)
        print(f"RAG 评估数据集已生成: {data_file}")
    else:
        print(f"RAG 评估数据集已存在: {data_file}")
    with open(data_file, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_answer(text):
    """逐行归一化答案：给没有句末标点的非空行补句号。

    ragas 0.2.6 的 Faithfulness 在拆句时硬编码只保留以 . 。 ! ！ 结尾的句子
    （_faithfulness.py 的 _create_statements），Markdown 列表式答案（行尾为
    强制换行、无句号）会被过滤成零句，导致 statements 为空、faithfulness 记 NaN。
    在数据层补句号可从根上消除这一系统性缺失。
    """
    if not text:
        return text
    return "\n".join(
        line.rstrip() + "。"
        if line.strip() and line.strip()[-1] not in ".。!！"
        else line
        for line in text.splitlines()
    )


class ListAwareSegmenter:
    """Faithfulness 专用分句器（双保险）：按行切分并保证每行以句号结尾。

    _create_statements 里的 endswith 句末标点过滤是硬编码的，只能从分句器侧
    让每个片段带上句号才能通过；空行剔除，避免产生空 statement。
    """

    @staticmethod
    def segment(text):
        segments = []
        for line in (text or "").splitlines():
            line = line.strip()
            if not line:
                continue
            if line[-1] not in ".。!！":
                line += "。"
            segments.append(line)
        return segments


def build_dataset(data):
    """转成 RAGAS 需要的字段结构（字段名要与评估指标要求一致）。"""
    return Dataset.from_dict({
        "question": [item["question"] for item in data],
        "answer": [normalize_answer(item["answer"]) for item in data],
        "contexts": [item["contexts"] for item in data],
        "ground_truth": [item["ground_truth"] for item in data]
    })


def init_judge():
    """初始化裁判 LLM 与 Embedding（仅用于评估判分，与被测系统分离）。"""
    llm = ChatOpenAI(
        model=JUDGE_MODEL,
        base_url=config.DASHSCOPE_BASE_URL,
        api_key=config.DASHSCOPE_API_KEY,
        temperature=0,
        request_timeout=120,
        max_retries=3,
        extra_body={"enable_thinking": False},
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    embeddings = DashScopeEmbeddings(
        model="qwen3.7-text-embedding-flash",
        dashscope_api_key=config.DASHSCOPE_API_KEY
    )
    return llm, embeddings


def evaluate_with_retry(data, make_metrics, llm, embeddings, run_config, max_retries=1):
    """调用 ragas.evaluate，并对 NaN 行做一轮补评，尽量保证满样本有效。

    ragas 0.2.6 的 evaluate 默认把单个（样本, 指标）异常静默记为 NaN
    （executor 源码："Exception raised in Job[N]"），裁判 LLM 超时/API 抖动
    会让指标表开天窗。本函数仅对 NaN 行用同一指标集补评一轮、按 question
    回填；补评后仍 NaN 的保留，但打印题名，确保失败可见而非隐藏。

    :param data: 评估条目列表（question/answer/contexts/ground_truth）
    :param make_metrics: 无参函数，返回新的指标实例列表
                         （指标对象携带状态，跨 evaluate 调用需重建）
    :return: 还原列名的逐题 DataFrame
    """
    df = result_to_dataframe(evaluate(
        dataset=build_dataset(data),
        metrics=make_metrics(),
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
    ))
    metric_cols = [c for c in METRIC_COLUMNS if c in df.columns]
    for attempt in range(1, max_retries + 1):
        nan_qs = df.loc[df[metric_cols].isna().any(axis=1), "question"].tolist()
        if not nan_qs:
            break
        shown = ", ".join(nan_qs[:5]) + ("..." if len(nan_qs) > 5 else "")
        print(f"  补评第 {attempt} 轮：{len(nan_qs)} 题存在 NaN（{shown}）")
        retry_df = result_to_dataframe(evaluate(
            dataset=build_dataset([it for it in data if it["question"] in set(nan_qs)]),
            metrics=make_metrics(),
            llm=llm,
            embeddings=embeddings,
            run_config=run_config,
        ))
        retry_map = retry_df.set_index("question")
        for col in (c for c in metric_cols if c in retry_map.columns):
            mask = df[col].isna()
            df.loc[mask, col] = df.loc[mask, "question"].map(retry_map[col])
    remaining = df.loc[df[metric_cols].isna().any(axis=1), "question"].tolist()
    if remaining:
        print(f"  警告：补评后仍存在 NaN 的题（{len(remaining)} 题）: {remaining}")
    return df


def summarize(detail_df):
    """NaN 感知聚合：逐指标计算均值（跳过 NaN）、NaN 数、有效样本数。"""
    rows = []
    for col in METRIC_COLUMNS:
        if col not in detail_df.columns:
            continue
        series = detail_df[col]
        n_total = len(series)
        n_nan = int(series.isna().sum())
        rows.append({
            "metric": col,
            "mean": round(float(series.mean()), 4) if n_total - n_nan > 0 else None,
            "nan_count": n_nan,
            "n_valid": n_total - n_nan,
            "n_total": n_total,
        })
    return pd.DataFrame(rows)


def main():
    os.makedirs(
        os.path.join(
        SCRIPT_DIR, SOLUTION_NAME),
        exist_ok=True,
    )
    data_file = os.path.join(
        SCRIPT_DIR, f"rag_evaluate_data_real_{config.RERANK_SCORE_THRESHOLD}.json"
    )
    data = load_eval_data(data_file)

    original_count = len(data)
    filtered = [item for item in data if item.get("contexts")]
    print(
        f"总条目: {original_count}；context 类指标参评: {len(filtered)} 条"
        f"（跳过 {original_count - len(filtered)} 条空上下文，其 answer_correctness 仍计入全量）"
    )

    llm, embeddings = init_judge()

    if filtered:
        df_ctx = evaluate_with_retry(
            filtered,
            make_metrics=lambda: [
                Faithfulness(sentence_segmenter=ListAwareSegmenter()),
                AnswerRelevancy(),
                ContextPrecision(),
                ContextRecall()
            ],
            llm=llm,
            embeddings=embeddings,
            run_config=EVAL_RUN_CONFIG,
        )
    else:
        print("警告：所有条目上下文均为空，跳过 context 类指标评估")
        df_ctx = pd.DataFrame(columns=["question"])

    df_corr = evaluate_with_retry(
        data,
        make_metrics=lambda: [AnswerCorrectness()],
        llm=llm,
        embeddings=embeddings,
        run_config=EVAL_RUN_CONFIG,
    )
    print(f"df_corr: {df_corr.columns}")

    detail_df = df_ctx.merge(
        df_corr[["question", "answer_correctness"]], on="question", how="outer"
    )
    detail_df = detail_df[
        ["question"] + [c for c in METRIC_COLUMNS if c in detail_df.columns]
    ]

    results_csv = os.path.join(SCRIPT_DIR, SOLUTION_NAME, "ragas_results.csv")
    detail_df.to_csv(results_csv, index=False, encoding="utf-8-sig")
    print(f"逐题明细结果已保存到: {results_csv}（{len(detail_df)} 行）")

    summary_df = summarize(detail_df)
    summary_csv = os.path.join(SCRIPT_DIR, SOLUTION_NAME, "ragas_evaluation_summary.csv")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    print("\nRAGAS 评估汇总（mean 跳过 NaN，等价 nanmean）：")
    print(summary_df.to_string(index=False))
    print(f"\n评估汇总已保存到: {summary_csv}")


if __name__ == "__main__":
    main()