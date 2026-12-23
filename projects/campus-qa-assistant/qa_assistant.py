"""校园问答助手：文档切分 + TF-IDF 向量检索的命令行问答系统。

原理（RAG 的检索部分）：
1. 把知识库 Markdown 按标题切分成知识片段（chunk）；
2. 中文文本用「单字 + 双字组合（bigram）」分词，无需 jieba 等第三方分词库；
3. 用 TF-IDF 把每个片段变成向量，问题同样向量化后做余弦相似度检索；
4. 返回相似度最高的片段作为答案，并给出处标题和相似度，低于阈值时明确说不知道。

只依赖 numpy。后续升级路线：把 TF-IDF 换成 embedding 模型（如 bge-small-zh）
+ 向量库（FAISS/Chroma），再接大模型生成式回答，即完整的 RAG 流水线。
"""
from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_KB = Path(__file__).parent / "data" / "campus_faq.md"
ANSWER_THRESHOLD = 0.20  # 余弦相似度低于此值视为知识库中没有答案（实测相关问题 0.25+，无关问题 <0.18）


@dataclass
class Chunk:
    title: str
    text: str


def split_chunks(markdown: str) -> list[Chunk]:
    """按二级标题把 Markdown 切分成知识片段。"""
    chunks: list[Chunk] = []
    title, lines = None, []  # 第一个二级标题之前的前言不入库
    for line in markdown.splitlines():
        if line.startswith("## "):
            if title and lines:
                chunks.append(Chunk(title, "\n".join(lines).strip()))
            title, lines = line[3:].strip(), []
        elif line.startswith("# ") or title is None:
            continue
        else:
            lines.append(line)
    if title and lines:
        chunks.append(Chunk(title, "\n".join(lines).strip()))
    return [c for c in chunks if c.text]


def tokenize(text: str) -> list[str]:
    """中文单字 + bigram 分词，英文/数字按词切分。"""
    tokens: list[str] = []
    for seg in re.findall(r"[一-鿿]+|[a-zA-Z0-9]+", text):
        if re.fullmatch(r"[a-zA-Z0-9]+", seg):
            tokens.append(seg.lower())
        else:
            tokens.extend(seg)  # 单字
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))  # bigram
    return tokens


class TfidfIndex:
    """手写 TF-IDF 索引：词表、IDF、文档向量矩阵、余弦检索。"""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        docs = [tokenize(c.title + " " + c.text) for c in chunks]
        vocab: dict[str, int] = {}
        for doc in docs:
            for tok in set(doc):
                vocab.setdefault(tok, len(vocab))
        self.vocab = vocab
        n = len(docs)
        df = np.zeros(len(vocab))
        for doc in docs:
            for tok in set(doc):
                df[vocab[tok]] += 1
        self.idf = np.log((1 + n) / (1 + df)) + 1.0  # 平滑 IDF
        self.matrix = np.vstack([self._vectorize(doc) for doc in docs])

    def _vectorize(self, tokens: list[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab))
        counts = Counter(t for t in tokens if t in self.vocab)
        for tok, cnt in counts.items():
            vec[self.vocab[tok]] = (1 + math.log(cnt)) * self.idf[self.vocab[tok]]
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def search(self, question: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        q = self._vectorize(tokenize(question))
        scores = self.matrix @ q  # 已归一化，点积即余弦相似度
        order = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order]


class CampusQA:
    def __init__(self, kb_path: Path = DEFAULT_KB):
        text = kb_path.read_text(encoding="utf-8")
        self.index = TfidfIndex(split_chunks(text))

    def answer(self, question: str, top_k: int = 3) -> str:
        results = self.index.search(question, top_k)
        best, score = results[0]
        if score < ANSWER_THRESHOLD:
            return "抱歉，知识库里没有找到相关信息，建议咨询学院办公室或查看学校官网通知。"
        lines = [f"【{best.title}】(相似度 {score:.3f})", best.text]
        others = [(c, s) for c, s in results[1:] if s >= ANSWER_THRESHOLD]
        if others:
            lines.append("\n相关条目：" + "、".join(f"{c.title}({s:.3f})" for c, s in others))
        return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="校园问答助手（TF-IDF 检索版）")
    parser.add_argument("-q", "--question", help="直接提问，单次模式")
    parser.add_argument("--kb", type=Path, default=DEFAULT_KB, help="知识库 Markdown 路径")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    qa = CampusQA(args.kb)
    print(f"知识库加载完成：{len(qa.index.chunks)} 个片段，词表 {len(qa.index.vocab)} 个词。")
    if args.question:
        print(qa.answer(args.question, args.top_k))
        return
    print("输入问题回车提问，输入 quit 退出。")
    while True:
        try:
            q = input("\n你问：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"quit", "exit", "q"}:
            break
        if q:
            print(qa.answer(q, args.top_k))


if __name__ == "__main__":
    main()
