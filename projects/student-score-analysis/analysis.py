"""学生成绩数据分析：模拟数据生成 + 分布/相关性/挂科预警分析。

流程：
1. 生成 300 名学生 6 门课程的模拟成绩（带学生能力因子，课程间有真实相关性）；
2. 用 pandas 做描述统计、分数段分布、课程相关系数矩阵；
3. 挂科预警：任一课程 <60 或平均分 <65 的学生列入预警名单；
4. matplotlib 出图（成绩分布直方图、相关性热力图、各科挂科率），
   并生成 Markdown 分析报告 output/report.md。

真实场景替换：把 generate_scores() 换成 pd.read_csv("真实成绩.csv") 即可，
列名保持 学号/姓名/班级 + 各课程列。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "output"
SUBJECTS = ["高等数学", "大学英语", "程序设计", "数据结构", "操作系统", "计算机网络"]
# 各科难度偏移（负数表示更难、平均分更低）
DIFFICULTY = {"高等数学": -6, "大学英语": 2, "程序设计": 0, "数据结构": -3, "操作系统": -4, "计算机网络": -1}
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def generate_scores(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """模拟成绩：学生能力因子 + 课程难度 + 随机噪声，裁剪到 0-100。"""
    rng = np.random.default_rng(seed)
    ability = rng.normal(0, 1, n)          # 学生综合能力
    diligence = rng.normal(0, 1, n)        # 努力程度（对英语/背诵类影响更大）
    data = {
        "学号": [f"2024{i:04d}" for i in range(1, n + 1)],
        "姓名": [f"学生{i:03d}" for i in range(1, n + 1)],
        "班级": rng.choice(["计科2401", "计科2402", "计科2403"], n),
    }
    for subj in SUBJECTS:
        w_ability = 9 if subj in ("高等数学", "数据结构", "程序设计") else 7
        w_diligence = 6 if subj == "大学英语" else 3
        score = 76 + DIFFICULTY[subj] + w_ability * ability + w_diligence * diligence \
            + rng.normal(0, 7, n)
        data[subj] = np.clip(np.round(score), 0, 100).astype(int)
    return pd.DataFrame(data)



def md_table(frame) -> str:
    """不依赖 tabulate 的 Markdown 表格渲染。"""
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    cols = [str(frame.index.name or "")] + [str(c) for c in frame.columns]
    rows = [[str(idx)] + [str(v) for v in row] for idx, row in frame.iterrows()]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)

def analyze(df: pd.DataFrame) -> dict:
    stats = df[SUBJECTS].agg(["mean", "std", "min", "max"]).T.round(2)
    stats["及格率%"] = (df[SUBJECTS] >= 60).mean().mul(100).round(1)
    stats["优秀率%"] = (df[SUBJECTS] >= 90).mean().mul(100).round(1)
    corr = df[SUBJECTS].corr().round(3)

    df = df.copy()
    df["平均分"] = df[SUBJECTS].mean(axis=1).round(1)
    df["挂科门数"] = (df[SUBJECTS] < 60).sum(axis=1)
    warning = df[(df["挂科门数"] > 0) | (df["平均分"] < 65)].sort_values("平均分")

    bands = pd.cut(df["平均分"], [0, 60, 70, 80, 90, 100],
                   labels=["<60", "60-70", "70-80", "80-90", "90-100"]).value_counts().sort_index()
    class_mean = df.groupby("班级")["平均分"].mean().round(2)
    return {"stats": stats, "corr": corr, "warning": warning, "bands": bands,
            "class_mean": class_mean, "df": df}


def make_charts(df: pd.DataFrame, result: dict) -> list[Path]:
    OUT.mkdir(exist_ok=True)
    paths = []
    # 1. 平均分分布直方图
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["平均分"], bins=20, color="#4C78A8", edgecolor="white")
    ax.axvline(60, color="red", linestyle="--", label="Pass line 60")
    ax.set_xlabel("Average score"); ax.set_ylabel("Students")
    ax.set_title("Distribution of student average scores"); ax.legend()
    paths.append(OUT / "score_distribution.png"); fig.savefig(paths[-1], dpi=150); plt.close(fig)
    # 2. 课程相关性热力图
    corr = result["corr"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(SUBJECTS)), [f"S{i+1}" for i in range(len(SUBJECTS))])
    ax.set_yticks(range(len(SUBJECTS)), [f"S{i+1}" for i in range(len(SUBJECTS))])
    for i in range(len(SUBJECTS)):
        for j in range(len(SUBJECTS)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Subject score correlation (S1..S6 = subjects in report order)")
    fig.colorbar(im, ax=ax, shrink=0.85)
    paths.append(OUT / "correlation_heatmap.png"); fig.savefig(paths[-1], dpi=150); plt.close(fig)
    # 3. 各科挂科率
    fail_rate = (df[SUBJECTS] < 60).mean().mul(100)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([f"S{i+1}" for i in range(len(SUBJECTS))], fail_rate, color="#E45756")
    ax.set_ylabel("Fail rate (%)"); ax.set_title("Fail rate by subject")
    for i, v in enumerate(fail_rate):
        ax.text(i, v + 0.3, f"{v:.1f}%", ha="center")
    paths.append(OUT / "fail_rate.png"); fig.savefig(paths[-1], dpi=150); plt.close(fig)
    return paths


def write_report(df: pd.DataFrame, result: dict) -> Path:
    stats, corr, warning, bands = result["stats"], result["corr"], result["warning"], result["bands"]
    hardest = stats["mean"].idxmin()
    # 相关性最强的一对课程
    pairs = [(corr.iloc[i, j], SUBJECTS[i], SUBJECTS[j])
             for i in range(len(SUBJECTS)) for j in range(i + 1, len(SUBJECTS))]
    top_corr = max(pairs)
    lines = [
        "# 学生成绩分析报告（模拟数据）",
        "",
        f"- 样本：{len(df)} 名学生，{len(SUBJECTS)} 门课程（{'、'.join(SUBJECTS)}）",
        f"- 全体平均分：{df['平均分'].mean():.1f}，最高 {df['平均分'].max():.1f}，最低 {df['平均分'].min():.1f}",
        f"- 平均分最低的课程：{hardest}（{stats.loc[hardest, 'mean']:.1f} 分），"
        f"挂科率 {100 - stats.loc[hardest, '及格率%']:.1f}%",
        f"- 相关性最强的课程对：{top_corr[1]} 与 {top_corr[2]}（r={top_corr[0]:.3f}），"
        "说明两门课对同一种能力要求接近，可互相预警",
        f"- 挂科预警学生：{len(warning)} 人（占比 {len(warning)/len(df)*100:.1f}%），"
        f"其中挂科 2 门及以上 {(warning['挂科门数'] >= 2).sum()} 人",
        "",
        "## 各科统计",
        "",
        md_table(stats),
        "",
        "## 平均分分数段分布",
        "",
        md_table(bands.rename("人数")),
        "",
        "## 班级平均分",
        "",
        md_table(result["class_mean"].rename("平均分")),
        "",
        "## 课程相关系数矩阵",
        "",
        md_table(corr),
        "",
        "## 图表",
        "",
        "- score_distribution.png：平均分分布",
        "- correlation_heatmap.png：课程相关性热力图（S1..S6 依次为上述课程顺序）",
        "- fail_rate.png：各科挂科率",
        "",
        "## 预警名单（前 10 名，完整名单见 warning_list.csv）",
        "",
        md_table(warning.head(10)[["学号", "姓名", "班级", "平均分", "挂科门数"]].set_index("学号")),
    ]
    path = OUT / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = generate_scores()
    df.to_csv(OUT / "scores.csv", index=False, encoding="utf-8-sig")
    result = analyze(df)
    result["warning"].to_csv(OUT / "warning_list.csv", index=False, encoding="utf-8-sig")
    charts = make_charts(result["df"], result)
    report = write_report(result["df"], result)
    print(f"学生 {len(df)} 人，全体平均分 {result['df']['平均分'].mean():.1f}")
    print(f"挂科预警 {len(result['warning'])} 人")
    print("各科平均分：", result["stats"]["mean"].to_dict())
    print("报告：", report)
    print("图表：", [p.name for p in charts])


if __name__ == "__main__":
    main()
