# 学生成绩数据分析 Student Score Analysis

## 背景
教务和辅导员需要从成绩数据里快速发现问题：哪门课挂科率最高、哪些学生需要
帮扶、课程之间是否互相预警。本项目用 Python 数据分析三件套完成从数据生成、
清洗统计到可视化报告的完整流水线。

## 功能
- 模拟数据生成：300 名学生 × 6 门课程，含学生能力因子，课程间有真实相关性
  （换成真实成绩 CSV 只需替换 `generate_scores()` 一处）
- 描述统计：各科平均分/标准差/及格率/优秀率、分数段分布、班级对比
- 相关性分析：课程相关系数矩阵 + 热力图，找出可互相预警的课程对
- 挂科预警：任一课程 <60 或平均分 <65 的学生生成预警名单 CSV
- 自动生成 Markdown 分析报告 + 3 张 matplotlib 图表

## 技术栈
Python 3 · pandas · NumPy · matplotlib

## 运行方式
```bash
pip install -r requirements.txt
python analysis.py
```
产物在 `output/`：`report.md`（分析报告）、`scores.csv`（成绩数据）、
`warning_list.csv`（预警名单）、`score_distribution.png`、
`correlation_heatmap.png`、`fail_rate.png` 三张图表。

## 实际运行结果（模拟数据，seed=42 可复现）
- 300 名学生，全体平均分 73.4，最高 98.3，最低 43.3
- 平均分最低：高等数学 69.7 分，挂科率 15.3%（六科最高）
- 相关性最强：高等数学 与 程序设计 r=0.635
- 挂科预警 100 人（33.3%），其中挂科 2 门及以上 43 人
- 完整报告见 `output/report.md`

## 后续升级路线
1. 接入真实教务导出 CSV，做多学期趋势对比
2. 用逻辑回归做挂科概率预测，从规则预警升级为模型预警
3. Streamlit 做交互式数据看板
