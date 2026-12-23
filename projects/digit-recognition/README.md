# 手写数字识别 Digit Recognition（NumPy 手写 BP 神经网络）

## 背景
手写数字识别是深度学习的入门经典问题。本项目不用 PyTorch/TensorFlow，
用 NumPy 从零实现 BP 神经网络的完整训练过程：前向传播、交叉熵损失、
反向传播、Adam 优化，理解框架内部到底在算什么。

## 功能
- 数据生成：8×8 数字模板 + 随机平移/倾斜剪切/笔画断裂/噪声增强，
  生成 6000 个带标签样本（原理同 sklearn digits 的 8×8 灰度图）
- 网络结构：64 → 64（ReLU）→ 10（Softmax），交叉熵损失
- 手写反向传播与 Adam 优化器，小批量训练 30 epochs
- 输出每 5 epoch 的 loss 与测试准确率、混淆矩阵、ASCII 样本可视化
- 指标保存为 `output/metrics.json`

> 数据说明：当前为模板增强生成的模拟手写数据。换真实 MNIST 只需替换
> `load_dataset()`：下载 MNIST 后把 28×28 图像展平为 784 维，
> 网络 `input_dim` 改为 784，其余代码不变。

## 技术栈
Python 3 · NumPy（无深度学习框架）· MLP · Adam

## 运行方式
```bash
pip install -r requirements.txt
python digit_bp.py
```

## 实际运行结果
```
训练集 4800，测试集 1200，特征 64 维
epoch  1  loss 1.5296  测试准确率 0.7833
epoch 10  loss 0.0607  测试准确率 0.9808
epoch 30  loss 0.0059  测试准确率 0.9892
最终测试准确率：0.9892（1187/1200）
```
混淆主要出现在 8 与 6/3/9 之间（笔画相近），与真实手写识别的错误模式一致。

## 后续升级路线
1. 换真实 MNIST 数据集，对比准确率变化
2. 加一层隐藏层 / 换 CNN（卷积）实现，理解为什么 CNN 更适合图像
3. 用 PyTorch 复现同一任务，对比手写版与框架版代码量
