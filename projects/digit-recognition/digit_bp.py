"""手写数字识别：NumPy 从零实现 BP 神经网络（MLP）。

数据：环境无 sklearn/MNIST 下载条件时，用 8x8 数字模板 + 随机平移/噪声/粗细
变化自生成带标签样本（原理同 sklearn digits 的 8x8 灰度图）。换成真实 MNIST
只需替换 load_dataset()，网络代码不用改——README 里写了替换方法。

网络：64 -> 64 (ReLU) -> 10 (Softmax)，交叉熵损失，Adam 优化器，
全部手写前向/反向传播，不用任何深度学习框架。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "output"

# 8x8 数字模板（1=笔画），手工绘制
TEMPLATES = {
    0: ["01111110", "11000011", "11000111", "11011011", "11110011", "11100011", "11000011", "01111110"],
    1: ["00011000", "00111000", "01111000", "00011000", "00011000", "00011000", "00011000", "01111110"],
    2: ["01111110", "11000011", "00000011", "00000110", "00001100", "00011000", "00110000", "11111111"],
    3: ["01111110", "11000011", "00000011", "00111110", "00000011", "00000011", "11000011", "01111110"],
    4: ["00001100", "00011100", "00110100", "01100100", "11000100", "11111111", "00000100", "00000100"],
    5: ["11111111", "11000000", "11000000", "11111110", "00000011", "00000011", "11000011", "01111110"],
    6: ["00111110", "01100000", "11000000", "11111110", "11000011", "11000011", "11000011", "01111110"],
    7: ["11111111", "00000011", "00000110", "00001100", "00011000", "00011000", "00011000", "00011000"],
    8: ["01111110", "11000011", "11000011", "01111110", "11000011", "11000011", "11000011", "01111110"],
    9: ["01111110", "11000011", "11000011", "11000011", "01111111", "00000011", "00000110", "01111100"],
}


def augment(template: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """随机平移 ±1、笔画强度抖动、高斯噪声，模拟不同人书写差异。"""
    img = np.roll(template, rng.integers(-1, 2), axis=0)
    img = np.roll(img, rng.integers(-1, 2), axis=1)
    # 逐行剪切，模拟书写倾斜
    shear = rng.uniform(-0.25, 0.25)
    img = np.vstack([np.roll(row, int(round(shear * (i - 3.5)))) for i, row in enumerate(img)])
    # 随机笔画断裂/粘连
    img = img * (rng.random(img.shape) > 0.08)
    img = img * rng.uniform(0.65, 1.0)
    img = img + rng.normal(0, 0.18, img.shape)
    return np.clip(img, 0, 1)


def load_dataset(n_per_digit: int = 600, seed: int = 42):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for digit, rows in TEMPLATES.items():
        tpl = np.array([[int(c) for c in row] for row in rows], dtype=float)
        for _ in range(n_per_digit):
            X.append(augment(tpl, rng).ravel())
            y.append(digit)
    X, y = np.array(X), np.array(y)
    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]
    split = int(len(y) * 0.8)
    return X[:split], y[:split], X[split:], y[split:]


class BPNetwork:
    """64-64-10 MLP：ReLU + Softmax + 交叉熵 + Adam，手写反向传播。"""

    def __init__(self, input_dim=64, hidden=64, classes=10, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / input_dim), (input_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, classes))
        self.b2 = np.zeros(classes)
        self.params = ["W1", "b1", "W2", "b2"]
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.t = 0

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)                     # ReLU
        z2 = self.a1 @ self.W2 + self.b2
        z2 -= z2.max(axis=1, keepdims=True)                  # 数值稳定
        exp = np.exp(z2)
        self.probs = exp / exp.sum(axis=1, keepdims=True)    # Softmax
        return self.probs

    def train_batch(self, X, y, lr=0.003):
        n = len(y)
        probs = self.forward(X)
        loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
        dz2 = probs.copy()
        dz2[np.arange(n), y] -= 1
        dz2 /= n                                             # 交叉熵+Softmax 梯度
        grads = {"W2": self.a1.T @ dz2, "b2": dz2.sum(axis=0)}
        dz1 = (dz2 @ self.W2.T) * (self.z1 > 0)              # ReLU 导数
        grads["W1"] = X.T @ dz1
        grads["b1"] = dz1.sum(axis=0)
        self.t += 1                                          # Adam 更新
        for p in self.params:
            g = grads[p]
            self.m[p] = 0.9 * self.m[p] + 0.1 * g
            self.v[p] = 0.999 * self.v[p] + 0.001 * g * g
            m_hat = self.m[p] / (1 - 0.9 ** self.t)
            v_hat = self.v[p] / (1 - 0.999 ** self.t)
            setattr(self, p, getattr(self, p) - lr * m_hat / (np.sqrt(v_hat) + 1e-8))
        return loss

    def predict(self, X):
        return self.forward(X).argmax(axis=1)


def confusion_matrix(y_true, y_pred, classes=10):
    cm = np.zeros((classes, classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def show_sample(x, label, pred):
    chars = " .:-=+*#%@"
    print(f"真实 {label}，预测 {pred}")
    for row in x.reshape(8, 8):
        print("".join(chars[min(int(v * len(chars)), len(chars) - 1)] * 2 for v in row))


def main(epochs: int = 30, batch: int = 64) -> dict:
    X_train, y_train, X_test, y_test = load_dataset()
    print(f"训练集 {len(y_train)}，测试集 {len(y_test)}，特征 {X_train.shape[1]} 维")
    net = BPNetwork()
    rng = np.random.default_rng(1)
    for epoch in range(1, epochs + 1):
        idx = rng.permutation(len(y_train))
        losses = [net.train_batch(X_train[idx[i:i + batch]], y_train[idx[i:i + batch]])
                  for i in range(0, len(y_train), batch)]
        if epoch % 5 == 0 or epoch == 1:
            acc = (net.predict(X_test) == y_test).mean()
            print(f"epoch {epoch:2d}  loss {np.mean(losses):.4f}  测试准确率 {acc:.4f}")
    pred = net.predict(X_test)
    acc = float((pred == y_test).mean())
    cm = confusion_matrix(y_test, pred)
    print(f"\n最终测试准确率：{acc:.4f}（{int(acc * len(y_test))}/{len(y_test)}）")
    print("混淆矩阵（行=真实，列=预测）：")
    print(cm)
    show_sample(X_test[0], y_test[0], pred[0])
    OUT.mkdir(exist_ok=True)
    metrics = {"test_accuracy": round(acc, 4), "train_size": len(y_train),
               "test_size": len(y_test), "epochs": epochs,
               "confusion_matrix": cm.tolist()}
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print("指标已保存 output/metrics.json")
    return metrics


if __name__ == "__main__":
    main()
