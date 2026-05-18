# utils/metrics.py

import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


class Metrics:
    @staticmethod
    def calculate(y_true, y_pred_logits):
        """
        计算综合指标
        y_true: (N,) tensor
        y_pred_logits: (N, C) tensor
        """
        # 转为 CPU numpy
        y_true = y_true.detach().cpu().numpy()
        probs = torch.softmax(y_pred_logits, dim=1).detach().cpu().numpy()
        y_pred = np.argmax(probs, axis=1)

        # 1. Standard Metrics
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='weighted')  # 考虑不平衡

        # 2. Top-2 Accuracy (Off-by-one Accuracy)
        # 如果真实值是 3，预测 2, 3, 4 都算对
        # argsort 返回从小到大的索引，取最后两个即为 Top-2
        top2_preds = np.argsort(probs, axis=1)[:, -2:]
        top2_correct = [1 if y in pred_set else 0 for y, pred_set in zip(y_true, top2_preds)]
        top2_acc = np.mean(top2_correct)

        # 3. Off-by-one Accuracy (严格定义的相邻容忍)
        # 预测值与真实值差的绝对值 <= 1 算对
        diff = np.abs(y_true - y_pred)
        off_by_one_acc = np.mean(diff <= 1)

        return {
            "acc": acc,
            "f1": f1,
            "top2_acc": top2_acc,
            "loose_acc": off_by_one_acc  # 宽松准确率
        }

    @staticmethod
    def get_cm(y_true, y_pred_logits):
        y_true = y_true.detach().cpu().numpy()
        y_pred = torch.argmax(y_pred_logits, dim=1).detach().cpu().numpy()
        return confusion_matrix(y_true, y_pred)