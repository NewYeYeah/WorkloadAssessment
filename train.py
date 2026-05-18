import os
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset

from data.loader import DeepDriverDataset
from models.fusion import CognitiveLoadModel  # 确保引用路径正确
from solver import Trainer

# ==========================================
# [配置区域] 标签映射逻辑
# ==========================================
# 定义 1-5 分如何映射到 0, 1, 2 (Low, Mid, High)
# 方案: 1,2 -> 0 (Low); 3 -> 1 (Mid); 4,5 -> 2 (High)
LABEL_MAPPING = {
    1: 0,
    2: 0,
    3: 1,
    4: 1,
    5: 1
}


# ==========================================

def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def calculate_class_weights(dataset, indices, label_map, num_classes=3):
    """
    根据映射后的标签计算权重
    """
    # 提取原始标签
    raw_labels = dataset.meta.iloc[indices]['label'].values

    # 1. 过滤无效标签 (<=0)
    valid_mask = raw_labels > 0
    raw_labels = raw_labels[valid_mask]

    if len(raw_labels) == 0:
        raise ValueError("No valid labels found!")

    # 2. [核心] 应用映射
    mapped_labels = np.array([label_map[l] for l in raw_labels])

    # 3. 统计
    counts = np.bincount(mapped_labels, minlength=num_classes)

    total = len(mapped_labels)
    safe_counts = counts.copy()
    safe_counts[safe_counts == 0] = 1

    weights = total / (num_classes * safe_counts)
    weights[counts == 0] = 0.0

    print("\n[Class Balance Report (Mapped)]")
    class_names = ["Low", "Mid", "High"] if num_classes == 3 else [str(i) for i in range(num_classes)]
    for i, c in enumerate(counts):
        name = class_names[i] if i < len(class_names) else str(i)
        print(f"  Class {i} ({name}): {c} samples (Weight: {weights[i]:.2f})")

    return torch.FloatTensor(weights)


def split_data(dataset, config):
    """
    数据划分逻辑 (支持 random 和 subject_fixed)
    """
    strategy = config.get('split_strategy', 'random')
    df_meta = dataset.meta

    if strategy == 'random':
        total_len = len(dataset)
        ratios = config.get('split_ratios', [0.8, 0.1, 0.1])

        train_len = int(total_len * ratios[0])
        val_len = int(total_len * ratios[1])

        # 固定随机种子保证可复现
        g = torch.Generator().manual_seed(42)
        all_indices = torch.randperm(total_len, generator=g).tolist()

        train_idx = all_indices[:train_len]
        val_idx = all_indices[train_len: train_len + val_len]
        test_idx = all_indices[train_len + val_len:]

        print(f"\n[Data Split: Random] Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
        return train_idx, val_idx, test_idx

    elif strategy == 'subject_fixed':
        subjects = sorted(df_meta['subject'].unique())
        # ... (保留你之前的 subject_fixed 逻辑)
        # 简单起见这里省略，如有需要请保留之前的代码块
        pass

    return [], [], []


def main():
    # 1. 加载配置
    config = load_config("configs/train_config.yaml")

    # 强制检查 num_classes 是否匹配
    if config['num_classes'] != 3:
        print(f"[Warning] Config num_classes is {config['num_classes']}, but mapping expects 3. Overwriting to 3.")
        config['num_classes'] = 3

    # 2. 加载数据集 (传入 Mapping)
    meta_path = "data/processed/metadata.csv"
    full_dataset = DeepDriverDataset(meta_path, label_map=LABEL_MAPPING)

    # 3. 划分数据
    train_idx, val_idx, test_idx = split_data(full_dataset, config)

    # 4. 过滤无效数据 (Label 0)
    # 注意：filter 逻辑需要针对 raw label 进行
    def filter_indices(indices):
        valid = []
        for i in indices:
            if full_dataset.meta.iloc[i]['label'] > 0:
                valid.append(i)
        return valid

    train_idx = filter_indices(train_idx)
    val_idx = filter_indices(val_idx)
    test_idx = filter_indices(test_idx)

    if len(train_idx) == 0:
        raise ValueError("Train set empty!")

    # 5. DataLoaders
    train_ds_obj = DeepDriverDataset(meta_path, label_map=LABEL_MAPPING, config=config, is_train=True)
    train_ds = Subset(train_ds_obj, train_idx)

    # 验证/测试集：关闭增强 (is_train=False)
    val_test_ds_obj = DeepDriverDataset(meta_path, label_map=LABEL_MAPPING, config=config, is_train=False)
    val_ds = Subset(val_test_ds_obj, val_idx)
    test_ds = Subset(val_test_ds_obj, test_idx)  # 如果有

    train_loader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True,
                              num_workers=config['num_workers'])
    val_loader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=False, num_workers=config['num_workers'])

    # 6. 计算权重 (传入 Mapping)
    class_weights = calculate_class_weights(full_dataset, train_idx, LABEL_MAPPING, num_classes=3)

    # 7. 模型初始化
    print("\nInitializing Model...")
    model = CognitiveLoadModel(config)

    # 8. 训练
    trainer = Trainer(model, train_loader, val_loader, config, class_weights)
    best_model_path = trainer.run()

    # 9. 测试
    if len(test_idx) > 0:
        print("\nRunning Test...")
        model.load_state_dict(torch.load(best_model_path))
        test_loader = DataLoader(Subset(full_dataset, test_idx), batch_size=config['batch_size'], shuffle=False)
        trainer.val_loader = test_loader
        _, metrics = trainer.validate()
        print(f"Test Acc: {metrics['acc']:.2%}, F1: {metrics['f1']:.4f}")


if __name__ == "__main__":
    main()