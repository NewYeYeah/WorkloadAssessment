# saver.py

import torch
import torch.nn as nn
import torch.optim as optim
import os
import time
from tqdm import tqdm
from utils.metrics import Metrics


class Trainer:
    def __init__(self, model, train_loader, val_loader, config, class_weights=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = torch.device(config['device'] if torch.cuda.is_available() else "cpu")

        # 将模型移动到设备
        self.model.to(self.device)

        # 损失函数 (处理类别不平衡)
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config['epochs']
        )

        # 状态记录
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

        # 模型保存路径
        os.makedirs("experiments/checkpoints", exist_ok=True)
        self.ckpt_path = os.path.join("experiments/checkpoints", f"{config['experiment_name']}_best.pth")

    def train_one_epoch(self, epoch_idx):
        self.model.train()
        running_loss = 0.0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch_idx + 1}/{self.config['epochs']} [Train]")

        for batch in pbar:
            # 解包数据 (对应 Loader 返回的顺序)
            # x_eeg, x_ecg, x_emg, x_veh, x_eye, y
            inputs = [x.to(self.device) for x in batch[:-1]]
            target = batch[-1].to(self.device)

            self.optimizer.zero_grad()

            # Forward
            outputs = self.model(*inputs)
            loss = self.criterion(outputs, target)

            # Backward
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        epoch_loss = running_loss / len(self.train_loader)
        self.history['train_loss'].append(epoch_loss)
        return epoch_loss

    def validate(self):
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="[Valid]"):
                inputs = [x.to(self.device) for x in batch[:-1]]
                target = batch[-1].to(self.device)

                outputs = self.model(*inputs)
                loss = self.criterion(outputs, target)

                running_loss += loss.item()
                all_preds.append(outputs)
                all_targets.append(target)

        val_loss = running_loss / len(self.val_loader)

        # 计算指标
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        metrics = Metrics.calculate(all_targets, all_preds)

        self.history['val_loss'].append(val_loss)
        self.history['val_acc'].append(metrics['acc'])
        self.history['val_f1'].append(metrics['f1'])

        return val_loss, metrics

    def run(self):
        print(f"Starting training on {self.device}...")
        start_time = time.time()

        for epoch in range(self.config['epochs']):
            train_loss = self.train_one_epoch(epoch)
            val_loss, val_metrics = self.validate()
            self.scheduler.step()

            # 打印日志
            print(f"Epoch {epoch + 1} Summary:")
            print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            print(f"  Val Acc: {val_metrics['acc']:.2%} | F1: {val_metrics['f1']:.4f}")
            print(f"  Val Top-2 Acc: {val_metrics['top2_acc']:.2%} | Loose Acc: {val_metrics['loose_acc']:.2%}")

            # Early Stopping & Checkpointing
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                torch.save(self.model.state_dict(), self.ckpt_path)
                print(f"  [*] Best model saved to {self.ckpt_path}")
            else:
                self.patience_counter += 1
                print(f"  [!] No improvement. Patience: {self.patience_counter}/{self.config['patience']}")

            if self.patience_counter >= self.config['patience']:
                print("Early stopping triggered.")
                break

        total_time = time.time() - start_time
        print(f"Training finished in {total_time / 60:.1f} minutes.")
        return self.ckpt_path