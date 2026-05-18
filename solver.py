import torch
import torch.nn as nn
import torch.optim as optim
import os
import time
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter  # [新增] TensorBoard
from utils.metrics import Metrics


class Trainer:
    def __init__(self, model, train_loader, val_loader, config, class_weights=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = torch.device(config['device'] if torch.cuda.is_available() else "cpu")

        # 移动模型
        self.model.to(self.device)

        # Loss & Optimizer
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )

        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config['epochs']
        )

        # [新增] 可视化设置
        time_str = time.strftime("%Y%m%d-%H%M%S")
        exp_name = config.get('experiment_name', 'experiment')
        self.log_dir = os.path.join("experiments", "logs", f"{exp_name}_{time_str}")
        self.ckpt_dir = os.path.join("experiments", "checkpoints")
        self.plot_path = os.path.join(self.log_dir, "training_curves.png")

        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)

        # 初始化 TensorBoard Writer
        self.writer = SummaryWriter(log_dir=self.log_dir)
        print(f"[*] TensorBoard Logging to: {self.log_dir}")
        print(f"    (Run 'tensorboard --logdir=experiments/logs' to view)")

        # 记录历史数据用于 Matplotlib 绘图
        self.history = {
            'train_loss': [], 'val_loss': [],
            'val_acc': [], 'val_f1': []
        }

        # 状态控制
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.ckpt_path = os.path.join(self.ckpt_dir, f"{exp_name}_best.pth")

    def train_one_epoch(self, epoch_idx):
        self.model.train()
        running_loss = 0.0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch_idx + 1}/{self.config['epochs']} [Train]")

        for i, batch in enumerate(pbar):
            # 解包数据
            inputs = [x.to(self.device) for x in batch[:-1]]
            target = batch[-1].to(self.device)

            self.optimizer.zero_grad()

            # Forward
            outputs = self.model(*inputs)
            loss = self.criterion(outputs, target)

            # Backward
            loss.backward()

            # [关键] 梯度裁剪 (防止梯度爆炸)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

            # [新增] 记录每个 Step 的 Loss 到 TensorBoard (可选)
            # global_step = epoch_idx * len(self.train_loader) + i
            # self.writer.add_scalar('Train/Batch_Loss', loss.item(), global_step)

        epoch_loss = running_loss / len(self.train_loader)
        self.history['train_loss'].append(epoch_loss)
        return epoch_loss

    def validate(self):
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="[Valid]", leave=False):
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

    def draw_curves(self):
        """
        使用 Matplotlib 绘制并保存训练曲线
        """
        epochs = range(1, len(self.history['train_loss']) + 1)

        plt.figure(figsize=(12, 5))

        # Loss 曲线
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.history['train_loss'], 'b-', label='Train Loss')
        plt.plot(epochs, self.history['val_loss'], 'r-', label='Val Loss')
        plt.title('Loss Curve')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        # Metrics 曲线
        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.history['val_acc'], 'g-', label='Val Accuracy')
        plt.plot(epochs, self.history['val_f1'], 'm-', label='Val F1')
        plt.title('Validation Metrics')
        plt.xlabel('Epochs')
        plt.ylabel('Score')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig(self.plot_path)
        plt.close()  # 关闭画布，防止内存泄漏

    def run(self):
        print(f"Starting training on {self.device}...")
        start_time = time.time()

        for epoch in range(self.config['epochs']):
            train_loss = self.train_one_epoch(epoch)
            val_loss, val_metrics = self.validate()
            self.scheduler.step()

            # [新增] 写入 TensorBoard
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Valid', val_loss, epoch)
            self.writer.add_scalar('Metric/Accuracy', val_metrics['acc'], epoch)
            self.writer.add_scalar('Metric/F1_Score', val_metrics['f1'], epoch)
            self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)

            # [新增] 更新本地 Plot 图片
            self.draw_curves()

            # 打印日志
            print(
                f"Epoch {epoch + 1} | Loss: {train_loss:.4f} / {val_loss:.4f} | Acc: {val_metrics['acc']:.2%} | LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            # Early Stopping & Checkpointing
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                torch.save(self.model.state_dict(), self.ckpt_path)
                print(f"  [*] Best saved -> {self.ckpt_path}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config['patience']:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        self.writer.close()
        total_time = time.time() - start_time
        print(f"Training finished in {total_time / 60:.1f} minutes.")
        print(f"Training plots saved to: {self.plot_path}")
        return self.ckpt_path