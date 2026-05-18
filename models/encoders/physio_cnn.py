import torch
import torch.nn as nn


class PhysioCNN(nn.Module):
    def __init__(self, input_channels=1, base_filters=16, kernel_size=15, dropout=0.3):
        """
        1D CNN for ECG/EMG signal feature extraction.
        Args:
            input_channels: 输入通道数
            base_filters: [关键修复] 必须包含此参数
            kernel_size: 卷积核大小
            dropout: Dropout 比率
        """
        super(PhysioCNN, self).__init__()

        self.net = nn.Sequential(
            # Layer 1
            nn.Conv1d(input_channels, base_filters, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(base_filters),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),

            # Layer 2
            nn.Conv1d(base_filters, base_filters * 2, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(base_filters * 2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),

            # Layer 3
            nn.Conv1d(base_filters * 2, base_filters * 4, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(base_filters * 4),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)  # Global Average Pooling -> (Batch, Filters*4, 1)
        )

        # 记录输出维度，方便 Fusion 层计算
        self.output_dim = base_filters * 4

    def forward(self, x):
        # Input shape: (Batch, Channels, Length)
        if x.dim() == 2:
            x = x.unsqueeze(1)

        x = self.net(x)
        return x.flatten(start_dim=1)

    def get_output_dim(self):
        return self.output_dim