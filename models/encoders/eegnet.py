import torch
import torch.nn as nn


class EEGNet(nn.Module):
    def __init__(self, config):
        """
        EEGNet v4 implementation
        接受 config 字典作为参数
        """
        super(EEGNet, self).__init__()

        # 从 config 字典中安全读取参数，如果没有则使用默认值
        self.Chans = config.get('eeg_chans', 32)
        self.Samples = config.get('eeg_len', 1280)
        self.dropoutRate = config.get('dropout_rate', 0.5)

        # 核心超参数 (对应论文标准设置)
        self.kernLength = config.get('kernel_length', 64)  # 对应采样率的一半，256Hz -> 128 or 64
        self.F1 = config.get('F1', 8)
        self.D = config.get('D', 2)
        self.F2 = config.get('F2', 16)

        # Block 1: Temporal Convolution
        self.conv1 = nn.Conv2d(1, self.F1, (1, self.kernLength), padding=(0, self.kernLength // 2), bias=False)
        self.batchnorm1 = nn.BatchNorm2d(self.F1, False)

        # Block 1: Depthwise Convolution (Spatial Filter)
        self.conv2 = nn.Conv2d(self.F1, self.F1 * self.D, (self.Chans, 1), groups=self.F1, bias=False)
        self.batchnorm2 = nn.BatchNorm2d(self.F1 * self.D, False)
        self.activation = nn.ELU()
        self.avg_pool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(self.dropoutRate)

        # Block 2: Separable Convolution
        self.conv3 = nn.Conv2d(self.F1 * self.D, self.F1 * self.D, (1, 16), padding=(0, 8), groups=self.F1 * self.D,
                               bias=False)
        self.conv4 = nn.Conv2d(self.F1 * self.D, self.F2, (1, 1), bias=False)
        self.batchnorm3 = nn.BatchNorm2d(self.F2, False)
        self.avg_pool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(self.dropoutRate)

    def forward(self, x):
        # Input shape: (Batch, 1, Chans, Samples)
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.conv2(x)
        x = self.batchnorm2(x)
        x = self.activation(x)
        x = self.avg_pool1(x)
        x = self.dropout1(x)

        x = self.conv3(x)
        x = self.conv4(x)
        x = self.batchnorm3(x)
        x = self.activation(x)
        x = self.avg_pool2(x)
        x = self.dropout2(x)

        return x.flatten(start_dim=1)

    def get_output_dim(self):
        # 动态计算输出维度
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.Chans, self.Samples)
            out = self.forward(dummy)
            return out.shape[1]