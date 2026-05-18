import torch
import torch.nn as nn

class TemporalEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        """
        支持可配置层数的轻量级 LSTM
        """
        super(TemporalEncoder, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0 # 只有多层才需要 dropout
        )

    def forward(self, x):
        # LSTM output: (out, (h_n, c_n))
        _, (h_n, _) = self.lstm(x)
        return h_n[-1]  # 取最后一层的最后一个时间步
