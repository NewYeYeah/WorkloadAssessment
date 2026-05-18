import torch
import torch.nn as nn

# [关键] 确保文件名与这里导入的一致
# 如果文件名是 temporal_rnn.py，请改为 from .encoders.rnn import TemporalEncoder
from .encoders.eegnet import EEGNet
from .encoders.physio_cnn import PhysioCNN
from .encoders.temporal_rnn import TemporalEncoder
from .layers.attention import SEBlock


class CognitiveLoadModel(nn.Module):
    def __init__(self, config):
        super(CognitiveLoadModel, self).__init__()

        # --- 1. 生理分支 (Lightweight) ---
        # EEGNet (内部参数由 yaml 的 eeg_F1, eeg_F2 控制，无需改代码，只需改 yaml)
        self.eeg_encoder = EEGNet(config)
        eeg_out_dim = self.eeg_encoder.get_output_dim()

        # ECG/EMG (读取 physio_base)
        physio_chans = config.get('physio_channels', 1)
        physio_base = config.get('physio_base', 4)  # [修改] 默认为 4

        self.ecg_encoder = PhysioCNN(input_channels=physio_chans, base_filters=physio_base)
        self.emg_encoder = PhysioCNN(input_channels=physio_chans, base_filters=physio_base)

        # 输出维度 = base * 4
        physio_out_dim = physio_base * 4

        # --- 2. 行为分支 (Lightweight RNN) ---
        veh_dim = config.get('veh_feats', 4)
        eye_dim = config.get('eye_feats', 3)
        rnn_hidden = config.get('rnn_hidden', 16)  # [修改] 默认为 16
        rnn_layers = config.get('rnn_layers', 1)  # [修改] 默认为 1

        # TemporalEncoder 需要在 init 中支持 num_layers (见下方步骤 5)
        self.veh_encoder = TemporalEncoder(input_size=veh_dim, hidden_size=rnn_hidden, num_layers=rnn_layers)
        self.eye_encoder = TemporalEncoder(input_size=eye_dim, hidden_size=rnn_hidden, num_layers=rnn_layers)

        temp_out_dim = rnn_hidden

        # --- 3. 融合 ---
        self.total_fusion_dim = eeg_out_dim + (physio_out_dim * 2) + (temp_out_dim * 2)

        # 减少 Attention 的参数
        self.attention = SEBlock(channel=self.total_fusion_dim, reduction=4)  # reduction 可以小一点

        # --- 4. 分类器 (Lightweight) ---
        num_classes = config.get('num_classes', 3)
        self.classifier = nn.Sequential(
            nn.Linear(self.total_fusion_dim, 64),  # [减少] 128 -> 64
            nn.ReLU(),
            nn.Dropout(config.get('dropout_rate', 0.5)),
            nn.Linear(64, num_classes)
        )

    def forward(self, x_eeg, x_ecg, x_emg, x_veh, x_eye):
        # Feature Extraction
        f_eeg = self.eeg_encoder(x_eeg)
        f_ecg = self.ecg_encoder(x_ecg)
        f_emg = self.emg_encoder(x_emg)
        f_veh = self.veh_encoder(x_veh)
        f_eye = self.eye_encoder(x_eye)

        # Fusion
        fused = torch.cat([f_eeg, f_ecg, f_emg, f_veh, f_eye], dim=1)
        weighted_fusion = self.attention(fused)
        output = self.classifier(weighted_fusion)

        return output
