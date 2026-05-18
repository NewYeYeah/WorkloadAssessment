from dataclasses import dataclass


@dataclass
class ModelConfig:
    # EEG Params
    eeg_channels: int = 32
    eeg_time_points: int = 1280  # 256Hz * 5s
    eeg_kernels: int = 8  # F1 in EEGNet

    # Physio Params (ECG/EMG)
    physio_channels: int = 1
    physio_length: int = 1280

    # Vehicle/Eye Params
    veh_features: int = 4
    eye_features: int = 3
    rnn_hidden_dim: int = 64

    # Fusion Params
    num_classes: int = 5  # 1-5分
    fusion_dim: int = 128  # 融合后的全连接层维度
    dropout: float = 0.5