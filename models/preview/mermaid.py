import subprocess
import os
import tempfile

# 1. 定义路径
# Mermaid CLI 命令脚本的绝对路径 (你之前找到的)
MMDC_PATH = r"C:\Users\ShaoCheng\AppData\Roaming\npm\mmdc.cmd"

# Node.js 的安装目录 (这是默认安装位置，通常无需修改)
# 如果你的 Node 安装在别处，请修改这里
NODE_INSTALL_DIR = r"C:\Program Files\nodejs"

# 这里是你的 Mermaid 代码字符串
mermaid_code = """
graph LR
    subgraph "1. Input Modalities (10s Window)"
        EEG_In[("EEG Input<br/>(Batch x 1 x 32 x 2560)")]
        ECG_In[("ECG Input<br/>(Batch x 1 x 2560)")]
        EMG_In[("EMG Input<br/>(Batch x 1 x 2560)")]
        Veh_In[("Vehicle Input<br/>(Batch x 200 x 4)")]
        Eye_In[("Eye Input<br/>(Batch x 500 x 3)")]
    end

    subgraph "2. EEG Branch (EEGNet V4 Lightweight)"
        direction TB
        EEG_B1["Block 1:<br/>TempConv2d (F1=4)<br/>DepthwiseConv2d (D=2)<br/>ELU, AvgPool(1,4), Drop(0.6)"]
        EEG_B2["Block 2:<br/>SeparableConv2d (F2=8)<br/>ELU, AvgPool(1,8), Drop(0.6)"]
        EEG_Flat["Flatten"]
        EEG_Feat[/"EEG Feature Vector<br/>(640-dim)"/]

        EEG_In --> EEG_B1
        EEG_B1 -- "(8, 1, 640)" --> EEG_B2
        EEG_B2 -- "(8, 1, 80)" --> EEG_Flat
        EEG_Flat --> EEG_Feat
    end

    subgraph "3. Physio Branch (Parallel PhysioCNNs)"
        direction TB
        subgraph "ECG Path"
            ECG_CNN1["Conv1d(4, k=15) -> Pool(2)"]
            ECG_CNN2["Conv1d(8, k=15) -> Pool(2)"]
            ECG_CNN3["Conv1d(16, k=15) -> AdaptAvgPool(1)"]
            ECG_Flat["Flatten"]
            ECG_Feat[/"ECG Feature Vector<br/>(16-dim)"/]

            ECG_In --> ECG_CNN1
            ECG_CNN1 --> ECG_CNN2
            ECG_CNN2 --> ECG_CNN3
            ECG_CNN3 --> ECG_Flat --> ECG_Feat
        end
        subgraph "EMG Path"
            EMG_CNN1["Conv1d(4, k=15) -> Pool(2)"]
            EMG_CNN2["Conv1d(8, k=15) -> Pool(2)"]
            EMG_CNN3["Conv1d(16, k=15) -> AdaptAvgPool(1)"]
            EMG_Flat["Flatten"]
            EMG_Feat[/"EMG Feature Vector<br/>(16-dim)"/]

            EMG_In --> EMG_CNN1
            EMG_CNN1 --> EMG_CNN2
            EMG_CNN2 --> EMG_CNN3
            EMG_CNN3 --> EMG_Flat --> EMG_Feat
        end
    end

    subgraph "4. Temporal Branch (Parallel LSTMs)"
        direction TB
        subgraph "Vehicle Path"
            Veh_LSTM["LSTM (hidden=16, layers=1)"]
            Veh_Last["Select Last State (h_n[-1])"]
            Veh_Feat[/"Veh Feature Vector<br/>(16-dim)"/]

            Veh_In --> Veh_LSTM --> Veh_Last --> Veh_Feat
        end
        subgraph "Eye Path"
            Eye_LSTM["LSTM (hidden=16, layers=1)"]
            Eye_Last["Select Last State (h_n[-1])"]
            Eye_Feat[/"Eye Feature Vector<br/>(16-dim)"/]

            Eye_In --> Eye_LSTM --> Eye_Last --> Eye_Feat
        end
    end

    subgraph "5. Fusion & Classifier"
        direction TB
        Concat[/"Concatenation<br/>[640+16+16+16+16]"\]
        Fused_Feat[/"Fused Feature Vector<br/>(704-dim)"/]

        subgraph "Attention (SE-Block)"
            SE_Excite["Excitation MLP:<br/>Linear(704->176) -> ReLU -> Linear(176->704) -> Sigmoid"]
            SE_Reweight["Reweight (Element-wise Multiply)"]
        end

        Weighted_Feat[/"Weighted Feature Vector<br/>(704-dim)"/]

        subgraph "Classifier MLP"
            FC1["FC (704 -> 64)"]
            ReLU_Drop["ReLU + Drop(0.6)"]
            FC2["FC (64 -> 3)"]
        end

        Output_Logits[("Output Logits<br/>(3 classes)")]
        Final_Classes(["Low / Mid / High"])

        EEG_Feat --> Concat
        ECG_Feat --> Concat
        EMG_Feat --> Concat
        Veh_Feat --> Concat
        Eye_Feat --> Concat

        Concat --> Fused_Feat
        Fused_Feat --> SE_Excite
        SE_Excite -- "Attention Weights" --> SE_Reweight
        Fused_Feat --> SE_Reweight
        SE_Reweight --> Weighted_Feat

        Weighted_Feat --> FC1 --> ReLU_Drop --> FC2
        FC2 --> Output_Logits --> Final_Classes
    end

    style EEG_B1 fill:#d4edda,stroke:#28a745
    style EEG_B2 fill:#d4edda,stroke:#28a745
    style ECG_CNN1 fill:#d1ecf1,stroke:#17a2b8
    style ECG_CNN2 fill:#d1ecf1,stroke:#17a2b8
    style ECG_CNN3 fill:#d1ecf1,stroke:#17a2b8
    style EMG_CNN1 fill:#d1ecf1,stroke:#17a2b8
    style EMG_CNN2 fill:#d1ecf1,stroke:#17a2b8
    style EMG_CNN3 fill:#d1ecf1,stroke:#17a2b8
    style Veh_LSTM fill:#fff3cd,stroke:#ffc107
    style Eye_LSTM fill:#fff3cd,stroke:#ffc107
    style Concat fill:#e2e3e5,stroke:#343a40,shape:trapezium
    style SE_Excite fill:#f8d7da,stroke:#dc3545
    style FC1 fill:#f8d7da,stroke:#dc3545
    style FC2 fill:#f8d7da,stroke:#dc3545
    style Output_Logits fill:#f8d7da,stroke:#dc3545
"""


def generate_mermaid_pdf(mermaid_content, output_filename="chart.pdf"):
    # 检查 mmdc 可执行文件是否存在
    if not os.path.exists(MMDC_PATH):
        print(f"错误: 在以下路径未找到 mmdc 命令:\n{MMDC_PATH}")
        return False

    # 检查 Node 安装目录是否存在
    if not os.path.exists(NODE_INSTALL_DIR):
        print(f"警告: 未找到默认的 Node安装目录: {NODE_INSTALL_DIR}")
        print("如果后续运行失败，请确认您的 Node.js 安装位置并修改脚本中的 NODE_INSTALL_DIR。")

    # 创建临时文件
    with tempfile.NamedTemporaryFile(mode='w+', suffix='.mmd', delete=False, encoding='utf-8') as temp_mmd:
        temp_mmd.write(mermaid_content)
        temp_mmd_path = temp_mmd.name

    try:
        print(f"正在生成 PDF: {output_filename} ...")

        # 2. 准备环境变量
        # 复制当前环境变量
        my_env = os.environ.copy()
        # 将 Node 的安装目录临时加到 PATH 的最前面，确保能找到 node.exe
        my_env["PATH"] = NODE_INSTALL_DIR + os.pathsep + my_env["PATH"]

        command = [
            MMDC_PATH,
            "-i", temp_mmd_path,
            "-o", output_filename,
            "-b", "white"
        ]

        # 3. 执行命令，传入修改后的环境变量 env=my_env
        # 在 Windows 上调用 .cmd 文件，有时需要 shell=True
        subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=my_env, shell=True)

        print(f"成功！PDF 已保存至: {os.path.abspath(output_filename)}")
        return True

    except subprocess.CalledProcessError as e:
        print(f"生成 PDF 失败。错误代码: {e.returncode}")
        # 4. 尝试使用中文编码解码错误信息，解决乱码问题
        try:
            error_msg = e.stderr.decode('cp936')
        except UnicodeDecodeError:
            error_msg = e.stderr.decode('utf-8', errors='ignore')

        print(f"错误信息:\n{error_msg}")
        return False
    finally:
        if os.path.exists(temp_mmd_path):
            os.remove(temp_mmd_path)


if __name__ == '__main__':
    # 确保输出文件名以 .pdf 结尾
    generate_mermaid_pdf(mermaid_code, "DeepDriver_Structure.pdf")