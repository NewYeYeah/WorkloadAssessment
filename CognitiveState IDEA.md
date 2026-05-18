# Human State Prediction via Hidden & Explicit Human States

本项目尝试通过**显式人类状态（Explicit Human State, EHS）**与**隐式人类状态（Hidden Human State, HHS）**的联合建模，更好地预测目标认知状态 `Cog`（例如信任水平、认知负荷等级等）。

---

## 1. 基本想法

传统做法往往直接学习

$$
P(\text{Cog} \mid \text{EHS})
$$
即：仅根据可观测的显式状态（行为表现、主观量表打分等）预测认知状态。  
在多源生理数据场景下，这种做法会丢失大量隐含的连续状态信息。

为此，我们显式地建模**完整人类状态的联合分布**
$$
P(\text{Cog}, \text{HHS}, \text{EHS}),
$$
其中：

- **Cog**：目标认知状态（Cognitive State），预测对象；
- **HHS**：隐式人类状态（Hidden Human State），由多源生理信号隐式编码的连续/高维状态；
- **EHS**：显式人类状态（Explicit Human State），包括行为特征、自评量表、任务标签等可观测变量；
- **Human State**：记为 \((\text{HHS}, \text{EHS})\)。

目标是：在观测到 EHS 后，更准确地估计认知状态的后验分布 $P(\text{Cog} \mid \text{EHS})$。

---

## 2. 概率建模与公式推导

### 2.1 联合分布与边缘化

假设我们可以建立联合分布

$$
P(\text{Cog}, \text{HHS}, \text{EHS}).
$$
根据全概率公式，对隐变量 HHS 进行边缘化，可得：

$$
P(\text{Cog} \mid \text{EHS})
= \sum_{h} P(\text{Cog}, \text{HHS}=h \mid \text{EHS})
= \sum_{h} P(\text{Cog} \mid \text{HHS}=h, \text{EHS}) \, P(\text{HHS}=h \mid \text{EHS}),
$$
若 HHS 为连续变量，则对应为积分形式：

$$
P(\text{Cog} \mid \text{EHS})
= \int P(\text{Cog} \mid \text{HHS}=h, \text{EHS}) \,
       p(\text{HHS}=h \mid \text{EHS}) \, \mathrm{d}h.
$$
用数学期望记法，更紧凑地写为：

$$
P(\text{Cog} \mid \text{EHS})
= \mathbb{E}_{\text{HHS} \sim P(\cdot \mid \text{EHS})}
\big[\, P(\text{Cog} \mid \text{HHS}, \text{EHS}) \,\big]
$$
**直观解释**：  
在给定显式状态 EHS 的情况下，我们对所有可能的隐式状态 HHS 进行加权平均；权重由$P(\text{HHS} \mid \text{EHS})$决定。这样，模型不仅使用了显式特征，也利用了生理信号中蕴含的隐含状态结构。

---

### 2.2 HHS–EHS 强相关假设与近似

在多源生理数据场景下，往往可以合理假设：

> **假设 1（强相关性）**：  
> 隐式状态 HHS 与显式状态 EHS 强相关，即 $P(\text{HHS} \mid \text{EHS})$ 分布较“窄”。

在该假设下，我们可以用条件期望来代表“典型的”隐式状态：

$$
\bar{\text{HHS}}(\text{EHS}) 
= \mathbb{E}(\text{HHS} \mid \text{EHS}),
$$
进一步，用这一代表值近似代替积分（或求和），得到：

$$
P(\text{Cog} \mid \text{EHS})
\approx P(\text{Cog} \mid \text{EHS}, \bar{\text{HHS}}(\text{EHS})).
$$
或者，

$$
P(\text{Cog} \mid \text{EHS})
= P\big(\text{Cog} \mid \text{EHS}, \text{HHS} = \mathbb{E}[\text{HHS} \mid \text{EHS}] \big)
$$
即：

$$
P(\text{Cog} \mid \text{EHS})
= P\big(\text{Cog} \mid \text{EHS}, \text{HHS}\mid \text{EHS} \big),
$$
这里的 $\text{HHS}\mid\text{EHS}$ 可以理解为“在给定 EHS 时的典型隐式状态”。

**直观解释**：  

- 真正严格的做法是对整个位于$P(\text{HHS} \mid \text{EHS})$下的分布进行积分；  
- 在 HHS–EHS 强相关时，这个分布高度集中，可以用一个代表性点$\bar{\text{HHS}}(\text{EHS})$来近似；  
- 因此，在实际建模时，只需在网络输入中同时加入 EHS 与“估计的 HHS”，即可近似实现对完整联合分布的利用。

---



## 3. 模型架构：HHS–EHS 联合建模与泛化

### 3.1 输入模态与符号约定

- 多源生理信号（EEG, ET 原始时间序列等）：
  $$
  X_{\text{phys}} \quad (\text{EEG, 原始眼动轨迹等})
  $$
  
- 显式人类状态输入（Explicit Human State, EHS）：
  $$
  X_{\text{EHS}}
  $$
  包括：
  
  - 由眼动/操作行为汇总得到的显式特征（注视点分布、切换频率、操作模式等）；
  - 任务相关变量（自动化等级、场景难度、任务类型等）；
  - 可能的主观量表（显式信任评分、工作负荷评分等）。
  
- 目标认知状态：
  $$
  \text{Cog} \in \mathcal{Y}
  $$
  信任、认知负荷状态。

- 隐式人类状态（Hidden Human State, HHS）：
  $$
  \text{HHS} = f_{\theta}(X_{\text{phys}}, X_{\text{EHS}}),
  $$
  
  在实现中通过神经网络编码器得到对应的特征向量。

记

- $F_{\text{HHS}}$ 为 HHS 特征表示；
- $F_{\text{EHS}}$ 为 EHS 特征表示；
- $F_{\text{HS}} = \text{concat}(F_{\text{HHS}}, F_{\text{EHS}})$为整体 Human State 表征。

---

### 3.2 Model 1：全信息条件下的联合建模

**目标**：在 EEG + 眼动等生理信号**全部可用时**，学习最优的
$$
P(\text{Cog} \mid \text{HHS}, \text{EHS})
$$

并得到高质量的隐式状态特征表示 \(F_{\text{HHS}}\)，为后续“只用 EHS 也能泛化”的模型打基础。

**结构设计**

1. **HHS 分支（Backbone Network 1）**

   - 输入：多源生理信号 $X_{\text{phys}}$（EEG、原始眼动轨迹等）；
   - 编码网络：未定；
   - 输出：隐式状态特征
     $$
     F_{\text{HHS}} = f_{\text{HHS}}(X_{\text{phys}}).
     $$

2. **EHS 分支（Backbone Network 2）**

   - 输入：显式人类状态输入 $X_{\text{EHS}}$；
   - 编码网络：MLP / Transformer / 时序网络等；
   - 输出：显式状态特征
     $$
     F_{\text{EHS}} = f_{\text{EHS}}(X_{\text{EHS}}).
     $$

3. **HS 特征层与认知状态分类头**

   - 将两路特征拼接得到 Human State 表征：
     $$
     F_{\text{HS}} = \text{concat}(F_{\text{HHS}}, F_{\text{EHS}}).
     $$
   - 通过分类网络（或回归头）预测认知状态：
     $$
     \hat{P}(\text{Cog} \mid X_{\text{phys}}, X_{\text{EHS}})
     = g_{\phi}(F_{\text{HS}}).
     $$

**损失函数**

- 主损失：认知状态的交叉熵（或 MSE）：
  $$
  \mathcal{L}_{\text{Cog}}
  = \mathbb{E}_{(X_{\text{phys}},X_{\text{EHS}},\text{Cog})}
    \big[-\log \hat{P}(\text{Cog} \mid X_{\text{phys}}, X_{\text{EHS}})\big].
  $$

可选地，还可以对 $F_{\text{HHS}}$ 加入正则（如对比学习、时序平滑等），但在本思路中可先保持简单。

在概率意义上，Model 1 直接近似了
$$
P(\text{Cog} \mid \text{HHS}, \text{EHS}),
$$

并通过 encoder 给出隐式状态的特征表示 $F_{\text{HHS}}$。

---

### 3.3 Model 2：仅依赖 EHS 的泛化模型

在许多实际场景中，**EEG/高精度眼动等生理信号并不易于部署**，而任务上下文、粗粒度行为特征等 EHS 更易获取。这时我们希望实现：

$$
P(\text{Cog} \mid \text{EHS}) 
\approx P\big(\text{Cog} \mid \text{EHS}, \text{HHS} = \mathbb{E}[\text{HHS} \mid \text{EHS}]\big),
$$
即用一个“由 EHS 推断出来的典型隐式状态”来替代真实 HHS，从而只依赖 EHS 完成信任预测。

为此，引入 **Network for Generalization**，学习从 EHS 表征到 HHS 表征的映射：

$$
\hat{F}_{\text{HHS}} = f_{\text{G}}(F_{\text{EHS}}),
$$
使之逼近 Model 1 中得到的
$$
F_{\text{HHS}} = f_{\text{HHS}}(X_{\text{phys}}).
$$
**结构设计**

1. **Backbone Network 2（同 Model 1）**

   - 仍然用 $f_{\text{EHS}}$从 $X_{\text{EHS}}$提取特征：
     $$
     F_{\text{EHS}} = f_{\text{EHS}}(X_{\text{EHS}}).
     $$

2. **Network for Generalization**

   - 输入：$F_{\text{EHS}}$；
   - 输出：估计的隐式状态特征
     $$
     \hat{F}_{\text{HHS}} = f_{\text{G}}(F_{\text{EHS}}).
     $$
   - 损失：模仿 Model 1 提供的“教师特征”
     $$
     \mathcal{L}_{\text{HHS-distill}}
     = \mathbb{E}\big[\| \hat{F}_{\text{HHS}} - F_{\text{HHS}} \|_2^2\big]
     $$

3. **仅 EHS 情况下的预测**

   构造新的 HS 表征：
   $$
   \tilde{F}_{\text{HS}}
   = \text{concat}(\hat{F}_{\text{HHS}}, F_{\text{EHS}}),
   $$
   并复用 Model 1 中的分类头或其 fine-tuned 版本：
   $$
   \hat{P}(\text{Cog} \mid X_{\text{EHS}})
   = g_{\phi}(\tilde{F}_{\text{HS}}).
   $$

从概率角度看，Network for Generalization 近似了
$$
\hat{F}_{\text{HHS}}
\approx \mathbb{E}[F_{\text{HHS}} \mid F_{\text{EHS}}],
$$

即把
$$
\mathbb{E}\big[ P(\text{Cog} \mid \text{HHS}, \text{EHS}) \mid \text{EHS} \big]
$$
用 plug-in 的方式转化为
$$
P\big(\text{Cog} \mid \hat{F}_{\text{HHS}}(F_{\text{EHS}}), F_{\text{EHS}}\big),
$$

与前文的公式推导保持一致。

---

## 4. 训练流程与实验设计

完整训练流程可分为三个阶段：

### 4.1 阶段一：训练 Model 1（全模态联合建模）

1. 在同时具备 EEG/眼动等生理信号和 EHS 的数据集上训练：
   - 优化参数 $\theta_{\text{HHS}}, \theta_{\text{EHS}}, \phi$；
   - 目标函数主要为 $\mathcal{L}_{\text{Cog}}$。
2. 训练完成后，固定（或暂时冻结） Model 1 的参数，用它为每个样本生成“教师特征”：
   $$
   F_{\text{HHS}} = f_{\text{HHS}}(X_{\text{phys}}).
   $$

### 4.2 阶段二：训练 Network for Generalization（EHS → F\_HHS）

1. 以 $F_{\text{EHS}}$ 为输入、$F_{\text{HHS}} $为监督信号，训练 $f_{\text{G}}$：
   \[
   \min_{\theta_{\text{G}}}
   \mathbb{E}\big[\| f_{\text{G}}(F_{\text{EHS}}) - F_{\text{HHS}} \|_2^2\big].
   \]
2. 此阶段只更新 \(f_{\text{G}}\) 的参数，其余网络保持冻结。
3. 输出结果是一个可以在“缺少生理信号”的条件下，**仅凭 EHS 还原典型 HHS 特征**的网络。

### 4.3 阶段三：构建 Model 2 并整体微调

1. 在只使用 EHS 的设置下，构造 Model 2：
   - \(F_{\text{EHS}} = f_{\text{EHS}}(X_{\text{EHS}})\)；
   - \(\hat{F}_{\text{HHS}} = f_{\text{G}}(F_{\text{EHS}})\)；
   - \(\tilde{F}_{\text{HS}} = \text{concat}(\hat{F}_{\text{HHS}}, F_{\text{EHS}})\)；
   - 通过 \(g_{\phi}\) 输出 \(\hat{P}(\text{Cog}\mid X_{\text{EHS}})\)。

2. 先在小学习率下只微调分类头 \(g_{\phi}\)，再选择性地对 \(f_{\text{EHS}}\) 和 \(f_{\text{G}}\) 做联合微调，以兼顾：
   - 在全模态场景下学到的“真实 HHS 布局”；
   - 在仅 EHS 场景下的预测准确性和泛化能力。

3. 对比实验设计：
   - **Baseline A**：仅用 EHS → 直接预测 Cog（不引入 HHS 相关结构）；
   - **Baseline B**：仅用 EEG/眼动（HHS 分支）预测 Cog；
   - **Model 1**：HHS + EHS 联合、全模态下的上界性能；
   - **Model 2**：仅用 EHS，通过 Network for Generalization 估计 HHS 的结构化模型。

通过这些对比，可以系统验证以下问题：

- 引入显式 HHS 表征（Model 1）对信任预测是否有显著提升；
- 在缺失生理信号时，结构化的 EHS→HHS 近似（Model 2）是否优于完全黑箱的 EHS-only 模型；
- HHS 特征在跨被试 / 跨场景上的泛化性能与稳定性。

---

## 5. 当前开放问题与后续工作

在本思路中仍有若干开放设计点，需要在实际实验中探索优化：

1. **网络形式选择**  
   - HHS 分支的 backbone（卷积、Transformer、时序对比学习等）；
   - Network for Generalization 的结构（简单 MLP、残差网络、或带注意力的映射等）。

2. **训练集划分与任务设置**  
   - 是否需要专门保留一部分“仅 EHS 数据”作为 Model 2 的真实测试分布；
   - 如何在被试间 / 场景间划分训练、验证和测试集，以评估“结构化 HHS 建模”对跨域泛化的贡献。

3. **概率解释与可视化**  
   - 通过可视化 \(F_{\text{HHS}}\) 与 \(\hat{F}_{\text{HHS}}\) 的分布（如 t-SNE/UMAP），分析 Network for Generalization 是否真正学到了有意义的人类内部状态；
   - 探索基于隐状态轨迹的分析，例如“信任随时间的相变点”“异常状态检测”等。

整体而言，上述扩展把你草稿中的 **Model 1 / Model 2 / Network for Generalization / 三阶段训练** 都以概率论视角和工程实现细节的形式写清楚了，可以直接作为后续论文中“方法章节 + 创新点说明”的基础。