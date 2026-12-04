# 🧬 AI-Targeted Molecule Generator & Optimizer

**基于强化学习与多模态交互的靶向分子生成与优化平台**

一个面向科研探索的轻量级 Web 平台：输入靶点（如 `EGFR`），PPO 强化学习模型生成候选分子，代理模型快速预测结合能与 ADMET 画像，用户通过自然语言对分子做局部修饰，并在浏览器中查看可旋转的 3D 构象、导出 Markdown 科研报告和一键生成路演 PPT。

> ⚠️ 本平台是**科研探索工具**。结合能与 ADMET 结果为代理模型/规则估计，不能替代分子动力学、自由能微扰或湿实验验证。

---

## 🏗️ 系统架构

```mermaid
flowchart TB
    subgraph UI["🖥️ Streamlit 前端 (app.py)"]
        A1["靶点输入<br/>EGFR / ALK / BRAF ..."]
        A2["Plotly ADMET 雷达图"]
        A3["py3Dmol 3D 构象"]
        A4["自然语言编辑框"]
        A5["Markdown 报告下载"]
        A6["路演 PPT 生成<br/>Top3 截图 + 雷达图 + 结合能"]
    end

    subgraph RL["🧠 生成与强化学习 (rl_agent.py)"]
        B1["SMILES Tokenizer<br/>+ 类药语料"]
        B2["条件 RNN 生成器<br/>Embedding + GRU"]
        B3["PPO 微调<br/>GAE + Clipped Surrogate"]
        B4["Top-K 候选采样"]
    end

    subgraph EVAL["📊 多维评估"]
        C1["reward.py<br/>QED + SA + 毒性惩罚"]
        C2["surrogate_model.py<br/>MLP / 1D-CNN<br/>指纹 + 靶点氨基酸特征"]
        C3["molecule_utils.py<br/>ADMET 画像 / 3D 构象"]
    end

    subgraph HITL["🤝 人机交互 (llm_optimizer.py)"]
        D1["LLM / 规则指令解析"]
        D2["RDKit ReactionFromSmarts<br/>局部修饰"]
        D3["RWMol 骨架替换<br/>苯环 → 吡啶"]
    end

    A1 --> B1 --> B2 --> B3 --> B4 --> C1
    B4 --> C2 --> A2
    B4 --> C3 --> A3
    A4 --> D1 --> D2 --> D3 --> C1
    D3 --> C2
    C1 --> A5
    C2 --> A5
    C3 --> A5
    B4 --> A6
    C2 --> A6
    C3 --> A6
```

### 核心闭环（时序）

```mermaid
sequenceDiagram
    participant U as 研究者
    participant S as Streamlit app.py
    participant P as PPO Agent
    participant R as Reward + Surrogate
    participant O as LLM Optimizer
    participant V as py3Dmol

    U->>S: 输入靶点 EGFR，点击生成
    S->>P: generate(target, top_k=10)
    P-->>S: Top-10 SMILES 候选
    S->>R: 计算 QED / SA / 结合能 / ADMET
    R-->>S: 多维评分
    S-->>U: 候选表格 + Plotly 雷达图
    U->>S: 选中 Top1，查看 3D
    S->>V: RDKit 嵌入 3D 坐标 → molblock
    V-->>U: 可旋转/缩放分子
    U->>S: "苯环换成吡啶环，降低毒性"
    S->>O: optimize(smiles, instruction)
    O->>O: 规则/LLM 解析 → ReactionFromSmarts
    O-->>S: 新分子 + 前后评分
    S-->>U: 优化结果 + 新 3D 构象
    U->>S: 下载报告
    S-->>U: Markdown 科研报告
    U->>S: 点击「生成路演 PPT」
    S->>S: RDKit 渲染 Top3 结构 + Pillow 绘制雷达图
    S-->>U: 4 页 .pptx 下载链接
```

---

## 📁 项目结构

```
ai-drug-hunter/
├── app.py                    # Streamlit 前端与完整闭环
├── rl_agent.py               # RNN 生成器 + PPO 训练/采样
├── reward.py                 # 复合奖励函数（QED + SA + 毒性/无效惩罚）
├── surrogate_model.py        # 对接代理模型（MLP / 1D-CNN + 模拟权重）
├── llm_optimizer.py          # 自然语言 → RDKit 反应编辑
├── molecule_utils.py         # ADMET 画像、3D 构象、报告生成
├── pptx_export.py            # Top3 截图 + 雷达图 + 结合能 → .pptx
├── config.py                 # 路径、靶点表、随机种子
├── data/
│   ├── pretrain_smiles.txt   # 类药 SMILES 预训练语料
│   └── targets.json          # 靶点口袋氨基酸序列与元数据
├── models/
│   ├── ppo_agent.pt          # 训练后的 PPO 权重（运行训练脚本生成）
│   └── surrogate_mock.pt     # 可选：保存的代理模型权重
├── outputs/
│   ├── reward_curve.csv      # PPO 训练 Reward 曲线
│   ├── research_report.md    # 前端导出的报告
│   ├── pitch_deck_EGFR.pptx  # 前端导出的路演 PPT
│   └── training_log.txt      # 训练日志
├── scientific_evaluation.md  # Reward 曲线分析与失败案例
└── requirements.txt
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
python -m pip install -r requirements.txt
```

> 若默认镜像源缺少 RDKit，请使用官方源：
> `python -m pip install -i https://pypi.org/simple rdkit`

### 2. 训练 PPO 模型（可选，仓库已附训练脚本）

```bash
python rl_agent.py --episodes 120 --pretrain-epochs 100 --batch-size 32 --max-len 64
```

训练过程会：
- 先做 100 轮监督预训练，提高 SMILES 语法合法率；
- 再进行 120 轮 PPO 微调；
- 每 10 轮保存一次权重到 `models/ppo_agent.pt`，并写出 `outputs/reward_curve.csv`。

### 3. 启动 Web 平台

```bash
streamlit run app.py --server.headless true
```

浏览器打开 `http://localhost:8501`。若 `models/ppo_agent.pt` 不存在，前端会在首次生成时自动执行一轮快速训练（可通过侧边栏关闭）。

### 4. 命令行快速验证各模块

```bash
python reward.py              # 奖励函数分量示例
python surrogate_model.py     # 结合能预测示例
python llm_optimizer.py       # 自然语言编辑示例
```

---

## 🧪 算法说明

### 复合奖励函数

$$
R = w_{QED}\cdot QED + w_{SA}\cdot \frac{10 - SA}{9} + w_{aff}\cdot A_{bind}
    - P_{tox} - P_{PAINS} - P_{MW} - P_{invalid}
$$

- `QED`：RDKit 类药性评分（0~1）
- `SA`：RDKit Contrib `sascorer`，1 易合成 / 10 难合成，反向归一化到 0~1
- `P_tox`：硝基、叠氮、环氧、Michael 受体、肼、偶氮、酰卤等高危基团 SMARTS 计数惩罚
- `P_invalid = 1.0`：非法 SMILES 直接给 -1 分
- `A_bind`：代理模型预测结合能映射（可选加权）

### PPO 微调

- **策略网络**：`Embedding(token) → GRU → Linear(vocab)`，靶点 embedding 注入初始隐状态，实现条件生成
- **价值网络**：与策略共享 GRU，独立 Linear 头
- **优化目标**：

$$
L = -\mathbb{E}_t\left[\min\left(r_t(\theta)\hat A_t,\ \text{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t\right)\right]
    + c_v L_{value} - c_e H(\pi_\theta)
$$

其中优势函数 $\hat A_t$ 用 GAE(γ=0.99, λ=0.95) 估计，$\epsilon=0.2$。

### 对接代理模型

- 输入：Morgan 指纹（2048 bit） + 靶点特征（20 维氨基酸组成 + 6 维 one-hot + 序列长度）
- 架构：`mlp`（默认，2048+27 → 256 → 64 → 1）或 `cnn`（1D 卷积 + 池化）
- 模拟权重：固定随机种子初始化 + 类药描述符启发式先验，预测落在 -12 ~ -4 kcal/mol
- 若有 PDBbind 等真实标签，调用 `AffinityPredictor.fit()` 微调并 `save_weights()`

### 自然语言编辑

- 解析：优先调用 OpenAI 兼容 LLM（设置 `OPENAI_API_KEY` / `LLM_API_URL` / `LLM_MODEL`），无密钥时自动降级为关键词规则解析，完全离线可用
- 修饰：`ReactionFromSmarts` 执行去硝基、加氟、N-甲基化、酯水解等
- 骨架：苯环 → 吡啶通过 RDKit `RWMol` 原子编辑（芳香环反应 SMARTS 无法可靠 kekulize）
- 每个动作产生多个候选，按复合奖励自动选优

---

## 📈 验证与文档

- `scientific_evaluation.md`：PPO Reward 曲线变化、三个失败案例与解决思路
- `outputs/reward_curve.csv`：完整训练日志（episode, reward, valid_ratio, QED, SA, losses）

---

## 🛠️ 常见问题

| 问题 | 解决 |
| --- | --- |
| 安装 RDKit 失败 | 使用官方 PyPI：`pip install -i https://pypi.org/simple rdkit` |
| Streamlit 报权重缺失 | 运行训练脚本，或保持侧边栏「缺少权重时自动训练」勾选 |
| 生成分子大量无效 | 增大 `--pretrain-epochs`，降低采样温度到 0.5~0.7 |
| 3D 渲染空白 | 确认 `py3Dmol` 已安装；复杂度过高的分子可换候选 |
| 想接真实 LLM | 设置 `OPENAI_API_KEY`，可选 `LLM_API_URL` 指向兼容端点 |

---

**Disclaimer**：本软件仅用于学术研究与早期药物发现探索，不构成任何医疗建议或用药指导。
