# 🧬 AI Drug Hunter: Targeted Molecule Generator & Optimizer

基于强化学习（PPO）与多模态交互的靶向分子生成与优化平台。致力于解决传统分子生成模型“有效产率低、难合成、脱离物理现实”的痛点。

## ✨ 核心功能 (Features)
- **强化学习驱动 (RL-based Generation)**：使用 PPO 算法微调 RNN 生成器，结合 QED、SA（合成难度）与结合能预测作为复合奖励函数，有效解决“奖励黑客（Reward Hacking）”问题。
- **轻量化对接 (Surrogate Model)**：基于分子指纹与靶点特征的深度学习代理模型，实现秒级的结合能（Binding Affinity）预测，突破传统 Docking 算力瓶颈。
- **Human-in-the-loop 交互**：结合大语言模型（LLM）与 SMARTS 反应规则，支持通过自然语言指令（如“把苯环换成吡啶环”）对分子进行精准局部修饰。
- **多模态科研可视化**：基于 Py3Dmol 实时渲染 3D 分子构象，动态生成 ADMET 五维雷达图。
- **一键路演报告 (Auto-PPT)**：底层调用 `python-pptx` 与 `RDKit Cairo` 渲染，将分析结果自动排版并导出为 16:9 的 PPT 科研简报。

## 📸 界面演示 (Screenshots)
*(💡 把光标放在这行下面，按两次回车空出一行)*
<img width="1279" height="668" alt="image" src="https://github.com/user-attachments/assets/81826576-f095-4bea-bad3-e3c8b1e8ba9f" />
<img width="1280" height="662" alt="image" src="https://github.com/user-attachments/assets/7909a7ce-56cc-48ee-aaf5-783ef9770ab9" />
<img width="1279" height="660" alt="image" src="https://github.com/user-attachments/assets/f341e802-b936-43fa-924e-90e90e712865" />
<img width="1277" height="626" alt="image" src="https://github.com/user-attachments/assets/80aabdce-2bb9-4b69-9041-c10fe08c8cfe" />
<img width="1280" height="665" alt="image" src="https://github.com/user-attachments/assets/1e50db19-2368-4ec5-ba25-bbec11fe483c" />

## 🛠️ 技术栈 (Tech Stack)
- **AI & 算法**: PyTorch, PPO (Reinforcement Learning), Deep Surrogate Model
- **化学信息学**: RDKit, SMILES, SMARTS
- **前端与可视化**: Streamlit, Py3Dmol, Plotly, python-pptx

## 📊 实验评估 (Evaluation)
- **有效分子产率**：经过 120 个 Episode 的 PPO 训练，生成分子的有效率从 28% 提升至 100%。
- **合成难度 (SA)**：平均 SA Score 从 1.92 降至 1.21。
- **结合能**：Top-1 候选分子的预测结合能达到了 -7.96 kcal/mol。
