"""
app.py — Streamlit 科研前端

完整闭环：靶点输入 → PPO 生成 Top-K → 复合奖励/代理模型评估 → Plotly ADMET 雷达图
        → 自然语言局部优化 → py3Dmol 3D 构象 → Markdown 报告导出 → 路演 PPT 生成

运行：streamlit run app.py --server.headless true
"""

from __future__ import annotations

import os
from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import CHECKPOINT_PATH, REWARD_CURVE_PATH, REPORT_PATH, TARGETS, normalize_target
from llm_optimizer import optimize
from molecule_utils import admet_profile, generate_report, mol_to_molblock_3d, render_3d_html
from pptx_export import build_pitch_deck
from reward import RewardCalculator
from rl_agent import PPOConfig, PPOTrainer
from surrogate_model import AffinityPredictor

st.set_page_config(page_title="AI Drug Hunter", page_icon="🧬", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.6rem; }
        .stMetric { background: #f6f8fb; border: 1px solid #e3e8ef; border-radius: 10px; padding: 10px; }
        h1 { color: #12395b; }
        .subtitle { color: #5a6c7d; margin-bottom: 1.2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧬 AI-Targeted Molecule Generator & Optimizer")
st.markdown(
    '<div class="subtitle">基于强化学习与多模态交互的靶向分子生成与优化平台 · '
    "PPO + RDKit + Surrogate Model + Human-in-the-loop</div>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 缓存模型
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_predictor() -> AffinityPredictor:
    return AffinityPredictor(verbose=True)


@st.cache_resource(show_spinner=False)
def get_reward_calculator() -> RewardCalculator:
    return RewardCalculator()


@st.cache_resource(show_spinner=False)
def get_agent(auto_train: bool = True) -> PPOTrainer:
    """优先加载已训练 checkpoint；不存在时按需快速训练。"""
    if os.path.exists(CHECKPOINT_PATH):
        return PPOTrainer.load(CHECKPOINT_PATH, verbose=False)
    if not auto_train:
        raise FileNotFoundError(f"未找到模型权重：{CHECKPOINT_PATH}")
    cfg = PPOConfig(episodes=80, pretrain_epochs=100, batch_size=32, max_len=64)
    trainer = PPOTrainer(config=cfg, verbose=False)
    trainer.pretrain()
    trainer.train(target="EGFR", checkpoint_path=str(CHECKPOINT_PATH))
    return trainer


# ---------------------------------------------------------------------------
# 侧边栏
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("实验控制台")
    target_input = st.text_input("靶点名称", value="EGFR", help="例如 EGFR / ALK / BRAF / HER2 / CDK2")
    target = normalize_target(target_input)
    st.caption(f"识别靶点：**{target}**")
    top_k = st.slider("生成候选数", min_value=3, max_value=20, value=10, step=1)
    temperature = st.slider("采样温度", min_value=0.3, max_value=1.2, value=0.65, step=0.05)
    auto_train = st.checkbox("缺少权重时自动训练", value=True)
    generate_clicked = st.button("🚀 开始生成", type="primary", width="stretch")

    with st.expander("⚙️ PPO 训练设置"):
        episodes = st.number_input("训练 episodes", min_value=5, max_value=500, value=120, step=5)
        pretrain_epochs = st.number_input("监督预训练轮数", min_value=0, max_value=300, value=100, step=10)
        train_clicked = st.button("重新训练模型", width="stretch")

    st.markdown("---")
    st.caption(
        "说明：结合能为代理模型预测值；ADMET 为规则估计。\n"
        "本平台用于科研探索，不作为临床用药依据。"
    )


# ---------------------------------------------------------------------------
# 训练控制
# ---------------------------------------------------------------------------
if train_clicked:
    with st.spinner(f"正在训练 PPO（{episodes} episodes）…"):
        cfg = PPOConfig(episodes=int(episodes), pretrain_epochs=int(pretrain_epochs))
        trainer = PPOTrainer(config=cfg, verbose=False)
        trainer.pretrain()
        history = trainer.train(target=target, checkpoint_path=str(CHECKPOINT_PATH))
        get_agent.clear()
        st.session_state["reward_history"] = history
    st.success(f"训练完成，权重已保存到 `{CHECKPOINT_PATH}`")


# ---------------------------------------------------------------------------
# 生成与评估
# ---------------------------------------------------------------------------
if generate_clicked or "candidates" not in st.session_state:
    with st.spinner("加载模型并生成候选分子…"):
        try:
            agent = get_agent(auto_train=auto_train)
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()
        predictor = get_predictor()
        calc = get_reward_calculator()
        raw = agent.generate(target=target, top_k=top_k, temperature=temperature)

        enriched: List[Dict[str, object]] = []
        for item in raw:
            smi = str(item["smiles"])
            aff = predictor.predict(smi, target)
            bd = calc.evaluate(smi, aff)
            enriched.append(
                {
                    "smiles": smi,
                    "qed": bd.qed,
                    "sa_score": bd.sa_score,
                    "binding_energy": aff,
                    "affinity_reward": bd.affinity_reward,
                    "reward": bd.reward,
                    "valid": bd.valid,
                    "toxicity_hits": bd.toxicity_hits,
                    "formula": bd.to_dict().get("formula", ""),
                }
            )
        st.session_state["candidates"] = enriched
        st.session_state["target"] = target
        st.session_state["optimization_result"] = None
        # 新一批候选生成后，旧的 PPT 缓存失效
        st.session_state.pop("pitch_deck_bytes", None)
        st.session_state.pop("pitch_deck_path", None)


candidates: List[Dict[str, object]] = st.session_state.get("candidates", [])
current_target: str = st.session_state.get("target", target)

if not candidates:
    st.info("点击左侧「开始生成」运行完整流程。")
    st.stop()

st.subheader(f"1️⃣ 生成结果 · 靶点 {current_target}")
df = pd.DataFrame(
    [
        {
            "#": i,
            "SMILES": c["smiles"],
            "Reward": round(float(c["reward"]), 4),
            "QED": round(float(c["qed"]), 3),
            "SA": round(float(c["sa_score"]), 2),
            "结合能(kcal/mol)": round(float(c["binding_energy"]), 2),
            "有效": "✅" if c["valid"] else "❌",
        }
        for i, c in enumerate(candidates, 1)
    ]
)
st.dataframe(df, width="stretch", hide_index=True)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Top1 Reward", f"{float(candidates[0]['reward']):.3f}")
col2.metric("Top1 QED", f"{float(candidates[0]['qed']):.3f}")
col3.metric("Top1 结合能", f"{float(candidates[0]['binding_energy']):.2f}", "kcal/mol")
col4.metric("候选数", len(candidates))


# ---------------------------------------------------------------------------
# ADMET 雷达图
# ---------------------------------------------------------------------------
st.subheader("2️⃣ ADMET 多维雷达图")
fig = go.Figure()
colors = ["#2563eb", "#dc2626", "#059669"]
for idx, cand in enumerate(candidates[:3]):
    profile = admet_profile(str(cand["smiles"]))
    axes = list(profile.keys())
    fig.add_trace(
        go.Scatterpolar(
            r=[profile[a] for a in axes] + [profile[axes[0]]],
            theta=axes + [axes[0]],
            fill="toself",
            name=f"#{idx+1} {str(cand['smiles'])[:22]}",
            line_color=colors[idx % len(colors)],
            opacity=0.65,
        )
    )
fig.update_layout(
    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
    showlegend=True,
    height=460,
    paper_bgcolor="white",
    font=dict(color="#1f2937"),
)
st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# 3D 展示
# ---------------------------------------------------------------------------
st.subheader("3️⃣ 三维构象可视化（py3Dmol）")
options = [f"#{i+1}  {str(c['smiles'])[:60]}" for i, c in enumerate(candidates)]
selection = st.selectbox("选择要查看的分子", options=options, index=0)
sel_idx = options.index(selection)
selected_smiles = str(candidates[sel_idx]["smiles"])
opt_result = st.session_state.get("optimization_result")
display_smiles = (
    str(opt_result.get("optimized_smiles"))
    if opt_result and opt_result.get("changed") and sel_idx == 0
    else selected_smiles
)
molblock = mol_to_molblock_3d(display_smiles)
if molblock:
    st.components.v1.html(render_3d_html(molblock), height=430, scrolling=False)
    st.caption(f"当前显示：`{display_smiles}`（RDKit ETKDGv3 + MMFF94 优化，可旋转/缩放）")
else:
    st.warning("该分子 3D 构象生成失败，请尝试其他候选。")


# ---------------------------------------------------------------------------
# 人机交互优化
# ---------------------------------------------------------------------------
st.subheader("4️⃣ 自然语言局部优化（Human-in-the-loop）")
st.caption("示例：把苯环换成吡啶环，降低毒性 / 加一个氟原子 / 去掉硝基")
instruction = st.text_area(
    "编辑指令",
    value="把苯环换成吡啶环，降低毒性",
    height=80,
)
if st.button("🛠️ 执行编辑并重新评估", width="stretch"):
    with st.spinner("解析指令并执行 RDKit 分子编辑…"):
        result = optimize(
            smiles=selected_smiles,
            instruction=instruction,
            target=current_target,
            predictor=get_predictor(),
            calc=get_reward_calculator(),
        )
        st.session_state["optimization_result"] = result
    result = st.session_state["optimization_result"]
    st.success(f"识别动作：{result['parsed_actions']}")
    a, b = result["before"], result["after"]  # type: ignore[misc]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reward", f"{float(a['reward']):.3f} → {float(b['reward']):.3f}")
    m2.metric("QED", f"{float(a['qed']):.3f} → {float(b['qed']):.3f}")
    m3.metric("结合能", f"{float(a['binding_energy']):.2f} → {float(b['binding_energy']):.2f}")
    m4.metric("SA", f"{float(a['sa_score']):.2f} → {float(b['sa_score']):.2f}")
    st.markdown(f"**新分子**：`{result['optimized_smiles']}`")
    for note in result["notes"]:  # type: ignore[union-attr]
        st.caption(f"• {note}")
    st.rerun()

if opt_result:
    with st.expander("查看上次优化详情"):
        st.json({k: v for k, v in opt_result.items() if k != "after"})


# ---------------------------------------------------------------------------
# 报告导出
# ---------------------------------------------------------------------------
st.subheader("5️⃣ 科研报告导出")
history = st.session_state.get("reward_history")
report_md = generate_report(current_target, candidates, opt_result, history)
st.download_button(
    "📄 下载 Markdown 科研报告",
    data=report_md.encode("utf-8"),
    file_name=f"report_{current_target}.md",
    mime="text/markdown",
    width="stretch",
)
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write(report_md)
st.caption(f"报告已同步保存至 `{REPORT_PATH}`")

st.markdown("---")
st.subheader("6️⃣ 路演 PPT 导出")
st.caption("自动把 Top 3 分子结构截图、ADMET 雷达图与结合能数据排版为 16:9 幻灯片。")
if st.button("📊 生成路演 PPT", width="stretch"):
    with st.spinner("正在渲染分子图与雷达图并排版 PPT…"):
        try:
            deck_path = build_pitch_deck(current_target, candidates, opt_result, history)
            st.session_state["pitch_deck_path"] = str(deck_path)
            st.session_state["pitch_deck_bytes"] = deck_path.read_bytes()
            st.success(f"路演 PPT 已生成：`{deck_path}`")
        except Exception as exc:  # noqa: BLE001 - 前端需向用户展示具体失败原因
            st.error(f"PPT 生成失败：{exc}")

if "pitch_deck_bytes" in st.session_state:
    deck_bytes = st.session_state["pitch_deck_bytes"]
    st.download_button(
        "⬇️ 下载路演 PPTX",
        data=deck_bytes,
        file_name=f"pitch_deck_{current_target}.pptx",
        mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        width="stretch",
    )
    st.caption(f"共 4 页：封面 / Top 3 分子 / ADMET + 结合能 / 结论；已同步保存至 `{st.session_state['pitch_deck_path']}`")
