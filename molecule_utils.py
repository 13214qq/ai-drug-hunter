"""
molecule_utils.py — ADMET 画像、3D 构象生成、科研报告导出
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

from reward import RewardCalculator

RDLogger.DisableLog("rdApp.*")


def admet_profile(smiles: str) -> Dict[str, float]:
    """把分子描述符映射为 0~1 的 ADMET 五维画像（用于 Plotly 雷达图）。

    注意：这是基于规则的启发式画像，不是实验测定值，仅用于科研探索排序。
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {k: 0.0 for k in ["Absorption", "Distribution", "Metabolism", "Excretion", "Safety"]}

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    rings = rdMolDescriptors.CalcNumRings(mol)

    def band(x: float, low: float, high: float, soft: float) -> float:
        if low <= x <= high:
            return 1.0
        dist = low - x if x < low else x - high
        return max(0.0, 1.0 - dist / soft)

    absorption = (
        0.45 * band(logp, 1.0, 5.0, 3.0)
        + 0.30 * band(tpsa, 20.0, 140.0, 80.0)
        + 0.15 * band(hbd, 0, 5, 5)
        + 0.10 * band(hba, 2, 10, 8)
    )
    distribution = 0.6 * band(mw, 200.0, 500.0, 200.0) + 0.4 * band(logp, 1.0, 4.5, 3.0)
    metabolism = 0.5 * band(rot, 1, 8, 6) + 0.3 * band(mw, 150.0, 550.0, 250.0) + 0.2 * band(rings, 1, 5, 4)
    excretion = 0.6 * band(mw, 100.0, 450.0, 250.0) + 0.4 * band(logp, 0.0, 4.0, 3.0)

    bd = RewardCalculator().evaluate(smiles)
    safety = max(0.0, 1.0 - bd.toxicity_penalty - bd.pains_penalty - bd.mw_penalty)

    return {
        "Absorption": round(min(1.0, absorption), 4),
        "Distribution": round(min(1.0, distribution), 4),
        "Metabolism": round(min(1.0, metabolism), 4),
        "Excretion": round(min(1.0, excretion), 4),
        "Safety": round(min(1.0, safety), 4),
    }


def mol_to_molblock_3d(smiles: str, seed: int = 42, max_attempts: int = 10) -> Optional[str]:
    """用 RDKit ETKDG + MMFF 生成 3D 构象，返回 molblock 字符串。"""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles)) if Chem.MolFromSmiles(smiles) else None
    if mol is None:
        return None
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        for i in range(max_attempts):
            params.randomSeed = seed + i + 1
            if AllChem.EmbedMolecule(mol, params) == 0:
                break
        else:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    except Exception:
        pass
    return Chem.MolToMolBlock(mol)


def render_3d_html(molblock: str, width: int = 720, height: int = 420) -> str:
    """生成可嵌入 Streamlit 的 py3Dmol 查看器 HTML。"""
    import py3Dmol

    viewer = py3Dmol.view(width=width, height=height)
    viewer.addModel(molblock, "mol")
    viewer.setStyle({"stick": {"radius": 0.18}}, {"sphere": {"scale": 0.28}})
    viewer.addSurface(py3Dmol.VDW, {"opacity": 0.15, "color": "lightgray"})
    viewer.zoomTo()
    return viewer._make_html()


def generate_report(
    target: str,
    candidates: Sequence[Dict[str, object]],
    optimization_result: Optional[Dict[str, object]] = None,
    reward_history: Optional[Sequence[Dict[str, object]]] = None,
) -> str:
    """生成 Markdown 格式科研报告。"""
    lines: List[str] = []
    lines.append(f"# AI 靶向分子生成与优化科研报告\n")
    lines.append(f"**靶点**：{target}  ")
    lines.append("**平台**：AI-Targeted Molecule Generator & Optimizer（PPO + 对接代理模型 + 人机交互）\n")
    lines.append("## 1. 候选分子总览\n")
    lines.append("| 排名 | SMILES | Reward | QED | SA | 结合能 (kcal/mol) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for i, c in enumerate(candidates, 1):
        lines.append(
            f"| {i} | `{c.get('smiles')}` | {c.get('reward', 0):.4f} | "
            f"{c.get('qed', 0):.3f} | {c.get('sa_score', 0):.2f} | "
            f"{c.get('binding_energy', 0):.2f} |"
        )
    lines.append("\n> 结合能与 ADMET 画像来自轻量代理模型与规则估计，非湿实验数据。\n")

    if optimization_result:
        lines.append("## 2. 人机交互局部优化\n")
        lines.append(f"- 用户指令：{optimization_result.get('instruction')}")
        lines.append(f"- 解析动作：{optimization_result.get('parsed_actions')}")
        lines.append(f"- 原分子：`{optimization_result.get('original_smiles')}`")
        lines.append(f"- 新分子：`{optimization_result.get('optimized_smiles')}`")
        before, after = optimization_result.get("before", {}), optimization_result.get("after", {})  # type: ignore[assignment]
        lines.append(f"- Reward：{before.get('reward', 0):.4f} → {after.get('reward', 0):.4f}")
        lines.append(f"- 结合能：{before.get('binding_energy', 0):.2f} → {after.get('binding_energy', 0):.2f} kcal/mol")
        for note in optimization_result.get("notes", []):  # type: ignore[union-attr]
            lines.append(f"- 备注：{note}")
        lines.append("")

    if reward_history:
        lines.append("## 3. PPO 训练摘要\n")
        first = reward_history[0]
        last = reward_history[-1]
        lines.append(f"- 训练轮数：{len(reward_history)}")
        lines.append(
            f"- 平均 Reward：{first.get('mean_reward', 0):.4f} → {last.get('mean_reward', 0):.4f}"
        )
        lines.append(
            f"- 有效分子率：{first.get('valid_ratio', 0):.2f} → {last.get('valid_ratio', 0):.2f}"
        )
        lines.append("\n详细曲线与失败案例见 `scientific_evaluation.md`。\n")

    return "\n".join(lines)
