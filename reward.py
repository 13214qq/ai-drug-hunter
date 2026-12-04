"""
reward.py — 面向药物发现的复合奖励函数 (Composite Reward Function)

Reward = w_qed * QED
       + w_sa  * SA_reward                     # SA_reward = (10 - SA_score) / 9
       + w_aff * BindingAffinityScore          # 可选：对接代理模型给出的结合能打分
       - toxicity_penalty                      # 高危毒性基团 / PAINS 警示结构
       - invalid_penalty                       # 无效 SMILES

设计要点：
1. QED 采用 RDKit 官方实现（0~1，越高越像药）。
2. SA 采用 RDKit Contrib 的 sascorer（1~10，越高越难合成），本模块将其反转到 0~1。
3. 高危基团使用 SMARTS 精确匹配：硝基、叠氮、环氧、Michael 受体、肼、偶氮等。
4. PAINS（泛筛选干扰化合物）通过 RDKit FilterCatalog 做可选惩罚。
5. 所有分量都记录在 RewardBreakdown 中，便于 PPO 训练时做归因分析与失败案例复盘。

用法：
    from reward import RewardCalculator
    calc = RewardCalculator()
    print(calc.reward("CCO"))
    print(calc.evaluate("C1=CC=CC=C1"))   # 查看各项分解
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import Descriptors, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# RDKit 的 SA_Score 位于 Contrib 目录，需要手动加入 sys.path
_SA_DIR = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_DIR not in sys.path:
    sys.path.append(_SA_DIR)
import sascorer  # noqa: E402

try:
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
except ImportError:  # pragma: no cover - 老版本 RDKit 兼容
    FilterCatalog = None  # type: ignore


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class RewardConfig:
    """复合奖励函数超参数。可在 PPO 训练脚本中通过命令行覆盖。"""

    w_qed: float = 1.0
    w_sa: float = 0.5
    w_affinity: float = 2.0          # 若传入 binding affinity（kcal/mol，负值越优），启用该项
    invalid_penalty: float = -1.0    # 无效 SMILES 直接给出强负奖励
    toxicity_scale: float = 1.0      # 毒性惩罚总体缩放
    pains_penalty: float = 0.15      # PAINS 警示结构惩罚
    mw_hard_limit: float = 700.0     # 分子量硬上限，超过后线性惩罚
    mw_penalty: float = 0.3
    affinity_scale: float = 0.12     # 将 kcal/mol 映射到 0~1 附近的尺度因子


# 高危毒性 / 反应活性基团。weight 为该基团命中一次的扣分。
TOXIC_SMARTS: List[Tuple[str, str, float, str]] = [
    ("nitro",           "[N+](=O)[O-]",                 0.45, "硝基，可能具有基因毒性"),
    ("azide",           "N=[N+]=[N-]",                  0.60, "叠氮基，高能且潜在致突变"),
    ("epoxide",         "C1OC1",                        0.40, "环氧基，强烷基化风险"),
    ("michael_acceptor", "C=C-C(=O)[N,O]",              0.25, "Michael 受体，共价结合风险"),
    ("hydrazine",       "NN",                           0.35, "肼结构，肝毒性风险"),
    ("azo",             "N=N",                          0.35, "偶氮结构，致癌风险"),
    ("acyl_halide",     "C(=O)[F,Cl,Br,I]",             0.50, "酰卤，高反应活性"),
    ("alkyl_halide",    "[CX4][Cl,Br,I]",               0.20, "烷基卤，潜在烷化剂"),
    ("thiocarbonyl",    "C(=S)N",                       0.25, "硫代羰基，肝毒性风险"),
    ("aromatic_nitroso", "[N+](=O)[c]",                 0.40, "芳香硝基相关结构"),
]


@dataclass
class RewardBreakdown:
    """奖励分解，用于可解释性分析与训练日志。"""

    smiles: str = ""
    valid: bool = False
    qed: float = 0.0
    sa_score: float = 10.0
    sa_reward: float = 0.0
    toxicity_hits: Dict[str, int] = field(default_factory=dict)
    toxicity_penalty: float = 0.0
    pains_penalty: float = 0.0
    mw_penalty: float = 0.0
    affinity: Optional[float] = None
    affinity_reward: float = 0.0
    reward: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class RewardCalculator:
    """计算复合奖励；线程安全（只持有只读的 RDKit 对象）。"""

    def __init__(self, config: Optional[RewardConfig] = None, use_pains: bool = True):
        self.cfg = config or RewardConfig()
        self.use_pains = use_pains and FilterCatalog is not None
        self._tox_patterns = [
            (name, Chem.MolFromSmarts(smarts), weight, desc)
            for name, smarts, weight, desc in TOXIC_SMARTS
            if Chem.MolFromSmarts(smarts) is not None
        ]
        self._pains_catalog = None
        if self.use_pains:
            try:
                params = FilterCatalogParams()
                params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
                self._pains_catalog = FilterCatalog(params)
            except Exception:
                self._pains_catalog = None
                self.use_pains = False

    # ------------------------------------------------------------------
    def evaluate(self, smiles: str, affinity: Optional[float] = None) -> RewardBreakdown:
        """解析 SMILES 并计算各项奖励分量。

        Args:
            smiles: 待评估分子的 SMILES 字符串。
            affinity: 可选，代理模型预测的结合能（kcal/mol，越负越好）。
        """
        bd = RewardBreakdown(smiles=smiles, affinity=affinity)
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None or mol.GetNumAtoms() == 0:
            bd.reward = self.cfg.invalid_penalty
            return bd

        bd.valid = True
        try:
            bd.qed = float(QED.qed(mol))
        except Exception:
            bd.qed = 0.0
        try:
            bd.sa_score = float(sascorer.calculateScore(mol))
        except Exception:
            bd.sa_score = 5.0
        bd.sa_reward = max(0.0, min(1.0, (10.0 - bd.sa_score) / 9.0))

        # 高危基团惩罚：单个基团最多计 3 次，避免大分子被过度惩罚
        total_tox = 0.0
        for name, pattern, weight, _desc in self._tox_patterns:
            try:
                n = len(mol.GetSubstructMatches(pattern))
            except Exception:
                n = 0
            if n:
                bd.toxicity_hits[name] = n
                total_tox += weight * min(n, 3)
        bd.toxicity_penalty = self.cfg.toxicity_scale * total_tox

        if self._pains_catalog is not None:
            try:
                if self._pains_catalog.HasMatch(mol):
                    bd.pains_penalty = self.cfg.pains_penalty
            except Exception:
                pass

        mw = Descriptors.MolWt(mol)
        if mw > self.cfg.mw_hard_limit:
            bd.mw_penalty = self.cfg.mw_penalty * min(1.0, (mw - self.cfg.mw_hard_limit) / 300.0)

        if affinity is not None:
            # 结合能 -12 ~ -4 kcal/mol 映射到 0~1；越负得分越高
            bd.affinity_reward = max(0.0, min(1.0, (-float(affinity) - 4.0) / 8.0))

        bd.reward = (
            self.cfg.w_qed * bd.qed
            + self.cfg.w_sa * bd.sa_reward
            + self.cfg.w_affinity * bd.affinity_reward
            - bd.toxicity_penalty
            - bd.pains_penalty
            - bd.mw_penalty
        )
        return bd

    def reward(self, smiles: str, affinity: Optional[float] = None) -> float:
        """返回单个分子的标量奖励。"""
        return self.evaluate(smiles, affinity).reward

    def batch_reward(self, smiles_list: Sequence[str]) -> List[float]:
        """批量计算奖励（PPO rollout 调用）。"""
        return [self.reward(s) for s in smiles_list]

    def describe(self, smiles: str) -> dict:
        """给前端使用的结构化属性字典。"""
        bd = self.evaluate(smiles)
        mol = Chem.MolFromSmiles(smiles) if bd.valid else None
        info: Dict[str, object] = bd.to_dict()
        if mol is not None:
            info.update(
                {
                    "mw": float(Descriptors.MolWt(mol)),
                    "logp": float(Descriptors.MolLogP(mol)),
                    "hbd": int(rdMolDescriptors.CalcNumHBD(mol)),
                    "hba": int(rdMolDescriptors.CalcNumHBA(mol)),
                    "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
                    "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
                    "rings": int(rdMolDescriptors.CalcNumRings(mol)),
                    "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                    "formula": rdMolDescriptors.CalcMolFormula(mol),
                }
            )
        return info


# 模块级默认实例，方便 `from reward import reward_of`
_default_calculator = RewardCalculator()


def reward_of(smiles: str, affinity: Optional[float] = None) -> float:
    return _default_calculator.reward(smiles, affinity)


if __name__ == "__main__":
    samples = [
        "CCO",
        "O=C(O)c1ccccc1OC(C)=O",  # 阿司匹林
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",  # 布洛芬
        "C[N+](=O)[O-]",  # 含硝基，应被惩罚
        "NOT_A_SMILES",  # 无效 SMILES
    ]
    for s in samples:
        b = _default_calculator.evaluate(s)
        print(f"{s:35s} valid={b.valid!s:5s} reward={b.reward:+.4f} "
              f"QED={b.qed:.3f} SA={b.sa_score:.2f} tox={b.toxicity_hits}")
