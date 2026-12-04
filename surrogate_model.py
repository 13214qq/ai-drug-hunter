"""
surrogate_model.py — 轻量级对接代理模型（Binding Affinity Surrogate）

不使用 AutoDock Vina 等重量级 docking 引擎，而是用 PyTorch 手写的
MLP / 1D-CNN 同时读取：

    · 分子 Morgan 指纹（2048 bit）
    · 靶点特征（20 维氨基酸组成 + 6 维靶点 one-hot + 序列长度）

输出结合能 Binding Affinity（kcal/mol，越负表示结合越强）。

模拟权重策略：
    真实训练需要 PDBbind 等带标签数据集；本平台默认加载确定性随机初始化的
    “模拟权重”，并叠加一个基于类药描述符的物理启发式先验（heuristic prior），
    使预测值落在合理的 -12 ~ -4 kcal/mol 区间。若后续用户提供真实数据，
    可直接调用 fit() 微调，并 save_weights() 覆盖模拟权重。

用法：
    pred = AffinityPredictor()
    print(predict_reward = pred.predict("CCO", "EGFR"))
    pred.fit(smiles_list, labels, target="EGFR", epochs=50)
    pred.save_weights()
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors, rdFingerprintGenerator, rdMolDescriptors

from config import MODELS_DIR, SURROGATE_PATH, TARGETS, TARGET_METADATA, normalize_target, set_seed

RDLogger.DisableLog("rdApp.*")

FP_BITS = 2048
AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(AA_LIST)}
TARGET_OFFSET = {"EGFR": -0.5, "ALK": -0.4, "BRAF": -0.3, "HER2": -0.3, "CDK2": -0.2, "GENERIC": 0.0}


# ---------------------------------------------------------------------------
# 靶点特征
# ---------------------------------------------------------------------------
def load_target_metadata(path: str = str(TARGET_METADATA)) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def target_feature(target: str, metadata: Optional[dict] = None) -> np.ndarray:
    """20 维氨基酸组成 + 6 维靶点 one-hot + 1 维归一化序列长度 = 27 维。"""
    t = normalize_target(target)
    meta = metadata if metadata is not None else load_target_metadata()
    seq = meta.get(t, meta["GENERIC"])["pocket_sequence"]
    comp = np.zeros(20, dtype=np.float32)
    for aa in seq:
        if aa in AA_INDEX:
            comp[AA_INDEX[aa]] += 1.0
    if comp.sum() > 0:
        comp /= comp.sum()
    onehot = np.zeros(len(TARGETS), dtype=np.float32)
    onehot[TARGETS.index(t)] = 1.0
    length = np.array([min(len(seq) / 500.0, 1.0)], dtype=np.float32)
    return np.concatenate([comp, onehot, length])


def smiles_fingerprint(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return np.zeros(FP_BITS, dtype=np.float32)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
    fp = gen.GetFingerprint(mol)
    arr = np.zeros(FP_BITS, dtype=np.float32)
    for bit in fp.GetOnBits():
        arr[bit] = 1.0
    return arr


def featurize(smiles: str, target: str, metadata: Optional[dict] = None) -> np.ndarray:
    return np.concatenate([smiles_fingerprint(smiles), target_feature(target, metadata)])


# ---------------------------------------------------------------------------
# PyTorch 网络
# ---------------------------------------------------------------------------
class BindingAffinityNet(nn.Module):
    def __init__(self, arch: str = "mlp", target_dim: int = 27, dropout: float = 0.1):
        super().__init__()
        self.arch = arch
        self.target_dim = target_dim
        if arch == "mlp":
            self.net = nn.Sequential(
                nn.Linear(FP_BITS + target_dim, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )
        elif arch == "cnn":
            self.conv = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=9, padding=4),
                nn.ReLU(),
                nn.MaxPool1d(4),
                nn.Conv1d(16, 8, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.AdaptiveMaxPool1d(16),
            )
            self.head = nn.Sequential(
                nn.Linear(8 * 16 + target_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )
        else:
            raise ValueError(f"未知架构：{arch}，可选 mlp / cnn")

    def forward(self, fp: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        if self.arch == "mlp":
            return self.net(torch.cat([fp, tgt], dim=-1))
        x = self.conv(fp.unsqueeze(1))
        x = x.flatten(1)
        return self.head(torch.cat([x, tgt], dim=-1))


# ---------------------------------------------------------------------------
# 预测器封装
# ---------------------------------------------------------------------------
class AffinityPredictor:
    def __init__(
        self,
        arch: str = "mlp",
        device: Optional[str] = None,
        load_if_exists: bool = True,
        verbose: bool = False,
    ):
        self.arch = arch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.metadata = load_target_metadata()
        self.model = BindingAffinityNet(arch=arch, target_dim=target_feature("EGFR").shape[0]).to(self.device)
        self.mock_weights = True
        if load_if_exists and os.path.exists(SURROGATE_PATH):
            try:
                self.load_weights(SURROGATE_PATH)
                self.mock_weights = False
            except Exception as exc:  # pragma: no cover
                if verbose:
                    print(f"[surrogate] 加载权重失败，回退到模拟权重：{exc}")
                self.load_mock_weights()
        else:
            self.load_mock_weights()

    # ---------- 权重 ----------
    def load_mock_weights(self, seed: int = 142) -> None:
        """确定性初始化模拟权重（无需外部数据即可运行）。"""
        set_seed(seed)
        for module in self.model.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.mock_weights = True

    def save_weights(self, path: str = str(SURROGATE_PATH)) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({"arch": self.arch, "state_dict": self.model.state_dict()}, path)
        self.mock_weights = False

    def load_weights(self, path: str = str(SURROGATE_PATH)) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.arch = ckpt.get("arch", self.arch)
        self.model = BindingAffinityNet(arch=self.arch, target_dim=27).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.mock_weights = False

    # ---------- 物理启发式先验 ----------
    @staticmethod
    def heuristic_prior(smiles: str, target: str) -> float:
        """基于类药描述符的先验，保证模拟权重下也有合理的结合能量级。"""
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            return -4.0
        logp = Descriptors.MolLogP(mol)
        qed = QED.qed(mol)
        arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
        hetero = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() in (7, 8, 15, 16))
        # 类药性、芳香环与杂原子越多，预测结合越强（数值越负）；
        # 纯脂肪长链即使 QED/SA 好看，也不应被误判为强结合。
        base = (
            -4.2
            - 4.0 * qed
            - 0.50 * arom_rings
            - 0.15 * hetero
            - 0.08 * abs(logp - 3.0)
            + TARGET_OFFSET.get(normalize_target(target), 0.0)
        )
        return float(np.clip(base, -11.5, -4.2))

    # ---------- 推理 ----------
    def predict_batch(self, smiles_list: Sequence[str], target: str) -> List[float]:
        if not smiles_list:
            return []
        fps = np.stack([smiles_fingerprint(s) for s in smiles_list])
        tgts = np.stack([target_feature(target, self.metadata) for _ in smiles_list])
        fp_t = torch.tensor(fps, dtype=torch.float32, device=self.device)
        tgt_t = torch.tensor(tgts, dtype=torch.float32, device=self.device)
        self.model.eval()
        with torch.no_grad():
            resid = torch.tanh(self.model(fp_t, tgt_t)).squeeze(-1).cpu().numpy()
        priors = np.array([self.heuristic_prior(s, target) for s in smiles_list])
        # 模拟权重下残差较小；真实训练后可增大 residual_scale
        residual_scale = 0.8 if self.mock_weights else 1.5
        return [float(v) for v in np.clip(priors + residual_scale * resid, -12.0, -3.5)]

    def predict(self, smiles: str, target: str) -> float:
        return self.predict_batch([smiles], target)[0]

    # ---------- 可选：用真实数据微调 ----------
    def fit(
        self,
        smiles_list: Sequence[str],
        labels: Sequence[float],
        target: str,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 32,
    ) -> List[float]:
        """若有 PDBbind 等真实标签，可微调网络（标签单位 kcal/mol）。"""
        fps = np.stack([smiles_fingerprint(s) for s in smiles_list])
        tgts = np.stack([target_feature(target, self.metadata) for _ in smiles_list])
        y = np.array(labels, dtype=np.float32)
        fp_t = torch.tensor(fps, dtype=torch.float32, device=self.device)
        tgt_t = torch.tensor(tgts, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(y, dtype=torch.float32, device=self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        losses: List[float] = []
        self.model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(y_t), device=self.device)
            total = 0.0
            for start in range(0, len(y_t), batch_size):
                idx = perm[start : start + batch_size]
                pred = self.model(fp_t[idx], tgt_t[idx]).squeeze(-1)
                loss = nn.functional.mse_loss(pred, y_t[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            losses.append(total / len(y_t))
        return losses


if __name__ == "__main__":
    predictor = AffinityPredictor(verbose=True)
    samples = ["CCO", "O=C(O)c1ccccc1OC(C)=O", "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"]
    for s in samples:
        print(f"{s[:45]:45s} -> {predictor.predict(s, 'EGFR'):.2f} kcal/mol  (mock={predictor.mock_weights})")
