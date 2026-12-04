"""项目全局配置：路径、靶点表、随机种子。"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

# 支持的靶点。target_id 会作为条件向量送入生成器和对接代理模型。
TARGETS = ["EGFR", "ALK", "BRAF", "HER2", "CDK2", "GENERIC"]
TARGET_TO_ID = {name: idx for idx, name in enumerate(TARGETS)}
ID_TO_TARGET = {idx: name for name, idx in TARGET_TO_ID.items()}

PRETRAIN_CORPUS = DATA_DIR / "pretrain_smiles.txt"
TARGET_METADATA = DATA_DIR / "targets.json"
CHECKPOINT_PATH = MODELS_DIR / "ppo_agent.pt"
SURROGATE_PATH = MODELS_DIR / "surrogate_mock.pt"
REWARD_CURVE_PATH = OUTPUTS_DIR / "reward_curve.csv"
REPORT_PATH = OUTPUTS_DIR / "research_report.md"

SEED = 42


def normalize_target(target: str) -> str:
    """把用户输入（如 'egfr', 'EGFR 激酶'）规范到 TARGETS 中的名字。"""
    if not target:
        return "GENERIC"
    t = target.strip().upper()
    for name in TARGETS:
        if name in t:
            return name
    return "GENERIC"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
