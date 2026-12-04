"""端到端冒烟测试：模型加载 → 生成 → 评估 → 优化 → 3D → 报告 → PPT。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CHECKPOINT_PATH
from llm_optimizer import optimize
from molecule_utils import admet_profile, generate_report, mol_to_molblock_3d
from pptx_export import build_pitch_deck
from reward import RewardCalculator
from rl_agent import PPOTrainer
from surrogate_model import AffinityPredictor


def main() -> None:
    assert os.path.exists(CHECKPOINT_PATH), f"缺少权重：{CHECKPOINT_PATH}"
    agent = PPOTrainer.load(CHECKPOINT_PATH, verbose=False)
    predictor = AffinityPredictor()
    calc = RewardCalculator()

    candidates = agent.generate(target="EGFR", top_k=10, batch_size=64)
    assert len(candidates) == 10
    assert any(c["valid"] for c in candidates), "生成结果中没有合法分子"

    target = "EGFR"
    enriched = []
    for c in candidates:
        aff = predictor.predict(c["smiles"], target)
        bd = calc.evaluate(c["smiles"], aff)
        enriched.append({**c, "binding_energy": aff, "qed": bd.qed, "sa_score": bd.sa_score, "reward": bd.reward})

    top = enriched[0]
    profile = admet_profile(top["smiles"])
    assert set(profile) == {"Absorption", "Distribution", "Metabolism", "Excretion", "Safety"}
    molblock = mol_to_molblock_3d(top["smiles"])
    assert molblock and "V2000" in molblock, "3D 构象生成失败"

    opt = optimize(top["smiles"], "把苯环换成吡啶环，降低毒性", target, predictor, calc)
    assert opt["optimized_smiles"], "优化结果为空"

    report = generate_report(target, enriched, opt)
    assert "# AI 靶向分子生成与优化科研报告" in report

    deck_path = build_pitch_deck(target, enriched, opt)
    assert deck_path.exists() and deck_path.stat().st_size > 10_000, "路演 PPT 生成失败"

    print("[OK] 生成/评估/ADMET/3D/优化/报告/PPT 全流程通过")
    print(f"  PPT: {deck_path}")
    print(f"  Top1: {top['smiles']} reward={top['reward']:.4f} binding={top['binding_energy']:.2f}")
    print(f"  优化: {opt['parsed_actions']} -> {opt['optimized_smiles']}")


if __name__ == "__main__":
    main()
