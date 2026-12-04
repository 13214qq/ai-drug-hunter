"""
llm_optimizer.py — Human-in-the-loop 自然语言分子编辑

工作流：
    用户自然语言指令
      → 规则/LLM 解析为结构化编辑动作
      → RDKit ReactionFromSmarts（局部修饰）或 RWMol（芳环骨架替换）
      → 生成候选产物
      → 用复合 Reward + 对接代理模型重新评分，选出最优产物

离线可用：默认使用关键词规则解析器；若设置了 OPENAI_API_KEY / LLM_API_URL，
则优先调用兼容 OpenAI Chat Completions 协议的 LLM 生成动作 JSON。

示例指令：
    "把 Top1 分子的苯环换成吡啶环，降低毒性"
    "加一个氟原子"
    "去掉硝基"
    "将氯替换成氟"
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from reward import RewardCalculator
from surrogate_model import AffinityPredictor

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# 编辑规则定义
# ---------------------------------------------------------------------------
def benzene_to_pyridine(mol: Chem.Mol) -> List[Chem.Mol]:
    """把一个苯环上的 CH 换成芳香 N（吡啶）。

    说明：RDKit ReactionFromSmarts 在芳香环内替换原子时难以正确 kekulize，
    因此骨架替换使用 RWMol 原子编辑；其余局部修饰统一使用 ReactionFromSmarts。
    """
    ring_info = mol.GetRingInfo()
    for ring in ring_info.AtomRings():
        if len(ring) != 6:
            continue
        if not all(
            mol.GetAtomWithIdx(i).GetIsAromatic()
            and mol.GetAtomWithIdx(i).GetAtomicNum() == 6
            for i in ring
        ):
            continue
        candidates = [i for i in ring if mol.GetAtomWithIdx(i).GetTotalNumHs() > 0]
        if not candidates:
            continue
        rw = Chem.RWMol(mol)
        atom = rw.GetAtomWithIdx(candidates[0])
        atom.SetAtomicNum(7)
        atom.SetFormalCharge(0)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(False)
        out = rw.GetMol()
        try:
            Chem.SanitizeMol(out)
            return [out]
        except Exception:
            continue
    return []


@dataclass
class EditRule:
    name: str
    description: str
    keywords: Sequence[str]
    reaction_smarts: Optional[str] = None
    custom_op: Optional[Callable[[Chem.Mol], List[Chem.Mol]]] = None

    def apply(self, mol: Chem.Mol) -> List[str]:
        products: List[str] = []
        if self.custom_op is not None:
            for p in self.custom_op(mol):
                try:
                    Chem.SanitizeMol(p)
                    smi = Chem.MolToSmiles(p)
                    if smi:
                        products.append(smi)
                except Exception:
                    continue
        elif self.reaction_smarts:
            rxn = AllChem.ReactionFromSmarts(self.reaction_smarts)
            if rxn is None:
                return []
            for prod in rxn.RunReactants((mol,)):
                try:
                    p = prod[0]
                    Chem.SanitizeMol(p)
                    smi = Chem.MolToSmiles(p)
                    if smi:
                        products.append(smi)
                except Exception:
                    continue
        return list(dict.fromkeys(products))


RULES: Dict[str, EditRule] = {
    "benzene_to_pyridine": EditRule(
        name="benzene_to_pyridine",
        description="苯环骨架替换为吡啶环（提升极性与溶解性）",
        keywords=["苯环", "吡啶", "苯换", "benzene", "phenyl", "pyridine", "芳香环"],
        custom_op=benzene_to_pyridine,
    ),
    "remove_nitro": EditRule(
        name="remove_nitro",
        description="去除硝基（降低基因毒性风险）",
        keywords=["硝基", "去硝基", "降低毒性", "降毒", "毒性", "nitro", "toxicity", "detox"],
        reaction_smarts="[*:1][N+](=O)[O-]>>[*:1]",
    ),
    "add_fluoro": EditRule(
        name="add_fluoro",
        description="芳香环引入氟原子（阻断代谢位点、提升膜通透性）",
        keywords=["氟", "加氟", "氟原子", "fluoro", "fluorine", "f 原子"],
        reaction_smarts="[cH:1]>>[c:1]F",
    ),
    "chlorine_to_fluoro": EditRule(
        name="chlorine_to_fluoro",
        description="芳香氯替换为芳香氟",
        keywords=["氯换氟", "氯替换成氟", "氯变成氟", "cl to f", "chlorine to fluorine"],
        reaction_smarts="[c:1]Cl>>[c:1]F",
    ),
    "n_methylate": EditRule(
        name="n_methylate",
        description="NH 氮原子甲基化（提升血脑屏障渗透）",
        keywords=["甲基化", "加甲基", "n-甲基", "methyl", "n-methyl"],
        reaction_smarts="[N;H1:1]>>[N:1]C",
    ),
    "ester_to_acid": EditRule(
        name="ester_to_acid",
        description="酯水解为羧酸（提升水溶性）",
        keywords=["水解", "羧酸", "酯变酸", "溶解度", "ester", "carboxylic acid", "hydrolysis"],
        reaction_smarts="[C:1](=O)[O;X2:2][C;X4:3]>>[C:1](=O)[O:2]",
    ),
    "add_hydroxyl": EditRule(
        name="add_hydroxyl",
        description="芳香环引入羟基（增加氢键供体）",
        keywords=["羟基", "加oh", "酚羟基", "hydroxyl", "oh group"],
        reaction_smarts="[cH:1]>>[c:1]O",
    ),
    "remove_epoxide": EditRule(
        name="remove_epoxide",
        description="去除环氧烷（降低强烷化风险）",
        keywords=["环氧", "epoxide", "烷化剂"],
        reaction_smarts="[C:1]1[O:2][C:3]1>>[C:1]=[C:3]",
    ),
}


# ---------------------------------------------------------------------------
# 指令解析
# ---------------------------------------------------------------------------
def parse_instruction_rule_based(instruction: str) -> List[str]:
    """离线关键词解析，返回有序去重动作名。"""
    text = instruction.lower()
    actions: List[str] = []
    # 顺序敏感：先判断更具体的规则
    priority = [
        "chlorine_to_fluoro",
        "benzene_to_pyridine",
        "remove_nitro",
        "remove_epoxide",
        "ester_to_acid",
        "n_methylate",
        "add_fluoro",
        "add_hydroxyl",
    ]
    for name in priority:
        rule = RULES[name]
        if any(kw.lower() in text for kw in rule.keywords):
            actions.append(name)
    # "把苯环换成吡啶环" 同时命中 "苯环" 与 "吡啶"，只保留一个
    if "benzene_to_pyridine" in actions and "chlorine_to_fluoro" not in actions:
        pass
    return actions


def parse_instruction_llm(instruction: str, timeout: float = 12.0) -> Optional[List[str]]:
    """可选：调用 OpenAI 兼容 LLM，把自然语言转成动作 JSON。失败返回 None。"""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    url = os.environ.get("LLM_API_URL", "https://api.openai.com/v1/chat/completions")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    rule_desc = "\n".join(f"- {k}: {v.description}" for k, v in RULES.items())
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是药物化学助手。请把用户的分子修改指令转换为 JSON 动作列表，"
                    "只能从下列动作名中选择，输出格式严格为 {\"actions\": [\"...\"]}，不要额外文字。\n"
                    + rule_desc
                ),
            },
            {"role": "user", "content": instruction},
        ],
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        content = result["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        actions = [a for a in parsed.get("actions", []) if a in RULES]
        return actions or None
    except (urllib.error.URLError, KeyError, ValueError, json.JSONDecodeError, TimeoutError):
        return None


def parse_instruction(instruction: str) -> List[str]:
    actions = parse_instruction_llm(instruction)
    if actions:
        return actions
    return parse_instruction_rule_based(instruction)


# ---------------------------------------------------------------------------
# 评估与优化主入口
# ---------------------------------------------------------------------------
def evaluate_molecule(
    smiles: str,
    target: str,
    predictor: AffinityPredictor,
    calc: RewardCalculator,
) -> Dict[str, float]:
    affinity = predictor.predict(smiles, target)
    bd = calc.evaluate(smiles, affinity)
    return {
        "smiles": smiles,
        "qed": round(bd.qed, 4),
        "sa_score": round(bd.sa_score, 3),
        "sa_reward": round(bd.sa_reward, 4),
        "binding_energy": round(affinity, 3),
        "reward": round(bd.reward, 4),
        "toxicity_hits": bd.toxicity_hits,
        "valid": bd.valid,
    }


def optimize(
    smiles: str,
    instruction: str,
    target: str = "EGFR",
    predictor: Optional[AffinityPredictor] = None,
    calc: Optional[RewardCalculator] = None,
) -> Dict[str, object]:
    """执行自然语言编辑，返回原分子/新分子及前后指标对比。"""
    predictor = predictor or AffinityPredictor()
    calc = calc or RewardCalculator()
    actions = parse_instruction(instruction)
    before = evaluate_molecule(smiles, target, predictor, calc)

    result: Dict[str, object] = {
        "instruction": instruction,
        "parsed_actions": actions,
        "original_smiles": smiles,
        "optimized_smiles": smiles,
        "changed": False,
        "before": before,
        "after": before,
        "action_details": [],
        "notes": [],
    }
    if not actions:
        result["notes"].append(
            "未识别到可执行的编辑动作。可尝试：'把苯环换成吡啶环'、'加一个氟原子'、'去掉硝基'。"
        )
        return result

    current = smiles
    details: List[str] = []
    for action in actions:
        rule = RULES[action]
        mol = Chem.MolFromSmiles(current)
        if mol is None:
            result["notes"].append(f"当前分子非法，跳过动作 {action}")
            break
        candidates = rule.apply(mol)
        if not candidates:
            result["notes"].append(f"动作 {rule.description} 在分子上没有可修饰位点")
            continue
        # 用复合奖励挑选该动作下的最优产物（含代理模型结合能）
        scored = [(s, evaluate_molecule(s, target, predictor, calc)) for s in candidates]
        scored.sort(key=lambda item: item[1]["reward"], reverse=True)
        current = scored[0][0]
        details.append(f"{rule.description} → {current}")
    result["optimized_smiles"] = current
    result["changed"] = current != smiles
    result["action_details"] = details
    result["after"] = evaluate_molecule(current, target, predictor, calc)
    if result["changed"]:
        delta = result["after"]["reward"] - before["reward"]  # type: ignore[operator]
        result["notes"].append(f"优化后复合奖励变化：{delta:+.4f}")
    return result


def suggest_edits(smiles: str) -> List[str]:
    """列出当前分子可执行的编辑建议。"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    suggestions = []
    for name, rule in RULES.items():
        if rule.apply(mol):
            suggestions.append(rule.description)
    return suggestions


if __name__ == "__main__":
    test_smiles = "O=[N+]([O-])c1ccccc1C"
    for instruction in ["把苯环换成吡啶环，降低毒性", "加一个氟原子", "无意义指令"]:
        out = optimize(test_smiles, instruction, "EGFR")
        print("\n指令:", instruction)
        print("动作:", out["parsed_actions"])
        print("新分子:", out["optimized_smiles"])
        print("奖励:", out["before"]["reward"], "->", out["after"]["reward"])
        print("备注:", out["notes"])
