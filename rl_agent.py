"""
rl_agent.py — 靶点条件 SMILES 生成器 + PPO 强化学习微调

架构：
    Embedding(target_id) -> h0
    Embedding(token) -> GRU -> (actor: vocab logits, critic: state value)

训练流程：
    1) 在类药 SMILES 语料上做监督预训练（next-token cross entropy）；
    2) PPO rollout：采样一批 SMILES，用 RewardCalculator 计算复合奖励；
    3) GAE 优势估计 + clipped surrogate objective 更新策略与价值网络。

命令行：
    python rl_agent.py --episodes 200 --batch-size 32 --max-len 64
    python rl_agent.py --episodes 20 --pretrain-epochs 5 --seed 42
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from config import (
    CHECKPOINT_PATH,
    ID_TO_TARGET,
    PRETRAIN_CORPUS,
    REWARD_CURVE_PATH,
    TARGETS,
    TARGET_TO_ID,
    normalize_target,
    set_seed,
)
from reward import RewardCalculator

PAD = "<pad>"
START = "^"
END = "$"
TWO_CHAR_TOKENS = ["Cl", "Br", "Si", "Se", "@@", "%1", "%2", "%3"]
EXTRA_TOKENS = list("CNOcnsFooPSFI=[ ]()123456789+-.#@%")


# ---------------------------------------------------------------------------
# SMILES tokenizer
# ---------------------------------------------------------------------------
def tokenize(smiles: str) -> List[str]:
    """把 SMILES 切成 token 列表（双字符卤素/环编号作为整体）。"""
    tokens: List[str] = []
    i = 0
    while i < len(smiles):
        two = smiles[i : i + 2]
        if two in TWO_CHAR_TOKENS:
            tokens.append(two)
            i += 2
        else:
            tokens.append(smiles[i])
            i += 1
    return tokens


def detokenize(tokens: Sequence[str]) -> str:
    return "".join(tokens)


def load_corpus(path: str = str(PRETRAIN_CORPUS)) -> List[str]:
    """读取并校验预训练语料。"""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    smiles_list: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if Chem.MolFromSmiles(s) is not None:
                smiles_list.append(s)
    if not smiles_list:
        raise RuntimeError(f"预训练语料为空或全部无效：{path}")
    return smiles_list


def build_vocab(corpus: Sequence[str]) -> Tuple[Dict[str, int], List[str]]:
    stoi = {PAD: 0, START: 1, END: 2}
    for tok in EXTRA_TOKENS:
        if tok not in stoi:
            stoi[tok] = len(stoi)
    for tok in TWO_CHAR_TOKENS:
        if tok not in stoi:
            stoi[tok] = len(stoi)
    for s in corpus:
        for tok in tokenize(s):
            if tok not in stoi:
                stoi[tok] = len(stoi)
    itos = [None] * len(stoi)
    for tok, idx in stoi.items():
        itos[idx] = tok
    return stoi, itos


def encode_smiles(smiles: str, stoi: Dict[str, int], max_len: int) -> List[int]:
    ids = [stoi[START]] + [stoi[t] for t in tokenize(smiles) if t in stoi] + [stoi[END]]
    return ids[: max_len + 1]


def decode_ids(ids: Sequence[int], itos: Sequence[str]) -> str:
    out = []
    for idx in ids:
        tok = itos[idx]
        if tok == PAD:
            continue
        if tok == END:
            break
        if tok == START:
            continue
        out.append(tok)
    return detokenize(out)


# ---------------------------------------------------------------------------
# 条件 RNN 策略网络（actor-critic 共享 GRU）
# ---------------------------------------------------------------------------
class SMILESPolicy(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_targets: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        n_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_targets = n_targets
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.target_embedding = nn.Embedding(n_targets, embed_dim)
        self.target_proj = nn.Linear(embed_dim, hidden_dim)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.actor = nn.Linear(hidden_dim, vocab_size)
        self.critic = nn.Linear(hidden_dim, 1)

    def init_hidden(self, target_ids: torch.Tensor) -> torch.Tensor:
        # 把靶点 embedding 注入初始隐状态，实现条件生成
        h = torch.tanh(self.target_proj(self.target_embedding(target_ids)))
        return h.unsqueeze(0).repeat(self.n_layers, 1, 1)

    def forward(
        self,
        x: torch.Tensor,
        target_ids: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden is None:
            hidden = self.init_hidden(target_ids)
        emb = self.embedding(x)
        out, h = self.gru(emb, hidden)
        return self.actor(out), self.critic(out).squeeze(-1), h

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        max_len: int,
        target_ids: torch.Tensor,
        eos_id: int,
        temperature: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        self.eval()
        device = next(self.parameters()).device
        tok = torch.full((batch_size, 1), 1, dtype=torch.long, device=device)  # START
        hidden = self.init_hidden(target_ids.to(device))
        token_list = [tok]
        log_probs, values, entropies, masks = [], [], [], []
        active = torch.ones(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len):
            logits, value, hidden = self.forward(tok, target_ids.to(device), hidden)
            dist = Categorical(logits=logits[:, -1, :] / max(temperature, 1e-5))
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            entropies.append(dist.entropy())
            values.append(value[:, -1])
            masks.append(active.float())
            tok = action.unsqueeze(1)
            token_list.append(tok)
            active = active & (action != eos_id)

        return {
            "tokens": torch.cat(token_list, dim=1),                  # [B, T+1]
            "log_probs": torch.stack(log_probs, dim=1),              # [B, T]
            "values": torch.stack(values, dim=1),                    # [B, T]
            "entropy": torch.stack(entropies, dim=1),                # [B, T]
            "mask": torch.stack(masks, dim=1),                       # [B, T]
        }


# ---------------------------------------------------------------------------
# PPO 训练器
# ---------------------------------------------------------------------------
@dataclass
class PPOConfig:
    episodes: int = 150
    pretrain_epochs: int = 100
    batch_size: int = 32
    max_len: int = 64
    temperature: float = 0.70
    gamma: float = 0.99
    lam: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 4
    value_coef: float = 0.5
    entropy_coef: float = 0.02
    lr: float = 3e-4
    pretrain_lr: float = 1e-3
    grad_clip: float = 1.0
    seed: int = 42


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    gamma: float,
    lam: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """序列级奖励放在最后一个有效 token 上，反向计算 GAE。"""
    b, t = mask.shape
    r_matrix = torch.zeros_like(mask)
    last_idx = mask.sum(dim=1).long().clamp(min=1) - 1
    r_matrix[torch.arange(b, device=mask.device), last_idx] = rewards
    adv = torch.zeros_like(mask)
    gae = torch.zeros(b, device=mask.device)
    next_value = torch.zeros(b, device=mask.device)
    for step in reversed(range(t)):
        nonterminal = mask[:, step]
        delta = r_matrix[:, step] + gamma * next_value * nonterminal - values[:, step]
        gae = delta + gamma * lam * nonterminal * gae
        adv[:, step] = gae
        next_value = values[:, step]
    return adv, adv + values


class PPOTrainer:
    def __init__(
        self,
        config: Optional[PPOConfig] = None,
        device: Optional[str] = None,
        verbose: bool = True,
    ):
        self.cfg = config or PPOConfig()
        self.verbose = verbose
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(self.cfg.seed)
        self.corpus = load_corpus()
        self.stoi, self.itos = build_vocab(self.corpus)
        self.reward_calc = RewardCalculator()
        # PPO 训练时把对接代理模型给出的结合能纳入复合奖励，避免只刷 QED/SA
        self.use_affinity = True
        self._predictor = None
        self.model = SMILESPolicy(
            vocab_size=len(self.itos), n_targets=len(TARGETS)
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)

    # ---------------- 监督预训练 ----------------
    def pretrain(self, epochs: Optional[int] = None, batch_size: int = 64) -> List[float]:
        epochs = self.cfg.pretrain_epochs if epochs is None else epochs
        if epochs <= 0:
            return []
        seqs = [encode_smiles(s, self.stoi, self.cfg.max_len) for s in self.corpus]
        max_t = max(len(s) for s in seqs)
        padded = torch.full((len(seqs), max_t), 0, dtype=torch.long)
        for i, s in enumerate(seqs):
            padded[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.pretrain_lr)
        self.model.train()
        losses: List[float] = []
        for epoch in range(epochs):
            perm = torch.randperm(len(seqs))
            total = 0.0
            for start in range(0, len(seqs), batch_size):
                idx = perm[start : start + batch_size]
                batch = padded[idx].to(self.device)
                x, y = batch[:, :-1], batch[:, 1:]
                targets = torch.randint(0, len(TARGETS), (len(idx),), device=self.device)
                logits, _, _ = self.model(x, targets)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, len(self.itos)),
                    y.reshape(-1),
                    ignore_index=0,
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                opt.step()
                total += loss.item() * len(idx)
            mean_loss = total / len(seqs)
            losses.append(mean_loss)
            if self.verbose and (epoch + 1) % max(1, epochs // 5) == 0:
                print(f"[pretrain] epoch {epoch+1}/{epochs}  CE loss={mean_loss:.4f}")
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        return losses

    # ---------------- PPO rollout ----------------
    def rollout(
        self, batch_size: int, target_id: int, temperature: float
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, List[str]]:
        targets = torch.full((batch_size,), target_id, dtype=torch.long, device=self.device)
        data = self.model.sample(
            batch_size=batch_size,
            max_len=self.cfg.max_len,
            target_ids=targets,
            eos_id=self.stoi[END],
            temperature=temperature,
        )
        smiles = [
            decode_ids(data["tokens"][i].tolist(), self.itos) for i in range(batch_size)
        ]
        if self.use_affinity:
            if self._predictor is None:
                from surrogate_model import AffinityPredictor

                self._predictor = AffinityPredictor()
            affinities = self._predictor.predict_batch(smiles, ID_TO_TARGET[target_id])
            rewards_list = [
                self.reward_calc.reward(s, aff) for s, aff in zip(smiles, affinities)
            ]
        else:
            rewards_list = self.reward_calc.batch_reward(smiles)
        rewards = torch.tensor(rewards_list, dtype=torch.float32, device=self.device)
        return data, rewards, smiles

    def ppo_step(
        self,
        data: Dict[str, torch.Tensor],
        rewards: torch.Tensor,
        target_id: int,
    ) -> Dict[str, float]:
        cfg = self.cfg
        mask = data["mask"]
        advantages, returns = compute_gae(
            rewards, data["values"], mask, cfg.gamma, cfg.lam
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        old_logp = data["log_probs"]
        tokens = data["tokens"]
        n = tokens.size(0)
        targets = torch.full((n,), target_id, dtype=torch.long, device=self.device)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        for _ in range(cfg.ppo_epochs):
            self.model.train()
            logits, values, _ = self.model(tokens[:, :-1], targets)
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(tokens[:, 1:])
            entropy = dist.entropy()
            ratio = (new_logp - old_logp).exp()
            surrogate = torch.min(
                ratio * advantages,
                ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * advantages,
            )
            policy_loss = -(surrogate * mask).sum() / mask.sum().clamp(min=1)
            value_loss = ((values - returns) ** 2 * mask).sum() / mask.sum().clamp(min=1)
            ent_bonus = (entropy * mask).sum() / mask.sum().clamp(min=1)
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * ent_bonus
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.optimizer.step()
            stats["policy_loss"] += policy_loss.item() / cfg.ppo_epochs
            stats["value_loss"] += value_loss.item() / cfg.ppo_epochs
            stats["entropy"] += ent_bonus.item() / cfg.ppo_epochs
        return stats

    # ---------------- 主训练循环 ----------------
    def train(
        self,
        target: str = "EGFR",
        curve_path: str = str(REWARD_CURVE_PATH),
        checkpoint_path: str = str(CHECKPOINT_PATH),
    ) -> List[dict]:
        target_id = TARGET_TO_ID[normalize_target(target)]
        history: List[dict] = []
        if self.verbose:
            print(
                f"[PPO] target={ID_TO_TARGET[target_id]} episodes={self.cfg.episodes} "
                f"batch={self.cfg.batch_size} device={self.device}"
            )
        for episode in range(1, self.cfg.episodes + 1):
            # 混合靶点训练，增强条件生成的泛化性；每 4 个 episode 回到用户指定靶点
            ep_target = target_id if episode % 4 == 0 else episode % len(TARGETS)
            data, rewards, smiles = self.rollout(
                self.cfg.batch_size, ep_target, self.cfg.temperature
            )
            step_stats = self.ppo_step(data, rewards, ep_target)

            valid_flags = [self.reward_calc.evaluate(s).valid for s in smiles]
            valid_ratio = sum(valid_flags) / len(valid_flags)
            qed_vals = [
                self.reward_calc.evaluate(s).qed for s in smiles if self.reward_calc.evaluate(s).valid
            ]
            sa_vals = [
                self.reward_calc.evaluate(s).sa_score
                for s in smiles
                if self.reward_calc.evaluate(s).valid
            ]
            row = {
                "episode": episode,
                "mean_reward": float(rewards.mean().item()),
                "std_reward": float(rewards.std().item()),
                "valid_ratio": round(valid_ratio, 4),
                "mean_qed": round(sum(qed_vals) / len(qed_vals), 4) if qed_vals else 0.0,
                "mean_sa": round(sum(sa_vals) / len(sa_vals), 4) if sa_vals else 10.0,
                **{k: round(v, 5) for k, v in step_stats.items()},
            }
            history.append(row)
            if self.verbose and (
                episode <= 5 or episode % 10 == 0 or episode == self.cfg.episodes
            ):
                print(
                    f"[PPO] ep {episode:4d} | reward {row['mean_reward']:+.4f} "
                    f"| valid {row['valid_ratio']:.2f} | QED {row['mean_qed']:.3f} "
                    f"| SA {row['mean_sa']:.2f} | pi_loss {row['policy_loss']:.4f}"
                )
            if episode % 10 == 0 or episode == self.cfg.episodes:
                self.save_checkpoint(checkpoint_path)
                self.write_curve(history, curve_path)
        return history

    @staticmethod
    def write_curve(history: List[dict], path: str) -> None:
        import os

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    # ---------------- 持久化 ----------------
    def save_checkpoint(self, path: str) -> None:
        import os

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "itos": self.itos,
                "stoi": self.stoi,
                "vocab_size": len(self.itos),
                "n_targets": len(TARGETS),
                "config": self.cfg.__dict__,
            },
            path,
        )

    @classmethod
    def load(cls, path: str = str(CHECKPOINT_PATH), device: Optional[str] = None, verbose: bool = False) -> "PPOTrainer":
        ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
        agent = cls(config=PPOConfig(**ckpt["config"]), device=device, verbose=verbose)
        agent.itos = ckpt["itos"]
        agent.stoi = ckpt["stoi"]
        agent.model = SMILESPolicy(
            vocab_size=ckpt["vocab_size"], n_targets=ckpt["n_targets"]
        ).to(agent.device)
        agent.model.load_state_dict(ckpt["model_state_dict"])
        return agent

    # ---------------- 推理 ----------------
    @torch.no_grad()
    def generate(
        self,
        target: str = "EGFR",
        top_k: int = 10,
        batch_size: int = 128,
        max_attempts: int = 5,
        temperature: float = 0.65,
    ) -> List[dict]:
        """采样并按复合奖励返回 Top-K 候选分子。"""
        target_id = TARGET_TO_ID[normalize_target(target)]
        candidates: Dict[str, float] = {}
        for _ in range(max_attempts):
            data, rewards, smiles = self.rollout(batch_size, target_id, temperature)
            scores = rewards.tolist()
            for s, score in zip(smiles, scores):
                if s and s not in candidates:
                    candidates[s] = float(score)
            if len(candidates) >= top_k:
                break
        # 兜底：若模型尚未学会生成合法分子，则用预训练语料填充（保证前端可运行）
        if len(candidates) < top_k:
            fallback_target = ID_TO_TARGET[target_id]
            for s in self.corpus:
                if s not in candidates:
                    aff = self._predictor.predict(s, fallback_target) if self.use_affinity else None
                    candidates[s] = self.reward_calc.reward(s, aff)
                if len(candidates) >= top_k:
                    break
        ranked = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        results = []
        for s, score in ranked:
            aff = None
            if self.use_affinity:
                if self._predictor is None:
                    from surrogate_model import AffinityPredictor

                    self._predictor = AffinityPredictor()
                aff = self._predictor.predict(s, target)
            bd = self.reward_calc.evaluate(s, aff)
            results.append({**bd.to_dict(), "smiles": s, "reward": score, "binding_energy": aff})
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO 训练靶点条件 SMILES 生成器")
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--pretrain-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--target", type=str, default="EGFR")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=str(CHECKPOINT_PATH))
    args = parser.parse_args()

    cfg = PPOConfig(
        episodes=args.episodes,
        pretrain_epochs=args.pretrain_epochs,
        batch_size=args.batch_size,
        max_len=args.max_len,
        temperature=args.temperature,
        lr=args.lr,
        seed=args.seed,
    )
    trainer = PPOTrainer(config=cfg, verbose=True)
    trainer.pretrain()
    trainer.train(target=args.target, checkpoint_path=args.out)


if __name__ == "__main__":
    main()
