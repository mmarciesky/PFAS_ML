"""
Module 3: D3PM — Discrete Denoising Diffusion Probabilistic Models
==================================================================
Discrete diffusion over 2D molecular graphs for PFAS generation.
SMILES in, SMILES out. No 3D coordinates.

Why D3PM for molecules?
-----------------------
Modules 1 and 2 treated atom and bond types as continuous vectors
and added Gaussian noise. This causes the bond loss problem we saw
in Module 1 — MSE on continuous relaxations of discrete categories
is a poor training signal.

D3PM (Austin et al. 2021, DiGress Vignac et al. 2023) treats atom
and bond types as what they actually are: DISCRETE CATEGORIES.

Instead of adding Gaussian noise, D3PM uses a CATEGORICAL TRANSITION
MATRIX to corrupt molecules. At each step, each atom type can randomly
transition to another type (or to MASK).

Forward process (categorical corruption)
-----------------------------------------
At each timestep t, every atom transitions according to:

    q(x_t | x_{t-1}) = x_{t-1} @ Q_t

where Q_t is a transition matrix of shape (num_classes, num_classes).
Q_t[i,j] = probability of transitioning from class i to class j.

We use the ABSORBING state diffusion — every atom can either:
    - stay the same (with probability 1 - beta_t)
    - transition to MASK (with probability beta_t)

The transition matrix looks like:
    Q_t = (1 - beta_t) * I  +  beta_t * (e_mask @ 1^T)

where e_mask is a one-hot vector for the MASK token.

At t=T, every atom is MASK with high probability.
The reverse process learns to recover real atom types from MASK.

Direct jump formula (like DDPM's x_t = sqrt(ab)*x0 + noise):
    q(x_t | x_0) = x_0 @ Q_bar_t

where Q_bar_t = Q_1 @ Q_2 @ ... @ Q_t (product of transition matrices).

For the absorbing diffusion:
    Q_bar_t[i,j] = alpha_bar_t    if i == j and i != MASK
                   1 - alpha_bar_t if j == MASK and i != MASK
                   1               if i == j == MASK
                   0               otherwise

where alpha_bar_t = prod_{s=1}^{t} (1 - beta_s).

This means: at timestep t, each real atom stays itself with
probability alpha_bar_t, and becomes MASK with probability 1 - alpha_bar_t.

Network output
--------------
Unlike DDPM (predicts noise) and SMLD (predicts score),
D3PM predicts x_0 DIRECTLY:

    p_theta(x_0 | x_t) = softmax(network(x_t, t))

The network outputs logits over all atom/bond categories.
We apply cross entropy loss against the true x_0.

Why predict x_0 directly?
Because we know x_t and we know the transition matrix Q_bar_t.
Given a prediction of x_0, we can compute the reverse posterior
analytically using Bayes' theorem:

    q(x_{t-1} | x_t, x_0) ∝ q(x_t | x_{t-1}) * q(x_{t-1} | x_0)

This posterior is also categorical and has a closed form.

Loss function
-------------
Cross entropy between predicted x_0 logits and true x_0:

    L = CE(logits_X, X0_categories) + CE(logits_A, A0_categories)

This is much better suited to discrete data than MSE.
The model is penalised for predicting the wrong atom type,
not for being slightly off in a continuous space.

Backbone
--------
GRAPH TRANSFORMER instead of MPNN.

Why the upgrade?
The attention mechanism in a Transformer lets each atom learn
WHICH other atoms to pay attention to. For PFAS molecules this
matters — a masked Carbon next to fluorines in a chain is very
different from a masked Carbon in a ring.

MPNN treats all neighbours equally (sum aggregation).
Graph Transformer uses attention weights — each atom learns
"how much should I listen to atom j when updating myself?"

Architecture:
    Input projection → L × GraphTransformerLayer → Output heads

Each GraphTransformerLayer:
    Multi-head self-attention on nodes (with edge bias)
    Feed-forward network on nodes
    Edge update MLP
    All with LayerNorm and residual connections
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdmolops
from typing import Optional

from src.Data_Features import (
    ATOM_MASK_IDX,
    ATOM_EMPTY_IDX,
    NUM_ATOM_FEATURES_WITH_MASK as F_ATOM,
    NUM_BOND_FEATURES as F_BOND,
    MAX_ATOMS, ATOM_TYPES,
)
from src.Dataset import get_dataloader

DEVICE = torch.device("cuda")

NUM_ATOM_CLASSES = F_ATOM        # 69 — includes MASK (67) and EMPTY (68)

# Bond classes: the 12 features from Data_Features.py (bond type one-hot +
# stereo one-hot + 3 binary flags) treated as one categorical distribution,
# PLUS one dedicated MASK class appended on top.
#
# Why a dedicated bond MASK is necessary:
# Index 0 of the 12-feature vector means "bond type = NONE" — a real,
# valid final answer for most atom pairs (most pairs genuinely have no
# bond). If we reuse index 0 as the absorbing/diffusing state too, the
# reverse process can't tell "still being denoised" apart from "correctly
# resolved to no bond" — it keeps re-rolling pairs that already finished,
# and the bernoulli unmasking noise drowns out the trained model's signal.
# This is exactly what produced the all-disconnected-atoms output.
BOND_MASK_IDX     = F_BOND       # index 12 — new dedicated absorbing state
NUM_BOND_CLASSES  = F_BOND + 1   # 13 — original 12 + MASK


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Absorbing Diffusion Schedule & Forward Process
# ══════════════════════════════════════════════════════════════════════════════

class AbsorbingDiffusionSchedule:
    """
    Absorbing state diffusion schedule for D3PM.

    Every atom/bond feature independently transitions to the MASK
    (absorbing) state with increasing probability over timesteps.

    For atom features:
        - The MASK token is index ATOM_MASK_IDX (67)
        - At t=T, every atom is MASK with probability ~1

    For bond features:
        - The absorbing state is index 0 (no-bond / all zeros)
        - At t=T, every bond feature is absorbed with probability ~1

    Uses the same cosine alpha_bar schedule as DDPM for smooth
    signal degradation.

    Attributes (float32, shape (T+1,), on CUDA)
    -------------------------------------------
    alpha_bar : probability of staying in original state at time t
                alpha_bar[0] ≈ 1.0  (clean)
                alpha_bar[T] ≈ 0.0  (fully absorbed)
    beta      : per-step absorption probability = 1 - alpha/alpha_prev
    """

    def __init__(self, T: int = 500, s: float = 0.008):
        self.T = T

        # cosine schedule — same as Module 1
        steps     = torch.arange(T + 1, dtype=torch.float64)
        f         = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar = torch.clamp(f / f[0], min=1e-5)

        # per-step absorption probability
        alpha          = alpha_bar[1:] / alpha_bar[:-1]
        alpha          = torch.clamp(alpha, min=1e-5, max=1.0)
        alpha          = torch.cat([torch.ones(1, dtype=torch.float64), alpha])
        beta           = 1.0 - alpha

        self.alpha_bar = alpha_bar.float().cuda()
        self.alpha     = alpha.float().cuda()
        self.beta      = beta.float().cuda()

    def __repr__(self):
        return (f"AbsorbingDiffusionSchedule(T={self.T}, "
                f"alpha_bar_T={self.alpha_bar[-1].item():.2e})")


def q_sample_discrete(
    x0_indices:  torch.Tensor,
    t:           torch.Tensor,
    schedule:    AbsorbingDiffusionSchedule,
    mask_idx:    int,
    num_classes: int,
) -> torch.Tensor:
    """
    Sample x_t from the absorbing diffusion process.

    Each element independently:
        - stays as x_0 with probability alpha_bar_t
        - becomes MASK with probability 1 - alpha_bar_t

    Parameters
    ----------
    x0_indices  : (B, ...) long — class indices of clean data
    t           : (B,) long — timestep per sample
    schedule    : AbsorbingDiffusionSchedule
    mask_idx    : index of the absorbing/MASK state
    num_classes : total number of classes

    Returns
    -------
    x_t_indices : (B, ...) long — corrupted class indices
    """
    # probability of staying as x_0
    extra     = x0_indices.dim() - 1
    t_view    = t.view(-1, *([1] * extra))
    alpha_bar = schedule.alpha_bar[t_view]        # broadcast to x0 shape

    # sample whether each position stays or gets absorbed
    stay = torch.bernoulli(alpha_bar.expand_as(x0_indices.float())).bool()

    # where not staying → replace with mask_idx
    x_t = torch.where(stay, x0_indices, torch.full_like(x0_indices, mask_idx))

    return x_t


def indices_to_onehot(indices: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Convert class index tensor to one-hot float tensor."""
    return F.one_hot(indices, num_classes=num_classes).float()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Graph Transformer Network
# ══════════════════════════════════════════════════════════════════════════════
#
# Graph Transformer with:
#   - Multi-head self-attention on nodes
#   - Edge features used as attention bias (not just node features)
#   - Feed-forward network after attention
#   - Edge update MLP
#   - All with pre-LayerNorm and residual connections

class SinusoidalTimeEmbedding(nn.Module):
    """t (integer) -> e_t in R^d_model."""

    def __init__(self, d_model: int):
        super().__init__()
        assert d_model % 2 == 0
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half  = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=DEVICE) / (half - 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        pe   = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(pe)


class GraphTransformerLayer(nn.Module):
    """
    One Graph Transformer layer.

    Key difference from MPNNLayer:
    Instead of computing messages between all pairs equally,
    attention WEIGHTS each pair by learned relevance:

        attention(i,j) = softmax( (Q_i · K_j + bias_ij) / sqrt(d_head) )

    Where:
        Q_i = query vector for atom i (what am I looking for?)
        K_j = key vector for atom j   (what do I offer?)
        bias_ij = learned bias from edge features (bond context)

    Atoms with high attention weights contribute more to the update.
    This lets the network learn "Carbon next to Fluorine in a chain
    is more informative than Carbon next to a masked atom."

    Parameters
    ----------
    d_h     : hidden dimension
    n_heads : number of attention heads
              Each head learns different relationship patterns.
              d_h must be divisible by n_heads.
    """

    def __init__(self, d_h: int, n_heads: int = 8):
        super().__init__()
        assert d_h % n_heads == 0
        self.d_h     = d_h
        self.n_heads = n_heads
        self.d_head  = d_h // n_heads

        # ── attention projections ─────────────────────────────────────────
        self.q_proj = nn.Linear(d_h, d_h, bias=False)   # queries
        self.k_proj = nn.Linear(d_h, d_h, bias=False)   # keys
        self.v_proj = nn.Linear(d_h, d_h, bias=False)   # values
        self.o_proj = nn.Linear(d_h, d_h)               # output

        # edge features contribute a bias to attention scores
        # this lets bond type influence how much atoms attend to each other
        self.edge_bias = nn.Linear(d_h, n_heads, bias=False)

        # time conditioning — adds e_t to node features before attention
        self.time_proj = nn.Linear(d_h, d_h)

        # ── feed-forward network ──────────────────────────────────────────
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_h),
            nn.Linear(d_h, d_h * 4),
            nn.GELU(),                  # GELU instead of SiLU — standard in Transformers
            nn.Linear(d_h * 4, d_h),
        )

        # ── edge update ───────────────────────────────────────────────────
        self.edge_update = nn.Sequential(
            nn.LayerNorm(d_h * 3),      # e_ij || h_i || h_j
            nn.Linear(d_h * 3, d_h * 2),
            nn.GELU(),
            nn.Linear(d_h * 2, d_h),
        )

        # layer norms
        self.norm1 = nn.LayerNorm(d_h)
        self.norm2 = nn.LayerNorm(d_h)

    def forward(
        self,
        h:        torch.Tensor,    # (B, N, d_h)
        e:        torch.Tensor,    # (B, N, N, d_h)
        e_t:      torch.Tensor,    # (B, d_h)
        pad_mask: torch.Tensor,    # (B, N) True=padding
    ) -> tuple[torch.Tensor, torch.Tensor]:

        B, N, d_h = h.shape

        # ── time conditioning ─────────────────────────────────────────────
        # add time embedding to node features before attention
        h = h + self.time_proj(e_t).unsqueeze(1)

        # ── multi-head self-attention ─────────────────────────────────────
        h_norm = self.norm1(h)

        # project to Q, K, V and reshape for multi-head attention
        # (B, N, d_h) -> (B, N, n_heads, d_head) -> (B, n_heads, N, d_head)
        Q = self.q_proj(h_norm).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(h_norm).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(h_norm).view(B, N, self.n_heads, self.d_head).transpose(1, 2)

        # attention scores: (B, n_heads, N, N)
        scale  = math.sqrt(self.d_head)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale

        # add edge bias: (B, N, N, n_heads) -> (B, n_heads, N, N)
        edge_b = self.edge_bias(e).permute(0, 3, 1, 2)
        scores = scores + edge_b

        # mask padding positions — set their attention scores to -inf
        # so softmax gives them ~0 weight
        if pad_mask is not None:
            # (B, N) -> (B, 1, 1, N) — mask out padding keys
            key_mask = pad_mask.unsqueeze(1).unsqueeze(2)
            scores   = scores.masked_fill(key_mask, float('-inf'))

        # also mask self-attention diagonal
        self_mask = torch.eye(N, dtype=torch.bool, device=DEVICE)
        scores    = scores.masked_fill(self_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        # softmax and apply to values
        attn   = F.softmax(scores, dim=-1)
        attn   = torch.nan_to_num(attn, nan=0.0)  # handle -inf rows (all padding)
        h_attn = torch.matmul(attn, V)             # (B, n_heads, N, d_head)

        # reshape back and project: (B, N, d_h)
        h_attn = h_attn.transpose(1, 2).contiguous().view(B, N, d_h)
        h_attn = self.o_proj(h_attn)

        # residual connection
        h = h + h_attn

        # ── feed-forward network ──────────────────────────────────────────
        h = h + self.ffn(self.norm2(h))

        # ── edge update ───────────────────────────────────────────────────
        # update edge features using current node features and old edge features
        h_i   = h.unsqueeze(2).expand(B, N, N, d_h)
        h_j   = h.unsqueeze(1).expand(B, N, N, d_h)
        e_new = e + self.edge_update(torch.cat([e, h_i, h_j], dim=-1))

        return h, e_new


class MolecularGraphTransformer(nn.Module):
    """
    Graph Transformer denoising network for D3PM.

    Predicts x_0 logits directly from noisy x_t.
    Output is interpreted as a categorical distribution over
    atom types (for atoms) and bond categories (for bonds).

    Parameters
    ----------
    d_h      : hidden dimension (128 default — D3PM is heavier per layer)
    n_layers : number of transformer layers
    n_heads  : attention heads per layer (d_h must be divisible by n_heads)
    F_atom   : atom feature dimension (68)
    F_bond   : bond feature dimension (12)

    Forward
    -------
    X_t      : (B, N, F_atom)      noisy atom features (one-hot of corrupted indices)
    A_t      : (B, N, N, F_bond)   noisy bond features (one-hot of corrupted indices)
    t        : (B,)                 timestep indices

    Returns
    -------
    logits_X : (B, N, F_atom)      unnormalised log-probs over atom classes
    logits_A : (B, N, N, F_bond)   unnormalised log-probs over bond classes
    """

    def __init__(
        self,
        d_h:      int = 128,
        n_layers: int = 6,
        n_heads:  int = 8,
        F_atom:   int = NUM_ATOM_CLASSES,
        F_bond:   int = NUM_BOND_CLASSES,
    ):
        super().__init__()
        self.atom_in  = nn.Linear(F_atom, d_h)
        self.bond_in  = nn.Linear(F_bond, d_h)
        self.time_emb = SinusoidalTimeEmbedding(d_h)

        self.layers = nn.ModuleList([
            GraphTransformerLayer(d_h, n_heads) for _ in range(n_layers)
        ])

        # atom output head: predict logits over F_atom classes
        self.atom_out = nn.Sequential(
            nn.LayerNorm(d_h),
            nn.Linear(d_h, d_h),
            nn.GELU(),
            nn.Linear(d_h, F_atom),
        )

        # bond output head: predict logits over F_bond classes
        self.bond_out = nn.Sequential(
            nn.LayerNorm(2 * d_h),
            nn.Linear(2 * d_h, d_h),
            nn.GELU(),
            nn.Linear(d_h, F_bond),
        )

    def forward(self, X_t, A_t, t):
        # padding = EMPTY token (68), not MASK token (67)
        # MASK means "being denoised", EMPTY means "no atom here"
        pad_mask = X_t.argmax(dim=-1) == ATOM_EMPTY_IDX

        h   = self.atom_in(X_t)
        e   = self.bond_in(A_t)
        e_t = self.time_emb(t)

        for layer in self.layers:
            h, e = layer(h, e, e_t, pad_mask)

        logits_X = self.atom_out(h)

        B, N, d_h = h.shape
        h_i      = h.unsqueeze(2).expand(B, N, N, d_h)
        h_j      = h.unsqueeze(1).expand(B, N, N, d_h)
        logits_A = self.bond_out(torch.cat([h_i, h_j], dim=-1))
        logits_A = 0.5 * (logits_A + logits_A.transpose(1, 2))

        return logits_X, logits_A

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Training Loop
# ══════════════════════════════════════════════════════════════════════════════
#
# D3PM training objective: cross entropy on predicted x_0 categories.
#
#     L = CE(logits_X, X0_class) + CE(logits_A, A0_class)
#
# This is fundamentally better for discrete data than MSE because:
# - It penalises predicting the WRONG atom type, not being slightly off
# - The model learns a proper probability distribution over categories
# - Bond prediction improves dramatically — "single vs double" is a
#   classification problem, not a regression problem

def d3pm_loss(
    model:    MolecularGraphTransformer,
    X0:       torch.Tensor,         # (B, N, F_ATOM) one-hot
    A0:       torch.Tensor,         # (B, N, N, F_BOND) one-hot
    pad_mask: torch.Tensor,         # (B, N) True=padding
    schedule: AbsorbingDiffusionSchedule,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute D3PM cross entropy loss.

    Steps:
    1. Convert one-hot X0, A0 to class indices
    2. Sample corrupted x_t via absorbing diffusion
    3. Convert x_t indices back to one-hot for network input
    4. Network predicts x_0 logits
    5. Cross entropy between predicted logits and true x_0 classes

    Returns
    -------
    loss   : scalar — total loss
    loss_X : scalar — atom classification loss
    loss_A : scalar — bond classification loss
    """
    B, N, _ = X0.shape

    # ── convert one-hot to class indices ──────────────────────────────────────
    X0_idx = X0.argmax(dim=-1)               # (B, N)        long
    A0_idx = A0.argmax(dim=-1)               # (B, N, N)     long

    # ── sample random timestep ────────────────────────────────────────────────
    t = torch.randint(1, schedule.T + 1, (B,), device=DEVICE)

    # ── absorbing diffusion forward process ───────────────────────────────────
    # EMPTY positions (padding) stay as EMPTY — they are never diffused.
    # Only real atom positions get masked to MASK_IDX during diffusion.
    # This teaches the network: "EMPTY means no atom, predict EMPTY here."
    X_t_idx = q_sample_discrete(X0_idx, t, schedule, ATOM_MASK_IDX, NUM_ATOM_CLASSES)

    # restore EMPTY positions — they should never become MASK during diffusion
    empty_positions = (X0_idx == ATOM_EMPTY_IDX)
    X_t_idx = torch.where(empty_positions, X0_idx, X_t_idx)

    # bonds: absorbing state = BOND_MASK_IDX (dedicated MASK class, NOT
    # index 0 which means "genuinely no bond"). This is the fix — without
    # a separate MASK class the reverse process can't distinguish
    # "still being denoised" from "correctly resolved to no bond."
    A_t_idx = q_sample_discrete(A0_idx, t, schedule, BOND_MASK_IDX, NUM_BOND_CLASSES)

    # ── convert back to one-hot for network input ─────────────────────────────
    X_t = indices_to_onehot(X_t_idx, NUM_ATOM_CLASSES)
    A_t = indices_to_onehot(A_t_idx, NUM_BOND_CLASSES)

    # ── network predicts x_0 logits ───────────────────────────────────────────
    logits_X, logits_A = model(X_t, A_t, t)

    # ── masks ─────────────────────────────────────────────────────────────────
    # include ALL positions in atom loss — real atoms AND empty positions
    # the network must learn to predict EMPTY for padding slots
    real_atom = (~pad_mask).float()                                    # (B, N)
    real_pair = real_atom.unsqueeze(2) * real_atom.unsqueeze(1)        # (B, N, N)

    # ── cross entropy loss on atoms — includes EMPTY positions ────────────────
    # we want the network to predict EMPTY_IDX for padding positions
    # so we include ALL positions in the loss, not just real atoms
    ce_X  = F.cross_entropy(
        logits_X.view(B * N, -1),
        X0_idx.view(B * N),
        reduction='none',
    ).view(B, N)                                                        # (B, N)
    loss_X = ce_X.mean()   # mean over ALL positions including EMPTY

    # ── cross entropy loss on bonds — real pairs only ─────────────────────────
    ce_A  = F.cross_entropy(
        logits_A.view(B * N * N, -1),
        A0_idx.view(B * N * N),
        reduction='none',
    ).view(B, N, N)                                                     # (B, N, N)
    loss_A = (ce_A * real_pair).sum() / real_pair.sum().clamp(min=1)

    return loss_X + loss_A, loss_X, loss_A


def train(
    smiles_list: list,
    epochs:      int   = 200,
    batch_size:  int   = 16,
    lr:          float = 1e-4,
    d_h:         int   = 128,
    n_layers:    int   = 6,
    n_heads:     int   = 8,
    T:           int   = 500,
    save_path:   str   = "module3_d3pm.pt",
    log_every:   int   = 25,
):
    loader    = get_dataloader(smiles_list, batch_size=batch_size)
    model     = MolecularGraphTransformer(d_h=d_h, n_layers=n_layers, n_heads=n_heads).to(DEVICE)
    schedule  = AbsorbingDiffusionSchedule(T=T)
    optim     = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    print(f"Model parameters : {model.num_parameters():,}")
    print(f"Batches per epoch: {len(loader)}")
    print(f"Device           : {DEVICE}\n")

    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for X0, A0, pad_mask in loader:
            optim.zero_grad()
            loss, lX, lA = d3pm_loss(model, X0, A0, pad_mask, schedule)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optim.step()

            epoch_loss += loss.item()
            step       += 1

            if step % log_every == 0:
                print(f"  step {step:>6}  loss={loss.item():.4f}  "
                      f"L_X={lX.item():.4f}  L_A={lA.item():.4f}")

        scheduler.step()
        avg = epoch_loss / len(loader)
        print(f"Epoch {epoch:>4}/{epochs}  avg_loss={avg:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        if epoch % 10 == 0:
            torch.save({
                "model": model.state_dict(), "epoch": epoch,
                "d_h": d_h, "n_layers": n_layers,
            }, save_path)
            print(f"  checkpoint saved -> {save_path}")

    return model, schedule


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Sampling (Reverse Process)
# ══════════════════════════════════════════════════════════════════════════════
#
# D3PM reverse process uses the posterior:
#
#     q(x_{t-1} | x_t, x_0) ∝ q(x_t | x_{t-1}) * q(x_{t-1} | x_0)
#
# Since we predict x_0 directly from the network, we can compute this
# posterior analytically and sample from it at each step.
#
# For absorbing diffusion the posterior simplifies to:
#     - if x_t is NOT masked: x_{t-1} = x_t  (stay, already unmasked)
#     - if x_t IS masked: sample from the predicted x_0 distribution
#       weighted by the probability of being unmasked at t-1
#
# This is much cleaner than DDPM's reverse step.

@torch.no_grad()
def sample(
    model:     MolecularGraphTransformer,
    schedule:  AbsorbingDiffusionSchedule,
    n_samples: int = 16,
    n_atoms:   int = MAX_ATOMS,
) -> list:
    """
    Generate molecules via the D3PM reverse process.

    Parameters
    ----------
    model     : trained MolecularGraphTransformer
    schedule  : AbsorbingDiffusionSchedule
    n_samples : number of molecules to generate
    n_atoms   : number of atom slots

    Returns
    -------
    list of SMILES strings (None where RDKit sanitisation failed)
    """
    model.eval()
    B, N = n_samples, n_atoms

    # start fully masked — both atoms and bonds begin in their dedicated
    # MASK state, not in a "real" class like 0 (no-bond). Starting bonds
    # at 0 was the bug: 0 is a valid final answer for most pairs, so the
    # reverse process couldn't tell "still masked" from "correctly resolved."
    X_idx = torch.full((B, N),    ATOM_MASK_IDX, dtype=torch.long, device=DEVICE)
    A_idx = torch.full((B, N, N), BOND_MASK_IDX, dtype=torch.long, device=DEVICE)

    from tqdm import tqdm
    for t_val in tqdm(range(schedule.T, 0, -1), desc="Sampling (D3PM)", unit="step"):
        t = torch.full((B,), t_val, dtype=torch.long, device=DEVICE)

        # convert current indices to one-hot for network
        X_t = indices_to_onehot(X_idx, NUM_ATOM_CLASSES)
        A_t = indices_to_onehot(A_idx, NUM_BOND_CLASSES)

        # network predicts x_0 logits
        logits_X, logits_A = model(X_t, A_t, t)

        # sample predicted x_0 — restrict bonds to the original 12 real
        # classes only; the network should never predict MASK (12) as a
        # final answer, so we exclude it from sampling to be safe
        pred_X0_idx = torch.distributions.Categorical(logits=logits_X).sample()
        pred_A0_idx = torch.distributions.Categorical(
            logits=logits_A[..., :BOND_MASK_IDX]   # exclude MASK class from sampling
        ).sample()

        # compute reverse posterior probabilities
        alpha_bar_t    = schedule.alpha_bar[t_val]
        alpha_bar_prev = schedule.alpha_bar[t_val - 1] if t_val > 1 else torch.tensor(1.0, device=DEVICE)

        # probability of unmasking at this step
        # p_unmask = (alpha_bar_{t-1} - alpha_bar_t) / (1 - alpha_bar_t)
        p_unmask = (alpha_bar_prev - alpha_bar_t) / (1.0 - alpha_bar_t + 1e-8)
        p_unmask = p_unmask.clamp(0.0, 1.0)

        # for each masked position: unmask with probability p_unmask
        # using the predicted x_0 as the unmasked value
        atom_is_masked = (X_idx == ATOM_MASK_IDX)
        bond_is_masked = (A_idx == BOND_MASK_IDX)   # fixed: check dedicated MASK class

        unmask_atoms = torch.bernoulli(
            torch.full_like(atom_is_masked.float(), p_unmask.item())
        ).bool()
        unmask_bonds = torch.bernoulli(
            torch.full_like(bond_is_masked.float(), p_unmask.item())
        ).bool()

        # update: unmask if (currently masked AND sampled to unmask)
        X_idx = torch.where(atom_is_masked & unmask_atoms, pred_X0_idx, X_idx)
        A_idx = torch.where(bond_is_masked & unmask_bonds, pred_A0_idx, A_idx)

        # symmetrise bond matrix
        A_idx = torch.min(A_idx, A_idx.transpose(1, 2))

    # final pass — for any still-masked atoms/bonds, use network's best prediction
    X_t = indices_to_onehot(X_idx, NUM_ATOM_CLASSES)
    A_t = indices_to_onehot(A_idx, NUM_BOND_CLASSES)
    t   = torch.ones(B, dtype=torch.long, device=DEVICE)
    logits_X, logits_A = model(X_t, A_t, t)

    # replace remaining masks with argmax prediction
    still_masked_X = (X_idx == ATOM_MASK_IDX)
    still_masked_A = (A_idx == BOND_MASK_IDX)
    X_idx = torch.where(still_masked_X, logits_X.argmax(dim=-1), X_idx)
    A_idx = torch.where(
        still_masked_A,
        logits_A[..., :BOND_MASK_IDX].argmax(dim=-1),   # exclude MASK from final answer
        A_idx,
    )
    A_idx = torch.min(A_idx, A_idx.transpose(1, 2))

    # convert to SMILES
    smiles = []
    for i in range(B):
        smi = tensors_to_smiles(X_idx[i], A_idx[i])
        smiles.append(smi)

    return smiles


# max bonds allowed per atom type, keyed by atomic number (matches ATOM_TYPES)
MAX_VALENCE_BY_ATOMIC_NUM = {
    1:  1,   # H
    5:  3,   # B
    6:  4,   # C
    7:  3,   # N
    8:  2,   # O
    9:  1,   # F   ← the atom causing failures here
    14: 4,   # Si
    15: 5,   # P
    16: 6,   # S
    17: 1,   # Cl
    35: 1,   # Br
    53: 1,   # I
}


def fix_valence_hard(rwmol):
    """
    Trim excess bonds so every atom respects its max valence, BEFORE
    sanitization. Without this, a single F atom predicted with 2+ bonds
    causes Chem.SanitizeMol to throw and the ENTIRE molecule gets
    discarded — even though every other atom/bond was correct.

    The model strongly favors fluorine (this is PFAS data) so most
    generated molecules contain many F atoms; a per-molecule valence
    violation on just one of them was silently killing the majority of
    F-containing outputs, which is why the final SMILES were almost
    entirely fluorine-free despite the model predicting F correctly
    over half the time internally.
    """
    for atom in rwmol.GetAtoms():
        max_v = MAX_VALENCE_BY_ATOMIC_NUM.get(atom.GetAtomicNum(), 4)
        while True:
            bonds = list(atom.GetBonds())
            total = sum(int(b.GetBondTypeAsDouble()) for b in bonds)
            if total <= max_v or not bonds:
                break
            # remove the last bond found — keeps the earliest-formed
            # bonds, trims the excess
            b = bonds[-1]
            rwmol.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
    return rwmol


def keep_largest_fragment(smiles):
    """
    Split SMILES containing '.' (disconnected fragments) and keep only
    the largest fragment by atom count. The reverse diffusion process
    sometimes produces atoms that end up disconnected from the main
    structure — this discards those small leftover pieces.

    Operating on the SMILES string after Chem.SanitizeMol/MolToSmiles
    succeed (rather than splitting the RWMol before sanitization) is
    the version that works reliably — same fix used in the VAE module.
    """
    if smiles is None:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fragments = rdmolops.GetMolFrags(mol, asMols=True)
    if not fragments:
        return None
    largest = max(fragments, key=lambda m: m.GetNumAtoms())
    smi = Chem.MolToSmiles(largest)
    return smi if smi else None


def tensors_to_smiles(X_idx, A_idx):
    """
    Convert class index tensors to a SMILES string.
    Stops adding atoms when EMPTY token (index 68) is encountered.
    """
    from rdkit.Chem import RWMol

    atom_types = X_idx.tolist()
    bond_types  = A_idx

    # real atoms — stop at EMPTY token, skip MASK token
    # EMPTY = "no atom here" (padding)
    # MASK  = "still being denoised" (shouldn't appear after sampling)
    real_atoms = []
    for i, t in enumerate(atom_types):
        if t == ATOM_EMPTY_IDX:
            break           # stop — rest of positions are empty
        if t == ATOM_MASK_IDX:
            continue        # skip any remaining masked positions
        real_atoms.append(i)

    if not real_atoms:
        return None

    rwmol     = RWMol()
    local_idx = {}
    bond_map  = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }

    for li, gi in enumerate(real_atoms):
        idx        = atom_types[gi]
        atomic_num = ATOM_TYPES[idx] if idx < len(ATOM_TYPES) else 6
        rwmol.AddAtom(Chem.Atom(atomic_num))
        local_idx[gi] = li

    for i_g in real_atoms:
        for j_g in real_atoms:
            if j_g <= i_g:
                continue
            bt = bond_types[i_g, j_g].item()
            if bt == 0:
                continue
            rwmol.AddBond(local_idx[i_g], local_idx[j_g],
                          bond_map.get(bt, Chem.BondType.SINGLE))

    # fix valence violations (especially on F, which is heavily predicted
    # in this PFAS model) BEFORE sanitizing — a single bad bond would
    # otherwise discard the entire molecule
    rwmol = fix_valence_hard(rwmol)

    mol = rwmol.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    smi = Chem.MolToSmiles(mol)
    if not smi:
        return None

    # split disconnected fragments (SMILES containing '.') and keep
    # only the largest one — same fix applied to the VAE. Operating on
    # the SMILES string AFTER sanitization, not on the RWMol before,
    # is what actually worked reliably.
    smi = keep_largest_fragment(smi)
    return smi


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(smiles_generated, smiles_train):
    """Compute validity, uniqueness, and novelty."""

    def canon(smi):
        mol = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(mol) if mol else None

    valid  = [s for s in smiles_generated if s is not None]
    canon_ = [canon(s) for s in valid]
    canon_ = [s for s in canon_ if s is not None]

    n_total  = len(smiles_generated)
    n_valid  = len(canon_)
    unique   = set(canon_)
    n_unique = len(unique)
    novel    = [s for s in unique if s not in smiles_train]
    n_novel  = len(novel)

    validity   = n_valid  / n_total  if n_total  > 0 else 0.0
    uniqueness = n_unique / n_valid  if n_valid  > 0 else 0.0
    novelty    = n_novel  / n_unique if n_unique > 0 else 0.0

    print(f"\nEvaluation over {n_total} generated molecules:")
    print(f"  Validity   : {validity:.1%}  ({n_valid}/{n_total})")
    print(f"  Uniqueness : {uniqueness:.1%}  ({n_unique}/{n_valid})")
    print(f"  Novelty    : {novelty:.1%}  ({n_novel}/{n_unique})")

    return {
        "validity": validity, "uniqueness": uniqueness, "novelty": novelty,
        "examples": list(unique)[:10],
    }


def get_train_set(smiles_list):
    """Build canonical SMILES set from training data."""
    canonical = set()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            canonical.add(Chem.MolToSmiles(mol))
    return canonical