"""
Module 2: SMLD — Score Matching with Langevin Dynamics
=======================================================
Score-based generative model for PFAS molecular graphs.
SMILES in, SMILES out. No 3D coordinates.

How SMLD differs from DDPM (Module 1)
--------------------------------------
DDPM predicts the noise eps that was added:
    network output: eps_theta(x_t, t)
    loss: MSE(eps, eps_theta)

SMLD predicts the SCORE — the gradient of the log density:
    network output: s_theta(x_t, t) ≈ ∇_x log q(x_t)
    loss: weighted MSE between predicted and analytical score

The score tells us: "which direction should we move x_t to make
it more likely under the data distribution?" This is a more
direct signal than predicting noise.

The analytical score under Gaussian perturbation is:
    ∇_x log q(x_t | x_0) = -(x_t - x_0) / sigma_t^2

So the network just needs to predict (x_t - x_0) / sigma_t^2.

Noise schedule
--------------
SMLD uses a GEOMETRIC sequence of noise levels instead of the
cosine alpha_bar schedule. Noise levels sigma_1 < sigma_2 < ... < sigma_T
increase geometrically from sigma_min to sigma_max:

    sigma_t = sigma_min * (sigma_max / sigma_min)^(t / (T-1))

This is the original SMLD formulation (Song & Ermon 2019).

Forward process
---------------
    x_t = x_0 + sigma_t * eps,   eps ~ N(0, I)

Note: unlike DDPM there is NO signal scaling — x_0 is not
multiplied by sqrt(alpha_bar). The signal is preserved and
only noise is added. This is the VE (variance exploding) SDE.

Loss function
-------------
The denoising score matching objective (weighted over all noise levels):

    L = E_{t, x_0, x_t} [ lambda(t) * || s_theta(x_t, t) - score(x_t|x_0) ||^2 ]

where:
    score(x_t | x_0) = -(x_t - x_0) / sigma_t^2   (analytical)
    lambda(t)        = sigma_t^2                    (weighting by noise level)

The lambda(t) = sigma_t^2 weighting cancels the 1/sigma_t^2 in the
score, giving the simplified loss:

    L = E [ || sigma_t * s_theta(x_t, t) + (x_t - x_0) / sigma_t ||^2 ]

Sampling — Annealed Langevin Dynamics (ALD)
--------------------------------------------
Instead of a single reverse pass like DDPM, SMLD uses Langevin
dynamics — a Markov chain that uses the score to walk toward
high-density regions. For each noise level t = T, T-1, ..., 1:

    For n = 1, ..., N_steps:
        z ~ N(0, I)
        x <- x + (eta_t / 2) * s_theta(x, t) + sqrt(eta_t) * z

where eta_t is the step size for noise level t.

After N_steps Langevin steps at noise level t, we move to t-1
and repeat. This annealing from high noise to low noise gradually
refines the sample.

Backbone
--------
Same MPNN architecture as Module 1 — SinusoidalTimeEmbedding,
ResidualMLP, MPNNLayer. The only architectural difference is
the output interpretation: DDPM outputs eps, SMLD outputs score.
"""

import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from rdkit import Chem
from typing import Optional

from src.Data_Features import (
    ATOM_MASK_IDX,
    NUM_ATOM_FEATURES_WITH_MASK as F_ATOM,
    NUM_BOND_FEATURES as F_BOND,
    MAX_ATOMS, ATOM_TYPES,
)
from src.Dataset import get_dataloader

DEVICE = torch.device("cuda")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Noise Schedule & Forward Process
# ══════════════════════════════════════════════════════════════════════════════
#
# SMLD uses a geometric noise schedule — sigma grows exponentially.
# This means early steps add tiny noise and later steps add large noise,
# giving the model fine-grained control at low noise levels where
# the chemistry details matter most.

class GeometricNoiseSchedule:
    """
    Geometric (exponentially spaced) noise schedule for SMLD.

    sigma_t = sigma_min * (sigma_max / sigma_min)^(t / (T-1))

    For PFAS molecules we use:
        sigma_min = 0.01  — tiny noise, preserves almost all signal
        sigma_max = 1.0   — large noise, severely corrupts molecule

    Attributes (all float32 on CUDA, shape (T,))
    --------------------------------------------
    sigmas      : noise levels sigma_1, ..., sigma_T
    sigmas_sq   : sigma_t^2  — used in score computation
    lambda_t    : sigma_t^2  — loss weighting (= sigmas_sq)
    step_sizes  : eta_t for Langevin sampling = eps * (sigma_t / sigma_T)^2
    """

    def __init__(
        self,
        T:         int   = 500,
        sigma_min: float = 0.01,
        sigma_max: float = 1.0,
        eps:       float = 0.1,    # base step size for Langevin dynamics
    ):
        self.T         = T
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

        # geometric sequence of noise levels
        t      = torch.arange(1, T + 1, dtype=torch.float64)
        sigmas = sigma_min * (sigma_max / sigma_min) ** ((t - 1) / (T - 1))

        self.sigmas    = sigmas.float().cuda()
        self.sigmas_sq = (sigmas ** 2).float().cuda()
        self.lambda_t  = (sigmas ** 2).float().cuda()   # loss weights

        # Langevin step sizes: proportional to sigma^2 relative to sigma_T
        # smaller steps at low noise levels for fine-grained refinement
        self.step_sizes = (eps * (sigmas / sigmas[-1]) ** 2).float().cuda()

    def __repr__(self):
        return (f"GeometricNoiseSchedule(T={self.T}, "
                f"sigma_min={self.sigma_min}, sigma_max={self.sigma_max})")


def q_sample_smld(
    x0:       torch.Tensor,
    t:        torch.Tensor,
    schedule: GeometricNoiseSchedule,
    noise:    torch.Tensor = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sample x_t ~ q(x_t | x_0) for SMLD:

        x_t = x_0 + sigma_t * eps,   eps ~ N(0, I)

    Key difference from DDPM: NO signal scaling.
    x_0 is preserved exactly — only Gaussian noise is added on top.
    This is the VE (Variance Exploding) SDE formulation.

    Parameters
    ----------
    x0       : (B, ..., D)  clean molecule features on CUDA
    t        : (B,)         long, noise level indices in [1, T]
    schedule : GeometricNoiseSchedule
    noise    : optional eps; sampled from N(0,I) if None

    Returns
    -------
    x_t   : (B, ..., D)  noised features
    noise : (B, ..., D)  the eps added
    """
    if noise is None:
        noise = torch.randn_like(x0)

    # broadcast sigma_t to match x0 rank
    t_idx  = (t - 1).clamp(0, schedule.T - 1)        # convert to 0-indexed
    extra  = x0.dim() - 1
    t_view = t_idx.view(-1, *([1] * extra))
    sigma  = schedule.sigmas[t_view]

    x_t = x0 + sigma * noise
    return x_t, noise


def compute_score(
    x_t:      torch.Tensor,
    x0:       torch.Tensor,
    t:        torch.Tensor,
    schedule: GeometricNoiseSchedule,
) -> torch.Tensor:
    """
    Compute the analytical score for the Gaussian perturbation kernel:

        score(x_t | x_0) = -(x_t - x_0) / sigma_t^2

    This is the target the network learns to predict.
    The score points in the direction of x_0 from x_t,
    scaled by the inverse variance.

    Parameters
    ----------
    x_t, x0  : (B, ..., D)
    t        : (B,) long, noise level indices in [1, T]

    Returns
    -------
    score : (B, ..., D)
    """
    t_idx  = (t - 1).clamp(0, schedule.T - 1)
    extra  = x_t.dim() - 1
    t_view = t_idx.view(-1, *([1] * extra))
    sigma_sq = schedule.sigmas_sq[t_view]

    return -(x_t - x0) / sigma_sq


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Score Network (MPNN)
# ══════════════════════════════════════════════════════════════════════════════
#
# Identical architecture to Module 1 — SinusoidalTimeEmbedding,
# ResidualMLP, MPNNLayer, and the full MolecularScoreNet wrapper.
#
# The ONLY difference: output interpretation.
# Module 1: output is predicted noise eps_theta
# Module 2: output is predicted score s_theta ≈ ∇_x log q(x_t)
#
# The network doesn't know or care which one it is — the loss function
# determines what it learns to predict.

class SinusoidalTimeEmbedding(nn.Module):
    """t (integer) -> e_t in R^d_model via sinusoidal encoding + MLP."""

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


class ResidualMLP(nn.Module):
    """LayerNorm -> Linear -> SiLU -> Linear with residual skip."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim * 2),
            nn.SiLU(),
            nn.Linear(out_dim * 2, out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.net(x)


class MPNNLayer(nn.Module):
    """One round of message passing over a fully connected molecular graph."""

    def __init__(self, d_h: int):
        super().__init__()
        self.msg_fn    = ResidualMLP(4 * d_h, d_h)
        self.update_fn = ResidualMLP(2 * d_h, d_h)
        self.edge_fn   = ResidualMLP(2 * d_h, d_h)

    def forward(self, h, e, e_t, pad_mask):
        B, N, d_h = h.shape

        h_i = h.unsqueeze(2).expand(B, N, N, d_h)
        h_j = h.unsqueeze(1).expand(B, N, N, d_h)
        et  = e_t.unsqueeze(1).unsqueeze(1).expand(B, N, N, d_h)

        m = self.msg_fn(torch.cat([h_i, h_j, e, et], dim=-1))

        self_mask = ~torch.eye(N, dtype=torch.bool, device=DEVICE)
        real_mask = ~pad_mask
        pair_mask = real_mask.unsqueeze(1) & self_mask.unsqueeze(0)
        m = m * pair_mask.unsqueeze(-1).float()

        agg   = m.sum(dim=2)
        h_new = self.update_fn(torch.cat([h, agg], dim=-1))
        e_new = self.edge_fn(torch.cat([e, m], dim=-1))

        return h_new, e_new


class MolecularScoreNet(nn.Module):
    """
    Score network s_theta(X_t, A_t, t) for SMLD.

    Predicts the score ∇_x log q(x_t) — the direction to move
    x_t to increase its likelihood under the data distribution.

    Identical architecture to MolecularMPNN in Module 1.
    The loss function (not the architecture) determines whether
    the network learns to predict noise or score.

    Parameters
    ----------
    d_h      : hidden dimension
    n_layers : number of message-passing layers
    F_atom   : atom feature dimension (68)
    F_bond   : bond feature dimension (12)

    Returns
    -------
    score_X : (B, N, F_atom)     predicted score on atom features
    score_A : (B, N, N, F_bond)  predicted score on bond features
    """

    def __init__(
        self,
        d_h:      int = 128,
        n_layers: int = 4,
        F_atom:   int = F_ATOM,
        F_bond:   int = F_BOND,
    ):
        super().__init__()
        self.atom_in  = nn.Linear(F_atom, d_h)
        self.bond_in  = nn.Linear(F_bond, d_h)
        self.time_emb = SinusoidalTimeEmbedding(d_h)
        self.layers   = nn.ModuleList([MPNNLayer(d_h) for _ in range(n_layers)])

        self.atom_out = nn.Sequential(
            nn.LayerNorm(d_h),
            nn.Linear(d_h, d_h),
            nn.SiLU(),
            nn.Linear(d_h, F_atom),
        )
        self.bond_out = nn.Sequential(
            nn.LayerNorm(2 * d_h),
            nn.Linear(2 * d_h, d_h),
            nn.SiLU(),
            nn.Linear(d_h, F_bond),
        )

    def forward(self, X_t, A_t, t):
        pad_mask = X_t.argmax(dim=-1) == ATOM_MASK_IDX

        h   = self.atom_in(X_t)
        e   = self.bond_in(A_t)
        e_t = self.time_emb(t)

        for layer in self.layers:
            h, e = layer(h, e, e_t, pad_mask)

        score_X = self.atom_out(h)

        B, N, d_h = h.shape
        h_i     = h.unsqueeze(2).expand(B, N, N, d_h)
        h_j     = h.unsqueeze(1).expand(B, N, N, d_h)
        score_A = self.bond_out(torch.cat([h_i, h_j], dim=-1))
        score_A = 0.5 * (score_A + score_A.transpose(1, 2))

        return score_X, score_A

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Training Loop
# ══════════════════════════════════════════════════════════════════════════════
#
# Denoising score matching loss (Song & Ermon 2019):
#
#     L = E_{t, x_0, x_t} [ lambda(t) * || s_theta(x_t,t) - score(x_t|x_0) ||^2 ]
#
# where:
#     score(x_t | x_0) = -(x_t - x_0) / sigma_t^2   (analytical target)
#     lambda(t)        = sigma_t^2                    (noise level weighting)
#
# Substituting and simplifying:
#
#     L = E [ || sigma_t * s_theta(x_t, t) + (x_t - x_0) / sigma_t ||^2 ]
#
# This weighting ensures all noise levels contribute equally to the loss
# regardless of sigma magnitude — without it, high noise levels would
# dominate because their scores have larger magnitude.

def smld_loss(
    model:    MolecularScoreNet,
    X0:       torch.Tensor,          # (B, N, F_ATOM)
    A0:       torch.Tensor,          # (B, N, N, F_BOND)
    pad_mask: torch.Tensor,          # (B, N) True=padding
    schedule: GeometricNoiseSchedule,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute denoising score matching loss.

    Returns
    -------
    loss   : scalar — total loss
    loss_X : scalar — atom score component
    loss_A : scalar — bond score component
    """
    B, N, _ = X0.shape

    # sample random noise level per molecule
    t = torch.randint(1, schedule.T + 1, (B,), device=DEVICE)

    # forward process: add noise (VE — no signal scaling)
    X_t, _ = q_sample_smld(X0, t, schedule)
    A_t, _ = q_sample_smld(A0, t, schedule)

    # analytical score targets
    target_score_X = compute_score(X_t, X0, t, schedule)
    target_score_A = compute_score(A_t, A0, t, schedule)

    # network predicts score
    pred_score_X, pred_score_A = model(X_t, A_t, t)

    # noise level weighting: lambda(t) = sigma_t^2
    # this normalises the loss so all noise levels contribute equally
    t_idx    = (t - 1).clamp(0, schedule.T - 1)
    lambda_t = schedule.lambda_t[t_idx]                  # (B,)
    lam_X    = lambda_t.view(B, 1, 1)                    # broadcast to (B,N,F)
    lam_A    = lambda_t.view(B, 1, 1, 1)                 # broadcast to (B,N,N,F)

    # padding masks
    real_atom = (~pad_mask).float()                       # (B, N)
    real_pair = real_atom.unsqueeze(2) * real_atom.unsqueeze(1)  # (B, N, N)

    # weighted MSE on scores — atom
    err_X  = lam_X * (pred_score_X - target_score_X) ** 2   # (B, N, F_ATOM)
    err_X  = err_X.mean(dim=-1)                               # (B, N)
    loss_X = (err_X * real_atom).sum() / real_atom.sum().clamp(min=1)

    # weighted MSE on scores — bond
    err_A  = lam_A * (pred_score_A - target_score_A) ** 2   # (B, N, N, F_BOND)
    err_A  = err_A.mean(dim=-1)                               # (B, N, N)
    loss_A = (err_A * real_pair).sum() / real_pair.sum().clamp(min=1)

    return loss_X + loss_A, loss_X, loss_A


def train(
    smiles_list: list,
    epochs:      int   = 200,
    batch_size:  int   = 16,
    lr:          float = 1e-4,
    d_h:         int   = 128,
    n_layers:    int   = 4,
    T:           int   = 500,
    sigma_min:   float = 0.01,
    sigma_max:   float = 1.0,
    save_path:   str   = "module2_smld.pt",
    log_every:   int   = 25,
):
    loader    = get_dataloader(smiles_list, batch_size=batch_size)
    model     = MolecularScoreNet(d_h=d_h, n_layers=n_layers).to(DEVICE)
    schedule  = GeometricNoiseSchedule(T=T, sigma_min=sigma_min, sigma_max=sigma_max)
    optim     = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    print(f"Model parameters : {model.num_parameters():,}")
    print(f"Batches per epoch: {len(loader)}")
    print(f"Device           : {DEVICE}\n")

    from tqdm import tqdm
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
 
        for X0, A0, pad_mask in loader:
            optim.zero_grad()
            loss, lX, lA = smld_loss(model, X0, A0, pad_mask, schedule)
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
# STEP 4 — Sampling: Annealed Langevin Dynamics (ALD)
# ══════════════════════════════════════════════════════════════════════════════
#
# Annealed Langevin Dynamics runs N_steps of Langevin Monte Carlo
# at each noise level, starting from sigma_T and annealing to sigma_1.
#
# At each noise level t, for n = 1, ..., N_steps:
#     z ~ N(0, I)
#     x <- x + (eta_t / 2) * s_theta(x, t) + sqrt(eta_t) * z
#
# where:
#     eta_t    = step size for noise level t
#     s_theta  = score network prediction
#     z        = fresh Gaussian noise
#
# The score s_theta tells us which direction to move to increase
# the likelihood. The noise term z ensures we explore the distribution
# rather than collapsing to a single mode.
#
# Why N_steps per level?
# Multiple steps at each noise level let the chain mix properly
# before annealing to the next (lower) noise level. Too few steps
# and the chain doesn't converge; too many and sampling is slow.
# N_steps=10 is a practical default.

@torch.no_grad()
def sample(
    model:     MolecularScoreNet,
    schedule:  GeometricNoiseSchedule,
    n_samples: int = 16,
    n_atoms:   int = MAX_ATOMS,
    n_steps:   int = 10,           # Langevin steps per noise level
) -> list:
    """
    Generate molecules via Annealed Langevin Dynamics.

    Parameters
    ----------
    model     : trained MolecularScoreNet
    schedule  : GeometricNoiseSchedule
    n_samples : number of molecules to generate
    n_atoms   : number of atom slots (MAX_ATOMS=39)
    n_steps   : Langevin steps per noise level

    Returns
    -------
    list of SMILES strings (None where RDKit sanitisation failed)
    """
    model.eval()
    B, N = n_samples, n_atoms

    # initialise from N(0, sigma_max * I) — roughly the highest noise level
    X = torch.randn(B, N, F_ATOM, device=DEVICE) * schedule.sigma_max
    A = torch.randn(B, N, N, F_BOND, device=DEVICE) * schedule.sigma_max

    # anneal from highest noise level down to lowest
    from tqdm import tqdm
    for t_val in tqdm(range(schedule.T, 0, -1), desc="Sampling (ALD)", unit="noise level"):
        t      = torch.full((B,), t_val, dtype=torch.long, device=DEVICE)
        eta    = schedule.step_sizes[t_val - 1]   # step size for this level

        # N_steps of Langevin dynamics at this noise level
        for _ in range(n_steps):
            score_X, score_A = model(X, A, t)

            # Langevin update: x <- x + (eta/2)*score + sqrt(eta)*z
            X = X + (eta / 2) * score_X + eta.sqrt() * torch.randn_like(X)
            A = A + (eta / 2) * score_A + eta.sqrt() * torch.randn_like(A)

        # symmetrise bond matrix after each noise level
        A = 0.5 * (A + A.transpose(1, 2))

    # convert to SMILES
    smiles = []
    for i in range(B):
        smi = tensors_to_smiles(X[i], A[i])
        smiles.append(smi)

    return smiles


def tensors_to_smiles(X, A):
    """Convert (X, A) tensors to SMILES via argmax + RDKit."""
    from rdkit.Chem import RWMol

    atom_types = X.argmax(dim=-1).tolist()
    bond_types  = A.argmax(dim=-1)
    real_atoms  = [i for i, t in enumerate(atom_types) if t != ATOM_MASK_IDX]
    if not real_atoms:
        return None

    rwmol    = RWMol()
    local_idx = {}
    bond_map  = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }

    for li, gi in enumerate(real_atoms):
        idx = atom_types[gi]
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

    mol = rwmol.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    smi = Chem.MolToSmiles(mol)
    return smi if smi else None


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