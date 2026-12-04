import math
import torch
import torch.nn as nn
from rdkit import Chem
from typing import Optional
from src.Data_Features import (
    ATOM_MASK_IDX, NUM_ATOM_FEATURES_WITH_MASK as F_ATOM,
    NUM_BOND_FEATURES as F_BOND, MAX_ATOMS
)
DEVICE = torch.device("cuda")
class CosineNoiseSchedule:
    """
    Precomputes and caches all schedule tensors on CUDA.
 
    Attributes  (all float32, shape (T+1,), on CUDA)
    -------------------------------------------------
    alpha_bar   : cumulative signal retention   prod alpha_i
    alpha       : per-step retention            alpha_bar_t / alpha_bar_{t-1}
    beta        : per-step noise variance       1 - alpha_t
    sqrt_ab     : sqrt(alpha_bar_t)             signal coefficient in q_sample
    sqrt_1m_ab  : sqrt(1 - alpha_bar_t)         noise  coefficient in q_sample
    beta_tilde  : posterior variance for reverse step
                  = (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t) * beta_t
    """
 
    def __init__(self, T: int = 500, s: float = 0.008):
        self.T = T
 
        steps = torch.arange(T + 1, dtype=torch.float64)
        f     = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
 
        alpha_bar = torch.clamp(f / f[0], min=1e-5)
 
        alpha = alpha_bar[1:] / alpha_bar[:-1]
        alpha = torch.clamp(alpha, min=1e-5, max=1.0)
        alpha = torch.cat([torch.ones(1, dtype=torch.float64), alpha])
 
        beta           = 1.0 - alpha
        alpha_bar_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])
        beta_tilde     = (1.0 - alpha_bar_prev) / (1.0 - alpha_bar) * beta
        beta_tilde[0]  = beta_tilde[1]
 
        self.alpha_bar  = alpha_bar.float().cuda()
        self.alpha      = alpha.float().cuda()
        self.beta       = beta.float().cuda()
        self.sqrt_ab    = torch.sqrt(alpha_bar).float().cuda()
        self.sqrt_1m_ab = torch.sqrt(1.0 - alpha_bar).float().cuda()
        self.beta_tilde = beta_tilde.float().cuda()
 
    def __repr__(self):
        return f"CosineNoiseSchedule(T={self.T}, SNR_at_T={self.alpha_bar[-1].item():.2e})"
# noise adder
def q_sample(
    x0:       torch.Tensor,
    t:        torch.Tensor,
    schedule: CosineNoiseSchedule,
    noise:    torch.Tensor = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sample x_t ~ q(x_t | x_0) in one shot.
 
        x_t = sqrt(alpha_bar_t) * x_0  +  sqrt(1 - alpha_bar_t) * eps
 
    Parameters
    ----------
    x0       : (B, ..., D)  clean molecule features on CUDA
    t        : (B,)         long, timestep indices in [1, T]
    schedule : CosineNoiseSchedule
    noise    : optional eps; sampled from N(0,I) if None
 
    Returns
    -------
    x_t   : (B, ..., D)  noised features
    noise : (B, ..., D)  the eps added (needed for training loss)
    """
    if noise is None:
        noise = torch.randn_like(x0)
 
    # broadcast t to match x0 rank: (B,) -> (B, 1, 1, ..., 1)
    t_view     = t.view(-1, *([1] * (x0.dim() - 1)))
    sqrt_ab    = schedule.sqrt_ab[t_view]
    sqrt_1m_ab = schedule.sqrt_1m_ab[t_view]
 
    return sqrt_ab * x0 + sqrt_1m_ab * noise, noise
# network
class SinusoidalTimeEmbedding(nn.Module):
    """
    t (integer) -> e_t in R^d_model via sinusoidal encoding + MLP.
 
    Sinusoidal encoding gives each timestep a unique fingerprint without
    any learned parameters. The MLP then projects it non-linearly so the
    network can modulate its behaviour smoothly across timesteps.
    """
 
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
        """t : (B,) long -> (B, d_model)"""
        half  = self.d_model // 2 # need cosine and sine
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=DEVICE) / (half - 1)
        ) # controls oscilliations at t changes
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)   # multiplies every times step by every frequency
        pe   = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, d_model)
        return self.mlp(pe)
        
class ResidualMLP(nn.Module):
    """
    LayerNorm -> Linear -> SiLU -> Linear  with residual skip.
    Used for message, update, and edge functions throughout the MPNN.
    """
 
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net  = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim * 2),
            nn.SiLU(),
            nn.Linear(out_dim * 2, out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.net(x)

class MPNNLayer(nn.Module): # every atom talks to every other atom equallly

    def __init__(self, d_h: int):
        super().__init__()
        self.msg_fn    = ResidualMLP(4 * d_h, d_h)
        self.update_fn = ResidualMLP(2 * d_h, d_h)
        self.edge_fn   = ResidualMLP(2 * d_h, d_h)

    def forward(self, h, e, e_t, pad_mask):

        B, N, d_h = h.shape

        # step 1: expand for pairwise
        h_i = h.unsqueeze(2).expand(B, N, N, d_h)
        h_j = h.unsqueeze(1).expand(B, N, N, d_h)
        et  = e_t.unsqueeze(1).unsqueeze(1).expand(B, N, N, d_h)

        # step 2: messages
        m = self.msg_fn(torch.cat([h_i, h_j, e, et], dim=-1))

        # step 3: mask
        self_mask = ~torch.eye(N, dtype=torch.bool, device=DEVICE)
        real_mask = ~pad_mask
        pair_mask = real_mask.unsqueeze(1) & self_mask.unsqueeze(0)
        m = m * pair_mask.unsqueeze(-1).float()

        # step 4: aggregate
        agg = m.sum(dim=2)

        # step 5: update
        h_new = self.update_fn(torch.cat([h, agg], dim=-1))
        e_new = self.edge_fn(torch.cat([e, m], dim=-1))

        return h_new, e_new
class MolecularMPNN(nn.Module):
    """
    Full denoising network epsilon_theta(X_t, A_t, t).
 
    Parameters
    ----------
    d_h      : hidden dimension (256 is good for N=39)
    n_layers : number of message-passing layers (6 is good for N=39)
    F_atom   : atom feature dimension (11)
    F_bond   : bond feature dimension (5)
 
    Forward
    -------
    X_t      : (B, N, F_atom)      noisy atom features
    A_t      : (B, N, N, F_bond)   noisy bond features
    t        : (B,)                 timestep indices (long)
 
    Returns
    -------
    eps_X    : (B, N, F_atom)      predicted atom noise
    eps_A    : (B, N, N, F_bond)   predicted bond noise (symmetrised)
    """
 
    def __init__(
        self,
        d_h:      int = 256,
        n_layers: int = 6,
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
 
    def forward(
        self,
        X_t: torch.Tensor,
        A_t: torch.Tensor,
        t:   torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
 
        # padding mask: True where atom is MASK token
        pad_mask = X_t.argmax(dim=-1) == ATOM_MASK_IDX    # (B, N)
 
        h   = self.atom_in(X_t)                            # (B, N, d_h)
        e   = self.bond_in(A_t)                            # (B, N, N, d_h)
        e_t = self.time_emb(t)                             # (B, d_h)
 
        for layer in self.layers:
            h, e = layer(h, e, e_t, pad_mask)
 
        eps_X = self.atom_out(h)                           # (B, N, F_atom)
 
        B, N, d_h = h.shape
        h_i   = h.unsqueeze(2).expand(B, N, N, d_h)
        h_j   = h.unsqueeze(1).expand(B, N, N, d_h)
        eps_A = self.bond_out(torch.cat([h_i, h_j], dim=-1))
        eps_A = 0.5 * (eps_A + eps_A.transpose(1, 2))     # symmetrise
 
        return eps_X, eps_A
 
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def ddpm_loss(
    model:    MolecularMPNN,
    X0:       torch.Tensor,       # (B, N, F_ATOM)
    A0:       torch.Tensor,       # (B, N, N, F_BOND)
    pad_mask: torch.Tensor,       # (B, N) True=padding  ← add this
    schedule: CosineNoiseSchedule,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute DDPM noise-prediction loss.
 
        L = L_X + L_A
        L_X = MSE( eps_X, eps_theta_X )  averaged over real atoms only
        L_A = MSE( eps_A, eps_theta_A )  averaged over real pairs only
 
    Returns
    -------
    loss   : scalar — total loss (backprop on this)
    loss_X : scalar — atom component (for logging)
    loss_A : scalar — bond component (for logging)
    """
    B, N, _ = X0.shape
 
    # sample random timestep per molecule
    t = torch.randint(1, schedule.T + 1, (B,), device=DEVICE)
 
    # forward process: corrupt X and A independently
    X_t, eps_X = q_sample(X0, t, schedule)
    A_t, eps_A = q_sample(A0, t, schedule)
 
    # network predicts noise
    pred_eps_X, pred_eps_A = model(X_t, A_t, t)
 
    # ── padding mask ─────────────────────────────────────────────────────────
    # real_atom[b,i] = 1.0 if atom i is not padding, else 0.0
    real_atom = (~pad_mask).float()   # (B, N)
    # real_pair[b,i,j] = 1.0 if both i and j are real atoms
    real_pair = real_atom.unsqueeze(2) * real_atom.unsqueeze(1) # (B, N, N)
 
    # ── atom loss ─────────────────────────────────────────────────────────────
    # squared error per atom per feature, then mask and mean
    err_X  = (eps_X - pred_eps_X) ** 2                         # (B, N, F_ATOM)
    err_X  = err_X.mean(dim=-1)                                 # (B, N)
    loss_X = (err_X * real_atom).sum() / real_atom.sum().clamp(min=1)
 
    # ── bond loss ─────────────────────────────────────────────────────────────
    # add this inside ddpm_loss, replace the bond loss section
    bond_weight = (A0.argmax(dim=-1) != 0).float() * 9.0 + 1.0  # (B,N,N)
    # real bonds weighted 10x more than no-bond positions
    
    err_A  = (eps_A - pred_eps_A) ** 2
    err_A  = err_A.mean(dim=-1)
    loss_A = (err_A * real_pair * bond_weight).sum() / (real_pair * bond_weight).sum().clamp(min=1)
 
    return loss_X + loss_A, loss_X, loss_A
from src.Dataset import get_dataloader
def train(
    smiles_list: list,
    epochs:      int   = 100,
    batch_size:  int   = 32,
    lr:          float = 2e-4,
    d_h:         int   = 256,
    n_layers:    int   = 6,
    T:           int   = 500,
    save_path:   str   = "module1_ddpm.pt",
    log_every:   int   = 50,
):
    loader    = get_dataloader(smiles_list, batch_size=batch_size)
    model     = MolecularMPNN(d_h=d_h, n_layers=n_layers).to(DEVICE)
    schedule  = CosineNoiseSchedule(T=T)
    optim     = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    print(f"Model parameters : {model.num_parameters():,}")
    print(f"Batches per epoch: {len(loader)}")
    print(f"Device           : {DEVICE}\n")

    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for X0, A0, pad_mask in loader:          # ← batch loop starts here
            optim.zero_grad()
            loss, lX, lA = ddpm_loss(model, X0, A0, pad_mask, schedule)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optim.step()

            epoch_loss += loss.item()            # ← inside batch loop
            step       += 1                      # ← inside batch loop

            if step % log_every == 0:            # ← inside batch loop
                print(f"  step {step:>6}  loss={loss.item():.4f}  "
                      f"L_X={lX.item():.4f}  L_A={lA.item():.4f}")

        # ── end of epoch ──────────────────────────────────────────────────
        scheduler.step()                         # ← inside epoch loop, outside batch loop
        avg = epoch_loss / len(loader)
        print(f"Epoch {epoch:>4}/{epochs}  avg_loss={avg:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        if epoch % 10 == 0:
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "d_h": d_h, "n_layers": n_layers}, save_path)
            print(f"  checkpoint saved -> {save_path}")

    return model, schedule
"""
Module 1 — Steps 4 & 5: Sampling and Evaluation
================================================
"""



DEVICE = torch.device("cuda")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Sampling (Reverse Process)
# ══════════════════════════════════════════════════════════════════════════════
#
# At generation time we run the DDPM reverse process:
#
#     p_theta(x_{t-1} | x_t) = N(x_{t-1}; mu_theta, beta_tilde_t * I)
#
# The mean is:
#
#     mu_theta = (1/sqrt(alpha_t)) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_theta)
#
# We start from x_T ~ N(0, I) and step from t=T down to t=1.
# At t=1 we don't add noise (z=0) — the final step is deterministic.
#
# After denoising we argmax the continuous outputs to recover discrete
# atom and bond types, then convert to SMILES via RDKit.

@torch.no_grad()
def sample(model, schedule, n_samples=16, n_atoms=MAX_ATOMS):
    """
    Generate molecules by running the full DDPM reverse process.

    Parameters
    ----------
    model     : trained MolecularMPNN
    schedule  : CosineNoiseSchedule
    n_samples : number of molecules to generate
    n_atoms   : number of atom slots (MAX_ATOMS=39)

    Returns
    -------
    list of SMILES strings — None where RDKit sanitisation failed
    """
    model.eval()
    B, N = n_samples, n_atoms

    # start from pure Gaussian noise on CUDA
    X_t = torch.randn(B, N, F_ATOM, device=DEVICE)
    A_t = torch.randn(B, N, N, F_BOND, device=DEVICE)

    # run reverse process from t=T down to t=1
    for t_val in range(schedule.T, 0, -1):

        t = torch.full((B,), t_val, dtype=torch.long, device=DEVICE)

        # network predicts the noise at this timestep
        pred_eps_X, pred_eps_A = model(X_t, A_t, t)

        # retrieve precomputed schedule values for this t
        alpha      = schedule.alpha[t_val]
        beta       = schedule.beta[t_val]
        sqrt_1m_ab = schedule.sqrt_1m_ab[t_val]
        beta_tilde = schedule.beta_tilde[t_val]

        # compute the reverse mean:
        # mu = 1/sqrt(alpha) * (x_t - beta/sqrt(1-alpha_bar) * eps_theta)
        coeff  = beta / sqrt_1m_ab
        mean_X = (1.0 / alpha.sqrt()) * (X_t - coeff * pred_eps_X)
        mean_A = (1.0 / alpha.sqrt()) * (A_t - coeff * pred_eps_A)

        # add noise for all steps except the last
        # at t=1 the final step is deterministic (z=0)
        if t_val > 1:
            mean_X = mean_X + beta_tilde.sqrt() * torch.randn_like(X_t)
            mean_A = mean_A + beta_tilde.sqrt() * torch.randn_like(A_t)

        X_t = mean_X
        A_t = mean_A

    # convert continuous outputs to discrete atom/bond types via argmax
    # then reconstruct SMILES using RDKit
    smiles = []
    for i in range(B):
        smi = tensors_to_smiles(X_t[i], A_t[i])
        smiles.append(smi)

    return smiles


def tensors_to_smiles(X, A):
    """
    Convert a single molecule's (X, A) tensors to a SMILES string.

    Takes argmax of continuous outputs to recover discrete types.
    Returns None if RDKit cannot sanitise the result.

    Parameters
    ----------
    X : (N, F_ATOM)      continuous atom features (post-denoising)
    A : (N, N, F_BOND)   continuous bond features (post-denoising)
    """
    from rdkit.Chem import RWMol
    from src.Data_Features import ATOM_TYPES

    # argmax to get discrete assignments
    atom_types = X.argmax(dim=-1).tolist()     # (N,)
    bond_types  = A.argmax(dim=-1)             # (N, N)

    # find real atoms — anything that isn't the MASK token
    real_atoms = [i for i, t in enumerate(atom_types) if t != ATOM_MASK_IDX]
    if not real_atoms:
        return None

    rwmol     = RWMol()
    local_idx = {}

    bond_map = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }

    # add real atoms
    for local_i, global_i in enumerate(real_atoms):
        atom_idx = atom_types[global_i]
        # atom_idx indexes into ATOM_TYPES list
        # if out of range (network predicted unknown) default to Carbon
        if atom_idx < len(ATOM_TYPES):
            atomic_num = ATOM_TYPES[atom_idx]
        else:
            atomic_num = 6   # Carbon fallback
        rwmol.AddAtom(Chem.Atom(atomic_num))
        local_idx[global_i] = local_i

    # add bonds (upper triangle only — avoid adding each bond twice)
    for i_g in real_atoms:
        for j_g in real_atoms:
            if j_g <= i_g:
                continue
            bt = bond_types[i_g, j_g].item()
            if bt == 0:
                continue    # no bond
            rwmol.AddBond(
                local_idx[i_g],
                local_idx[j_g],
                bond_map.get(bt, Chem.BondType.SINGLE)
            )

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
#
# Three standard metrics for generative molecular models:
#
# Validity   : fraction of generated SMILES that RDKit can parse
#              measures whether the model learned chemical rules
#
# Uniqueness : fraction of valid molecules that are distinct
#              measures whether the model is just memorising one molecule
#
# Novelty    : fraction of valid molecules not seen in training
#              measures whether the model is exploring new chemical space
#
# Together these answer: can it make real molecules (validity),
# diverse molecules (uniqueness), and new molecules (novelty)?

def evaluate(smiles_generated, smiles_train):
    """
    Compute validity, uniqueness, and novelty.

    Parameters
    ----------
    smiles_generated : list of SMILES strings (or None) from sample()
    smiles_train     : set of canonical SMILES from the training set

    Returns
    -------
    dict with keys: validity, uniqueness, novelty
    """

    def canonicalise(smi):
        """Standardise SMILES so CC and C-C count as the same molecule."""
        mol = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(mol) if mol else None

    # ── validity ──────────────────────────────────────────────────────────────
    # keep only molecules that survived RDKit sanitisation
    valid = [s for s in smiles_generated if s is not None]
    canon = [canonicalise(s) for s in valid]
    canon = [s for s in canon if s is not None]

    n_total  = len(smiles_generated)
    n_valid  = len(canon)

    # ── uniqueness ────────────────────────────────────────────────────────────
    # how many of the valid molecules are distinct
    unique   = set(canon)
    n_unique = len(unique)

    # ── novelty ───────────────────────────────────────────────────────────────
    # how many unique valid molecules weren't in the training set
    novel    = [s for s in unique if s not in smiles_train]
    n_novel  = len(novel)

    # ── compute fractions ─────────────────────────────────────────────────────
    validity   = n_valid  / n_total  if n_total  > 0 else 0.0
    uniqueness = n_unique / n_valid  if n_valid  > 0 else 0.0
    novelty    = n_novel  / n_unique if n_unique > 0 else 0.0

    print(f"\nEvaluation over {n_total} generated molecules:")
    print(f"  Validity   : {validity:.1%}  ({n_valid}/{n_total})")
    print(f"  Uniqueness : {uniqueness:.1%}  ({n_unique}/{n_valid})")
    print(f"  Novelty    : {novelty:.1%}  ({n_novel}/{n_unique})")
    print()

    return {
        "validity":   validity,
        "uniqueness": uniqueness,
        "novelty":    novelty,
        "examples":   list(unique)[:10],   # first 10 unique valid SMILES
    }


def get_train_set(smiles_list):
    """
    Build a set of canonical SMILES from your training data.
    Pass this into evaluate() as smiles_train.

    Usage
    -----
        train_set = get_train_set(smiles_list)
        results   = evaluate(generated, train_set)
    """
    canonical = set()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            canonical.add(Chem.MolToSmiles(mol))
    return canonical