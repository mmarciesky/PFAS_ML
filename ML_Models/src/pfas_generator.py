"""
pfas_generator.py
-----------------
Fine-tunes a pretrained GPT-2 SMILES model on a small PFAS dataset using
SMILES-string augmentation, then generates and evaluates novel, unique,
valid PFAS-like molecules.

Note: this version trains directly on SMILES (not SELFIES). The pretrained
checkpoint (entropy/gpt2_zinc_87m) was trained on SMILES, and its tokenizer
does not understand SELFIES syntax, so SELFIES round-tripping was dropped in
favor of matching the model's native representation. Validity isn't
structurally guaranteed this way, but a pretrained model + RDKit validity
filtering gets you most of the same benefit with far less integration risk.

Dependencies:
    pip install transformers torch rdkit-pypi

Usage:
    from pfas_generator import PFASGenerator

    gen = PFASGenerator(smiles_list)
    gen.train()
    results = gen.evaluate(n_samples=500)
    print(results["summary"])
    novel_mols = results["novel_smiles"]
"""

import os
import random
import logging
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── lazy imports so missing packages give a clear error ──────────────────────

def _require(pkg, install_name=None):
    import importlib
    try:
        return importlib.import_module(pkg)
    except ImportError:
        name = install_name or pkg
        raise ImportError(f"Missing package '{name}'. Run: pip install {name}")


# ────────────────────────────────────────────────────────────────────────────
#  SMILES augmentation helpers
# ────────────────────────────────────────────────────────────────────────────

def smiles_augment(smiles_list: List[str], n_variants: int = 4) -> List[str]:
    """
    Augments a SMILES list via RDKit's random SMILES re-rendering
    (same molecule, different valid string), giving ~n_variants+1x
    more training signal on small datasets.
    """
    Chem = _require("rdkit.Chem", "rdkit-pypi")
    augmented = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            log.warning(f"Skipping invalid SMILES: {smi}")
            continue
        augmented.append(Chem.MolToSmiles(mol))  # canonical form
        for _ in range(n_variants):
            try:
                augmented.append(Chem.MolToSmiles(mol, doRandom=True))
            except Exception:
                pass
    return augmented


# ────────────────────────────────────────────────────────────────────────────
#  Dataset
# ────────────────────────────────────────────────────────────────────────────

class SMILESDataset:
    """
    Wraps a list of (already-augmented) SMILES strings as a
    HuggingFace-compatible dataset for causal LM fine-tuning.
    """

    def __init__(self, smiles_list: List[str], tokenizer, max_length: int = 128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = smiles_list
        log.info(f"Dataset: {len(self.samples)} training SMILES (post-augmentation)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text = self.tokenizer.bos_token + self.samples[idx] + self.tokenizer.eos_token
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze()
        # labels: -100 on padding so loss ignores it
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {"input_ids": input_ids, "labels": labels}


# ────────────────────────────────────────────────────────────────────────────
#  Main module
# ────────────────────────────────────────────────────────────────────────────

class PFASGenerator:
    """
    Fine-tunes a pretrained GPT-2 SMILES language model on a small
    PFAS SMILES dataset and generates novel, valid, unique molecules.

    Parameters
    ----------
    smiles_list : list of str
        Your training SMILES (e.g. the 470 PFAS molecules). Must be valid.
    pretrained_model : str
        HuggingFace model ID.  Default is a GPT-2 pretrained on 1.1B ZINC SMILES.
        Other good options:
          - "entropy/gpt2_zinc_87m"        (smaller, faster)
          - "seyonec/SMILES_tokenized_PubChem_shard00_160k"
    output_dir : str
        Where to save the fine-tuned model checkpoints.
    epochs : int
        Fine-tuning epochs. 10-20 is usually enough for ~500 molecules.
    batch_size : int
        Reduce if you hit OOM. 8 works on most laptops (CPU or GPU).
    lr : float
        Learning rate. 5e-5 is safe; go lower (2e-5) if loss is noisy.
    max_length : int
        Max token length. 128 covers most PFAS SMILES comfortably.
    seed : int
        Random seed for reproducibility.
    """

    PRETRAINED_DEFAULT = "entropy/gpt2_zinc_87m"

    def __init__(
        self,
        smiles_list: List[str],
        pretrained_model: str = PRETRAINED_DEFAULT,
        output_dir: str = "./pfas_gpt2_finetuned",
        epochs: int = 15,
        batch_size: int = 8,
        lr: float = 5e-5,
        max_length: int = 128,
        seed: int = 42,
    ):
        self.smiles_list = smiles_list
        self.pretrained_model = pretrained_model
        self.output_dir = output_dir
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.max_length = max_length
        self.seed = seed
        self.model = None
        self.tokenizer = None
        self._training_smiles_canonical = None
        self._last_gen_stats = None

        random.seed(seed)

    # ── Training ─────────────────────────────────────────────────────────────

    def train(self):
        """Fine-tune the pretrained model on smiles_list."""
        import torch
        from transformers import GPT2LMHeadModel, GPT2Tokenizer, TrainingArguments, Trainer

        log.info(f"Loading pretrained model: {self.pretrained_model}")
        tokenizer = GPT2Tokenizer.from_pretrained(self.pretrained_model)

        # GPT-2 has no pad token by default — use EOS
        tokenizer.pad_token = tokenizer.eos_token

        model = GPT2LMHeadModel.from_pretrained(self.pretrained_model)
        model.config.pad_token_id = tokenizer.eos_token_id

        # Augment SMILES (random re-renderings of same molecule)
        log.info("Augmenting SMILES via random re-rendering...")
        augmented_smiles = smiles_augment(self.smiles_list, n_variants=4)
        log.info(f"{len(self.smiles_list)} originals -> {len(augmented_smiles)} after augmentation")
        self._training_smiles_canonical = set(
            s for s in augmented_smiles  # already canonical-or-random valid SMILES
        )

        dataset = SMILESDataset(augmented_smiles, tokenizer, max_length=self.max_length)

        # TrainingArguments renamed no_cuda -> use_cpu in newer transformers
        # versions. Build kwargs dynamically so this works either way.
        base_kwargs = dict(
            output_dir=self.output_dir,
            num_train_epochs=self.epochs,
            per_device_train_batch_size=self.batch_size,
            learning_rate=self.lr,
            warmup_steps=50,
            weight_decay=0.01,
            logging_steps=20,
            save_strategy="epoch",
            save_total_limit=2,
            seed=self.seed,
            report_to="none",           # disable wandb etc.
            dataloader_num_workers=0,   # safe for small datasets
        )

        import inspect
        ta_params = inspect.signature(TrainingArguments.__init__).parameters
        if not torch.cuda.is_available():
            if "use_cpu" in ta_params:
                base_kwargs["use_cpu"] = True
            elif "no_cuda" in ta_params:
                base_kwargs["no_cuda"] = True
            # else: neither kwarg exists, device is auto-detected anyway

        training_args = TrainingArguments(**base_kwargs)

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
        )

        log.info("Starting fine-tuning...")
        trainer.train()

        self.model = model
        self.tokenizer = tokenizer
        log.info(f"Fine-tuning complete. Model saved to {self.output_dir}")

    # ── Generation ───────────────────────────────────────────────────────────

    def generate(self, n_samples: int = 500, temperature: float = 1.0,
                 top_k: int = 50, top_p: float = 0.95,
                 max_atoms: Optional[int] = 30,
                 max_attempts: Optional[int] = 500) -> List[str]:
        """
        Generate SMILES strings from the fine-tuned model.

        Parameters
        ----------
        n_samples : int
            How many molecules to attempt to generate (upper bound on
            returned list length).
        temperature : float
            Higher = more diverse but less PFAS-like. Try 0.8–1.2.
        top_k : int
            Top-k sampling. 50 is a good default.
        top_p : float
            Nucleus sampling threshold.
        max_atoms : int or None
            Maximum *total* atom count, including hydrogens (i.e. after
            Chem.AddHs) — this is what drives DFT basis-set size and SCF
            cost, not just the heavy-atom count. Molecules exceeding this
            are rejected, same as invalid SMILES. Set to None to disable
            the size filter.
        max_attempts : int or None
            Hard cap on total generation attempts, regardless of how many
            valid molecules have been found. Default 500 — the model gets
            exactly 500 tries and returns whatever passed the filters,
            rather than retrying indefinitely until n_samples succeed.
            Set to None to fall back to unbounded retrying (old behavior).

        Returns
        -------
        list of str
            Valid, canonicalised SMILES strings (invalid or oversized ones
            are dropped). May be shorter than n_samples if max_attempts is
            reached first.
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call .train() before .generate()")

        import torch
        Chem = _require("rdkit.Chem", "rdkit-pypi")

        self.model.eval()
        device = next(self.model.parameters()).device

        valid_smiles = []
        attempts = 0
        batch = 32  # generate in batches for speed
        n_invalid = 0
        n_oversized = 0

        log.info(f"Generating up to {n_samples} molecules "
                  f"(max_atoms={max_atoms}, max_attempts={max_attempts})...")

        while len(valid_smiles) < n_samples:
            if max_attempts is not None and attempts >= max_attempts:
                log.info(f"Reached max_attempts={max_attempts}; stopping.")
                break

            # Don't overshoot max_attempts on the last batch
            this_batch = batch
            if max_attempts is not None:
                this_batch = min(batch, max_attempts - attempts)

            attempts += this_batch
            input_ids = torch.tensor(
                [[self.tokenizer.bos_token_id]] * this_batch
            ).to(device)

            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids,
                    max_length=self.max_length,
                    do_sample=True,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            for seq in outputs:
                text = self.tokenizer.decode(seq, skip_special_tokens=True)
                mol = Chem.MolFromSmiles(text)
                if not mol:
                    n_invalid += 1
                    continue
                if max_atoms is not None:
                    mol_h = Chem.AddHs(mol)
                    if mol_h.GetNumAtoms() > max_atoms:
                        n_oversized += 1
                        continue
                valid_smiles.append(Chem.MolToSmiles(mol))  # canonicalise

        if max_attempts is not None and attempts >= max_attempts and len(valid_smiles) < n_samples:
            log.warning(
                f"Only {len(valid_smiles)}/{n_samples} requested molecules passed "
                f"filters within {attempts} attempts. "
                f"Rejected: {n_invalid} invalid SMILES, {n_oversized} oversized. "
                "Lower temperature, relax max_atoms, or raise max_attempts to get more."
            )

        self._last_gen_stats = {
            "attempts": attempts, "n_invalid": n_invalid,
            "n_oversized": n_oversized, "n_valid": len(valid_smiles),
        }
        return valid_smiles[:n_samples]

    # ── Evaluation ───────────────────────────────────────────────────────────

    def evaluate(self, n_samples: int = 500, temperature: float = 1.0,
                 top_k: int = 50, top_p: float = 0.95,
                 max_atoms: Optional[int] = 30,
                 max_attempts: Optional[int] = 500) -> Dict:
        """
        Generate molecules and compute metrics in this order:
          1. PFAS-like  : fraction of all valid (<=max_atoms) generations
                          that contain at least one C-F bond
          2. Unique     : fraction of PFAS-like molecules that are distinct
                          from each other (computed only within PFAS-like set)
          3. Novel      : fraction of unique PFAS-like molecules not present
                          in the original training set (computed only within
                          the unique PFAS-like set)

        max_atoms : int or None
            Heavy-atom cap passed through to generate(). Default 30.

        Returns
        -------
        dict with keys:
            summary         : human-readable string
            valid_smiles    : all valid (<=max_atoms) generated SMILES
            pfas_like       : valid SMILES with at least one C-F bond
            pfas_unique     : pfas_like, deduplicated
            novel_smiles    : pfas_unique, excluding training-set matches
            metrics         : dict of float metrics
        """
        Chem = _require("rdkit.Chem", "rdkit-pypi")

        # ── canonical training set for novelty check ──────────────────────
        training_canonical = set()
        for smi in self.smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol:
                training_canonical.add(Chem.MolToSmiles(mol))

        # ── generate (already filtered to <= max_atoms, capped at max_attempts) ──
        generated = self.generate(n_samples, temperature, top_k, top_p,
                                   max_atoms=max_atoms, max_attempts=max_attempts)
        n_attempted = n_samples

        # ── re-validate generated SMILES (generate() already filtered, this is a safety net) ──
        valid = []
        for smi in generated:
            mol = Chem.MolFromSmiles(smi)
            if mol:
                valid.append(Chem.MolToSmiles(mol))   # canonical form

        # ── PFAS-likeness gate: at least one C-F bond ──────────────────────
        # This now runs FIRST. Uniqueness and novelty are computed only
        # within the PFAS-like subset, not across all valid molecules.
        def has_cf_bond(smi):
            mol = Chem.MolFromSmiles(smi)
            if not mol:
                return False
            for bond in mol.GetBonds():
                a1 = bond.GetBeginAtom().GetAtomicNum()
                a2 = bond.GetEndAtom().GetAtomicNum()
                if (a1 == 6 and a2 == 9) or (a1 == 9 and a2 == 6):
                    return True
            return False

        pfas_like_all = [smi for smi in valid if has_cf_bond(smi)]
        actual_attempts = self._last_gen_stats["attempts"] if self._last_gen_stats else n_attempted
        pfas_likeness = len(pfas_like_all) / actual_attempts if actual_attempts else 0.0

        # ── uniqueness, WITHIN the PFAS-like subset ────────────────────────
        pfas_unique = list(set(pfas_like_all))
        uniqueness = len(pfas_unique) / len(pfas_like_all) if pfas_like_all else 0.0

        # ── novelty, WITHIN the unique PFAS-like subset ────────────────────
        pfas_novel = [smi for smi in pfas_unique if smi not in training_canonical]
        novelty = len(pfas_novel) / len(pfas_unique) if pfas_unique else 0.0

        # ── summary ───────────────────────────────────────────────────────
        metrics = {
            "attempted":      actual_attempts,
            "requested":      n_attempted,
            "pfas_likeness":  round(pfas_likeness, 4),
            "uniqueness":     round(uniqueness,    4),  # within PFAS-like
            "novelty":        round(novelty,       4),  # within unique PFAS-like
            "n_valid":        len(valid),
            "n_pfas_like":    len(pfas_like_all),
            "n_unique":       len(pfas_unique),
            "n_novel":        len(pfas_novel),
        }

        gen_stats = getattr(self, "_last_gen_stats", None)
        stats_line = ""
        if gen_stats:
            stats_line = (
                f"  Rejected      : {gen_stats['n_invalid']} invalid SMILES, "
                f"{gen_stats['n_oversized']} oversized (>{max_atoms} atoms)\n"
                f"  Total attempts: {gen_stats['attempts']}\n"
            )

        summary = (
            f"\n{'='*50}\n"
            f"  PFAS Generator Evaluation (requested {n_attempted}, "
            f"<= {max_atoms} atoms, max {max_attempts} attempts)\n"
            f"{'='*50}\n"
            f"{stats_line}"
            f"  PFAS-like     : {pfas_likeness*100:.1f}%  ({metrics['n_pfas_like']} of {actual_attempts} attempts have C-F bonds)\n"
            f"  -- within PFAS-like --\n"
            f"  Unique        : {uniqueness*100:.1f}%  ({metrics['n_unique']} of {metrics['n_pfas_like']})\n"
            f"  Novel         : {novelty*100:.1f}%  ({metrics['n_novel']} of {metrics['n_unique']}, vs. training set)\n"
            f"{'='*50}\n"
        )

        log.info(summary)

        return {
            "summary":      summary,
            "valid_smiles": valid,
            "pfas_like":    pfas_like_all,
            "pfas_unique":  pfas_unique,
            "novel_smiles": pfas_novel,
            "metrics":      metrics,
        }

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, path: Optional[str] = None):
        """Save fine-tuned model and tokenizer."""
        path = path or self.output_dir
        if self.model is None:
            raise RuntimeError("Nothing to save — call .train() first")
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        log.info(f"Model saved to {path}")

    def load(self, path: Optional[str] = None):
        """Load a previously saved fine-tuned model."""
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
        path = path or self.output_dir
        self.tokenizer = GPT2Tokenizer.from_pretrained(path)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = GPT2LMHeadModel.from_pretrained(path)
        log.info(f"Model loaded from {path}")