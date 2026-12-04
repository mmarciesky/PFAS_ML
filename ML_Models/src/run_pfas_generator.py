"""
run_pfas_generator.py
---------------------
Example script showing how to use PFASGenerator.
Replace smiles_list with your actual 470 PFAS SMILES.

Run:
    python run_pfas_generator.py
"""

from pfas_generator import PFASGenerator

# ── Your PFAS SMILES go here ──────────────────────────────────────────────
# Replace this with your actual smiles_list variable
smiles_list = [
    "C(F)(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O",   # PFOA
    "C(F)(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)S(=O)(=O)O",  # PFOS
    # ... your full 470 molecules
]

# ── 1. Initialise ─────────────────────────────────────────────────────────
gen = PFASGenerator(
    smiles_list=smiles_list,
    pretrained_model="entropy/gpt2_zinc_87m",  # downloads ~350MB on first run
    output_dir="./pfas_gpt2_finetuned",
    epochs=15,          # increase to 25-30 if novelty is low
    batch_size=8,       # reduce to 4 if OOM on CPU
    lr=5e-5,
)

# ── 2. Train ──────────────────────────────────────────────────────────────
gen.train()

# ── 3. Evaluate ───────────────────────────────────────────────────────────
results = gen.evaluate(
    n_samples=500,
    temperature=1.0,    # lower (0.8) = more PFAS-like, less diverse
                        # higher (1.2) = more diverse, less PFAS-like
)

print(results["summary"])

# ── 4. Inspect novel PFAS-like molecules ──────────────────────────────────
print(f"Novel PFAS-like molecules (first 10):")
for smi in results["pfas_like"][:10]:
    print(f"  {smi}")

# ── 5. Save for reuse ─────────────────────────────────────────────────────
gen.save()

# ── To reload later without retraining ───────────────────────────────────
# gen2 = PFASGenerator(smiles_list)
# gen2.load("./pfas_gpt2_finetuned")
# results2 = gen2.evaluate(n_samples=500)
