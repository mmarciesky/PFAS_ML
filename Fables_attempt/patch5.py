p = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\gnn_run.py"
s = open(p, encoding="utf-8").read()

# run() signature: accept a pretrained encoder + freeze flag
old = "def run(key, arms, seeds, epochs, hidden, layers, batch):"
new = ("def run(key, arms, seeds, epochs, hidden, layers, batch,\n"
       "        init=None, freeze=False, suffix=\"\"):")
assert s.count(old) == 1
s = s.replace(old, new)

# load the encoder state dict once
old2 = '''    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device={dev}")'''
new2 = '''    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device={dev}")

    enc_sd = None
    if init:
        enc_sd = torch.load(init, map_location=dev)
        print(f"  encoder initialised from {os.path.basename(init)}"
              f"{' (frozen)' if freeze else ' (fine-tuned)'}", flush=True)'''
assert s.count(old2) == 1
s = s.replace(old2, new2)

# pass it into train_model
old3 = '''                hidden=hidden, layers=layers, epochs=epochs, batch=batch,
                device=dev, seed=s)'''
new3 = '''                hidden=hidden, layers=layers, epochs=epochs, batch=batch,
                device=dev, seed=s, init_encoder=enc_sd, freeze_encoder=freeze)'''
assert s.count(old3) == 1
s = s.replace(old3, new3)

# tag the arm label so transfer runs do not overwrite scratch runs
old4 = '''        t = EV.three_tier(obs, P, list(te.smiles.values[kte]), label=arm)'''
new4 = '''        t = EV.three_tier(obs, P, list(te.smiles.values[kte]), label=arm + suffix)'''
assert s.count(old4) == 1
s = s.replace(old4, new4)

old5 = '''    allt.to_csv(os.path.join(RES, f"{key}_gnn.csv"), index=False)'''
new5 = '''    sfx = suffix.replace("+", "_").replace("(", "").replace(")", "")
    allt.to_csv(os.path.join(RES, f"{key}_gnn{sfx}.csv"), index=False)'''
assert s.count(old5) == 1
s = s.replace(old5, new5)

old6 = '''    np.savez(os.path.join(RES, f"{key}_gnn_preds.npz"),'''
new6 = '''    np.savez(os.path.join(RES, f"{key}_gnn{sfx}_preds.npz"),'''
assert s.count(old6) == 1
s = s.replace(old6, new6)

# CLI
old7 = '''    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    run(a.key, a.arms.split(","), a.seeds, a.epochs, a.hidden, a.layers, a.batch)'''
new7 = '''    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--init", default=None,
                    help="path to a pretrained encoder .pt (transfer learning)")
    ap.add_argument("--freeze", action="store_true",
                    help="train the head only, leaving the encoder fixed")
    ap.add_argument("--suffix", default="",
                    help="label suffix, e.g. +pre(patents)")
    a = ap.parse_args()
    sfx = a.suffix
    if a.init and not sfx:
        stem = os.path.basename(a.init).replace("_encoder.pt", "")
        sfx = f"+pre({stem}{',frozen' if a.freeze else ''})"
    run(a.key, a.arms.split(","), a.seeds, a.epochs, a.hidden, a.layers,
        a.batch, init=a.init, freeze=a.freeze, suffix=sfx)'''
assert s.count(old7) == 1
s = s.replace(old7, new7)

open(p, "w", encoding="utf-8").write(s)
print("gnn_run.py: transfer-learning arms wired in")
