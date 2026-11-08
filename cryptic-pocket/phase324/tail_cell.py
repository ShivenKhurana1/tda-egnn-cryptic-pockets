# ---- inference constants for the public tool ----
SD = ALL["stack3"]["seeds"]
V = sorted(SD[0]["val"]); vy = np.concatenate([SD[0]["val"][k]["y"] for k in V])
vp = np.concatenate([np.mean([SD[s]["val"][k]["p"] for s in range(8)], 0) for k in V])
ths = np.linspace(0.05, 0.95, 91); thr = float(ths[np.argmax([matthews_corrcoef(vy, vp >= th) for th in ths])])
assets = dict(topo_names_kept=list(blob["topo_names"]), topo_mean=np.asarray(blob["topo_mean"], np.float32), topo_std=np.asarray(blob["topo_std"], np.float32),
              dropped_names=list(blob.get("dropped_names", [])), n_pre=int(N_PRE), topo_dim=int(TOPO_DIM), side_dim=int(SIDE_DIM), geom_dim=int(GEOM_DIM),
              pos_weight=float(POS_WEIGHT), threshold=thr, seeds=list(range(8)),
              val_pr={s: float(SD[s]["val_pr"]) for s in range(8)}, epochs={s: int(SD[s]["epochs"]) for s in range(8)},
              model=dict(cls="LocalizingEGNN", h=128, L=4, dr=0.1, plm_dim=1280, plm2_dim=1024, plm4_dim=1280, use_loc_head=True),
              plms=dict(esm3b="facebook/esm2_t36_3B_UR50D", esm650="facebook/esm2_t33_650M_UR50D", prott5="Rostlab/prot_t5_xl_half_uniref50-enc",
                        saprot="westlake-repl/SaProt_650M_PDB"),
              protocol="Phase 310: stack3 fine-tuned from the Phase 266b checkpoints on 700 CryptoBench train chains, early stopping on val PR "
                       "(patience 8, max 40 epochs); deployed inference = mean over apo chain, ligand-free PDB siblings and AlphaFold DB model, "
                       "then over the 8 seeds (Phase 322e)")
torch.save(assets, WORK / "tool_assets.pt")
print("val threshold", thr, "| kept topology columns", len(assets["topo_names_kept"]), "| dropped", assets["dropped_names"])

# ---- reference bundle: three test chains with a PDB sibling and an AlphaFold model, every input tensor and the per-seed predictions ----
byk = {(str(dd.pdb_id).lower(), str(dd.chain_id)): dd for dd in splits["test"]}
pick = [k for k in sorted(byk) if SIB.get(f"{k[0]}_{k[1]}") and AF.get(f"{k[0]}_{k[1]}")][:3]
REF = {}
for k in pick:
    dd = byk[k]; key = f"{k[0]}_{k[1]}"
    REF[key] = dict(pdb_id=k[0], chain_id=k[1], x=dd.x.clone(), pos=dd.pos.clone(), edge_index=dd.edge_index.clone(), edge_attr=dd.edge_attr.clone(),
                    plm_emb=dd.plm_emb.clone(), plm2_emb=dd.plm2_emb.clone(), plm4_emb=dd.plm4_emb.clone(), y=dd.y.clone(),
                    siblings=SIB[key], alphafold=AF[key],
                    preds={s: {f: SD[s]["test"][k][f] for f in ("p", "ps", "pa")} for s in range(8)})
torch.save(REF, WORK / "tool_reference.pt"); print("reference chains", pick)
print("done")
