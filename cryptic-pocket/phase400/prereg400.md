# Phase 400 pre-registration — pin the mmseqs version, and measure what pinning costs

Written before the kernel ran. Phase 399 deferred this deliberately: "Pinning the version is a one-line
change and is not made here, because changing the instrument mid-audit would be worse than recording its
tolerance." The audit is over, so the change is made now — but it is **not** made blind.

## 0. What is actually wrong

Every homology phase in this repository installs mmseqs2 the same way:

    curl -sL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz

21 builders do this. `latest` is a rolling static build, not a release: Phase 399's kernel printed the
version as a bare 40-hex commit hash, `79655858e784fa74dbf2ceea97910208720dbdee`, where a release build
reports its tag. So each homology phase ran on whatever master build was current that day, and nothing in
the repository records which.

Phase 399 measured the consequence. On **Phase 374's exact input** — the same 8,319 sequences, the same
`--min-seq-id 0.30 -c 0.8 --cov-mode 1` — it got **7,506 clusters where Phase 374 got 7,512**, and one
chain (`1evy_A`) flipped to leaked in both readings. Clustering the same input twice with the same binary
gave zero differences, so `easy-cluster` is deterministic and the binary is the only remaining suspect.
Phase 374 ran 2026-12-11, Phase 399 on 2026-12-23.

**The newest MMseqs2 release, 20-ae60e, was published 2026-11-23 — before both runs.** So no release
matches either run, and pinning to one will give a third answer. That is the cost this phase measures
before paying it.

## 1. What this phase does

One CPU kernel. The data-loading code is **lines 1–130 of `phase399/build_nb399.py`, byte for byte**, so
the input is Phase 399's input, which Phase 399's GATE 2 tied to Phase 374's. The kernel then installs
three binaries and clusters **one** fasta with each:

| label | source | sha256 (recorded here, asserted in the kernel) |
|---|---|---|
| `latest` | `https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz` | not pinnable, by definition |
| `r20` | release `20-ae60e`, 2026-11-23 | `170e3e73e73449c43619ef9ee3de1401bc653df9ec3fe1761d00ee042846cc9d` |
| `r19` | release `19-ab57c`, 2026-11-19 | `f085b64d1cf72e9c559c1cbd45741665d9af1262a2a5b05e2d9d51a034667054` |

The two sha256 values were computed locally, on this machine, from GitHub's release assets before this
file was committed. GitHub release assets are immutable, so a tag plus a hash is a real pin; `latest` has
no stable bytes to hash.

Phase 374's input is `POOL7004 + EXTRA335 + CBTRAIN700 + CBTEST182 + CSB98` in that order. The kernel
writes it **once**, prints its md5, and points all three clusterings at that one file, so the binary is
the only thing that varies.

## 2. Verdicts, with predictions

- **V1 — does `latest` still give 7,506?** This is the control. Phase 399 ran today, so the same build
  should still be served. **Prediction: 7,506 clusters, and `1evy_A` leaked.** If this fails, the drift is
  faster than daily, or the input is not what I believe it is, and nothing else in this phase is readable.
- **V2 — what does the pinned release give?** **Prediction: neither 7,512 nor 7,506** — a release commit
  is a third commit — but **within ~20 clusters of both**, and with **every cryptic-side flag unchanged**:
  csb 73/98 leaked in reading (b), 82/98 in reading (a), and 4/16 of the strict 16.
- **V3 — r19 as a sensitivity check.** **Prediction: a different count again, cryptic-side flags still
  unchanged.** If two releases four days apart disagree on a cryptic flag, the instrument is far more
  fragile than Phase 399's one-chain estimate and that is the headline, not the pin.
- **V4 — the input's md5**, recorded so that any future phase can prove its input is this input. No
  prediction; there is nothing stored to compare against.

## 3. The decision rule, fixed before the numbers

Pin every builder to **20-ae60e** — the newest release predating every homology run in this repository —
**if** it leaves the cryptic-side flags unchanged (csb 73 and 82, strict 16 at 4). If it changes any of
them and r19 does not, pin to r19 instead. If neither preserves them, pin to **20-ae60e anyway** and
record the flag deltas as a correction: a reproducible instrument with a documented offset is worth more
than an unreproducible one. The rule is written down here so the choice cannot be made by whichever
answer flatters the published figures.

## 4. Gates

- **G1** — the pool partition reproduces Phase 374's GATE 1: 7,004 trained on, 335 never trained on.
  Inherited from Phase 399's code; if it fails, the splice is broken.
- **G2** — all three binaries report a version, and each pinned tarball's sha256 equals the value in the
  table above. A mismatch means GitHub served different bytes and the pin is worthless.
- **G3** — all three clusterings read the same file. Asserted by construction: one write, one md5.

## 5. Limits

- Pinning fixes the instrument **going forward**. It does not re-run any past phase, and every flag in
  the repository was produced by an unpinned binary. This phase bounds that error on the cryptic side; it
  does not remove it.
- `easy-cluster` is greedy and order-sensitive. Order is held fixed here, but no phase has ever recorded
  its input's md5, so for phases before this one the order is assumed, not proven, to have been identical.
- This pins mmseqs only. Three builders (298, 315a, 342a) install **foldseek** from the same unpinned
  host; the same defect, a separate tool, handled alongside and reported separately.
- `phase251_clean_centers.ipynb` has no builder in the repository, so its install line can only be
  pinned by editing the published notebook. It is left alone; the notebook is a record of what ran.
