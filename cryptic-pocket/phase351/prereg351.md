# Phase 351 pre-registration: what the misses are

Fixed before `audit351.py` was written and before any annotated rate was computed. Nothing here was chosen after seeing a number.

## The obstacle this addresses

The fourth of the four obstacles named for the ISEF write-up: the label ceiling. CryptoBench gives one cryptic site per chain,
the union over the holo entries that defined it. Phase 326 established that ECLIPSE's misses are not random surface: on a miss
the model has selected another pocket, and at residue level, on 182 CryptoBench test chains, top-20 residues in a non-site
pocket contact a ligand in another deposited structure 76% of the time against a 38% chance rate.

That measurement is residue level, on the wrong chain set, and against a chance rate high enough that it cannot carry a claim
on its own. This phase asks the same question at the level the project actually reports, the top-3 pocket on the strict 114, with
the chance rate computed by the same procedure and printed beside every number.

## What this phase is not

Strict top-3 is 0.693 and stays 0.693. No quantity computed here is added to it, blended into it, or reported as an adjusted,
effective or corrected version of it. The goal of 0.80 strict top-3 is not approached by this phase and no sentence in the
write-up may suggest it is. What this phase can change is the interpretation of the 31% of strict chains the shipped system
misses: whether those are pockets nothing has ever been seen bound to, or sites the PDB has independently annotated and
CryptoBench's one-site-per-chain convention does not credit. That is a statement about the benchmark, reported with its own
baseline, and it is a secondary criterion in the strict sense that it answers a different question.

## Instrument

The shipped configuration, not the Phase 337 union pool. Pockets are `pockets(r["p"], r["cen"], "grow", 30, 12.0)` and the
judgement is `judge()`, both imported from `pockets327.py` rather than copied, so a hit is a pocket centre within 8 A of the
site centre and the ordering is the summed-probability ordering the released tool uses. The script asserts that this reproduces
strict success@3 0.693 and success@1 0.500 before computing anything else, the line Phase 327 logs for the shipped
configuration; the run is void if it does not. (As first written this document said success@1 0.518. That is the CV number from
Phase 350's table, transcribed in error. The first run reproduced 0.693 and 0.500 and tripped the assertion on the wrong
constant, which is recorded here rather than quietly corrected.)

Chain set: the strict 114, Phase 325 test16 plus csb98, from `p327_records.pkl`.

## The evidence channel

Phase 342a's retrieval, reused without recomputation. Foldseek against the whole PDB, BioLiP binding-site annotations
transferred through the alignment, giving per query residue a TM-weighted vote and a coverage denominator. The per-residue prior
is `vote / max(cov, 1e-9)`, the same expression Phase 342b used.

Two arms, both reported:

* `deploy` (PRIMARY here). Drops the query's own PDB entry and the holo entries that defined its CryptoBench label, keeping
  close homologs. This is the right arm for a label-coverage question, because the question is whether anything anywhere has
  been seen bound at that pocket, not whether a remote homolog could have predicted it. Note the direction of the exclusion: it
  removes evidence for the true site and removes nothing from a decoy, so it makes the comparison harder for the true site, not
  easier for the model.
* `strict`. Additionally drops any hit at 30% sequence identity or above and any hit sharing the query's UniProt accession.
  Reported as the homology-clean variant.

A pocket is PDB-annotated when `r_max >= 0.5` and `r_cov >= 0.5`, where `r_max` is the largest per-residue prior in the pocket
and `r_cov` is the share of the pocket's residues with a nonzero coverage denominator. The second condition is there so that a
pocket cannot be called annotated on the strength of one stray aligned residue. The full threshold sweep over `r_max` in 0.1
steps is reported as a curve with the chance baseline recomputed at every point, so the conclusion does not rest on 0.5.

## The chance baseline

For each chain, 1000 triples drawn uniformly without replacement from that chain's own pocket pool, scored by the same
criterion, `default_rng(0)`. This is the comparison that Phase 326 did not have in the right form. Also reported: the annotated
rate over every pocket in the pool, and over non-site pockets only.

## Gates, all evaluated before the headline number

* **Gate A, coverage.** At least 90 of the 114 strict chains must have at least one usable retrieval hit in the `deploy` arm.
  Phase 342a reports 108 of 114, so this is expected to pass; if it fails the audit is under-powered and is reported as such.
* **Gate B, positive control.** The pocket containing the true CryptoBench site must be PDB-annotated at a higher rate than a
  random pocket from the same chain, with a bootstrap CI excluding zero. If the true site is not enriched, the evidence channel
  is broken and the entire phase is void. This is the check that the asset measures what it claims to.
* **Gate C, discrimination.** The random-triple annotated rate must be below 0.60. At or above that, a triple of arbitrary
  pockets looks annotated too, the criterion cannot distinguish a rescued miss from a coincidence, and the result is reported as
  uninformative with the number given and no claim attached.

## Primary endpoint

Over the strict chains the shipped top-3 misses, the share where at least one of those three pockets is PDB-annotated, minus the
same share for random triples on the same chains. 2000-draw paired bootstrap over chains, `default_rng(0)`. A positive lower
bound means a measurable part of the gap to 0.80 is the benchmark's label convention rather than the model choosing badly. It
does not mean the gap is smaller.

## Kill criterion

If Gate C fails, or the primary CI includes zero, the phase is recorded as not supporting a label-coverage reading of the
misses, and the ISEF write-up keeps the Phase 326 residue-level observation as an aside with its chance rate attached and
nothing more. In that case obstacle 4 is closed as a reporting option, not resolved.

## Why this may be null, recorded in advance

BioLiP over the whole PDB with close homologs retained is a generous annotation source. Crystallographic additives, buffer
components and cryoprotectants sit in surface depressions, and the `deploy` arm will transfer them. If most pockets on most
proteins carry some annotation, Gate C fails by construction. That outcome is informative about the benchmark's labels being
unauditable by this route, and it is the reason Gate C is a gate and not a footnote.

## Cost

CPU only, local, minutes. `phase342a_retrieval.npz` is 4.7 MB and already downloaded from the Phase 342a kernel output. No
GPU, no training, nothing retrained, no Kaggle quota consumed.

---

# Result

Run 2026-11-26, CPU, local, under four minutes. `audit351.py` reproduced the shipped strict line, success@1 0.500 and
success@3 0.693, before computing anything else.

## Gates

| gate | deploy | strict | verdict |
|---|---|---|---|
| A, coverage of the strict 114 | 109 | 99 | PASS both |
| B, true site pocket vs a random pocket on the same chain | 0.718 vs 0.467, +0.251 [+0.176, +0.324], n 78 | 0.714 vs 0.441, +0.273 [+0.193, +0.348], n 70 | PASS both |
| C, random-triple annotated rate below 0.60 | 0.823 | 0.820 | **FAIL both** |

Gate B is the one that matters for trusting the asset, and it passes in both arms with a wide margin. BioLiP transfer through
Foldseek genuinely concentrates on the true cryptic site at pocket level, which it had never been checked for: Phase 342 only
ever asked whether it could rank, never whether it was right about the site it did mark.

Gate C fails for the reason recorded in advance. A pocket on a strict chain carries annotation 0.441 of the time on average and
0.333 for non-site pockets, so asking whether any of three pockets is annotated saturates at 0.82 by arithmetic. The criterion I
proposed for obstacle 4 is close to vacuous at the level the project reports.

## Primary endpoint, as pre-registered

| arm | misses | top-3 annotated | random triple | difference |
|---|---|---|---|---|
| deploy | 32 | 0.812 | 0.823 | -0.010 [-0.057, +0.027] |
| strict | 30 | 0.833 | 0.820 | +0.013 [+0.000, +0.035] |

Null, and the deploy point estimate is negative. The threshold sweep from 0.1 to 0.9 keeps every difference inside 0.03 with
confidence intervals against zero at every point, so no choice of threshold rescues it. The flattest statement of the null is
the context line: on hit chains the top-3 is annotated 0.818 and on miss chains 0.812. Annotation status of the top-3 carries no
information at all about whether the pick was right.

**By the pre-registered kill criterion this phase does not support a label-coverage reading of the misses, and obstacle 4 is
closed as a reporting option rather than resolved.**

## Post hoc, labelled as such wherever it is used

The triple criterion saturated for a structural reason predicted in advance, not because the underlying question is
unanswerable, so the same question was asked of one pocket. This was computed after seeing the primary and is exploratory.

| arm | misses, top-1 annotated | random single pocket | difference |
|---|---|---|---|
| deploy | 0.688 | 0.465 | +0.222 [+0.113, +0.334] |
| strict | 0.700 | 0.471 | +0.229 [+0.116, +0.345] |

On a miss, the single pocket ECLIPSE ranks first is a PDB-annotated ligand-binding site 0.688 of the time against 0.465 for an
arbitrary pocket on the same chain. For comparison, on the chains it gets right the top-1 is annotated 0.714, and the true
CryptoBench site's own pocket 0.718. Those three numbers are the same number. When the shipped system misses, the pocket it
chooses carries the same independent binding evidence as the site it was supposed to find.

## What this licenses and what it does not

Licensed, with the 0.465 chance rate printed beside it every time, and only ever as a characterisation of the misses:
ECLIPSE's first choice on a missed chain is a real ligand-binding pocket rather than arbitrary surface, at a rate
indistinguishable from its first choice on a chain it gets right.

Not licensed, and not to appear in any form:

* any adjusted, effective or corrected strict top-3. The number is 0.693. This phase computes nothing that is added to it.
* any claim that the misses are cryptic sites CryptoBench omitted. BioLiP annotation includes preformed sites,
  crystallographic additives, buffer components and cryoprotectants. Annotated means something has been seen bound there, not
  that it is a cryptic drug site.
* Phase 326b's 76% against a 38% chance rate as evidence for label incompleteness. That measurement was residue level on a
  different chain set, and the pocket-level comparison with a matched baseline is 0.812 against 0.823. The effect does not
  survive being given the right baseline at the level the project reports, and the figure should be dropped from the write-up
  rather than restated.

## Correction to the obstacle itself

Obstacle 4 was stated as a reporting choice I could make safely. The measurement says the specific choice I offered does not
hold up, and a narrower one does. That is a better outcome than taking the offer at face value: a secondary criterion at top-3
would have been reported at 0.81 against an unstated 0.82 chance rate, which would have been a real error in the write-up.
