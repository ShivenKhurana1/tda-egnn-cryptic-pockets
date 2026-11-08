"""Sequence inputs, computed as in training: ESM2-3B (fp16, Phase 48), and the three frozen branches ESM2-650M, ProtT5-XL and SaProt
(Phase 296/298; SaProt reads amino acid plus Foldseek 3Di tokens of the input chain). Each language model is loaded, used once and
freed, so a 16 GB GPU is enough. On CPU the models run in fp32, which differs from training only at fp16 rounding level."""
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import torch

CHUNK = 1000


def _free(*models):
    for m in models:
        del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _chunks(n):
    k = -(-n // CHUNK)
    size = -(-n // k)
    return [(i, min(i + size, n)) for i in range(0, n, size)]


@torch.no_grad()
def esm3b(seq, name, device):
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModel.from_pretrained(name)
    m = (m.half() if device.type == "cuda" else m.float()).to(device).eval()
    enc = tok([seq], return_tensors="pt", padding=True, truncation=True, max_length=1502)
    out = m(**{k: v.to(device) for k, v in enc.items()}).last_hidden_state[0, 1:1 + len(seq), :].float().cpu()
    _free(m)
    assert out.shape[0] == len(seq)
    return out


@torch.no_grad()
def esm650(seq, name, device):
    from transformers import AutoTokenizer, EsmModel
    tok = AutoTokenizer.from_pretrained(name)
    m = EsmModel.from_pretrained(name, add_pooling_layer=False).to(device).eval()
    outs = []
    for a, b in _chunks(len(seq)):
        ids = tok(seq[a:b], return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            outs.append(m(**ids).last_hidden_state[0, 1:-1].float())
    _free(m)
    return torch.cat(outs).half().cpu()


@torch.no_grad()
def prott5(seq, name, device):
    from transformers import T5EncoderModel, T5Tokenizer
    tok = T5Tokenizer.from_pretrained(name, do_lower_case=False)
    m = T5EncoderModel.from_pretrained(name, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device).eval()
    outs = []
    for a, b in _chunks(len(seq)):
        part = seq[a:b]
        ids = tok(" ".join(part), return_tensors="pt").to(device)
        assert ids["input_ids"].shape[1] == len(part) + 1
        outs.append(m(**ids).last_hidden_state[0, :len(part)].float())
    _free(m)
    return torch.cat(outs).half().cpu()


@torch.no_grad()
def saprot(sa_seq, name, device):
    from transformers import AutoTokenizer, EsmModel
    tok = AutoTokenizer.from_pretrained(name)
    m = EsmModel.from_pretrained(name, add_pooling_layer=False).to(device).eval()
    outs = []
    for a, b in _chunks(len(sa_seq) // 2):
        part = sa_seq[2 * a:2 * b]
        ids = tok(part, return_tensors="pt").to(device)
        assert ids["input_ids"].shape[1] == len(part) // 2 + 2 and tok.unk_token_id not in ids["input_ids"][0].tolist()
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            outs.append(m(**ids).last_hidden_state[0, 1:-1].float())
    _free(m)
    return torch.cat(outs).half().cpu()


# ---------------- Foldseek 3Di tokens ----------------
FOLDSEEK_URLS = {"linux": ["https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz", "https://mmseqs.com/foldseek/foldseek-linux-sse2.tar.gz"],
                 "darwin": ["https://mmseqs.com/foldseek/foldseek-osx-universal.tar.gz"]}


def find_foldseek(explicit=None, cache=None):
    """An explicit path, foldseek on PATH, a copy in the cache, or the official static build downloaded into the cache."""
    def works(p):
        try:
            return subprocess.run([str(p), "version"], capture_output=True).returncode == 0
        except OSError:
            return False
    for p in (explicit, shutil.which("foldseek"), Path(cache) / "foldseek" / "bin" / "foldseek" if cache else None):
        if p and works(p):
            return str(p)
    if not cache:
        return None
    for url in FOLDSEEK_URLS.get(platform.system().lower(), []):
        tgz = Path(cache) / "foldseek.tar.gz"
        try:
            urllib.request.urlretrieve(url, tgz)
            with tarfile.open(tgz) as t:
                t.extractall(Path(cache))
        except Exception:
            continue
        p = Path(cache) / "foldseek" / "bin" / "foldseek"
        if works(p):
            return str(p)
    return None


def three_di(structure_path, cid, seq, foldseek):
    """Lower-case 3Di token per residue of the parsed chain, '#' where Foldseek gives none (as in training)."""
    from Bio.PDB import PDBIO, Select
    from Bio import Align
    from .structure import AA1, load_structure
    tdi = ["#"] * len(seq)
    if not foldseek:
        return tdi
    st = load_structure(structure_path)
    m0 = next(st.get_models())
    keep = {id(r) for r in m0[cid] if r.get_resname().strip().upper() in AA1 and "CA" in r}

    class Sel(Select):
        def accept_model(self, mo): return mo is m0
        def accept_chain(self, ch): return ch.id == cid
        def accept_residue(self, r): return id(r) in keep

    with tempfile.TemporaryDirectory() as td:
        fin = Path(td) / "in"
        fin.mkdir()
        try:
            io = PDBIO()
            io.set_structure(st)
            io.save(str(fin / "q.pdb"), Sel())
        except Exception:
            return tdi
        subprocess.run([foldseek, "structureto3didescriptor", "-v", "0", "--threads", str(min(4, os.cpu_count() or 1)),
                        "--chain-name-mode", "1", str(fin), str(Path(td) / "out.tsv")], check=True)
        rows = [l.rstrip("\n").split("\t") for l in open(Path(td) / "out.tsv") if l.strip()]
    if not rows:
        return tdi
    aa, t3 = rows[0][1], rows[0][2]
    if aa == seq:
        return list(t3.lower())
    al = Align.PairwiseAligner()
    al.mode = "global"; al.match_score = 2; al.mismatch_score = -1; al.open_gap_score = -6; al.extend_gap_score = -1
    a = al.align(seq, aa)[0]
    for (s0, s1), (q0, q1) in zip(*a.aligned):
        for i_, j_ in zip(range(s0, s1), range(q0, q1)):
            if seq[i_] == aa[j_]:
                tdi[i_] = t3[j_].lower()
    return tdi
