"""Downloads: PDB entries (RCSB), the UniProt accession of a PDB chain, other X-ray structures of the same accession (RCSB search, the
Phase 321 query without its training-time release-date cutoff) and AlphaFold DB models (Phase 322)."""
import gzip
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

UA = {"User-Agent": "cryptic-pocket-tool (python-urllib)"}
MAX_CAND = 40      # candidate entries per accession, best resolution first


def get(url, tries=6, base=2.0, timeout=90):
    """GET with backoff; a gzip-compressed body (some AlphaFold DB files arrive that way) is decompressed. None on 404 or failure."""
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                b = r.read()
            return gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            ra = e.headers.get("Retry-After") if e.headers else None
            try:
                wait = max(float(ra), base * (i + 1)) if ra else base * (i + 1)
            except ValueError:
                wait = base * (i + 1)
            time.sleep(min(wait, 60))
        except Exception:
            time.sleep(base * (i + 1))
    return None


def post_json(url, body, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 204:
                return {"result_set": []}
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def fetch_entry(pdb_id, cache):
    """mmCIF (preferred) or PDB file of an RCSB entry, stored gzipped in cache/pdb."""
    pid = pdb_id.lower()
    d = Path(cache) / "pdb"
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("cif", "pdb"):
        p = d / f"{pid}.{ext}.gz"
        if p.exists() and p.stat().st_size > 500:
            return p
    for ext in ("cif", "pdb"):
        b = get(f"https://files.rcsb.org/download/{pid}.{ext}")
        if b and len(b) > 500:
            p = d / f"{pid}.{ext}.gz"
            p.write_bytes(gzip.compress(b))
            return p
    return None


def uniprot_of(pdb_id, chain):
    """UniProt accession of the polymer entity that holds the given author chain (RCSB GraphQL), or None."""
    q = ("query($id:String!){entry(entry_id:$id){polymer_entities{rcsb_polymer_entity_container_identifiers"
         "{auth_asym_ids uniprot_ids}}}}")
    r = post_json("https://data.rcsb.org/graphql", {"query": q, "variables": {"id": pdb_id.upper()}})
    try:
        for e in r["data"]["entry"]["polymer_entities"]:
            ids = e["rcsb_polymer_entity_container_identifiers"]
            if chain in (ids.get("auth_asym_ids") or []) and ids.get("uniprot_ids"):
                return ids["uniprot_ids"][0]
    except (TypeError, KeyError):
        pass
    return None


def xray_entries(acc, max_cand=MAX_CAND):
    """(pdb_id, author chain, resolution) for X-ray entries of the accession at <= 3.0 A, best resolution first, one chain per
    entry (the entity's first author chain), as in Phase 321."""
    nodes = [
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession", "operator": "exact_match", "value": acc}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name", "operator": "exact_match", "value": "UniProt"}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 3.0}}]
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": nodes}, "return_type": "polymer_entity",
         "request_options": {"paginate": {"start": 0, "rows": max_cand},
                             "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}],
                             "results_content_type": ["experimental"]}}
    r = post_json("https://search.rcsb.org/rcsbsearch/v2/query", q)
    ents = [h["identifier"] for h in (r or {}).get("result_set", [])]
    if not ents:
        return []
    Q = ("query($ids:[String!]!){polymer_entities(entity_ids:$ids){rcsb_id rcsb_polymer_entity_container_identifiers{auth_asym_ids} "
         "entry{rcsb_entry_info{resolution_combined}}}}")
    chains = {}
    r = post_json("https://data.rcsb.org/graphql", {"query": Q, "variables": {"ids": ents}})
    for e in ((r or {}).get("data") or {}).get("polymer_entities") or []:
        if e and e["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"]:
            res = e["entry"]["rcsb_entry_info"]["resolution_combined"]
            chains[e["rcsb_id"]] = (e["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"][0], float(res[0]) if res else 9.9)
    out, seen = [], set()
    for e in ents:
        ep = e.split("_")[0].lower()
        if ep in seen or e not in chains:
            continue
        seen.add(ep)
        out.append((ep, chains[e][0], chains[e][1]))
    return out


def alphafold_models(acc, cache):
    """Every AlphaFold DB model listed for the accession (isoforms and fragments included), downloaded to cache/afdb."""
    b = get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}")
    if b is None:
        return []
    try:
        L = json.loads(b)
    except Exception:
        return []
    d = Path(cache) / "afdb"
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for x in L:
        if not (x.get("pdbUrl") and x.get("entryId")):
            continue
        p = d / (x["entryId"] + ".pdb.gz")
        if not (p.exists() and p.stat().st_size > 500):
            body = get(x["pdbUrl"])
            if body is None or len(body) < 500 or not (body.startswith(b"HEADER") or b"\nATOM" in body[:4000]):
                continue
            p.write_bytes(gzip.compress(body))
        out.append(dict(entry=x["entryId"], path=p, plddt=float(x.get("globalMetricValue") or 0)))
    return out
