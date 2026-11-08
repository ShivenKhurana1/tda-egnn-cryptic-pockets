"""The final network (stack3): the LocalizingEGNN of the training notebooks restricted to the modules stack3 uses, with the same
parameter names so the released state dicts load strictly. One chain at a time, so the pocket-centre softmax needs no graph library."""
import torch
import torch.nn as nn


class EGCL(nn.Module):
    def __init__(s, h, ea=2, act=nn.SiLU, uc=True):
        super().__init__(); s.uc = uc
        s.e = nn.Sequential(nn.Linear(2 * h + 1 + ea, h), act(), nn.Linear(h, h), act())
        s.n = nn.Sequential(nn.Linear(2 * h, h), act(), nn.Linear(h, h))
        s.a = nn.Sequential(nn.Linear(h, 1), nn.Sigmoid())
        if uc:
            s.c = nn.Sequential(nn.Linear(h, h), act(), nn.Linear(h, 1, bias=False))
        s.norm = nn.LayerNorm(h)

    def forward(s, h, x, ei, ea):
        src, dst = ei; rel = x[src] - x[dst]; d2 = (rel ** 2).sum(-1, keepdim=True)
        m = s.e(torch.cat([h[src], h[dst], d2, ea], -1)); m = m * s.a(m)
        agg = torch.zeros_like(h).index_add_(0, dst, m)
        deg = torch.zeros(h.size(0), 1, device=h.device).index_add_(0, dst, torch.ones_like(d2)).clamp(min=1)
        h = s.norm(h + s.n(torch.cat([h, agg / deg], -1)))
        if s.uc:
            w = s.c(m) * rel / (d2.sqrt() + 1.0); x = x + torch.zeros_like(x).index_add_(0, dst, w) / deg
        return h, x


class Fus(nn.Module):
    def __init__(s, h, t):
        super().__init__(); s.p = nn.Linear(t, h); s.g = nn.Sequential(nn.Linear(h + t, h), nn.Sigmoid())

    def forward(s, h, t): return h + s.g(torch.cat([h, t], -1)) * s.p(t)


class LocalizingEGNN(nn.Module):
    def __init__(s, n_pre, td, h=128, L=4, dr=0.1, use_loc_head=True, plm_dim=1280, plm2_dim=1024, plm4_dim=1280):
        super().__init__(); s.n_pre = n_pre; s.use_loc_head = use_loc_head
        s.embed = nn.Sequential(nn.Linear(n_pre + td, h), nn.SiLU(), nn.Linear(h, h))
        s.ls = nn.ModuleList([EGCL(h, uc=(i < L - 1)) for i in range(L)])
        s.fs = nn.ModuleList([Fus(h, td) for _ in range(L)])
        s.head = nn.Sequential(nn.Linear(h, h // 2), nn.SiLU(), nn.Dropout(dr), nn.Linear(h // 2, 1))
        s.plm_proj = nn.Linear(plm_dim, h)
        s.plm2_proj = nn.Linear(plm2_dim, h)
        s.plm4_proj = nn.Linear(plm4_dim, h)
        if use_loc_head:
            s.loc_head = nn.Sequential(nn.Linear(h, h // 2), nn.SiLU(), nn.Linear(h // 2, 1))

    def forward(s, x, pos, edge_index, edge_attr, plm_emb, plm2_emb, plm4_emb):
        """Per-residue pocket logits and the predicted pocket centre (in the frame of pos)."""
        h = s.embed(x); t = x[:, s.n_pre:]
        h = h + s.plm_proj(plm_emb.float())
        h = h + s.plm2_proj(plm2_emb.float())
        h = h + s.plm4_proj(plm4_emb.float())
        for l, f in zip(s.ls, s.fs):
            h, pos = l(h, pos, edge_index, edge_attr); h = f(h, t)
        logits = s.head(h).squeeze(-1)
        centre = None
        if s.use_loc_head:
            attn = torch.softmax(s.loc_head(h).squeeze(-1), 0)
            centre = (attn.unsqueeze(-1) * pos).sum(0)
        return logits, centre


def load_seed(path, assets, device):
    a = assets["model"]
    m = LocalizingEGNN(assets["n_pre"], assets["side_dim"], h=a["h"], L=a["L"], dr=a["dr"], use_loc_head=a["use_loc_head"],
                       plm_dim=a["plm_dim"], plm2_dim=a["plm2_dim"], plm4_dim=a["plm4_dim"])
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return m.to(device).eval()
