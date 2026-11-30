"""Entity resolution: merge candidates that are the same person/business, never ones that merely share a name.

Merge signals (any one is enough):
  1. identical canonical profile URL
  2. one profile links to the other (published on a hub website or YouTube "About")
  3. shared published email / phone / WhatsApp
  4. same handle (>=5 chars) on different platforms AND compatible names
  5. identical full name (>=2 tokens) AND similar handles AND both mention the target location

Hard guard: a merged cluster may never contain two *different* profile URLs on the same social
platform (two LinkedIn profiles = two people), so similar-name collisions cannot snowball.
"""
from __future__ import annotations

from difflib import SequenceMatcher

from app.schemas import Candidate
from app.utils.normalizers import norm_handle, norm_name

CONTACT_PLATFORMS = {"Email", "Phone", "WhatsApp"}


def name_similarity(a: str, b: str) -> float:
    a, b = norm_name(a), norm_name(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ta, tb = set(a.split()), set(b.split())
    jacc = len(ta & tb) / len(ta | tb)
    return max(jacc, SequenceMatcher(None, a, b).ratio())


class _UF:
    def __init__(self, items: list[Candidate]) -> None:
        self.parent = list(range(len(items)))
        self.items = items
        self.urls = [{(c.platform, c.url)} if c.platform not in CONTACT_PLATFORMS else set() for c in items]

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> bool:
        ri, rj = self.find(i), self.find(j)
        if ri == rj:
            return True
        a, b = self.urls[ri], self.urls[rj]
        plats_a = {}
        for pl, u in a:
            plats_a.setdefault(pl, set()).add(u)
        for pl, u in b:
            if pl in plats_a and u not in plats_a[pl]:
                return False  # would put two different profiles of one platform together
        self.parent[rj] = ri
        self.urls[ri] = a | b
        return True


def consolidate(cands: list[Candidate]) -> list[list[Candidate]]:
    uf = _UF(cands)
    n = len(cands)
    by_key: dict[tuple, list[int]] = {}
    for i, c in enumerate(cands):
        by_key.setdefault(("url", c.url), []).append(i)
        for u in c.linked_profiles:
            by_key.setdefault(("url", u), []).append(i)
        for e in c.emails:
            by_key.setdefault(("email", e), []).append(i)
        for p in c.phones:
            by_key.setdefault(("phone", p), []).append(i)
        for w in c.whatsapp:
            by_key.setdefault(("wa", w), []).append(i)

    # signals 1-3
    for idxs in by_key.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # signals 4-5 (pairwise, small n)
    for i in range(n):
        a = cands[i]
        ha = norm_handle(a.handle)
        for j in range(i + 1, n):
            b = cands[j]
            if a.platform == b.platform:
                continue
            hb = norm_handle(b.handle)
            sim = name_similarity(a.name, b.name)
            if ha and ha == hb and len(ha) >= 5 and sim >= 0.6:
                uf.union(i, j)
            elif (sim == 1.0 and len(norm_name(a.name).split()) >= 2 and ha and hb
                  and SequenceMatcher(None, ha, hb).ratio() >= 0.75 and a.matched_location and b.matched_location):
                uf.union(i, j)

    clusters: dict[int, list[Candidate]] = {}
    for i, c in enumerate(cands):
        clusters.setdefault(uf.find(i), []).append(c)
    return list(clusters.values())
