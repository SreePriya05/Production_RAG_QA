"""Structure-aware ingestion and role-scoped retrieval."""

import json
import re
import uuid
from pathlib import Path
from time import perf_counter

import chromadb
import pymupdf
from docx import Document
from docx.table import Table
from markdown_it import MarkdownIt
from rank_bm25 import BM25Okapi

from generate_dataset import ROLES

ROOT = Path("data/documents")
META = Path("data/metadata.json")


def blocks(path):
    """Yield heading level (0 for body), content and optional page."""
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as pdf:
            for page in pdf:
                tables = page.find_tables().tables
                items = [(t.bbox[1], 0, t.to_markdown()) for t in tables]
                for b in page.get_text("dict")["blocks"]:
                    if "lines" not in b or any(
                        pymupdf.Rect(b["bbox"]).intersects(t.bbox) for t in tables
                    ):
                        continue
                    spans = [s for line in b["lines"] for s in line["spans"]]
                    size = max(s["size"] for s in spans)
                    items.append(
                        (
                            b["bbox"][1],
                            1 if size >= 18 else 2 if size >= 14 else 0,
                            " ".join(s["text"] for s in spans),
                        )
                    )
                for _, level, body in sorted(items):
                    yield level, body, page.number + 1
    elif path.suffix.lower() == ".docx":
        for part in Document(path).iter_inner_content():
            if isinstance(part, Table):
                yield (
                    0,
                    "\n".join(
                        " | ".join(c.text for c in row.cells) for row in part.rows
                    ),
                    None,
                )
            else:
                match = re.match(r"Heading (\d+)", part.style.name)
                yield int(match[1]) if match else 0, part.text, None
    else:
        raw = path.read_text(encoding="utf-8-sig")
        lines = raw.splitlines()
        for token in MarkdownIt().enable("table").parse(raw):
            if token.level or not token.map:
                continue
            body = "\n".join(lines[slice(*token.map)])
            level = int(token.tag[1:]) if token.type == "heading_open" else 0
            if level:
                body = re.sub(r"^#+\s*", "", body.splitlines()[0])
            elif path.suffix == ".txt" and body.isupper():
                level = 2
            yield level, body, None


def sections(path, title, fixed=False):
    parts = list(blocks(path))
    if fixed:
        raw = "\n".join(t for _, t, _ in parts)
        for i in range(0, len(raw), 120):
            yield title, raw[i : i + 120], None
        return
    heads, body, page = {}, [], None
    for level, t, p in parts + [(1, "", None)]:
        if level or (body and (p != page or len(t) + sum(map(len, body)) > 900)):
            if body:
                yield " > ".join(heads.values()) or title, "\n".join(body), page
                body = []
        if level:
            heads = {k: v for k, v in heads.items() if k < level}
            heads[level] = t
        elif t.strip():
            page = p
            if len(t) > 900 and "|" not in t:
                import textwrap

                for paragraph in textwrap.wrap(t, 900):
                    yield " > ".join(heads.values()) or title, paragraph, p
            else:
                body.append(t.strip())


def permissions(meta):
    roles = meta.get("allowed_roles")
    if not isinstance(roles, list) or not all(r in ROLES for r in roles):
        return []
    return sorted(set(roles))


def chunks(root=ROOT, manifest=META, fixed=False):
    metadata = json.loads(manifest.read_text(encoding="utf8"))
    seen = set()
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".pdf", ".docx", ".txt", ".md"}:
            continue
        m = metadata.get(path.name, {})
        if not permissions(m):
            continue  # Quarantine undeclared and malformed ACLs.
        if m["doc_id"] in seen:
            raise ValueError("Duplicate document ID")
        seen.add(m["doc_id"])
        for i, (heading, body, page) in enumerate(sections(path, m["title"], fixed)):
            yield {
                **m,
                "allowed_roles": permissions(m),
                "heading_path": heading,
                "page": page or 0,
                "source_file": path.name,
                "chunk_id": f"{m['doc_id']}:{i}",
                "text": body,
            }


def tokens(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def ingest(folder="storage", fixed=False, root=ROOT, manifest=META):
    base = Path(folder)
    base.mkdir(parents=True, exist_ok=True)
    rows = list(chunks(root, manifest, fixed))
    client = chromadb.PersistentClient(path=str(base))
    name = "docs_" + uuid.uuid4().hex
    collection = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    metadata = []
    for row in rows:
        m = {k: v for k, v in row.items() if k != "text"}
        m.update({"acl_" + role: True for role in row["allowed_roles"]})
        m["allowed_roles"] = json.dumps(row["allowed_roles"])
        metadata.append(m)
    if rows:
        collection.add(
            ids=[r["chunk_id"] for r in rows],
            metadatas=metadata,
            documents=[r["heading_path"] + "\n" + r["text"] for r in rows],
        )
    # Publish both indexes as one version after successful embedding.
    tmp = base / (name + ".tmp")
    tmp.write_text(json.dumps(dict(name=name, rows=rows)), encoding="utf8")
    tmp.replace(base / "index.json")
    print(f"Published {len(rows)} chunks")


class Index:
    def __init__(self, folder="storage"):
        base = Path(folder)
        snapshot = json.loads((base / "index.json").read_text(encoding="utf8"))
        self.client = chromadb.PersistentClient(path=str(base))
        self.collection = self.client.get_collection(snapshot["name"])
        self.rows = snapshot["rows"]
        self.views = {}

    def view(self, role):
        if role not in self.views:
            rows = {r["chunk_id"]: r for r in self.rows if role in permissions(r)}
            corpus = [
                tokens(r["heading_path"] + " " + r["text"]) for r in rows.values()
            ]
            self.views[role] = rows, BM25Okapi(corpus) if rows else None
        return self.views[role]

    def search(self, q, role, mode="hybrid", k=5, timing=None):
        timing = {} if timing is None else timing
        start = perf_counter()
        rows, bm = self.view(role)
        if not rows or not q.strip():
            return []
        keywords = dict(zip(rows, map(float, bm.get_scores(tokens(q)))))
        middle = perf_counter()
        timing["keyword_ms"] = (middle - start) * 1000
        result = self.collection.query(
            query_texts=[q],
            where={"acl_" + role: True},
            n_results=len(rows),
            include=["distances"],
        )
        semantic = {
            i: 1 - float(d) for i, d in zip(result["ids"][0], result["distances"][0])
        }
        if not semantic.keys() <= rows.keys():
            raise PermissionError("Index permissions disagree")
        end = perf_counter()
        timing["semantic_ms"] = (end - middle) * 1000
        lists = {
            "semantic": semantic,
            "keyword": {i: v for i, v in keywords.items() if v > 0},
        }
        fusion = {}
        for method, scores in lists.items():
            if mode not in ("hybrid", method):
                continue
            for rank, i in enumerate(sorted(scores, key=scores.get, reverse=True), 1):
                fusion[i] = fusion.get(i, 0) + 1 / (60 + rank)
        hits = [
            dict(
                rows[i], semantic=semantic.get(i, 0), keyword=keywords[i], rrf=fusion[i]
            )
            for i in sorted(fusion, key=fusion.get, reverse=True)[:k]
        ]
        timing["ranking_ms"] = (perf_counter() - end) * 1000
        return hits


if __name__ == "__main__":
    ingest()
