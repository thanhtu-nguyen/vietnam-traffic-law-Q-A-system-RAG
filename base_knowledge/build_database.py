"""
build_database_v2.py  —  RAG Knowledge Base cho Luật Giao thông VN
=================================================================
Cải tiến so với v1:
  1. Legal-aware chunking: giữ nguyên cấu trúc Điều > Khoản > Điểm
  2. Metadata phong phú: vehicle_type, fine_range, penalty_type
  3. Sentence-window context: mỗi chunk nhỏ vẫn biết "bức tranh lớn"
  4. Dedup: loại bỏ chunk trùng lặp trước khi insert
  5. Logging rõ ràng để debug dễ hơn
  6. Tối ưu tốc độ detect metadata để tránh treo khi văn bản quá dài
"""

from __future__ import annotations

import argparse
import hashlib
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
import docx
import fitz
from chromadb.utils import embedding_functions

# ============================================================
# CONFIG
# ============================================================
DEFAULT_COLLECTION_NAME = "traffic_laws"
DEFAULT_DB_DIR = "traffic_law_db"
DEFAULT_EMBEDDING_MODEL = "bkai-foundation-models/vietnamese-bi-encoder"

SOURCE_PRIORITY = {
    "NĐ 168/2024/NĐ-CP": 100,
    "Luật Trật tự ATGT 2024": 90,
    "Luật Đường bộ 2024": 85,
    "NĐ 123/2021/NĐ-CP sửa đổi NĐ 100": 75,
    "NĐ 100/2019/NĐ-CP": 60,
    "QCVN 41:2019/BGTVT": 50,
}

# Từ khóa nhận diện loại phương tiện
VEHICLE_PATTERNS = {
    "o_to": re.compile(
        r"(xe ô tô|ô tô|xe tải|xe khách|xe con|xe đầu kéo|rơ moóc|sơ mi rơ moóc|xe buýt|xe máy chuyên dùng|xe chở người bốn bánh|xe chở hàng bốn bánh)",
        re.IGNORECASE,
    ),
    "xe_may": re.compile(
        r"(xe mô tô|xe máy|xe gắn máy|mô tô|xe đạp máy|xe tương tự xe mô tô|xe tương tự xe gắn máy)",
        re.IGNORECASE,
    ),
    "xe_dap": re.compile(r"(xe đạp|xe thô sơ|xích lô|xe đẩy)", re.IGNORECASE),
    "nguoi_di_bo": re.compile(r"(người đi bộ|đi bộ)", re.IGNORECASE),
}

# Regex trích mức phạt tiền
FINE_PATTERN = re.compile(
    r"phạt tiền từ\s+([\d\.]+)\s*(?:đồng)?\s*đến\s+([\d\.]+)\s*(?:đồng)?",
    re.IGNORECASE,
)

# Regex trừ điểm GPLX
POINT_PATTERN = re.compile(r"trừ\s+(\d+)\s+điểm\s+giấy phép lái xe", re.IGNORECASE)

# Regex tước bằng lái
REVOKE_PATTERN = re.compile(
    r"tước quyền sử dụng giấy phép lái xe từ\s+(\d+)\s*(?:tháng)?",
    re.IGNORECASE,
)


# ============================================================
# 1. EXTRACT
# ============================================================
def extract_text_from_pdf(path: Path) -> str:
    with fitz.open(path) as pdf:
        return "\n".join(page.get_text("text") for page in pdf)


def extract_text_from_docx(path: Path) -> str:
    document = docx.Document(path)
    parts: List[str] = []

    for para in document.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n".join(parts)


def extract_text(path: Path) -> str:
    try:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return extract_text_from_pdf(path)
        if suffix == ".docx":
            return extract_text_from_docx(path)
        raise ValueError(f"Không hỗ trợ: {path.name}")
    except Exception as e:
        print(f"❌ Lỗi đọc {path.name}: {e}")
        return ""


def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ============================================================
# 2. LEGAL-AWARE PARSING
# ============================================================
ARTICLE_SPLIT_PATTERN = re.compile(
    r"(?m)(?=^Điều\s+\d+[a-zA-Z]?(?:\.\d+)?(?:\s*[\.\:]?)?(?:\s|$))"
)

CLAUSE_SPLIT_PATTERN = re.compile(
    r"(?m)^(?P<num>\d+)\.\s+"
)

POINT_SPLIT_PATTERN = re.compile(
    r"(?m)^(?P<pt>[a-zA-ZđĐ])\)\s+"
)


def split_by_article(text: str) -> List[Tuple[str, str]]:
    """
    Tách theo Điều.
    Trả về list (article_id, article_text).
    """
    parts = ARTICLE_SPLIT_PATTERN.split(text)
    articles: List[Tuple[str, str]] = []

    for part in parts:
        content = part.strip()
        if not content:
            continue

        # Lấy dòng đầu làm header Điều
        first_line = content.split("\n", 1)[0].strip()
        match = re.match(r"^Điều\s+(\d+[a-zA-Z]?(?:\.\d+)?)", first_line, re.IGNORECASE)
        if match:
            article_id = f"Điều {match.group(1)}"
        else:
            article_id = "Phần đầu"

        articles.append((article_id, content))

    return articles


def split_by_clause(article_text: str) -> List[Tuple[str, str]]:
    """
    Trong một Điều, tách theo Khoản.
    Trả về list (clause_id, clause_text).
    """
    lines = article_text.split("\n")
    article_header = lines[0].strip() if lines else ""

    matches = list(CLAUSE_SPLIT_PATTERN.finditer(article_text))
    if len(matches) <= 0:
        return [("", article_text)]

    clauses: List[Tuple[str, str]] = []

    # Phần trước khoản đầu tiên
    first_start = matches[0].start()
    prefix = article_text[:first_start].strip()
    if prefix:
        # Nếu phần đầu có nội dung quan trọng, giữ làm một chunk riêng
        clauses.append(("", prefix))

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(article_text)
        clause_num = m.group("num")
        clause_id = f"Khoản {clause_num}"
        clause_body = article_text[start:end].strip()

        # Gắn header Điều vào đầu mỗi khoản để giữ context
        full_text = clause_body
        if article_header and not full_text.startswith(article_header):
            full_text = f"{article_header}\n{full_text}"

        clauses.append((clause_id, full_text))

    return clauses if clauses else [("", article_text)]


def split_by_point(text: str, clause_id: str) -> List[Tuple[str, str]]:
    """
    Tách theo điểm a), b), c)...
    Trả về list (point_id, point_text).
    """
    matches = list(POINT_SPLIT_PATTERN.finditer(text))
    if len(matches) <= 0:
        return [(clause_id, text)]

    chunks: List[Tuple[str, str]] = []

    # Phần trước điểm đầu tiên
    first_start = matches[0].start()
    prefix = text[:first_start].strip()
    if prefix:
        chunks.append((clause_id, prefix))

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pt = m.group("pt")
        point_id = f"{clause_id} - Điểm {pt}"
        point_text = text[start:end].strip()
        chunks.append((point_id, point_text))

    return chunks if chunks else [(clause_id, text)]


# ============================================================
# 3. METADATA EXTRACTION
# ============================================================
def _sample_text(text: str, limit: int = 6000) -> str:
    return text[:limit]


def detect_vehicle_types(text: str) -> List[str]:
    sample = _sample_text(text)
    found = [vtype for vtype, pat in VEHICLE_PATTERNS.items() if pat.search(sample)]
    return found if found else ["chung"]


def extract_fine_range(text: str) -> Tuple[int, int]:
    """Trả về (min_fine, max_fine) theo đơn vị đồng. 0 nếu không tìm thấy."""
    sample = _sample_text(text)
    matches = FINE_PATTERN.findall(sample)
    if not matches:
        return (0, 0)

    mins = [int(m[0].replace(".", "")) for m in matches]
    maxs = [int(m[1].replace(".", "")) for m in matches]
    return (max(mins), max(maxs))


def extract_points_deducted(text: str) -> int:
    sample = _sample_text(text)
    matches = POINT_PATTERN.findall(sample)
    if not matches:
        return 0
    return max(int(m) for m in matches)


def extract_revoke_months(text: str) -> int:
    sample = _sample_text(text)
    matches = REVOKE_PATTERN.findall(sample)
    if not matches:
        return 0
    return max(int(m) for m in matches)


def classify_content_type(text: str) -> str:
    sample = _sample_text(text).casefold()

    if any(k in sample for k in ["phạt tiền", "tịch thu", "tước quyền"]):
        return "xu_phat"
    if any(k in sample for k in ["biển báo", "vạch kẻ", "đèn tín hiệu"]):
        return "bieu_bao"
    if any(k in sample for k in ["giấy phép lái", "đăng kiểm", "đăng ký xe"]):
        return "dieu_kien_luu_hanh"
    if any(k in sample for k in ["đường cao tốc", "đường bộ", "cầu", "hầm"]):
        return "co_so_ha_tang"
    return "quy_tac_giao_thong"


def content_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.strip())
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()[:12]


# ============================================================
# 4. CHUNKING ENGINE  (Legal-aware)
# ============================================================
def legal_chunk(
    article_text: str,
    article_id: str,
    source: str,
    law_id: str,
    status: str = "current",
    max_chars: int = 800,
) -> List[Dict]:
    """
    Chiến lược chunking:
      - Nếu Điều <= max_chars → 1 chunk
      - Nếu lớn hơn → tách theo Khoản
      - Nếu Khoản vẫn quá lớn → tách theo Điểm
      - Nếu vẫn quá dài → sliding window
    """
    chunks: List[Dict] = []

    def make_meta(content: str, location: str = "") -> Dict:
        vehicles = detect_vehicle_types(content)
        fine_min, fine_max = extract_fine_range(content)
        points = extract_points_deducted(content)
        revoke = extract_revoke_months(content)
        ctype = classify_content_type(content)

        return {
            "content": content,
            "metadata": {
                "source": source,
                "law_id": law_id,
                "article": article_id,
                "clause": location,
                "status": status,
                "priority": SOURCE_PRIORITY.get(source, 0),
                "vehicle_types": ",".join(vehicles),
                "fine_min": fine_min,
                "fine_max": fine_max,
                "points_deducted": points,
                "revoke_months": revoke,
                "content_type": ctype,
                "char_count": len(content),
                "chunk_hash": content_hash(content),
            },
        }

    # Nếu nhỏ → 1 chunk
    if len(article_text) <= max_chars:
        return [make_meta(article_text)]

    # Tách theo khoản
    clauses = split_by_clause(article_text)

    # Nếu không tách được khoản
    if len(clauses) <= 1:
        chunks.extend(_sliding_window(article_text, article_id, make_meta, max_chars))
        return chunks

    for clause_id, clause_text in clauses:
        clause_text = clause_text.strip()
        if not clause_text:
            continue

        if len(clause_text) <= max_chars:
            chunks.append(make_meta(clause_text, clause_id))
        else:
            # Tách theo điểm
            point_chunks = split_by_point(clause_text, clause_id)
            if len(point_chunks) <= 1:
                chunks.extend(_sliding_window(clause_text, clause_id, make_meta, max_chars))
            else:
                for point_id, point_text in point_chunks:
                    if len(point_text) <= max_chars:
                        chunks.append(make_meta(point_text, point_id))
                    else:
                        chunks.extend(_sliding_window(point_text, point_id, make_meta, max_chars))

    return chunks


def _sliding_window(
    text: str,
    location: str,
    make_meta,
    max_chars: int,
    overlap: int = 200,
) -> List[Dict]:
    """
    Sliding window có overlap khi không tách được.
    """
    chunks: List[Dict] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + max_chars, n)

        # Tìm điểm cắt tự nhiên gần cuối đoạn
        if end < n:
            cut = text.rfind("\n", start + max_chars // 2, end)
            if cut > start:
                end = cut

        chunk_text = text[start:end].strip()
        if len(chunk_text) >= 50:
            chunks.append(make_meta(chunk_text, location))

        if end >= n:
            break

        start = max(end - overlap, start + 1)

    return chunks


# ============================================================
# 5. BUILD ALL CHUNKS
# ============================================================
def require_file(base_dir: Path, filename: str) -> Optional[Path]:
    path = base_dir / filename
    if not path.exists():
        print(f"  ⚠️  Không tìm thấy: {filename}")
        return None
    return path


def add_doc_chunks(
    all_chunks: List[Dict],
    text: str,
    source: str,
    law_id: str,
    max_chars: int = 800,
    status: str = "current",
) -> int:
    """Xử lý 1 văn bản pháp luật, tách Điều rồi chunk."""
    articles = split_by_article(text)
    if not articles:
        print(f"  ⚠️  Không tách được Điều cho {source}. Dùng toàn văn.")
        articles = [("Phần đầu", text)]

    before = len(all_chunks)
    total = len(articles)

    for idx, (article_id, article_text) in enumerate(articles, 1):
        print(f"  ➜ {source}: đang xử lý {idx}/{total} | {article_id[:60]}", end="\r")
        chunks = legal_chunk(article_text, article_id, source, law_id, status, max_chars)
        all_chunks.extend(chunks)

    print()  # xuống dòng sau progress
    added = len(all_chunks) - before
    print(f"  ✅ {source}: {len(articles)} điều → {added} chunks")
    return added


def build_chunks(base_dir: Path, max_chars: int = 800) -> List[Dict]:
    all_chunks: List[Dict] = []

    # ---- NĐ 168/2024 (ưu tiên nhất) ----
    nd168_candidates = [
        "168_2024_ND-CP.docx",
        "168_2024_ND-CP.pdf",
        "168-2024-nd-cp.pdf",
        "168-2024-nd-cp.docx",
        "ND168_2024.pdf",
        "ND168_2024.docx",
        "nd168.pdf",
        "nd168.docx",
    ]
    nd168_file = next((base_dir / f for f in nd168_candidates if (base_dir / f).exists()), None)
    if nd168_file:
        print(f"\n📄 NĐ 168/2024 ({nd168_file.name})")
        text = clean_text(extract_text(nd168_file))
        add_doc_chunks(all_chunks, text, "NĐ 168/2024/NĐ-CP", "168/2024/NĐ-CP", max_chars)
    else:
        print("\n⚠️  THIẾU NĐ 168/2024 — đây là văn bản quan trọng nhất!")

    # ---- NĐ 100/2019 ----
    nd100_file = require_file(base_dir, "100_2019_ND-CP_426369.docx")
    if nd100_file:
        print(f"\n📄 NĐ 100/2019")
        text = clean_text(extract_text(nd100_file))
        add_doc_chunks(
            all_chunks,
            text,
            "NĐ 100/2019/NĐ-CP",
            "100/2019/NĐ-CP",
            max_chars,
            status="base_may_be_amended",
        )

    # ---- NĐ 123/2021 ----
    nd123_file = require_file(base_dir, "123_2021_ND-CP_477975.docx")
    if nd123_file:
        print(f"\n📄 NĐ 123/2021")
        text = clean_text(extract_text(nd123_file))
        add_doc_chunks(
            all_chunks,
            text,
            "NĐ 123/2021/NĐ-CP sửa đổi NĐ 100",
            "123/2021/NĐ-CP",
            max_chars,
            status="amendment",
        )

    # ---- Luật 36/2024 (quy tắc ATGT) ----
    luat36_files = ["36-2024-qh15.pdf", "36-2024-qh15_tiep.pdf"]
    luat36_texts = []
    for fname in luat36_files:
        p = require_file(base_dir, fname)
        if p:
            luat36_texts.append(extract_text(p))

    if luat36_texts:
        print(f"\n📄 Luật Trật tự ATGT 2024")
        text = clean_text("\n".join(luat36_texts))
        add_doc_chunks(all_chunks, text, "Luật Trật tự ATGT 2024", "36/2024/QH15", max_chars)

    # ---- Luật 35/2024 (đường bộ) ----
    luat35_file = require_file(base_dir, "35-2024-qh15.pdf")
    if luat35_file:
        print(f"\n📄 Luật Đường bộ 2024")
        text = clean_text(extract_text(luat35_file))
        add_doc_chunks(all_chunks, text, "Luật Đường bộ 2024", "35/2024/QH15", max_chars)

    return all_chunks


# ============================================================
# 6. DEDUPLICATION
# ============================================================
def deduplicate(chunks: List[Dict]) -> List[Dict]:
    seen = set()
    unique = []

    for chunk in chunks:
        h = chunk["metadata"]["chunk_hash"]
        if h not in seen:
            seen.add(h)
            unique.append(chunk)

    removed = len(chunks) - len(unique)
    if removed > 0:
        print(f"\n🧹 Dedup: loại bỏ {removed} chunks trùng lặp")

    return unique


# ============================================================
# 7. CHROMADB
# ============================================================
def create_collection(db_dir: Path, collection_name: str, embedding_model: str):
    db_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(db_dir))
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        print(f"\n🗑️  Xóa collection cũ: {collection_name}")
        client.delete_collection(collection_name)

    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=embedding_model
    )

    return client.create_collection(
        name=collection_name,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"},
    )


def insert_chunks(collection, chunks: List[Dict], batch_size: int = 128) -> None:
    ids = [str(uuid.uuid4()) for _ in chunks]
    docs = [c["content"] for c in chunks]

    metas = []
    for c in chunks:
        m = dict(c["metadata"])
        # ChromaDB metadata chỉ nhận str/int/float/bool
        for k, v in list(m.items()):
            if isinstance(v, list):
                m[k] = ",".join(str(x) for x in v)
            elif v is None:
                m[k] = ""
        metas.append(m)

    for i in range(0, len(docs), batch_size):
        collection.add(
            ids=ids[i: i + batch_size],
            documents=docs[i: i + batch_size],
            metadatas=metas[i: i + batch_size],
        )
        print(f"  Đã insert {min(i + batch_size, len(docs))}/{len(docs)}", end="\r")

    print()


def print_stats(collection, chunks: List[Dict]) -> None:
    print(f"\n{'='*50}")
    print(f"📊 THỐNG KÊ KNOWLEDGE BASE")
    print(f"{'='*50}")
    print(f"Tổng chunks: {collection.count()}")

    src_counter = Counter(c["metadata"]["source"] for c in chunks)
    print("\n📌 Theo nguồn:")
    for src, cnt in src_counter.most_common():
        print(f"  {src[:45]:45s}: {cnt:4d}")

    vtype_counter = Counter()
    for c in chunks:
        for vt in c["metadata"]["vehicle_types"].split(","):
            vt = vt.strip()
            if vt:
                vtype_counter[vt] += 1

    print("\n🚗 Theo loại phương tiện:")
    for vt, cnt in vtype_counter.most_common():
        print(f"  {vt:20s}: {cnt}")

    ctype_counter = Counter(c["metadata"]["content_type"] for c in chunks)
    print("\n📑 Theo loại nội dung:")
    for ct, cnt in ctype_counter.most_common():
        print(f"  {ct:25s}: {cnt}")


def test_queries(collection, queries: List[str], n: int = 3) -> None:
    print(f"\n{'='*50}")
    print("🔎 KIỂM TRA RETRIEVAL")
    print(f"{'='*50}")

    for query in queries:
        print(f"\n❓ {query}")
        results = collection.query(query_texts=[query], n_results=n)
        docs = results["documents"][0]
        metas = results["metadatas"][0]

        for i, (doc, meta) in enumerate(zip(docs, metas), 1):
            print(
                f"  [{i}] {meta.get('source','')} | {meta.get('article','')} "
                f"| {meta.get('vehicle_types','')} | fine={meta.get('fine_max',0):,}đ"
            )
            print(f"      {doc[:120].replace(chr(10), ' ')}...")


# ============================================================
# 8. MAIN
# ============================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_dir", default=".", help="Thư mục chứa file luật PDF/DOCX")
    p.add_argument("--db_dir", default=DEFAULT_DB_DIR)
    p.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    p.add_argument("--embedding_model", default=DEFAULT_EMBEDDING_MODEL)
    p.add_argument(
        "--max_chars",
        type=int,
        default=800,
        help="Kích thước chunk tối đa (800-1000 tốt cho RAG luật)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    base_dir = Path(args.base_dir).expanduser().resolve()
    db_dir = Path(args.db_dir).expanduser().resolve()

    print("🚀 Bắt đầu build Knowledge Base")
    print(f"   base_dir : {base_dir}")
    print(f"   db_dir   : {db_dir}")
    print(f"   max_chars: {args.max_chars}")

    # 1. Extract & Chunk
    all_chunks = build_chunks(base_dir, args.max_chars)
    all_chunks = deduplicate(all_chunks)

    if not all_chunks:
        raise RuntimeError("Không có chunk nào. Kiểm tra lại đường dẫn file luật.")

    print(f"\n📦 Tổng chunks sau dedup: {len(all_chunks)}")

    # 2. Tạo collection
    collection = create_collection(db_dir, args.collection, args.embedding_model)

    # 3. Insert
    print("\n💾 Đang insert vào ChromaDB...")
    insert_chunks(collection, all_chunks)

    # 4. Stats
    print_stats(collection, all_chunks)

    # 5. Test queries
    test_queries(
        collection,
        [
            "xe máy vượt đèn đỏ phạt bao nhiêu",
            "ô tô chạy quá tốc độ 20km/h trên cao tốc",
            "không đội mũ bảo hiểm khi lái xe máy",
            "lái xe khi có nồng độ cồn 0.3 mg/l khí thở",
        ],
    )

    print("\n🎉 Hoàn tất! Knowledge base sẵn sàng.")


if __name__ == "__main__":
    main()