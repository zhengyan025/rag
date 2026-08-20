"""
数据库层：SQLite 持久化存储。
"""
import json
import sqlite3
import uuid
from datetime import datetime

from config import CHAT_DB_PATH


def get_connection() -> sqlite3.Connection:
    """获取数据库连接，启用行工厂（返回 dict 而非 tuple）。"""
    conn = sqlite3.connect(CHAT_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ── 建表 ──────────────────────────────────────────────

def init_db():
    """初始化数据库：创建所有数据表。"""
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS knowledge_bases (
            kb_id TEXT PRIMARY KEY,
            name TEXT UNIQUE NOT NULL,
            description TEXT DEFAULT '',
            chunk_size INTEGER DEFAULT 800,
            chunk_overlap INTEGER DEFAULT 100,
            doc_count INTEGER DEFAULT 0,
            chunk_count INTEGER DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS kb_documents (
            doc_id TEXT PRIMARY KEY,
            kb_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            path TEXT NOT NULL,
            file_size INTEGER DEFAULT 0,
            chunk_count INTEGER DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(kb_id, filename)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS kb_chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            kb_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id TEXT PRIMARY KEY,
            kb_id TEXT NOT NULL,
            title TEXT DEFAULT '新对话',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(id)
        )
    """)
    # source 字段区分来源：'manual'（手动创建）/ 'ai'（大模型自动生成）
    conn.execute("""
            CREATE TABLE IF NOT EXISTS kb_index_questions (
                index_id TEXT PRIMARY KEY,
                kb_id TEXT NOT NULL,
                question TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'manual',
                created_at TEXT NOT NULL
            )
        """)
    # links 表通过 chunk_id 关联 kb_chunks，不再冗余存储 chunk_text / source
    conn.execute("""
            CREATE TABLE IF NOT EXISTS kb_index_question_links (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                index_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                kb_id TEXT NOT NULL,
                UNIQUE(index_id, chunk_id)
            )
        """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS upload_tasks (
            task_id TEXT PRIMARY KEY,
            kb_id TEXT NOT NULL,
            doc_id TEXT,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            status TEXT DEFAULT 'uploaded',
            progress INTEGER DEFAULT 0,
            step_message TEXT DEFAULT '',
            error_message TEXT DEFAULT '',
            chunk_size INTEGER DEFAULT 800,
            chunk_overlap INTEGER DEFAULT 100,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            finished_at TEXT
        )
    """)


    # 性能索引
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_kb_id ON kb_chunks(kb_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON kb_chunks(doc_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_kb_id ON chat_sessions(kb_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_session_id ON chat_messages(session_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_index_questions_kb_id ON kb_index_questions(kb_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_index_links_kb_id ON kb_index_question_links(kb_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_index_links_chunk_id ON kb_index_question_links(chunk_id)")
    conn.commit()
    conn.close()


# ── 知识库 CRUD ──────────────────────────────────────

def create_kb(name: str, description: str = "", chunk_size: int = 800, chunk_overlap: int = 100) -> dict | None:
    """创建知识库，返回知识库字典。名称重复时返回 None。"""
    kb_id = str(uuid.uuid4())
    now = datetime.now().isoformat(timespec="seconds")

    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO knowledge_bases (kb_id, name, description, chunk_size, chunk_overlap, doc_count, chunk_count, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (kb_id, name, description, chunk_size, chunk_overlap, 0, 0, now, now),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        return None  # UNIQUE 约束冲突 = 名称重复

    conn.close()
    return get_kb(kb_id)


def get_kb(kb_id: str) -> dict | None:
    """根据 ID 获取单个知识库。"""
    conn = get_connection()
    row = conn.execute("SELECT * FROM knowledge_bases WHERE kb_id = ?", (kb_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def list_kbs(page: int = 1, page_size: int = 10, keyword: str = None) -> dict:
    """获取知识库列表（分页、按名称过滤），按更新时间倒序。"""
    conn = get_connection()
    offset = (page - 1) * page_size

    if keyword:
        rows = conn.execute(
            "SELECT * FROM knowledge_bases WHERE name LIKE ? ORDER BY updated_at DESC LIMIT ? OFFSET ?",
            (f"%{keyword}%", page_size, offset),
        ).fetchall()
        count = conn.execute(
            "SELECT COUNT(*) FROM knowledge_bases WHERE name LIKE ?",
            (f"%{keyword}%",),
        ).fetchone()[0]
    else:
        rows = conn.execute(
            "SELECT * FROM knowledge_bases ORDER BY updated_at DESC LIMIT ? OFFSET ?",
            (page_size, offset),
        ).fetchall()
        count = conn.execute("SELECT COUNT(*) FROM knowledge_bases").fetchone()[0]

    conn.close()
    return {"items": [dict(row) for row in rows], "total": count, "page": page, "page_size": page_size}


def update_kb(kb_id: str, name: str | None = None, description: str | None = None) -> dict | None:
    """更新知识库，返回更新后的知识库字典，不存在或名称重复时返回 None。"""
    conn = get_connection()
    now = datetime.now().isoformat(timespec="seconds")

    updates = []
    params = []

    if name is not None:
        updates.append("name = ?")
        params.append(name)
    if description is not None:
        updates.append("description = ?")
        params.append(description)
    updates.append("updated_at = ?")
    params.append(now)
    params.append(kb_id)

    if not updates:
        conn.close()
        return get_kb(kb_id)

    try:
        conn.execute(
            f"UPDATE knowledge_bases SET {', '.join(updates)} WHERE kb_id = ?",
            tuple(params),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        return None

    affected = conn.execute("SELECT changes()").fetchone()[0]
    conn.close()
    return get_kb(kb_id) if affected > 0 else None



# delete_kb() — 新增 2 行级联删除（在删除 chunks 之前）
def delete_kb(kb_id: str) -> bool:
    """删除知识库，返回是否成功。级联清理 user_kbs 绑定、索引问题及其绑定、chunks、documents。"""
    conn = get_connection()
    # 级联删除：user_kbs → links → index_questions → chunks → documents → knowledge_base
    conn.execute("DELETE FROM user_kbs WHERE kb_id = ?", (kb_id,))
    conn.execute("DELETE FROM kb_index_question_links WHERE kb_id = ?", (kb_id,))
    conn.execute("DELETE FROM kb_index_questions WHERE kb_id = ?", (kb_id,))
    conn.execute("DELETE FROM kb_chunks WHERE kb_id = ?", (kb_id,))
    conn.execute("DELETE FROM kb_documents WHERE kb_id = ?", (kb_id,))
    cursor = conn.execute("DELETE FROM knowledge_bases WHERE kb_id = ?", (kb_id,))
    conn.commit()
    affected = cursor.rowcount
    conn.close()
    return affected > 0




# ── 文档 CRUD ──────────────────────────────────────

def create_document(kb_id: str, filename: str, path: str, file_size: int = 0) -> dict | None:
    """创建文档记录。同一知识库下文件名不可重复，重复时返回 None。"""
    doc_id = str(uuid.uuid4())
    now = datetime.now().isoformat(timespec="seconds")

    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO kb_documents (doc_id, kb_id, filename, path, file_size, chunk_count, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (doc_id, kb_id, filename, path, file_size, 0, now, now),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        return None  # UNIQUE(kb_id, filename) 冲突 = 文件名重复

    conn.close()
    return get_document(doc_id)


def get_document(doc_id: str) -> dict | None:
    """根据 ID 获取单个文档。"""
    conn = get_connection()
    row = conn.execute("SELECT * FROM kb_documents WHERE doc_id = ?", (doc_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def list_documents(kb_id: str) -> list[dict]:
    """获取某个知识库下的所有文档。"""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM kb_documents WHERE kb_id = ? ORDER BY created_at DESC",
        (kb_id,),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


# delete_document() — 新增子查询 DELETE（在删除 chunks 之前）
def delete_document(doc_id: str) -> dict | None:
    """删除文档，级联清理 chunks、索引绑定、上传任务。"""
    doc = get_document(doc_id)
    if doc is None:
        return None

    conn = get_connection()
    # 1. 删除索引绑定
    conn.execute("""
        DELETE FROM kb_index_question_links
        WHERE chunk_id IN (SELECT chunk_id FROM kb_chunks WHERE doc_id = ?)
    """, (doc_id,))
    # 2. 删除 chunks
    conn.execute("DELETE FROM kb_chunks WHERE doc_id = ?", (doc_id,))
    # 3. 先删除终态和初始态任务（必须在步骤 4 之前，否则刚标记的 "failed" 会被立即删掉）
    conn.execute("DELETE FROM upload_tasks WHERE doc_id = ? AND status IN ('completed', 'failed', 'uploaded')", (doc_id,))
    # 4. 将正在处理的任务标记为 failed（保留记录，Worker 会检查发现文档已删）
    now = datetime.now().isoformat(timespec="seconds")
    conn.execute("""
        UPDATE upload_tasks SET status='failed',
            step_message='文档已被删除，任务自动取消',
            error_message='文档删除时任务正在处理中',
            finished_at=?, updated_at=?
        WHERE doc_id = ? AND status IN ('parsing', 'indexing')
    """, (now, now, doc_id))
    # 5. 删除文档记录
    conn.execute("DELETE FROM kb_documents WHERE doc_id = ?", (doc_id,))
    conn.commit()
    conn.close()
    return doc



def update_kb_doc_count(kb_id: str):
    """重新计算知识库的文档数量并更新。"""
    conn = get_connection()
    count = conn.execute(
        "SELECT COUNT(*) FROM kb_documents WHERE kb_id = ?", (kb_id,)
    ).fetchone()[0]
    conn.execute(
        "UPDATE knowledge_bases SET doc_count = ?, updated_at = ? WHERE kb_id = ?",
        (count, datetime.now().isoformat(timespec="seconds"), kb_id),
    )
    conn.commit()
    conn.close()


# chunk crud 管理
def save_chunks(doc_id: str, kb_id: str, chunks: list[dict]) -> int:
    """
    批量保存分块到数据库，返回保存数量。
    chunks 格式: [{"chunk_index": 0, "content": "...", "chars": 100}, ...]
    """
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_connection()
    count = 0
    for chunk in chunks:
        chunk_id = f"{doc_id}_{chunk['chunk_index']}"
        try:
            conn.execute(
                "INSERT INTO kb_chunks (chunk_id, doc_id, kb_id, chunk_index, content, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (chunk_id, doc_id, kb_id, chunk["chunk_index"], chunk["content"], now),
            )
            count += 1
        except sqlite3.IntegrityError:
            pass  # 重复插入跳过
    conn.commit()
    conn.close()
    return count


def update_kb_chunk_count(kb_id: str):
    """重新计算知识库的 chunk 总数并更新。"""
    conn = get_connection()
    count = conn.execute(
        "SELECT COUNT(*) FROM kb_chunks WHERE kb_id = ?", (kb_id,)
    ).fetchone()[0]
    conn.execute(
        "UPDATE knowledge_bases SET chunk_count = ?, updated_at = ? WHERE kb_id = ?",
        (count, datetime.now().isoformat(timespec="seconds"), kb_id),
    )
    conn.commit()
    conn.close()


def update_doc_chunk_count(doc_id: str):
    """更新文档的 chunk 数量。"""
    conn = get_connection()
    count = conn.execute(
        "SELECT COUNT(*) FROM kb_chunks WHERE doc_id = ?", (doc_id,)
    ).fetchone()[0]
    conn.execute(
        "UPDATE kb_documents SET chunk_count = ?, updated_at = ? WHERE doc_id = ?",
        (count, datetime.now().isoformat(timespec="seconds"), doc_id),
    )
    conn.commit()
    conn.close()



# delete_chunks_for_doc() — 新增子查询 DELETE
def delete_chunks_for_doc(doc_id: str):
    """删除指定文档的所有 chunk 记录及其索引问题绑定。"""
    conn = get_connection()
    # 先清理关联的索引问题绑定
    conn.execute("""
        DELETE FROM kb_index_question_links
        WHERE chunk_id IN (SELECT chunk_id FROM kb_chunks WHERE doc_id = ?)
    """, (doc_id,))
    conn.execute("DELETE FROM kb_chunks WHERE doc_id = ?", (doc_id,))
    conn.commit()
    conn.close()


def create_index_question(kb_id: str, question: str, source: str = "manual") -> dict:
    """
    创建索引问题。
    source: 'manual'（手动创建）或 'ai'（大模型自动生成）。
    """
    index_id = f"idx_{uuid.uuid4().hex[:10]}"
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_connection()
    conn.execute(
        "INSERT INTO kb_index_questions (index_id, kb_id, question, source, created_at) VALUES (?, ?, ?, ?, ?)",
        (index_id, kb_id, question, source, now),
    )
    conn.commit()
    conn.close()
    return {"index_id": index_id, "kb_id": kb_id, "question": question, "source": source, "created_at": now}

def get_index_question(index_id: str) -> dict | None:
    """获取单个索引问题。"""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM kb_index_questions WHERE index_id = ?", (index_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def list_index_questions(kb_id: str) -> list[dict]:
    """获取指定知识库的索引问题列表（含 link_count）。"""
    conn = get_connection()
    rows = conn.execute("""
        SELECT q.index_id, q.kb_id, q.question, q.source, q.created_at,
               COALESCE(c.cnt, 0) AS link_count
        FROM kb_index_questions q
        LEFT JOIN (
            SELECT index_id, COUNT(1) AS cnt FROM kb_index_question_links GROUP BY index_id
        ) c ON c.index_id = q.index_id
        WHERE q.kb_id = ?
        ORDER BY q.created_at DESC
    """, (kb_id,)).fetchall()
    conn.close()
    return [
        {
            "index_id": row["index_id"], "kb_id": row["kb_id"],
            "question": row["question"], "source": row["source"],
            "created_at": row["created_at"],
            "link_count": int(row["link_count"] or 0),
        }
        for row in rows
    ]


def update_index_question(index_id: str, question: str) -> bool:
    """更新索引问题的文本。"""
    conn = get_connection()
    cursor = conn.execute(
        "UPDATE kb_index_questions SET question = ? WHERE index_id = ?",
        (question, index_id),
    )
    conn.commit()
    return cursor.rowcount > 0


def delete_index_question(index_id: str) -> bool:
    """删除索引问题及其所有绑定关系。"""
    conn = get_connection()
    conn.execute("DELETE FROM kb_index_question_links WHERE index_id = ?", (index_id,))
    cursor = conn.execute("DELETE FROM kb_index_questions WHERE index_id = ?", (index_id,))
    conn.commit()
    return cursor.rowcount > 0


def add_index_links(index_id: str, kb_id: str, items: list[dict]) -> int:
    """
    为索引问题绑定 chunk。items 格式: [{"chunk_id": str}]。
    返回成功绑定的数量。
    """
    conn = get_connection()
    written = 0
    for item in items:
        try:
            conn.execute(
                "INSERT OR IGNORE INTO kb_index_question_links (index_id, chunk_id, kb_id) VALUES (?, ?, ?)",
                (index_id, item["chunk_id"], kb_id),
            )
            written += 1
        except sqlite3.IntegrityError:
            pass
    conn.commit()
    conn.close()
    return written


def remove_index_link(index_id: str, chunk_id: str) -> bool:
    """解除索引问题与某个 chunk 的绑定。"""
    conn = get_connection()
    cursor = conn.execute(
        "DELETE FROM kb_index_question_links WHERE index_id = ? AND chunk_id = ?",
        (index_id, chunk_id),
    )
    conn.commit()
    return cursor.rowcount > 0


def get_index_links(index_id: str) -> list[dict]:
    """获取索引问题的所有绑定（JOIN 获取 chunk 内容和来源）。"""
    conn = get_connection()
    rows = conn.execute("""
        SELECT l.id, l.index_id, l.chunk_id, l.kb_id,
               kc.doc_id, kc.chunk_index, kc.content as chunk_text,
               kd.filename as source
        FROM kb_index_question_links l
        LEFT JOIN kb_chunks kc ON l.chunk_id = kc.chunk_id
        LEFT JOIN kb_documents kd ON kc.doc_id = kd.doc_id
        WHERE l.index_id = ?
        ORDER BY kc.chunk_index
    """, (index_id,)).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_index_links_batch(index_ids: list[str]) -> list[dict]:
    """批量获取多个索引问题的绑定（JOIN 获取 chunk 内容和来源）。"""
    if not index_ids:

        return [ ]

    conn = get_connection()
    placeholders = ",".join(["?"] * len(index_ids))
    rows = conn.execute(f"""
        SELECT l.id, l.index_id, l.chunk_id, l.kb_id,
               kc.doc_id, kc.chunk_index, kc.content as chunk_text,
               kd.filename as source
        FROM kb_index_question_links l
        LEFT JOIN kb_chunks kc ON l.chunk_id = kc.chunk_id
        LEFT JOIN kb_documents kd ON kc.doc_id = kd.doc_id
        WHERE l.index_id IN ({placeholders})
        ORDER BY kc.chunk_index
    """, index_ids).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_chunks_for_index(
    kb_id: str,
    index_id: str | None = None,
    link_filter: str = "all",
    file_name: str | None = None,
    keyword: str | None = None,
) -> list[dict]:
    """获取知识库中所有 chunk（用于候选浏览和绑定），支持筛选和关联状态查询。"""
    conn = get_connection()
    if index_id:
        rows = conn.execute("""
            SELECT kc.chunk_id, kc.doc_id, kc.kb_id, kc.chunk_index, kc.content, kc.created_at,
                   kd.filename AS source,
                   CASE WHEN l.id IS NOT NULL THEN 1 ELSE 0 END AS linked
            FROM kb_chunks kc
            LEFT JOIN kb_documents kd ON kc.doc_id = kd.doc_id
            LEFT JOIN kb_index_question_links l ON l.chunk_id = kc.chunk_id AND l.index_id = ?
            WHERE kc.kb_id = ?
            ORDER BY kc.doc_id, kc.chunk_index
        """, (index_id, kb_id)).fetchall()
    else:
        rows = conn.execute("""
            SELECT kc.chunk_id, kc.doc_id, kc.kb_id, kc.chunk_index, kc.content, kc.created_at,
                   kd.filename AS source, 0 AS linked
            FROM kb_chunks kc
            LEFT JOIN kb_documents kd ON kc.doc_id = kd.doc_id
            WHERE kc.kb_id = ?
            ORDER BY kc.doc_id, kc.chunk_index
        """, (kb_id,)).fetchall()
    conn.close()

    items = [ ]

    for row in rows:
        item = {
            "chunk_id": row["chunk_id"], "doc_id": row["doc_id"],
            "kb_id": row["kb_id"], "chunk_index": row["chunk_index"],
            "content": row["content"], "created_at": row["created_at"],
            "source": row["source"] or "", "linked": bool(row["linked"]),
        }
        if file_name and item["source"] != file_name:
            continue
        if keyword and keyword.lower() not in (item["content"] or "").lower():
            continue
        if link_filter == "linked" and not item["linked"]:
            continue
        if link_filter == "unlinked" and item["linked"]:
            continue
        items.append(item)
    return items



# ── 对话会话管理 ───────────────────────────────────────
def create_session(kb_id: str, title: str = "新对话") -> dict:
    """创建新的对话会话。"""
    session_id = str(uuid.uuid4())
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_connection()
    conn.execute(
        "INSERT INTO chat_sessions (id, kb_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (session_id, kb_id, title, now, now),
    )
    conn.commit()
    conn.close()
    return {"id": session_id, "kb_id": kb_id, "title": title, "created_at": now}


def get_session(session_id: str) -> dict | None:
    """获取会话信息，不存在返回 None。"""
    conn = get_connection()
    row = conn.execute(
        "SELECT id, kb_id, title, created_at, updated_at FROM chat_sessions WHERE id = ?",
        (session_id,),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def ensure_session(session_id: str | None, kb_id: str, title: str = "新对话") -> dict:
    """获取或创建会话。"""
    if session_id:
        session = get_session(session_id)
        if session:
            return session
    return create_session(kb_id, title)


def save_message(session_id: str, role: str, content: str, citations: list | None = None) -> None:
    """保存一条消息到数据库。"""
    message_id = str(uuid.uuid4())
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_connection()
    conn.execute(
        "INSERT INTO chat_messages (id, session_id, role, content, citations, created_at) VALUES (?, ?, ?, ?, ?, ?)",

        (message_id, session_id, role, content, json.dumps(citations or [ ], ensure_ascii=False), now),

    )
    conn.execute(
        "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
        (now, session_id),
    )
    conn.commit()
    conn.close()


def get_session_messages(session_id: str) -> list[dict]:
    """获取会话的所有消息，按时间升序。"""
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, role, content, citations, created_at FROM chat_messages WHERE session_id = ? ORDER BY created_at ASC",
        (session_id,),
    ).fetchall()
    conn.close()

    result = [ ]

    for row in rows:
        msg = dict(row)

        msg["citations"] = json.loads(msg["citations"]) if msg["citations"] else [ ]

        result.append(msg)
    return result


# ── 会话 CRUD ─────────────────────────────────────────

def list_sessions(kb_id: str) -> list[dict]:
    """获取指定知识库的会话列表，按更新时间降序。"""
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, kb_id, title, created_at, updated_at FROM chat_sessions WHERE kb_id = ? ORDER BY updated_at DESC",
        (kb_id,),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def rename_session(session_id: str, new_title: str) -> bool:
    """重命名会话，返回是否成功。"""
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_connection()
    cursor = conn.execute(
        "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ?",
        (new_title, now, session_id),
    )
    conn.commit()
    affected = cursor.rowcount
    conn.close()
    return affected > 0


def delete_session(session_id: str) -> bool:
    """删除会话及其所有消息（级联删除），返回是否成功。"""
    conn = get_connection()
    conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
    cursor = conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
    conn.commit()
    affected = cursor.rowcount
    conn.close()
    return affected > 0


def clear_session_messages(session_id: str) -> int:
    """清空会话的所有消息，返回删除的消息数量。"""
    conn = get_connection()
    cursor = conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
    conn.commit()
    count = cursor.rowcount
    conn.close()
    return count


def update_session_title(session_id: str, title: str):
    """更新会话标题（首次提问时自动设置）。仅在标题为默认值时更新。"""
    conn = get_connection()
    conn.execute(
        "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ? AND title = '新对话'",
        (title, datetime.now().isoformat(timespec="seconds"), session_id),
    )
    conn.commit()
    conn.close()


def search_session_messages(
    kb_id: str,
    keyword: str,
    sort: str = "match",
    snippet_size: int = 60,
) -> list[dict]:
    """
    在指定知识库范围内，按关键词搜索历史问答内容。

    搜索范围覆盖用户提问（role='user'）和助手回答（role='assistant'）。
    返回结构：按会话分组的匹配消息，含高亮片段与匹配数，供前端跳转定位。

    sort:
        - "match": 按匹配度（命中的消息数）降序，再按会话更新时间降序
        - "time" : 按消息创建时间降序
    """
    kw = f"%{keyword}%"
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT m.id AS message_id, m.session_id, m.role, m.content, m.created_at,
               s.kb_id, s.title, s.updated_at AS session_updated_at
        FROM chat_messages m
        JOIN chat_sessions s ON s.id = m.session_id
        WHERE s.kb_id = ? AND m.content LIKE ?
        """,
        (kb_id, kw),
    ).fetchall()
    conn.close()

    if not rows:
        return []

    # 生成匹配片段（关键词前后各取 snippet_size/2 字符）
    half = max(snippet_size // 2, 20)
    kw_lower = keyword.lower()

    def _make_snippet(text: str) -> str:
        if not text:
            return ""
        pos = text.lower().find(kw_lower)
        if pos < 0:
            return text[:snippet_size]
        start = max(0, pos - half)
        end = min(len(text), pos + len(keyword) + half)
        prefix = "…" if start > 0 else ""
        suffix = "…" if end < len(text) else ""
        return prefix + text[start:end] + suffix

    # 按会话分组
    sessions_map: dict[str, dict] = {}
    for row in rows:
        r = dict(row)
        sid = r["session_id"]
        if sid not in sessions_map:
            sessions_map[sid] = {
                "session_id": sid,
                "kb_id": r["kb_id"],
                "title": r["title"] or "新对话",
                "session_updated_at": r["session_updated_at"],
                "match_count": 0,
                "messages": [],
            }
        sessions_map[sid]["match_count"] += 1
        sessions_map[sid]["messages"].append({
            "message_id": r["message_id"],
            "role": r["role"],
            "created_at": r["created_at"],
            "snippet": _make_snippet(r["content"]),
        })

    result = list(sessions_map.values())

    if sort == "time":
        # 按最近一条匹配消息的时间降序
        result.sort(
            key=lambda x: max(m["created_at"] for m in x["messages"]),
            reverse=True,
        )
    else:
        # 按匹配度降序，再按会话更新时间降序
        result.sort(
            key=lambda x: (x["match_count"], x["session_updated_at"]),
            reverse=True,
        )
    return result


def create_upload_task(kb_id: str, doc_id: str, filename: str, filepath: str,
                        chunk_size: int = 800, chunk_overlap: int = 100) -> dict:
    """创建上传任务记录。"""
    task_id = str(uuid.uuid4())
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_connection()
    # 枚举类或者对象 、配置文件
    conn.execute(
        "INSERT INTO upload_tasks (task_id, kb_id, doc_id, filename, filepath, "
        "status, progress, step_message, chunk_size, chunk_overlap, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, 'uploaded', 0, '已上传，等待处理', ?, ?, ?, ?)",
        (task_id, kb_id, doc_id, filename, filepath, chunk_size, chunk_overlap, now, now),
    )
    conn.commit()
    conn.close()
    return {"task_id": task_id, "kb_id": kb_id, "doc_id": doc_id, "filename": filename,
            "status": "uploaded", "progress": 0, "step_message": "已上传，等待处理"}


def get_upload_task(task_id: str) -> dict | None:
    """获取任务详情。"""
    conn = get_connection()
    row = conn.execute("SELECT * FROM upload_tasks WHERE task_id = ?", (task_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_tasks_by_doc_id(doc_id: str) -> list[dict]:
    """获取指定文档的所有上传任务，按创建时间降序。"""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM upload_tasks WHERE doc_id = ? ORDER BY created_at DESC",
        (doc_id,),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def list_upload_tasks(kb_id: str | None = None) -> list[dict]:
    """获取任务列表，按创建时间降序。"""
    conn = get_connection()
    if kb_id:
        rows = conn.execute(
            "SELECT * FROM upload_tasks WHERE kb_id = ? ORDER BY created_at DESC", (kb_id,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM upload_tasks ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(row) for row in rows]


def delete_upload_task(task_id: str) -> bool:
    """删除任务记录。只允许删除终态任务。"""
    conn = get_connection()
    cursor = conn.execute(
        "DELETE FROM upload_tasks WHERE task_id = ? AND status IN ('completed', 'failed', 'parse_failed')",
        (task_id,),
    )
    conn.commit()
    conn.close()
    return cursor.rowcount > 0


def delete_upload_task_raw(task_id: str) -> bool:
    """无条件删除任务记录（用于 delay 失败时的回滚）。"""
    conn = get_connection()
    cursor = conn.execute("DELETE FROM upload_tasks WHERE task_id = ?", (task_id,))
    conn.commit()
    conn.close()
    return cursor.rowcount > 0


def retry_upload_task(task_id: str) -> dict | None:
    """
    重试失败的任务：将状态改为 uploaded，让 Worker 重新处理。
    排除因"文档被删除"而失败的任务——文档已不存在，重试无意义。
    """
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM upload_tasks WHERE task_id = ? AND status = 'failed'", (task_id,),
    ).fetchone()
    if not row:
        conn.close()
        return None

    # 文档已被删除的任务不允许重试
    step_msg = dict(row).get("step_message", "")
    if "文档已被删除" in step_msg:
        conn.close()
        return None

    now = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        "UPDATE upload_tasks SET status='uploaded', progress=0, "
        "step_message='等待重新处理', error_message='', updated_at=?, finished_at=NULL "
        "WHERE task_id=?", (now, task_id),
    )
    conn.commit()
    conn.close()
    return {"task_id": task_id, "status": "uploaded"}


def cleanup_stale_tasks() -> int:
    """
    清理僵尸任务：将 parsing/indexing 状态超过 30 分钟的任务标记为 failed。
    场景：Celery Worker 崩溃或被 kill，任务永远停在中间状态。
    启动时调用，确保用户看到的任务状态是准确的。
    """
    conn = get_connection()
    now = datetime.now().isoformat(timespec="seconds")
    cursor = conn.execute("""
        UPDATE upload_tasks
        SET status = 'failed', step_message = 'Worker 异常退出，任务已自动标记为失败',
            error_message = '任务长时间未更新，疑似 Worker 崩溃', finished_at = ?, updated_at = ?
        WHERE status IN ('parsing', 'indexing')
          AND updated_at < datetime('now', '-30 minutes')
    """, (now, now))
    count = cursor.rowcount
    if count > 0:
        conn.commit()
    conn.close()
    if count > 0:
        print(f"[startup] 清理 {count} 个僵尸任务（Worker 崩溃导致）")
    return count
