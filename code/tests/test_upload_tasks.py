"""
上传任务状态机单元测试。

测试范围：
  - 创建任务 → 初始状态为 uploaded
  - 获取任务详情
  - 任务列表（按知识库过滤）
  - 重试失败任务
  - 重试非 failed 任务应失败
  - 删除任务
"""
import pytest
from app import database


class TestCreateTask:
    """创建任务"""

    def test_create_task_initial_status(self, sample_kb):
        task = database.create_upload_task(
            kb_id=sample_kb["kb_id"],
            doc_id="doc-001",
            filename="test.pdf",
            filepath="/tmp/test.pdf",
            chunk_size=800,
            chunk_overlap=100,
        )
        assert task["status"] == "uploaded"
        assert task["progress"] == 0
        assert task["step_message"] == "已上传，等待处理"
        assert task["task_id"] is not None


class TestGetTask:
    """获取任务详情"""

    def test_get_task_success(self, sample_kb):
        task = database.create_upload_task(
            kb_id=sample_kb["kb_id"], doc_id="doc-001",
            filename="test.pdf", filepath="/tmp/test.pdf",
        )
        result = database.get_upload_task(task["task_id"])
        assert result is not None
        assert result["status"] == "uploaded"

    def test_get_task_not_found(self, sample_kb):
        result = database.get_upload_task("nonexistent-task-id")
        assert result is None


class TestListTasks:
    """任务列表"""

    def test_list_tasks_by_kb(self, sample_kb):
        database.create_upload_task(
            kb_id=sample_kb["kb_id"], doc_id="doc-001",
            filename="a.pdf", filepath="/tmp/a.pdf",
        )
        database.create_upload_task(
            kb_id=sample_kb["kb_id"], doc_id="doc-002",
            filename="b.pdf", filepath="/tmp/b.pdf",
        )
        items = database.list_upload_tasks(sample_kb["kb_id"])
        assert len(items) == 2

    def test_list_tasks_all(self, sample_kb):
        database.create_upload_task(
            kb_id=sample_kb["kb_id"], doc_id="doc-001",
            filename="a.pdf", filepath="/tmp/a.pdf",
        )
        items = database.list_upload_tasks(None)
        assert len(items) >= 1


class TestRetryTask:
    """重试任务"""

    def test_retry_failed_task(self, sample_kb):
        task = database.create_upload_task(
            kb_id=sample_kb["kb_id"], doc_id="doc-001",
            filename="test.pdf", filepath="/tmp/test.pdf",
        )
        # 手动设置为 failed
        import sqlite3
        from config import CHAT_DB_PATH
        conn = sqlite3.connect(CHAT_DB_PATH)
        conn.execute(
            "UPDATE upload_tasks SET status='failed', error_message='测试错误' WHERE task_id=?",
            (task["task_id"],),
        )
        conn.commit()
        conn.close()

        # 重试
        result = database.retry_upload_task(task["task_id"])
        assert result is not None
        assert result["status"] == "uploaded"

        # 验证 error_message 被清空
        updated = database.get_upload_task(task["task_id"])
        assert updated["error_message"] == ""

    def test_retry_non_failed_task(self, sample_kb):
        task = database.create_upload_task(
            kb_id=sample_kb["kb_id"], doc_id="doc-001",
            filename="test.pdf", filepath="/tmp/test.pdf",
        )
        # uploaded 状态的任务不能重试
        result = database.retry_upload_task(task["task_id"])
        assert result is None


class TestDeleteTask:
    """删除任务"""

    def test_delete_task_success(self, sample_kb):
        task = database.create_upload_task(
            kb_id=sample_kb["kb_id"], doc_id="doc-001",
            filename="test.pdf", filepath="/tmp/test.pdf",
        )
        # 手动设置为 completed 终态（delete_upload_task 只允许删除终态任务）
        import sqlite3
        from config import CHAT_DB_PATH
        conn = sqlite3.connect(CHAT_DB_PATH)
        conn.execute("UPDATE upload_tasks SET status='completed' WHERE task_id=?", (task["task_id"],))
        conn.commit()
        conn.close()

        ok = database.delete_upload_task(task["task_id"])
        assert ok is True

        # 验证已删除
        assert database.get_upload_task(task["task_id"]) is None
