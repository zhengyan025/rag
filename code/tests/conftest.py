"""
测试共享配置：数据库文件、TestClient、认证 fixture。
"""
import os
import sys
import tempfile
import sqlite3

import pytest
from fastapi.testclient import TestClient

# 让测试能找到上层模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _use_test_db(monkeypatch):
    """
    每个测试用独立的临时数据库，避免污染开发数据。
    通过 monkeypatch 替换 config.CHAT_DB_PATH。
    """
    fd, tmp_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)

    # 替换数据库路径
    import config
    monkeypatch.setattr(config, "CHAT_DB_PATH", tmp_path)
    monkeypatch.setattr(config, "UPLOAD_DIR", tempfile.mkdtemp())
    monkeypatch.setattr(config, "DATA_DIR", tempfile.mkdtemp())

    # 确保模块内的引用也更新
    import database
    monkeypatch.setattr(database, "CHAT_DB_PATH", tmp_path)

    # 修复：auth 模块也需要更新数据库路径，否则 user_kbs 表不会在测试数据库中创建
    import auth
    monkeypatch.setattr(auth, "CHAT_DB_PATH", tmp_path)

    yield tmp_path

    os.unlink(tmp_path)


@pytest.fixture
def client(_use_test_db):
    """创建 TestClient，自动建表和初始化认证。"""
    # 延迟导入，确保 monkeypatch 已生效
    from app import app
    from app import database as db_mod
    from app import auth as auth_mod

    db_mod.init_db()
    auth_mod.init_auth_tables()
    auth_mod.ensure_default_admin()

    with TestClient(app) as c:
        yield c


@pytest.fixture
def auth_headers(client):
    """登录 admin 账户，返回带 Cookie 的 headers。"""
    resp = client.post("/api/auth/login", json={"username": "admin", "password": "123456"})
    assert resp.status_code == 200
    cookies = dict(client.cookies.items())
    return {"Cookie": "; ".join([f"{k}={v}" for k, v in cookies.items()])}


@pytest.fixture
def sample_kb(client, auth_headers):
    """创建一个测试用知识库，返回 kb 字典。"""
    resp = client.post("/api/kb", json={
        "name": "测试知识库",
        "description": "用于测试",
        "chunk_size": 500,
        "chunk_overlap": 50,
    }, headers=auth_headers)
    assert resp.status_code == 200
    return resp.json()["data"]
