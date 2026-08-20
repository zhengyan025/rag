"""
知识库 CRUD 单元测试。

测试范围：
  - 创建知识库（成功 / 重复名称失败）
  - 获取知识库列表
  - 删除知识库（成功 / 不存在）
"""
import pytest


class TestCreateKB:
    """创建知识库"""

    def test_create_kb_success(self, client, auth_headers):
        resp = client.post("/api/kb", json={
            "name": "新知识库",
            "description": "测试描述",
            "chunk_size": 800,
            "chunk_overlap": 100,
        }, headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["name"] == "新知识库"
        assert data["chunk_size"] == 800
        assert data["chunk_overlap"] == 100
        assert data["doc_count"] == 0
        assert data["kb_id"] is not None

    def test_create_kb_duplicate_name(self, client, auth_headers, sample_kb):
        resp = client.post("/api/kb", json={
            "name": "测试知识库",
        }, headers=auth_headers)
        assert resp.status_code == 409


class TestListKB:
    """获取知识库列表"""

    def test_list_kbs_empty(self, client, auth_headers, sample_kb):
        resp = client.get("/api/kb", headers=auth_headers)
        assert resp.status_code == 200
        # sample_kb fixture 已创建一个，所以列表不为空
        items = resp.json()["data"]["items"]
        assert len(items) >= 1

    def test_list_kbs_after_create(self, client, auth_headers, sample_kb):
        resp = client.get("/api/kb", headers=auth_headers)
        items = resp.json()["data"]["items"]
        names = [kb["name"] for kb in items]
        assert "测试知识库" in names


class TestDeleteKB:
    """删除知识库"""

    def test_delete_kb_success(self, client, auth_headers, sample_kb):
        kb_id = sample_kb["kb_id"]
        resp = client.delete(f"/api/kb/{kb_id}", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["data"]["deleted"] is True

        # 验证已删除
        resp = client.get("/api/kb", headers=auth_headers)
        names = [kb["name"] for kb in resp.json()["data"]["items"]]
        assert "测试知识库" not in names

    def test_delete_kb_not_found(self, client, auth_headers):
        resp = client.delete("/api/kb/nonexistent-id", headers=auth_headers)
        assert resp.status_code == 404


class TestAuthRequired:
    """认证守卫测试"""

    def test_unauthorized_access(self, client):
        """未登录访问 API 应返回 401。"""
        resp = client.get("/api/kb")
        assert resp.status_code == 401

    def test_register_and_login(self, client):
        """注册新用户 → 登录 → 访问 API。"""
        # 注册
        resp = client.post("/api/auth/register", json={
            "username": "testuser",
            "password": "test1234",
        })
        assert resp.status_code == 200

        # 登录
        resp = client.post("/api/auth/login", json={
            "username": "testuser",
            "password": "test1234",
        })
        assert resp.status_code == 200
