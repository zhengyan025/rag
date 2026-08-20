"""
全局可变状态：内存字典存储知识库（服务重启后数据丢失）。
"""
from datetime import datetime

# 知识库内存存储：{kb_id: kb_dict}
knowledge_bases: dict = {}
