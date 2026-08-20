"""
项目配置：集中管理路径等基础配置。
所有配置项优先从环境变量读取，带默认值兜底。
"""
import os
from pathlib import Path

# 主动加载 .env 文件（确保 Celery Worker 也能读取配置）
from dotenv import load_dotenv
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

FRONTEND_DIR = BASE_DIR / "frontend"

CHAT_DB_PATH = str(DATA_DIR / "chat_memory.db")

MILVUS_HOST = os.getenv("MILVUS_HOST", "192.168.99.164")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "rag_hybrid")

BGE_URL = os.getenv("BGE_URL", "http://1.194.201.134:50183")
BGE_DENSE_DIM = int(os.getenv("BGE_DENSE_DIM", "1024"))

PIPELINE_CONFIG_PATH = str(BASE_DIR / "pipeline_config.json")

LLM_API_URL = os.getenv("LLM_API_URL", "http://1.194.201.134:50178/v1")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "Qwen3-32B-FP8")
LLM_API_KEY = os.getenv("LLM_API_KEY", "kJ94sWuDogW49zapnePumpVRQgFcz2O1jb3S7C35ZoHp8HRnVdz1CryyyZftsEmFHFKS4egaoY1Jyvvi")
LLM_REQUEST_TIMEOUT = int(os.getenv("LLM_REQUEST_TIMEOUT", "60"))

APP_PORT = int(os.getenv("APP_PORT", "8013"))
APP_HOST = os.getenv("APP_HOST", "127.0.0.1")

INDEX_QUESTION_COLLECTION = os.getenv("INDEX_QUESTION_COLLECTION", "rag_index_questions")

CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://192.168.99.164:6379/0")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://192.168.99.164:6379/0")
UPLOAD_TASK_QUEUE = os.getenv("UPLOAD_TASK_QUEUE", "upload_queue")

PARSE_TIMEOUT = int(os.getenv("PARSE_TIMEOUT", "180"))
INDEX_TIMEOUT = int(os.getenv("INDEX_TIMEOUT", "900"))

REDIS_HOST = os.getenv("REDIS_HOST", "192.168.99.164")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "")
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
REDIS_CACHE_TTL = int(os.getenv("REDIS_CACHE_TTL", "3600"))
REDIS_MAX_HISTORY_LENGTH = int(os.getenv("REDIS_MAX_HISTORY_LENGTH", "20"))
