"""
便携式本地缓存配置 (env_config.py)
默认将 Hugging Face 与 Tiktoken 缓存保存在当前目录 `.cache/` 下（已被 .gitignore 忽略）；
如外部已设置环境变量 HF_HOME / TIKTOKEN_CACHE_DIR，则优先沿用外部设置。
"""
from pathlib import Path
import os

LOCAL_CACHE_ROOT = Path(__file__).resolve().parent / ".cache"
HF_CACHE_DIR = Path(os.environ.get("HF_HOME", LOCAL_CACHE_ROOT / "hf"))
TIKTOKEN_CACHE_DIR = Path(os.environ.get("TIKTOKEN_CACHE_DIR", HF_CACHE_DIR / "tiktoken"))

HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
TIKTOKEN_CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(TIKTOKEN_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODELS = {
    "mbert": "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
    "xlmr": "microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
}
