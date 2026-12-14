"""统一配置：API 密钥只从环境变量或项目根目录的 .env 读取，代码与仓库中不保存任何密钥。

.env 采用 KEY=VALUE 每行一条（见 .env.example）。未配置的密钥返回空字符串，
因此仅做离线分析（analyze_batch.py / make_figures*.py）时无需任何密钥。
"""
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "实验数据"

# 代码内部使用的通道名 -> 环境变量名
ENV_NAMES = {
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen": "QWEN_API_KEY",
    "kimi": "KIMI_API_KEY",
    "zhipu": "ZHIPU_API_KEY",
    "minimax": "MINIMAX_API_KEY",
    "bai": "BAI_API_KEY",  # 海外模型所用的第三方聚合接口
    "siliconflow": "SILICONFLOW_API_KEY",
}


def _read_dotenv():
    f = ROOT / ".env"
    out = {}
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip("'\"")
    return out


class _Keys(dict):
    def __missing__(self, key):
        return ""


_env_file = _read_dotenv()
KEYS = _Keys({k: os.environ.get(v) or _env_file.get(v, "") for k, v in ENV_NAMES.items()})

ENDPOINTS = {
    "siliconflow": "https://api.siliconflow.cn/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "kimi": "https://api.moonshot.cn/v1",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4",
    "bai": "https://api.b.ai/v1",
    "minimax": "https://api.minimaxi.com/v1",
}
