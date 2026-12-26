"""每次启动读取本次账号配置，避免生成脚本保留旧账号。"""

import json
import os
from pathlib import Path
import re
import sys


BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "configs" / "config.json"


def load_script_config(account_index, config_path=None):
    if account_index not in (1, 2):
        raise ValueError("账号序号只能是 1 或 2")
    path = Path(config_path) if config_path is not None else CONFIG_PATH
    try:
        source = os.environ.get("SEAT_CONFIG_JSON") if config_path is None else None
        data = json.loads(source or path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取配置文件 {path}，请检查文件及 JSON 格式") from exc
    if not isinstance(data, dict):
        raise ValueError("config.json 的最外层必须是 JSON 对象")

    fields = {
        "account": f"your_account{account_index}",
        "password": f"your_password{account_index}",
        "start_time": f"start_time{account_index}",
        "end_time": f"end_time{account_index}",
        "campus": "your_campus",
        "room": "your_preferroom",
        "seat": "your_prefersit",
    }
    config = {}
    for name, key in fields.items():
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"配置字段 {key} 必须填写非空字符串")
        config[name] = value if name == "password" else value.strip()

    for name in ("start_time", "end_time"):
        if not re.fullmatch(r"(?:0[89]|1[0-9]|2[0-2]):00", config[name]):
            raise ValueError(f"{fields[name]} 必须是 08:00 至 22:00 之间的整点时间")
    if config["start_time"] >= config["end_time"]:
        raise ValueError(f"start_time{account_index} 必须早于 end_time{account_index}")
    return config


def initialize_script(account_index, is_main):
    if is_main:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    try:
        config = load_script_config(account_index)
    except ValueError as exc:
        if not is_main:
            raise
        print(f"配置错误：{exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc

    if is_main:
        account = config["account"]
        masked = "*" * len(account) if len(account) <= 4 else account[:2] + "***" + account[-2:]
        from_secret = os.environ.pop("SEAT_CONFIG_JSON", None)
        if from_secret and os.environ.get("GITHUB_ACTIONS") == "true":
            for value in (account, config["password"]):
                if value != "0":
                    escaped = value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
                    print(f"::add-mask::{escaped}")
        print(f"script{account_index}.py 配置来源：{'SEAT_CONFIG_JSON' if from_secret else CONFIG_PATH}")
        print(f"账号{account_index}：{masked}；{config['campus']} / {config['room']} / {config['seat']}")
        print(f"预约时间：{config['start_time']}—{config['end_time']}")
        if account == "0":
            print(f"账号{account_index}未启用：your_account{account_index} 为占位值 0，请在 config.json 中填写账号。")
            raise SystemExit(0)
        if "--check-config" in sys.argv[1:]:
            print("配置检查通过，未启动浏览器。")
            raise SystemExit(0)
    return config
