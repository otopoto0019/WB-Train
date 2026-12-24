import os

def _setting(key, default):
    value = int(os.environ.get(key, str(default)))
    if value < 0:
        raise ValueError(f"{key} は0以上で指定してください")
    return value
