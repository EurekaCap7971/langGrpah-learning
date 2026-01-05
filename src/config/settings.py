import os


def getenv(key: str, default: str = "") -> str:
    val = os.getenv(key)
    if not val:
        return default
    return val


def mysql_url() -> str:
    user = getenv("MYSQL_USER")
    pwd = getenv("MYSQL_PASSWORD")
    host = getenv("MYSQL_HOST", "127.0.0.1")
    port = getenv("MYSQL_PORT", "3306")
    db = getenv("MYSQL_DB")
    if not user or not pwd or not db:
        return ""
    return f"mysql+pymysql://{user}:{pwd}@{host}:{port}/{db}"
