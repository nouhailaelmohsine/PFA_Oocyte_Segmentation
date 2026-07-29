from datetime import datetime, timedelta
from jose import jwt

SECRET_KEY = "pfa_oocyte_secret_key"
ALGORITHM = "HS256"

USERNAME = "admin"
PASSWORD = "admin123"


def create_access_token(data: dict):
    to_encode = data.copy()

    expire = datetime.utcnow() + timedelta(hours=2)

    to_encode.update({"exp": expire})

    return jwt.encode(
        to_encode,
        SECRET_KEY,
        algorithm=ALGORITHM
    )