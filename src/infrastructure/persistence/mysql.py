from typing import Optional
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


class MySQLSessionFactory:
    def __init__(self, url: str) -> None:
        self.url = url
        self.engine = create_engine(url, pool_pre_ping=True)
        self.Session = sessionmaker(bind=self.engine)

    def get(self):
        return self.Session()
