from typing import Optional
from ...persistence.mysql import MySQLSessionFactory
from ....domain.models import KnowledgeDoc


class KnowledgeDocMySQL:
    def __init__(self, factory: MySQLSessionFactory) -> None:
        self.factory = factory

    def save(self, item: KnowledgeDoc) -> None:
        sess = self.factory.get()
        try:
            sess.execute(
                "INSERT INTO knowledge_docs(id,title,content,source,created_at) VALUES(%s,%s,%s,%s,%s)",
                (item.id, item.title, item.content, item.source, item.created_at),
            )
            sess.commit()
        finally:
            sess.close()

    def get(self, id: str) -> Optional[KnowledgeDoc]:
        sess = self.factory.get()
        try:
            cur = sess.execute(
                "SELECT id,title,content,source,created_at FROM knowledge_docs WHERE id=%s",
                (id,),
            )
            row = cur.fetchone()
            if not row:
                return None
            return KnowledgeDoc(id=row[0], title=row[1], content=row[2], source=row[3], created_at=row[4])
        finally:
            sess.close()
