"""Owner-scoped document collections and grounded briefs."""

import sqlite3
from contextlib import closing, contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Iterator

from ..execution_context import private_data_file


class CollectionFile(BytesIO):
    def __init__(self, name: str, content: bytes):
        super().__init__(content)
        self.name = name


class DocumentLibrary:
    def __init__(self, path: Path = Path("logs/document-library.db")):
        self.path = private_data_file(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS collections (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS documents (
                    collection_id TEXT NOT NULL, position INTEGER NOT NULL,
                    name TEXT NOT NULL, content BLOB NOT NULL,
                    PRIMARY KEY (collection_id, position)
                );
                CREATE TABLE IF NOT EXISTS briefs (
                    id INTEGER PRIMARY KEY, collection_id TEXT NOT NULL,
                    question TEXT NOT NULL, answer TEXT NOT NULL
                );
                """)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    def save(self, name: str, files: list[CollectionFile]) -> str:
        name = name.strip()
        if not name or len(name) > 100 or not files or len(files) > 30:
            raise ValueError("Enter a collection name and select between 1 and 30 documents.")
        rows = [(file.name, file.getvalue()) for file in files]
        if sum(len(content) for _, content in rows) > 50_000_000:
            raise ValueError("A saved collection may contain up to 50 MB of documents.")
        digest = sha256(name.encode())
        for filename, content in rows:
            digest.update(sha256(filename.encode()).digest())
            digest.update(sha256(content).digest())
        collection_id = digest.hexdigest()
        with self._connection() as db:
            db.execute("INSERT OR IGNORE INTO collections VALUES (?, ?)", (collection_id, name))
            db.executemany(
                "INSERT OR IGNORE INTO documents VALUES (?, ?, ?, ?)",
                ((collection_id, position, filename, content) for position, (filename, content) in enumerate(rows)),
            )
        return collection_id

    def collections(self) -> dict[str, str]:
        with self._connection() as db:
            return dict(db.execute("SELECT id, name FROM collections ORDER BY name, id").fetchall())

    def files(self, collection_id: str) -> list[CollectionFile]:
        with self._connection() as db:
            rows = db.execute(
                "SELECT name, content FROM documents WHERE collection_id=? ORDER BY position", (collection_id,)
            )
            return [CollectionFile(filename, content) for filename, content in rows]

    def save_brief(self, collection_id: str, question: str, answer: str) -> None:
        with self._connection() as db:
            db.execute(
                "INSERT INTO briefs (collection_id, question, answer) SELECT id, ?, ? FROM collections WHERE id=?",
                (question, answer, collection_id),
            )

    def briefs(self, collection_id: str) -> list[tuple[int, str, str]]:
        with self._connection() as db:
            return db.execute(
                "SELECT id, question, answer FROM briefs WHERE collection_id=? ORDER BY id DESC LIMIT 50",
                (collection_id,),
            ).fetchall()

    def delete(self, collection_id: str) -> None:
        with self._connection() as db:
            db.execute("DELETE FROM briefs WHERE collection_id=?", (collection_id,))
            db.execute("DELETE FROM documents WHERE collection_id=?", (collection_id,))
            db.execute("DELETE FROM collections WHERE id=?", (collection_id,))
