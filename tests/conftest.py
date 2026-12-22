import pytest
import seed_db


@pytest.fixture(autouse=True)
def tienda(tmp_path, monkeypatch):
    db = tmp_path / "tienda.db"
    monkeypatch.setattr(seed_db, "DB_PATH", db)
    seed_db.create_database(db)
