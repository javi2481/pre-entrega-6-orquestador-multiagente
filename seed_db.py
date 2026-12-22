"""Crea la base SQLite de la tienda que consultan las herramientas del agente.

Lee:  nada (los datos de prueba estan en este archivo)
Deja: data/tienda.db con las tablas clientes, pedidos e items
Se puede correr las veces que se quiera: borra y vuelve a cargar todo.

    python seed_db.py

Los datos estan pensados para la demo de la consigna:
- Ana Lopez (102) tiene 3 pedidos por $14.500, el ejemplo de la consigna.
- Hay dos clientes "Garcia" (103 y 104), para que el agente tenga que pedir aclaracion.
- Carlos Garcia (103) tiene 3 pedidos y el ultimo esta cancelado: el agente tiene que
  aclarar que no suma al total, y con memoria se puede seguir con "¿y el anterior?".
- Lucia Fernandez (105) no tiene pedidos.
"""

import os
import sqlite3
from pathlib import Path

DB_PATH = Path(os.getenv("TIENDA_DB", Path(__file__).parent / "data" / "tienda.db"))

SCHEMA = """
DROP TABLE IF EXISTS items;
DROP TABLE IF EXISTS pedidos;
DROP TABLE IF EXISTS clientes;

CREATE TABLE clientes (
    id     INTEGER PRIMARY KEY,
    nombre TEXT NOT NULL
);

CREATE TABLE pedidos (
    id         INTEGER PRIMARY KEY,
    cliente_id INTEGER NOT NULL REFERENCES clientes(id),
    fecha      TEXT NOT NULL,  -- ISO 8601 (AAAA-MM-DD), asi ordena bien como texto
    estado     TEXT NOT NULL
);

CREATE TABLE items (
    pedido_id       INTEGER NOT NULL REFERENCES pedidos(id),
    producto        TEXT NOT NULL,
    cantidad        INTEGER NOT NULL,
    precio_unitario INTEGER NOT NULL  -- en pesos, sin decimales
);
"""

CLIENTES = [
    (101, "Juan Pérez"),
    (102, "Ana López"),
    (103, "Carlos García"),
    (104, "Marta García"),
    (105, "Lucía Fernández"),
]

PEDIDOS = [
    (1001, 101, "2026-08-15", "entregado"),
    (1002, 102, "2026-09-10", "entregado"),
    (1003, 102, "2026-11-20", "en camino"),
    (1004, 103, "2026-10-12", "entregado"),
    (1005, 102, "2026-10-05", "entregado"),
    (1006, 104, "2026-11-02", "pendiente"),
    (1007, 103, "2026-07-03", "entregado"),
    (1008, 103, "2026-11-25", "cancelado"),
]

ITEMS = [
    (1001, "Auriculares bluetooth", 1, 6000),
    (1001, "Cable USB-C", 2, 800),
    (1002, "Mouse inalámbrico", 1, 2500),
    (1002, "Pad para mouse", 1, 1500),
    (1003, "Teclado mecánico", 1, 5500),
    (1003, "Soporte para notebook", 1, 1500),
    (1004, "Monitor 24 pulgadas", 1, 95000),
    (1005, "Cable USB-C", 2, 800),
    (1005, "Hub USB", 1, 1900),
    (1006, "Webcam HD", 1, 12000),
    (1006, "Micrófono USB", 1, 18000),
    (1007, "Silla ergonómica", 1, 45000),
    (1008, "Parlante bluetooth", 1, 15000),
]


def create_database(path: Path = DB_PATH) -> None:
    """Crea (o recrea) la base en `path` con los datos de prueba."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO clientes VALUES (?, ?)", CLIENTES)
    conn.executemany("INSERT INTO pedidos VALUES (?, ?, ?, ?)", PEDIDOS)
    conn.executemany("INSERT INTO items VALUES (?, ?, ?, ?)", ITEMS)
    conn.commit()
    conn.close()


if __name__ == "__main__":
    if DB_PATH.exists():
        raise SystemExit("Ya existe una base. No se sobreescribe.")
    create_database()
    print(f"Base creada en {DB_PATH}")
    print(f"{len(CLIENTES)} clientes, {len(PEDIDOS)} pedidos, {len(ITEMS)} items")
