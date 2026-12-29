"""
database.py - Armazenamento local em SQLite.

Tabelas:
    samples   -> amostras de sinais cadastradas pelo usuário (landmarks normalizados)
    settings  -> configurações do programa (chave/valor em JSON)
    history   -> histórico de palavras e frases formadas
    metrics   -> precisão estimada de cada sinal após o último treinamento

As amostras guardam os pontos da mão já normalizados (e não o vetor final de
características). Assim, se a extração de características evoluir no futuro,
basta re-treinar: nenhum dado precisa ser capturado de novo.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np

from config import DB_PATH, DEFAULT_SETTINGS


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Database:
    """Acesso thread-safe ao banco SQLite do aplicativo."""

    def __init__(self, path: Path = DB_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # check_same_thread=False: o banco é usado pela interface e pela
        # thread de treinamento; o acesso é serializado pelo self._lock.
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._create_tables()

    # ------------------------------------------------------------------ setup
    def _create_tables(self) -> None:
        with self._lock, self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS samples (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    label       TEXT    NOT NULL,
                    landmarks   TEXT    NOT NULL,   -- JSON: 21 x 3 normalizados
                    motion      TEXT    NOT NULL,   -- JSON: vetor de movimento
                    handedness  TEXT,               -- 'Right' / 'Left'
                    session_id  TEXT,               -- agrupa amostras de uma captura
                    created_at  TEXT    NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_samples_label ON samples(label);

                CREATE TABLE IF NOT EXISTS settings (
                    key   TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS history (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind       TEXT NOT NULL,       -- 'frase' ou 'palavra'
                    text       TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS metrics (
                    label        TEXT PRIMARY KEY,
                    accuracy     REAL,
                    n_samples    INTEGER,
                    confused_with TEXT,
                    updated_at   TEXT
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ---------------------------------------------------------------- samples
    def add_samples(
        self,
        label: str,
        samples: Iterable[tuple[np.ndarray, np.ndarray, str]],
        session_id: str | None = None,
    ) -> int:
        """Grava várias amostras (landmarks, motion, handedness) de uma vez."""
        label = label.strip().upper()
        session_id = session_id or datetime.now().strftime("%Y%m%d%H%M%S%f")
        created = _now()
        rows = [
            (
                label,
                json.dumps(np.round(np.asarray(lm, dtype=float), 5).tolist()),
                json.dumps(np.round(np.asarray(mv, dtype=float), 5).tolist()),
                hand,
                session_id,
                created,
            )
            for lm, mv, hand in samples
        ]
        with self._lock, self.conn:
            self.conn.executemany(
                "INSERT INTO samples(label, landmarks, motion, handedness, session_id, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
        return len(rows)

    def get_samples(self, label: str | None = None) -> list[dict]:
        """Retorna as amostras (todas ou de um sinal) já decodificadas."""
        sql = "SELECT * FROM samples"
        params: tuple = ()
        if label is not None:
            sql += " WHERE label = ?"
            params = (label,)
        sql += " ORDER BY label, id"
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [
            {
                "id": r["id"],
                "label": r["label"],
                "landmarks": np.array(json.loads(r["landmarks"]), dtype=np.float32),
                "motion": np.array(json.loads(r["motion"]), dtype=np.float32),
                "handedness": r["handedness"],
                "session_id": r["session_id"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def list_samples_meta(self, label: str) -> list[dict]:
        """Lista leve (sem decodificar os pontos) para exibir na tabela."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, handedness, session_id, created_at FROM samples"
                " WHERE label = ? ORDER BY id",
                (label,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_sample(self, sample_id: int) -> dict | None:
        with self._lock:
            r = self.conn.execute("SELECT * FROM samples WHERE id = ?", (sample_id,)).fetchone()
        if r is None:
            return None
        return {
            "id": r["id"],
            "label": r["label"],
            "landmarks": np.array(json.loads(r["landmarks"]), dtype=np.float32),
            "motion": np.array(json.loads(r["motion"]), dtype=np.float32),
            "handedness": r["handedness"],
            "created_at": r["created_at"],
        }

    def count_by_label(self) -> dict[str, dict]:
        """{label: {'count': n, 'last': data_ultima_amostra}}"""
        with self._lock:
            rows = self.conn.execute(
                "SELECT label, COUNT(*) AS n, MAX(created_at) AS last"
                " FROM samples GROUP BY label ORDER BY label"
            ).fetchall()
        return {r["label"]: {"count": r["n"], "last": r["last"]} for r in rows}

    def delete_samples(self, ids: Iterable[int]) -> int:
        ids = list(ids)
        if not ids:
            return 0
        with self._lock, self.conn:
            cur = self.conn.executemany("DELETE FROM samples WHERE id = ?", [(i,) for i in ids])
        return cur.rowcount if cur.rowcount >= 0 else len(ids)

    def delete_label(self, label: str) -> int:
        with self._lock, self.conn:
            cur = self.conn.execute("DELETE FROM samples WHERE label = ?", (label,))
            self.conn.execute("DELETE FROM metrics WHERE label = ?", (label,))
        return cur.rowcount

    # --------------------------------------------------------------- settings
    def get_settings(self) -> dict:
        """Configurações salvas mescladas com os valores padrão."""
        settings = dict(DEFAULT_SETTINGS)
        with self._lock:
            rows = self.conn.execute("SELECT key, value FROM settings").fetchall()
        for r in rows:
            try:
                settings[r["key"]] = json.loads(r["value"])
            except (TypeError, ValueError):
                pass
        return settings

    def save_settings(self, values: dict) -> None:
        with self._lock, self.conn:
            self.conn.executemany(
                "INSERT INTO settings(key, value) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [(k, json.dumps(v)) for k, v in values.items()],
            )

    # ---------------------------------------------------------------- history
    def add_history(self, kind: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO history(kind, text, created_at) VALUES (?, ?, ?)",
                (kind, text, _now()),
            )

    def get_history(self, kind: str, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, text, created_at FROM history WHERE kind = ?"
                " ORDER BY id DESC LIMIT ?",
                (kind, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_history(self, kind: str | None = None) -> None:
        with self._lock, self.conn:
            if kind:
                self.conn.execute("DELETE FROM history WHERE kind = ?", (kind,))
            else:
                self.conn.execute("DELETE FROM history")

    # ---------------------------------------------------------------- metrics
    def save_metrics(self, per_label: dict[str, dict]) -> None:
        """per_label = {label: {'accuracy': float|None, 'n_samples': int, 'confused_with': str}}"""
        now = _now()
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM metrics")
            self.conn.executemany(
                "INSERT INTO metrics(label, accuracy, n_samples, confused_with, updated_at)"
                " VALUES (?, ?, ?, ?, ?)",
                [
                    (lbl, m.get("accuracy"), m.get("n_samples"), m.get("confused_with", ""), now)
                    for lbl, m in per_label.items()
                ],
            )

    def get_metrics(self) -> dict[str, dict]:
        with self._lock:
            rows = self.conn.execute("SELECT * FROM metrics").fetchall()
        return {r["label"]: dict(r) for r in rows}
