import sqlite3
import json
import os

DB_PATH = os.path.join(os.path.dirname(__file__), 'data', 'diagnosis.db')


def init_db():
    os.makedirs(os.path.join(os.path.dirname(__file__), 'data'), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
    CREATE TABLE IF NOT EXISTS diagnoses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        payload TEXT
    )
    ''')
    conn.commit()
    conn.close()


def save_diagnosis(payload: dict):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('INSERT INTO diagnoses (payload) VALUES (?)', (json.dumps(payload),))
    conn.commit()
    rowid = c.lastrowid
    conn.close()
    return rowid


def get_history(limit=100):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT id, timestamp, payload FROM diagnoses ORDER BY id DESC LIMIT ?', (limit,))
    rows = c.fetchall()
    conn.close()
    result = []
    for r in rows:
        result.append({'id': r[0], 'timestamp': r[1], 'payload': json.loads(r[2])})
    return result
