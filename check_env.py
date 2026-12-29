import psycopg, requests

from config import QDRANT_URL

# 1) Qdrant (vecteurs) et PostgreSQL (tickets)
print("Qdrant version :", requests.get(QDRANT_URL, timeout=5).json()["version"])
conn = psycopg.connect("postgresql://postgres:postgres@localhost:5432/maintidoc", connect_timeout=5)
print("PostgreSQL version :", conn.execute("SHOW server_version").fetchone()[0])

# 2) Ollama
r = requests.post("http://localhost:11434/api/generate",
                  json={"model": "qwen2.5:7b", "prompt": "Dis bonjour en une phrase.", "stream": False})
print("Qwen répond :", r.json()["response"])