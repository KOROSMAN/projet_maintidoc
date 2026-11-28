import psycopg, requests

# 1) Postgres + pgvector
conn = psycopg.connect("postgresql://postgres:postgres@localhost:5432/maintidoc", autocommit=True)
conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
print("pgvector version :", conn.execute(
    "SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0])

# Petit test de similarité : <-> = distance euclidienne entre vecteurs
d = conn.execute("SELECT '[1,2,3]'::vector <-> '[1,2,4]'::vector").fetchone()[0]
print("Distance entre [1,2,3] et [1,2,4] :", d)

# 2) Ollama
r = requests.post("http://localhost:11434/api/generate",
                  json={"model": "qwen2.5:7b", "prompt": "Dis bonjour en une phrase.", "stream": False})
print("Qwen répond :", r.json()["response"])