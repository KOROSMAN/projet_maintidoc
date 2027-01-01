# Une seule image pour les quatre programmes de MaintiDoc : serveur MCP, API, interface web et bot.
# docker-compose.yml choisit lequel lancer.
FROM python:3.14-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HOME=/cache/huggingface

# Les dépendances d'abord : elles ne sont réinstallées que si ces deux fichiers changent.
# versions.txt fixe la version exacte de chaque paquet ; l'index de PyTorch fournit la version processeur, bien plus légère.
COPY requirements.txt versions.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c versions.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY *.py ./

# Programme lancé sans droits d'administrateur
RUN useradd --create-home maintidoc && mkdir -p /cache/huggingface && chown -R maintidoc /cache
USER maintidoc
