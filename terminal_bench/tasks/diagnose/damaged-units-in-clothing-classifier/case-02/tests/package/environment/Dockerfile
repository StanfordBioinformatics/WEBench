FROM python@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df
# WEB approximate-tier agent environment: Python + NumPy, the recipe interpreter, public bundle and tools.
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates git jq nodejs npm ripgrep && rm -rf /var/lib/apt/lists/*
RUN bash -c 'curl -fsSL -o /tmp/nvm.sh https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh && bash /tmp/nvm.sh && export NVM_DIR=/root/.nvm && . /root/.nvm/nvm.sh && nvm install 22 && nvm alias default 22 && npm install -g @openai/codex@latest && codex --version'
RUN pip install --no-cache-dir numpy==2.5.4
COPY runtime_agent /opt/webench
ENV PYTHONPATH=/opt/webench
ENV WEB_ORACLE_URL=http://localhost:8000
COPY public /app/public
RUN printf '#!/bin/sh\nexec python3 /opt/webench/hunt_tools/forward.py "$@"\n' > /usr/local/bin/forward \
 && printf '#!/bin/sh\nexec python3 /opt/webench/weight_hunt/harbor/check_recipe.py "$@"\n' > /usr/local/bin/check_recipe \
 && chmod +x /usr/local/bin/forward /usr/local/bin/check_recipe \
 && mkdir -p /app/submission /logs/verifier
WORKDIR /app
