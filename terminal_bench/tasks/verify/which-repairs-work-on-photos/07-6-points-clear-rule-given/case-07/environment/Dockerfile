# WEBench solver container (rules 5.6): the solver's programs run here. It holds only what the solver
# may see: the task's public arrays, the exact task statement and two client commands. Networks run in the
# separate 'executor' container; the hidden test is in the separate verifier container.
FROM python:3.12.14-slim
RUN pip install --no-cache-dir numpy==2.5.4 scipy==1.18.1 sympy==1.14.0 networkx==3.7 mpmath==1.3.0
RUN useradd --create-home --uid 1000 solver && mkdir -p /work && chown solver:solver /work
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
    PYTHONDONTWRITEBYTECODE=1 WEBENCH_EXECUTOR=http://executor:8765
COPY webench /opt/webench
RUN mkdir -p /opt/webench/run && chmod -R a+rX,go-w /opt/webench && chmod 1777 /opt/webench/run \
 && cp /opt/webench/public.npz /work/_public.npz && chown solver:solver /work/_public.npz \
 && printf '#!/bin/sh\nexec python3 /opt/webench/bin/webench_client.py execute "$@"\n' > /usr/local/bin/webench-execute \
 && printf '#!/bin/sh\nexec python3 /opt/webench/bin/webench_client.py check "$@"\n' > /usr/local/bin/webench-check \
 && chmod 755 /usr/local/bin/webench-execute /usr/local/bin/webench-check
WORKDIR /work
