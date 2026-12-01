# WEBench executor: runs the task's networks (rules 5.6). Library versions are those of the machine on which the WEBench sessions
# were graded (with PyTorch, which this task's code imports).
FROM python:3.10.12-slim
RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.15.3 pillow==11.3.0 scikit-learn==1.7.2 pandas==2.3.3 pyarrow==21.0.0
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch==2.8.0
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
COPY package /opt/package
COPY adapters.py server.py session.json /opt/executor/
ENV WEBENCH_PACKAGE=/opt/package WEBENCH_STATE=/state
CMD ["python3", "/opt/executor/server.py"]
