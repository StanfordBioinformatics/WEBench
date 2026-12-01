FROM python@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df
RUN pip install --no-cache-dir numpy==2.5.4
COPY runtime /opt/runtime
COPY private /opt/oracle/private
COPY assets /opt/oracle/assets
ENV PYTHONPATH=/opt/runtime CROSSDOMAIN_ASSETS=/opt/oracle/assets
RUN mkdir -p /opt/oracle/state
CMD ["python3","-m","cross_domain_v1.oracle"]
