FROM python@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df
# WEB oracle sidecar: holds the private instance bank (and the private dataset files) and serves metered forward evaluations.
RUN pip install --no-cache-dir numpy==2.5.4
COPY runtime /opt/webench
COPY private /opt/oracle/private
COPY data /opt/oracle/data
ENV PYTHONPATH=/opt/webench
ENV WEB_HUNT_DATA=/opt/oracle/data
RUN mkdir -p /opt/oracle/state
EXPOSE 8000
CMD ["python3", "-m", "weight_hunt.harbor.oracle_server"]
