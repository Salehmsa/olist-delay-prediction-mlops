# Hugging Face Docker Space for the Olist delivery-delay API.
#
# Builds nothing itself: it starts from the image CI publishes on every
# green push to main (.github/workflows/ci.yml -> build-and-push), which
# already contains the code AND the real model pulled from DVC, verified by
# md5 before the build. Deploying a new model = push to main, then restart
# the Space (Settings -> Factory reboot) to pull the new :latest.
#
# Requirement: the GHCR package must be public so the Space can pull it
# (github.com/Salehmsa?tab=packages -> package -> Package settings ->
# Change visibility -> Public).
FROM ghcr.io/salehmsa/olist-delay-prediction-mlops:latest

# Single container, no separate MLflow server: the registry lives in a
# local SQLite file. scripts/register_if_needed.py registers the model
# baked into the image on first boot, then uvicorn serves it.
ENV MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db \
    RATE_LIMIT_PER_MINUTE=60

# Spaces route public traffic to port 7860 and run the container as
# UID 1000 - the same UID as the image's non-root `appuser`, so /app
# (mlflow.db, logs/) stays writable.
EXPOSE 7860

# The base image's HEALTHCHECK probes port 8000; this container listens on
# 7860, and Spaces does its own health checking.
HEALTHCHECK NONE

# API_KEYS is NOT set here on purpose: add it as a Space *secret*
# (Settings -> Variables and secrets). Without it the API starts with
# authentication OFF and logs a warning.
CMD ["sh", "-c", "python scripts/register_if_needed.py && exec uvicorn app.main:app --host 0.0.0.0 --port 7860"]
