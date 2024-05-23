from minio import Minio
from mlops_keys import MINIO_ACCESS_KEY, MINIO_SECRET_ACCESS_KEY

MINIO_API_URL="minio-api.apps.emeralds.ari-aidata.eu"
MINIO_BUCKET_NAME="public"

MINIO_CLIENT = Minio(
    MINIO_API_URL,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_ACCESS_KEY
)