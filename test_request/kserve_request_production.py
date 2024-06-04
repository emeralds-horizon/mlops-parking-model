import json
import logging
import os

import requests
from bs4 import BeautifulSoup
import pandas as pd
from minio import Minio
import io

logging.basicConfig(level=logging.INFO)

################################
## DEFINE USERNAME & PASSWORD ##
################################
EMERALDS_TOKEN_URL = "https://emeralds-token.apps.emeralds.ari-aidata.eu"
KUBEFLOW_ENDPOINT = "https://kubeflow.emeralds.ari-aidata.eu"
KSERVE_MODEL_ENDPOINT = "https://parking-model.models.kubeflow.emeralds.ari-aidata.eu/v1/models/parking-model:predict"
MLOPS_PLATFORM_USERNAME_PRODUCTION = os.environ['MLOPS_PLATFORM_USERNAME_PRODUCTION']
MLOPS_PLATFORM_PASSWORD_PRODUCTION = os.environ['MLOPS_PLATFORM_PASSWORD_PRODUCTION']

# minio access
MINIO_ACCESS_KEY = os.environ['MINIO_ACCESS_KEY']
MINIO_SECRET_ACCESS_KEY = os.environ['MINIO_SECRET_ACCESS_KEY']
MINIO_API_URL = os.environ['MINIO_API_URL']
MINIO_BUCKET = os.environ['MINIO_BUCKET']
DATA_PATH = os.environ['DATA_PATH']

###################################################
#### REQUEST KEYCLOAK TOKEN (DO NOT CHANGE IT) ####
###################################################
data = {
    "username": MLOPS_PLATFORM_USERNAME_PRODUCTION,
    "password": MLOPS_PLATFORM_PASSWORD_PRODUCTION,
}

response = requests.post(EMERALDS_TOKEN_URL, data=data)
if response.status_code != 200:
    raise Exception(f'Error {response.status_code}. {response.json()["detail"]}')
access_token = response.json()['access_token']

#####################################################
# GET AUTHSERVICE_SESSION COOKIE (DO NOT CHANGE IT) #
#####################################################
with requests.Session() as s:

    resp = s.get(KUBEFLOW_ENDPOINT, allow_redirects=True)
    resp = s.get(resp.url)
    logging.info(resp)

    login_form = BeautifulSoup(resp.text, features="html.parser").findAll(attrs={'id': 'kc-form-login'})[0]
    post_url = login_form.get('action')

    credentials = {
        "username": MLOPS_PLATFORM_USERNAME_PRODUCTION,
        "password": MLOPS_PLATFORM_PASSWORD_PRODUCTION,
    }

    resp = s.post(post_url, data=credentials)
    cookies = {c.name: c.value for c in s.cookies}

    logging.info(f'Token auth response: {resp}')

#############################################
# INFERENCE (CHANGE THIS BLOCK AS YOU WISH) #
#############################################
# Load data from the Minio API
logging.info('Obtaining MinIO test data ...')
minio_client = Minio(MINIO_API_URL, access_key=MINIO_ACCESS_KEY, secret_key=MINIO_SECRET_ACCESS_KEY)
response = minio_client.get_object(MINIO_BUCKET, DATA_PATH)
with io.BytesIO(response.data) as f:
    df = pd.read_csv(f)

logging.info('Pre-processing data')
for col in df.columns:
    if col != "timestamp":
        df[col] = df[col].values.astype(float)
    else:
        df[col] = pd.to_datetime(df[col])

df = df.set_index("timestamp")

df.index = df.index.to_series().dt.strftime('%Y-%m-%dT%H:%M:%S')

data = {"instances": df.reset_index().to_dict(orient='records')}

# Convert data to JSON
json_data = json.dumps(data)

logging.info(f'Kserve endpoint: {KSERVE_MODEL_ENDPOINT}')

resp = requests.post(
    KSERVE_MODEL_ENDPOINT,
    data=json_data,
    headers={
        'Authorization': f'Bearer {access_token}',
        'Cookie': f'authservice_session={cookies["authservice_session"]}',
    },
)
try:
    resp.raise_for_status()  # Raise an exception for 4xx and 5xx status codes
    logging.info("URL check successful.")
    logging.info(resp.text)
except Exception as e:
    logging.error(f"Error checking URL: {e}")
    exit(1)  # Exit the script with a non-zero exit code
