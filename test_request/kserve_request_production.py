import json
import logging
import os

import requests
from bs4 import BeautifulSoup

import pandas as pd
from darts import TimeSeries

logging.basicConfig(level=logging.INFO)

################################
## DEFINE USERNAME & PASSWORD ##
################################
EMERALDS_TOKEN_URL = "https://emeralds-token.apps.emeralds.ari-aidata.eu"
KUBEFLOW_ENDPOINT = "https://kubeflow.emeralds.ari-aidata.eu"
KSERVE_MODEL_ENDPOINT = "https://parking-model.models.kubeflow.emeralds.ari-aidata.eu/v1/models/parking-model:predict"
MLOPS_PLATFORM_USERNAME_PRODUCTION = os.environ['MLOPS_PLATFORM_USERNAME_PRODUCTION']
MLOPS_PLATFORM_PASSWORD_PRODUCTION = os.environ['MLOPS_PLATFORM_PASSWORD_PRODUCTION']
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
df = pd.read_csv(DATA_PATH)

for col in df.columns:
    if col != "timestamp":
        df[col] = df[col].values.astype(float)
    else:
        df[col] = pd.to_datetime(df[col])

df = df.set_index("timestamp")

data = {"instances": TimeSeries.from_series(df)['occupancy_percentage']}

logging.info(f'Kserve endpoint: {KSERVE_MODEL_ENDPOINT}')

resp = requests.post(
    KSERVE_MODEL_ENDPOINT,
    data=json.dumps(data),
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
