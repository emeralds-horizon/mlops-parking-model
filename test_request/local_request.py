import json

import requests
from darts import TimeSeries
import pandas as pd

# URL of the model prediction endpoint
url = "http://localhost:8080/v1/models/parking-model:predict"

# Data to be sent for prediction
df = pd.read_csv('M0_2022_Garage_Kurhaus_testset.csv')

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

# Send the POST request to the model server
response = requests.post(url, data=json_data, headers={"Content-Type": "application/json"})
print(response)

# Check if the request was successful
if response.status_code == 200:
    # Get the prediction result
    prediction = response.json()
    print("Prediction:", prediction)
else:
    print("Error:", response.status_code, response.text)
