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

data = {"instances": TimeSeries.from_series(df)['occupancy_percentage']}
print(TimeSeries.from_series(df)['occupancy_percentage'])

# Convert data to JSON
json_data = data #json.dumps(data)

# Send the POST request to the model server
response = requests.post(url, data=json_data)
print(response)

# Check if the request was successful
if response.status_code == 200:
    # Get the prediction result
    prediction = response.json()
    print("Prediction:", prediction)
else:
    print("Error:", response.status_code, response.text)
