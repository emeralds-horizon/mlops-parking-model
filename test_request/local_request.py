import json

import requests
from darts import TimeSeries
import pandas as pd

# URL of the model prediction endpoint
url = "http://localhost:8080/v1/models/parking-model:predict"

# Data to be sent for prediction
data = {"garage": "Garage Kurhaus (Den Haag)"}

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
