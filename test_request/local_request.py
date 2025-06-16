import json
import requests

# URL of the model prediction endpoint
url = "http://localhost:8080/v1/models/parking-model:predict"

# Data to be sent for prediction
GARAGE_NAMES = ['Garage Kurhaus (Den Haag)', 'Garage Nieuwe Parklaan (Den Haag)', 'Garage Strand (Den Haag)',
                'Garage Kurhaus (Den Haag) - 15min', 'Garage Nieuwe Parklaan (Den Haag) - 15min', 'Garage Strand (Den Haag) - 15min'
                ]
data = {"garage": GARAGE_NAMES[4]}

# Convert data to JSON
json_data = json.dumps(data)

# Send the POST request to the model server
response = requests.post(url, data=json_data)

# Check if the request was successful
if response.status_code == 200:
    # Get the prediction result
    prediction = response.json()
    print("Prediction:", prediction)
else:
    print("Error:", response.status_code, response.text)
