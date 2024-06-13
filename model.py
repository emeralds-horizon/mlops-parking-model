import io
import logging
import os
from typing import Dict, Union

import numpy as np
from kserve import InferRequest, Model, ModelServer
from kserve.errors import InvalidInput
from minio import Minio

import pandas as pd
from darts.models import RegressionModel

logging.basicConfig(level=logging.INFO)

MINIO_ACCESS_KEY = os.environ['MINIO_ACCESS_KEY']
MINIO_SECRET_ACCESS_KEY = os.environ['MINIO_SECRET_ACCESS_KEY']
MINIO_API_URL = os.environ['MINIO_API_URL']
MINIO_BUCKET = os.environ['MINIO_BUCKET']
MODEL_PATH = os.environ['MODEL_PATH']
DATA_PATH = os.environ['DATA_PATH']

class ParkingModel(Model):
    """
    TODO
    """

    def __init__(self, name: str):
        super().__init__(name)
        self.ready = False
        self.model = None
        self.minio_client = Minio(MINIO_API_URL, access_key=MINIO_ACCESS_KEY, secret_key=MINIO_SECRET_ACCESS_KEY)

    def load(self):
        """
        Loads the model from the object storage.
        """
        response = self.minio_client.get_object(MINIO_BUCKET, MODEL_PATH)
        with io.BytesIO(response.data) as f:
            print("ANA"+f)
            #self.model = joblib.load(f)
        self.ready = True

    def preprocess(self, payload: Union[Dict, InferRequest], headers: Dict[str, str] = None) -> np.ndarray:
        if isinstance(payload, Dict) and "garage" in payload:
            logging.info("Inference request: %s", str(payload))
            inputs = payload["garage"]
            #inputs = np.array(inputs)
            return inputs
        else:
            raise InvalidInput(
                "Invalid payload. Payload example: {'garage': 'Garage Kurhaus (Den Haag)'}"
            )

    def predict(self, request: Union[Dict, InferRequest], headers: Dict[str, str] = None) -> Dict:
        """
        Makes predictions based on the input request.

        Args:
            request: The input garage name 

        Returns:
            Dict: A dictionary containing the 'prediction' field with the predicted value.

        """
        from datetime import datetime, timedelta

        if request == "Garage Kurhaus (Den Haag)":
            t = np.arange(datetime.now(), datetime.now()+timedelta(days=7), timedelta(hours=1)).astype(datetime)
            x = np.random.rand(len(t))
            result = np.stack((t, x), axis=-1)
        else:
            result = f"No predition possible for {request}"
        return {"prediction": result}


if __name__ == "__main__":
    # run the inference service
    logging.info("Starting Kserve inference service v7 05/02 12:23")
    model = ParkingModel("parking-model")
    model.load()
    ModelServer().start([model])