import io
import logging
import os
from typing import Dict, Union

import joblib
import numpy as np
from kserve import InferRequest, Model, ModelServer
from kserve.errors import InvalidInput
from minio import Minio

import pandas as pd
from darts import TimeSeries
from darts.models import RegressionModel

logging.basicConfig(level=logging.INFO)

MINIO_ACCESS_KEY = os.environ['MINIO_ACCESS_KEY']
MINIO_SECRET_ACCESS_KEY = os.environ['MINIO_SECRET_ACCESS_KEY']
MINIO_API_URL = os.environ['MINIO_API_URL']
MINIO_BUCKET = os.environ['MINIO_BUCKET']
MODEL_PATH = os.environ['MODEL_PATH']
DATA_PATH = 'M0_2022_Garage_Kurhaus_testset.csv'

"""
QUESTIONS:

1) installing Darts: !pip3 install darts

                     *we might need to do this as well:
                     !pip3 uninstall statsmodels -yes
                     !pip3 install numpy scipy patsy pandas
                     !pip3 install statsmodels

2) how to set the os paths here?
e.g., DATA_PATH = os.environ['DATA_PATH']
 * in the prev meeting:  kserver_request: line 45 data = {instances: …}?? which file?
 * Kserve_request.py is where we put our usename and password to test the process and
   merge the branch for staging and modify the name of the name of the model and then run it
 * Kservere_model_ndpoint … model_example should be change to the name of the model



class ParkingModel(Model):
    """
    TODO
    """

    def __init__(self, name: str):
        super().__init__(name)
        self.ready = False
        self.model = None
        self.minio_client = Minio(MINIO_API_URL, access_key=MINIO_ACCESS_KEY, secret_key=MINIO_SECRET_ACCESS_KEY)

    def load_data():
        """
        load the preprocesses data from MINIO
        """

        df = pd.read_csv(DATA_PATH)

        for col in df.columns:
            if col != "timestamp":
                df[col] = df[col].values.astype(float)
            else:
                df[col] = pd.to_datetime(df[col])

        df = df.set_index("timestamp")

        return TimeSeries.from_series(df)['occupancy_percentage']

    def load(self):
        """
        Loads the model from the object storage.
        """
        logging.info("Loading the model ...")
        # response = self.minio_client.get_object(MINIO_BUCKET, MODEL_PATH)
        # with io.BytesIO(response.data) as f:
        #     self.model = RegressionModel.load(str(f))
        self.model = RegressionModel.load('M0_2022_Garage_Kurhaus.pkl')
        self.model._output_chunk_shift = 1 * 24 * 7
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
