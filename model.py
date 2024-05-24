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


3) how to make sure that I prediction is acessing my preprocessed data?
4) In general, how to do the preprocessing: maybe we should give the preprocessed_script to argaleo?
5) how does it look like on the API?

Some more questions regarding VFL in MLOPs? -- Jose

"""

class Kurhaus(Model):
    """
    A test version for the Kurhaus parking prediction using Darts library.

    Args:
        name (str): The name of the inference service.

    Attributes:
        model: Darts model.

    Methods:
        load(): Loads the model from the object storage.
        predict(request: Dict) -> Dict: Makes predictions based on the input request.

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
        # response = self.minio_client.get_object(MINIO_BUCKET, MODEL_PATH)
        # print(response.data)
        # with io.BytesIO(response.data) as f:
        #     self.model = RegressionModel.load(f)
        self.model = RegressionModel.load('M0_2022_Garage_Kurhaus.pkl')
        self.ready = True

    # def preprocess(self, payload: Union[Dict, InferRequest], headers: Dict[str, str] = None) -> np.ndarray:
    #     if isinstance(payload, Dict) and "instances" in payload:
    #         logging.info("Inference request: %s", str(payload))
    #         inputs = payload["instances"]
    #         inputs = np.array(inputs)
    #         return inputs
    #     else:
    #         raise InvalidInput(
    #             "Invalid payload. Payload example: {'instances': [[6.8,  2.8,  4.8,  1.4], [1, 1, 1, 1]]}"
    #         )

    def predict(self, request: Dict, headers: Dict = None) -> Dict:
        """
        Makes predictions based on the input request.

        Args:
            request (Dict): The input request containing 'instances' field.

        Returns:
            Dict: A dictionary containing the 'prediction' field with the predicted value.

        """
        data = request['instances']
        df = pd.DataFrame(data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        logging.info(df.head())
        series = TimeSeries.from_series(df)['occupancy_percentage']
        logging.info(series)
        result = self.model.predict(series=series, n=10) #1 * 7 * 24

        return {"predictions": result.values().tolist()}


if __name__ == "__main__":
    # run the inference service
    logging.info("Starting Kserve inference service v7 05/02 12:23")

    model = Kurhaus("parking-model")
    model.load()
    ModelServer().start([model])
