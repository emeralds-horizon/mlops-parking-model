### VS Code model.py

import io
import logging
import os
from typing import Dict, Union


from kserve import InferRequest, Model, ModelServer
from kserve.errors import InvalidInput
from minio import Minio

import pandas as pd
import numpy as np
import joblib
import psycopg2
from darts import TimeSeries
from darts.utils.missing_values import fill_missing_values

logging.basicConfig(level=logging.INFO)

MINIO_ACCESS_KEY = os.environ['MINIO_ACCESS_KEY']
MINIO_SECRET_ACCESS_KEY = os.environ['MINIO_SECRET_ACCESS_KEY']
MINIO_API_URL = os.environ['MINIO_API_URL']
MINIO_BUCKET = os.environ['MINIO_BUCKET']
ARGALEO_PASS = os.environ['ARGALEO_PASS']

FREQUENCY='H'
FOLDER_PREFIX = 'uc1/'
MODEL_VERSION = '2024'

# Models
MODEL_PATH_KURHAUS = FOLDER_PREFIX + 'M_Kurhaus_{}.pkl'.format(MODEL_VERSION)
MODEL_PATH_PARKLAAN = FOLDER_PREFIX + 'M_Parklaan_{}.pkl'.format(MODEL_VERSION)
MODEL_PATH_STRAND = FOLDER_PREFIX + 'M_Strand_{}.pkl'.format(MODEL_VERSION)

MODEL_PATH_KURHAUS_15MIN = FOLDER_PREFIX + 'M_Kurhaus_{}_V15min.pkl'.format(MODEL_VERSION)
MODEL_PATH_PARKLAAN_15MIN = FOLDER_PREFIX + 'M_Parklaan_{}_V15min.pkl'.format(MODEL_VERSION)
MODEL_PATH_STRAND_15MIN = FOLDER_PREFIX + 'M_Strand_{}_V15min.pkl'.format(MODEL_VERSION)

# Data: have to watch out for the names
DATA_PATH_PARKING = FOLDER_PREFIX + 'parkingdata.csv'
DATA_PATH_EVENTS = FOLDER_PREFIX + 'TheHague_EventHolidayCalendar2021_2024.xlsx'
DATA_PATH_WEATHER = FOLDER_PREFIX + 'Weather_Scheveningen_2020-07-01_2023-07-25_hourly.json'

# Parking names
GARAGE_NAMES = {'Garage Kurhaus (Den Haag)': 0, 'Garage Nieuwe Parklaan (Den Haag)': 1, 'Garage Strand (Den Haag)': 2}

# DB parameters:
DB_PARAMS = {
    'database': 'mobility',
    'user': 'consumer',
    'password': ARGALEO_PASS,
    'host': 'c-digitwinlabs1.zrz5liyvusc3dk.postgres.cosmos.azure.com',
    'port': 5432,
    'sslmode': 'require',
}


class ParkingModel(Model):
    """
    Parking forecast class for Scheveningem parking occupancy prediction.
    At the moment the code only supports three parkings:
    'Garage Kurhaus (Den Haag)': 0,
    'Garage Nieuwe Parklaan (Den Haag)': 1,
    'Garage Strand (Den Haag)': 2

    Args:
        name (str): The name of the inference service.

    Attributes:
        model: Darts XGBoost regression model.

    Methods:
        load(): Loads the model from the object storage.
        predict(request: Dict) -> Dict: Makes predictions based on the input request.
    """

    def __init__(self, name: str):
        super().__init__(name)
        self.ready = False
        self.model = None
        self.model_list = []
        self.minio_client = Minio(MINIO_API_URL, access_key=MINIO_ACCESS_KEY, secret_key=MINIO_SECRET_ACCESS_KEY)

    def load_model(self, model_path):
        response = self.minio_client.get_object(MINIO_BUCKET, model_path)
        with io.BytesIO(response.data) as f:
            self.model_list.append(joblib.load(f))

    def load_events(self):
        response = self.minio_client.get_object(MINIO_BUCKET, DATA_PATH_EVENTS).read()
        df = pd.read_excel(response)

        df['Start date'] = pd.to_datetime(df['Start date'])
        df['End date'] = pd.to_datetime(df['End date'])
        df["Name"] = df["Name"].values.astype('str')

        def expand_dates(row):
            dates = pd.date_range(start=row['Start date'], end=row['End date'])
            return pd.DataFrame({'timestamp': dates, 'Name': row['Name']})

        df = pd.concat(df.apply(expand_dates, axis=1).to_list(), ignore_index=True)
        df = df.drop_duplicates(subset=['timestamp']).reset_index(drop=True)
        df['timestamp'] = df['timestamp'].dt.tz_localize('UTC')

        return df

    def load(self):
        """
        Loads the model from the object storage.
        """
        for model in [MODEL_PATH_KURHAUS, MODEL_PATH_PARKLAAN, MODEL_PATH_STRAND,
                      MODEL_PATH_KURHAUS_15MIN, MODEL_PATH_PARKLAAN_15MIN, MODEL_PATH_STRAND_15MIN
                      ]:
            self.load_model(model)

        self.ready = True

    def preprocess(self, payload: Union[Dict, InferRequest], headers: Dict[str, str] = None) -> np.ndarray:
        if isinstance(payload, Dict) and "garage" in payload:
            logging.info("Inference request: %s", str(payload))
            inputs = payload["garage"]
            return inputs
        else:
            raise InvalidInput("Invalid payload. Payload example: {'garage': 'Garage Kurhaus (Den Haag)'}")

    def fetch_data_from_db(self, query, db_params):
        conn = None
        cursor = None
        try:
            conn = psycopg2.connect(**db_params)
            cursor = conn.cursor()
            cursor.execute(query)

            rows = cursor.fetchall()
            colnames = [desc[0] for desc in cursor.description]
            df = pd.DataFrame(rows, columns=colnames)

        except (Exception, psycopg2.DatabaseError) as error:
            print(f"Error: {error}")
            df = None
        finally:
            if cursor is not None:
                cursor.close()
            if conn is not None:
                conn.close()

        return df

    def load_parking_data(self, request):
        # only get the three parkings that we have
        parking_query = """
        SELECT
        *
        FROM (
        SELECT identifier AS rn, parking_name
        FROM public.parking_facility
        ) a
        JOIN (
        SELECT *, parking_facility_identifier AS rn
        FROM public.parking_facility_occupancy
        WHERE timestamp_utc >= CURRENT_DATE-7
        ) b
        ON a.rn = b.rn
        ORDER BY timestamp_utc ASC
        """

        df = self.fetch_data_from_db(parking_query, DB_PARAMS)

        # format='%d%b%Y:%H:%M:%S.%f'
        df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])

        df["parking_name"] = df["parking_name"].values.astype('str')
        df["vacant_spaces"] = df["min_vacant_spaces"].values.astype(float)
        df["parking_capacity"] = df["parking_capacity"].values.astype(float)

        df = df.dropna(axis=1, how='all')
        df = df.loc[df['has_error'] == False]

        df = df[['timestamp_utc', 'parking_name', 'vacant_spaces', 'parking_capacity']]

        FREQUENCY = 'H'
        if ' - ' in request:
            parking_request = request.split(' - ')
            request = parking_request[0]
            FREQUENCY = parking_request[1]

        if request == 'Garage Kurhaus (Den Haag)': 
            df = df[df.parking_name == request].copy()

        return df

    def load_hourly_weather_data(self):  # +7 - 14 or -7
        hourly_weather_query = """ SELECT * FROM public.weather_location_data
                            WHERE weather_location_id = 'beb2960c-9ab1-4b93-95d5-fe95f72fa19a' and
                            timestamp_utc >= CURRENT_DATE+7 - 14
                            ORDER BY weather_location_id ASC, timestamp_utc ASC;"""

        df = self.fetch_data_from_db(hourly_weather_query, DB_PARAMS)
        df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])

        return df

    def merge_data(self, df1, df2, df3, request):
        df1["occupancy_percentage"] = np.round((1 - (df1.vacant_spaces / df1.parking_capacity)), 4)

        df1 = df1.rename(columns={'timestamp_utc': 'timestamp'})
        df1 = df1.set_index('timestamp')

        df1 = df1[df1['parking_name'].isin(GARAGE_NAMES.keys())]
        df1 = df1.reset_index().pivot(index='timestamp', columns='parking_name',
                                       values=['occupancy_percentage'])
        df1.columns = df1.columns.get_level_values(1)
        df1.columns.name = None

        # parking names are hardcoded - needs to be changes if more parkings are considered
        df1 = df1.rename(columns={
            'Garage Kurhaus (Den Haag)': 'occupancy_percentage_kurhaus',
            'Garage Nieuwe Parklaan (Den Haag)': 'occupancy_percentage_parklaan',
            'Garage Strand (Den Haag)': 'occupancy_percentage_strand'
        })

        df1.index = pd.to_datetime(df1.index)
        df1.index = df1.index.tz_convert('UTC')

        df2 = df2.rename(columns={'timestamp_utc': 'timestamp'})
        df2 = df2.set_index('timestamp')
        df2.index = pd.to_datetime(df2.index)
        df2.index = df2.index.tz_convert('UTC')


        df_merged = df1.join(df2, how='outer')

        df3.index = pd.to_datetime(df3.index)
        df3.index = df3.index.tz_localize('UTC')

        df_merged = df_merged.merge(df3, on=['timestamp'], how='left')

        df_merged = df_merged.reset_index()
        if 'index' in df_merged: del df_merged['index']

        return df_merged.ffill()

    def encode_features(self, df):

        # encode name into if exist then 1
        if 'Name' in df.columns:
            df['is_holiday'] = df.Name.notna().astype(int)
            del df['Name']

        # encode day of the week
        encoded_dows = []
        for i in range(len(df)):
            dow = df.index[i].dayofweek

            if dow > 4:
                encoded_dows.append(2)
            elif dow == 4:
                encoded_dows.append(1)
            else:
                encoded_dows.append(0)

        df['is_weekend'] = encoded_dows

        return df

    def preprocess_data(self, df, request):
        FREQUENCY = 'H'
        if '15min' in request:
            FREQUENCY = '15min'

        if 'timestamp' in df.columns: 
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df.update(df.drop(columns=['timestamp']).apply(pd.to_numeric, errors='coerce'))

        df.temperature_celcius = df.temperature_celcius.bfill()

        if 'timestamp' in df.columns:
            df = df.set_index('timestamp')

        df = df.resample(FREQUENCY).max()

        #####################
        ### encode events ###
        ##################### 
        df = self.encode_features(df)


        #####################
        ### normalization ###
        #####################  
        FREQUENCY = 'H'
        if ' - ' in request:
            parking_request = request.split(' - ')
            request = parking_request[0]
            FREQUENCY = parking_request[1]

        parking_names = ["kurhaus", "parklaan", "strand"]
        parking_name = 'occupancy_percentage_{}'.format(parking_names[GARAGE_NAMES[request]])

        df.rename(columns={'temperature_celcius': 'temperature'}, inplace=True)
        selected_features=['temperature',
                        'precipitation_chance_percentage',
                        'is_holiday',
                        'is_weekend']+[
                        'occupancy_percentage_{}'.format(parking_names[0])]


        df['temperature'] = (df['temperature'] - -10)/(40 - -10)
        df['is_holiday'] = (df['is_holiday'] - 0)/(1-0)
        df['is_weekend'] = (df['is_weekend'] - 0)/(1-0)
        df['precipitation_chance_percentage'] = (df['precipitation_chance_percentage'] - 0)/(100-0)

        selected_features += [parking_name]

        rule='1H'
        if FREQUENCY=='15min':
            rule='15min'
        if GARAGE_NAMES[request] !=0:
            kurhaus_op = pd.DataFrame(df['occupancy_percentage_kurhaus']).resample(rule=rule).max()
            parklaan_op = pd.DataFrame(df['occupancy_percentage_parklaan']).resample(rule=rule).max()

        df = df[selected_features].resample(FREQUENCY).max()


        #####################
        ## to darts series ## 
        #####################         
        series = TimeSeries.from_series(df[parking_name]) #density or log_visits
        series = series.stack(TimeSeries.from_series(df.temperature))
        series = series.stack(TimeSeries.from_series(df.precipitation_chance_percentage))
        series = series.stack(TimeSeries.from_series(df.is_holiday))
        series = series.stack(TimeSeries.from_series(df.is_weekend))

        series = fill_missing_values(series)


        ##################################
        # add the circular garage effect # 
        ##################################     
        if GARAGE_NAMES[request]==1:
            series = series.stack(TimeSeries.from_series(kurhaus_op.occupancy_percentage_kurhaus))

        if GARAGE_NAMES[request]==2:
            series = series.stack(TimeSeries.from_series(kurhaus_op.occupancy_percentage_kurhaus))
            series = series.stack(TimeSeries.from_series(parklaan_op.occupancy_percentage_parklaan))


        #######################
        # fill missing values # 
        #######################     
        series = fill_missing_values(series)

        return series

    def predict(self, request: Union[Dict, InferRequest], headers: Dict[str, str] = None) -> Dict:
        """
        Makes predictions based on the input request.

        Args:
            request: The input garage name

        Returns:
            Dict: A dictionary containing the 'prediction' field with the predicted value.

        """

        ############################
        ## read & preprocess data ##
        ############################
        # parkingdata = self.load_parking_data(request)
        # hourly_weather = self.load_hourly_weather_data()
        # events = self.load_calendar_data()

        parkingdata = self.load_parking_data(request)
        hourly_weather = self.load_hourly_weather_data()
        evend_calendar = self.load_events()

        # merg all the data
        # df = self.merge_data(parkingdata, hourly_weather, events)
        df = self.merge_data(parkingdata, hourly_weather, evend_calendar, request)

        series = self.preprocess_data(df, request)

        #################################
        ## build encoders & covariates ##
        #################################
        FREQUENCY = 'H'
        if ' - ' in request:
            parking_request = request.split(' - ')
            request = parking_request[0]
            FREQUENCY = parking_request[1]


        if GARAGE_NAMES[request] == 0:
            past_cov=series["temperature"].stack(
                series["precipitation_chance_percentage"]).stack(
                series["is_holiday"]).stack(
                series["is_weekend"])
    

        elif GARAGE_NAMES[request] == 1:
                past_cov=series["occupancy_percentage_kurhaus"].stack(
                         series["temperature"]).stack(
                         series["precipitation_chance_percentage"]).stack(
                         series["is_holiday"]).stack(
                         series["is_weekend"])

        elif GARAGE_NAMES[request] == 2:
            past_cov=series["occupancy_percentage_kurhaus"].stack(
                     series["occupancy_percentage_parklaan"]).stack(series["temperature"]).stack(
                     series["precipitation_chance_percentage"]).stack(
                     series["is_holiday"]).stack(
                     series["is_weekend"])

        #######################
        ## future covariates ##
        #######################
        future_cov = series["temperature"].stack(
            series["precipitation_chance_percentage"]).stack(
            series["is_holiday"]).stack(
            series["is_weekend"])

        parking_names = ["kurhaus", "parklaan", "strand"]
        input_array = TimeSeries.from_series(series['occupancy_percentage_{}'.format(
            parking_names[GARAGE_NAMES[request]])].pd_dataframe()[:pd.Timestamp.today()])
        #print(series['occupancy_percentage'].pd_dataframe()[: pd.Timestamp.today()])

        # predict                 
        forecast_horizon=7*24
        if FREQUENCY=='15min':
            forecast_horizon= 12*4

        result = None
        self.model = self.model_list[GARAGE_NAMES[request]]

        if GARAGE_NAMES[request] == 0:
            result = self.model.predict(
                series=input_array, past_covariates=past_cov, future_covariates=future_cov,
                  n=forecast_horizon
            )

        elif GARAGE_NAMES[request] == 1 or GARAGE_NAMES[request] == 2:
            result = self.model.predict(
                series=input_array, past_covariates=past_cov, future_covariates=future_cov,
                n=forecast_horizon
            )
        else:
            result = f"No predition possible for {request}"

        result = TimeSeries.from_series(np.clip(result.pd_dataframe()['occupancy_percentage_{}'.format(
            parking_names[GARAGE_NAMES[request]])], a_min=0., a_max=1))
        
        result = result.pd_dataframe().reset_index()
        result['timestamp'] = [x.tz_localize(tz='cet', nonexistent='shift_forward') for x in result['timestamp']]
        result = np.array(result)
        return {"prediction": result}


if __name__ == "__main__":
    # run the inference service
    from datetime import datetime

    logging.info(f"Starting ParkingModel {datetime.now()}")
    model = ParkingModel("parking-model")
    model.load()
    ModelServer().start([model])
