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

FOLDER_PREFIX = 'uc1/'

# Models
MODEL_PATH_KURHAUS = FOLDER_PREFIX + 'M_Kurhaus_2022.pkl'
MODEL_PATH_PARKLAAN = FOLDER_PREFIX + 'M_Parklaan_2022.pkl'
MODEL_PATH_STRAND = FOLDER_PREFIX + 'M_Strand_2022.pkl'

# Data: have to watch out for the names
DATA_PATH_PARKING = FOLDER_PREFIX + 'parkingdata.csv'
DATA_PATH_EVENTS = FOLDER_PREFIX + 'TheHague_EventHolidayCalendar2021_2024.xlsx'
DATA_PATH_WEATHER = FOLDER_PREFIX + 'Weather_Scheveningen_2020-07-01_2023-07-25_hourly.json'

HAS_EVENT_CALENDAR = True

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
        for model in [MODEL_PATH_KURHAUS, MODEL_PATH_PARKLAAN, MODEL_PATH_STRAND]:
            self.load_model(model)

        self.ready = True

    def preprocess(self, payload: Union[Dict, InferRequest], headers: Dict[str, str] = None) -> np.ndarray:
        if isinstance(payload, Dict) and "garage" in payload:
            logging.info("Inference request: %s", str(payload))
            inputs = payload["garage"]
            return inputs
        else:
            raise InvalidInput("Invalid payload. Payload example: {'garage': 'Garage Kurhaus (Den Haag)'}")

    def fix_length(self, series1, series2):
        if len(series1) != len(series2):

            import datetime

            def generate_datetimes(date_from_str=str(series1.index.date.max()), days=10):
                date_from = datetime.datetime.strptime(date_from_str, '%Y-%m-%d')
                for hour in range(24 * days):
                    yield date_from + datetime.timedelta(hours=hour)

            hourly_index = []
            first_hour = True
            for date in generate_datetimes():
                if first_hour:
                    first_hour = False
                    continue

                hourly_index.append(date.strftime('%Y-%m-%d %H:%M:%S'))

            # for pandas >1.5.*
            series1 = pd.concat([pd.DataFrame(series1), pd.DataFrame(index=hourly_index)])

            # deprected since 1.5.2
            # series1 = pd.DataFrame(series1).append(pd.DataFrame(index=hourly_index))
            series1.index = pd.to_datetime(series1.index)

        series1 = series1[: series2.index.max()]

        return series1

    def get_daily_max(self, series, name='Temperature'):
        tmp = series.copy()
        tmp = tmp.groupby(tmp.index.date).max()
        tmp = pd.DataFrame(tmp)
        tmp = tmp.rename(columns={name: f'Daily_max_{name}'})
        tmp.index = pd.to_datetime(tmp.index)
        tmp = tmp.resample(rule='1H').max()

        tmp = self.fix_length(tmp, series)
        tmp = tmp.fillna(method='ffill')
        return tmp

    def get_daily_sum(self, series, name='PrecipitationChance'):
        tmp = series.copy()
        tmp = tmp.groupby(tmp.index.date).sum() / 24
        tmp = pd.DataFrame(tmp)
        tmp = tmp.rename(columns={name: f'Daily_{name}'})  # Daily_PrecipitationChance
        tmp.index = pd.to_datetime(tmp.index)
        tmp = tmp.resample(rule='1H').max()

        tmp = self.fix_length(tmp, series)
        tmp = tmp.fillna(method='ffill')
        return tmp

    def fetch_data_from_db(self, query, db_params):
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
        df1["occupancy_percentage"] = np.round((1 - (df1.vacant_spaces / df1.parking_capacity)) * 100, 2)

        df1 = df1.rename(columns={'timestamp_utc': 'timestamp'})
        df1 = df1.set_index('timestamp')
        df2 = df2.rename(columns={'timestamp_utc': 'timestamp'})
        df2 = df2.set_index('timestamp')

        df_merged = df1.join(df2, how='outer')
        df_merged = df_merged.merge(df3, on=['timestamp'], how='left')

        df_merged['parking_name'] = df_merged['parking_name'].fillna(request)
        df_merged = df_merged[df_merged['parking_name'].isin(GARAGE_NAMES.keys())]

        df_merged = df_merged.reset_index()

        return df_merged

    def select_features(self, df):
        #####################
        # Feature selection #
        #####################
        df = df.rename(
            columns={
                'temperature_celcius': 'Temperature',
                'precipitation_chance_percentage': 'PrecipitationChance',
                'winddirection_degrees': 'WindDirection',
                'cloudcover_percentage': 'CloudCover',
                'windspeed_beaufort': 'WindSpeed',
            }
        )

        keep_cols = [
            'parking_name',
            'occupancy_percentage',
            'Temperature',
            'PrecipitationChance',
            'WindDirection',
            'CloudCover',
            'WindSpeed',
        ]

        # drop the uninformative columns
        df = df[['timestamp'] + keep_cols]

        return df.set_index('timestamp').sort_index()

    def encode_features(self, df, request):

        # encode parking names
        parking_name_encoded = []
        for pn in df.parking_name.values:
            if str(pn) != 'nan':
                parking_name_encoded.append(GARAGE_NAMES[pn])
            else:
                parking_name_encoded.append(GARAGE_NAMES[request])

        df['parking_name'] = parking_name_encoded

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

    def roll_time_window(self, df, rolling_minutes='60min'):

        #####################
        ### rolling window ##
        #####################
        resampled_df = df.copy()

        resampled_df['timestamp'] = resampled_df.index
        resampled_df = resampled_df.reset_index(drop=True)
        resampled_df = resampled_df.set_index('timestamp')

        resampled_df = (
            resampled_df.groupby("parking_name").rolling(rolling_minutes).min().bfill().droplevel("parking_name")
        )

        resampled_df['occupancy_percentage'] = (
            df.groupby("parking_name")
            .rolling(rolling_minutes)
            .min()
            .bfill()
            .droplevel("parking_name")['occupancy_percentage']
            .values
        )

        resampled_df["Temperature"] = (
            df.groupby("parking_name")
            .rolling(rolling_minutes)
            .mean()
            .bfill()
            .droplevel("parking_name")['Temperature']
            .values
        )

        resampled_df["PrecipitationChance"] = (
            df.groupby("parking_name")
            .rolling(rolling_minutes)
            .mean()
            .bfill()
            .droplevel("parking_name")['PrecipitationChance']
            .values
        )

        resampled_df["WindDirection"] = (
            df.groupby("parking_name")
            .rolling(rolling_minutes)
            .mean()
            .bfill()
            .droplevel("parking_name")['WindDirection']
            .values
        )

        resampled_df["CloudCover"] = (
            df.groupby("parking_name")
            .rolling(rolling_minutes)
            .mean()
            .bfill()
            .droplevel("parking_name")['CloudCover']
            .values
        )

        resampled_df["WindSpeed"] = (
            df.groupby("parking_name")
            .rolling(rolling_minutes)
            .mean()
            .bfill()
            .droplevel("parking_name")['WindSpeed']
            .values
        )

        resampled_df = resampled_df.sort_index()
        resampled_df["parking_name"] = df["parking_name"].values

        df = resampled_df.copy()
        del resampled_df

        return df

    def normalize(self, df):

        #####################
        # min-max normalize #
        #####################
        # df = df.set_index('timestamp')
        parking_names = df.parking_name.values

        train_mins = None
        response = self.minio_client.get_object(MINIO_BUCKET, FOLDER_PREFIX + 'train_mins.csv')
        with io.BytesIO(response.data) as f:
            train_mins = pd.read_csv(f).set_index('index').astype('float32')

        train_maxes = None
        response = self.minio_client.get_object(MINIO_BUCKET, FOLDER_PREFIX + 'train_maxes.csv')
        with io.BytesIO(response.data) as f:
            train_maxes = pd.read_csv(f).set_index('index').astype('float32')

        df = (df - train_mins.T.min()) / (train_maxes.T.max() - train_mins.T.min())
        df["parking_name"] = parking_names

        return df

    def preprocess_data(self, df, request):

        df = self.select_features(df)
        df = self.encode_features(df, request)
        df = self.roll_time_window(df, rolling_minutes='60min')
        df = self.normalize(df)

        ##################################
        # add the circular garage effect #
        ##################################
        if GARAGE_NAMES[request] != 0:
            kurhaus_op = pd.DataFrame(df[df.parking_name == 0].occupancy_percentage).rename(
                columns={"occupancy_percentage": "kurhaus_op"}
            )
            kurhaus_op = kurhaus_op.resample(rule='1H').max()

            parklaan_op = pd.DataFrame(df[df.parking_name == 1].occupancy_percentage).rename(
                columns={"occupancy_percentage": "parklaan_op"}
            )
            parklaan_op = parklaan_op.resample(rule='1H').max()

        df = df[df.parking_name == GARAGE_NAMES[request]]

        #####################
        ## resample hourly ##
        #####################
        df = df.resample(rule='1H').max()

        #####################
        ## to darts series ##
        #####################
        series = TimeSeries.from_series(df.occupancy_percentage)
        series = series.stack(TimeSeries.from_series(df.Temperature))
        series = series.stack(TimeSeries.from_series(df.PrecipitationChance))

        if HAS_EVENT_CALENDAR:
            series = series.stack(TimeSeries.from_series(df.is_holiday))
        else:
            series = series.add_holidays("NL")
            series = TimeSeries.from_series(series.pd_dataframe().rename(columns={"holidays": "is_holiday"}))

        series = series.stack(TimeSeries.from_series(df.is_weekend))

        series = series.stack(TimeSeries.from_series(self.get_daily_max(df.Temperature)))
        series = series.stack(TimeSeries.from_series(self.get_daily_sum(df.PrecipitationChance)))

        ##################################
        # add the circular garage effect #
        ##################################
        if GARAGE_NAMES[request] == 1:
            series = series.stack(
                TimeSeries.from_series(
                    self.fix_length(kurhaus_op.kurhaus_op, series.pd_dataframe()).resample(rule='1H').max()
                )
            )

        if GARAGE_NAMES[request] == 2:
            series = series.stack(
                TimeSeries.from_series(
                    self.fix_length(kurhaus_op.kurhaus_op, series.pd_dataframe()).resample(rule='1H').max()
                )
            )
            series = series.stack(
                TimeSeries.from_series(
                    self.fix_length(parklaan_op.parklaan_op, series.pd_dataframe()).resample(rule='1H').max()
                )
            )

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

        if GARAGE_NAMES[request] == 0:
            past_cov = (
                series["Daily_max_Temperature"]
                .stack(series["Daily_PrecipitationChance"])
                .stack(series["is_holiday"])
                .stack(series["is_weekend"])
            )

        elif GARAGE_NAMES[request] == 1:
            past_cov = (
                series["kurhaus_op"]
                .stack(series["Daily_max_Temperature"])
                .stack(series["Daily_PrecipitationChance"])
                .stack(series["is_holiday"])
                .stack(series["is_weekend"])
            )

        elif GARAGE_NAMES[request] == 2:
            past_cov = (
                series["kurhaus_op"]
                .stack(series["parklaan_op"])
                .stack(series["Daily_max_Temperature"])
                .stack(series["Daily_PrecipitationChance"])
                .stack(series["is_holiday"])
                .stack(series["is_weekend"])
            )

        future_cov = (
            series["Daily_max_Temperature"]
            .stack(series["Daily_PrecipitationChance"])
            .stack(series["is_holiday"])
            .stack(series["is_weekend"])
        )

        input_array = TimeSeries.from_series(series['occupancy_percentage'].pd_dataframe()[: pd.Timestamp.today()])
        print(series['occupancy_percentage'].pd_dataframe()[: pd.Timestamp.today()])

        # predict
        result = None
        self.model = self.model_list[GARAGE_NAMES[request]]

        if GARAGE_NAMES[request] == 0:
            result = self.model.predict(
                series=input_array, past_covariates=past_cov, future_covariates=future_cov, n=1 * 24 * 7
            )

        elif GARAGE_NAMES[request] == 1 or GARAGE_NAMES[request] == 2:
            result = self.model.predict(
                series=input_array, past_covariates=past_cov, future_covariates=future_cov, n=1 * 24 * 7
            )
        else:
            result = f"No predition possible for {request}"

        result = TimeSeries.from_series(np.clip(result.pd_dataframe()['occupancy_percentage'],
                                           a_min=0., a_max=1))
        result = result.pd_dataframe().reset_index()
        result['timestamp'] = [x.tz_localize(tz='cet') for x in result['timestamp']] #.isoformat()
        result = np.array(result)
        return {"prediction": result}


if __name__ == "__main__":
    # run the inference service
    from datetime import datetime

    logging.info(f"Starting ParkingModel {datetime.now()}")
    model = ParkingModel("parking-model")
    model.load()
    ModelServer().start([model])
