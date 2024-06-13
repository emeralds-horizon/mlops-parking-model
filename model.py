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
import json
from darts import TimeSeries
from darts.utils.missing_values import fill_missing_values
from darts.models import RegressionModel
from xgboost.sklearn import XGBRegressor

logging.basicConfig(level=logging.INFO)

MINIO_ACCESS_KEY = os.environ['MINIO_ACCESS_KEY']
MINIO_SECRET_ACCESS_KEY = os.environ['MINIO_SECRET_ACCESS_KEY']
MINIO_API_URL = os.environ['MINIO_API_URL']
MINIO_BUCKET = os.environ['MINIO_BUCKET']

FOLDER_PREFIX = 'uc1/'

# Models
MODEL_PATH_KURHAUS = FOLDER_PREFIX+'M_Kurhaus_2022.pkl'
MODEL_PATH_PARKLAAN = FOLDER_PREFIX+'M_Parklaan_2022.pkl'
MODEL_PATH_STRAND = FOLDER_PREFIX+'M_Strand_2022.pkl'

# Data: have to watch out for the names
DATA_PATH_PARKING = FOLDER_PREFIX+'parkingdata.csv'
DATA_PATH_EVENTS = FOLDER_PREFIX+'TheHague_EventHolidayCalendar2022_reformatted.xlsx'
DATA_PATH_WEATHER = FOLDER_PREFIX+'Weather_Scheveningen_2020-07-01_2023-07-25_hourly.json'

# Parking names
GARAGE_NAMES = {'Garage Kurhaus (Den Haag)': 0,
                'Garage Nieuwe Parklaan (Den Haag)': 1,
                'Garage Strand (Den Haag)': 2}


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

    def load(self):
        """
        Loads the model from the object storage.
        """
        
        #try:
        #    objects = self.minio_client.list_objects(MINIO_BUCKET, prefix=FOLDER_PREFIX, recursive=True)
        #    for obj in objects:
        #        if "Kurhaus" in obj.object_name:
        #            MODEL_PATH.append(obj.object_name)
        #except S3Error as e:
        #    logging.error(e)


        # load the first model = Kurhaus
        response = self.minio_client.get_object(MINIO_BUCKET, MODEL_PATH_KURHAUS)
        with io.BytesIO(response.data) as f:
            self.model_list.append(joblib.load(f))

        # load the second model = Parklaan
        response = self.minio_client.get_object(MINIO_BUCKET, MODEL_PATH_PARKLAAN)
        with io.BytesIO(response.data) as f:
            self.model_list.append(joblib.load(f))   

        # load the third model = Strand
        response = self.minio_client.get_object(MINIO_BUCKET, MODEL_PATH_STRAND)
        with io.BytesIO(response.data) as f:
            self.model_list.append(joblib.load(f))   

        self.ready = True

    def preprocess(self, payload: Union[Dict, InferRequest], headers: Dict[str, str] = None) -> np.ndarray:
        if isinstance(payload, Dict) and "garage" in payload:
            logging.info("Inference request: %s", str(payload))
            inputs = payload["garage"]
            return inputs
        else:
            raise InvalidInput(
                "Invalid payload. Payload example: {'garage': 'Garage Kurhaus (Den Haag)'}"
            )
        
    def to_EU_datetime(self, series, tz):
        dates = []
        for dt in series:
            try:
                dt = dt.replace('T+02', 'T00:00:00+02')
                dt_object = datetime.fromisoformat(dt[:-3])
            except Exception as e:
                pass

            dt_european = dt_object.replace(tzinfo=pytz.utc).astimezone(tz)
            dates.append(dt_european)

        return dates


    def get_daily_max(self, series, name='Temperature'):
        tmp = series.copy()
        tmp = tmp.groupby(tmp.index.date).max()
        tmp = pd.DataFrame(tmp)
        tmp = tmp.rename(columns={name:f'Daily_max_{name}'})
        tmp.index = pd.to_datetime(tmp.index)
        tmp = tmp.resample(rule='1H').max()
        tmp = tmp.fillna(method='ffill')[:-1]
        return tmp


    def get_daily_sum(self, series, name='PrecipitationChance'):
        tmp = series.copy()
        tmp = tmp.groupby(tmp.index.date).sum()/24
        tmp = pd.DataFrame(tmp)
        tmp = tmp.rename(columns={name:f'Daily_{name}'})  # Daily_PrecipitationChance
        tmp.index = pd.to_datetime(tmp.index)
        tmp = tmp.resample(rule='1H').max()
        tmp = tmp.fillna(method='ffill')[:-1]
        return tmp


    def load_parking_data(self, request):
        df = None
        response = self.minio_client.get_object(MINIO_BUCKET, DATA_PATH_PARKING)
        with io.BytesIO(response.data) as f:
            df = pd.read_csv(f, sep=';')


        df["parking_name"] = df["parking_name"].values.astype('str')
        df["is_error"] = df["is_error"].values.astype('str')
        df["is_full"] = df["is_full"].values.astype('str')
        df["is_open"] = df["is_open"].values.astype('str')

        df["vacant_spaces"] = df["vacant_spaces"].values.astype(float)
        df["parking_capacity"] = df["parking_capacity"].values.astype(float)

        # a random day in the future to replace with infinity
        df.loc[df['valid_to'] =='infinity', 'valid_to'] = '2025-06-01 10:00:00.000000+00:00' 

        # format='%d%b%Y:%H:%M:%S.%f'
        df['valid_from'] = pd.to_datetime(df['valid_from']) 
        df['valid_to'] = pd.to_datetime(df['valid_to'])

        df = df.dropna(axis=1, how='all')
        df = df.loc[df['is_error'] == 'f']
        df = df[df['parking_capacity'].notna()]


        if request == 'Garage Kurhaus (Den Haag)':
            df = df[df.parking_name==request].copy()

        return df


    def load_calendar_data(self):

        df = None
        response = self.minio_client.get_object(MINIO_BUCKET, DATA_PATH_EVENTS)
        with io.BytesIO(response.data) as f:
            df = pd.read_excel(f)

        df['Start date'] = pd.to_datetime(df['Start date'])
        df['End date'] = pd.to_datetime(df['End date'])
        return df


    def load_hourly_weather_data(self):

        df = None
        response = self.minio_client.get_object(MINIO_BUCKET, DATA_PATH_WEATHER)
        with io.BytesIO(response.data) as f:
            df = json.load(f)

        df = pd.DataFrame(df["Data"])

        df['valid_from'] = pd.to_datetime(df['ValidDt'])
        return df


    def merge_data(self, df1, df2, df3):
        df1["occupancy_percentage"] = np.round((1-(df1.vacant_spaces / df1.parking_capacity))*100, 2)

        df1['date'] = df1['valid_from'].dt.date
        df1['hour'] = df1['valid_from'].dt.hour

        # add the weather data
        df2['date'] = df2['valid_from'].dt.date
        df2['hour'] = df2['valid_from'].dt.hour

        df_merged = df1.merge(df2, on=['date', 'hour'], how='left')

        if "valid_from_y" in df_merged.columns: del df_merged["valid_from_y"]

        df_merged = df_merged.rename(columns={'valid_from_x': 'valid_from'})

        # now add events
        df3['date'] = df3['Start date'].dt.date
        df3["Name"] = df3["Name"].values.astype('str')

        df_merged = df_merged.merge(df3, on=['date'], how='left')


        return df_merged


    def select_features(self, df):
        #####################
        # Feature selection #
        #####################
        remove_cols = ['valid_to', 'is_error', 'is_full', 'is_open', 'date',
                    'hour', 'ValidDt', 'Type', 'Comment',
                    'Info', 'Start date', 'End date', 'Expected visitors',
                    'PrecipitationRate', 'vacant_spaces', 'duration_minutes']

        nummerical_cols = ['occupancy_percentage', 'Temperature', 'PrecipitationChance',
                        'WindDirection', 'CloudCover', 'WindSpeed']

        # drop the uninformative columns
        for col in remove_cols:
            try:
                del df[col]
            except Exception as e:
                print("There is no column {} to delete.".format(col))


        # remove the minimum capacities --> returns the boolean warning:
        # Boolean Series key will be reindexed to match DataFrame index.
        # remove the one parking with different capacities
        df = df[df.parking_capacity != 132
                            ][df.parking_capacity != 133
                            ][df.parking_capacity != 76
                            ][df.parking_name!="Terrein Zwarte Pad (Den Haag)"] 

        del df["parking_capacity"]

        df = df.rename(columns={'valid_from': 'timestamp'})
        return df.set_index('timestamp').sort_index()


    def encode_features(self, df):

        # encode parking names
        parking_name_encoded = []
        for pn in df.parking_name.values:
            parking_name_encoded.append(GARAGE_NAMES[pn])

        df['parking_name'] = parking_name_encoded

        # encode name into if exist then 1
        df['is_holiday'] = df.Name.notna().astype(int)
        del df['Name']

        # encode day of the week
        encoded_dows = []
        for i in range(len(df)):
            dow = df.index[i].dayofweek

            if dow>4:
                encoded_dows.append(2)
            elif dow==4:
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


        resampled_df = resampled_df.groupby("parking_name").rolling(
            rolling_minutes).min().bfill().droplevel("parking_name")

        resampled_df['occupancy_percentage'] = df.groupby("parking_name").rolling(
            rolling_minutes).min().bfill().droplevel("parking_name")['occupancy_percentage'].values

        resampled_df["Temperature"] = df.groupby("parking_name").rolling(
            rolling_minutes).mean().bfill().droplevel("parking_name")['Temperature'].values

        resampled_df["PrecipitationChance"] = df.groupby("parking_name").rolling(
            rolling_minutes).mean().bfill().droplevel("parking_name")['PrecipitationChance'].values

        resampled_df["WindDirection"] = df.groupby("parking_name").rolling(
            rolling_minutes).mean().bfill().droplevel("parking_name")['WindDirection'].values

        resampled_df["CloudCover"] = df.groupby("parking_name").rolling(
            rolling_minutes).mean().bfill().droplevel("parking_name")['CloudCover'].values

        resampled_df["WindSpeed"] = df.groupby("parking_name").rolling(
            rolling_minutes).mean().bfill().droplevel("parking_name")['WindSpeed'].values


        resampled_df["is_holiday"] = df.groupby("parking_name").rolling(
            rolling_minutes).max().bfill().droplevel("parking_name")['is_holiday'].values

        resampled_df["is_weekend"] = df.groupby("parking_name").rolling(
            rolling_minutes).max().bfill().droplevel("parking_name")['is_weekend'].values


        resampled_df = resampled_df.sort_index()
        resampled_df["parking_name"] = df["parking_name"].values   

        df = resampled_df.copy()
        del resampled_df

        return df


    def normalize(self, df):

        #####################
        # min-max normalize #
        #####################    
        df = df.reset_index()

        grouper = df.groupby('parking_name')['occupancy_percentage']                                                                          
        maxes = grouper.transform('max')                                                                                   
        mins = grouper.transform('min') 

        minmaxed_occupancy = df.assign(occupancy_percentage=(df.occupancy_percentage - mins)/(maxes - mins)) 

        df = df.set_index('timestamp')

        df = (df-df.min())/(df.max()-df.min())
        df["occupancy_percentage"] = minmaxed_occupancy.occupancy_percentage.values
        df["parking_name"] = minmaxed_occupancy.parking_name.values

        del minmaxed_occupancy
        return df

    def preprocess_data(self, df, request):

        df = self.select_features(df)
        df = self.encode_features(df)
        df = self.roll_time_window(df, rolling_minutes='60min')
        df = self.normalize(df)


        ##################################
        # add the circular garage effect # 
        ##################################     
        if GARAGE_NAMES[request] !=0:
            kurhaus_op = pd.DataFrame(df[df.parking_name==0].occupancy_percentage).rename(
                columns={"occupancy_percentage":"kurhaus_op"})
            kurhaus_op = kurhaus_op.resample(rule='1H').max()

            parklaan_op =  pd.DataFrame(df[df.parking_name==1].occupancy_percentage).rename(
                columns={"occupancy_percentage":"parklaan_op"})
            parklaan_op = parklaan_op.resample(rule='1H').max()


        df = df[df.parking_name==GARAGE_NAMES[request]]


        #####################
        ## resample hourly ##
        #####################         
        df = df.resample(rule='1H').max()


        #####################
        ## to darts series ## 
        #####################          
        series = TimeSeries.from_series(df.occupancy_percentage['2022-05-01' :'2022-10-31'])
        series = series.stack(TimeSeries.from_series(df.Temperature['2022-05-01' :'2022-10-31']))
        series = series.stack(TimeSeries.from_series(self.get_daily_max(df.Temperature['2022-05-01' :'2022-11-01'])))
        series = series.stack(TimeSeries.from_series(df.PrecipitationChance['2022-05-01' :'2022-10-31']))
        series = series.stack(TimeSeries.from_series(self.get_daily_sum(df.PrecipitationChance['2022-05-01' :'2022-11-01'])))
        series = series.stack(TimeSeries.from_series(df.is_holiday['2022-05-01' :'2022-10-31']))
        series = series.stack(TimeSeries.from_series(df.is_weekend['2022-05-01' :'2022-10-31']))


        ##################################
        # add the circular garage effect # 
        ##################################     
        if GARAGE_NAMES[request]==1:
            series = series.stack(TimeSeries.from_series(kurhaus_op.kurhaus_op['2022-05-01' :'2022-10-31']))

        if GARAGE_NAMES[request]==2:
            series = series.stack(TimeSeries.from_series(kurhaus_op.kurhaus_op['2022-05-01' :'2022-10-31']))
            series = series.stack(TimeSeries.from_series(parklaan_op.parklaan_op['2022-05-01' :'2022-10-31']))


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
        parkingdata = self.load_parking_data(request)
        hourly_weather = self.load_hourly_weather_data()
        events = self.load_calendar_data()

        # merg all the data
        df = self.merge_data(parkingdata, hourly_weather, events)

        #parkingdata["occupancy_percentage"] = np.round((1-(parkingdata.vacant_spaces / parkingdata.parking_capacity))*100, 2)

        #parkingdata['date'] = parkingdata['valid_from'].dt.date
        #parkingdata['hour'] = parkingdata['valid_from'].dt.hour

        ## add the weather data
        #hourly_weather['date'] = hourly_weather['valid_from'].dt.date
        #hourly_weather['hour'] = hourly_weather['valid_from'].dt.hour

        #df_merged = parkingdata.merge(hourly_weather, on=['date', 'hour'], how='left')

        #if "valid_from_y" in df_merged.columns: del df_merged["valid_from_y"]

        #df_merged = df_merged.rename(columns={'valid_from_x': 'valid_from'})

        ## now add events
        #events['date'] = events['Start date'].dt.date
        #events["Name"] = events["Name"].values.astype('str')

        #df_merged = df_merged.merge(events, on=['date'], how='left')
        #df = df_merged.copy()
        #del df_merged

        series = self.preprocess_data(df, request)


        #################################
        ## build encoders & covariates ##
        #################################
        from darts.dataprocessing.transformers import Scaler

        encoders = {
            'cyclic': {"past":['day']},
            "datetime_attribute": {"past": ["day_of_week", "hour"]}, 
            "transformer": Scaler()
        }

        future_cov = series["Daily_max_Temperature"].stack(
            series["Daily_PrecipitationChance"]).stack(
            series["is_holiday"]).stack(
            series["is_weekend"])

        if GARAGE_NAMES[request]==1:
            past_cov=series["kurhaus_op"]

        if GARAGE_NAMES[request]==2:
            past_cov=series["kurhaus_op"].stack(
                series["parklaan_op"])

        input_array = series['occupancy_percentage']

        #predict
        result = None
        self.model = self.model_list[GARAGE_NAMES[request]]
        if GARAGE_NAMES[request]==0:
            result = self.model.predict(series=input_array,
                                        future_covariates=future_cov,
                                        n=1*24*7)
            
        elif (GARAGE_NAMES[request]==1 
            or GARAGE_NAMES[request]==2):
            result = self.model.predict(series=input_array,
                                        past_covariates=past_cov,
                                        future_covariates=future_cov,
                                        n=1*24*7)
        else:
            result = f"No predition possible for {request}"
        return {"prediction": np.array(result.pd_dataframe().reset_index())}


if __name__ == "__main__":
    # run the inference service
    logging.info("Starting Kserve inference service v7 05/02 12:23")
    model = ParkingModel("parking-model")
    model.load()
    ModelServer().start([model])