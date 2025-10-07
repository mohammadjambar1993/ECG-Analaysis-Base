#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul  9 23:41:40 2020

@author: christine.horner
"""
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
import pywt
import math
import pandas as pd
import glob
import traceback
import gc
import pyxdf
import heartpy as hp
import pickle


from ecgdetectors2 import Detectors
from hrv import HRV
from matplotlib import collections  as mc
import Rpeak_SigQuality as RSIG
from msqi_bw_ama import msqi_bw_ama
from am_analysis import am_analysis as ama

import Final_Resp_Rate


import sys

import plotly.express as px
from plotly.offline import plot

from plotly.subplots import make_subplots

import plotly.graph_objects as go

try:
    import pathlib
except ImportError:
    import pathlib2 as pathlib
import scipy.signal as signal
import seaborn as sns


""" %%%%%%%%%%%%%%%    READ ME!!!!    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
Naming convention for files:
    
    eg. gordon_tank_adjust1_top3_1.csv
    eg. christine_bra_adjust0_top1_2.csv

Steps:
    1. place all files in one filder and update path (see below)
    2. update plot set up  & the beginning of each block of code 
    3. all of the plots will be saved in a folder called "plots"

notes 

"""

def fix_timer(ts_arry, num_packet):
    
    
    if num_packet==78:
        maxval = 16777216
    elif num_packet==483:
        maxval = 65536
        
    try:
        neg_ind = np.where((np.sign(np.diff(ts_arry)//num_packet))<0)[0][0]
       
    except Exception as ex:
            neg_ind=[]
    while neg_ind:
        ts_arry.iloc[neg_ind+1:]+=maxval
        try:
            neg_ind = np.where((np.sign(np.diff(ts_arry)//num_packet))<0)[0][0]
        except Exception as ex:
            neg_ind=[]
        
    return ts_arry

#%% Combine .csv Files into 1
# path= 'C:/manjaro19/shared/Tank Iteration 6.2'
path= 'C:/Users/merwa/Desktop/EMG_RANDO'

# path='C:/manjaro19/shared/Vertical Chest Band V2 Test'
# path = 'C:/Users/milad/Downloads/nasrinbrapacketloss'

path=input("Enter the path of your raw files: ")
os.chdir(path)


# %% plot set up 

# plt.rcParams.update({'font.size': 28})
sns.set_style("whitegrid")
sns.set_context("talk",font_scale=(1.2)) 


ecg_fs = 320
ppg_fs = 31.25
ppgecg_fs = 500
acc_fs = 25

# # evt3 and below:
# columns = ['Characteristics', 'ECG1/ACCX1', 'ECG2/ACCY1', 'ECG3/ACCZ1', 'ECG4/ACCX2', 'ECG5/ACCY2', 'ECG6/ACCZ2',
#                   'ECG7/ACCX3', 'ECG8/ACCY3', 'ECG9/ACCZ3', 'ECG10/ACCX4', 'ECG11/ACCY4', 'ECG12/ACCZ4', 
#                   'ECG13/ACCX5', 'ECG14/ACCY5', 'ECG15/ACCZ5', 'ECG16/ACCX6', 'ECG17/ACCY6', 'ECG18/ACCZ6',
#                   'ECG19/ACCX7', 'ECG20/ACCY7', 'ECG21/ACCZ7', 'ECG22/ACCX8', 'ECG23/ACCY8', 'ECG24/ACCZ8',
#                   'ECG25/ACCX9', 'ECG26/ACCY9', 'ECG27/ACCZ9', 'ECG28/ACCX10', 'ECG29/ACCY10', 'ECG30/ACCZ10',
#                   'ECG31/ACCX11', 'ECG32/ACCY11', 'ECG33/ACCZ11', 'ECG34/ACCX12', 'ECG35/ACCY12', 'ECG36/ACCZ12',
#                   'ECG37/ACCX13', 'ECG38/ACCY13', 'ECG39/ACCZ13', 'ECG40/ACCX14', 'ECG_TimeStamp/ACCY14', 'SampInfo/ACCZ14',
#                   'SigQual/ACCX15', 'ECG_SysTime/ACCY15', 'ACCZ15', 'ACCX16', 'ACCY16', 'ACCZ16',
#                   'ACCX17', 'ACCY17', 'ACCZ17', 'ACCX18', 'ACCY18', 'ACCZ18',
#                   'ACC_TimeStamp']
# ecg_cols=['ECG1/ACCX1', 'ECG2/ACCY1', 'ECG3/ACCZ1', 'ECG4/ACCX2', 'ECG5/ACCY2', 'ECG6/ACCZ2',
#                   'ECG7/ACCX3', 'ECG8/ACCY3', 'ECG9/ACCZ3', 'ECG10/ACCX4', 'ECG11/ACCY4', 'ECG12/ACCZ4', 
#                   'ECG13/ACCX5', 'ECG14/ACCY5', 'ECG15/ACCZ5', 'ECG16/ACCX6', 'ECG17/ACCY6', 'ECG18/ACCZ6',
#                   'ECG19/ACCX7', 'ECG20/ACCY7', 'ECG21/ACCZ7', 'ECG22/ACCX8', 'ECG23/ACCY8', 'ECG24/ACCZ8',
#                   'ECG25/ACCX9', 'ECG26/ACCY9', 'ECG27/ACCZ9', 'ECG28/ACCX10', 'ECG29/ACCY10', 'ECG30/ACCZ10',
#                   'ECG31/ACCX11', 'ECG32/ACCY11', 'ECG33/ACCZ11', 'ECG34/ACCX12', 'ECG35/ACCY12', 'ECG36/ACCZ12',
#                   'ECG37/ACCX13', 'ECG38/ACCY13', 'ECG39/ACCZ13', 'ECG40/ACCX14']

# accX_cols=['ECG1/ACCX1', 'ECG4/ACCX2', 'ECG7/ACCX3', 'ECG10/ACCX4', 'ECG13/ACCX5', 'ECG16/ACCX6', 'ECG19/ACCX7', 'ECG22/ACCX8', 'ECG25/ACCX9', 'ECG28/ACCX10',
#                       'ECG31/ACCX11', 'ECG34/ACCX12', 'ECG37/ACCX13', 'ECG40/ACCX14', 'SigQual/ACCX15', 'ACCX16', 'ACCX17', 'ACCX18',]
# accY_cols=['ECG2/ACCY1', 'ECG5/ACCY2', 'ECG8/ACCY3', 'ECG11/ACCY4', 'ECG14/ACCY5', 'ECG17/ACCY6', 'ECG20/ACCY7', 'ECG23/ACCY8', 'ECG26/ACCY9', 'ECG29/ACCY10',
#                       'ECG32/ACCY11', 'ECG35/ACCY12', 'ECG38/ACCY13', 'ECG_TimeStamp/ACCY14', 'ECG_SysTime/ACCY15', 'ACCY16', 'ACCY17', 'ACCY18',]
# accZ_cols=['ECG3/ACCZ1', 'ECG6/ACCZ2', 'ECG9/ACCZ3', 'ECG12/ACCZ4', 'ECG15/ACCZ5', 'ECG18/ACCZ6', 'ECG21/ACCZ7', 'ECG24/ACCZ8', 'ECG27/ACCZ9', 'ECG30/ACCZ10',
#                       'ECG33/ACCZ11', 'ECG36/ACCZ12', 'ECG39/ACCZ13', 'SampInfo/ACCZ14', 'ACCZ15', 'ACCZ16', 'ACCZ17', 'ACCZ18',]


#evt5/dvt1 and above:
columns = ['Characteristics', 'ECG1/ACCX1/HeatFlux', 'ECG2/ACCY1/PodTemp', 'ECG3/ACCZ1/CoreTemp', 'ECG4/ACCX2/Temp_TimeStamp', 'ECG5/ACCY2', 'ECG6/ACCZ2',
              'ECG7/ACCX3', 'ECG8/ACCY3', 'ECG9/ACCZ3', 'ECG10/ACCX4', 'ECG11/ACCY4', 'ECG12/ACCZ4', 
              'ECG13/ACCX5', 'ECG14/ACCY5', 'ECG15/ACCZ5', 'ECG16/ACCX6', 'ECG17/ACCY6', 'ECG18/ACCZ6',
              'ECG19/ACCX7', 'ECG20/ACCY7', 'ECG21/ACCZ7', 'ECG22/ACCX8', 'ECG23/ACCY8', 'ECG24/ACCZ8',
              'ECG_TimeStamp/ACCX9', 'LeadOff/ACCY9','NLeadOff/ACCZ9','PLeadOff/ACCX10', 'ECG_SysTime/ACCY10', 'ACCZ10', 'ACCX11',
              'ACCY11', 'ACCZ11', 'ACCX12', 'ACCY12', 'ACCZ12','ACC_TimeStamp','ACC_SysTime']

ecg_cols=['ECG1/ACCX1/HeatFlux', 'ECG2/ACCY1/PodTemp', 'ECG3/ACCZ1/CoreTemp', 'ECG4/ACCX2/Temp_TimeStamp', 'ECG5/ACCY2', 'ECG6/ACCZ2',
                  'ECG7/ACCX3', 'ECG8/ACCY3', 'ECG9/ACCZ3', 'ECG10/ACCX4', 'ECG11/ACCY4', 'ECG12/ACCZ4', 
                  'ECG13/ACCX5', 'ECG14/ACCY5', 'ECG15/ACCZ5', 'ECG16/ACCX6', 'ECG17/ACCY6', 'ECG18/ACCZ6',
                  'ECG19/ACCX7', 'ECG20/ACCY7', 'ECG21/ACCZ7', 'ECG22/ACCX8', 'ECG23/ACCY8', 'ECG24/ACCZ8']

accX_cols=['ECG1/ACCX1/HeatFlux', 'ECG4/ACCX2/Temp_TimeStamp',
              'ECG7/ACCX3', 'ECG10/ACCX4', 
              'ECG13/ACCX5', 'ECG16/ACCX6',
              'ECG19/ACCX7', 'ECG22/ACCX8',
              'ECG_TimeStamp/ACCX9','PLeadOff/ACCX10', 
              'ACCX11','ACCX12']
accY_cols=['ECG2/ACCY1/PodTemp', 'ECG5/ACCY2',
              'ECG8/ACCY3', 'ECG11/ACCY4',
              'ECG14/ACCY5', 'ECG17/ACCY6',
              'ECG20/ACCY7', 'ECG23/ACCY8',
              'LeadOff/ACCY9', 'ECG_SysTime/ACCY10',
              'ACCY11', 'ACCY12']
accZ_cols=['ECG3/ACCZ1/CoreTemp', 'ECG6/ACCZ2',
              'ECG9/ACCZ3', 'ECG12/ACCZ4', 
              'ECG15/ACCZ5','ECG18/ACCZ6',
              'ECG21/ACCZ7', 'ECG24/ACCZ8',
              'NLeadOff/ACCZ9','ACCZ10',
              'ACCZ11', 'ACCZ12']

temp_cols=['ECG1/ACCX1/HeatFlux', 'ECG2/ACCY1/PodTemp', 'ECG3/ACCZ1/CoreTemp']

ppg_cols=['Timestamp_R','Red','Timestamp_IR','IR','Timestamp_Green','Green','Timestamp_R_Cut','Red_Cut']
# ppgecg_cols=["ECG_CH1_Time","ECG_CH1_Value","ECG_CH2_Time","ECG_CH2_Value"]
ppgecg_cols=["ECG_CH1_Time","ECG_CH1_Value"]

ecg_channels=['Ch1','Ch2','Ch3']
acc_channels=['AccX','AccY','AccZ']
temp_channels=['HeatFlux','PodTemp','CoreTemp']
ppgecg_channels=['Ch1']

ppg_channels=['Red','IR','Green','Red_Cut']
ppg_times=['Timestamp_R','Timestamp_IR','Timestamp_Green','Timestamp_R_Cut']

ppg_colors = ['r','k','g']

#trials = ['chestfinger','chestskin','waistskin']
trials = ['chestskin','chestskin_pressed']
trials = ['equine','human']


# all_positions = ["seated","top1"]
all_positions = ["full"]

subjects = ["ID01"]
sub_position=[0]

shirt="_afe4950v2_" #or "_tank_" etc..

#graph plot size 
x=12
y=3

# %%Combine Files with same title, Uncomment if not needed

files = os.listdir(path)
allFiles= [i for i in files if i.endswith('.csv') or i.endswith('.xlsx')]
uniqueNames=list(set([file.split('at')[0] for file in allFiles]))

folder="combined"
if not(os.path.exists(folder)):
    os.mkdir(folder)# Creates subfolder to save plots

for name in uniqueNames:
    
    continuedFiles=[filename for filename in allFiles if filename.split('at')[0] == name]
    print(continuedFiles)
    new_name=continuedFiles[0]
    
    # date=new_name.split('\dat\d')
    # time=
    try:
        combined_csv = pd.concat([pd.read_csv(file,names=columns,header=None,skiprows=1) for file in continuedFiles ])
    except Exception:
        combined_csv = pd.concat([pd.read_excel(file,names=columns,header=None,skiprows=1) for file in continuedFiles ])
    
    if new_name.endswith('.csv.xlsx'):
        combined_csv.to_csv(folder+'/'+new_name[:-5], index=False,header=False)
    elif new_name.endswith('.xlsx'):
        combined_csv.to_csv(folder+'/'+new_name[:-5]+'.csv', index=False,header=False)
    else:
        combined_csv.to_csv(folder+'/'+new_name, index=False,header=False)

path=path+'/combined'

    
#%% Data read


files = os.listdir(path) #get all the files inside of the folder
all_files = [name for name in files if name.endswith('.csv')] # only keep track of the .csv files

data2={}

for root,dirs,files in os.walk(path):
    for filename in files:
        if filename.endswith('.csv') or filename.endswith('.xlsx'):
            print(filename)
    
            if filename.endswith('masimo.csv'):
                df = pd.read_csv(root+'/'+filename,usecols=[2,5,6,7,8,9],header=0,skiprows=0)
                df['Timestamp']=(df['Timestamp']-df['Timestamp'].iloc[0])
                file=str(filename)[0:-4]
                data2[file]=df
            elif len(filename.split('-'))>4:
                try:
                    df = pd.read_csv(root+'/'+filename,names=columns,header=None,skiprows=1,na_values=['undefined'])
                except:
                    df = pd.read_excel(root+'/'+filename,names=columns,header=None,skiprows=1,na_values=['undefined'])
                #Need to add back in the skiprows=1 if you dont combine files in the earlier step
                #df = pd.read_csv(root+'/'+filename,names=columns,header=None,skiprows=1,na_values=['undefined'])
    
                ###################### ECG Parsing
                temp=[]
                for val in df[df.Characteristics == 26656]['ECG_TimeStamp/ACCX9']:
                    if np.isnan(val):
                        a=np.empty(24)
                        a[:]=np.nan
                        temp.append(a)
                        continue
                    temp.append(np.arange(val-23*(1000/ecg_fs),val+1000/ecg_fs,1000/ecg_fs))
                timetest=pd.DataFrame([val for sublist in temp for val in sublist],columns=["Timestamp"])
    
                ecg1=pd.concat([(df[df.Characteristics == 26656][ecg_cols].stack().reset_index(drop=True).astype(float)/12800000-0.5)*((2*2.4)/3.5)*1000,timetest],axis=1)
                
                temp=[]
                for val in df[df.Characteristics == 26657]['ECG_TimeStamp/ACCX9']:
                    if np.isnan(val):
                        a=np.empty(24)
                        a[:]=np.nan
                        temp.append(a)
                        continue
                    temp.append(np.arange(val-23*(1000/ecg_fs),val+1000/ecg_fs,1000/ecg_fs))
                timetest=pd.DataFrame([val for sublist in temp for val in sublist],columns=["Timestamp"])
    
                ecg2=pd.concat([(df[df.Characteristics == 26657][ecg_cols].stack().reset_index(drop=True).astype(float)/12800000-0.5)*((2*2.4)/3.5)*1000,timetest],axis=1)
                
                temp=[]
                for val in df[df.Characteristics == 26658]['ECG_TimeStamp/ACCX9']:
                    if np.isnan(val):
                        a=np.empty(24)
                        a[:]=np.nan
                        temp.append(a)
                        continue
                    temp.append(np.arange(val-23*(1000/ecg_fs),val+1000/ecg_fs,1000/ecg_fs))
                timetest=pd.DataFrame([val for sublist in temp for val in sublist],columns=["Timestamp"])
                
                ecg3=pd.concat([(df[df.Characteristics == 26658][ecg_cols].stack().reset_index(drop=True).astype(float)/12800000-0.5)*((2*2.4)/3.5)*1000,timetest],axis=1)
    
                
                ####################### Accel Parsing
                temp=[]
                for val in df[df.Characteristics == 26659]['ACC_TimeStamp']:
                    if np.isnan(val):
                        a=np.arange(temp[-1][-1]+(1000/acc_fs)-1,temp[-1][-1]+(13*1000/acc_fs)-1,1000/acc_fs)
                        temp.append(a)
                        continue
                    temp.append(np.arange(val-11*(1000/acc_fs),val+1000/acc_fs,1000/acc_fs))
                timetest=pd.DataFrame([val for sublist in temp for val in sublist],columns=["Timestamp"])
    
                accX=pd.concat([df[df.Characteristics == 26659][accX_cols].stack().reset_index(drop=True).astype(float),timetest],axis=1)
                accY=pd.concat([df[df.Characteristics == 26659][accY_cols].stack().reset_index(drop=True).astype(float),timetest],axis=1)
                accZ=pd.concat([df[df.Characteristics == 26659][accZ_cols].stack().reset_index(drop=True).astype(float),timetest],axis=1)
    
                ####################### Temp Parsing
              
    
                temp_raw=pd.concat([df[df.Characteristics == 26690][temp_cols].reset_index(drop=True).astype(float),df[df.Characteristics == 26690]['ECG4/ACCX2/Temp_TimeStamp'].reset_index(drop=True).astype(float)],axis=1)
                
                
                ################### fix timestamp issue that have nan values
                
                for i,t in enumerate(np.isnan(ecg1['Timestamp'].values)):
                    if t and not(i==0):
                        ecg1.loc[i,'Timestamp']=ecg1.loc[i-1,'Timestamp']+(1/ecg_fs*1000)
                        
                for i,t in enumerate(np.isnan(ecg2['Timestamp'].values)):
                    if t and not(i==0):
                        ecg2.loc[i,'Timestamp']=ecg2.loc[i-1,'Timestamp']+(1/ecg_fs*1000)
                        
                for i,t in enumerate(np.isnan(ecg3['Timestamp'].values)):
                    if t and not(i==0):
                        ecg3.loc[i,'Timestamp']=ecg3.loc[i-1,'Timestamp']+(1/ecg_fs*1000)
                        
                for i,t in enumerate(np.isnan(accX['Timestamp'].values)):
                    if t and not(i==0):
                        accX.loc[i,'Timestamp']=accX.loc[i-1,'Timestamp']+(1/acc_fs*1000)
                        
                for i,t in enumerate(np.isnan(accY['Timestamp'].values)):
                    if t and not(i==0):
                        accY.loc[i,'Timestamp']=accY.loc[i-1,'Timestamp']+(1/acc_fs*1000)
                        
                for i,t in enumerate(np.isnan(accX['Timestamp'].values)):
                    if t and not(i==0):
                        accZ.loc[i,'Timestamp']=accZ.loc[i-1,'Timestamp']+(1/acc_fs*1000)

                ############## combine channels to find missed packets and create single dataframe
                ECG=pd.concat([ecg1.set_index('Timestamp'),
                                ecg2.set_index('Timestamp'),
                                ecg3.set_index('Timestamp')],
                                axis=1)
                
                accel_raw=pd.concat([accX.set_index('Timestamp'),
                               accY.set_index('Timestamp'),
                               accZ.set_index('Timestamp')],
                               axis=1)
            
                temp_raw.set_index(['ECG4/ACCX2/Temp_TimeStamp'],inplace=True)
                temp_raw.index.names=['Timestamp']
                
                ECG.columns=ecg_channels
                ECG.reset_index(inplace=True)
                ECG['Timestamp']=fix_timer(ECG['Timestamp'],78)
                ECG.set_index(['Timestamp'],inplace=True)
                ECG.index=(ECG.index-ECG.index[0])/1000
                ECG.fillna(method='bfill',inplace=True)
                ECG.fillna(method='ffill',inplace=True)
                
                accel_raw.columns=acc_channels
                
                accel_raw.reset_index(inplace=True)
                accel_raw['Timestamp']=fix_timer(accel_raw['Timestamp'],483)
                accel_raw.set_index(['Timestamp'],inplace=True)
                accel_raw.index=(accel_raw.index-accel_raw.index[0])/1000

                accel_raw.fillna(method='bfill',inplace=True)
                accel_raw.fillna(method='ffill',inplace=True)
                
                temp_raw.columns=temp_channels
                temp_raw.index=(temp_raw.index-temp_raw.index[0])
                
              
                file=str(filename)[:-4]+'_ECG'
                #file=str(filename)[0:-42]+'_ECG'
                data2[file]=ECG

                    
                file=str(filename)[:-4]+'_ACC'
                data2[file]=accel_raw
                
                file=str(filename)[:-4]+'_TEMP'
                data2[file]=temp_raw
                
            elif filename.endswith('DATA.csv'):
                with open(root+'\\'+filename, 'r') as infile:
                    reader = csv.DictReader(infile)
                    fieldnames = reader.fieldnames
                if len(fieldnames) > 17:
                    df = pd.read_csv(root+'/'+filename,usecols=[2,3],names=ppgecg_cols,header=0,skiprows=0)
                    file=root[2:]+'_PPGECG'
                    data2[file]=df.dropna()
                    df = pd.read_csv(root+'/'+filename,usecols=[6,7,14,15,22,23,30,31],names=ppg_cols,header=0,skiprows=0)
                    file=root[2:]+'_PPG'
                    data2[file]=df.dropna()
                else:
                    df = pd.read_csv(root+'/'+filename,usecols=[8,9,10,11],names=ppg_cols,header=0,skiprows=0)
                    file=root[2:]+'_PPGECG'
                    data2[file]=df.dropna()
                #usecols=[2,3,6,7,10,11,14,15]

#save files in a folder called combined
folder="plots"
if not(os.path.exists(folder)):
    os.mkdir(folder)# Creates subfolder to save plots
path=path.replace('/combined','/plots')

#%%

sig={}

for name in data2:
    sig[name]={}
    sig[name]['raw']=data2[name]
    
    if name.endswith('masimo'):
        pass
    elif name.endswith('_ECG'):
        d2=Detectors(ecg_fs)
        c2=HRV(ecg_fs)
        print("ecg")
        clean=[]
        
        twoAve=[]
        myant=[]
        # ham=[]
        # chris=[]
        # eng=[]
        # match=[]
        # swt=[]
        # panTom=[]
        
        accept=[]
        reject=[]
        blocks=[]
        acceptD=[]
        rejectD=[]
        allPeaks=[]
        rejectSort=[]
        density=[]
        ecgScore=[]
        acceptedHR=[]
        segRPeaks=[]
        SNR=[]
        SNR_rmse=[]
        avgpeak=[]
        stdpeak=[]
        bl_noise=[]
        templates=[]
        thresh_templates=[]
        msqi_val=[]
        msqi_hr=[]
        PSD_SNR=[]
        basSQI=[]
        pSQI=[]
        iorSQI=[]
        hosSQI=[]
        
        for k in range(len(ecg_channels)):
            # if ecg_fs>58:
            #     sig_temp=RSIG.preprocess_data(sig[name]['raw'].iloc[:,k].to_numpy(),ecg_fs)
            # else:
            #     sig_temp=sig[name]['raw'].iloc[:,k].to_numpy()
            # if k > 0:
            #     sig[name]['raw'].iloc[:,k]=-sig[name]['raw'].iloc[:,k]
            SNR_temp,SNR_rmse_temp,avgpeak_temp,stdpeak_temp,bl_noise_temp,filt_temp,rpeaks,thresh_rpeaks,templates_temp,thresh_templates_temp=RSIG.calc_RbasedFeatures(sig[name]['raw'].iloc[:,k].to_numpy(),ecg_fs)
            #SNR, SNR_rmse, av P-P, std P-P, bl noise, processed, rpeaks, purple curves
            PSD_SNR_temp,pSQI_temp,iorSQI_temp,basSQI_temp=RSIG.frequency_analysis(filt_temp,ecg_fs)
            
            segment_len = 10 # seconds
            segment_ovr =  5 # seconds
            # epoching 
            ecg_f_segmented, _, _ = ama.epoching(filt_temp, round(segment_len * ecg_fs),round(segment_ovr * ecg_fs) )
            # ecg_f_segmented as [samples, epochs]
            ecg_f_segmented = np.squeeze(ecg_f_segmented)
  
            # HR and MSQI
            msqis, hrs, _ = msqi_bw_ama(ecg_f_segmented, ecg_fs)
            
            #hoseSQI
            
            _, _, _, hosSQI_temp=RSIG.getKUR(filt_temp)
            
            # _,filt_temp=RSIG.rpeak_detection(sig_temp,ecg_fs)
            clean.append(filt_temp)
            allPeaks.append(d2.combinedPeaks(sig[name]['raw'].iloc[:,k].to_numpy()))

            
            twoAve.append(d2.twoave)
            myant.append(d2.myant)
            # ham.append(d2.ham)
            # chris.append(d2.chris)
            # eng.append(d2.eng)
            # match.append(d2.match)
            # swt.append(d2.swt)
            # panTom.append(d2.panTom)
           
            
            accept.append(thresh_rpeaks)#d2.acceptedPeaks(sig[name]['raw'].iloc[:,k].to_numpy()))
            reject.append(d2.rejectedPeaks(sig[name]['raw'].iloc[:,k].to_numpy()))
            blocks.append(d2.fullBlockInfo())
            acceptD.append(d2.acceptedDetectors())
            rejectD.append(d2.rejectedDetectors())
            rejectSort.append(d2.rejectSorted())
            density.append(d2.detectionQuality())
            ecgScore.append(d2.ecg_Score(sig[name]['raw'].iloc[:,k].to_numpy()))
            acceptedHR.append(d2.acceptedHR())
            segRPeaks.append(d2.segmentedRPeaks())
            SNR.append(SNR_temp)
            SNR_rmse.append(SNR_rmse_temp)
            avgpeak.append(avgpeak_temp)
            stdpeak.append(stdpeak_temp)
            bl_noise.append(bl_noise_temp.flatten())
            templates.append(templates_temp)
            thresh_templates.append(thresh_templates_temp)
            msqi_val.append(msqis)
            msqi_hr.append(hrs)
            PSD_SNR.append(PSD_SNR_temp)
            basSQI.append(basSQI_temp)
            pSQI.append(pSQI_temp)
            iorSQI.append(iorSQI_temp)
            hosSQI.append(hosSQI_temp)
        
        sig[name]['twoAve']=pd.DataFrame(twoAve,index=ecg_channels).T
        sig[name]['myant']=pd.DataFrame(myant,index=ecg_channels).T
        # sig[name]['ham']=pd.DataFrame(ham,index=ecg_channels).T
        # sig[name]['chris']=pd.DataFrame(chris,index=ecg_channels).T
        # sig[name]['eng']=pd.DataFrame(eng,index=ecg_channels).T
        # sig[name]['match']=pd.DataFrame(match,index=ecg_channels).T
        # sig[name]['swt']=pd.DataFrame(swt,index=ecg_channels).T
        # sig[name]['panTom']=pd.DataFrame(panTom,index=ecg_channels).T
        
        sig[name]['accept']=pd.DataFrame(accept,index=ecg_channels).T
        sig[name]['reject']=pd.DataFrame(reject,index=ecg_channels).T
        
        sig[name]['blocks']=pd.DataFrame(blocks,index=ecg_channels).T
        sig[name]['acceptD']=pd.DataFrame(acceptD,index=ecg_channels).T
        sig[name]['rejectD']=pd.DataFrame(rejectD,index=ecg_channels).T
        sig[name]['allPeaks']=allPeaks
        
        sig[name]['rejectSort']=pd.DataFrame(rejectSort,index=ecg_channels).T
        sig[name]['density']=pd.DataFrame(density,index=ecg_channels).T
        sig[name]['ecgScore']=pd.DataFrame(ecgScore,index=ecg_channels).T
        sig[name]['acceptedHR']=pd.DataFrame(acceptedHR,index=ecg_channels).T
        sig[name]['segRPeaks']=pd.DataFrame(segRPeaks,index=ecg_channels).T
        sig[name]['clean']=pd.DataFrame(clean,index=ecg_channels).T
        sig[name]['SNR']=pd.DataFrame(SNR,index=ecg_channels).T
        sig[name]['avgpeak']=pd.DataFrame(avgpeak,index=ecg_channels).T
        sig[name]['stdpeak']=pd.DataFrame(stdpeak,index=ecg_channels).T
        sig[name]['bl_noise']=pd.DataFrame(bl_noise,index=ecg_channels).T
        sig[name]['templates']=templates
        sig[name]['thresh_templates']=thresh_templates
        sig[name]['msqi_val']=pd.DataFrame(msqi_val,index=ecg_channels).T
        sig[name]['msqi_hr']=pd.DataFrame(msqi_hr,index=ecg_channels).T
        sig[name]['PSD_SNR']=pd.DataFrame(PSD_SNR,index=ecg_channels).T
        sig[name]['basSQI']=pd.DataFrame(basSQI,index=ecg_channels).T
        sig[name]['pSQI']=pd.DataFrame(pSQI,index=ecg_channels).T
        sig[name]['iorSQI']=pd.DataFrame(iorSQI,index=ecg_channels).T
        sig[name]['hosSQI']=pd.DataFrame(hosSQI,index=ecg_channels).T


        
    elif name.endswith('_PPG'):
        
        thresh_templates=[]

        
        ## Bandpass Filter
        print("ppg")
        fh=0.7
        fc=3.5
        order=3
        
        b, a = signal.butter(order, fc/(ppg_fs/2),'low')
        bh, ah = signal.butter(order, fh/(ppg_fs/2),'high')
        
        thresh_templates_temp=[]
        thresh_templates=[]
        pSQI=[]
        ACamp=[]
        DCamp=[]
        clean=[]
        working_data=[]
        measures=[]

        for k, color in enumerate(ppg_channels):
            # filt_temp=RSIG.bw_remove(-sig[name]['raw'][color],ppg_fs)
            filt_temp=signal.filtfilt(bh, ah,-sig[name]['raw'][color])
            clean.append(filt_temp)
            
            filt_temp_resamp=signal.resample(filt_temp,len(filt_temp)*10)
            new_ppg_fs=ppg_fs*10
            
            temp_working_data, temp_measures = hp.process_segmentwise(filt_temp_resamp,sample_rate=new_ppg_fs,high_precision=False,segment_width=10,segment_overlap=0.8,segment_min_size=2,bpmmax=120,clean_rr=True,clean_rr_method='z-score')
            hp.segment_plotter(temp_working_data, temp_measures,title='HR Signal Peak Detection from '+name+'_'+color,path='plots/'+name+'/'+color)
            
            
            median_rr=RSIG.calc_ppgbasedFeatures(-sig[name]['raw'][color],filt_temp,temp_working_data,ppg_fs,color)
            
            try:
                for z,seg in enumerate(temp_working_data['segment_indices'][color]):
                   thresh_templates_seg,_=RSIG.extract_beatTemplates(data=filt_temp[seg[0]:seg[1]],
                                                                 rpeaks=np.array(temp_working_data['peaklist'][color][z])[temp_working_data['binary_peaklist'][color][z].astype(bool)].tolist(),
                                                                 sampling_rate=ppg_fs, 
                                                                 before=median_rr/2, 
                                                                 after=median_rr/2)
                   
                   thresh_templates_temp.extend(thresh_templates_seg)
                   
            except Exception as ex:
               print(traceback.format_exc())
               pass
            
                                
            pSQI_temp, ACamp_temp, DCamp_temp=RSIG.perfusion_SQI(-sig[name]['raw'][color], 
                                                                          ppg_fs,
                                                                          np.array(thresh_templates_temp))
            
            pSQI.append(pSQI_temp)
            ACamp.append(ACamp_temp)
            DCamp.append(DCamp_temp)
            working_data.append(temp_working_data)
            measures.append(temp_measures)
            thresh_templates.append(thresh_templates_temp)
            
        sig[name]['clean']=pd.DataFrame(clean,index=ppg_channels).T
        sig[name]['working_data']=pd.DataFrame(working_data,index=ppg_channels).T
        sig[name]['measures']=pd.DataFrame(measures,index=ppg_channels).T
        sig[name]['thresh_templates']=thresh_templates
        sig[name]['pSQI']=pd.DataFrame(pSQI,index=ppg_channels).T
        sig[name]['ACamp']=pd.DataFrame(ACamp,index=ppg_channels).T
        sig[name]['DCamp']=pd.DataFrame(DCamp,index=ppg_channels).T

        
        
       
    elif name.endswith('_PPGECG'):
        d=Detectors(ppgecg_fs)
        c=HRV(ppgecg_fs)
        print("ppgecg")
        clean=[]
        twoAve=[]
        myant=[]
        accept=[]
        reject=[]
        blocks=[]
        acceptD=[]
        rejectD=[]
        allPeaks=[]
        rejectSort=[]
        density=[]
        ecgScore=[]
        acceptedHR=[]
        segRPeaks=[]
        SNR=[]
        SNR_rmse=[]
        avgpeak=[]
        stdpeak=[]
        bl_noise=[]
        templates=[]
        thresh_templates=[]
        msqi_val=[]
        msqi_hr=[]
        PSD_SNR=[]
        basSQI=[]
        pSQI=[]
        iorSQI=[]
        
        
          
        for k,chan in enumerate(ppgecg_cols):
            # if ppg_fs>58:
            #     sig_temp=RSIG.preprocess_data(sig[name]['raw'].iloc[:,k].to_numpy(),ppg_fs)
            # else:
            #     sig_temp=sig[name]['raw'].iloc[:,k].to_numpy()
                
            SNR_temp,SNR_rmse_temp,avgpeak_temp,stdpeak_temp,bl_noise_temp,filt_temp,rpeaks,thresh_rpeaks,templates_temp,thresh_templates_temp=RSIG.calc_RbasedFeatures(sig[name]['raw'].iloc[:,k].to_numpy(),ppgecg_fs)
            
            PSD_SNR_temp,pSQI_temp,iorSQI_temp,basSQI_temp=RSIG.frequency_analysis(filt_temp,ppgecg_fs)
            
            segment_len = 10 # seconds
            segment_ovr =  5 # seconds
            # epoching 
            ecg_f_segmented, _, _ = ama.epoching(filt_temp, round(segment_len * ppgecg_fs),round(segment_ovr * ppgecg_fs) )
            # ecg_f_segmented as [samples, epochs]
            ecg_f_segmented = np.squeeze(ecg_f_segmented)
  
            # HR and MSQI
            msqis, hrs, _ = msqi_bw_ama(ecg_f_segmented, ppgecg_fs)
            #_,filt_temp=RSIG.rpeak_detection(sig_temp,ppg_fs)
            clean.append(filt_temp)
            allPeaks.append(d.combinedPeaks(sig[name]['raw'].iloc[:,k].to_numpy()))

            twoAve.append(d.twoave)
            myant.append(d.myant)
            accept.append(thresh_rpeaks)
            reject.append(d.rejectedPeaks(sig[name]['raw'].iloc[:,k].to_numpy()))
            blocks.append(d.fullBlockInfo())
            acceptD.append(d.acceptedDetectors())
            rejectD.append(d.rejectedDetectors())
            allPeaks.append(d.combinedPeaks(sig[name]['raw'].iloc[:,k].to_numpy()))
            rejectSort.append(d.rejectSorted())
            density.append(d.detectionQuality())
            ecgScore.append(d.ecg_Score(sig[name]['raw'].iloc[:,k].to_numpy()))
            acceptedHR.append(d.acceptedHR())
            segRPeaks.append(d.segmentedRPeaks())
            SNR.append(SNR_temp)
            SNR_rmse.append(SNR_rmse_temp)
            avgpeak.append(avgpeak_temp)
            stdpeak.append(stdpeak_temp)
            bl_noise.append(bl_noise_temp.flatten())
            templates.append(templates_temp)
            thresh_templates.append(thresh_templates_temp)
            msqi_val.append(msqis)
            msqi_hr.append(hrs)
            PSD_SNR.append(PSD_SNR_temp)
            basSQI.append(basSQI_temp)
            pSQI.append(pSQI_temp)
            iorSQI.append(iorSQI_temp)
        
        sig[name]['twoAve']=pd.DataFrame(twoAve,index=ppgecg_channels).T
        sig[name]['myant']=pd.DataFrame(myant,index=ppgecg_channels).T
        sig[name]['accept']=pd.DataFrame(accept,index=ppgecg_channels).T
        sig[name]['reject']=pd.DataFrame(reject,index=ppgecg_channels).T
        
        sig[name]['blocks']=pd.DataFrame(blocks,index=ppgecg_channels).T
        sig[name]['acceptD']=pd.DataFrame(acceptD,index=ppgecg_channels).T
        sig[name]['rejectD']=pd.DataFrame(rejectD,index=ppgecg_channels).T
        sig[name]['allPeaks']=allPeaks
        
        sig[name]['rejectSort']=pd.DataFrame(rejectSort,index=ppgecg_channels).T
        sig[name]['density']=pd.DataFrame(density,index=ppgecg_channels).T
        sig[name]['ecgScore']=pd.DataFrame(ecgScore,index=ppgecg_channels).T
        sig[name]['acceptedHR']=pd.DataFrame(acceptedHR,index=ppgecg_channels).T
        sig[name]['segRPeaks']=pd.DataFrame(segRPeaks,index=ppgecg_channels).T
        sig[name]['clean']=pd.DataFrame(clean,index=ppgecg_channels).T
        sig[name]['SNR']=pd.DataFrame(SNR,index=ppgecg_channels).T
        sig[name]['avgpeak']=pd.DataFrame(avgpeak,index=ppgecg_channels).T
        sig[name]['stdpeak']=pd.DataFrame(stdpeak,index=ppgecg_channels).T
        sig[name]['bl_noise']=pd.DataFrame(bl_noise,index=ppgecg_channels).T
        sig[name]['templates']=templates
        sig[name]['thresh_templates']=thresh_templates

        sig[name]['msqi_val']=pd.DataFrame(msqi_val,index=ppgecg_channels).T
        sig[name]['msqi_hr']=pd.DataFrame(msqi_hr,index=ppgecg_channels).T
        
        sig[name]['PSD_SNR']=pd.DataFrame(msqi_hr,index=ppgecg_channels).T
        sig[name]['basSQI']=pd.DataFrame(msqi_hr,index=ppgecg_channels).T
    

#%% Data segementer for breathing rate algo
def segment_data(data, window_size_sec, window_shift_sec, fs):
    '''
    Parameters
    ----------
    data                : Signal data
    window_size_sec     : Window size in seconds
    window_shift_sec    : Window shift in seconds

    Returns
    -------
    buffered_data : (n,n) Buffer array
    
    '''
    
    #Window size = 10s; window shift = 1s
    window_size = window_size_sec * fs #in samples, 10
    window_shift = window_shift_sec * fs #in samples, 10
    window_size = int(window_size)
    window_shift = int(window_shift)
    num_windows = int(np.floor(len(data)/window_shift)) - 1
    total_length = int(round(window_shift * (num_windows + 1)))
    
    data_rev = data[0:total_length]
    
    segmented_data=np.zeros((window_size,num_windows+1))
    
    i = 0
    cl_ct = 0
    first_iter = True
    while i < len(data_rev):
        if first_iter:
              segmented_data[:,cl_ct] = data_rev[:window_size]
              i += window_shift
              cl_ct += 1
             
              first_iter = False
        else:
              if i+window_size<=len(data_rev):
                  segmented_data[:,cl_ct] = data_rev[i:i+window_size]
                  i += window_shift
                  cl_ct += 1
              else:
                  appnd_data = np.hstack([data_rev[i:], np.zeros(i+window_size-len(data_rev))])
                  segmented_data[:,cl_ct] = appnd_data
                  i += window_shift
                  cl_ct += 1
                 
    return segmented_data

#%% Windowing data

window_temp=[]
for name in sig:
    if name.endswith('_ECG'):
        for k in ecg_channels:
            #Segment data
            window_size = 10
            window_shift = 10
            window_temp.append(segment_data(sig[name]['raw'][k].to_numpy(), window_size, window_shift, ecg_fs))
    
        sig[name]['windowed_ecg']=window_temp





#%%Set initial values to -100 representing invalid Resp Rate, calc resp rate by window
temp_RR=[]
for name in sig:
    if name.endswith('_ECG'):

        for k,chan in enumerate(ecg_channels):        
            rw1, cl1 = sig[name]['windowed_ecg'][k].shape      
            
            RespRate = np.zeros(cl1) - 100
                    
            # ECG Channel 1 
            for iCL in range(cl1):
                win_ecg_ch1 = sig[name]['windowed_ecg'][k][:,iCL]
                win_accX = []
                win_accY = []
                win_accZ = []
                
                RespRate[iCL] = Final_Resp_Rate.get_Final_RespRate(win_ecg_ch1, win_accX, win_accY, win_accZ, ecg_fs, 0)
            temp_RR.append(RespRate)
                
        sig[name]['RespRate']=temp_RR
     
            
#%% Save Analyzed Data
with open(path+"/analyzed_data_pickle.txt", "wb") as fp:   #Pickling
    pickle.dump(sig, fp)
# #%% Load Analyzed Data
# with open(path+"/converted_data_ECG_pickle.txt", "rb") as fp:
#     sig=pickle.load(fp)

# %% Masimo Full Graphs

#%%% Plotting

lst=["ID01_afe4950v2_chestskin_seated","ID01_afe4950v2_chestskin_top1","ID01_afe4950v2_chestskin_pressed_seated","ID01_afe4950v2_chestskin_pressed_top1"]

uniqueNames=list(set([name.split('-')[0] for name in sig]))

for unique in uniqueNames:

    lst=[title for title in sig if title.split('-')[0] == unique]
    
    fig = make_subplots(
          rows=3, cols=3,
          subplot_titles=("ECG Channel 1","Accel X","Core Temp",
                          "ECG Channel 2","Accel Y",
                          "ECG Channel 3","Accel Z"
                          ),
          column_widths=[0.4,0.35,0.25],
          specs=[[{}, {}, {}],
                 [{}, {}, None],
                 [{}, {}, None],
                ],
          shared_xaxes='all',
          shared_yaxes='columns',
          vertical_spacing=0.08,
          horizontal_spacing=0.08)
      
    
    for name in lst:
    
        if name.endswith('_ECG'):
            for i,chan in enumerate(ecg_channels):
                fig.add_trace(go.Scatter(x=sig[name]['raw'].index, y=sig[name]['raw'][chan],name='Raw '+chan,mode='lines',legendgroup='raw'),
                              row=i+1, col=1)
                fig.add_trace(go.Scatter(x=sig[name]['raw'].index, y=sig[name]['clean'][chan],name='Filtered '+chan,mode='lines',legendgroup='filtered'),
                              row=i+1, col=1)
                fig.add_trace(go.Scatter(x=sig[name]['raw'].index[sig[name]['accept'][chan][~np.isnan(sig[name]['accept'][chan])].astype(int)], y=sig[name]['clean'][chan].iloc[sig[name]['accept'][chan][~np.isnan(sig[name]['accept'][chan])].astype(int)],name='Accepted Peaks '+chan,mode='markers',legendgroup="acceptmarkers"),
                              row=i+1, col=1)
                fig.add_trace(go.Scatter(x=sig[name]['raw'].index[sig[name]['reject'][chan][~np.isnan(sig[name]['reject'][chan])].astype(int)], y=sig[name]['clean'][chan].iloc[sig[name]['reject'][chan][~np.isnan(sig[name]['reject'][chan])].astype(int)],name='Rejected Peaks '+chan,mode='markers',marker_symbol='x',legendgroup="rejectmarkers"),
                              row=i+1, col=1)
        
        if name.endswith('_ACC'):           
             for i,chan in enumerate(acc_channels):
                 fig.add_trace(go.Scatter(x=sig[name]['raw'].index, y=sig[name]['raw'][chan],name='Raw '+chan,mode='lines',legendgroup='rawacc'),
                              row=i+1, col=2)
        
        if name.endswith('_TEMP'):
            fig.add_trace(go.Scatter(x=sig[name]['raw'].index, y=sig[name]['raw']['CoreTemp'],name='Core Body Temp',mode='lines',legendgroup='coretemp'),
                              row=1, col=3)
    
        # for i,color in enumerate(ppg_channels):
        #     fig.add_trace(go.Scatter(x=sig[name+'_PPG']['raw'][ppg_times[i]], y=sig[name+'_PPG']['clean'][color],name='Filtered '+color,mode='lines',visible='legendonly',legendgroup="PPG"+str(i)),
        #                   row=1, col=1)
        #     fig.add_trace(go.Scatter(x=sig[name+'_PPG']['raw'][ppg_times[i]], y=sig[name+'_PPG']['clean'][color],name='Filtered '+color,mode='lines',visible='legendonly',legendgroup="PPG"+str(i),showlegend=False),
        #                   row=2, col=1)
        #     fig.add_trace(go.Scatter(x=sig[name+'_PPG']['raw'][ppg_times[i]], y=sig[name+'_PPG']['clean'][color],name='Filtered '+color,mode='lines',visible='legendonly',legendgroup="PPG"+str(i),showlegend=False),
        #                   row=3, col=1)
    
        #     fig.add_trace(go.Scatter(x=[(arr[0]+((arr[1]-arr[0])/2))/ppg_fs for arr in sig[name+'_PPG']['measures'][color].loc['segment_indices']], y=sig[name+'_PPG']['measures'][color].loc['bpm'],name='HR PPG '+color,mode='lines+markers',visible='legendonly',legendgroup="PPG"+str(i)),
        #                   row=1, col=2)
        #     fig.add_trace(go.Scatter(x=[(arr[0]+((arr[1]-arr[0])/2))/ppg_fs for arr in sig[name+'_PPG']['measures'][color].loc['segment_indices']], y=sig[name+'_PPG']['measures'][color].loc['bpm'],name='HR PPG '+color,mode='lines+markers',visible='legendonly',legendgroup="PPG"+str(i),showlegend=False),
        #                   row=2, col=2)
        #     fig.add_trace(go.Scatter(x=[(arr[0]+((arr[1]-arr[0])/2))/ppg_fs for arr in sig[name+'_PPG']['measures'][color].loc['segment_indices']], y=sig[name+'_PPG']['measures'][color].loc['bpm'],name='HR PPG '+color,mode='lines+markers',visible='legendonly',legendgroup="PPG"+str(i),showlegend=False),
        #                   row=3, col=2)
        
        # fig.add_trace(go.Scatter(x=sig[name+'_masimo']['raw']['Timestamp'], y=sig[name+'_masimo']['raw']['PR bpm'],name='Reference HR Masimo',mode='lines+markers',visible='legendonly',legendgroup="masimo"),
        #                   row=1, col=2)
        # fig.add_trace(go.Scatter(x=sig[name+'_masimo']['raw']['Timestamp'], y=sig[name+'_masimo']['raw']['PR bpm'],name='Reference HR Masimo',mode='lines+markers',visible='legendonly',legendgroup="masimo"),
        #                   row=2, col=2)
        # fig.add_trace(go.Scatter(x=sig[name+'_masimo']['raw']['Timestamp'], y=sig[name+'_masimo']['raw']['PR bpm'],name='Reference HR Masimo',mode='lines+markers',visible='legendonly',legendgroup="masimo"),
        #                   row=3, col=2)
        
    # Update xaxis properties
    fig.update_xaxes(title_text="Time (sec)", row=3, col=2)
    
    # Update yaxis properties
    fig.update_yaxes(title_text="Voltage (mV)", row=2, col=1)
    fig.update_yaxes(title_text="Accel (A.U)", row=2, col=2)
    fig.update_yaxes(title_text="Temp (C)", row=1, col=3)
    
    
    # Update Figure Title 
    title=name.split('-')[0]
    
    fig.update_layout(height=700, width=1600,title_text= title,
                      title_x=0.5)
    
    plot(fig, filename= title+ "_plots.html")

#%% Masimo Template Plots

lst1=["Template Channel 1",
      "Template Channel 2",
      "Template Channel 3"]

lst2=["PSD Channel 1",
      "PSD Channel 2",
      "PSD Channel 3"]

lst3=["HR Channel 1",
      "HR Channel 2",
      "HR Channel 3"]

lst4=["BR Channel 1",
      "BR Channel 2",
      "BR Channel 3"]

plottitles=["DVT Ch1","DVT Ch2","DVT Ch3","AFE ECG Ch1", "PPG Red", "PPG IR", "PPG Green", "PPG Red-BB"]
plot2=["DVT PSD","AFE PSD","PPG PSD"]

uniqueNames=list(set([name.split('-')[0] for name in sig]))

for unique in uniqueNames:

    lst=[name for name in sig if name.split('-')[0] == unique]

    fig = make_subplots(
                rows=3, cols=4,
                subplot_titles=[name for tup in zip(lst1,lst2,lst3,lst4) for name in tup],
                shared_xaxes='columns',
                #shared_yaxes='columns',
                vertical_spacing=0.1,
                horizontal_spacing=0.07)
    
    for k,name in enumerate(lst):
    
        
        if name.endswith('_ECG'):
       
            for i,chan in enumerate(ecg_channels):
                
                freqs, psd = signal.welch(sig[name]['clean'][chan], ecg_fs, nperseg=(5*ecg_fs))
                fig.add_trace(go.Scatter(x=freqs, y=psd,name='PSD '+chan,mode='lines'),row=i+1, col=2)
        
                
                for j in range(len(sig[name]['thresh_templates'][i])):
                    fig.add_trace(go.Scatter(x=np.linspace(0,0.6,int(0.6*ecg_fs)),y=sig[name]['thresh_templates'][i][j,:],name='Template '+chan,mode='lines',line=dict(color="red"),showlegend=False,opacity=0.2),row=i+1, col=1)
                    
     
                temp_HR_time=[]
                temp_HR_val=[]
                for arr in sig[name]['acceptedHR'][chan].iloc[:]:
                    if arr is not None:
                        temp_HR_time.append(arr[:,0])
                        temp_HR_val.append(arr[:,1])
                try:
                    fig.add_trace(go.Scatter(x=np.concatenate(temp_HR_time, axis=0), y=np.concatenate(temp_HR_val, axis=0),name='HR '+chan,mode='lines+markers',legendgroup=str(i)),
                              row=i+1, col=3)
                except Exception as ex:
                    continue
                
                try:
                    fig.add_trace(go.Scatter(x=np.linspace(0,len(sig[name]['clean'][chan]),len(sig[name]['RespRate'][i]))[np.where(sig[name]['RespRate'][i]!=-100)],y=sig[name]['RespRate'][i][np.where(sig[name]['RespRate'][i]!=-100)],name='BR '+chan,mode='lines+markers',legendgroup=str(i)),
                          row=i+1, col=4)
                except Exception as ex:
                    continue
    
            # for i,chan in enumerate(ppg_channels):
                
            #     freqs, psd = signal.welch(sig[name+'_PPG']['clean'][chan], ppg_fs, nperseg=(10*ppg_fs))
            #     fig.add_trace(go.Scatter(x=freqs, y=psd,name='PSD '+plottitles[i+4],mode='lines'),row=4, col=3)
                
            #     for z,seg in enumerate(sig[name+'_PPG']['working_data'].loc['segment_indices'][chan]):
               
            #         median_rr=RSIG.calc_ppgbasedFeatures(sig,name,chan,ppg_fs)
               
            #         try:
            #             thresh_templates,_=RSIG.extract_beatTemplates(data=sig[name+'_PPG']['clean'][chan][seg[0]:seg[1]],
            #                                                           rpeaks=np.array(sig[name+'_PPG']['working_data'].loc['peaklist'][chan][z])[sig[name+'_PPG']['working_data'].loc['binary_peaklist'][chan][z].astype(bool)].tolist(),
            #                                                           sampling_rate=ppg_fs, 
            #                                                           before=median_rr/2, 
            #                                                           after=median_rr/2)
            #             for item in thresh_templates:
            #                 fig.add_trace(go.Scatter(x=np.linspace(0,
            #                                                       median_rr,
            #                                                       len(item)),
            #                                                         y=item,
            #                                                         name='Template '+plottitles[i+4],mode='lines',line=dict(color="magenta"),showlegend=False,opacity=0.01),row=2+(i//2), col=(((1+i)%3)+1))
            #         except Exception as ex:
            #             print(traceback.format_exc())
            #             pass
        
    # # Update xaxis properties
    fig.update_xaxes(title_text="Time (sec)", row=3, col=2)
    
    
    # # Update yaxis properties
    fig.update_yaxes(title_text="Voltage (mV)", row=2, col=1)
    fig.update_yaxes(title_text="PSD (dB/Hz)", row=2, col=2)
    fig.update_yaxes(title_text="BPM", row=2, col=3)
    
        # Update Figure Title 
    title=title=name.split('-')[0]
    
    fig.update_layout(height=950, width=1300,title_text= title,
                          title_x=0.5)
    
    plot(fig, filename= title+ "_templates.html")    


#%% One Off Metrics 
plottitles=["% Useable HR","% Peaks Removed",
            "ECG Peak Amp","STD Peak Amp",
            "Mean Baseline Noise","Max Baseline Noise",
            "ECG SNR","Frequency Based SNR",
            "MSQI","In Out SQI",
            "BasSQI","Peak SQI",
            "High Order SQI"]

uniqueNames=list(set([name.split('-')[0] for name in sig]))

for unique in uniqueNames:

    lst=[name for name in sig if name.split('-')[0] == unique]

    fig = make_subplots(
            rows=math.ceil(len(plottitles)/2.0), cols=2,
            subplot_titles=plottitles,
            
            # column_widths=[0.65,0.35],
            # shared_xaxes='columns',
            #shared_yaxes='columns',
            vertical_spacing=0.05,
            horizontal_spacing=0.07)
    
    
    for k,name in enumerate(lst): 
        
        if name.endswith('_ECG'):
            #for i,chan in enumerate(ecg_channels):
            fig.add_trace(go.Bar(x=ecg_channels,
                                  y=sig[name]['ecgScore'].iloc[0],
                                  text = sig[name]['ecgScore'].iloc[0],
                                  textposition='auto',
                                  name='% Useable HR',
                                  legendgroup="%HR"),
                          row=1,
                          col=1)
            
            fig.add_trace(go.Bar(x=ecg_channels,
                                  y=[1-len(sig[name]['thresh_templates'][0])/len(sig[name]['templates'][0]),1-len(sig[name]['thresh_templates'][1])/len(sig[name]['templates'][1]),1-len(sig[name]['thresh_templates'][2])/len(sig[name]['templates'][2])],
                                  text = [round((1-len(sig[name]['thresh_templates'][0])/len(sig[name]['templates'][0]))*100,2),round((1-len(sig[name]['thresh_templates'][1])/len(sig[name]['templates'][1]))*100,2),round((1-len(sig[name]['thresh_templates'][2])/len(sig[name]['templates'][2]))*100,2)],
                                  textposition='auto',
                                  name='% Peaks Removed by Thresh',
                                  legendgroup="%Removed"),
                          row=1,
                          col=2)
            
            fig.add_trace(go.Bar(x=ecg_channels,
                                  y=sig[name]['avgpeak'].iloc[0],
                                  text = round(sig[name]['avgpeak'].iloc[0],2),
                                  textposition='auto',
                                  name='AVG Peak Amp',
                                  legendgroup="peakamp"),
                          row=2,
                          col=1)
            
            fig.add_trace(go.Bar(x=ecg_channels,
                                  y=sig[name]['stdpeak'].iloc[0],
                                  text = round(sig[name]['stdpeak'].iloc[0],2),
                                  textposition='auto',
                                  name='AVG STD Peak Amp',
                                  legendgroup="stdamp"),
                          row=2,
                          col=2)
            
            fig.add_trace(go.Bar(x=ecg_channels,
                                  y=sig[name]['SNR'].iloc[0],
                                  text = round(sig[name]['SNR'].iloc[0],2),
                                  textposition='auto',
                                  name='AVG SNR',
                                  legendgroup="snr"),
                          row=4,
                          col=1)
            
            fig.add_trace(go.Bar(x=ecg_channels,
                                  y=sig[name]['PSD_SNR'].iloc[0],
                                  text = round(sig[name]['PSD_SNR'].iloc[0],2),
                                  textposition='auto',
                                  name='AVG Freq SNR',
                                  legendgroup="freqsnr"),
                          row=4,
                          col=2)
            
            fig.add_trace(go.Bar(x=ecg_channels,
                                  y=[np.mean(sig[name]['msqi_val']['Ch1']),np.mean(sig[name]['msqi_val']['Ch2']),np.mean(sig[name]['msqi_val']['Ch3'])],
                                  text = [round(np.mean(sig[name]['msqi_val']['Ch1']),2),round(np.mean(sig[name]['msqi_val']['Ch2']),2),round(np.mean(sig[name]['msqi_val']['Ch3']),2)],
                                  textposition='auto',
                                  name='Mod SQI',
                                  legendgroup="msqi"),
                          row=5,
                          col=1)
            
            fig.add_trace(go.Bar(x=ecg_channels, 
                                  y=[np.max(sig[name]['iorSQI']['Ch1']),np.max(sig[name]['iorSQI']['Ch2']),np.max(sig[name]['iorSQI']['Ch3'])],
                                  text =[round(np.max(sig[name]['iorSQI']['Ch1']),2),round(np.max(sig[name]['iorSQI']['Ch2']),2),round(np.max(sig[name]['iorSQI']['Ch3']),2)], 
                                  textposition='auto',
                                  name='In Out SQI',
                                  legendgroup="iorSQI"),
                          row=5, 
                          col=2)
            
            fig.add_trace(go.Bar(x=ecg_channels, 
                                  y=[np.max(sig[name]['pSQI']['Ch1']),np.max(sig[name]['pSQI']['Ch2']),np.max(sig[name]['pSQI']['Ch3'])],
                                  text =[round(np.max(sig[name]['pSQI']['Ch1']),2),round(np.max(sig[name]['pSQI']['Ch2']),2),round(np.max(sig[name]['pSQI']['Ch3']),2)], 
                                  textposition='auto',
                                  name='Peak SQI',
                                  legendgroup="pSQI"),
                          row=6, 
                          col=2)
            
            fig.add_trace(go.Bar(x=ecg_channels, 
                                  y=[np.max(sig[name]['hosSQI']['Ch1']),np.max(sig[name]['hosSQI']['Ch2']),np.max(sig[name]['hosSQI']['Ch3'])],
                                  text =[round(np.max(sig[name]['hosSQI']['Ch1']),2),round(np.max(sig[name]['hosSQI']['Ch2']),2),round(np.max(sig[name]['hosSQI']['Ch3']),2)], 
                                  textposition='auto',
                                  name='High Order Stats',
                                  legendgroup="hosSQI"),
                          row=7, 
                          col=1)
            
            fig.add_trace(go.Bar(x=ecg_channels, 
                                  y=[np.mean(sig[name]['bl_noise']['Ch1']),np.mean(sig[name]['bl_noise']['Ch2']),np.mean(sig[name]['bl_noise']['Ch3'])],
                                  text =[round(np.mean(sig[name]['bl_noise']['Ch1']),2),round(np.mean(sig[name]['bl_noise']['Ch2']),2),round(np.mean(sig[name]['bl_noise']['Ch3']),2)], 
                                  textposition='auto',
                                  name='AVG BL Noise',
                                  legendgroup="meanblnoise"),
                          row=3, 
                          col=1)
            
            fig.add_trace(go.Bar(x=ecg_channels, 
                                  y=[np.max(sig[name]['bl_noise']['Ch1']),np.max(sig[name]['bl_noise']['Ch2']),np.max(sig[name]['bl_noise']['Ch3'])],
                                  text =[round(np.max(sig[name]['bl_noise']['Ch1']),2),round(np.max(sig[name]['bl_noise']['Ch2']),2),round(np.max(sig[name]['bl_noise']['Ch3']),2)], 
                                  textposition='auto',
                                  name='Max BL Noise',
                                  legendgroup="maxblnoise"),
                          row=3, 
                          col=2)
            
            fig.add_trace(go.Bar(x=ecg_channels, 
                                  y=[np.max(sig[name]['basSQI']['Ch1']),np.max(sig[name]['basSQI']['Ch2']),np.max(sig[name]['basSQI']['Ch3'])],
                                  text =[round(np.max(sig[name]['basSQI']['Ch1']),2),round(np.max(sig[name]['basSQI']['Ch2']),2),round(np.max(sig[name]['basSQI']['Ch3']),2)], 
                                  textposition='auto',
                                  name='Baseline SQI',
                                  legendgroup="basSQI"),
                          row=6, 
                          col=1)
            
    
    
        elif name.endswith('PPGECG'):
            #for j,chan in enumerate(ppgecg_channels):
            fig.add_trace(go.Bar(x=ppgecg_channels, 
                                  y=sig[name]['ecgScore'].iloc[0],
                                  text =sig[name]['ecgScore'].iloc[0], 
                                  textposition='auto',
                                  name='AFE % Useable HR',
                                  legendgroup="%HR"),
                          row=1, 
                          col=1)
            
            fig.add_trace(go.Bar(x=ppgecg_channels,
                                  y=[1-len(sig[name]['thresh_templates'][0])/len(sig[name]['templates'][0]),1-len(sig[name]['thresh_templates'][1])/len(sig[name]['templates'][1])],
                                  text = [round((1-len(sig[name]['thresh_templates'][0])/len(sig[name]['templates'][0]))*100,2),round((1-len(sig[name]['thresh_templates'][1])/len(sig[name]['templates'][1]))*100,2)],
                                  textposition='auto',
                                  name='AFE % Peaks Removed by Thresh',
                                  legendgroup="%Removed"),
                          row=1,
                          col=2)
            
            fig.add_trace(go.Bar(x=ppgecg_channels, 
                                  y=sig[name]['avgpeak'].iloc[0]*1000,
                                  text =round(sig[name]['avgpeak'].iloc[0]*1000,2), 
                                  textposition='auto',
                                  name='AFE AVG Peak Amp',
                                  legendgroup="peakamp"),
                          row=2, 
                          col=1)
            
            fig.add_trace(go.Bar(x=ppgecg_channels, 
                                  y=sig[name]['SNR'].iloc[0],
                                  text =round(sig[name]['SNR'].iloc[0],2), 
                                  textposition='auto',
                                  name='AFE AVG SNR',
                                  legendgroup="snr"),
                          row=2, 
                          col=2)
            
            fig.add_trace(go.Bar(x=ppgecg_channels, 
                                  y=sig[name]['PSD_SNR'].iloc[0],
                                  text =round(sig[name]['PSD_SNR'].iloc[0],2), 
                                  textposition='auto',
                                  name='AFE AVG Freq SNR',
                                  legendgroup="freqsnr"),
                          row=3, 
                          col=1)
            
            fig.add_trace(go.Bar(x=ppgecg_channels, 
                                  y=[np.mean(sig[name]['msqi_val']['Ch1']),np.mean(sig[name]['msqi_val']['Ch2'])],
                                  text =[round(np.mean(sig[name]['msqi_val']['Ch1']),2),round(np.mean(sig[name]['msqi_val']['Ch2']),2)], 
                                  textposition='auto',
                                  name='AFE AVG Freq SNR',
                                  legendgroup="msqi"),
                          row=3, 
                          col=2)
            
            fig.add_trace(go.Bar(x=ppgecg_channels, 
                                  y=[np.mean(sig[name]['bl_noise']['Ch1'])*1000,np.mean(sig[name]['bl_noise']['Ch2'])*1000],
                                  text =[round(np.mean(sig[name]['bl_noise']['Ch1'])*1000,2),round(np.mean(sig[name]['bl_noise']['Ch2'])*1000,2)], 
                                  textposition='auto',
                                  name='AFE AVG BL Noise',
                                  legendgroup="meanblnoise"),
                          row=4, 
                          col=1)
            
            fig.add_trace(go.Bar(x=ppgecg_channels, 
                                  y=[np.max(sig[name]['bl_noise']['Ch1'])*1000,np.max(sig[name]['bl_noise']['Ch2'])*1000],
                                  text =[round(np.max(sig[name]['bl_noise']['Ch1'])*1000,2),round(np.max(sig[name]['bl_noise']['Ch2'])*1000,2)], 
                                  textposition='auto',
                                  name='AFE Max BL Noise',
                                  legendgroup="maxblnoise"),
                          row=4, 
                          col=2)
        
    
        fig.update_xaxes(title_text="Channel", row=7, col=1)
        fig.update_xaxes(title_text="Channel", row=7, col=2)
        
        # Update yaxis properties
        fig.update_yaxes(title_text="Percent", row=1, col=1)
        fig.update_yaxes(title_text="mV", row=2, col=1)
        fig.update_yaxes(title_text="mV", row=3, col=1)
        fig.update_yaxes(title_text="dB", row=4, col=1)
        fig.update_yaxes(title_text="dB", row=5, col=1)
        fig.update_yaxes(title_text="dB", row=6, col=1)
        fig.update_yaxes(title_text="dB", row=7, col=1)

    
    
        
        
        # Update Figure Title 
    title=name.split('-')[0]
        
    fig.update_layout(height=1200, width=900,title_text= title,
                          title_x=0.5)
        
    plot(fig, filename= title+'_Metrics.html')