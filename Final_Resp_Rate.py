
import Resp_Rate_ECG
import Resp_Rate_IMU

__version__ = '1.0.0'

def get_Final_RespRate(ECG, ACCX, ACCY, ACCZ, ECG_fs, Acc_fs):
    """Extract data from the database.

    Parameters
    ----------
    ECG             : ECG data
    ACCX            : Accelerometer X-axis
    ACCY            : Accelerometer Y-axis
    ACCZ            : Accelerometer Z-axis
    ECG_fs          : ECG sampling frequency
    Acc_fs          : Accelerometer sampling frequency

    Returns
    -------
    Final_RespRate  : Final Respiratory Rate

    """
    
    ###########################################################################
    #IMU algorithm
    if len(ACCX)!=0 and len(ACCY)!=0 and len(ACCZ)!=0:
        resp_obj_IMU = Resp_Rate_IMU.Respiratory_Rate_IMU(sampling_frequency=Acc_fs) 
        _, Resp_Rate_Acc = resp_obj_IMU.extract_respiration_ACC(ACCX, ACCY, ACCZ)
    else:
        Resp_Rate_Acc = 0

    ###########################################################################
    #ECG algorithm
    if len(ECG)!=0:
        sf_up = 4
        resp_obj_ECG = Resp_Rate_ECG.Respiratory_Rate_ECG(sampling_frequency=ECG_fs) 
        _, Resp_Rate_ECGamp = resp_obj_ECG.extract_respiration_ECGbeat_amp(ECG, sf_up)
    else:
        Resp_Rate_ECGamp = 0
    
    ###########################################################################
    #Combine using weighted average
    weight_Acc_RespRate = 1.5
    weight_ECG_RespRate = 1.1
    
    if Resp_Rate_Acc!=0 and Resp_Rate_ECGamp!=0:
        final_RespRate = (weight_Acc_RespRate * Resp_Rate_Acc) + (weight_ECG_RespRate * Resp_Rate_ECGamp)
        final_RespRate = final_RespRate / (weight_Acc_RespRate + weight_ECG_RespRate)
    elif Resp_Rate_Acc!=0:
        final_RespRate = Resp_Rate_Acc
    elif Resp_Rate_ECGamp!=0:
        final_RespRate = Resp_Rate_ECGamp
    else:
        print("Invalid Respiratory Rate!")
        final_RespRate = -100
           
    return final_RespRate