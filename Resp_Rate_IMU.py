
from scipy import signal
from sklearn.decomposition import PCA
import numpy as np


class Respiratory_Rate_IMU(object):
    '''
    Respiratory Rate class
    input:
        sampling_frequency          :   sampling frequency

    output:
        respiratory rate            :   Estimated respiratory rate

        
    '''  
    
    __version__ = '1.0.0'
    
    def __init__(self, sampling_frequency=25):

        self.sampling_frequency = sampling_frequency
        
    def data_normalize(self, ACC_X, ACC_Y, ACC_Z):
        '''
        input:
            ACC_X       : Raw accelerometer data in X direction
            ACC_Y       : Raw accelerometer data in Y direction 
            ACC_Z       : Raw accelerometer data in Z direction
    
        output:
            ACC_X_Norm  : Normalized accelerometer data in X direction
            ACC_Y_Norm  : Normalized accelerometer data in Y direction 
            ACC_Z_Norm  : Normalized accelerometer data in Z direction
            
        Note:
            For UW module (LED outward and on the left): 
                X - downward (towards and perpendicular to ground)
                Y - Left (parallel to ground)
                Z - inwards (through body)
        
        '''
        # Accelerometer full scale range = +/- 2g
        # LSB sensitivity = 16384 LSB/g
        # Converting units from volts to g's
        gConst = 16384
        accDataX = [x / gConst for x in ACC_X]
        accDataY = [x / gConst for x in ACC_Y]
        accDataZ = [x / gConst for x in ACC_Z]
        
        return accDataX, accDataY, accDataZ
    
    def data_adapt_filter(self, data, EE): #iir_bpfilter
        
        if EE<10: #=='low':
            forder = 2
            cutoff_hp = 0.2
            cutoff_lp = 0.4 
            rp = 6 
            rs = 15
        elif EE>=10 and EE<30: #=='median':
            forder = 2
            cutoff_hp = 0.2
            cutoff_lp = 0.6 
            rp = 9 
            rs = 15
        elif EE>=30: #=='high':
            forder = 2
            cutoff_hp = 0.3
            cutoff_lp = 0.7 
            rp = 3 
            rs = 15
                
        b, a = signal.iirfilter(forder, [cutoff_hp/(self.sampling_frequency/2), cutoff_lp/(self.sampling_frequency/2)], rp=rp, rs=rs, btype='bandpass',analog=False, ftype='butter')
        
        #Filter signal
        filtered_data = signal.lfilter(b, a, data)
        
        return filtered_data
       
    def data_filter(self, data, forder, cutoff_lp, cutoff_hp, ftype, fs):
        
        #Filter signal
        if ftype=='low':
            b_lp, a_lp = signal.butter(forder, cutoff_lp/(fs/2), 'lowpass')
            filtered_data = signal.lfilter(b_lp, a_lp, data)
            
        elif ftype=='high':
            b_hp, a_hp = signal.butter(forder, cutoff_hp/(fs/2), 'highpass')
            filtered_data = signal.lfilter(b_hp, a_hp, data)
            
        elif ftype=='bp':
            b_lp, a_lp = signal.butter(forder, cutoff_lp/(fs/2), 'lowpass')
            b_hp, a_hp = signal.butter(forder, cutoff_hp/(fs/2), 'highpass')
            data_hpf = signal.lfilter(b_hp, a_hp, data) #lfilter
            filtered_data = signal.lfilter(b_lp, a_lp, data_hpf)
            
        elif ftype=='bs':
            b_bs, a_bs = signal.butter(forder, [cutoff_hp/(fs/2), cutoff_lp/(fs/2)], 'bandstop') 
            filtered_data = signal.lfilter(b_bs, a_bs, data)
        
        return filtered_data
    
    #Get combined acceleration signal
    def acc_sig_calc(self, ACC_X, ACC_Y, ACC_Z):
        
        AccX_dif_sqr = [(x - ACC_X[i - 1])**2 for i, x in enumerate(ACC_X)][1:]
        AccY_dif_sqr = [(x - ACC_Y[i - 1])**2 for i, x in enumerate(ACC_Y)][1:]
        AccZ_dif_sqr = [(x - ACC_Z[i - 1])**2 for i, x in enumerate(ACC_Z)][1:]
        
        ACC_Add = np.array(AccX_dif_sqr) + np.array(AccY_dif_sqr) + np.array(AccZ_dif_sqr)
        
        acc_sig = ACC_Add**0.5
        
        return acc_sig
    
    def freq_analysis(self, data, fs):
        
        freqs, psd = signal.periodogram(data, fs)
        
        idx_br_range = (freqs>=(5/60))*(freqs<(60/60)) # between 5 brpm to 60 brpm
        freqs_br_range = freqs[np.where(idx_br_range)]
        psd_br_range = psd[np.where(idx_br_range)]
        
        max_freq = freqs_br_range[np.argmax(psd_br_range)]
        Y = max_freq * 60
        
        return Y
     
    #Get Respiration signal and rate from accelerometer
    def extract_respiration_ACC(self, ACC_X, ACC_Y, ACC_Z):
        
        Resp_Seq = []
        Resp_rate = 0
        
        #Remove DC
        ACC_X = ACC_X - np.mean(ACC_X)
        ACC_Y = ACC_Y - np.mean(ACC_Y)
        ACC_Z = ACC_Z - np.mean(ACC_Z)        

        #Normalize data
        norm_accX, norm_accY, norm_accZ = self.data_normalize(ACC_X, ACC_Y, ACC_Z)
        
        #Check Energy Expenditure 
        acc_sig = self.acc_sig_calc(norm_accX, norm_accY, norm_accZ)
        EE = np.sum(acc_sig)
        #print(EE)
        
        #Filter Data
        filt_accY = self.data_adapt_filter(norm_accY, EE)
        filt_accZ = self.data_adapt_filter(norm_accZ, EE)
        
        #Get Respiration signal from ACC (Y and Z)
        all_data = list(zip(filt_accY, filt_accZ))
        all_data = np.array(all_data) 
    
        pca2 = PCA()
        pca2.fit(all_data)
    
        #Eig_vec = pca.components_
        Eig_val = pca2.explained_variance_
        sum_Eig_val = Eig_val[0] + Eig_val[1] 
    
        #Weights for the three co-ordinate acceleration
        n1 = Eig_val[0]/sum_Eig_val
        n2 = Eig_val[1]/sum_Eig_val
    
        #Respiratory Time Sequence
        Resp_Seq = np.array(filt_accY)*n1 + np.array(filt_accZ)*n2
        
        Resp_rate = self.freq_analysis(Resp_Seq, self.sampling_frequency)
            
            
        return Resp_Seq, Resp_rate

        
############################################################################


    
    
    