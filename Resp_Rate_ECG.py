
from scipy import signal
from scipy.interpolate import splrep, splev
import numpy as np

import Rpeak_detection

class Respiratory_Rate_ECG(object):
    '''
    Respiratory Rate class
    input:
        sampling_frequency          :   sampling frequency

    output:
        respiratory rate            :   Estimated respiratory rate
        
    '''  
    
    __version__ = '1.0.0'
    
    def __init__(self, sampling_frequency=320):

        self.sampling_frequency = sampling_frequency
        
    def rpeak_detect(self, data):
        
        m_detector = Rpeak_detection.Rpeak_detection_algo()
        rpeaks = m_detector.rpeak_detection(data, self.sampling_frequency) # r_peaks
        
        return rpeaks
    
    #Remove baseline wandering
    def bw_remove(self, data, fs):
            
        window_bw = fs*0.5
        dataLength = len(data)
        baseline_data = np.zeros(dataLength)     
    
        flen = np.floor(window_bw/2)
        for j in range(dataLength):
            index = np.arange(np.max([j-flen,1]),np.min([j+flen,dataLength]))
            index = index.astype(int)
            matx = [data[k] for k in index]
            baseline_data[j] = np.median(matx)
        
        data_blr = np.subtract(data,baseline_data)
        
        return data_blr         
    
    def data_filter(self, data, forder, cutoff_lp, cutoff_hp, ftype, fs):
        
        #cutoff_lp=0.7; cutoff_hp=0.1
        #b_bp, a_bp = signal.butter(2, [cutoff_hp/(self.sampling_frequency/2), cutoff_lp/(self.sampling_frequency/2)], 'bandpass')
        
        #Filter signal
        if ftype=='low':
            b_lp, a_lp = signal.butter(forder, cutoff_lp/(fs/2), 'lowpass')
            filtered_data = signal.filtfilt(b_lp, a_lp, data)
            
        elif ftype=='high':
            b_hp, a_hp = signal.butter(forder, cutoff_hp/(fs/2), 'highpass')
            filtered_data = signal.filtfilt(b_hp, a_hp, data)
            
        elif ftype=='bp':
            b_lp, a_lp = signal.butter(forder, cutoff_lp/(fs/2), 'lowpass')
            b_hp, a_hp = signal.butter(forder, cutoff_hp/(fs/2), 'highpass')
            data_hpf = signal.filtfilt(b_hp, a_hp, data) #lfilter
            filtered_data = signal.filtfilt(b_lp, a_lp, data_hpf)
            
#            b_bp, a_bp = signal.butter(forder, [cutoff_hp/(fs/2), cutoff_lp/(fs/2)], 'bandpass')
#            filtered_data = signal.filtfilt(b_bp, a_bp, data)
            
        elif ftype=='bs':
            b_bs, a_bs = signal.butter(forder, [cutoff_hp/(fs/2), cutoff_lp/(fs/2)], 'bandstop') 
            filtered_data = signal.filtfilt(b_bs, a_bs, data)
        
        return filtered_data
    
    # Interpolate R-amp
    def interp_cubic_spline_ramp(self, rpeaks, rpeak2peak_amp, sf_up=4):
        """
        Cubic Interpolation
        
        Parameters
        ----------
        rpeaks          : np.array
                          R peak interval (in samples)
        rpeak2peak_amp  : np.array
                          R peak to peak amplitude
        sf_up           : float
                          Upsampling frequency.
        
        Returns
        -------
        rri_interp : np.array
            Upsampled/interpolated R-R peak interval array
        """
        
        rri = (np.diff(rpeaks)/self.sampling_frequency)
        
        rri_time = np.cumsum(rri)
        time_rri = np.concatenate(([0], rri_time))
        
        time_rri_interp = np.arange(0, time_rri[-1], 1 / float(sf_up))        
        tck = splrep(time_rri, rpeak2peak_amp, s=0)
        rpeak2peak_amp_interp = splev(time_rri_interp, tck, der=0)
        
        return rpeak2peak_amp_interp
    
    def freq_analysis(self, data, fs):
        
        freqs, psd = signal.periodogram(data, fs)
        
        idx_br_range = (freqs>=(5/60))*(freqs<(60/60)) # between 5 brpm to 60 brpm
        freqs_br_range = freqs[np.where(idx_br_range)]
        psd_br_range = psd[np.where(idx_br_range)]
        
        max_freq = freqs_br_range[np.argmax(psd_br_range)]
        Y = max_freq * 60
        
        return Y
    
    def extract_respiration_ECGbeat_amp(self, data, sf_up=4):
        
        Resp_Seq = []
        Resp_rate = 0
        
        fs= self.sampling_frequency
        
        data = self.data_filter(data, 2, 61, 59, 'bs', fs)
                
        #Rpeaks analyses
        rpeaks = self.rpeak_detect(data)            
        #print(len(rpeaks))
        
        if len(rpeaks)>5:
        
            rpeak2peak_amp = np.zeros(len(rpeaks))
            
            for iRW in range(len(rpeaks)):
                r_peak_amp = data[int(rpeaks[iRW])]
                search_win = int(0.05 * fs)
                r_trough_amp = np.min(data[int(rpeaks[iRW]-search_win):int(rpeaks[iRW]+search_win)])
                rpeak2peak_amp[iRW] = r_peak_amp - r_trough_amp
            
            #Filter Data
            forder = 2 #4
            cutoff_lp = 0.7 #0.7
            cutoff_hp = 0.2 #0.1
            Resp_Seq = self.interp_cubic_spline_ramp(rpeaks, rpeak2peak_amp, sf_up)
            #print(len(rpeak2peak_amp),len(r_amp_interp))
            
            #len(r_amp_interp)>9 is required for filtering
            if len(Resp_Seq)>9:
                
                filt_Resp_Seq = self.data_filter(Resp_Seq, forder, cutoff_lp, cutoff_hp, 'bp', sf_up)
                
                Resp_rate = self.freq_analysis(filt_Resp_Seq, sf_up)
                
            else:
                Resp_rate = 0
                Resp_Seq = []
            
        else:
            Resp_rate = 0
            Resp_Seq = []
            
        return Resp_Seq, Resp_rate
        

############################################################################

