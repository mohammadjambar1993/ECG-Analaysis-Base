# -*- coding: utf-8 -*-
"""
Created on Thu Jun 11 11:39:17 2020

@author: Muammar
"""

import numpy as np
from scipy import signal
from scipy.integrate import simps
from scipy.stats import kurtosis, skew
from sklearn.metrics import mean_squared_error


def getSTD(data):
    
    return np.std(data)

def getPSDAR(data, fs):
    
    Band_PwRatio = 0
    
    win = 5 * fs # 5 second window
    
    freqs, psd = signal.welch(data, fs, nperseg=win)
    
    # Define lower and upper limits
    low1, high1 = 5, 14
    low2, high2 = 0, 50
    
    # Find intersecting values in frequency vector
    idx_1 = np.logical_and(freqs >= low1, freqs <= high1)
    idx_2 = np.logical_and(freqs >= low2, freqs <= high2)

    # Frequency resolution
    freq_res = freqs[1] - freqs[0]
    
    # Compute the absolute power by approximating the area under the curve
    power1 = simps(psd[idx_1], dx=freq_res)
    power2 = simps(psd[idx_2], dx=freq_res)
    
    Band_PwRatio = power1/power2
    
    return Band_PwRatio

# def qSQI():

def getKUR(data):
    
    n = len(data)
    data_mean = np.mean(data)
    
    num = 0
    den = 0
    
    for i in range(len(data)):
        
        num += (data[i] - data_mean) ** 4
        den += (data[i] - data_mean) ** 2
        
    num = num / n
    den = (den / n) ** 2
    
    kur1 = num/den
    kur2 = kurtosis(data) #,bias=False
    
    skw = skew(data)
    
    hosSQI = np.abs(skw) * (kur2/5)
    
    #Good: hosSQI > 0.8
    #Acceptable: 0.5 < hosSqi <= 0.8
    #Unacceptable: hosSQI <= 0.5
    
    return kur1, kur2, skw, hosSQI    

def calc_RbasedFeatures(ecg, sampling_rate):
    
    processed_data = preprocess_data(ecg, sampling_rate) #(ecg - np.mean(ecg)) / np.std(ecg) #preprocess_data(ecg, sampling_rate) #Normalize and remove baseline wander
    
    rpeaks, filtered_data = rpeak_detection(processed_data, sampling_rate)
    
    templates, newR = extract_beatTemplates(data=processed_data, rpeaks=rpeaks, sampling_rate=sampling_rate)
    
    ##Filtered Peak Detection used for SNR metrics
    
    try:
        rw, cl = templates.shape #rw=number of beats; cl=number of samples for each beat
        
        pk_point = 0.2 *  sampling_rate
        bl_start_point = int((0.4 * pk_point) + pk_point)
        test_st_pt = int(pk_point - (0.3 * pk_point))
        test_ed_pt = int(pk_point + (0.3 * pk_point))
            
        median_beat = np.zeros((1,cl))
        dif_beat = np.zeros((1,cl))
        rmse_beats = np.zeros((rw,1))
        bl_noise_beats = np.zeros((rw,1))
        
        for iCL in range(cl):
            median_beat[0,iCL] = np.median(templates[:,iCL])
            dif_beat[0,iCL] = np.max(templates[:,iCL]) - np.min(templates[:,iCL])
            
        for iRW in range(rw):
            rmse_beats[iRW,0] = mean_squared_error(median_beat[0,:], templates[iRW,:], squared=False)
                              # np.sqrt(((templates[iRW,:] - median_beat[0,:]) ** 2).mean())
            bs_line = templates[iRW, bl_start_point:]
            env_amp = bl_noise_envelop(bs_line)
            bl_noise_beats[iRW,0] = np.mean(env_amp)
    
    
        max_point = np.max(np.abs(median_beat[0,test_st_pt:test_ed_pt]))
        SNR = max_point/np.mean(dif_beat[0,bl_start_point:])
        #SNR = median_beat[0,40]/np.mean(dif_beat[0,55:])
        SNR_rmse = np.mean(rmse_beats[:,0])
    
    except:
        max_point = 0
        SNR = 0
        #SNR = median_beat[0,40]/np.mean(dif_beat[0,55:])
        SNR_rmse = 0
        bl_noise_beats = np.array([])
    
    
    ##Unfiltered peak detection used for R peak amplitude calcs
    try:
        rpeaks2, _ = rpeak_detection(ecg, sampling_rate)
        templates2, _ = extract_beatTemplates(data=ecg, rpeaks=rpeaks2, sampling_rate=sampling_rate)
        rw2, cl2 = templates2.shape #rw=number of beats; cl=number of samples for each beat
        
        rpeak2trough_amp = np.zeros((rw2,1))
        
        for iRW in range(rw2):
            r_peak_amp = templates2[iRW, int(0.2 * sampling_rate)]
            r_trough_amp = np.min(templates2[iRW, int(0.2 * sampling_rate):int(0.33 * sampling_rate)])
            rpeak2trough_amp[iRW,0] = r_peak_amp - r_trough_amp
        
        avg_rpeak2peak_amp = np.mean(rpeak2trough_amp[:,0])
        std_rpeak2peak_amp = np.std(rpeak2trough_amp[:,0])
        median_rpeak2peak_amp = np.median(rpeak2trough_amp[:,0])
    except:
        avg_rpeak2peak_amp = 0
        std_rpeak2peak_amp = 0
        median_rpeak2peak_amp = 0
    
    thresh_peaks = [val for i,val in enumerate(newR) if rmse_beats[i,0] <= (0.2*median_rpeak2peak_amp)]
    thresh_templates, thresh_newR = extract_beatTemplates(data=processed_data, rpeaks=thresh_peaks, sampling_rate=sampling_rate)

    
    return SNR, SNR_rmse, avg_rpeak2peak_amp, std_rpeak2peak_amp, bl_noise_beats, filtered_data, newR, thresh_newR, templates, thresh_templates #SNR, SNR_rmse, av P-P, std P-P, bl noise, processed, rpeaks, purple curves

def calc_ppgbasedFeatures(raw_data,filt_data,ppg_workingdata) :   

    ACrms=np.zeros((raw_data.shape))
    DC=np.zeros((len(ppg_workingdata.loc['segment_indices']),1))
    blood_oxy=np.zeros((len(ppg_workingdata.loc['segment_indices']),1))

    #need to separate into red indices and ir indicies, then compare the two, maybe average? need to filter out lower than say 60%

    for i,(start_ind,end_ind) in enumerate(ppg_workingdata.loc['segment_indices']['Red']):
        ACrms[i]=np.sqrt(np.mean(filt_data[start_ind:end_ind]['Red']**2))
        DC[i]=np.mean(raw_data[start_ind:end_ind])

    
    blood_oxy=110-25*(ACrms)
    median_rr=np.nanmedian([np.nanmedian(var)/1000 for var in ppg_workingdata['RR_list_cor']])

    return median_rr

def bl_noise_envelop(data):
    
    steps = 3
    env_amp = []
    
    for i in range(0,len(data)-steps,steps):
        temp = data[i:i+steps]
        env_amp.append(np.max(temp)-np.min(temp))
        
    return env_amp
        
    
def preprocess_data(data, sampling_rate):
    
    forder = 2
    cutoff_hp = 58
    cutoff_lp = 62
    
    b_bs, a_bs = signal.butter(forder, [cutoff_hp/(sampling_rate/2), cutoff_lp/(sampling_rate/2)], 'bandstop') 
    data = signal.filtfilt(b_bs, a_bs, data)
            
    #data = (data - np.mean(data)) / np.std(data)
    data_blr = bw_remove(data, sampling_rate)
           
    return data_blr

#Remove baseline wandering
def bw_remove(data, fs):
        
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
    
def rpeak_detection(ecg, sampling_rate):
    
    # filtering
    filtered = filter_signal(data=ecg,
                                      band='lowpass',
                                      order=4,
                                      frequency=35.,
                                      sampling_rate=sampling_rate)
    filtered = filter_signal(data=filtered,
                                      band='highpass',
                                      order=4,
                                      frequency=0.5,
                                      sampling_rate=sampling_rate)

    # algorithm parameters
    changeM = int(0.75 * sampling_rate)
    Miterate = int(1.75 * sampling_rate)
    v250ms = int(0.25 * sampling_rate)
    v1200ms = int(1.2 * sampling_rate)
    v1500ms = int(1.5 * sampling_rate)
    v180ms = int(0.18 * sampling_rate)
    p10ms = int(np.ceil(0.01 * sampling_rate))
    p20ms = int(np.ceil(0.02 * sampling_rate))
    err_kill = int(0.01 * sampling_rate)
    inc = 1
    mmth = 0.48 #threshold
    mmp = 0.2

    # Differentiator (1)
    y1 = [filtered[i] - filtered[i - 4] for i in range(4, len(filtered))]

    # Low pass filter (2)
    c = [1, 4, 6, 4, 1, -1, -4, -6, -4, -1]
    y2 = np.array([np.dot(c, y1[n - 9:n + 1]) for n in range(9, len(y1))])
    y2_len = len(y2)

    # vars
    MM = mmth * max(y2[:Miterate]) * np.ones(3)
    MMidx = 0
    Th = np.mean(MM)
    NN = mmp * min(y2[:Miterate]) * np.ones(2)
    NNidx = 0
    ThNew = np.mean(NN)
    update = False
    nthfpluss = []
    rpeaks = []

    # Find nthf+ point
    while True:
        # If a previous intersection was found, continue the analysis from there
        if update:
            if inc * changeM + Miterate < y2_len:
                a = (inc - 1) * changeM
                b = inc * changeM + Miterate
                Mnew = mmth * max(y2[a:b])
                Nnew = mmp * min(y2[a:b])
            elif y2_len - (inc - 1) * changeM > v1500ms:
                a = (inc - 1) * changeM
                Mnew = mmth * max(y2[a:])
                Nnew = mmp * min(y2[a:])
            if len(y2) - inc * changeM > Miterate:
                MM[MMidx] = Mnew if Mnew <= 1.5 * MM[MMidx - 1] else 1.1 * MM[MMidx - 1]
                NN[NNidx] = Nnew if abs(Nnew) <= 1.5 * abs(NN[NNidx - 1]) else 1.1 * NN[NNidx - 1]
            MMidx = np.mod(MMidx + 1, len(MM))
            NNidx = np.mod(NNidx + 1, len(NN))
            Th = np.mean(MM)
            ThNew = np.mean(NN)
            inc += 1
            update = False
        if nthfpluss:
            lastp = nthfpluss[-1] + 1
            if lastp < (inc - 1) * changeM:
                lastp = (inc - 1) * changeM
            y22 = y2[lastp:inc * changeM + err_kill]
            # find intersection with Th
            try:
                nthfplus = np.intersect1d(np.nonzero(y22 > Th)[0], np.nonzero(y22 < Th)[0] - 1)[0]
            except IndexError:
                if inc * changeM > len(y2):
                    break
                else:
                    update = True
                    continue
            # adjust index
            nthfplus += int(lastp)
            # if a previous R peak was found:
            if rpeaks:
                # check if intersection is within the 200-1200 ms interval. Modification: 300 ms -> 200 bpm
                if nthfplus - rpeaks[-1] > v250ms and nthfplus - rpeaks[-1] < v1200ms:
                    pass
                # if new intersection is within the <200ms interval, skip it. Modification: 300 ms -> 200 bpm
                elif nthfplus - rpeaks[-1] < v250ms:
                    nthfpluss += [nthfplus]
                    continue
        # no previous intersection, find the first one
        else:
            try:
                aux = np.nonzero(y2[(inc - 1) * changeM:inc * changeM + err_kill] > Th)[0]
                bux = np.nonzero(y2[(inc - 1) * changeM:inc * changeM + err_kill] < Th)[0] - 1
                nthfplus = int((inc - 1) * changeM) + np.intersect1d(aux, bux)[0]
            except IndexError:
                if inc * changeM > len(y2):
                    break
                else:
                    update = True
                    continue
        nthfpluss += [nthfplus]
        # Define 160ms search region
        windowW = np.arange(nthfplus, nthfplus + v180ms)
        # Check if the condition y2[n] < Th holds for a specified
        # number of consecutive points (experimentally we found this number to be at least 10 points)"
        i, f = windowW[0], windowW[-1] if windowW[-1] < len(y2) else -1
        hold_points = np.diff(np.nonzero(y2[i:f] < ThNew)[0])
        cont = 0
        for hp in hold_points:
            if hp == 1:
                cont += 1
                if cont == p10ms - 1:  # -1 is because diff eats a sample
                    max_shift = p20ms  # looks for X's max a bit to the right
                    if nthfpluss[-1] > max_shift:
                        rpeaks += [np.argmax(filtered[i - max_shift:f]) + i - max_shift]
                    else:
                        rpeaks += [np.argmax(filtered[i:f]) + i]
                    break
            else:
                cont = 0

    rpeaks = sorted(list(set(rpeaks)))
    rpeaks = np.array(rpeaks, dtype='int')
    
    # correct R-peak locations
    rpeaks = correct_rpeaks(data=filtered,
                         rpeaks=rpeaks,
                         sampling_rate=sampling_rate,
                         tol=0.05)

    return rpeaks, filtered
    
########################### Correct Rpeaks ###################################
    
def correct_rpeaks(data=None, rpeaks=None, sampling_rate=500., tol=0.05):
    """Correct R-peak locations to the maximum within a tolerance.

    Parameters
    ----------
    data : array
        ECG signal.
    rpeaks : array
        R-peak location indices.
    sampling_rate : int, float, optional
        Sampling frequency (Hz).
    tol : int, float, optional
        Correction tolerance (seconds).

    Returns
    -------
    rpeaks : array
        Cerrected R-peak location indices.

    Notes
    -----
    * The tolerance is defined as the time interval :math:`[R-tol, R+tol[`.

    """

    # check inputs
    if data is None:
        raise TypeError("Please specify an input signal.")

    if rpeaks is None:
        raise TypeError("Please specify the input R-peaks.")

    tol = int(tol * sampling_rate)
    length = len(data)

    newR = []
    for r in rpeaks:
        a = r - tol
        if a < 0:
            continue
        b = r + tol
        if b > length:
            break
        newR.append(a + np.argmax(data[a:b]))

    newR = sorted(list(set(newR)))
    newR = np.array(newR, dtype='int')

    return newR

########################### Filter Signal ####################################

def filter_signal(data=None,
                  band='lowpass',
                  order=None,
                  frequency=None,
                  sampling_rate=500.):
    """Filter a signal according to the given parameters.

    Parameters
    ----------
    signal : array
        Signal to filter.
    band : str
        Band type:
            * Low-pass filter ('lowpass');
            * High-pass filter ('highpass');
            * Band-pass filter ('bandpass');
            * Band-stop filter ('bandstop').
    order : int
        Order of the filter.
    frequency : int, float, list, array
        Cutoff frequencies; format depends on type of band:
            * 'lowpass' or 'bandpass': single frequency;
            * 'bandpass' or 'bandstop': pair of frequencies.
    sampling_rate : int, float, optional
        Sampling frequency (Hz).


    Returns
    -------
    data : array
        Filtered signal.


    Notes
    -----
    * Uses a forward-backward filter implementation. Therefore, the combined
      filter has linear phase.

    """

    # check inputs
    if data is None:
        raise TypeError("Please specify a signal to filter.")

    
    # Get Nyquist Frequency (Fs/2)
    nyqfrequency = 2. * float(frequency) / float(sampling_rate)

    # get coeffs
    b, a = [], []

    # Butterworth filter
    b, a = signal.butter(N=order,
                     Wn=nyqfrequency,
                     btype=band,
                     analog=False,
                     output='ba')

    # forward-backward filter for saved signal post-processing
    filtered = signal.filtfilt(b, a, data)
    
    # for real-time signal processing
    # filtered = signal.lfilter(b, a, data)

    return filtered


################################ Heart Rate ##################################

def get_heart_rate(beats=None, sampling_rate=1000):
    """Compute instantaneous heart rate from an array of beat indices.

    Parameters
    ----------
    beats : array
        Beat location indices.
    sampling_rate : int, float, optional
        Sampling frequency (Hz).

    Returns
    -------
    index : array
        Heart rate location indices.
    heart_rate : array
        Instantaneous heart rate (bpm).

    Notes
    -----
    * Assumes normal human heart rate to be between 35 and 180 bpm.

    """

    # check inputs
    if beats is None:
        raise TypeError("Please specify the input beat indices.")

    if len(beats) < 2:
        raise ValueError("Not enough beats to compute heart rate.")

    # compute heart rate
    hr_idx = beats[1:]
    hr = sampling_rate * (60. / np.diff(beats))
    print(hr_idx)
    # physiological limits
    indx = np.nonzero(np.logical_and(hr >= 35, hr <= 180))
    print(indx)
    hr_idx = hr_idx[indx]
    hr = hr[indx]

    return hr_idx, hr


############################# ECG R Templates ################################
def extract_beatTemplates(data=None, rpeaks=None, sampling_rate=1000.,
                       before=0.2, after=0.4):
    """Extract heartbeat templates from an ECG signal, given a list of
    R-peak locations.

    Parameters
    ----------
    signal : array
        Input ECG signal.
    rpeaks : array
        R-peak location indices.
    sampling_rate : int, float, optional
        Sampling frequency (Hz).
    before : float, optional
        Window size to include before the R peak (seconds).
    after : int, optional
        Window size to include after the R peak (seconds).

    Returns
    -------
    templates : array
        Extracted heartbeat templates.
    rpeaks : array
        Corresponding R-peak location indices of the extracted heartbeat
        templates.

    """

    # check inputs
    if data is None:
        raise TypeError("Please specify an input signal.")

    if rpeaks is None:
        raise TypeError("Please specify the input R-peak locations.")

    if before < 0:
        raise ValueError("Please specify a non-negative 'before' value.")
    if after < 0:
        raise ValueError("Please specify a non-negative 'after' value.")

    # convert delimiters to samples
    before = int(before * sampling_rate)
    after = int(after * sampling_rate)
    
    R = np.sort(rpeaks)
    length = len(data)
    templates = []
    newR = []

    for r in R:
        a = r - before
        if a < 0:
            continue
        b = r + after
        if b > length:
            break
        templates.append(data[a:b])
        newR.append(r)

    templates = np.array(templates)
    newR = np.array(newR, dtype='int')

    return templates, newR #('templates', 'rpeaks'))
    
########################### ECG frequency analysis ############################

def frequency_analysis(ecg, sampling_rate):
        
    Band_PwRatio = 0
    basSQI = 0
    iorSQI = 0
    pSQI = 0
    
    win = 5 * sampling_rate # 5 second window
    
    freqs, psd = signal.welch(ecg, sampling_rate, nperseg=win)
    
    # Define lower and upper limits
    if sampling_rate > 200:
        
        #Freq SNR , 5-20 in band, 0-fs/2 outband...old(?) metric comparing ECG complex power to total power of signal
        low1, high1 = 5, 20
        low2, high2 = 0, sampling_rate/2
        
        #basSQI, 1-40 in band, 0-40 out band...metric of the baseline wander, how effective and/or necessary baseline removal will be 
        low3, high3 = 1, 40
        low4, high4 = 0, 40
        
        #iorSQI, 5-40 in band, 0-fs/2 - 5-40 outband, new(?) metric comparing ECG complex power to everything else, closest to SNR?
        low5, high5 = 5, 40
        
        #pSQI, 5-15 inband, 5-40 outband, new(?) metric comparing QRS peak specifically to rest of ECG complex power
        low6, high6= 5, 15
        
    else:
        
        #Freq SNR, 1-2.25 inband, 0-fs/2 outband
        low1,high1 = 1,2.25
        low2,high2= 0,sampling_rate/2
        
        #basSQI, 1-8 inband, 0-8 outband
        low3, high3 = 1, 8
        low4, high4 = 0, 8
        
        #iorSQI 1-8 inband, 0-fs/2 - 1-8 outband
        low5,high5= low3, high3
        
        #pSQI, 1-2.25 inband, 1-8 outband
        low6,high6=low1,high1
        
    
    # Find intersecting values in frequency vector
    idx_1 = np.logical_and(freqs >= low1, freqs <= high1)
    idx_2 = np.logical_and(freqs >= low2, freqs <= high2)
    idx_3 = np.logical_and(freqs >= low3, freqs <= high3)
    idx_4 = np.logical_and(freqs >= low4, freqs <= high4)
    idx_5 = np.logical_and(freqs >= low5, freqs <= high5)
    idx_6 = np.logical_and(freqs >= low6, freqs <= high6)

    
    
    # Frequency resolution
    freq_res = freqs[1] - freqs[0]
    
    # Compute the absolute power by approximating the area under the curve
    power1 = simps(psd[idx_1], dx=freq_res)
    power2 = simps(psd[idx_2], dx=freq_res)
    power3 = simps(psd[idx_3], dx=freq_res)
    power4 = simps(psd[idx_4], dx=freq_res)
    power5 = simps(psd[idx_5], dx=freq_res)
    power6 = simps(psd[idx_6], dx=freq_res)

    
    Band_PwRatio = power1/power2
    basSQI = power3/power4
    iorSQI = power5/(power2-power5)
    pSQI = power6/power5
    
    return Band_PwRatio, pSQI, iorSQI, basSQI

############################ PPG Specific Analysis #################################

def perfusion_index(raw_ppg, sample_rate,templates):
    
    """ Calculate perfusion index, a measure of the AC to DC ratio of the ppg signal. 
    Typically the gold standard of PPG sig quality used by commercial devices.
    
    Calculated using the amplitude of the filtered signal (AC amp) divided by the mean of the unfiltered signal (DC amp) * 100
    
    Inputs
    ---------
    ppg : raw ppg numpy 1d signal
    peak_ind : array of detected peak indices used for amp calculation
    sample_rate : ppg sampling rate
    
    Outputs
    -----------
    syspeak_amp : AC amplitude per peak
    PIndex : output array of Perfusion Index values per peak
    
    """
    rw, _ = templates.shape #rw=number of beats; cl=number of samples for each beat
    
    syspeak2trough_amp = np.zeros((rw,1))
    
    for iRW in range(rw): 
        sys_peak_amp = np.max(templates[iRW, :])
        sys_trough_amp = np.min(templates[iRW, :])
        syspeak2trough_amp[iRW,0] = sys_peak_amp - sys_trough_amp

    x_mean = np.mean(raw_ppg)
    PIndex = (syspeak2trough_amp/x_mean)* 100
    
    return PIndex, syspeak2trough_amp, x_mean
    

############################# ECG Evaluation Against Reference ##############################    

"""

        Inputs
        ----------
         ecg : raw ecg vector signal 1d signal
         fs : sampling frequency e.g. 200Hz, 400Hz etc

        Outputs
        -------
        qrs_amp_raw : amplitude of R waves amplitudes
        qrs_i_raw : index of R waves
        delay : number of samples which the signal is delayed due to the filtering

    """
def evaluate_qrs_detector(self, test, annotation, tol=0):

    test = np.unique(test)
    reference = np.unique(annotation)

    TP = 0

    for anno_value in test:
        test_range = np.arange(anno_value-tol, anno_value+1+tol)
        in1d = np.in1d(test_range, reference)
        if np.any(in1d):
            TP = TP + 1

    FP = len(test)-TP
    FN = len(reference)-TP 

    return TP, FP, FN


def evaluate_detection_metrics(self, TP, FP, FN):# Confusion matrix
    sensitivity = TP/(TP+FN)*100.0
    ppv = TP/(TP+FP)*100.0
    f1 = (2*TP)/((2*TP)+FP+FN)*100.0
    der = (FP+FN)/TP*100  #Detection Error Rate

    return sensitivity, ppv, f1, der