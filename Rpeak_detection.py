
import scipy.signal as sig
import numpy as np

import csv
import os
from matplotlib import pyplot as plt

##############################################################################
################### Algorithm and Necessary Functions ########################
##############################################################################

class Rpeak_detection_algo():
    
    """ECG R-peak segmentation algorithm.

    Parameters
    ----------
    signal : array
        Input filtered ECG signal.
    sampling_rate : int, float, optional
        Sampling frequency (Hz).
    threshold : float, optional
        Detection threshold.

    Returns
    -------
    rpeaks : array
        R-peak location indices.


    """
    
    def rpeak_detection(self, ecg, sampling_rate):
        
        # filtering
        filtered = filter_signal(signal=ecg,
                                          band='lowpass',
                                          order=4,
                                          frequency=35.,
                                          sampling_rate=sampling_rate)
        filtered = filter_signal(signal=filtered,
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
        rpeaks = correct_rpeaks(signal=filtered,
                             rpeaks=rpeaks,
                             sampling_rate=sampling_rate,
                             tol=0.05)
    
        return rpeaks
    
######################### Correct Rpeaks ##################################
    
def correct_rpeaks(signal=None, rpeaks=None, sampling_rate=500., tol=0.05):
    """Correct R-peak locations to the maximum within a tolerance.

    Parameters
    ----------
    signal : array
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
    if signal is None:
        raise TypeError("Please specify an input signal.")

    if rpeaks is None:
        raise TypeError("Please specify the input R-peaks.")

    tol = int(tol * sampling_rate)
    length = len(signal)

    newR = []
    for r in rpeaks:
        a = r - tol
        if a < 0:
            continue
        b = r + tol
        if b > length:
            break
        newR.append(a + np.argmax(signal[a:b]))

    newR = sorted(list(set(newR)))
    newR = np.array(newR, dtype='int')

    return newR

######################### Filter Signal ######################################

def filter_signal(signal=None,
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
    signal : array
        Filtered signal.


    Notes
    -----
    * Uses a forward-backward filter implementation. Therefore, the combined
      filter has linear phase.

    """

    # check inputs
    if signal is None:
        raise TypeError("Please specify a signal to filter.")

    
    # Get Nyquist Frequency (Fs/2)
    nyqfrequency = 2. * float(frequency) / float(sampling_rate)

    # get coeffs
    b, a = [], []

    # Butterworth filter
    b, a = sig.butter(N=order,
                     Wn=nyqfrequency,
                     btype=band,
                     analog=False,
                     output='ba')

    # forward-backward filter for saved signal post-processing
    #filtered = sig.filtfilt(b, a, signal)
    
    # for real-time signal processing
    filtered = sig.lfilter(b, a, signal)

    return filtered

############################### Segment data ###############################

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

############################## Heart Rate #################################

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
    * Assumes normal human heart rate to be between 40 and 200 bpm.

    """

    # check inputs
    if beats is None:
        raise TypeError("Please specify the input beat indices.")

    if len(beats) < 2:
        raise ValueError("Not enough beats to compute heart rate.")

    # compute heart rate
    hr_idx = beats[1:]
    hr = sampling_rate * (60. / np.diff(beats))

    # physiological limits
    indx = np.nonzero(np.logical_and(hr >= 40, hr <= 200))
    hr_idx = hr_idx[indx]
    hr = hr[indx]

    return hr_idx, hr


##############################################################################
################ Test Algorithm using the provided data ######################
##############################################################################

# test the class
if __name__ == '__main__':
    
    ecgdata_directory = './Data/' #'C:/Users/Muammar/Desktop/New folder (2)/'
    fs = 320
    
    ############################### Read file and ECGs #######################
    list_files = os.listdir(ecgdata_directory)
    number_files = len(list_files)
    
    ecg_ch1 = []
    ecg_ch2 = []
    ecg_ch3 = []
    
    for iList in range(number_files):
        ecg_1=[]
        ecg_2=[]
        ecg_3=[]
        data = []
        str1=str(ecgdata_directory)
        str2=str(list_files[iList])
        with open(str1+str2) as csvfile:
            readCSV = csv.reader(csvfile, delimiter=',')
            for row in readCSV:
                data.append(row)
               
        index_ECG1 = []
        index_ECG2 = []
        index_ECG3 = []
        for k in range(0, len(data)):
    
            if int(data[k][0]) == 26656: 
                index_ECG1.append(k)
                tmp_ecg1 = []
                tmp_ecg1 = data[k][1:40]
                tmp_ecg1 = list(map(int,tmp_ecg1))
                ecg_1.extend(tmp_ecg1)
            elif int(data[k][0]) == 26657: #len(data[k]) == 12 and int(data[k][0]) == 26656+1:
                index_ECG2.append(k)
                tmp_ecg2 = []
                tmp_ecg2 = data[k][1:40]
                tmp_ecg2 = list(map(int,tmp_ecg2))
                ecg_2.extend(tmp_ecg2)
            elif int(data[k][0]) == 26658: #len(data[k]) == 12 and int(data[k][0]) == 26656+1:
                index_ECG3.append(k)
                tmp_ecg3 = []
                tmp_ecg3 = data[k][1:40]
                tmp_ecg3 = list(map(int,tmp_ecg3))
                ecg_3.extend(tmp_ecg3)
                
        ecg_ch1.extend(ecg_1)
        ecg_ch2.extend(ecg_2)
        ecg_ch3.extend(ecg_3)
    
    ############################## Segment Data ############################
    #Segment data
    window_size = 10
    window_shift = 1
    windowed_ecg_ch1 = segment_data(ecg_ch1, window_size, window_shift, fs)
    # windowed_ecg_ch2 = segment_data(ecg_ch2, window_size, window_shift, fs)
    # windowed_ecg_ch3 = segment_data(ecg_ch3, window_size, window_shift, fs)
    
    rw1, cl1 = windowed_ecg_ch1.shape      
    # rw2, cl2 = windowed_ecg_ch2.shape
    # rw3, cl3 = windowed_ecg_ch3.shape
    
    ############################## Heart Rate ############################
    # Get Heart Rate
    m_detector = Rpeak_detection_algo()
    
    #Set initial values to -100 representing invalid HR
    HR_ch1=np.zeros(cl1) - 100
    # HR_ch2=np.zeros(cl2) - 100
    # HR_ch3=np.zeros(cl3) - 100
    
    # ECG Channel 1 
    for iCL in range(cl1):
        win_ch1 = windowed_ecg_ch1[:,iCL]
        
        # activate the rpeak detector
        rpeak_ch1 = m_detector.rpeak_detection(win_ch1, fs) # r_peaks
        
        if len(rpeak_ch1) > 1:
            # compute heart rate
            hr_idx_ch1, hr_ch1 = get_heart_rate(beats=rpeak_ch1,
                                            sampling_rate=fs)
            
            HR_ch1[iCL] = np.mean(hr_ch1)
    
    # # ECG Channel 2
    # for iCL in range(cl2):
    #     win_ch2 = windowed_ecg_ch2[:,iCL]
        
    #     # activate the rpeak detector
    #     rpeak_ch2 = m_detector.rpeak_detection(win_ch2, fs) # r_peaks
        
    #     if len(rpeak_ch2) > 1:
    #         # compute heart rate
    #         hr_idx_ch2, hr_ch2 = get_heart_rate(beats=rpeak_ch2,
    #                                         sampling_rate=fs)
            
    #         HR_ch2[iCL] = np.mean(hr_ch2)
    
    # # ECG Channel 3
    # for iCL in range(cl3):
    #     win_ch3 = windowed_ecg_ch3[:,iCL]
        
    #     # activate the rpeak detector
    #     rpeak_ch3 = m_detector.rpeak_detection(win_ch3, fs) # r_peaks
        
    #     if len(rpeak_ch3) > 1:
    #         # compute heart rate
    #         hr_idx_ch3, hr_ch3 = get_heart_rate(beats=rpeak_ch3,
    #                                         sampling_rate=fs)
            
    #         HR_ch3[iCL] = np.mean(hr_ch3)
        
    ############################## Plot ############################
    #Time 
    tECG_Ch1 = np.arange(0,(len(ecg_ch1)/fs), 1/fs)
    tECG_Ch2 = np.arange(0,(len(ecg_ch2)/fs), 1/fs)
    tECG_Ch3 = np.arange(0,(len(ecg_ch3)/fs), 1/fs)
    
    #Plot all ECGs
    fig1=plt.figure(1)
    ax1 = plt.subplot(311)
    ax1.plot(tECG_Ch1,ecg_ch1,color='blue')    
    plt.grid()
    plt.ylabel('ECG Ch1', fontsize=16)
    #plt.xlabel('Time (s)')
    
    ax2 = plt.subplot(312, sharex=ax1)
    ax2.plot(tECG_Ch2,ecg_ch2,color='orange')    
    plt.grid()
    plt.ylabel('ECG Ch2', fontsize=16)
    #plt.xlabel('Time (s)')
    
    ax3 = plt.subplot(313, sharex=ax1)
    ax3.plot(tECG_Ch3,ecg_ch3,color='green')    
    plt.grid()
    plt.ylabel('ECG Ch3', fontsize=16)
    plt.xlabel('Time (s)')
    
    #Plot ECGs and HR
    tHR_ch1 = np.arange(0,int(len(HR_ch1)*window_shift), window_shift)
    # tHR_ch2 = np.arange(0,int(len(HR_ch2)*window_shift), window_shift)
    # tHR_ch3 = np.arange(0,int(len(HR_ch3)*window_shift), window_shift)
    
    fig2=plt.figure(2)
    ax1 = plt.subplot(211)
    ax1.plot(tECG_Ch1,ecg_ch1,color='blue') 
    # ax1.plot(tECG_Ch2,ecg_ch2,color='red')
    # ax1.plot(tECG_Ch3,ecg_ch3,color='green')
    plt.grid()
    plt.ylabel('ECG (a.u.)', fontsize=16)
    #plt.xlabel('Time (s)')
    
    ax2 = plt.subplot(212, sharex=ax1)
    ax2.plot(tHR_ch1,HR_ch1,color='blue')
    # ax2.plot(tHR_ch2,HR_ch2,color='red')  
    # ax2.plot(tHR_ch3,HR_ch3,color='green')      
    plt.grid()
    plt.ylabel('Heart Rate (bpm)', fontsize=16)
    plt.xlabel('Time (s)')
    