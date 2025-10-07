"""
A collection of 7 ECG heartbeat detection algorithms implemented
in Python. Developed in conjunction with a new ECG database:
http://researchdata.gla.ac.uk/716/.

Copyright (C) 2019 Luis Howell & Bernd Porr
GPL GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007
"""

import numpy as np
import pywt
import traceback

from sklearn.neighbors import KernelDensity
from sklearn.metrics import mean_squared_error
try:
    import pathlib
except ImportError:
    import pathlib2 as pathlib
import scipy.signal as signal
import bisect

import sys
import os
if os.path.exists('/Users/christine.horner/Documents/Masters/Myant/code/ECG-Quality-Check'):
    sys.path.insert(1, '/Users/christine.horner/Documents/Masters/Myant/code/ECG-Quality-Check')
    
if os.path.exists('/Users/mactest/Documents/TXTITP01/code/ECG-Quality-Check'):
    sys.path.insert(1, '/Users/mactest/Documents/TXTITP01/code/ECG-Quality-Check')

if os.path.exists('/Users/gabrielachaves/Documents/Myant/TXTITP - Code/ECG-Quality-Check'):
    sys.path.insert(1, '/Users/gabrielachaves/Documents/Myant/TXTITP - Code/ECG-Quality-Check')

# from ECG_Rpeak_HR import ecg
import Rpeak_SigQuality as RSIG


class Detectors:
    """ECG heartbeat detection algorithms
    General useage instructions:
    r_peaks = detectors.the_detector(ecg_in_samples)
    The argument ecg_in_samples is a single channel ECG in volt
    at the given sample rate.
    """
    def __init__(self, sampling_frequency):
        """
        The constructor takes the sampling rate in Hz of the ECG data.
        """

        self.fs = sampling_frequency
        self.sampling_frequency=sampling_frequency
        self.N=0
        # this is set to a positive value for benchmarking
        self.engzee_fake_delay = 0
        
        self.threshold=2
        self.tolerance=5 #3ms apart-- total of 210ms range
        self.key=[]
        
        self.re_accept=[]
        self.good_ReRPeaks=[]
        
        self.cleanSig=[]
        
        self.allPeaks=[]
        self.acceptPeaks=[]
        self.rejectPeaks=[]
        self.ecgScore=0
        self.accepted_time=0
        
        self.myant=[]
        self.twoave=[]
        self.ham=[]
        self.chris=[]
        self.eng=[]
        self.match=[]
        self.swt=[]
        self.panTom=[]
        
        self.acceptD=[]
        self.rejectD=[]
        self.splitUp=[]
        self.density={}
        self.segRPeaks=[]
        self.goodTime=[]
        
        
        self.Confidence_threshold=.90

        
    def detector_threshold(self):
        return self.threshold
    
    def detector_lag(self):
        return self.tolerance*3
    
    def detector_keys(self):
        return self.key
        
    def combinedPeaks(self,unfiltered_ecg):
        '''
        group R peak indices that are similar
        '''
        self.N=len(unfiltered_ecg)
        data=self.all_detector(unfiltered_ecg)
        
        # add a key based on indey in key array
        key=list(data.keys())#['ham','eng','swt','panTom','twoAve','chris','match', 'myant'] 
        self.key=key
        
        # allData is a 2xN [ R peak index, key]
        allData=np.empty((0,2), int)
        for i in data:    
            pos=np.ones((len(data[i]),1))*key.index(i)
            pack=np.hstack((np.array(data[i]).reshape(len(data[i]),1), pos))   
            allData=np.vstack((allData,pack))
        

        # Sort 2D numpy array by first column
        sortedData = allData[allData[:,0].argsort()]
        
        # mark index that is more than the set tolarance from previous index
        
        marker=np.zeros(len(sortedData))
        marker[0]=1
        marker[-1]=1
        
        for index, item in enumerate(sortedData):
            if index>0:
                if (item[0]-sortedData[index-1][0])>self.tolerance:
                    marker[index]=1

        ind=np.array(np.where(marker==1)).transpose()
        
        splitUp=[]
        if not(np.shape(ind)==(1,0)): # if there are markers found    
            #split up matrix
            for index, start in enumerate(ind):
                if not((index+1)==len(ind)):
                    splitUp.append(sortedData[int(start):int(ind[index+1]),:])
            
        allPeaks=np.empty((0,2), int)
        reject=[]
        accept=[]
        acceptD=[]
        rejectD=[]

        
        for i in splitUp:
            allPeaks=np.vstack((allPeaks,[ int(np.median(i[:,0])),len(np.unique(i[:,1]))]))             
            
            if len(np.unique(i[:,1]))>=self.threshold:
                accept.append( int(np.median(i[:,0]))) 
                
                idx=i[:,1].astype(int)
                name=[key[n] for n in idx]
                acceptD.extend(name)
                
            else:
               # replace key with R peak detection name
               idx=i[:,1].astype(int)
               name=[key[n] for n in idx]
               reject.append( int(np.median(i[:,0]))) 
               
               idx=i[:,1].astype(int)
               name=[key[n] for n in idx]
               rejectD.extend(name)
        '''
        #look to see if any rejected peaks are in the same voltage range
        minAccept=min(self.cleanSig[accept])
        maxAccept=max(self.cleanSig[accept])
        
        #Step 1: ( NOT working)
            #check to see if any rejected peaks are the same R peak amplitude range
        re_accept=[idx for idx in reject if self.cleanSig[idx]<=maxAccept and self.cleanSig[idx]>=minAccept]         

        self.re_accept=re_accept
        '''
        self.acceptPeaks=accept
        self.rejectPeaks=reject
        
        self.allPeaks=allPeaks
        
        self.acceptD=acceptD
        self.rejectD=rejectD
        self.splitUp=splitUp

        return allPeaks
        
    def rejectedPeaks(self,unfiltered_ecg):
        '''
        Returns a Nx2 matrix of indicies of peaks that are rejected and how
        many R peak detection algorithms they belong to
        '''
        
        if self.acceptPeaks==[]:
          self.combinedPeaks(unfiltered_ecg)  
        
        return self.rejectPeaks
    
    def rejectSorted(self):
        '''
        Returns a dictionary that has all of the R peak detection algorithms 
        and their rejected peaks

        '''
          
        zipped_lists=list(zip(self.rejectD,self.rejectPeaks))
        sort={}
        alg_set=list(set(self.rejectD))

        for alg in alg_set:   
            sort[alg]= [idx[1] for idx in zipped_lists if idx[0]==alg]

        return sort
    
    def acceptedPeaks(self,unfiltered_ecg):
        '''
        Returns a Nx2 matrix of indicies of peaks that are accepted and how
        many R peak detection algorithms they belong to
        '''
        
        if self.acceptPeaks==[]:
          self.combinedPeaks(unfiltered_ecg)  
        
        return self.acceptPeaks
    
    def ecg_Score(self,unfiltered_ecg):
        '''
        Returns an fraction rounded to two decimal places that represents the 
        ratio of time that is above confidence level to total time. 
        '''        
        if self.acceptPeaks==[] or self.density==[] or self.accepted_time==[]:
          self.combinedPeaks(unfiltered_ecg)
          self.detectionQuality()
          self.acceptedHR()
        
        
        # time of usable signal
        time=np.array(self.density['Rpeak_score']) < self.Confidence_threshold
        
        unique, counts = np.unique(time.astype('int'), return_counts=True)
        
        total=dict(zip(unique, counts))
        
        
        if 0 in total.keys():
            self.ecgScore= total[0]/len(time)*100
            
        else:
            self.ecgScore= 0
        
        # usable signal to calculate HR
        #self.ecgScore=len(self.accepted_time)/self.N
        
        
        return round(self.ecgScore,2)
    
    def acceptedDetectors(self):
        '''
        Returns a list of strings of the names of the R peak detection algoriths that have been accepted 
        '''
        return self.acceptD
    
    def rejectedDetectors(self):
        '''
        Returns a list of strings of the names of the R peak detection algoriths that have been rejected 
        '''
        return self.rejectD
    
    def fullBlockInfo(self):
        '''
        Returns an nested array with each R peak index separated into groups of similar R peak times
        Along with the index it also contains the R peak detection algorithm it belongs too
        
        [index, algorithm]
        '''
        return self.splitUp
    
    def detectionQuality(self):
        '''
        Returns a dictionary of the accepted density, rejected density and the R peak score
        for each timepoint 
        
        '''

        t=np.linspace(0,self.N/self.fs,num=self.N)
        
                ## Rejected Peaks
        X_rej=t[self.rejectPeaks][:, np.newaxis]        
        t = t[:, np.newaxis]
        
        bw=0.25
        if len(X_rej):
            kde = KernelDensity(kernel='gaussian', bandwidth=bw).fit(X_rej)
            log_dens_rej = kde.score_samples(t)
            
            reject= np.exp(log_dens_rej)
            
        else:
            reject=np.zeros(len(t))

        # Accepted Peaks
        X_acc=t[self.acceptPeaks]#[:, np.newaxis]        

        if len(X_acc):
            kde = KernelDensity(kernel='gaussian', bandwidth=bw).fit(X_acc)
            log_dens = kde.score_samples(t)            
            accept=np.exp(log_dens)
            
        else:
            accept=np.zeros(len(t))
            
        
        Rpeak_Score=[safe_div(x[1],sum(x)) for x in zip(reject, np.round(accept,3))]
        
        
        self.density={'accept': accept, 'reject': reject, 'Rpeak_score':Rpeak_Score}
        
        return self.density
    
    
    def acceptedHR(self):
        '''
        Returns the heart rate a nested array
        This array is blocked into [HR_time, HR] points that are grouped together
        based on confidence threshold set
        
        '''
        #calculate HR based on all of the accepted peaks
        t=np.linspace(0,self.N/self.fs,num=self.N)
        
        
        #indices that are based on a score above threshold
        signal=np.array(self.density['Rpeak_score'])
        splitScore=np.split(range(self.N), np.where(np.diff(signal > self.Confidence_threshold))[0] + 1)[signal[0] < self.Confidence_threshold::2]  

 
        #only keep indx that are related to an accepted R Peak
        goodRPeaks=[]
        accepted_HR=[]
        accepted_time=[]
        
        for j in range(len(splitScore)):            
            good=sorted(list(set(splitScore[j]).intersection(self.acceptPeaks)))            
            goodRPeaks.append(good)

            if len(good)>=2:
                accepted_time.append(len(splitScore[j]))
                HR=60/np.diff(t[good])#difference in RR interval times
                HR_time= t[good][:-1] + np.diff(t[good])/2
        
                accepted_HR.append(np.array([HR_time, HR]).transpose())
  
        self.goodTime=splitScore 
        self.segRPeaks=goodRPeaks
        self.accepted_time=accepted_time
        
        return accepted_HR 
    
    def goodTime(self):
        return self.goodTime
    
    def segmentedRPeaks(self):
        '''
        Returns R peaks that are segmented based on confidence threshold calculated from density

        '''
        
        return self.segRPeaks
        
    
    def acceptedHR2(self):
        '''
        This is an attempt to see if there is any extra HR peaks that are good
        eventhough the algorithm rejected it
        
        returns the HR with the reaccepted R peaks 

        '''

        #calculate HR based on all of the accepted peaks
        t=np.linspace(0,self.N/self.fs,num=self.N)
        
        
        #indices that are based on a score above threshold
        signal=np.array(self.density['Rpeak_score'])
        splitScore=np.split(range(self.N), np.where(np.diff(signal > self.Confidence_threshold))[0] + 1)[signal[0] < self.Confidence_threshold::2]  
        
 
        #only keep indx that are related to an accepted R Peak
        goodRPeaks=[]
        
        
        min_dt=[]
        max_dt=[]
        
        for j in range(len(splitScore)):
            
            good=sorted(list(set(splitScore[j]).intersection(self.acceptPeaks)))
            
            goodRPeaks.append(good)

            if len(good)>2:
                
                min_dt.append(min(np.diff(good)))
                max_dt.append(max(np.diff(good)))
        
        if min_dt==[] or max_dt==[]:
            min_dt=-1
            max_dt=-1
        else:
            min_dt=min(min_dt)
            max_dt=max(max_dt)
            
        
        
        #reaccepting rejected peaks check
        #Step 2a: find the RR interval between adj accepted R peak index
        flat=[item for sublist in goodRPeaks for item in sublist]
        re_accept=self.re_accept
        missed_acceptedPeaks=list(set(re_accept).difference(flat))
        re_accept= re_accept+ missed_acceptedPeaks

        re_accept2=[]
        #[R peak index, position in array], left RR, right RR]
        for x in range(len(re_accept)):  
            
            pos=bisect.bisect(flat,re_accept[x])
        
            if pos==0: # start of list
                left_dt=-1
                right_dt=flat[pos]-re_accept[x]
            elif pos==len(flat): #end of list
                left_dt=re_accept[x]-flat[pos-1]
                right_dt=-1
            else: #middle of the list
                left_dt=re_accept[x]-flat[pos-1]
                right_dt=flat[pos]-re_accept[x]
                
            re_accept2.append([re_accept[x],pos,left_dt,right_dt])
        
        # if accepted peaks are trying to insert in the same place remove them to avoid confusion
        re_accept2=np.array(re_accept2)
        if len(re_accept2):
            unique, counts = np.unique(re_accept2[:,1], return_counts=True)
            key=[unique[x] for x in range(len(unique)) if counts[x]==1]       
            re_accept3=[]
        
            for x in key:
                idx=np.where(re_accept2[:,1]==x)
                re_accept3.append(re_accept2[idx[0][0]])              
        else:
            re_accept3=[]
        
        #step 2b: check to see if RR-peaks are with the HR range and add into list      
       
        #getting correct nested matrix positioning
        initPos=[len(x) for x in goodRPeaks]
        initPos=[0]+initPos
        
        fPos=[]
        for ll in range(len(initPos)-1):
            if ll==0:
                fPos.append(0)   
            else:
                fPos.append(sum(initPos[0:ll+1]))
        
        good_ReRPeaks=[]
        #insert good peaks back into goodRPeaks matrix
        for x in re_accept3:
            #only right accepted
            if x[3]<=max_dt and x[3]>=min_dt:
                pos1=bisect.bisect(fPos,x[1])-1
                bisect.insort(goodRPeaks[pos1],x[0])
                
            #only left accepted
            if x[2]<=max_dt and x[2]>=min_dt:
                pos2=bisect.bisect(fPos,x[1])-1
                
                if x[1]==fPos[pos2] and not(x[1]==0):
                    pos2=pos2-1
                bisect.insort(goodRPeaks[pos2],x[0])
                           
            if (x[3]<=max_dt and x[3]>=min_dt) or(x[2]<=max_dt and x[2]>=min_dt):
                good_ReRPeaks.append(x[0])
                
                
        accepted_HR=[]        
        #calculate final HR        
        for good in goodRPeaks: 
            if len(good)>2:       
                HR=60/np.diff(t[good])#difference in RR interval times
                HR_time= t[good][:-1] + np.diff(t[good])/2        
                accepted_HR.append(np.array([HR_time, HR]).transpose())
        
        self.good_ReRPeaks=good_ReRPeaks
        
        return accepted_HR
    
    def ConfidenceThreshold(self):
        '''
        Returns the confidence threshold used to segment the R peak data to
        calculate the HR
        
        This is used in the legend of a plot

        '''
        
        return self.Confidence_threshold
    
    def reAcceptPeaks(self):
        '''
        This is paired with the acceptedHR2 method. 
        
        it returns the index of the R peaks that are reaccepted
        '''
        
        return self.good_ReRPeaks
    
    def all_detector(self, unfiltered_ecg):
        '''
        calculates all of the R peaks for the R peak detection method
        
        returns a dictionary containing each of the R peak algorithms as
        the key and their R peak indeces
        
        I also reject some peaks from the twoAve detection method that are below 0
        and above 10 mV when the signal is filtered (1-50hz)
        '''
        allPeaks={}
        
            
        # allPeaks['ham']=self.hamilton_detector(unfiltered_ecg)
        # self.ham=allPeaks['ham']
        # allPeaks['chris']=self.christov_detector(unfiltered_ecg)
        # self.chris=allPeaks['chris']
        # allPeaks['eng']=self.engzee_detector(unfiltered_ecg)
        # self.eng=allPeaks['eng']
        # allPeaks['match']=self.matched_filter_detector(unfiltered_ecg,'template_360hz.csv')
        # self.match=allPeaks['match']
        # allPeaks['swt']=self.swt_detector(unfiltered_ecg)
        # self.swt=allPeaks['swt']
        # allPeaks['panTom']=self.pan_tompkins_detector(unfiltered_ecg)
        # self.panTom=allPeaks['panTom']
        
        allPeaks['twoAve']=self.two_average_detector(unfiltered_ecg)
        allPeaks['myant']=self.myant_detector(unfiltered_ecg)
        
        
        
        # remove peaks that are detected below 0 with a filter between 1-50hz
        
        #     # cleaning ECG signal 
        # fh=1
        # fc=50
        # order=3
        # b, a = signal.butter(order, fc/(self.fs/2),'low')
        # bh, ah = signal.butter(order, fh/(self.fs/2),'high')
        # sig=signal.filtfilt(bh, ah,unfiltered_ecg)
        # self.cleanSig=sig
        
        
        # allPeaks['twoAve']=[idx for idx in allPeaks['twoAve'] if sig[idx]<=10 and sig[idx]>=0 ]

        return allPeaks
        

    def myant_detector(self, unfiltered_ecg):
        """
        Uses myant detector algorithm. Ensure the ECG_Rpeak_HR.py file is in the 
        same folder as this file
        """
        #without thresholding
        #data_blr=bw_remove(unfiltered_ecg,self.fs)                
        #rpeaks,_,_ =ecg(data_blr,sampling_rate=self.fs,show=False)
        
        #this removes peaks with threshold of 20% RMS post R peaks
        try:
            #rpeaks=self.median_beat_correlation( unfiltered_ecg)
            _,_,_,_,_,_,_,rpeaks,_,_=RSIG.calc_RbasedFeatures(unfiltered_ecg,self.fs) #just returning the thresholded Rpeaks
            self.myant=rpeaks
            
            
            #rpeaks,_=rpeak_detection(bw_remove(unfiltered_ecg,self.fs),self.fs)
        except Exception as ex:
            print(traceback.format_exc())
            rpeaks=[]
        return rpeaks
    

    
    def hamilton_detector(self, unfiltered_ecg):
        """
        P.S. Hamilton, 
        Open Source ECG Analysis Software Documentation, E.P.Limited, 2002.
        """
        
        f1 = 8/self.fs
        f2 = 16/self.fs

        b, a = signal.butter(3, [f1*2, f2*2], btype='bandpass')

        filtered_ecg = signal.filtfilt(b, a, unfiltered_ecg)
#        filtered_ecg = signal.lfilter(b, a, unfiltered_ecg)

        diff = abs(np.diff(filtered_ecg))

        b = np.ones(int(0.08*self.fs))
        b = b/int(0.08*self.fs)
        a = [1]
        
        ma = signal.filtfilt(b, a, diff)
        #ma = signal.lfilter(b, a, diff)

        ma[0:len(b)*2] = 0

        n_pks = []
        n_pks_ave = 0.0
        s_pks = []
        s_pks_ave = 0.0
        QRS = [0]
        RR = []
        RR_ave = 0.0

        th = 0.0

        i=0
        idx = []
        peaks = []  

        for i in range(len(ma)):

            if i>0 and i<len(ma)-1:
                if ma[i-1]<ma[i] and ma[i+1]<ma[i]:
                    peak = i
                    peaks.append(i)

                    if ma[peak] > th and (peak-QRS[-1])>0.3*self.fs:        
                        QRS.append(peak)
                        idx.append(i)
                        s_pks.append(ma[peak])
                        if len(n_pks)>8:
                            s_pks.pop(0)
                        s_pks_ave = np.mean(s_pks)

                        if RR_ave != 0.0:
                            if QRS[-1]-QRS[-2] > 1.5*RR_ave:
                                missed_peaks = peaks[idx[-2]+1:idx[-1]]
                                for missed_peak in missed_peaks:
                                    if missed_peak-peaks[idx[-2]]>int(0.360*self.fs) and ma[missed_peak]>0.5*th:
                                        QRS.append(missed_peak)
                                        QRS.sort()
                                        break

                        if len(QRS)>2:
                            RR.append(QRS[-1]-QRS[-2])
                            if len(RR)>8:
                                RR.pop(0)
                            RR_ave = int(np.mean(RR))

                    else:
                        n_pks.append(ma[peak])
                        if len(n_pks)>8:
                            n_pks.pop(0)
                        n_pks_ave = np.mean(n_pks)

                    th = n_pks_ave + 0.45*(s_pks_ave-n_pks_ave)

                    i+=1

        QRS.pop(0)

        return QRS

    
    def christov_detector(self, unfiltered_ecg):
        """
        Ivaylo I. Christov, 
        Real time electrocardiogram QRS detection using combined 
        adaptive threshold, BioMedical Engineering OnLine 2004, 
        vol. 3:28, 2004.
        """
        total_taps = 0

        b = np.ones(int(0.02*self.fs))
        b = b/int(0.02*self.fs)
        total_taps += len(b)
        a = [1]
        
        #MA1 = signal.filtfilt(b, a, unfiltered_ecg)
        MA1 = signal.lfilter(b, a, unfiltered_ecg)

        b = np.ones(int(0.028*self.fs))
        b = b/int(0.028*self.fs)
        total_taps += len(b)
        a = [1]
 
        #MA2 = signal.filtfilt(b, a, MA1)
        MA2 = signal.lfilter(b, a, MA1)

        Y = []
        for i in range(1, len(MA2)-1):
            
            diff = abs(MA2[i+1]-MA2[i-1])

            Y.append(diff)

        b = np.ones(int(0.040*self.fs))
        b = b/int(0.040*self.fs)
        total_taps += len(b)
        a = [1]
        
        MA3 = signal.filtfilt(b, a, Y)
        #MA3 = signal.lfilter(b, a, Y)

        MA3[0:total_taps] = 0

        ms50 = int(0.05*self.fs)
        ms200 = int(0.2*self.fs)
        ms1200 = int(1.2*self.fs)
        ms350 = int(0.35*self.fs)

        M = 0
        newM5 = 0
        M_list = []
        MM = []
        M_slope = np.linspace(1.0, 0.6, ms1200-ms200)
        F = 0
        F_list = []
        R = 0
        RR = []
        Rm = 0
        R_list = []

        MFR = 0
        MFR_list = []

        QRS = []

        for i in range(len(MA3)):

            # M
            if i < 5*self.fs:
                M = 0.6*np.max(MA3[:i+1])
                MM.append(M)
                if len(MM)>5:
                    MM.pop(0)

            elif QRS and i < QRS[-1]+ms200:
                newM5 = 0.6*np.max(MA3[QRS[-1]:i])
                if newM5>1.5*MM[-1]:
                    newM5 = 1.1*MM[-1]

            elif QRS and i == QRS[-1]+ms200:
                if newM5==0:
                    newM5 = MM[-1]
                MM.append(newM5)
                if len(MM)>5:
                    MM.pop(0)    
                M = np.mean(MM)    
            
            elif QRS and i > QRS[-1]+ms200 and i < QRS[-1]+ms1200:

                M = np.mean(MM)*M_slope[i-(QRS[-1]+ms200)]

            elif QRS and i > QRS[-1]+ms1200:
                M = 0.6*np.mean(MM)

            # F
            if i > ms350:
                F_section = MA3[i-ms350:i]
                max_latest = np.max(F_section[-ms50:])
                max_earliest = np.max(F_section[:ms50])
                F = F + ((max_latest-max_earliest)/150.0)

            # R
            if QRS and i < QRS[-1]+int((2.0/3.0*Rm)):

                R = 0

            elif QRS and i > QRS[-1]+int((2.0/3.0*Rm)) and i < QRS[-1]+Rm:

                dec = (M-np.mean(MM))/1.4
                R = 0 + dec


            MFR = M+F+R
            M_list.append(M)
            F_list.append(F)
            R_list.append(R)
            MFR_list.append(MFR)

            if not QRS and MA3[i]>MFR:
                QRS.append(i)
            
            elif QRS and i > QRS[-1]+ms200 and MA3[i]>MFR:
                QRS.append(i)
                if len(QRS)>2:
                    RR.append(QRS[-1]-QRS[-2])
                    if len(RR)>5:
                        RR.pop(0)
                    Rm = int(np.mean(RR))

        QRS.pop(0)
        
        return QRS

    
    def engzee_detector(self, unfiltered_ecg):
        """
        C. Zeelenberg, A single scan algorithm for QRS detection and
        feature extraction, IEEE Comp. in Cardiology, vol. 6,
        pp. 37-42, 1979 with modifications A. Lourenco, H. Silva,
        P. Leite, R. Lourenco and A. Fred, “Real Time
        Electrocardiogram Segmentation for Finger Based ECG
        Biometrics”, BIOSIGNALS 2012, pp. 49-54, 2012.
        """
                
        f1 = 48/self.fs
        f2 = 52/self.fs
        b, a = signal.butter(4, [f1*2, f2*2], btype='bandstop')
        
        #filtered_ecg = signal.lfilter(b, a, unfiltered_ecg)
        filtered_ecg = signal.filtfilt(b, a, unfiltered_ecg)

        diff = np.zeros(len(filtered_ecg))
        for i in range(4, len(diff)):
            diff[i] = filtered_ecg[i]-filtered_ecg[i-4]

        ci = [1,4,6,4,1]
        #low_pass = signal.lfilter(ci, 1, diff)        
        low_pass = signal.filtfilt(ci, 1, diff)

        low_pass[:int(0.2*self.fs)] = 0
      
        ms200 = int(0.2*self.fs)
        ms1200 = int(1.2*self.fs)        
        ms160 = int(0.16*self.fs)
        neg_threshold = int(0.01*self.fs)

        M = 0
        M_list = []
        neg_m = []
        MM = []
        M_slope = np.linspace(1.0, 0.6, ms1200-ms200)

        QRS = []
        r_peaks = []

        counter = 0

        thi_list = []
        thi = False
        thf_list = []
        thf = False

        for i in range(len(low_pass)):

            # M
            if i < 5*self.fs:
                M = 0.6*np.max(low_pass[:i+1])
                MM.append(M)
                if len(MM)>5:
                    MM.pop(0)

            elif QRS and i < QRS[-1]+ms200:

                newM5 = 0.6*np.max(low_pass[QRS[-1]:i])

                if newM5>1.5*MM[-1]:
                    newM5 = 1.1*MM[-1]

            elif QRS and i == QRS[-1]+ms200:
                MM.append(newM5)
                if len(MM)>5:
                    MM.pop(0)    
                M = np.mean(MM)    
            
            elif QRS and i > QRS[-1]+ms200 and i < QRS[-1]+ms1200:

                M = np.mean(MM)*M_slope[i-(QRS[-1]+ms200)]

            elif QRS and i > QRS[-1]+ms1200:
                M = 0.6*np.mean(MM)

            M_list.append(M)
            neg_m.append(-M)


            if not QRS and low_pass[i]>M:
                QRS.append(i)
                thi_list.append(i)
                thi = True
            
            elif QRS and i > QRS[-1]+ms200 and low_pass[i]>M:
                QRS.append(i)
                thi_list.append(i)
                thi = True

            if thi and i<thi_list[-1]+ms160:
                if low_pass[i]<-M and low_pass[i-1]>-M:
                    #thf_list.append(i)
                    thf = True
                    
                if thf and low_pass[i]<-M:
                    thf_list.append(i)
                    counter += 1
                
                elif low_pass[i]>-M and thf:
                    counter = 0
                    thi = False
                    thf = False
            
            elif thi and i>thi_list[-1]+ms160:
                    counter = 0
                    thi = False
                    thf = False                                        
            
            if counter>neg_threshold:
                unfiltered_section = unfiltered_ecg[thi_list[-1]-int(0.01*self.fs):i]
                r_peaks.append(self.engzee_fake_delay+
                               np.argmax(unfiltered_section)+thi_list[-1]-int(0.01*self.fs))
                counter = 0
                thi = False
                thf = False

        return r_peaks

    
    def matched_filter_detector(self, unfiltered_ecg, template_file = ""):
        """
        FIR matched filter using template of QRS complex.
        Template provided for 250Hz and 360Hz. Optionally provide your
        own template file where every line has one sample.
        Uses the Pan and Tompkins thresholding method.
        """
        current_dir = pathlib.Path(__file__).resolve()

        if len(template_file) > 1:
            template = np.loadtxt(template_file)
        else:
            if self.fs == 250:
                template_dir = current_dir.parent/'templates'/'template_250hz.csv'
                template = np.loadtxt(template_dir)
            elif self.fs == 360:
                template_dir = current_dir.parent/'templates'/'template_360hz.csv'
                template = np.loadtxt(template_dir)
            else:
                print('\n!!No template for this frequency!!\n')
                return False

        f0 = 0.1/self.fs
        f1 = 48/self.fs

        b, a = signal.butter(4, [f0*2, f1*2], btype='bandpass')
        
        #prefiltered_ecg = signal.lfilter(b, a, unfiltered_ecg)
        prefiltered_ecg = signal.filtfilt(b, a, unfiltered_ecg)

        matched_coeffs = template[::-1]  #time reversing template

        #detection = signal.lfilter(matched_coeffs, 1, prefiltered_ecg)
        detection = signal.filtfilt(matched_coeffs, 1, prefiltered_ecg)  # matched filter FIR filtering
        squared = detection*detection  # squaring matched filter output
        squared[:len(template)] = 0

        squared_peaks = panPeakDetect(squared, self.fs)
  
        return squared_peaks

    
    def swt_detector(self, unfiltered_ecg):
        """
        Stationary Wavelet Transform 
        based on Vignesh Kalidas and Lakshman Tamil. 
        Real-time QRS detector using Stationary Wavelet Transform 
        for Automated ECG Analysis. 
        In: 2017 IEEE 17th International Conference on 
        Bioinformatics and Bioengineering (BIBE). 
        Uses the Pan and Tompkins thresolding.
        """
        
        swt_level=3
        padding = -1
        for i in range(1000):
            if (len(unfiltered_ecg)+i)%2**swt_level == 0:
                padding = i
                break

        if padding > 0:
            unfiltered_ecg = np.pad(unfiltered_ecg, (0, padding), 'edge')
        elif padding == -1:
            print("Padding greater than 1000 required\n")    

        swt_ecg = pywt.swt(unfiltered_ecg, 'db3', level=swt_level)
        swt_ecg = np.array(swt_ecg)
        swt_ecg = swt_ecg[0, 1, :]

        squared = swt_ecg*swt_ecg

        f1 = 0.01/self.fs
        f2 = 10/self.fs

        b, a = signal.butter(3, [f1*2, f2*2], btype='bandpass')
        filtered_squared = signal.lfilter(b, a, squared) 
        #filtered_squared = signal.filtfilt(b, a, squared) 

        filt_peaks = panPeakDetect(filtered_squared, self.fs)
        
        return filt_peaks


    def pan_tompkins_detector(self, unfiltered_ecg, MWA_name='convolve'):
        """
        Jiapu Pan and Willis J. Tompkins.
        A Real-Time QRS Detection Algorithm. 
        In: IEEE Transactions on Biomedical Engineering 
        BME-32.3 (1985), pp. 230–236.
        """
        
        f1 = 5/self.fs
        f2 = 15/self.fs

        b, a = signal.butter(3, [f1*2, f2*2], btype='bandpass')

        #filtered_ecg = signal.lfilter(b, a, unfiltered_ecg)        
        filtered_ecg = signal.filtfilt(b, a, unfiltered_ecg)  

        diff = np.diff(filtered_ecg) 

        squared = diff*diff

        N = int(0.12*self.fs)
        mwa = MWA_from_name(MWA_name)(squared, N)
        mwa[:int(0.2*self.fs)] = 0

        mwa_peaks = panPeakDetect(mwa, self.fs)

        return mwa_peaks


    def two_average_detector(self, unfiltered_ecg, MWA_name='cumulative'):
        """
        Elgendi, Mohamed & Jonkman, 
        Mirjam & De Boer, Friso. (2010).
        Frequency Bands Effects on QRS Detection.
        The 3rd International Conference on Bio-inspired Systems 
        and Signal Processing (BIOSIGNALS2010). 428-431.
        """
        
        f1 = 8/self.fs
        f2 = 20/self.fs

        b, a = signal.butter(3, [f1*2, f2*2], btype='bandpass')

        #filtered_ecg = signal.lfilter(b, a, unfiltered_ecg)
        filtered_ecg = signal.filtfilt(b, a, unfiltered_ecg)
        

        window1 = int(0.12*self.fs)
        mwa_qrs = MWA_from_name(MWA_name)(abs(filtered_ecg), window1)

        window2 = int(0.6*self.fs)
        mwa_beat = MWA_from_name(MWA_name)(abs(filtered_ecg), window2)

        blocks = np.zeros(len(unfiltered_ecg))
        block_height = np.max(filtered_ecg)

        for i in range(len(mwa_qrs)):
            if mwa_qrs[i] > mwa_beat[i]:
                blocks[i] = block_height
            else:
                blocks[i] = 0

        QRS = []

        for i in range(1, len(blocks)):
            if blocks[i-1] == 0 and blocks[i] == block_height:
                start = i
            
            elif blocks[i-1] == block_height and blocks[i] == 0:
                end = i-1

                if end-start>int(0.08*self.fs):
                    detection = np.argmax(filtered_ecg[start:end+1])+start
                    if QRS:
                        if detection-QRS[-1]>int(0.3*self.fs):
                            QRS.append(detection)
                    else:
                        QRS.append(detection)
                        
                        
        
        self.twoave=QRS
        
        return QRS
    
    def median_beat_correlation(self, data): #, channel_number,name,timestamp):
        
        
        data_length = len(data)/self.sampling_frequency        
        processed_data = RSIG.bw_remove(data,self.fs)
        
        # myant R peaks
        
        rpeaks,_=RSIG.rpeak_detection(processed_data,self.fs)
        templates, rpeaks=RSIG.extract_beatTemplates(processed_data,rpeaks,self.fs)
        
        # rpeaks, ts_tmpl, templates = ecg(signal=processed_data,sampling_rate=self.fs,show=False)
        
        RRs = np.diff(rpeaks)/self.sampling_frequency

        
        count_bad_RRs = 0
        RRsum = np.zeros((len(RRs),1))
        badRR_st = []
        badRR_ed = []
        for iRP in range(len(RRs)):
            if iRP == 0:
               RRsum[iRP,0]= RRs[iRP] + rpeaks[0]/self.sampling_frequency
            else:
               RRsum[iRP,0]= RRsum[iRP-1,0] + RRs[iRP]
               
            if RRs[iRP] > 1.5 or RRs[iRP] < 0.3:
                count_bad_RRs += RRs[iRP]
                if iRP == 0:
                    badRR_st.append(0)
                    badRR_ed.append(RRsum[iRP,0])
                else:
                    badRR_st.append(RRsum[iRP-1,0])
                    badRR_ed.append(RRsum[iRP,0])
                        
        bad_RR = count_bad_RRs/data_length * 100        
        rw, cl = templates.shape        
        median_beat = np.zeros((1,cl))
        max_beat = np.zeros((1,cl))
        min_beat = np.zeros((1,cl))
        dif_beat = np.zeros((1,cl))
        rpeak2peak_amp = np.zeros((rw,1))
        bl_wholerms = np.zeros((rw,1))
        bl_prerms = np.zeros((rw,1))
        bl_peakrms = np.zeros((rw,1))
        bl_postrms = np.zeros((rw,1))
        SNR_individual = np.zeros((rw,1))
        error_beat = np.zeros((rw,cl))
        error_rms = np.zeros((rw,1))
        SNR_psd = np.zeros((rw,1))
        SNR_mean = np.zeros((rw,1))
        SNR_std = np.zeros((rw,1))
        SNR_diff = np.zeros((rw,cl))


        rms_templates=[]

        
        for iCL in range(cl):
            median_beat[0,iCL] = np.median(templates[:,iCL])
            max_beat[0,iCL] = np.max(templates[:,iCL])
            min_beat[0,iCL] = np.min(templates[:,iCL])
            dif_beat[0,iCL] = max_beat[0,iCL] - min_beat[0,iCL]
            
        median_rms = np.sqrt(np.mean(median_beat[0,:]**2))
        
        for iRW in range(rw):
            r_peak_amp = templates[iRW, int(0.2 * self.sampling_frequency)]
            r_trough_amp = np.min(templates[iRW, int(0.2 * self.sampling_frequency):int(0.33 * self.sampling_frequency)])
            rpeak2peak_amp[iRW,0] = r_peak_amp - r_trough_amp
            
            
            
            pk_point = 0.2 *  self.sampling_frequency
            bl_start_point = int((0.4 * pk_point) + pk_point)
            test_st_pt = int(pk_point - (0.3 * pk_point))
            test_ed_pt = int(pk_point + (0.3 * pk_point))
            max_point = np.max(np.abs(templates[iRW,test_st_pt:test_ed_pt]))
            
            SNR_individual[iRW,0] = max_point/np.std(templates[iRW,bl_start_point:])

            for iCL in range(cl):
                error_beat[iRW,iCL]=templates[iRW,iCL]-median_beat[0,iCL]
            error_rms[iRW,0] = mean_squared_error(median_beat[0,:], templates[iRW,:], squared=False)
            


        pk_point = 0.2 *  self.sampling_frequency
        bl_start_point = int((0.4 * pk_point) + pk_point)
        test_st_pt = int(pk_point - (0.3 * pk_point))
        test_ed_pt = int(pk_point + (0.3 * pk_point))
        max_point = np.max(np.abs(median_beat[0,test_st_pt:test_ed_pt]))
        SNR = max_point/np.mean(dif_beat[0,bl_start_point:])
          
        corr_matrix = np.zeros((rw,1))
        for iRW in range(rw):
            corr_matrix[iRW,0] = np.corrcoef(templates[iRW,:], median_beat[0,:])[0, 1]
        
        corr_AT_boolean = np.concatenate((corr_matrix[:,0] > 0.7),axis=None)
        avg_rpeak2peak_amp = np.mean(rpeak2peak_amp[:, 0])
        std_rpeak2peak_amp = np.std(rpeak2peak_amp[:,0])
        median_rpeak2peak_amp = np.median(rpeak2peak_amp[:,0])

        peaks_num = np.arange(1, len(rpeaks) + 1, 1).reshape(len(rpeaks), 1)        
        res_to_save = np.concatenate((peaks_num, rpeaks.reshape(len(rpeaks), 1), rpeak2peak_amp,error_rms,SNR_individual), axis=1)

        error4_list = np.array([row for row in res_to_save if row[3] <= ((0.2*median_rpeak2peak_amp))])
        
        if len(error4_list)>0:
            finalRpeaks=[int(idx) for idx in error4_list[:,1]]
        else:
            finalRpeaks=rpeaks
        
            
        return finalRpeaks
            

def MWA_from_name(function_name):
    if function_name == "cumulative":
        return MWA_cumulative
    elif function_name == "convolve":
        return MWA_convolve
    elif function_name == "original":
        return MWA_original
    else: 
        raise RuntimeError('invalid moving average function!')

#Fast implementation of moving window average with numpy's cumsum function 
def MWA_cumulative(input_array, window_size):
    
    ret = np.cumsum(input_array, dtype=float)
    ret[window_size:] = ret[window_size:] - ret[:-window_size]
    
    for i in range(1,window_size):
        ret[i-1] = ret[i-1] / i
    ret[window_size - 1:]  = ret[window_size - 1:] / window_size
    
    return ret

#Original Function 
def MWA_original(input_array, window_size):

    mwa = np.zeros(len(input_array))
    mwa[0] = input_array[0]
    
    for i in range(2,len(input_array)+1):
        if i < window_size:
            section = input_array[0:i]
        else:
            section = input_array[i-window_size:i]        
        
        mwa[i-1] = np.mean(section)

    return mwa

#Fast moving window average implemented with 1D convolution 
def MWA_convolve(input_array, window_size):
    
    ret = np.pad(input_array, (window_size-1,0), 'constant', constant_values=(0,0))
    ret = np.convolve(ret,np.ones(window_size),'valid')
    
    for i in range(1,window_size):
        ret[i-1] = ret[i-1] / i
    ret[window_size-1:] = ret[window_size-1:] / window_size
    
    return ret


def normalise(input_array):

    output_array = (input_array-np.min(input_array))/(np.max(input_array)-np.min(input_array))

    return output_array


def panPeakDetect(detection, fs):    

    min_distance = int(0.25*fs)

    signal_peaks = [0]
    noise_peaks = []

    SPKI = 0.0
    NPKI = 0.0

    threshold_I1 = 0.0
    threshold_I2 = 0.0

    RR_missed = 0
    index = 0
    indexes = []

    missed_peaks = []
    peaks = []

    for i in range(len(detection)):

        if i>0 and i<len(detection)-1:
            if detection[i-1]<detection[i] and detection[i+1]<detection[i]:
                peak = i
                peaks.append(i)

                if detection[peak]>threshold_I1 and (peak-signal_peaks[-1])>0.3*fs:
                        
                    signal_peaks.append(peak)
                    indexes.append(index)
                    SPKI = 0.125*detection[signal_peaks[-1]] + 0.875*SPKI
                    if RR_missed!=0:
                        if signal_peaks[-1]-signal_peaks[-2]>RR_missed:
                            missed_section_peaks = peaks[indexes[-2]+1:indexes[-1]]
                            missed_section_peaks2 = []
                            for missed_peak in missed_section_peaks:
                                if missed_peak-signal_peaks[-2]>min_distance and signal_peaks[-1]-missed_peak>min_distance and detection[missed_peak]>threshold_I2:
                                    missed_section_peaks2.append(missed_peak)

                            if len(missed_section_peaks2)>0:           
                                missed_peak = missed_section_peaks2[np.argmax(detection[missed_section_peaks2])]
                                missed_peaks.append(missed_peak)
                                signal_peaks.append(signal_peaks[-1])
                                signal_peaks[-2] = missed_peak   

                else:
                    noise_peaks.append(peak)
                    NPKI = 0.125*detection[noise_peaks[-1]] + 0.875*NPKI

                threshold_I1 = NPKI + 0.25*(SPKI-NPKI)
                threshold_I2 = 0.5*threshold_I1

                if len(signal_peaks)>8:
                    RR = np.diff(signal_peaks[-9:])
                    RR_ave = int(np.mean(RR))
                    RR_missed = int(1.66*RR_ave)

                index = index+1      
    
    signal_peaks.pop(0)

    return signal_peaks
'''
old R peak detection algorithm from myant

def bw_remove(data, fs):
    baseline_data = np.zeros(len(data))
    flen = np.floor(fs*0.5/2)
    for j in range(len(data)):
        index = np.arange(np.max([j-flen,1]),np.min([j+flen,len(data)]))
        index = index.astype(int)
        matx = [data[k] for k in index]
        baseline_data[j] = np.median(matx)
    data_blr = np.subtract(data,baseline_data)
    return data_blr
'''
def safe_div(x,y):
    if y == 0:
        return 0
    return x / y
