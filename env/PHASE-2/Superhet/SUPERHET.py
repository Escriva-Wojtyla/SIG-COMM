#This file has the superhet class that will be used in the other SUPERHET RECIEVER FILESs

import numpy as np
from scipy.signal import butter, lfilter, freqz
import matplotlib.pyplot as plt
from Bandpass import BandpassFilter



def butter_bandpass(lowcut, highcut, fs, order=3):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


class Superhet:
    @staticmethod
    def mixer(signal, LO_freq, fs):
        t = np.arange(len(signal)) / fs
        lo_signal = np.cos(2 * np.pi * LO_freq * t)
        mixed_signal = signal * lo_signal
        return mixed_signal
    
    @staticmethod
    def IF_REJECTION(signal):
        passband = BandpassFilter.bandpass_filter(signal, lowcut= 2000, highcut=6000, fs=200000, order=3)
        return passband
        
    
    @staticmethod   
    def plot_frequency_response(lowcut, highcut, fs, order=5):
        b, a = butter_bandpass(lowcut, highcut, fs, order=order)
        w, h = freqz(b, a, worN=8000)
        plt.figure(figsize=(8, 5))
        plt.plot(0.5*fs*w/np.pi, np.abs(h), 'b')
        plt.plot(lowcut, 0.5*np.sqrt(2), 'ko')
        plt.plot(highcut, 0.5*np.sqrt(2), 'ko')
        plt.axvline(lowcut, color='k')
        plt.axvline(highcut, color='k')
        plt.xlim(0, 0.0925*fs)
        plt.title(" IMAGE REJECTION (BW = IF) FILTER Frequency Response")
        plt.xlabel('Frequency [Hz]')
        plt.ylabel('Gain')
        plt.grid()
        plt.show() 


#test
if __name__ == "__main__":  
    lowcut = 2000.0
    highcut = 6000.0
    fs = 200000.0
    order = 3
    Superhet.plot_frequency_response(lowcut, highcut, fs, order)
    




   


