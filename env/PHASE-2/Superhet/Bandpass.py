#this file is the bandpass filter for the TRF phase 2
#parameters: bandwidth, center frequency, sampling frequency, order

import numpy as np
from scipy.signal import butter, lfilter, freqz
import matplotlib.pyplot as plt 


def butter_bandpass(lowcut, highcut, fs, order=3):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


class BandpassFilter:
    @staticmethod
    def bandpass_filter(data, lowcut, highcut, fs, order=3):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        y = lfilter(b, a, data)
        return y
    
    @staticmethod   
    def plot_frequency_response(lowcut, highcut, fs, order=3):
        b, a = butter_bandpass(lowcut, highcut, fs, order=order)
        w, h = freqz(b, a, worN=8000)
        plt.figure(figsize=(8, 5))
        plt.plot(0.5*fs*w/np.pi, np.abs(h), 'b')
        plt.plot(lowcut, 0.5*np.sqrt(2), 'ko')
        plt.plot(highcut, 0.5*np.sqrt(2), 'ko')
        plt.axvline(lowcut, color='k')
        plt.axvline(highcut, color='k')
        plt.xlim(0, 0.0925*fs)
        plt.title("Bandpass Filter Frequency Response")
        plt.xlabel('Frequency [Hz]')
        plt.ylabel('Gain')
        plt.grid()
        plt.show() 



#Example usage:

if __name__ == "__main__":  
    lowcut = 8000.0
    highcut = 12000.0
    fs = 200000.0
    order = 6
    BandpassFilter.plot_frequency_response(lowcut, highcut, fs, order)