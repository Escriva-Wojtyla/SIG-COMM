#This file has the multitoned signal and the LPF.

#The file has a function for a LPF
#The multitoned signal will be passed through the LPF
#The output will be the baseband signal.

import numpy as np
from scipy.signal import butter, lfilter, freqz
import matplotlib.pyplot as plt

def butter_lowpass(cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a 

#The LPF parameters will be:
#Cutoff frequency = 44000 Hz
#Sampling frequency = 8000 Hz
#Order = 6      


#The LPF function will have the following parameters:
#data: The input signal to be filtered
#cutoff: The cutoff frequency of the filter
#fs: The sampling frequency of the signal
#order: The order of the filter 




#Multitoned signal:

class MultitonedSignal:

    @staticmethod
    def generate_multitoned_signal(fs, duration=1.0,):
        t = np.linspace(0, duration, int(fs*duration), endpoint=False)
        # Frequencies for the multitoned signal
        f1 = 45  # Frequency component 1
        f2 = 300  # Frequency component 2
        f3 = 800  # Frequency component 3
        signal = (np.sin(2 * np.pi * f1 * t)
                  + 0.5 * np.sin(2 * np.pi * f2 * t) + 
                np.sin(2 * np.pi * f3 * t))
        return t, signal
    
    @staticmethod
    def lowpass_filter(data,fs, cutoff=4000, order=6):
        b, a = butter_lowpass(cutoff, fs, order=order)
        y = lfilter(b, a, data)
        return y

#This section is r debgugging and ensureing all functins work as desired
#The multitoned signal will be passed through the LPF
#A plot will be zoomed to show the baseband singal and the multitoned signal

"""
THIS IS FOR DEBUGGING PURPOSES ONLY
if __name__ == "__main__":
    t, multitoned_signal = MultitonedSignal.generate_multitoned_signal()
    baseband_signal = lowpass_filter(multitoned_signal) 

   #Plots
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.plot(t, multitoned_signal, label='Multitoned Signal')
    plt.title('Multitoned Signal')
    plt.xlabel('Time [s]')
    plt.ylabel('Amplitude')
    plt.xlim(0, 0.05)  # Zoom in for better visualization
    plt.legend()    
    plt.subplot(2, 1, 2)
    plt.plot(t, baseband_signal, label='Baseband Signal', color='orange')
    plt.title('Baseband Signal after Low-Pass Filtering')
    plt.xlabel('Time [s]')
    plt.ylabel('Amplitude')
    plt.xlim(0, 0.05)  # Zoom in for better visualization
    plt.legend()
    plt.tight_layout()
    plt.show()   

"""   