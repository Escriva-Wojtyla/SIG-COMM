#This file models AWGN channel effects on the modulated signals.
#The modulated signals will be from PHASE-2MODS.py

import numpy as np
import matplotlib.pyplot as plt
from PHASE2MODS import AMModulator, FModulator
from matplotlib.ticker import MultipleLocator 
from Basebandphase2 import MultitonedSignal

class AWGNChannel:
    @staticmethod
    def add_awgn_noise(signal, snr_db):
        #Calculate signal power and convert to dB 
        signal_power = np.mean(signal**2)
        signal_power_db = 10 * np.log10(signal_power)
        
        #Calculate noise power in dB
        noise_power_db = signal_power_db - snr_db
        
        #Convert noise power from dB to linear scale
        noise_power = 10 ** (noise_power_db / 10)
        
        #Generate white Gaussian noise
        noise = np.sqrt(noise_power) * np.random.normal(size=signal.shape)
        
        #Add noise to the original signal
        noisy_signal = signal + noise
        return noisy_signal
    
#This section is for debugging and ensuring all functions work as desired
#An AM modulated signal will be generated and passed through the AWGN channel
#A plot will be generated to show the original and noisy signals    

"""
THIS IS FOR DEBUGGING PURPOSES ONLY
if __name__ == "__main__":      
    t, baseband_signal = MultitonedSignal.generate_multitoned_signal()
    baseband_signal = MultitonedSignal.lowpass_filter(baseband_signal)
    t, am_signal = AMModulator.am_modulate(baseband_signal) 
    noisy_am_signal = AWGNChannel.add_awgn_noise(am_signal, snr_db=10)  # Example SNR of 10 dB

    plt.figure(figsize=(10, 6))
    plt.plot(t, am_signal, label='Original AM Signal', alpha=0.7)
    plt.plot(t, noisy_am_signal, label='Noisy AM Signal (AWGN)', alpha=0.7)
    plt.title('AM Signal with AWGN')
    plt.xlabel('Time [s]')
    plt.ylabel('Amplitude')
    plt.xlim(0, 0.005)  # Zoom in for better visualization
    plt.legend()
    plt.grid(True)
    plt.show()
    plt.subplot(2, 1, 2)
    plt.plot(t, baseband_signal, label='Baseband Signal', color='orange')
    plt.title('Baseband Signal after Low-Pass Filtering')
    plt.xlabel('Time [s]')
    plt.ylabel('Amplitude')
    plt.xlim(0, 0.03)  # Zoom in for better visualization
    plt.legend()
    plt.tight_layout()
    plt.show()  



"""
