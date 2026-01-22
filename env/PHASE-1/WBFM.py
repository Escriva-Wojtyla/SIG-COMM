#Wideband frequency modulation modelling, using:
#Baseband signal from Baseband.py


import numpy as np
import matplotlib.pyplot as plt
from Baseband import MultitonedSignal
from matplotlib.ticker import MultipleLocator


#Defining typical WBFM radio carrier frequency
CARRIER_FREQUENCY = 10000  # in Hz

#Defining modulation index for WBFM
MODULATION_INDEX = 25  # Typical value for WBFM    

#Defining sampling frequency
SAMPLING_FREQUENCY = 200000 # in Hz

def wbfm_modulate(baseband_signal, carrier_freq=CARRIER_FREQUENCY, mod_index=MODULATION_INDEX, fs=SAMPLING_FREQUENCY):
    
    #Time vector based on the length of the baseband signal
    t = np.arange(len(baseband_signal)) / fs
    
    #Integrating the baseband signal
    integral_of_baseband = np.cumsum(baseband_signal) / fs
    
    #Generating the WBFM signal
    wbfm_signal = np.cos(2 * np.pi * carrier_freq * t + 2 * np.pi * mod_index * integral_of_baseband)
    return t, wbfm_signal   

#PLOTTING THE WBFM MODULATED SIGNAL AND BASEBAND SIGNAL, AND CARRIER
#ALL ZOOMED IN FOR CLARITY

if __name__ == "__main__":
    t, baseband_signal = MultitonedSignal.generate_multitoned_signal()
    test = 2*np.cos(2*np.pi*10*t)
    t, wbfm_signal = wbfm_modulate(test)

    #spectrum analysis 
    carrier = np.cos(2 * np.pi * CARRIER_FREQUENCY * t)

    # 2. Spectrum analysis for all three
    # We use np.abs() to get the magnitude and normalize by len(signal)
    spec_base = np.abs(np.fft.fft(baseband_signal)) / len(baseband_signal)
    spec_carrier = np.abs(np.fft.fft(carrier)) / len(carrier)
    spec_wbfm = np.abs(np.fft.fft(wbfm_signal)) / len(wbfm_signal)
    
    freq = np.fft.fftfreq(len(wbfm_signal), d=1/SAMPLING_FREQUENCY)


    #Plotting the baseband, carrier, and WBFM signals, all zoomed in for clarity

    #baseband, then Carrier, then WBFM signal

   
    plt.figure(figsize=(12, 8))

    # Top: Baseband Time Domain
    ax2 = plt.subplot(3, 1, 1)
    ax2.xaxis.set_major_locator(MultipleLocator(0.05))
    ax2.yaxis.set_major_locator(MultipleLocator(1))
    plt.plot(t, baseband_signal, label='Baseband Signal')
    plt.title('Time Domain: Baseband Signal', fontsize=8)
    plt.xlabel('Time [s]', fontsize=8)
    plt.ylabel('Amplitude', fontsize=8)
    plt.grid(True, which='both', color='gray', linestyle='-', linewidth=0.6, alpha=0.8)
    plt.minorticks_on()
    plt.grid(True, which='minor', color='black', linestyle=':', linewidth=0.4, alpha=0.5)
    plt.legend()

    # Middle: NBFMM Modulated Time Domain
    ax1 = plt.subplot(3, 1, 2)
    ax1.xaxis.set_major_locator(MultipleLocator(0.005))
    ax1.yaxis.set_major_locator(MultipleLocator(1))
    plt.plot(t, wbfm_signal, label='WBFM Signal', color='orange')
    plt.title('Time Domain: WBFM Modulated Signal', fontsize=8)
    plt.xlabel('Time [s]',fontsize=8)
    plt.ylabel('Amplitude',fontsize=8) 
    plt.xlim(0, 0.02)
    plt.grid(True, which='both', color='gray', linestyle='-', linewidth=0.6, alpha=0.8)
    plt.minorticks_on()
    plt.grid(True, which='minor', color='black', linestyle=':', linewidth=0.4, alpha=0.5)
   
    plt.legend()

    # Bottom: Combined Spectrum (The "Same Axis" Plot)
    ax = plt.subplot(3, 1, 3)
    ax.xaxis.set_major_locator(MultipleLocator(1200))
    ax.yaxis.set_major_locator(MultipleLocator(0.1)) 
    # Only plot positive frequencies for clarity
    mask = freq >= 0 
    plt.plot(freq[mask], spec_base[mask], label='Baseband', color='blue', alpha=0.6)
    plt.plot(freq[mask], spec_carrier[mask], label='Carrier', color='green', alpha=0.5, linewidth=2)
    plt.plot(freq[mask], spec_wbfm[mask], label='WBFM Signal', color='red', linestyle='--')

    plt.title('Combined Frequency Spectrum Analysis (Positive Frequencies)', fontsize=8)
    plt.xlabel('Frequency [Hz]', fontsize=8)
    plt.ylabel('Magnitude', fontsize=8)
    
    # Dynamic zoom to see both Baseband and WBFM sidebands
    plt.xlim(-10, CARRIER_FREQUENCY + 1000) 
    plt.grid(True, which='both', color='gray', linestyle='-', linewidth=0.6, alpha=0.8)
    plt.minorticks_on()
    plt.grid(True, which='minor', color='black', linestyle=':', linewidth=0.4, alpha=0.5)
    plt.legend()

    plt.tight_layout() # Call this BEFORE show
    plt.show()


#End of NBFM.py