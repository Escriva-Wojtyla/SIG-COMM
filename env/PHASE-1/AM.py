#This file models AM modeulation using the baseband signal.
#The baseband signal will be from baseband.py


import numpy as np
import matplotlib.pyplot as plt
from Baseband import MultitonedSignal
from matplotlib.ticker import MultipleLocator

#defining the typical AM radio carrier frequency
CARRIER_FREQUENCY = 10000  # in Hz

#defining the modulation index
MODULATION_INDEX = 0.5  # Typical value between 0 and 1 

#defining the sampling frequency
SAMPLING_FREQUENCY = 200000
  # in Hz


def am_modulate(baseband_signal, carrier_freq=CARRIER_FREQUENCY, mod_index=MODULATION_INDEX, fs=SAMPLING_FREQUENCY):
    
    #Time vector based on the length of the baseband signal
    t = np.arange(len(baseband_signal)) / fs
    
    #Generating the carrier signal
    carrier = np.cos(2 * np.pi * carrier_freq * t)

    #AM signal equation
    am_signal = (1 + mod_index * baseband_signal) * carrier
    return t, am_signal

#PLOTTING THE AM MODULATED SIGNAL AND BASEBAND SIGNAL FOR DEBUGGING

if __name__ == "__main__":
    t, baseband_signal = MultitonedSignal.generate_multitoned_signal()
    t, am_signal = am_modulate(baseband_signal)

    #spectrum analysis 
    carrier = np.cos(2 * np.pi * CARRIER_FREQUENCY * t)

    # 2. Spectrum analysis for all three
    # We use np.abs() to get the magnitude and normalize by len(signal)
    spec_base = np.abs(np.fft.fft(baseband_signal)) / len(baseband_signal)
    spec_carrier = np.abs(np.fft.fft(carrier)) / len(carrier)
    spec_am = np.abs(np.fft.fft(am_signal)) / len(am_signal)
    
    freq = np.fft.fftfreq(len(am_signal), d=1/SAMPLING_FREQUENCY)
    
    #Plotting the baseband, carrier, and AM signals, all zoomed in for clarity

   

    #baseband, then Carrier, then AM signal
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

    # Middle: AM Modulated Time Domain
    ax1 = plt.subplot(3, 1, 2)
    ax1.xaxis.set_major_locator(MultipleLocator(0.005))
    ax1.yaxis.set_major_locator(MultipleLocator(1))
    plt.plot(t, am_signal, label='AM Signal', color='orange')
    plt.title('Time Domain: AM Modulated Signal', fontsize=8)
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
    plt.plot(freq[mask], spec_am[mask], label='AM Signal', color='red', linestyle='--')

    plt.title('Combined Frequency Spectrum Analysis (Positive Frequencies)', fontsize=8)
    plt.xlabel('Frequency [Hz]', fontsize=8)
    plt.ylabel('Magnitude', fontsize=8)
    
    # Dynamic zoom to see both Baseband and AM sidebands
    plt.xlim(-100, CARRIER_FREQUENCY + 1000) 
    plt.grid(True, which='both', color='gray', linestyle='-', linewidth=0.6, alpha=0.8)
    plt.minorticks_on()
    plt.grid(True, which='minor', color='black', linestyle=':', linewidth=0.4, alpha=0.5)
    plt.legend()

    plt.tight_layout() # Call this BEFORE show
    plt.show()


    
#End of AM.py
   