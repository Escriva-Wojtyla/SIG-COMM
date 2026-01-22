#This file models AM modeulation using the baseband signal.
#The baseband signal will be from baseband.py


import numpy as np
import matplotlib.pyplot as plt
from Basebandphase2 import MultitonedSignal
from matplotlib.ticker import MultipleLocator

#defining the typical AM radio carrier frequency
CARRIER_FREQUENCY = 10000  # in Hz

#defining the modulation index
MODULATION_INDEX = 0.5  # Typical value between 0 and 1 
MODULATION_INDEXWBFM = 5.0  # Higher value for wideband FM
#defining the sampling frequency
SAMPLING_FREQUENCY = 200000
  # in Hz

class AMModulator:
  @staticmethod
  def am_modulate(baseband_signal, carrier_freq=CARRIER_FREQUENCY, mod_index=MODULATION_INDEX, fs=SAMPLING_FREQUENCY):
      
      #Time vector based on the length of the baseband signal
      t = np.arange(len(baseband_signal)) / fs
      
      #Generating the carrier signal
      carrier = np.cos(2 * np.pi * carrier_freq * t)

      #AM signal equation
      am_signal = (1 + mod_index * baseband_signal) * carrier
      return t, am_signal



class FModulator:
    @staticmethod
    def fm_modulate(baseband_signal, carrier_freq, fs, kf=40):
        """
        NBFM Modulation: cos(2*pi*fc*t + 2*pi*kf * integral(m(t)dt))
        kf: Frequency sensitivity in Hz/V
        """
        t = np.arange(len(baseband_signal)) / fs
        
        # Numerical integration of the baseband signal
        integral_of_baseband = np.cumsum(baseband_signal) / fs
        
        # FM signal equation with 2*pi scaling for frequency deviation
        fm_signal = np.cos(2 * np.pi * carrier_freq * t + 2 * np.pi * kf * integral_of_baseband)
        return t, fm_signal

    def fm_wbfmodulate(baseband_signal, carrier_freq, fs, kf=800):
        """
        NBFM Modulation: cos(2*pi*fc*t + 2*pi*kf * integral(m(t)dt))
        kf: Frequency sensitivity in Hz/V
        """
        t = np.arange(len(baseband_signal)) / fs
        
        # Numerical integration of the baseband signal
        integral_of_baseband = np.cumsum(baseband_signal) / fs
        
        # FM signal equation with 2*pi scaling for frequency deviation
        fm_signal = np.cos(2 * np.pi * carrier_freq * t + 2 * np.pi * kf * integral_of_baseband)
        return t, fm_signal
   
 


#plotting all the modulated signals for debugging and verification

if __name__ == "__main__":
  t, baseband_signal = MultitonedSignal.generate_multitoned_signal()
  baseband_signal = MultitonedSignal.lowpass_filter(baseband_signal)
  
  t, am_signal = AMModulator.am_modulate(baseband_signal) 
  t, fm_signal = FModulator.fm_modulate(baseband_signal)
  t, wbfm_signal = FModulator.wbfm_modulate(baseband_signal)
  
  fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 8))

  # AM Signal Plot
  ax1.xaxis.set_major_locator(MultipleLocator(0.005))
  ax1.yaxis.set_major_locator(MultipleLocator(0.5))
  ax1.plot(t, am_signal, label='AM Signal', color='blue')
  ax1.set_title('Time Domain: AM Modulated Signal', fontsize=8)
  ax1.set_xlabel('Time [s]', fontsize=8)
  ax1.set_ylabel('Amplitude', fontsize=8)
  ax1.set_xlim(0, 0.005)
  ax1.grid(True, which='both', color='gray', linestyle='-', linewidth=0.6, alpha=0.8)

  # NBFM Signal Plot
  ax2.xaxis.set_major_locator(MultipleLocator(0.005))
  ax2.yaxis.set_major_locator(MultipleLocator(0.5))
  ax2.plot(t, fm_signal, label='NBFM Signal', color='red')
  ax2.set_title('Time Domain: NBFM Modulated Signal', fontsize=8)
  ax2.set_xlabel('Time [s]', fontsize=8)
  ax2.set_ylabel('Amplitude', fontsize=8)
  ax2.set_xlim(0, 0.0095)
  ax2.grid(True, which='both', color='gray', linestyle='-', linewidth=0.6, alpha=0.8)

  # WBFM Signal Plot
  ax3.xaxis.set_major_locator(MultipleLocator(0.005))
  ax3.yaxis.set_major_locator(MultipleLocator(0.5))
  ax3.plot(t, wbfm_signal, label='WBFM Signal', color='green')
  ax3.set_title('Time Domain: WBFM Modulated Signal', fontsize=8)
  ax3.set_xlabel('Time [s]', fontsize=8)
  ax3.set_ylabel('Amplitude', fontsize=8)
  ax3.set_xlim(0, 0.009)
  ax3.grid(True, which='both', color='gray', linestyle='-', linewidth=0.6, alpha=0.8)



  plt.tight_layout()
  plt.show()
#End of PHASE2MODS.py
  
