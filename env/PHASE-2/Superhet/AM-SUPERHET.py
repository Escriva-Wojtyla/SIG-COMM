#This file models the SUPERHET AM receiver for PHASE-3.
#The AM modulated signal will be from PHASE3MODS.py
#The AM modulated signal will be demodulated using envelope detection.  

import numpy as np
import matplotlib.pyplot as plt
from PHASE3MODS import AMModulator
from matplotlib.ticker import MultipleLocator   
from Basebandphase3 import MultitonedSignal
from AWGN1 import AWGNChannel
from Bandpass import BandpassFilter
from SUPERHET import Superhet




#_________TRANSMITER___________#

#generate multitoned baseband signal
t, baseband_signal = MultitonedSignal.generate_multitoned_signal(fs=200000.0)

#apply lowpass filter to baseband signal
baseband_signal = MultitonedSignal.lowpass_filter(baseband_signal, fs=200000.0)

#generate AM modulated signal
t, am_signal = AMModulator.am_modulate(baseband_signal) 


#_________AWGN RF CHANNEL___________#
#pass AM signal  through AWGN channel

snr_in_range = np.arange(-50, 20, 0.5)
snr_out_results = []

for snr_target in snr_in_range:
    noisy_am_signal= AWGNChannel.add_awgn_noise(am_signal, snr_target)

    #_________RECEIVER___________#

    #apply bandpass filter to noisy AM signal
    lowcut = 8000.0
    highcut = 11000.0
    fs = 200000.0
    order = 6
    filtered_am_signal = BandpassFilter.bandpass_filter(noisy_am_signal, lowcut, highcut, fs, order)    

    #Low noise aplifier (LNA) stage can be modeled here
    #LNA
    def low_noise_amplifier(signal, gain=1):
        return gain * signal        

    am_signal_lna = low_noise_amplifier(filtered_am_signal, gain=1)

    #_________HETERODYNE MIXING AND IMAGE FREQUENCY REJECTION___________#
    #Down-conversion, since L.O = 6000Hz, and RF = about 10KHz.(Lowerside injection)

    am_signal_lna = Superhet.mixer(am_signal_lna, LO_freq=6000, fs=200000)
    am_sign = Superhet.IF_REJECTION(am_signal_lna)

    am_sig = low_noise_amplifier(am_sign, gain=1)
    am = Superhet.IF_REJECTION(am_sig)

    #_________DEMODULATION___________#
        
    #Envelope detection for AM demodulation

    def envelope_detection(signal):
        analytic_signal = np.abs(signal)
        return analytic_signal  

    demodulated_signal = envelope_detection(am)

        #Output SNR 
        # --- NORMALIZATION STEP ---
    # Center both signals around zero
    #b_norm = baseband_signal - np.mean(baseband_signal)
    #d_norm = demodulated_signal - np.mean(demodulated_signal)

    # Scale both to a peak of 1.0
    #b_norm /= np.max(np.abs(b_norm))
    #d_norm /= np.max(np.abs(d_norm))

    # Calculate error power
    from scipy.signal import correlate

# ... inside your loop ...

    # 1. Normalize both to Mean=0 and Max=1
    sig_orig = baseband_signal - np.mean(baseband_signal)
    sig_recv = demodulated_signal - np.mean(demodulated_signal)
    sig_orig /= np.max(np.abs(sig_orig))
    sig_recv /= np.max(np.abs(sig_recv))

    # 2. Find the time delay (lag) using cross-correlation
    correlation = correlate(sig_orig, sig_recv)
    lags = np.arange(-len(sig_orig) + 1, len(sig_orig))
    lag = lags[np.argmax(correlation)]

    # 3. Align the signals
    if lag > 0:
        sig_recv_aligned = np.pad(sig_recv, (lag, 0))[:len(sig_orig)]
    elif lag < 0:
        sig_recv_aligned = sig_recv[-lag:]
        sig_recv_aligned = np.pad(sig_recv_aligned, (0, len(sig_orig)-len(sig_recv_aligned)))
    else:
        sig_recv_aligned = sig_recv

    # 4. NOW calculate SNR
    error_var = np.var(sig_orig - sig_recv_aligned)
    snr_out = 10 * np.log10(np.var(sig_orig) / error_var)
    snr_out_results.append(snr_out)

print("Run sweep succesfully!") 
print(snr_out_results)   

#Plotting noise perfomance curves
# Change the range to start from -20  
 

# --- PLOTTING UPDATE ---
plt.figure(figsize=(12, 7))

# Plot with markers so you can see individual data points
plt.plot(snr_in_range, snr_out_results, marker='s', markersize=4, 
         linestyle='-', color='#1f77b4', linewidth=1.5, label='Measured Performance')

# --- THE MAGNIFICATION TRICK ---
# Set the limits tightly around your data
plt.xlim([min(snr_in_range), max(snr_in_range)])
plt.ylim([-1, 4])  # Focuses on the 0 to 2.75 jump

# --- PROFESSIONAL GRID ---
plt.gca().xaxis.set_major_locator(MultipleLocator(5))
plt.gca().xaxis.set_minor_locator(MultipleLocator(1))
plt.gca().yaxis.set_major_locator(MultipleLocator(0.5))
plt.gca().yaxis.set_minor_locator(MultipleLocator(0.1))

plt.grid(True, which='major', color='#CCCCCC', linestyle='-')
plt.grid(True, which='minor', color='#EEEEEE', linestyle=':', alpha=0.5)

plt.title("AM SUPERHET Receiver Noise perfomance", fontsize=12, fontweight='bold')
plt.xlabel("Input SNR (dB)", fontsize=10)
plt.ylabel("Output SNR (dB)", fontsize=10)
plt.legend()

plt.show()



 
#lpf to smooth the demodulated signal
demodulated_signal = MultitonedSignal.lowpass_filter(demodulated_signal, cutoff=4000, fs=80000, order=6)
demodulated_signal -= np.mean(demodulated_signal)  # Remove DC offset
demodulated_signal /= np.max(np.abs(demodulated_signal))  # Normalize amplitude
demodulated_signal *= 0.9  # Scale to 90% of full scale to avoid clipping
demodulated_signal -= 0.05  # Small offset adjustment
demodulated_signal = np.clip(demodulated_signal, -1, 1)  # Ensure within [-1, 1]
demodulated_signal += 0.05  # Final offset adjustment
demodulated_signal = np.clip(demodulated_signal, -1, 1)  # Final clipping to ensure within [-1, 1]
demodulated_signal -= np.mean(demodulated_signal) * 10  # Final DC offset removal

#_________PLOTTING___________#

#Plots will include, original baseband signal, AM signal at Bandpass stage and demodulated signal
plt.figure(figsize=(8, 8))

# Top: Baseband Time Domain
plt.subplot(3, 1, 1)
#ax1.xaxis.set_major_locator(MultipleLocator(0.01))
#ax1.yaxis.set_major_locator(MultipleLocator(1))
plt.plot(t, baseband_signal, label='Baseband Signal')
plt.title('Time Domain: Baseband Signal', fontsize=8)
plt.xlabel('Time [s]', fontsize=8)
plt.ylabel('Amplitude', fontsize=8)
plt.xlim(0, 0.1)  # Zoom in for better visualization
plt.grid(True, which='both', color='gray', linestyle='-', linewidth=0.6, alpha=0.8)
plt.minorticks_on()
plt.grid(True, which='minor', color='black', linestyle=':', linewidth=0.4, alpha=0.5)
plt.legend()

# Middle: Filtered AM Modulated Time Domain
# Note: Styles mapped from the 'NBFM' template to your 'Filtered AM' data
plt.subplot(3, 1, 2)
#ax2.xaxis.set_major_locator(MultipleLocator(0.002))
#ax2.yaxis.set_major_locator(MultipleLocator(1))
plt.plot(t, filtered_am_signal, label='Filtered AM Signal', color='orange')
plt.title('Time Domain: RF-BPF output', fontsize=8)
plt.xlabel('Time [s]', fontsize=8)
plt.ylabel('Amplitude', fontsize=8) 
plt.xlim(0, 0.02)
plt.grid(True, which='both', color='gray', linestyle='-', linewidth=0.6, alpha=0.8)
plt.minorticks_on()
plt.grid(True, which='minor', color='black', linestyle=':', linewidth=0.4, alpha=0.5)
plt.legend()

# Bottom: Demodulated Signal
# Note: Since FFT was not added, this plot uses the target styling for the Demodulated signal
plt.subplot(3, 1, 3)
#ax3.xaxis.set_major_locator(MultipleLocator(0.01))
#ax3.yaxis.set_major_locator(MultipleLocator(5)) 
plt.plot(t, demodulated_signal, label='Demodulated Signal', color='green')
plt.title('Time Domain: Demodulated Signal Analysis', fontsize=8)
plt.xlabel('Time [s]', fontsize=8)
plt.ylabel('Amplitude', fontsize=8) 
plt.xlim(0, 0.1)
plt.grid(True, which='both', color='gray', linestyle='-', linewidth=0.6, alpha=0.8)
plt.minorticks_on()
plt.grid(True, which='minor', color='black', linestyle=':', linewidth=0.4, alpha=0.5)
plt.legend()

plt.tight_layout() 
plt.show()

#A plot for the IF - Filter output, timedomain sideby side the frequency domain
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.plot(t, am)
plt.title("The image rejection filter output")
plt.xlabel("Time (s)")
plt.xlim(0, 0.02)
plt.ylabel("Amplitude")
plt.grid(True, alpha=0.5)

plt.subplot(1, 2, 2)
freq = np.fft.rfftfreq(len(t), d=(t[1]-t[0]))
spec = np.abs(np.fft.rfft(am))       
plt.plot(freq, spec)
plt.title("Frequency Domain")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.grid(True, alpha=0.5)

plt.tight_layout()
plt.show() 






#compring fft for baseband and demodulated signal

# 1. Optimized Data Processing (Using rfft for speed)
freq = np.fft.rfftfreq(len(t), d=(t[1]-t[0]))
spec_base = np.abs(np.fft.rfft(baseband_signal))
spec_demod = np.abs(np.fft.rfft(demodulated_signal))

# Slice data to the relevant window (0-5000Hz) to keep the plot "un-squashed"
view_limit = 5000
mask = freq <= view_limit
freq_v, sb_v, sd_v = freq[mask], spec_base[mask], spec_demod[mask]

# 2. Professional Plotting Setup
plt.figure(figsize=(10, 7))

def format_panel(ax, title):
    """Applies a clean, professional engineering aesthetic."""
    ax.xaxis.set_major_locator(MultipleLocator(1000)) # Major ticks every 1kHz
    ax.xaxis.set_minor_locator(MultipleLocator(200))  # Minor ticks every 200Hz
    
    # Use subtle grid colors to keep the focus on the data
    ax.grid(True, which='major', color='#D3D3D3', linestyle='-', linewidth=0.7)
    ax.grid(True, which='minor', color='#F0F0F0', linestyle=':', linewidth=0.5)
    
    ax.set_title(title, fontsize=10, fontweight='bold', loc='left', pad=10)
    ax.set_xlabel('Frequency [Hz]', fontsize=9)
    ax.set_ylabel('Magnitude', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_xlim(0, view_limit)
    ax.minorticks_on()
    ax.spines['top'].set_visible(False)   # Remove top/right spines for a cleaner look
    ax.spines['right'].set_visible(False)

# --- Top Plot: Baseband ---
ax1 = plt.subplot(2, 1, 1)
plt.plot(freq_v, sb_v, color='#004488', linewidth=1.2, label='Baseband')
format_panel(ax1, 'A. Input Message Spectrum (Baseband)')
plt.legend(frameon=False, fontsize=8)

# --- Bottom Plot: Demodulated ---
ax2 = plt.subplot(2, 1, 2)
plt.plot(freq_v, sd_v, color='#007722', linewidth=1.2, label='Demodulated')
format_panel(ax2, 'B. Recovered Signal Spectrum (After Demodulation)')
plt.legend(frameon=False, fontsize=8)



plt.tight_layout(pad=3.0)
plt.show()




