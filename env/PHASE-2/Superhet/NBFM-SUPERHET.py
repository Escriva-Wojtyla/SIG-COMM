import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert
from PHASE3MODS import FModulator
from Basebandphase3 import MultitonedSignal
from AWGN1 import AWGNChannel
from Bandpass import BandpassFilter
from matplotlib.ticker import MultipleLocator
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, AutoMinorLocator
from SUPERHET import Superhet
from scipy.signal import correlate



# --- CONFIGURATION ---
CARRIER_FREQUENCY = 10000 
SAMPLING_FREQUENCY = 200000  # Increased for better resolution of 10kHz carrier
KF = 40 # Hz/Volt frequency sensitivity

# --- TRANSMITTER ---
# Ensure MultitonedSignal accepts fs to stay in sync
t, baseband_signal = MultitonedSignal.generate_multitoned_signal(fs=SAMPLING_FREQUENCY)
baseband_signal = MultitonedSignal.lowpass_filter(baseband_signal, fs=SAMPLING_FREQUENCY)

# Generate NBFM
t, nbfm_signal = FModulator.fm_modulate(baseband_signal, CARRIER_FREQUENCY, SAMPLING_FREQUENCY, KF) 

# --- CHANNEL ---

snr_in_range = np.arange(-50, 20, 0.5)
snr_out_results = []


for snr_target in snr_in_range:
    noisy_signal = AWGNChannel.add_awgn_noise(nbfm_signal, snr_target)

# --- RECEIVER ---
# 1. Bandpass Filter
    filtered_nbfm_signal = BandpassFilter.bandpass_filter(noisy_signal, 6000, 15000, SAMPLING_FREQUENCY, order=6)





#Low noise aplifier (LNA) stage can be modeled here
#LNA
    def low_noise_amplifier(signal, gain=10):
        return gain * signal        

    fm_signal_lna = low_noise_amplifier(filtered_nbfm_signal, gain=50)

#_________HETERODYNE MIXING AND IMAGE FREQUENCY REJECTION___________#


    fm_signal = Superhet.mixer(fm_signal_lna, LO_freq=6000, fs=200000)
    fm_sign = Superhet.IF_REJECTION(fm_signal)

    fm_sig = low_noise_amplifier(fm_sign, gain=10)  
    fm = Superhet.IF_REJECTION(fm_sig)




# 2. Demodulation
    def demodulate_fm(signal, fs, fc):
        analytic = hilbert(signal)
        inst_phase = np.unwrap(np.angle(analytic))
        # Frequency is the derivative of phase
        # (1/2pi) * dPhi/dt
        demod = np.diff(inst_phase) / (2 * np.pi) * fs
        demod = np.append(demod, demod[-1]) # Match length
        return demod - fc

    recovered_raw = demodulate_fm(fm, SAMPLING_FREQUENCY, CARRIER_FREQUENCY)

    # 3. Post-Demodulation LPF (Crucial to remove differentiation noise)
    demodulated_signal = MultitonedSignal.lowpass_filter(recovered_raw, cutoff=2000, fs=SAMPLING_FREQUENCY)

           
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

plt.title("NBFFM SUPERHET Receiver Noise perfomance", fontsize=12, fontweight='bold')
plt.xlabel("Input SNR (dB)", fontsize=10)
plt.ylabel("Output SNR (dB)", fontsize=10)
plt.legend()

plt.show()

demodulated_signal -= np.mean(demodulated_signal)  # Remove DC offset
demodulated_signal /= np.max(np.abs(demodulated_signal))  # Normalize amplitude
demodulated_signal *= 0.9  # Scale to 90% of full scale to avoid clipping
demodulated_signal -= 0.05  # Small offset adjustment
demodulated_signal = np.clip(demodulated_signal, -1, 1)  # Ensure within [-1, 1]
demodulated_signal += 0.05  # Final offset adjustment
demodulated_signal = np.clip(demodulated_signal, -1, 1)  # Final clipping to ensure within [-1, 1]
demodulated_signal -= np.mean(demodulated_signal) * 10  # Final DC offset removal


# --- PLOTTING ---

# --- DATA PREPARATION FOR FFT ---
# Standard FFT for Spectrum Analysis
freq = np.fft.rfftfreq(len(t), d=(t[1]-t[0]))
spec_base = np.abs(np.fft.rfft(baseband_signal))
spec_nbfm = np.abs(np.fft.rfft(filtered_nbfm_signal)) # New: Modulated Spectrum
spec_demod = np.abs(np.fft.rfft(demodulated_signal))

# Slice data for focused viewing
view_limit_base = 5000
mask_bb = freq <= view_limit_base

# Center the NBFM spectrum around the carrier
carrier_window = 4000
mask_rf = (freq >= CARRIER_FREQUENCY - carrier_window) & (freq <= CARRIER_FREQUENCY + carrier_window)

# --- TIME DOMAIN PLOTS ---
plt.figure(figsize=(10, 10))
plt.subplots_adjust(hspace=0.6)

# Top: Baseband Time Domain
ax1 = plt.subplot(3, 1, 1)
# Use AutoMinorLocator to prevent VS Code tick overflow errors
ax1.xaxis.set_major_locator(MultipleLocator(0.02)) 
ax1.xaxis.set_minor_locator(AutoMinorLocator(5))
plt.plot(t, baseband_signal, label='Baseband Signal')
plt.title('Time Domain: Baseband Signal', fontsize=9, fontweight='bold')
plt.xlabel('Time [s]', fontsize=8); plt.ylabel('Amplitude', fontsize=8)
plt.xlim(0, 0.1); plt.grid(True, which='major', alpha=0.5); plt.legend(fontsize=7)

# Middle: RF Bandpass Filter Output
ax2 = plt.subplot(3, 1, 2)
ax2.xaxis.set_major_locator(MultipleLocator(0.005))
ax2.xaxis.set_minor_locator(AutoMinorLocator(5))
plt.plot(t, filtered_nbfm_signal, label='Filtered NBFM', color='orange')
plt.title('Time Domain: RF-BPF Output', fontsize=9, fontweight='bold')
plt.xlabel('Time [s]', fontsize=8); plt.ylabel('Amplitude', fontsize=8)
plt.xlim(0, 0.02); plt.grid(True, which='major', alpha=0.5); plt.legend(fontsize=7)

# Bottom: Demodulated Signal
ax3 = plt.subplot(3, 1, 3)
ax3.xaxis.set_major_locator(MultipleLocator(0.02))
ax3.xaxis.set_minor_locator(AutoMinorLocator(5))
# Skipping the first few samples to avoid the differentiation spike seen in your image
plt.plot(t[100:], demodulated_signal[100:], label='Demodulated', color='green')
plt.title('Time Domain: Demodulated Signal', fontsize=9, fontweight='bold')
plt.xlabel('Time [s]', fontsize=8); plt.ylabel('Amplitude', fontsize=8)
plt.xlim(0, 0.01); plt.grid(True, which='major', alpha=0.5); plt.legend(fontsize=7)

# --- FREQUENCY DOMAIN (FFT) PLOTS ---
plt.figure(figsize=(10, 10))

def format_spectrum_panel(ax, title, x_limit_min, x_limit_max):
    """Optimized helper to prevent tick-heavy rendering."""
    ax.grid(True, which='major', color='#D3D3D3', linestyle='-', linewidth=0.7)
    ax.set_title(title, fontsize=10, fontweight='bold', loc='left', pad=10)
    ax.set_xlabel('Frequency [Hz]', fontsize=9); ax.set_ylabel('Magnitude', fontsize=9)
    ax.set_xlim(x_limit_min, x_limit_max)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# 1. Baseband Spectrum
ax_f1 = plt.subplot(3, 1, 1)
plt.plot(freq[mask_bb], spec_base[mask_bb], color='#004488', linewidth=1.2)
format_spectrum_panel(ax_f1, 'A. Input Message Spectrum (Baseband)', 0, view_limit_base)

# 2. Modulated NBFM Spectrum (New Plot)
ax_f2 = plt.subplot(3, 1, 2)
plt.plot(freq[mask_rf], spec_nbfm[mask_rf], color='#CC3311', linewidth=1.2)
format_spectrum_panel(ax_f2, 'B. Modulated RF Spectrum (NBFM at Carrier)', CARRIER_FREQUENCY - carrier_window, CARRIER_FREQUENCY + carrier_window)

# 3. Demodulated Spectrum
ax_f3 = plt.subplot(3, 1, 3)
plt.plot(freq[mask_bb], spec_demod[mask_bb], color='#007722', linewidth=1.2)
format_spectrum_panel(ax_f3, 'C. Recovered Signal Spectrum', 0, view_limit_base)

plt.tight_layout(pad=3.0)
plt.show()

#A plot for the IF - Filter output, timedomain sideby side the frequency domain
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.plot(t, fm)
plt.title("The image rejection filter output")
plt.xlabel("Time (s)")
plt.xlim(0, 0.02)
plt.ylabel("Amplitude")
plt.grid(True, alpha=0.5)

plt.subplot(1, 2, 2)
freq = np.fft.rfftfreq(len(t), d=(t[1]-t[0]))
spec = np.abs(np.fft.rfft(fm))       
plt.plot(freq, spec)
plt.title("Frequency Domain")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.grid(True, alpha=0.5)

plt.tight_layout()
plt.show() 