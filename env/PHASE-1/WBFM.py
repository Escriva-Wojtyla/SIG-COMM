import numpy as np
import matplotlib.pyplot as plt
from Baseband import MultitonedSignal
from matplotlib.ticker import MultipleLocator

# Constants
TARGET_CARRIER_FREQ = 10000  # Final WBFM Carrier
SAMPLING_FREQUENCY = 200000 

# Armstrong Specifics
NBFM_CARRIER = 1000          # Initial low-frequency carrier
MULTIPLIER_N = 10            # Factor to scale NBFM to WBFM (1000Hz * 10 = 10kHz)
INITIAL_MOD_INDEX = 2.5      # Small index for NBFM stage

def armstrong_wbfm_modulate(baseband_signal, fs=SAMPLING_FREQUENCY):
    t = np.arange(len(baseband_signal)) / fs
    
    # 1. Integration of baseband
    integral_of_baseband = np.cumsum(baseband_signal) / fs
    
    # 2. Narrowband FM (NBFM) Generation
    # Approximation: carrier - beta * shifted_carrier * integral
    carrier_comp = np.cos(2 * np.pi * NBFM_CARRIER * t)
    sideband_comp = np.sin(2 * np.pi * NBFM_CARRIER * t) * (2 * np.pi * INITIAL_MOD_INDEX * integral_of_baseband)
    nbfm_signal = carrier_comp - sideband_comp
    
    # 3. Frequency Multiplication (Armstrong Stage)
    # This scales the PHASE argument by N, increasing both freq and mod_index
    # s_wbfm(t) = cos(N * [wc_low * t + beta_low * integral])
    wbfm_signal = np.cos(MULTIPLIER_N * (2 * np.pi * NBFM_CARRIER * t + 2 * np.pi * INITIAL_MOD_INDEX * integral_of_baseband))
    
    return t, wbfm_signal, nbfm_signal

if __name__ == "__main__":
    # Generate Baseband
    t, baseband_signal = MultitonedSignal.generate_multitoned_signal()
    # Use a simple test tone for clearer visualization
    test_tone = 2 * np.cos(2 * np.pi * 10 * t)
    
    # Modulate
    t, wbfm_signal, nbfm_signal = armstrong_wbfm_modulate(test_tone)

    # Spectrum analysis
    spec_base = np.abs(np.fft.fft(test_tone)) / len(test_tone)
    spec_nbfm = np.abs(np.fft.fft(nbfm_signal)) / len(nbfm_signal)
    spec_wbfm = np.abs(np.fft.fft(wbfm_signal)) / len(wbfm_signal)
    freq = np.fft.fftfreq(len(wbfm_signal), d=1/SAMPLING_FREQUENCY)

    plt.figure(figsize=(12, 10))

    # Top: Baseband
    plt.subplot(3, 1, 1)
    plt.plot(t, test_tone, label='Baseband (Test Tone)')
    plt.title('Baseband Signal')
    plt.xlim(0, 0.2)
    plt.grid(True)
    plt.legend()

    # Middle: WBFM Time Domain
    plt.subplot(3, 1, 2)
    plt.plot(t, wbfm_signal, color='orange', label='Armstrong WBFM')
    plt.title(f'Time Domain: WBFM (After {MULTIPLIER_N}x Multiplication)')
    plt.xlim(0, 0.02)
    plt.grid(True)
    plt.legend()

    # Bottom: Spectrum Comparison
    ax = plt.subplot(3, 1, 3)
    mask = freq >= 0
    plt.plot(freq[mask], spec_nbfm[mask], label='Initial NBFM (1kHz)', color='green', alpha=0.7)
    plt.plot(freq[mask], spec_wbfm[mask], label='Final WBFM (10kHz)', color='red')
    
    plt.title('Spectrum: NBFM Stage vs Final Armstrong WBFM')
    plt.xlabel('Frequency [Hz]')
    plt.xlim(0, TARGET_CARRIER_FREQ + 2000)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()
