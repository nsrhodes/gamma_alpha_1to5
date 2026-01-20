# -*- coding: utf-8 -*-
"""
Created on Tue Jan 28 12:10:05 2025

@author: Natalie Rhodes
"""

import mne
import numpy as np
from scipy.io import loadmat
import matplotlib as mpl
from matplotlib import pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import scipy.stats as stats
import seaborn as sns

# Read masterlist
masterlist = pd.read_excel('/d/mjt/9/projects/OPM-Analysis/OPM_gamma/demographics/opm_gamma_masterlist_20250415.xlsx',sheet_name=0)
masterlist = masterlist.loc[masterlist['including'] != 0].reset_index(drop=True)

# Define parameters
n_subjects = np.size(masterlist,axis=0) 
 
sfreq = 1200  
freqs = np.arange(4, 80, 1.0)  # Frequency range from 30 to 100 Hz  
n_cycles = freqs / 2  # Different number of cycles per frequency  

baseline = (-0.5, 0)
time_window = (0.3, 1)  # Analysis time range

# Set font to Arial
mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['axes.labelsize'] = 10  # Larger font size for axes labels
mpl.rcParams['xtick.labelsize'] = 10  # Larger font size for x-axis ticks
mpl.rcParams['ytick.labelsize'] = 10 # Larger font size for y-axis ticks
# Define color palette (MATLAB's cols 1-5: blue, red, yellow, purple, green)
matlab_colors = [
    '#0072BD',  # Blue
    '#D95319',  # Red
    '#EDB120',  # Yellow
    '#7E2F8E',  # Purple
    '#77AC30',  # Green
]


# Store peak gamma frequencies
epochs_list = []
tfr_list = []  # Store TFRs for averaging later 
num_trials = []
tfr_data_list = [] # Store TFR raw data for second-level stats

# Loop over subjects  
for ss in range(n_subjects):  
    
    sub = masterlist['subject'][ss]
    sess = masterlist['session'][ss]
    run = masterlist['run'][ss]
    # Load data  
    file_path = f"/d/mjt/9/projects/OPM-Analysis/OPM_gamma/data/derivatives/gamma-analysis_20250415_v7.0.0/sub-{sub}/ses-00{sess}/opm/sub-{sub}_ses-00{sess}_run-00{run}_ts_match.mat"  
    data = loadmat(file_path)  
    ts_data = data['ts']  

    # Reshape data  
    ts_data = np.transpose(ts_data, (2, 0,1))  # (epochs,1,time)
    num_trials.append(np.size(ts_data,0))
    # Create MNE info and epochs  
    n_channels = ts_data.shape[1]  # Get correct number of channels  
    info = mne.create_info(n_channels, sfreq=sfreq)  
    epochs = mne.EpochsArray(ts_data, info, tmin=-1)  
    epochs_list.append(epochs)
    # Compute Time-Frequency Representation (TFR)- UNAVERAGED
    power = mne.time_frequency.tfr_multitaper(
        epochs, picks="all", freqs=freqs, n_cycles=n_cycles, return_itc=False, average=False
    )
    
    # Get TFR data shape: (n_channels, n_freqs, n_times, n_epochs)
    tfr_data = power.data
    tfr_data = np.squeeze(tfr_data)
    
    # === Convert TFR data to percent change relative to baseline ===
    baseline_idx = np.where((power.times >= baseline[0]) & (power.times <= baseline[1]))[0]  # Get baseline indices
    baseline_power = np.mean(tfr_data[:, :, baseline_idx], axis=2, keepdims=True)  # Mean across baseline window
    mean_baseline = np.mean(np.squeeze(baseline_power),axis=0)
    tfr_data = ((np.mean(tfr_data,axis=0) - mean_baseline[:,np.newaxis]) / mean_baseline[:,np.newaxis]) * 100  # Compute percent change or use log: np.log(np.mean(tfr_data,axis=0) / mean_baseline[:,np.newaxis])#
    tfr_data_list.append(tfr_data)
    
    del tfr_data


#%% plot average TFRs

%matplotlib qt

def plot_avg_tfr(masterlist, tfr_data_list, power, age_bin=1, vmin=None, vmax=None):
    if not isinstance(age_bin, (list, tuple, np.ndarray)):
        age_bin = [age_bin]

    # Get indices of age bin
    indices = masterlist.index[masterlist['age_bin'].isin(age_bin)].to_list()

    selected_data = np.array([tfr_data_list[i] for i in indices])
    avg_tfr = np.mean(selected_data, axis=0)

    # Get times and frequencies
    times = power.times
    freqs = power.freqs
    
    

    # Time indices during stimulus
    stim_mask = (times >= 0.3) & (times <= 1.0)
    vmax = np.max(abs(avg_tfr[:,stim_mask]))
    vmin = -vmax
    # Average power in stimulus window
    stim_power = avg_tfr[:, stim_mask]
    stim_power_mean = stim_power.mean(axis=1)

    # Peak frequency and amplitude
    peak_freq_idx = np.argmax(stim_power_mean)
    peak_freq = freqs[peak_freq_idx]
    peak_amp = stim_power_mean[peak_freq_idx]

    # Plot
    fig, ax = plt.subplots(figsize=(3, 4))
    im = ax.imshow(avg_tfr, aspect='auto', origin='lower', cmap='RdBu_r',
                   extent=[times[0], times[-1], freqs[0], freqs[-1]], vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, orientation='horizontal', pad=0.2)
    cbar.set_label('% Change')

    ax.set_xlabel('Time (s)')
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel('Frequency (Hz)')
    ax.set_title(f'Avg TFR for {age_bin} year olds\nPeak: {peak_freq:.1f} Hz, Amp: {peak_amp:.2f}')

    # Missing band (55–65 Hz)
    ax.axhspan(55, 65, color='gray', alpha=0.3, hatch='///', linewidth=0)
    ax.plot([-0.75, -0.7], [60, 60], color='gray', linestyle='-', linewidth=1.5)
  

    plt.tight_layout()
    plt.show()
    
plot_avg_tfr(masterlist, tfr_data_list,power,age_bin=[1])   #vmin=-35, vmax=35

#%%

def plot_avg_envelope(masterlist, tfr_data_list, power,color_list=None, age_bins=None):
    if age_bins is None:
        age_bins = masterlist['age_bin'].unique()  # Use all available age bins
    
    times = power.times  # Time in seconds
    freqs = power.freqs  # Frequency values

    # Find indices for 7-13 Hz range
    freq_idx = np.where((freqs >= 25) & (freqs <= 55))[0]
    
    plt.figure(figsize=(4, 4))
    for i,age_bin in enumerate(age_bins):
        # Get subject indices in this age bin
        indices = masterlist.index[masterlist['age_bin'] == age_bin].tolist()
        if not indices:
            continue

        # Extract and average over 7-13 Hz
        selected_data = np.array([tfr_data_list[i] for i in indices])  # (N_subjects, 60, 3600)
        avg_envelope = np.mean(selected_data[:, freq_idx, :], axis=1)  # (N_subjects, 3600)
        
        # Compute mean and std across subjects
        mean_env = np.mean(avg_envelope, axis=0)  # (3600,)
        sem_env = np.std(avg_envelope, axis=0)/np.sqrt(len(indices))  # (3600,)

        # Plot with shaded error bars
        plt.plot(times, mean_env, label=f'{age_bin}-year-olds',color=color_list[i])
        plt.fill_between(times, mean_env - sem_env, mean_env + sem_env, color = color_list[i],alpha=0.3)

    plt.xlabel('Time (s)')
    plt.ylabel('Low gamma power change (%)')
    
    plt.legend(fontsize='small',markerscale=0.5)
    plt.xlim([-0.5, 1.5])
    #plt.ylim([-10,30])
    plt.show()
    plt.tight_layout()
    
plot_avg_envelope(masterlist, tfr_data_list, power, matlab_colors, age_bins=[1,2,3,4,5]) 

#%% Calculate all envelopes and average in the window of interest

# Define frequency bands
low_gamma_band = (25, 55)
high_gamma_band = (65, 80)

# Define time window of interest (in seconds)
time_window = (0.3, 1.0)

# Find frequency and time indices
low_gamma_idx = np.where((power.freqs >= low_gamma_band[0]) & (power.freqs <= low_gamma_band[1]))[0]
high_gamma_idx = np.where((power.freqs >= high_gamma_band[0]) & (power.freqs <= high_gamma_band[1]))[0]
time_idx = np.where((power.times >= time_window[0]) & (power.times <= time_window[1]))[0]

# Initialize storage dictionaries
low_gamma_avg = {}   # key: participant index, value: scalar mean in time window
high_gamma_avg = {}

# Loop over all participants
for idx, tfr in enumerate(tfr_data_list):
    low_gamma_env = np.mean(tfr[low_gamma_idx, :], axis=0)   # Envelope across time
    high_gamma_env = np.mean(tfr[high_gamma_idx, :], axis=0)

    # Average within time window
    low_gamma_mean = np.mean(low_gamma_env[time_idx])
    high_gamma_mean = np.mean(high_gamma_env[time_idx])

    # Store values
    low_gamma_avg[idx] = low_gamma_mean
    high_gamma_avg[idx] = high_gamma_mean
    
#%% Mixed effect model on low gamma/high gamma envelopes

 
age = masterlist['age']
subID = masterlist['subject']
sex = masterlist["sex"]=="F"

# Make data frame
data = []
for i in range(n_subjects):
    data.append([subID[i],age[i],low_gamma_avg[i],high_gamma_avg[i],num_trials[i],sex[i]])
        
df = pd.DataFrame(data, columns=["subID","Age","Low_gamma","High_gamma","num_trials","Sex"])
# Rank-transform amplitude values within each frequency bin
df["Ranked_low_gamma"] = df["Low_gamma"].rank()
df["Ranked_high_gamma"] = df["High_gamma"].rank()
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

# Fit linear mixed model for age with all participants
results = {}
z_values = []
p_values = []
coefs = []

model_low = smf.mixedlm("Low_gamma ~ Age + Sex",df,groups=df["subID"])
result_low = model_low.fit()

df["Pred_low"] = result_low.predict(df)

z_values.append(result_low.tvalues["Age"])
p_values.append(result_low.pvalues["Age"])
coefs.append(result_low.params["Age"])

model_high = smf.mixedlm("High_gamma ~ Age + Sex",df,groups=df["subID"])
result_high = model_high.fit()
z_values.append(result_high.tvalues["Age"])
p_values.append(result_high.pvalues["Age"])
coefs.append(result_high.params["Age"])

df["Pred_high"] = result_high.predict(df)


#%% Plots

# Set the style and color palette
sns.set(style="white")
palette = sns.color_palette("Set2")

# --- Plot 1: Age vs Low Gamma ---
fig1, ax1 = plt.subplots(figsize=(3, 3))  # Square figure
# Plot lines between repeated measures
for _, subj_data in df.groupby("subID"):
    subj_data_sorted = subj_data.sort_values("Age")
    ax1.plot(subj_data_sorted["Age"], subj_data_sorted["Low_gamma"],
             color=palette[0], alpha = 0.4, linewidth = 1)

sns.scatterplot(data=df, x="Age", y="Low_gamma", ax=ax1, alpha=1.0, s=20, color=palette[0])
sns.lineplot(data=df.sort_values("Age"), x="Age", y="Pred_low", ax=ax1, color=palette[0])
ax1.set_title("Low Gamma vs Age")
ax1.set_xlabel("Age (years)")
ax1.set_ylabel("Low Gamma (%)")
ax1.set_ylim(-17,50)
plt.tight_layout()
plt.show()

# --- Plot 2: Age vs High Gamma ---
fig2, ax2 = plt.subplots(figsize=(3, 3))  # Square figure
# Plot lines between repeated measures
for _, subj_data in df.groupby("subID"):
    subj_data_sorted = subj_data.sort_values("Age")
    ax2.plot(subj_data_sorted["Age"], subj_data_sorted["High_gamma"],
             color=palette[1], alpha = 0.4, linewidth = 1)

sns.scatterplot(data=df, x="Age", y="High_gamma", ax=ax2, alpha=1.0, s=20, color=palette[1])
sns.lineplot(data=df.sort_values("Age"), x="Age", y="Pred_high", ax=ax2, color=palette[1])
ax2.set_title("High Gamma vs Age")
ax2.set_xlabel("Age (years)")
ax2.set_ylabel("High Gamma (%)")
ax2.set_ylim(-17,50)
plt.tight_layout()
plt.show()


