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

# Read masterlist
masterlist = pd.read_excel('/d/mjt/9/projects/OPM-Analysis/OPM_gamma/demographics/opm_gamma_masterlist_20250415.xlsx',sheet_name=0)
masterlist = masterlist.loc[masterlist['including'] != 0].reset_index(drop=True)

# Define parameters
n_subjects = np.size(masterlist,axis=0) 
 
sfreq = 1200  
freqs = np.arange(4, 80, 1.0)  # Frequency range from 30 to 100 Hz  
n_cycles = freqs / 2  # Different number of cycles per frequency  
alpha = 0.05 # significance threshold 
baseline = (-0.5, 0)
time_window = (0, 0.3)  # Analysis time range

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
tfr_data = [] 
num_trials = []
tfr_data_list = [] # Store TFR raw data for second-level stats
# Loop over subjects  
for ss in range(n_subjects):  
    
    sub = masterlist['subject'][ss]
    sess = masterlist['session'][ss]
    run = masterlist['run'][ss]
    # Load data  
    file_path = f"/d/mjt/9/projects/OPM-Analysis/OPM_gamma/data/derivatives/gamma-analysis_20250415_evoked_v7.0.0/sub-{sub}/ses-00{sess}/opm/sub-{sub}_ses-00{sess}_run-00{run}_ts_evoked.mat"  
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
    
age_groups = masterlist['age_bin'].value_counts().sort_index()

#%% Select one session per participant
# Add trial counts to masterlist temporarily
masterlist_selection = masterlist.copy()
masterlist_selection["n_trials"] = num_trials

# ------------------------------------------------------------
# 1. Initially select the session with the most trials
# ------------------------------------------------------------

selected_idx = (
    masterlist_selection
    .groupby("subject")["n_trials"]
    .idxmax()
)

selected_idx = selected_idx.sort_values()

print(f"Total sessions: {len(masterlist_selection)}")
print(f"Participants: {len(selected_idx)}")

# ------------------------------------------------------------
# 2. Create dataframe containing selected sessions
# ------------------------------------------------------------

selected = masterlist_selection.loc[selected_idx].copy()

# Reset index so it corresponds to positions in the analysis arrays
selected = selected.reset_index()

# Original indices are retained here
original_indices = selected["index"].values
# ------------------------------------------------------------
# 3. Test age vs number of trials
# ------------------------------------------------------------

trial_model = smf.ols(
    "n_trials ~ age",
    data=selected
).fit()

print("\nInitial age-trial relationship:")
print(trial_model.summary())

print(
    f"Age coefficient = {trial_model.params['age']:.3f}, "
    f"p = {trial_model.pvalues['age']:.4f}"
)

plt.scatter(selected["age"], selected["n_trials"]); plt.xlabel("Age (years)"); plt.ylabel("Number of trials")


#%% Plot evoked response with flipping

# helper for polarity alignment
def align_polarity(evoked, tmin=0.08, tmax=0.12):
    """
    Flip polarity of evoked if the peak in [tmin, tmax] is negative.
    """
    idx = evoked.time_as_index([tmin, tmax])
    seg = evoked.data.mean(axis=0)[idx[0]:idx[1]]
    peak_val = seg[np.argmax(np.abs(seg))]
    if peak_val < 0:
        evoked = evoked.copy()
        evoked.data *= -1
    return evoked

fig1,ax1 = plt.subplots(figsize=(8,5))
fig2,ax2 = plt.subplots(figsize=(8,5))
latencies = []
amplitudes = []
evoked_list_all = []
for j, b in enumerate(range(1, 6)):  # 1,2,3,4,5 year olds
    evoked_list = []
    for i in masterlist.index[masterlist["age"].between(b, b+1)]:
        evoked = epochs_list[i].copy().average(picks='all')#.filter(4, 20, fir_design='firwin', picks='all')
        evoked = evoked.apply_baseline(baseline)
        evoked = align_polarity(evoked, tmin=0.08, tmax=0.12)

        # mean time course across sensors
        ts = evoked.data.mean(axis=0)

        # baseline mean/std for z-score
        b_idx = evoked.time_as_index(baseline)
        baseline_data = ts[b_idx[0]:b_idx[1]]
        mu = baseline_data.mean()
        sigma = baseline_data.std(ddof=1)

        # z-scored response
        z_ts = (ts - mu) / sigma
        evoked_list.append(z_ts)
        evoked_list_all.append(z_ts)
        # find negative peak latency in a post-stimulus window
        tmin, tmax = 0.08, 0.15  # adjust to your expected response window
        idx = evoked.time_as_index([tmin, tmax])
        seg = z_ts[idx[0]:idx[1]]
        seg_times = evoked.times[idx[0]:idx[1]]

        pos_peak_idx = np.argmax(seg)  # most positive value
        amplitudes.append(seg[pos_peak_idx])
        pos_peak_latency = seg_times[pos_peak_idx]

        latencies.append(pos_peak_latency)
        
        ax2.plot(evoked.times, z_ts, color='gray', alpha=0.4,linewidth=0.8)

    if len(evoked_list) == 0:
        continue  # skip empty bins

    # stack subjects x time
    data = np.stack(evoked_list)
    mean_response = data.mean(axis=0)
    sem_response = data.std(axis=0, ddof=1) / np.sqrt(data.shape[0])
    times = evoked.times

    # plot with shaded error bar
    ax1.plot(times, mean_response, color=matlab_colors[j], label=f"{b}-year-olds (n = {age_groups[b]})")
    ax1.fill_between(times, mean_response - sem_response, mean_response + sem_response,
                     color = matlab_colors[j], alpha=0.2)
    
data = np.stack(evoked_list_all)
ax2.plot(times, data.mean(axis=0), color='black', label=f"{b}-year-olds (n = {age_groups[b]})")


ax1.axvspan(0,1,color="gray",alpha=0.1,label="Stimulus")
ax1.grid(False)
ax1.set_xlim(-1, 1.5)
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Z-score")
#plt.title("Evoked Responses by Age Bin (1–5 yrs, polarity aligned, z-scored)")
#plt.legend()
#plt.box(None)
# Hide the right and top spines
ax1.spines[['right', 'top']].set_visible(False)
fig1.tight_layout()

ax2.axvspan(0,1,color="gray",alpha=0.1,label="Stimulus")
ax2.grid(False)
ax2.set_xlim(-1, 1.5)
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Z-score")
#plt.title("Evoked Responses by Age Bin (1–5 yrs, polarity aligned, z-scored)")
#plt.legend()
#plt.box(None)
# Hide the right and top spines
ax2.spines[['right', 'top']].set_visible(False)
fig2.tight_layout()

plt.show()



#%% Mixed effect model on amplitude or latency
# change in line 248 to test amplitude or latency

 
age = masterlist['age']
subID = masterlist['subject']
# Make data frame
data = []
for i in range(n_subjects):
    data.append([subID[i],age[i],num_trials[i],latencies[i]])
        
df = pd.DataFrame(data, columns=["subID","Age","num_trials","evoked"])
# Rank-transform amplitude values within each frequency bin
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

# Fit linear mixed model for age with all participants
results = {}
z_values = []
p_values = []
coefs = []
model_evoked = smf.ols("evoked ~ Age",data=df)
result_evoked = model_evoked.fit()

df["Pred_evoked"] = result_evoked.predict(df)

z_values.append(result_evoked.tvalues["Age"])
p_values.append(result_evoked.pvalues["Age"])
coefs.append(result_evoked.params["Age"])