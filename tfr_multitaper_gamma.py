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
import statsmodels.api as sm
import scipy.stats as stats
from scipy.stats import chi2
from scipy.spatial.distance import mahalanobis
import seaborn as sns

# Read masterlist
masterlist = pd.read_csv('/d/mjt/9/projects/OPM-Analysis/OPM_gamma/demographics/opm_gamma_masterlist_20250415.csv')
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

#
results = []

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
    
    # Get TFR data
    tfr_data = power.data
    tfr_data = np.squeeze(tfr_data) # now shape [epochs, freqs, time]
    
    gamma_mask = (power.freqs >= 65) & (power.freqs <= 80)
    baseline_mask = (power.times >= -0.5) & (power.times <= 0)
    active_mask = (power.times >= 0.3) & (power.times <= 1.0)

    bline = tfr_data[:, :, baseline_mask].mean(axis=2, keepdims=True)
    percent_change = (tfr_data - bline) / bline * 100

    gamma_response = (
        percent_change[:, gamma_mask][:, :, active_mask]
        .mean(axis=(1,2))
        )

    t, p = stats.ttest_1samp(gamma_response, 0)

    results.append({
        "subject": sub,
        "n_trials": len(gamma_response),
        "mean_gamma": gamma_response.mean(),
        "t": t,
        "p": p
        })
    
    # === Convert TFR data to percent change relative to baseline ===
    baseline_idx = np.where((power.times >= baseline[0]) & (power.times <= baseline[1]))[0]  # Get baseline indices
    baseline_power = np.mean(tfr_data[:, :, baseline_idx], axis=2, keepdims=True)  # Mean across baseline window
    mean_baseline = np.mean(np.squeeze(baseline_power),axis=0)
    tfr_data = ((np.mean(tfr_data,axis=0) - mean_baseline[:,np.newaxis]) / mean_baseline[:,np.newaxis]) * 100  # Compute percent change or use log: np.log(np.mean(tfr_data,axis=0) / mean_baseline[:,np.newaxis])#
    tfr_data_list.append(tfr_data)
    
    del tfr_data

results = pd.DataFrame(results)
print((results["p"] >0.05).sum())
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
hm = masterlist["HM"]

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
#Covarying for sex
#model_low = smf.mixedlm("Low_gamma ~ Age + Sex",df,groups=df["subID"])
model_low = smf.mixedlm("Low_gamma ~ Age",df,groups=df["subID"])
result_low = model_low.fit()

df["Pred_low"] = result_low.predict(df)

z_values.append(result_low.tvalues["Age"])
p_values.append(result_low.pvalues["Age"])
coefs.append(result_low.params["Age"])

#model_high = smf.mixedlm("High_gamma ~ Age + Sex",df,groups=df["subID"])
model_high = smf.mixedlm("High_gamma ~ Age",df,groups=df["subID"])
result_high = model_high.fit()
z_values.append(result_high.tvalues["Age"])
p_values.append(result_high.pvalues["Age"])
coefs.append(result_high.params["Age"])

df["Pred_high"] = result_high.predict(df)


#%% Plots

def mixedlm_ci(result, x, alpha=0.05):
    """
    Calculate fitted values and 95% CI for the fixed-effects regression
    line from a statsmodels MixedLM result.
    """
    x = np.asarray(x)
    
    # Fixed effects: intercept and Age
    beta = result.fe_params.values
    cov_beta = result.cov_params().loc[result.fe_params.index, result.fe_params.index].values
    
    # Design matrix
    X = np.column_stack([np.ones(len(x)), x])
    
    # Predicted mean
    y_pred = X @ beta
    
    # Standard error of predicted mean
    se = np.sqrt(np.diag(X @ cov_beta @ X.T))
    
    # 95% CI
    z = stats.norm.ppf(1 - alpha / 2)
    lower = y_pred - z * se
    upper = y_pred + z * se
    
    return y_pred, lower, upper

# Age values over which to plot the regression
age_grid = np.linspace(df["Age"].min(), df["Age"].max(), 200)
pred_low, ci_low_lower, ci_low_upper = mixedlm_ci(
    result_low, age_grid
)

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
#sns.lineplot(data=df.sort_values("Age"), x="Age", y="Pred_low", ax=ax1, color=palette[0])
# Regression line + 95% CI
ax1.plot(age_grid, pred_low, color=palette[0], linewidth=2)
ax1.fill_between(age_grid,ci_low_lower,ci_low_upper,color=palette[0],alpha=0.2,linewidth=0)
ax1.set_title("Low Gamma vs Age")
ax1.set_xlabel("Age (years)")
ax1.set_ylabel("Low Gamma (%)")
ax1.set_ylim(-17,50)
plt.tight_layout()
plt.show()

# --- Plot 2: Age vs High Gamma ---

pred_high, ci_high_lower, ci_high_upper = mixedlm_ci(
    result_high, age_grid
)
fig2, ax2 = plt.subplots(figsize=(3, 3))  # Square figure
# Plot lines between repeated measures
for _, subj_data in df.groupby("subID"):
    subj_data_sorted = subj_data.sort_values("Age")
    ax2.plot(subj_data_sorted["Age"], subj_data_sorted["High_gamma"],
             color=palette[1], alpha = 0.4, linewidth = 1)

sns.scatterplot(data=df, x="Age", y="High_gamma", ax=ax2, alpha=1.0, s=20, color=palette[1])
#sns.lineplot(data=df.sort_values("Age"), x="Age", y="Pred_high", ax=ax2, color=palette[1])
ax2.plot(age_grid, pred_high, color=palette[1], linewidth=2)
ax2.fill_between(age_grid,ci_high_lower,ci_high_upper,color=palette[1],alpha=0.2,linewidth=0)
ax2.set_title("High Gamma vs Age")
ax2.set_xlabel("Age (years)")
ax2.set_ylabel("High Gamma (%)")
ax2.set_ylim(-17,50)
plt.tight_layout()
plt.show()

#%% Peak frequency with age

# Get frequency axis
freqs = power.freqs  # assuming shape [n_freqs]
freqs_idx= np.concatenate((low_gamma_idx,high_gamma_idx))
gamma_peak_freqs = []

for inst in tfr_data_list:
    # inst shape assumed: [n_freqs, n_times]
    mean_power_spectrum = np.mean(inst[np.ix_(freqs_idx, time_idx)], axis=1)  # average across time
    peak_idx = np.argmax(mean_power_spectrum)
    peak_freq = freqs[freqs_idx[peak_idx]]
    gamma_peak_freqs.append(peak_freq)

# Create a dataframe for modeling
df_gamma_peak = pd.DataFrame({
    "subID": masterlist["subject"],
    "Age": masterlist["age"],
    "Peak_Frequency": gamma_peak_freqs,
})

model_gamma_peak = smf.mixedlm("Peak_Frequency ~ Age", df_gamma_peak, groups=df_gamma_peak["subID"])
result_gamma_peak = model_gamma_peak.fit()
df_gamma_peak["Pred_gammafreq"] = result_gamma_peak.predict(df_gamma_peak)
pred_peak, ci_peak_lower, ci_peak_upper = mixedlm_ci(
    result_gamma_peak, age_grid
)

# --- Plot 3: Age vs Peak Gamma Frequency ---
fig3, ax3 = plt.subplots(figsize=(3, 3))  # Square figure
# Plot lines between repeated measures
for _, subj_data in df_gamma_peak.groupby("subID"):
    subj_data_sorted = subj_data.sort_values("Age")
    ax3.plot(subj_data_sorted["Age"], subj_data_sorted["Peak_Frequency"],
             color=palette[4], alpha = 0.4, linewidth = 1)

sns.scatterplot(data=df_gamma_peak, x="Age", y="Peak_Frequency", ax=ax3, alpha=1.0, s=20, color=palette[4])
#sns.lineplot(data=df_gamma_peak.sort_values("Age"), x="Age", y="Pred_gammafreq", ax=ax3, color=palette[4])
ax3.plot(age_grid, pred_peak, color=palette[4], linewidth=2)
ax3.fill_between(age_grid,ci_peak_lower,ci_peak_upper,color=palette[4],alpha=0.2,linewidth=0)
ax3.set_title("Peak gamma frequency vs Age")
ax3.set_xlabel("Age (years)")
ax3.set_ylabel("Peak Gamma Frequency (Hz)")
ax3.set_ylim(20,85)
plt.tight_layout()
plt.show()

#%% NO. scans per subject and age distribution histogram

# Number of scans for each subject
scans_per_subject = df.groupby("subID").size()

# Number of subjects with 1 scan, 2 scans, 3 scans, etc.
scan_distribution = scans_per_subject.value_counts().sort_index()

print(scan_distribution)

ages = df["Age"].dropna()

plt.figure(figsize=(8, 5))

plt.hist(
    ages,
    bins=np.arange(np.floor(ages.min()), np.ceil(ages.max()) + 0.5, 0.5),
    edgecolor="black",
    linewidth=0.7,
    alpha=0.8
)

# Mean age
plt.axvline(
    ages.mean(),
    linestyle="--",
    linewidth=2,
    label=f"Mean = {ages.mean():.2f} years"
)

# Remove top and right sides of plot box
ax = plt.gca()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.xlabel("Age (years)", fontsize=12)
plt.ylabel("Number of sessions", fontsize=12)
#plt.title("Age distribution across all sessions", fontsize=14)

plt.legend(frameon=False)
plt.tight_layout()
plt.show()


#%% Test for outliers

def mahalanobis_outliers(df, variables, alpha=0.001):
    
    df_out = df.copy()
    X = df_out[variables].dropna()

    # Mean and covariance matrix
    mean = X.mean().values
    cov = np.cov(X.values, rowvar=False)

    # Inverse covariance matrix
    cov_inv = np.linalg.inv(cov)

    # Mahalanobis distance
    distances = []

    for x in X.values:
        diff = x - mean
        distance = np.sqrt(diff @ cov_inv @ diff.T)
        distances.append(distance)

    df_out.loc[X.index, "Mahalanobis"] = distances

    # Chi-square threshold
    cutoff = np.sqrt(chi2.ppf(1 - alpha, df=len(variables)))

    df_out.loc[X.index, "Mahalanobis_outlier"] = (
        df_out.loc[X.index, "Mahalanobis"] > cutoff
    )

    return df_out, cutoff

# Low gamma
df_low_outliers, cutoff_low = mahalanobis_outliers(
    df,
    ["Age", "Low_gamma"],
    alpha=0.001
)

# High gamma
df_high_outliers, cutoff_high = mahalanobis_outliers(
    df,
    ["Age", "High_gamma"],
    alpha=0.001
)

print("Low gamma cutoff:", cutoff_low)
print("High gamma cutoff:", cutoff_high)

print("\nLow gamma potential outliers:")
print(
    df_low_outliers.loc[
        df_low_outliers["Mahalanobis_outlier"],
        ["subID", "Age", "Low_gamma", "Mahalanobis"]
    ]
)

print("\nHigh gamma potential outliers:")
print(
    df_high_outliers.loc[
        df_high_outliers["Mahalanobis_outlier"],
        ["subID", "Age", "High_gamma", "Mahalanobis"]
    ]
)