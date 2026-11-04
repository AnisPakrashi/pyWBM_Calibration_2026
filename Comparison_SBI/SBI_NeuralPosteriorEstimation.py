import os
import json
import joblib
import time
import random
import tensorflow as tf
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.utils import check_random_state
import matplotlib.pyplot as plt
import seaborn as sns
from keras.layers import Input, Conv3D, MaxPooling3D, Conv3DTranspose, UpSampling3D, Cropping3D
from keras.models import Model
from joblib import parallel_backend

import warnings
from sklearn.exceptions import ConvergenceWarning

# Suppress sklearn convergence and runtime warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Set working directory
mydir = "..........."
#/storage/work/avp6357/pyWBM/notebooks/Calibrate/Comparisons
os.chdir(mydir)

# 1. Set a fixed seed for Python's built-in random module
random.seed(123)

# 2. Set a fixed seed for Numpy
np.random.seed(123)

# 3. Set a fixed seed for TensorFlow
tf.random.set_seed(123)


import xarray as xr
import torch
from torch import nn
from sbi.inference import SNPE
from sbi.utils import BoxUniform
from sbi.neural_nets import posterior_nn
import torch.nn.functional as F

import jax

import matplotlib.pyplot as plt

from pywbm.water_balance_jax import *


# Read forcing data from the pyWBM input directory, where all data and forcings are stored, necessary to run simulator (attached as a drive link here)
input_dir = "..........."
#/storage/group/pches/default/users/dcl5300/pyWBM_input_data/

forcing_data = "nldas"
ds_forcing = xr.open_dataset(f"{input_dir}/{forcing_data}_forcing.nc")

ds_lai = xr.open_dataset(f"{input_dir}/LAI_GLDAS_clima_NLDASgrid.nc")

ds_params = xr.open_dataset(f"{input_dir}/pywbm_params.nc")
ds_Kpet = xr.open_dataset(f"{input_dir}/Kpet.nc")

np.random.seed(123)  # fix the seed for reproducibility

n = 200

vec1 = np.random.uniform(100, 400, n)  # lower =100, upper =400
vec2 = np.random.uniform(100, 310, n)  #  lower = 100, upper =310

inputs = {
    'awCap': vec1.tolist(),      # convert to list
    'wiltingpt': vec2.tolist()   # convert to list
}


# Select a bounding box (e.g., over the Midwest/East Coast)
ds_forcing_subset = ds_forcing.sel(lat=slice(38.5, 42.0),lon=slice(-96, -91))

# ds_forcing_subset = ds_forcing

# Stack using xarray's stack method
tas = ds_forcing_subset["tas"].stack(points=["lat", "lon"]).to_numpy().T
prcp = ds_forcing_subset["pr"].stack(points=["lat", "lon"]).to_numpy().T

# Dimension of the simulation
nx = ds_forcing_subset["lon"].size
ny = ds_forcing_subset["lat"].size
nxy = nx * ny
nt = ds_forcing_subset["time"].size

## for phi
ds_forcing_stacked = ds_forcing_subset.stack(points=["lat", "lon"])


## Choose calibrated parameter set for simulation

obs_name = "MOSAIC"

# Loss function used can be RMSE, MSE, KGE, ...
metric = "rmse"

# Grab spatially varying parameters and format for passing to pyWBM
alpha = ds_params.sel(obs_name=obs_name, metric=metric,lat=slice(38.5, 42.0),lon=slice(-96, -91))['alpha'].stack(points=["lat", "lon"]).to_numpy().T
betaHBV = ds_params.sel(obs_name=obs_name, metric=metric,lat=slice(38.5, 42.0),lon=slice(-96, -91))['beta_R'].stack(points=["lat", "lon"]).to_numpy().T

Kpet = ds_Kpet.sel(obs_name=obs_name, metric=metric,lat=slice(38.5, 42.0),lon=slice(-96, -91))['Kpet'].stack(points=["lat", "lon"]).to_numpy().T

lai = ds_lai['LAI'].sel(lat=slice(38.5, 42.0),lon=slice(-96, -91)).stack(points=["lat", "lon"]).to_numpy().T

# Constant parameters
rootDepth = 1.0 
Ts = -1.0
Tm = 1.0

constants = {
    "Ts": np.tile(Ts, nxy),
    "Tm": np.tile(Tm, nxy),
    "rootDepth": np.tile(rootDepth, nxy),
    "phi": ds_forcing_stacked["lat"].to_numpy(),  # note this one is different because there is some spatial variation
}

forcing = {
    "tas": tas,
    "prcp": prcp,
    "Kpet": Kpet,
    "lai": lai,
}


# Make the vmap function
run_water_balance_vmap = jax.jit(jax.vmap(run_water_balance, in_axes=(0, 0, 0), out_axes=0))



import time

start_time = time.time()  # start

# Assuming vec1, vec2, forcing, init, constants, nxy are defined
runs = []  # to store each run's output

for i in range(n):
    # theta_default
    awCap = np.full((nxy,), vec1[i])
    wiltingp = np.full((nxy,), vec2[i])

    # Construct input dicts
    theta = {
        "awCap": awCap,
        "wiltingp": wiltingp,
        "alpha": alpha,
        "betaHBV": betaHBV,
    }
    params = {**theta, **constants}

    # Initial conditions
    init = {
        "Ws_init": wiltingp + awCap/2, # soils are half-full
        "Wi_init": np.tile(0.0, nxy),
        "Sp_init": np.tile(0.0, nxy),
    }

    # 7 year simulation length @ 12.5km resolution over CONUS
    out = run_water_balance_vmap(forcing, init, params)

    # Add outputs to the stacked array and then unstack
    ds_out = xr.Dataset({'soilMoist': xr.full_like(ds_forcing_subset["tas"].stack(points=["lat", "lon"]), 1.)})
    ds_out["soilMoist"] = (("points", "time"), out)
    ds_out = ds_out.unstack("points")

    # Annual average soil moisture
    output = (ds_out[["soilMoist"]].resample({"time":"QE-MAR"}).mean())

    # Store the result of this run
    runs.append(output)


# Combine along new "run" dimension
combined = xr.concat(runs, dim="run")

end_time = time.time()  # end

print(f"Time taken: {end_time - start_time:.2f} seconds")


# PREPARE TRAINING DATA FOR SBI

class SpatialEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Layer 1: (1, 30, 42) -> (32, 14, 20)
        # Using padding=0 here because we manually pad the input in the forward pass
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=2, padding=0)
        
        # Layer 2: (32, 14, 20) -> (16, 7, 10)
        # padding=1 acts identically to Keras padding='same' for these dimensions
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=16, kernel_size=3, stride=2, padding=1)
        
        # Layer 3: (16, 7, 10) -> (8, 4, 5)
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=8, kernel_size=3, stride=2, padding=1)
        
        # Flatten spatial features
        self.flatten = nn.Flatten()
        
    def forward(self, x):
        # Apply SYMMETRIC padding: pads 1 pixel on Left, Right, Top, Bottom
        # Input: (Batch*28, 1, 28, 40) -> Output: (Batch*28, 1, 30, 42)
        x = F.pad(x, pad=(1, 1, 1, 1), mode='reflect')
        
        x = F.leaky_relu(self.conv1(x))
        x = F.leaky_relu(self.conv2(x))
        x = F.leaky_relu(self.conv3(x))
        
        # Output shape: (Batch*28, 160)
        return self.flatten(x)


# 2. Define the Full Architecture Wrapper for sbi
class SpatioTemporalEmbedding(nn.Module):
    def __init__(self, encoder, lstm):
        super().__init__()
        self.encoder = encoder
        self.lstm = lstm

    def forward(self, x):
        batch_size = x.shape[0]
        
        # Step A: Reshape 1D flattened vector back to (Batch, Time, Lat, Lon)
        # From (batch_size, 31360) -> (batch_size, 28, 28, 40)
        x_reshaped = x.view(batch_size, 28, 28, 40) 
        
        # Add channel dimension: (batch_size, 28, 1, 28, 40)
        x_reshaped = x_reshaped.unsqueeze(2)
        
        # Step B: "Fold" batch and time dimensions together
        # Shape: (batch_size * 28, 1, 28, 40)
        x_folded = x_reshaped.view(batch_size * 28, 1, 28, 40)
        
        # Step C: Pass through your Spatial Convolutional Encoder
        # Output shape: (batch_size * 28, 160)
        encoded_spatial = self.encoder(x_folded) 
        
        # Step D: "Unfold" back to a sequence for the LSTM
        # Shape: (batch_size, 28, 160)
        encoded_sequence = encoded_spatial.view(batch_size, 28, -1)
        
        # Step E: Pass the sequence through the LSTM
        lstm_out, (h_n, c_n) = self.lstm(encoded_sequence)
        
        # Extract the hidden state from the FINAL time step (matches return_sequences=False)
        # Shape: (batch_size, 256)
        code_layer = lstm_out[:, -1, :] 
        
        return code_layer


my_conv_encoder = SpatialEncoder()

# Instantiate the LSTM
# input_size=160 exactly matches your 4 * 5 * 8 flattened spatial features
# hidden_size=256 exactly matches your LSTM code layer
my_lstm = nn.LSTM(
    input_size=160,    
    hidden_size=256,   
    batch_first=True   
)


# Extract the 200 parameter pairs used for training
# Shape: (200, 2)
theta_train_np = np.column_stack((vec1, vec2))
theta_train = torch.tensor(theta_train_np, dtype=torch.float32)

# Extract and subset the 4D xarray output tensor to 1500 features
# Shape transitions from (200, 10, 10, 15) -> flattened to (200, 1500)
x_train_np = combined["soilMoist"].to_numpy()

d = np.prod(x_train_np.shape[1:])
x_train = torch.tensor(x_train_np.reshape(n, d), dtype=torch.float32)

print(f"Training parameters shape: {theta_train.shape}")
print(f"Training features shape: {x_train.shape}")


# 1. Calculate scaling statistics from the training data
x_train_mean = x_train.mean(dim=0)
x_train_std = x_train.std(dim=0) + 1e-8 # Add epsilon to prevent division by zero

# 2. Normalize both training simulations and the observation
x_train_norm = (x_train - x_train_mean) / x_train_std


# GENERATE THE OBSERVED DATA (x_obs) FROM A RANDOM PARAMETER SET

np.random.seed(1234)  # fix the seed for reproducibility

awCap_vec = np.random.uniform(100, 400, 5)    
wiltingp_vec = np.random.uniform(100, 310, 5)   

truth_runs = []

for i in range(5):
    
    # theta_default
    awCap_true = np.full((nxy,), awCap_vec[i])
    wiltingp_true = np.full((nxy,), wiltingp_vec[i])

    # Construct input dicts
    theta_true = {
        "awCap": awCap_true,
        "wiltingp": wiltingp_true,
        "alpha": alpha,
        "betaHBV": betaHBV,
    }
    params_true = {**theta_true, **constants}

    # Initial conditions
    init_true = {
        "Ws_init": wiltingp_true + awCap_true/2, # soils are half-full
        "Wi_init": np.tile(0.0, nxy),
        "Sp_init": np.tile(0.0, nxy),
    }

    # 7 year simulation length @ 12.5km resolution over CONUS
    out_true = run_water_balance_vmap(forcing, init_true, params)

    # Add outputs to the stacked array and then unstack
    ds_out_true = xr.Dataset({'soilMoist': xr.full_like(ds_forcing_subset["tas"].stack(points=["lat", "lon"]), 1.)})
    ds_out_true["soilMoist"] = (("points", "time"), out_true)
    ds_out_true = ds_out_true.unstack("points")

    # Annual average soil moisture
    output_true = (ds_out[["soilMoist"]].resample({"time":"QE-MAR"}).mean())

    # Store the result of this run
    truth_runs.append(output_true)


# Combine along new "run" dimension
truth_combined = xr.concat(truth_runs, dim="run")


run=1

# Subset the single simulation: (10 lat, 10 lon, 15 time) -> flattened to 1500 features
# Shape transitions from (10, 10, 15) -> flattened to (1, 1500)
x_obs_np = truth_combined.variables["soilMoist"][run,:,:,:].to_numpy()
x_obs = torch.tensor(x_obs_np.reshape(1, d), dtype=torch.float32)

print(f"Observed data tensor shape: {x_obs.shape}")


x_obs_norm = (x_obs - x_train_mean) / x_train_std

x_obs_norm


x1 = awCap_vec[run]
x2 = wiltingp_vec[run]


# CONFIGURE PRIOR AND RUN SBI (SNPE)

torch.manual_seed(123)

# SBI Pipeline

prior = BoxUniform(
    low=torch.tensor([100.0, 100.0]), 
    high=torch.tensor([400.0, 310.0])
)

# Initialize your custom CAE+LSTM PyTorch model
embedding_net = SpatioTemporalEmbedding(
    encoder=my_conv_encoder, 
    lstm=my_lstm
)

# Instruct sbi to use your custom network BEFORE the MAF density estimator
neural_posterior = posterior_nn(
    model="maf", 
    embedding_net=embedding_net,
    hidden_features=50, # Standard MAF parameters for the 256-dim space
    num_transforms=5
)

# Initialize the Sequential Neural Posterior Estimation object
# Since no embedding is specified, it directly optimizes a Masked Autoregressive Flow (MAF)
inference = SNPE(prior=prior, density_estimator=neural_posterior)

# Append the training data matrix pairs
inference = inference.append_simulations(theta_train, x_train_norm)

# Train the density estimator architecture
print("\n--- Training Density Estimator Network ---")
density_estimator = inference.train(training_batch_size=32, max_num_epochs=200)


# Compile into a usable posterior object (your existing code)
posterior = inference.build_posterior(density_estimator)


# SAMPLE FROM THE POSTERIOR GIVEN X_OBS

print("\n--- Sampling from calculated posterior distribution ---")
# Sample 5,000 points conditioned on your synthetic 1500-dimensional observation
samples = posterior.sample((5000,), x=x_obs_norm)

print(f"Posterior samples tensor shape: {samples.shape}")

# Convert tensor to numpy for plotting
samples_np = samples.detach().cpu().numpy()
iterations = range(len(samples_np))

# Set up a 2-row, 1-column layout for the two parameters
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

# Parameter 1 (awCap) Trace
axes[0].plot(iterations, samples_np[:, 0], color='darkblue', alpha=0.7, linewidth=0.5)
axes[0].set_ylabel(r"$\theta_1$ ($W_{cap}$)")
axes[0].set_title("MCMC Parameter Trace Plots")
axes[0].grid(True, linestyle='--', alpha=0.5)

# Parameter 2 (wiltingpt) Trace
axes[1].plot(iterations, samples_np[:, 1], color='darkgreen', alpha=0.7, linewidth=0.5)
axes[1].set_ylabel(r"$\theta_2$ ($W_{wp}$)")
axes[1].set_xlabel("Iteration")
axes[1].grid(True, linestyle='--', alpha=0.5)


# --- Plot 1: 2D KDE density of (t1, t2) ---
plt.figure(figsize=(6, 6))
sns.kdeplot(x=samples_np[:, 0], y=samples_np[:, 1], fill=True, cmap="plasma", thresh=0.05)
plt.scatter(x1, x2, color='red', marker='x', s=100, label=f"({x1:.2f}, {x2:.2f})")
plt.axvline(x1, color='red', linestyle='--', linewidth=1)
plt.axhline(x2, color='red', linestyle='--', linewidth=1)
plt.xlim(100, 400) 
plt.ylim(100, 310)
plt.xlabel("awCap", fontsize=12, fontweight='bold')
plt.ylabel("wiltingpt", fontsize=12, fontweight='bold')
plt.title("2D Posterior Density", fontsize=15, fontweight='bold', pad=10)
plt.legend()
plt.tight_layout()
plt.savefig("SBI_posterior_2D.png", dpi=600, bbox_inches='tight')
plt.show()



fig, axes = plt.subplots(2, 1, figsize=(6, 6))

# --- KDE for t1 ---
sns.kdeplot(samples_np[:, 0], fill=True, color="blue", label="posterior", ax=axes[0])
axes[0].axvline(x1, color='red', linestyle='--', linewidth=2, label=f"True = {x1:.2f}")
#axes[0].axvline(mean_t1, color='blue', linestyle='-', linewidth=2, label=f"Mean t1 = {mean_t1:.2f}")
axes[0].hlines(1/300, xmin=100, xmax=400, colors="gray", linestyles="--", label="Uniform(100, 400)")
axes[0].set_xlabel("awCap", fontsize=12, fontweight='bold')
axes[0].set_ylabel("Density", fontsize=12, fontweight='bold')
axes[0].set_title("Posterior Density of awCap", fontsize=15, fontweight='bold', pad=10)
axes[0].legend()

# --- KDE for t2 ---
sns.kdeplot(samples_np[:, 1], fill=True, color="green", label="posterior", ax=axes[1])
axes[1].axvline(x2, color='red', linestyle='--', linewidth=2, label=f"True = {x2:.2f}")
#axes[1].axvline(mean_t2, color='blue', linestyle='-', linewidth=2, label=f"Mean t2 = {mean_t2:.2f}")
axes[1].hlines(1/210, xmin=100, xmax=310, colors="gray", linestyles="--", label="Uniform(100, 310)")
axes[1].set_xlabel("wiltingpt", fontsize=12, fontweight='bold')
axes[1].set_ylabel("Density", fontsize=12, fontweight='bold')
axes[1].set_title("Posterior Density of wiltingpt", fontsize=15, fontweight='bold', pad=10)
axes[1].legend()

plt.tight_layout()
plt.savefig("SBI_posterior_1D.png", dpi=600, bbox_inches='tight')
plt.show()


import numpy as np
import arviz as az

# Suppose posterior_samples is (n_draws, n_parameters)
# Add a chain axis to make it (1, n_draws, n_parameters)
posterior_samples = np.expand_dims(samples_np, 0)

# Convert to InferenceData object
idata = az.from_dict(posterior={"theta": posterior_samples})

# Compute ESS (bulk method)
ess_dataset = az.ess(idata, var_names=["theta"], method="bulk")

# Convert to plain array
ess_values = ess_dataset["theta"].values.flatten()

print("ESS per parameter:", ess_values)

