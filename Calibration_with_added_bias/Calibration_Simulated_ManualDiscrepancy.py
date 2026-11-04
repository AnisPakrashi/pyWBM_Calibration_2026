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
from keras.layers import Input, Conv2D, Conv2DTranspose, TimeDistributed, Flatten, Dense, LSTM, RepeatVector, Reshape, Cropping2D, Lambda, ZeroPadding2D
from keras.models import Model
from joblib import parallel_backend
from scipy.stats import norm, uniform, multivariate_normal, invgamma, expon, halfcauchy
from scipy.spatial.distance import cdist
from numpy.linalg import inv, det

import warnings
from sklearn.exceptions import ConvergenceWarning

# Suppress sklearn convergence and runtime warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)


# the common directory with all folders and subfolders
basedir = "........."
#/storage/work/avp6357/pyWBM/notebooks/Calibrate

# Set working directory (the sub folder specific to this scenario)
mydir = "......."
# /storage/work/avp6357/pyWBM/notebooks/Calibrate/Discrepancy (no data)
os.chdir(mydir)

# 1. Set a fixed seed for Python's built-in random module
random.seed(123)

# 2. Set a fixed seed for Numpy
np.random.seed(123)

# 3. Set a fixed seed for TensorFlow
tf.random.set_seed(123)

# open t1 and t2 sequences
with open(os.path.join(basedir, "inputs_spacetime_N3_200_seasonal.json"), "r") as f:
    inputs = json.load(f)
    
t1 = np.array(inputs["awCap"])
t2 = np.array(inputs["wiltingpt"])

# Open NetCDF file
nc_file = Dataset(os.path.join(basedir, "runs_data_spacetime_N3_200_seasonal.nc"), "r")

# Read soilMoist array (lon × lat × run)
soil_array = nc_file.variables["soilMoist"][:,:,:,:]   # shape: (run, time, lat, lon)

# Get coordinate values
tm = nc_file.variables["time"]
lon = nc_file.variables["lon"][:]
lat = nc_file.variables["lat"][:]
M = soil_array

# Train-test split: first 40 runs train, last 10 runs test
M_train = M[:160, :, :, :]
M_test  = M[160:, :, :, :]
mean = np.nanmean(M)
std  = np.nanstd(M)

M_train_scaled = (M_train - mean) / std
M_test_scaled  = (M_test - mean) / std
M_scaled = (M - mean) / std

# For TensorFlow
M_train_scaled = M_train_scaled[..., np.newaxis] 
M_test_scaled  = M_test_scaled[..., np.newaxis]   
M_scaled = M_scaled[..., np.newaxis]


# --- INPUT SHAPE ---
# Input shape tracking: (Batch, Time=28, Lat/Height=28, Lon/Width=40, Channels=1)
input_shp = M_train_scaled.shape[1:]  # (28, 28, 40, 1)
input_layer = Input(shape=input_shp, name="INPUT")

x = TimeDistributed(Lambda(lambda t: tf.pad(
    t, 
    paddings=[[0, 0], [1, 1], [1, 1], [0, 0]], 
    mode='SYMMETRIC'
)), name="SYMMETRIC_PADDING")(input_layer)

# Layer 1: Reduces spatial grid from (30, 42) -> (14, 20)
x = TimeDistributed(Conv2D(32, (3, 3), strides=(2, 2), activation='leaky_relu', padding='valid'))(x)

# Layer 2: Reduces spatial grid from (14, 20) -> (7, 10)
x = TimeDistributed(Conv2D(16, (3, 3), strides=(2, 2), activation='leaky_relu', padding='same'))(x)

# Layer 3: Reduces spatial grid from (7, 10) -> (4, 5)
x = TimeDistributed(Conv2D(8, (3, 3), strides=(2, 2), activation='leaky_relu', padding='same'))(x)

# Flatten spatial features for each time step: (4 * 5 * 8) = 160 features per step
spatial_latent_dim = 4 * 5 * 8
spatial_latent = TimeDistributed(Flatten())(x)


# The LSTM processes the 28-step sequence of 32-dim spatial features.
# By setting return_sequences=False, we discard intermediate steps and 
# output ONLY the final accumulated hidden state vector of size 256.
code_layer = LSTM(256, return_sequences=False, name="CODE")(spatial_latent)

# Replicate the 256-dimensional static vector 28 times to recreate a time axis
x = RepeatVector(28)(code_layer)

# Unpack the temporal transitions across the 28 steps
x = LSTM(256, return_sequences=True)(x)

# Map back to the flattened spatial size (160 dimensions) for each time step
x = TimeDistributed(Dense(spatial_latent_dim, activation='leaky_relu'))(x)

# Reshape back into a 2D spatial feature map sequence: (Batch, 28, 4, 5, 8)
x = TimeDistributed(Reshape((4, 5, 8)))(x)

# Layer 1: Expands spatial grid from (4, 5) -> (8, 10)
x = TimeDistributed(Conv2DTranspose(8, (3, 3), strides=(2, 2), padding='same', activation='leaky_relu'))(x)

# Layer 2: Expands spatial grid from (8, 10) -> (16, 20)
x = TimeDistributed(Conv2DTranspose(16, (3, 3), strides=(2, 2), padding='same', activation='leaky_relu'))(x)

# Layer 3: Expands spatial grid from (16, 20) -> (32, 40)
x = TimeDistributed(Conv2DTranspose(32, (3, 3), strides=(2, 2), padding='same', activation='leaky_relu'))(x)

# Crop the spatial dimensions from (32, 40) down to your target (28, 40)
# Removes 4 pixels from height (2 top, 2 bottom), 0 from width
x = TimeDistributed(Cropping2D(cropping=((2, 2), (0, 0))))(x)

# Final 2D Convolution to collapse the 32 channels down to 1 soil moisture value per grid cell
output_layer = TimeDistributed(Conv2D(1, (3, 3), padding='same', activation='linear', name="OUTPUT"))(x)


## DLModel fit
from keras.optimizers import Adam

DLModel = Model(input_layer, output_layer)
DLModel.compile(optimizer=Adam(learning_rate=1e-3, clipnorm=1.0), loss='mse')

start_time_DNN = time.time()
history = DLModel.fit(M_train_scaled, M_train_scaled,
                epochs=80,
                batch_size=16,
                shuffle=True,
                validation_data=(M_test_scaled, M_test_scaled))
end_time_DNN = time.time()

# Extract losses
train_loss = history.history['loss']
val_loss = history.history['val_loss']
epochs = range(1, len(train_loss) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, train_loss, label='Training Loss', marker='o', color='blue')
plt.plot(epochs, val_loss, label='Validation Loss', marker='o', color='orange')
plt.title("Training and Validation Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# Encoded layer
get_encoded = Model(inputs=DLModel.input, outputs=DLModel.get_layer("CODE").output) 
encoded = get_encoded(M_scaled,training=False).numpy()

# effective dimension calculation:
corr_matrix = np.corrcoef(encoded, rowvar=False)
eigenvalues = np.linalg.eigvalsh(corr_matrix)
d_eff = (np.sum(eigenvalues))**2 / np.sum(eigenvalues**2)

#Decoder only
latent_inputs = Input(shape=(256,), name="LATENT_INPUT")

# Recreate decoder path by reusing layers from DLModel
x = latent_inputs
for layer in DLModel.layers[7:]:   # layers after "CODE"
    x = layer(x)

decoder = Model(inputs=latent_inputs, outputs=x, name="decoder")


#Scaling for GP

X_new = np.column_stack([t1, t2])         
Y_new = encoded                           

from sklearn.preprocessing import StandardScaler

x_scaler = StandardScaler()
X_new_scaled = x_scaler.fit_transform(X_new)

y_scaler = StandardScaler()
Y_new_scaled = y_scaler.fit_transform(Y_new)   # (1000, 256)

## GP
start_time_GP = time.time()

# Kernel with trainable hyperparameters
kernel = (
    Matern(nu=0.5, length_scale=[1.0, 1.0], length_scale_bounds=(1e-2, 10.0)) +
    WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-10, 1e2))
)

from sklearn.multioutput import MultiOutputRegressor
seed_value = 123
rng = np.random.RandomState(seed_value)

base_gp = GaussianProcessRegressor(
    kernel=kernel,
    normalize_y=False,          # FIX: Turned off to prevent double-scaling
    n_restarts_optimizer=5,     # FIX: Increased to prevent local minima traps
    random_state=rng
)

gp_emul = MultiOutputRegressor(base_gp, n_jobs=20)

gp_emul.fit(X_new_scaled, Y_new_scaled)  # X: (200,2), Y: (200, 256)

end_time_GP = time.time()

# Test
run=1

# --- Open test NetCDF and read soilMoist ---
nc_test = Dataset(basedir + "/test_data_spacetime_N3_200_seasonal.nc", "r")
soil_test = nc_test.variables["soilMoist"][run,:,:,:]  

# --- Build X_test ---
# open t1 and t2 sequences
with open(os.path.join(basedir, "test_spacetime_N3_200_seasonal.json"), "r") as f:
    test = json.load(f)

x1 = test["awCap"][run]      
x2 = test["wiltingpt"][run] 

X_test = np.array([[x1, x2]])   

# --- Make prediction ---
# This allows all 20 cores to share the same memory space
with parallel_backend('threading', n_jobs=20):
    y_pred_scaled = gp_emul.predict(x_scaler.transform(X_test))
y_pred = y_scaler.inverse_transform(y_pred_scaled)

pred = y_pred.squeeze()

# Reshape into the encoded feature map shape
latent_pred = pred.reshape(1,-1)

# Pass through decoder
decoded = decoder(latent_pred, training=False).numpy()

decoded_original = decoded * std + mean

decoded_original = decoded_original.squeeze()

## RESULTS
gp_results = {
    "total_DNN_time_seconds": end_time_DNN - start_time_DNN,
    "total_GP_time_seconds": end_time_GP - start_time_GP,
}

save_path_emulation = os.path.join(mydir, "Emulation.joblib")
joblib.dump(gp_results, save_path_emulation)




##### Calibration #####

##Adding manual discrepancy
n_t, n_lat, n_lon = 28, 28, 40 

# 1. Fix: Use 0 to 1 for the gradient
lat_grad = np.linspace(0, 1, n_lat).reshape(1, n_lat, 1) # North to South
lon_grad = np.linspace(0, 1, n_lon).reshape(1, 1, n_lon) # West to East

# 2. Fix: spatial_mask is (1, 28, 40), it will broadcast across n_t automatically
# Peak at [:, 0, 0] (Northwest)
spatial_mask = (1 - lat_grad) * (1 - lon_grad) 

bias_magnitude = 0.1
systematic_map = bias_magnitude * spatial_mask

# 3. Generate Reality (Ensure shapes match)
# soil_test must be (28, 28, 40)
measurement_noise = np.random.normal(0, 0.005, size=(n_t, n_lat, n_lon))
Z = soil_test + systematic_map + measurement_noise 

# --- PLOTTING ---
spatial_snapshot = np.mean(systematic_map, axis=0)

# 4. Fix: Use meshgrid for reliable DataFrame mapping
lon_coords = np.arange(n_lon)
lat_coords = np.arange(n_lat)
lon_mesh, lat_mesh = np.meshgrid(lon_coords, lat_coords)

df_discrepancy = pd.DataFrame({
    "longitude": lon_mesh.ravel(),
    "latitude": lat_mesh.ravel(),
    "discrepancy": spatial_snapshot.ravel()
})

plt.figure(figsize=(8, 5))
pivoted = df_discrepancy.pivot(index="latitude", columns="longitude", values="discrepancy")
sns.heatmap(pivoted, cmap="RdBu_r", center=0, cbar_kws={'label': 'mm/m'})
plt.gca().invert_yaxis() # Standard way to flip axis in matplotlib/seaborn
plt.title("Spatial Discrepancy Map (Time Averaged)")
plt.show()

##Knot points matrix
from scipy.linalg import inv, det

# 1. Calculate Covariance of the latent training data
# encoded shape should be (N_train, 256)
cov_matrix = np.cov(encoded, rowvar=False) 

# 2. Extract Eigenvalues and Eigenvectors
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# 3. Sort them in descending order of importance
idx = np.argsort(eigenvalues)[::-1]
eigenvectors = eigenvectors[:, idx]

# 4. Select the top r components to form your Basis Matrix K
r = 25
K_empirical = eigenvectors[:, :r]  # Shape: (256, 25)


# --- Observation vector ---
Z_Scaled = (Z - mean) / std
Z_Scaled = Z_Scaled[np.newaxis, ...]  # add batch dimension

Z_reduced = get_encoded.predict(Z_Scaled)
Z_reduced = y_scaler.transform(Z_reduced.reshape(1,256))
 
 
## GP prediction mean and sd
def GPprediction(theta):
    
    theta_scaled = x_scaler.transform(theta)
    
    #Predict the multi-output scaled mean vector
    with parallel_backend('threading', n_jobs=20):
        meanvec_scaled = gp_emul.predict(theta_scaled).flatten()
        
    # Extract the trained standard deviation for each of the 256 dimensions
    # Scale the standard deviations down to match the raw target space
    stdvec_scaled = np.array([
        estimator.predict(theta_scaled, return_std=True)[1][0]
        for estimator in gp_emul.estimators_
    ])
    
    return meanvec_scaled,stdvec_scaled
    
    
def log_prior(theta, kappa):
    # Support boundaries (Ensure these match your true domain)
    if not (100 <= theta[0, 0] <= 400) or not (100 <= theta[0, 1] <= 310):
        return -np.inf
    if kappa <= 0:
        return -np.inf
        
    # Generalized Prior for Discrepancy Variance
    # but allow it to expand if a massive unknown discrepancy hits.
    from scipy.stats import expon
    lp_kappa = expon.logpdf(kappa, scale=0.02)
    
    return lp_kappa 
    # Note: uniform prior on theta adds a constant to log-prior inside the bounds, 
    # so we can just return lp_kappa for optimization.

def log_likelihood(theta, Z_red, K_mat, kappa, sigma2_epsilon):
    mu_latent, sigma_gp = GPprediction(theta)
    
    R = len(Z_red)
    r = K_mat.shape[1]
    
    residual = Z_red - mu_latent
    
    # 1. Base Variance: GP uncertainty + Latent noise floor
    inv_A_vec = 1.0 / (sigma_gp**2 + sigma2_epsilon)
    
    # 2. Generalized Woodbury Inverse 
    inner_mat = (1.0 / kappa) * np.eye(r) + (K_mat.T @ (inv_A_vec[:, None] * K_mat))
    inn_inv = inv(inner_mat)
    
    # Calculate exponent terms
    term1 = inv_A_vec * residual
    term2 = inv_A_vec * (K_mat @ (inn_inv @ (K_mat.T @ term1)))
    partial_exponent = term1 - term2
    
    # 3. Log-Determinant
    log_det = np.sum(np.log(sigma_gp**2 + sigma2_epsilon)) + r * np.log(kappa) + np.log(det(inner_mat))
    
    # 4. Final Likelihood
    log_lik = -0.5 * (log_det + residual.T @ partial_exponent + R * np.log(2 * np.pi)) * (d_eff / 256.0)
    
    return log_lik + log_prior(theta, kappa)




# ################## - JOINT UPDATE - ##################

# --- MCMC settings ---
np.random.seed(123)
n_iter = int(2e5)

# 1. Initialize CURRENT values
curr_theta = np.array([[200,150]])
curr_kappa = 0.05  

# Set an estimate for encoded baseline noise 
# (e.g., the variance of the 0.005 noise you added, after encoding)
sigma2_eps = 0.01 

# Storage
samples = np.zeros((n_iter, 3)) 

prop_sd = np.array([18, 20, 0.02])

start_time_mcmc = time.time()

for t in range(n_iter):
    # Propose New Values
    theta_prop = curr_theta + np.random.normal(0, prop_sd[0:2], size=(1,2))
    kappa_prop = curr_kappa + np.random.normal(0, prop_sd[2])
    
    # Check bounds
    if (100 <= theta_prop[0, 0] <= 400 and 
        100 <= theta_prop[0, 1] <= 310 and 
        kappa_prop > 0):
        
        # Run Generalized Math
        lp_curr = log_likelihood(curr_theta, Z_reduced.flatten(), K_empirical, curr_kappa, sigma2_eps)
        lp_prop = log_likelihood(theta_prop, Z_reduced.flatten(), K_empirical, kappa_prop, sigma2_eps)

        if np.log(np.random.rand()) < (lp_prop - lp_curr):
            curr_theta, curr_kappa = theta_prop, kappa_prop
            
    # Store state
    samples[t, :] = [curr_theta[0,0], curr_theta[0,1], curr_kappa]

end_time_mcmc = time.time()

theta_samples_j = samples[:, 0:2]
kappa_samples = samples[:, 2]


## RESULTS
mcmc_results = {
    "theta_samples": theta_samples_j,
    "kappa_samples": kappa_samples,
    "total_MCMC_time_seconds": end_time_mcmc - start_time_mcmc,
    "metadata": {
        "n_iter": n_iter,
        "seed": 123
    }
}

save_path_MCMC = os.path.join(mydir, "mcmc_results_manualdisc.joblib")

# --- Save the single object ---
joblib.dump(mcmc_results, save_path_MCMC)

mcmc_results = joblib.load("mcmc_results_manualdisc.joblib")


theta_samples_j = mcmc_results['theta_samples']

theta_samples_j = theta_samples_j[2000:]
theta_samples_j.shape

# theta_samples: shape (n_samples, n_parameters)
thin_interval = 1  # keep every thinned sample

thinned_samples = theta_samples_j[::thin_interval, :]

# Extract thinned t1, t2
t1_samples = thinned_samples[:, 0]
t2_samples = thinned_samples[:, 1]

# --- Plot 1: 2D KDE density of (t1, t2) ---
plt.figure(figsize=(6, 6))
sns.kdeplot(x=t1_samples, y=t2_samples, fill=True, cmap="plasma", thresh=0.05)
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
plt.savefig("2D_posterior_ManualDiscrepancy.png", dpi=600, bbox_inches='tight')
plt.show()



fig, axes = plt.subplots(2, 1, figsize=(6, 6))

# --- KDE for t1 ---
sns.kdeplot(t1_samples, fill=True, color="blue", label="posterior", ax=axes[0])
axes[0].axvline(x1, color='red', linestyle='--', linewidth=2, label=f"True = {x1:.2f}")
#axes[0].axvline(mean_t1, color='blue', linestyle='-', linewidth=2, label=f"Mean t1 = {mean_t1:.2f}")
axes[0].hlines(1/300, xmin=100, xmax=400, colors="gray", linestyles="--", label="Uniform(100, 400)")
axes[0].set_xlabel("awCap", fontsize=12, fontweight='bold')
axes[0].set_ylabel("Density", fontsize=12, fontweight='bold')
axes[0].set_title("Posterior Density of awCap", fontsize=15, fontweight='bold', pad=10)
axes[0].legend()

# --- KDE for t2 ---
sns.kdeplot(t2_samples, fill=True, color="green", label="posterior", ax=axes[1])
axes[1].axvline(x2, color='red', linestyle='--', linewidth=2, label=f"True = {x2:.2f}")
#axes[1].axvline(mean_t2, color='blue', linestyle='-', linewidth=2, label=f"Mean t2 = {mean_t2:.2f}")
axes[1].hlines(1/210, xmin=100, xmax=310, colors="gray", linestyles="--", label="Uniform(100, 310)")
axes[1].set_xlabel("wiltingpt", fontsize=12, fontweight='bold')
axes[1].set_ylabel("Density", fontsize=12, fontweight='bold')
axes[1].set_title("Posterior Density of wiltingpt", fontsize=15, fontweight='bold', pad=10)

axes[1].legend()

plt.tight_layout()
plt.savefig("1D_posterior_ManualDiscrepancy.png", dpi=600, bbox_inches='tight')
plt.show()



# Effective Sample Size

import numpy as np
import arviz as az

# Suppose posterior_samples is (n_draws, n_parameters)
# Add a chain axis to make it (1, n_draws, n_parameters)
posterior_samples = np.expand_dims(thinned_samples, 0)

# Convert to InferenceData object
idata = az.from_dict(posterior={"theta": posterior_samples})

# Compute ESS (bulk method)
ess_dataset = az.ess(idata, var_names=["theta"], method="bulk")

# Convert to plain array
ess_values = ess_dataset["theta"].values.flatten()

print("ESS per parameter:", ess_values)



# kappa
kappa_samples = mcmc_results['kappa_samples'][2000::thin_interval]

kappa_posterior = kappa_samples

# 3. Convert to InferenceData object
idata_kappa = az.from_dict(posterior={"kappa": kappa_posterior})

# 4. Compute ESS (bulk method)
ess_dataset = az.ess(idata_kappa, var_names=["kappa"], method="bulk")

# 5. Extract the single scalar value
ess_kappa = ess_dataset["kappa"].values.item()

print(f"ESS for kappa: {ess_kappa:.2f}")


# Diagnostics


accept_rate = np.mean(np.diff(theta_samples_j, axis=0).any(axis=1))
print(f"Acceptance rate: {accept_rate:.2f}")

from statsmodels.graphics.tsaplots import plot_acf

n_params = theta_samples_j.shape[1]
parnames = ["awCap","wiltingpt"]

kappa_accept_rate = np.mean(np.diff(kappa_samples) != 0)
print(f"Kappa acceptance rate: {kappa_accept_rate:.2f}")

fig, ax = plt.subplots(3, 2, figsize=(12, 9))

ax = ax.flatten()

ax[0].plot(thinned_samples[:, 0])
ax[0].set_title('Trace plot for awCap', fontsize=15, fontweight='bold', pad=5)
ax[1].plot(thinned_samples[:, 1])
ax[1].set_title('Trace plot for wiltingpt', fontsize=15, fontweight='bold', pad=5)

for i in range(n_params):
    plot_acf(thinned_samples[:, i], lags=60, ax=ax[i+2])
    ax[i+2].set_title(f"Autocorrelation: {parnames[i]}", fontsize=15, fontweight='bold', pad=5)

ax[4].plot(kappa_samples)
ax[4].set_title("Trace plot for kappa", fontsize=15, fontweight='bold', pad=5)

plot_acf(kappa_samples, lags=60, ax=ax[5])
ax[5].set_title("Autocorrelation: kappa", fontsize=15, fontweight='bold', pad=5)

plt.tight_layout(h_pad=3.0)
plt.savefig("Diagnostics_ManualDiscrepancy.png", dpi=600, bbox_inches='tight')
plt.show()


# Posterior Predictive Checks

thinned = theta_samples_j[::40, :]
num_samples = thinned.shape[0]
latent_dim = 256 # Your CAE-LSTM bottleneck size
simulated_latent_outputs = np.zeros((num_samples, latent_dim))

# 1. Generate the latent predictions from the GP
for i in range(num_samples):
    theta_sample = np.array([thinned[i]])
    kappa_sample = np.array([kappa_samples[i]])
    
    # Using your existing GPprediction function
    mu_latent, sigma_gp = GPprediction(theta_sample) 
    
    # Add GP uncertainty (and kappa if you are testing the discrepancy setup)
    noise = np.random.normal(0, np.sqrt(sigma_gp**2 + kappa_sample), size=latent_dim)
    
    simulated_latent_outputs[i, :] = mu_latent + noise

# Calculate the envelope (e.g., 95% bounds across all 5000 samples for each latent feature)
ppc_lower = np.percentile(simulated_latent_outputs, 2.5, axis=0)
ppc_upper = np.percentile(simulated_latent_outputs, 97.5, axis=0)
ppc_median = np.median(simulated_latent_outputs, axis=0)

# Squeeze out the batch dimension to ensure all arrays are strictly 1D
Z_reduced_1d = Z_reduced.squeeze()
ppc_lower_1d = ppc_lower.squeeze()
ppc_upper_1d = ppc_upper.squeeze()
ppc_median_1d = ppc_median.squeeze()

# Get the indices that would sort the observed synthetic data
sort_idx = np.argsort(Z_reduced_1d)

# 2. Apply this sorting order to all corresponding 1D arrays
Z_reduced_sorted = Z_reduced_1d[sort_idx]
ppc_lower_sorted = ppc_lower_1d[sort_idx]
ppc_upper_sorted = ppc_upper_1d[sort_idx]
ppc_median_sorted = ppc_median_1d[sort_idx]

fig, ax = plt.subplots(figsize=(12, 5))
features = np.arange(latent_dim)

# Plot the envelope using the sorted quantiles
ax.fill_between(
    features, 
    ppc_lower_sorted, 
    ppc_upper_sorted, 
    color='blue', 
    alpha=0.3, 
    label='95% Predictive Envelope'
)

# Plot median prediction as a scatter plot (no lines)
ax.scatter(
    features, 
    ppc_median_sorted, 
    color='black', 
    s=20, 
    zorder=4, 
    label='Median Prediction'
)

# Plot the sorted synthetic data
ax.scatter(
    features, 
    Z_reduced_sorted, 
    color='red', 
    s=15, 
    zorder=5, 
    alpha=0.7,
    label='Synthetic data (reduced features)'
)

# Update labels and title with larger fonts and bold heading
ax.set_xlabel('Sorted Latent Feature Index', fontsize=16, fontweight='bold')
ax.set_ylabel('Standardized Latent Value', fontsize=16, fontweight='bold')

# Increase the size of the axis tick numbers
ax.tick_params(axis='both', which='major', labelsize=14)
ax.set_ylim(-2, 3)

# Increase the legend text size
ax.legend(loc="upper left", fontsize=14)

plt.tight_layout()
plt.savefig("PPD_manualdisc.png", dpi=600, bbox_inches='tight')
plt.show()


# boolean mask for points that fall below the lower bound OR above the upper bound
outside_mask = (Z_reduced < ppc_lower) | (Z_reduced > ppc_upper)

# Sum the mask to get the total count (True evaluates to 1)
num_outside = np.sum(outside_mask)

# Calculate the percentage
total_points = Z_reduced.shape[1] # This is your latent_dim (256)
percent_outside = (num_outside / total_points) * 100

print(f"Total points outside the envelope: {num_outside} out of {total_points}")
print(f"Percentage of points outside: {percent_outside:.2f}%")
