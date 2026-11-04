import numpy as np
import pandas as pd
import xarray as xr
import json

import jax

import matplotlib.pyplot as plt

from pywbm.water_balance_jax import *


# ### Read climate data


# Read forcing data from the pyWBM input directory, where all data and forcings are stored, necessary to run simulator (attached as a drive link here)
input_dir = "..........."
#/storage/group/pches/default/users/dcl5300/pyWBM_input_data/

forcing_data = "nldas"
ds_forcing = xr.open_dataset(f"{input_dir}/{forcing_data}_forcing.nc")

ds_lai = xr.open_dataset(f"{input_dir}/LAI_GLDAS_clima_NLDASgrid.nc")

ds_params = xr.open_dataset(f"{input_dir}/pywbm_params.nc")
ds_Kpet = xr.open_dataset(f"{input_dir}/Kpet.nc")


# ds_forcing contains daily temperature [C] and precipitation [mm]
# measurements over CONUS from 2016-01-01 to 2022-12-31
print(ds_forcing)


# ds_params contains calibrated pyWBM parameter values from Lafferty et al. (2025)
# each parameter can be indexed by `obs_name`, which indicates which dataset was
# used for that calibration, and `metric`, which indicates which loss function 
# was used.
print(ds_params)


# ds_Kpet contains the 365-day timeseries of evapotranspiration modifiers, again
# from the calibrated parameter values from Lafferty et al. (2025) 
print(ds_Kpet)


# ds_Kpet contains the 365-day climatology of CONUS LAI values from GLDAS
print(ds_lai)


# Take a look at timeseries for random point
lat, lon = 35, -90
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
ds_forcing.sel(lat=lat, lon=lon, method="nearest")["tas"].plot(ax=axs[0])
ds_forcing.sel(lat=lat, lon=lon, method="nearest")["pr"].plot(ax=axs[1])
plt.tight_layout()
plt.show()


# Take a look at the long term averages
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
ds_forcing["tas"].mean(dim="time").plot(ax=axs[0])
ds_forcing["pr"].mean(dim="time").plot(ax=axs[1])
plt.show()


# Take a look at the parametrs
fig, axs = plt.subplots(1, 2, figsize=(30, 10))
ds_params["awCap"].sel(obs_name="MOSAIC",metric="rmse").plot(ax=axs[0])
ds_params["wiltingp"].sel(obs_name="MOSAIC",metric="rmse").plot(ax=axs[1])
plt.show()


np.max(ds_params["awCap"]),np.min(ds_params["awCap"]),np.max(ds_params["wiltingp"]),np.min(ds_params["wiltingp"])


# ### Realistic soil moisture simulation

# The strategy for running pyWBM across space is to leverage JAX's native vectorization using the `vmap` function (https://jax.readthedocs.io/en/latest/_autosummary/jax.vmap.html). Since pyWBM contains no lateral flow of water, we can simulate each pixel independently. `vmap` allows us to run the model across space in a vectorized manner, which is much faster than looping over each pixel. In order to do so, we need to take the 3-dimensional forcing data (lat/lon/time) and collapse (or stack) the two spatial dimensions into one, which provides `vmap` with a single axis to vectorize over. Similarly, for the other inputs to the model--parameters or initial conditions--we need to ensure that their spatial dimensions are similarly collapsed into a single axis. Then, after running the model, we can reshape or unstack the output back into the original dimensions.
# 
# Note that we could also use `pmap` (https://jax.readthedocs.io/en/latest/_autosummary/jax.pmap.html) here in order to parallelize this operation. This could be explored in future.


import os
basedir = "......"          # the base directory which contains all the folders and subfolders
#/storage/work/avp6357/pyWBM/notebooks/Calibrate

np.random.seed(123)  # fix the seed for reproducibility

n = 200

vec1 = np.random.uniform(100, 400, n)  # lower =100, upper =400
vec2 = np.random.uniform(100, 310, n)  #  lower = 100, upper =310

inputs = {
    'awCap': vec1.tolist(),      # convert to list
    'wiltingpt': vec2.tolist()   # convert to list
}

with open(os.path.join(basedir, "inputs_spacetime_N3_200_seasonal.json"), "w") as f:
    json.dump(inputs, f, indent=4)


# Take a look at the parametrs
fig, axs = plt.subplots(1, 2, figsize=(30, 10))
ds_params["awCap"].sel(obs_name="MOSAIC",metric="rmse",lat=slice(38.5, 42.0),lon=slice(-96, -91)).plot(ax=axs[0])
ds_params["wiltingp"].sel(obs_name="MOSAIC",metric="rmse",lat=slice(38.5, 42.0),lon=slice(-96, -91)).plot(ax=axs[1])
plt.show()


# Select a bounding box (e.g., over the Midwest/East Coast)
ds_forcing_subset = ds_forcing.sel(lat=slice(38.5, 42.0),lon=slice(-96, -91))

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

# This should align with the forcing data, i.e.
# if you choose VIC, NOAH, MOSAIC here, you should
# use `nldas` for forcing above. If you choose SMAP 
# here you need to use smap above.
obs_name = "MOSAIC" ## MOSAIC

# Loss function used can be RMSE, MSE, KGE, ...
metric = "rmse" ## rmse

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

# %%time
# # 7 year simulation length @ 12.5km resolution over CONUS
# out = run_water_balance_vmap(forcing, init, params)
# # CPU times: user 415 ms, sys: 2.94 ms, total: 417 ms
# # Wall time: 282 ms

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
    #.resample({"time": "YE"}).mean()
    #.resample({"time":"YE"}).std()
    #using representative month

    # Store the result of this run
    runs.append(output)


# Combine along new "run" dimension
combined = xr.concat(runs, dim="run")

# Save to NetCDF for use in R
combined.to_netcdf(os.path.join(basedir, "runs_data_spacetime_N3_200_seasonal.nc"))

end_time = time.time()  # end

print(f"Time taken: {end_time - start_time:.2f} seconds")



# Plot some summary statistics
fig, axs = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')

ds_out["soilMoist"].mean(dim="time", skipna=False).plot(ax=axs[0])
axs[0].set_title("Mean soil moisture")

ds_out["soilMoist"].std(dim="time", skipna=False).plot(ax=axs[1])
axs[1].set_title("Standard deviation of soil moisture")

ds_out["soilMoist"].max(dim="time", skipna=False).plot(ax=axs[2])
axs[2].set_title("Max soil moisture")

for ax in axs:
    ax.set_xlabel("")
    ax.set_ylabel("")

plt.show()


# Test set

np.random.seed(1234)  # fix the seed for reproducibility

awCap_vec = np.random.uniform(100, 400, 5)    
wiltingp_vec = np.random.uniform(100, 310, 5)     

test_runs = []

for i in range(5):
    # theta_default
    awCap = np.full((nxy,), awCap_vec[i])
    wiltingp = np.full((nxy,), wiltingp_vec[i])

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
    test_runs.append(output)

# Combine along new "run" dimension
test_combined = xr.concat(test_runs, dim="run")

# Save to NetCDF for use in R
test_combined.to_netcdf(os.path.join(basedir, "test_data_spacetime_N3_200_seasonal.nc"))


test = {
    'awCap': awCap_vec.tolist(),      # convert to list
    'wiltingpt': wiltingp_vec.tolist()   # convert to list
}

with open(os.path.join(basedir, "test_spacetime_N3_200_seasonal.json"), "w") as f:
    json.dump(test, f, indent=4)





######### Full Map for plotting purposes only

# Select a bounding box (e.g., over the Midwest/East Coast)
# ds_forcing_subset = ds_forcing.sel(lat=slice(38.5, 42.0),lon=slice(-96, -91))

ds_forcing_subset = ds_forcing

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

obs_name = "MOSAIC" ## MOSAIC

# Loss function used can be RMSE, MSE, KGE, ...
metric = "rmse" ## rmse

# Grab spatially varying parameters and format for passing to pyWBM

alpha = ds_params.sel(obs_name=obs_name, metric=metric)['alpha'].stack(points=["lat", "lon"]).to_numpy().T
betaHBV = ds_params.sel(obs_name=obs_name, metric=metric)['beta_R'].stack(points=["lat", "lon"]).to_numpy().T

Kpet = ds_Kpet.sel(obs_name=obs_name, metric=metric)['Kpet'].stack(points=["lat", "lon"]).to_numpy().T

lai = ds_lai['LAI'].stack(points=["lat", "lon"]).to_numpy().T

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


# theta
awCap = np.full((nxy,), vec1[1])
wiltingp = np.full((nxy,), vec2[1])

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
out1 = run_water_balance_vmap(forcing, init, params)

# Add outputs to the stacked array and then unstack
ds_out1 = xr.Dataset({'soilMoist': xr.full_like(ds_forcing_subset["tas"].stack(points=["lat", "lon"]), 1.)})
ds_out1["soilMoist"] = (("points", "time"), out1)
ds_out1 = ds_out1.unstack("points")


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

obs_name = "MOSAIC" ## SMAP

# Loss function used can be RMSE, MSE, KGE, ...
metric = "rmse" ## kge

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

# theta
awCap = np.full((nxy,), vec1[1])
wiltingp = np.full((nxy,), vec2[1])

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
out2 = run_water_balance_vmap(forcing, init, params)

# Add outputs to the stacked array and then unstack
ds_out2 = xr.Dataset({'soilMoist': xr.full_like(ds_forcing_subset["tas"].stack(points=["lat", "lon"]), 1.)})
ds_out2["soilMoist"] = (("points", "time"), out2)
ds_out2 = ds_out2.unstack("points")

# 1. Pre-calculate the mean data
mean1 = ds_out1["soilMoist"].mean(dim="time", skipna=False)
mean2 = ds_out2["soilMoist"].mean(dim="time", skipna=False)

# 2. Find the global minimum and maximum across BOTH datasets
vmin_val = min(mean1.min().values, mean2.min().values)
vmax_val = max(mean1.max().values, mean2.max().values)

# Choose your diverse colormap here
import seaborn as sns
color_map = 'twilight'

fig, axs = plt.subplots(1, 2, figsize=(17, 6), layout='constrained', 
                        gridspec_kw={'width_ratios': [3, 2]})

# 3. Plot 1 (Apply shared limits, disable its individual colorbar)
mean1.plot(ax=axs[0], vmin=vmin_val, vmax=vmax_val, add_colorbar=False, cmap=color_map)

# 4. Plot 2 (Apply shared limits, this colorbar acts as the master for both)
plot2 = mean2.plot(ax=axs[1], vmin=vmin_val, vmax=vmax_val, cmap=color_map)

for ax in axs:
    ax.set_xlabel("")
    ax.set_ylabel("")
    
    # Increase tick sizes
    ax.tick_params(axis='both', which='major', labelsize=14)
    
    # Increase title sizes
    title = ax.get_title()
    if title:
        ax.set_title(title, fontsize=16, fontweight='bold')

# 5. Increase the text and tick sizes for the single shared colorbar
if plot2.colorbar is not None:
    plot2.colorbar.ax.tick_params(labelsize=14)
    current_label = plot2.colorbar.ax.get_ylabel()
    plot2.colorbar.set_label(current_label, size=16, weight='bold')

plt.show()
