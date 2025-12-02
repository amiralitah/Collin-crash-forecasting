import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap
from sklearn.neighbors import BallTree

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import ConvLSTM2D, Conv2D
from tensorflow.keras.optimizers import Adam

# ======================================================
# 1. LOAD & CLEAN DATA
# ======================================================

base_file = "C:/Users/Ali/PycharmProjects/Rich_Acc/Richardson_All_Years_County.csv"
file_2025 = "C:/Users/Ali/PycharmProjects/Rich_Acc/Rich_25.csv"

df_main = pd.read_csv(base_file, low_memory=False)
df_25 = pd.read_csv(file_2025, low_memory=False)

df = pd.concat([df_main, df_25], ignore_index=True)

# Parse date/time
df["Crash_Date"] = pd.to_datetime(df["Crash_Date"], errors="coerce")
df["Hour"] = pd.to_datetime(df["Crash_Time"], errors="coerce").dt.hour
df["Hour"] = df["Hour"].fillna(0).astype(int)

df = df.dropna(subset=["Crash_Date", "Latitude", "Longitude"])

# Keep only needed columns
df = df[[
    "Crash_Date", "Crash_Time", "Latitude", "Longitude",
    "Crash_Sev_ID", "Wthr_Cond_ID", "Day_of_Week", "Hour"
]].copy()

df["Year"] = df["Crash_Date"].dt.year
df["Month"] = df["Crash_Date"].dt.month

# Filter to 2020–2025
df = df[(df["Year"] >= 2020) & (df["Year"] <= 2025)].copy()

# ======================================================
# 2. SPATIAL GRID + TIME KEYS
# ======================================================

GRID_H = 30   # lat cells
GRID_W = 30   # lon cells

lat_min, lat_max = df["Latitude"].min(), df["Latitude"].max()
lon_min, lon_max = df["Longitude"].min(), df["Longitude"].max()

# Map lat/lon -> grid indices
df["grid_x"] = ((df["Latitude"] - lat_min) / (lat_max - lat_min) * (GRID_H - 1)).astype(int)
df["grid_y"] = ((df["Longitude"] - lon_min) / (lon_max - lon_min) * (GRID_W - 1)).astype(int)

df["grid_x"] = df["grid_x"].clip(0, GRID_H - 1)
df["grid_y"] = df["grid_y"].clip(0, GRID_W - 1)

# Historical vs 2025 (WITH grid_x / grid_y!)
df_hist = df[df["Year"] <= 2024].copy()
df_2025 = df[df["Year"] == 2025].copy()
df_2025_jfm = df_2025[df_2025["Month"].isin([1, 2, 3])].copy()

# Unique (Year, Month)
ym_df = df[["Year", "Month"]].drop_duplicates().sort_values(["Year", "Month"])
month_keys = ym_df[["Year", "Month"]].values.tolist()
T = len(month_keys)

print("Number of time steps (months):", T)
print("Month keys:", month_keys)

ym_to_t = {(y, m): idx for idx, (y, m) in enumerate(month_keys)}

# ======================================================
# 3. BUILD 5-CHANNEL SPATIOTEMPORAL CUBE
#    ch0: crash count (normalized)
#    ch1: avg severity (normalized)
#    ch2: fraction of CLEAR weather
#    ch3: sin(hour)
#    ch4: cos(hour)
#    Separate counts_cube (absolute counts) for evaluation
# ======================================================

GRID_C = 5  # number of channels

features_cube = np.zeros((T, GRID_H, GRID_W, GRID_C), dtype=float)
counts_cube = np.zeros((T, GRID_H, GRID_W), dtype=float)

# Aggregate per (Year, Month, grid_x, grid_y)
grouped = (
    df.groupby(["Year", "Month", "grid_x", "grid_y"])
    .agg(
        Count=("Crash_Sev_ID", "size"),
        SevMean=("Crash_Sev_ID", "mean"),
        ClearFrac=("Wthr_Cond_ID", lambda x: np.mean(x == 11)),
        HourMean=("Hour", "mean"),
    )
    .reset_index()
)

# Global max count for scaling channel 0
global_max_count = grouped["Count"].max()

for _, row in grouped.iterrows():
    y = int(row["Year"])
    mth = int(row["Month"])
    gx = int(row["grid_x"])
    gy = int(row["grid_y"])
    if (y, mth) not in ym_to_t:
        continue
    t_idx = ym_to_t[(y, mth)]

    cnt = float(row["Count"])
    sev = float(row["SevMean"]) if not np.isnan(row["SevMean"]) else 0.0
    clear_frac = float(row["ClearFrac"]) if not np.isnan(row["ClearFrac"]) else 0.0
    hour_mean = float(row["HourMean"]) if not np.isnan(row["HourMean"]) else 0.0

    # Normalize count channel (0–1 roughly)
    count_norm = cnt / global_max_count if global_max_count > 0 else 0.0
    sev_norm = sev / 5.0  # Crash_Sev_ID between 0–5
    hour_rad = (hour_mean / 24.0) * 2 * np.pi

    # Fill cubes
    counts_cube[t_idx, gx, gy] = cnt
    features_cube[t_idx, gx, gy, 0] = count_norm
    features_cube[t_idx, gx, gy, 1] = sev_norm
    features_cube[t_idx, gx, gy, 2] = clear_frac
    features_cube[t_idx, gx, gy, 3] = np.sin(hour_rad)
    features_cube[t_idx, gx, gy, 4] = np.cos(hour_rad)

def cell_center(gx, gy):
    lat = lat_min + (gx + 0.5) / GRID_H * (lat_max - lat_min)
    lon = lon_min + (gy + 0.5) / GRID_W * (lon_max - lon_min)
    return float(lat), float(lon)

# ======================================================
# 4. BUILD TRAINING SET (ConvLSTM, 5 channels)
# ======================================================

SEQ_LEN = 12  # months

X_list = []
y_list = []

for t in range(T - SEQ_LEN):
    target_year, target_month = month_keys[t + SEQ_LEN]
    # train only up to Dec 2024
    if target_year > 2024:
        continue

    seq_in = features_cube[t:t + SEQ_LEN]          # (SEQ_LEN, H, W, C)
    target = counts_cube[t + SEQ_LEN]              # (H, W)

    X_list.append(seq_in)
    y_list.append(target)

if not X_list:
    raise RuntimeError("No training samples created. Check SEQ_LEN and year range.")

X = np.array(X_list)[..., np.newaxis]  # (N, SEQ_LEN, H, W, C) -> but we add final dim incorrectly if we don't reshape; fix:
# We actually want shape (N, SEQ_LEN, H, W, C)
# So remove the extra np.newaxis:
X = np.array(X_list)                    # (N, SEQ_LEN, H, W, C)
y = np.array(y_list)[..., np.newaxis]   # (N, H, W, 1)

print("ConvLSTM training X shape:", X.shape)
print("ConvLSTM training y shape:", y.shape)

# ======================================================
# 5. DEFINE & TRAIN ConvLSTM MODEL
# ======================================================

model = Sequential([
    ConvLSTM2D(
        filters=32,
        kernel_size=(3, 3),
        padding="same",
        return_sequences=False,
        input_shape=(SEQ_LEN, GRID_H, GRID_W, GRID_C)
    ),
    Conv2D(
        filters=1,
        kernel_size=(1, 1),
        activation="relu",
        padding="same"
    )
])

model.compile(optimizer=Adam(1e-3), loss="mse")

print("\n🚀 Training ConvLSTM model...\n")
model.fit(X, y, epochs=20, batch_size=8, verbose=1)

# ======================================================
# 6. FORECAST JAN, FEB, MAR 2025 (USING ONLY HISTORY)
#    We do NOT peek at 2025 features. We roll forward:
#    - input: last 12 frames <= Dec 2024
#    - for each step: update count channel with prediction,
#      keep other channels from last frame as approximation.
# ======================================================

t_jan = ym_to_t.get((2025, 1), None)
t_feb = ym_to_t.get((2025, 2), None)
t_mar = ym_to_t.get((2025, 3), None)

if t_jan is None or t_jan < SEQ_LEN:
    raise RuntimeError("Not enough history to forecast Jan 2025 with SEQ_LEN=12.")

def forecast_three_months(features_cube, start_idx, seq_len=12):
    """
    Forecast 3 months (Jan, Feb, Mar 2025) with autoregressive ConvLSTM.
    start_idx: index of Jan 2025 in month_keys.
    """
    # Use only history <= Dec 2024
    seq = features_cube[start_idx - seq_len:start_idx].copy()  # (SEQ_LEN, H, W, C)
    preds = []

    for i in range(3):
        inp = seq[np.newaxis, ...]  # (1, SEQ_LEN, H, W, C)
        pred = model.predict(inp, verbose=0)[0, ..., 0]  # (H, W) counts

        # store predicted raw counts
        preds.append(pred)

        # build next frame: copy last frame, update count-channel (0)
        new_frame = seq[-1].copy()
        if global_max_count > 0:
            new_frame[..., 0] = np.clip(pred / global_max_count, 0, 1)
        else:
            new_frame[..., 0] = 0.0

        # roll sequence
        seq = np.concatenate([seq[1:], new_frame[np.newaxis, ...]], axis=0)

    return preds  # [jan_pred_grid, feb_pred_grid, mar_pred_grid]

pred_jan_grid, pred_feb_grid, pred_mar_grid = forecast_three_months(
    features_cube, t_jan, SEQ_LEN
)

# Actual grids from counts_cube
actual_jan_grid = counts_cube[t_jan] if t_jan is not None else None
actual_feb_grid = counts_cube[t_feb] if t_feb is not None else None
actual_mar_grid = counts_cube[t_mar] if t_mar is not None else None

# ======================================================
# 7. ACCURACY METRICS: RMSE + HOTSPOT HIT RATE
# ======================================================

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

rmse_jan = rmse(pred_jan_grid, actual_jan_grid) if actual_jan_grid is not None else None
rmse_feb = rmse(pred_feb_grid, actual_feb_grid) if actual_feb_grid is not None else None
rmse_mar = rmse(pred_mar_grid, actual_mar_grid) if actual_mar_grid is not None else None

stack_pred = np.stack([pred_jan_grid, pred_feb_grid, pred_mar_grid], axis=0)
stack_act = np.stack([actual_jan_grid, actual_feb_grid, actual_mar_grid], axis=0)
rmse_overall = rmse(stack_pred, stack_act)

print("\n==============================")
print("ConvLSTM 2025 Forecast Accuracy (Grid-Level)")
print("==============================")
print(f"RMSE Jan 2025: {rmse_jan:.3f}")
print(f"RMSE Feb 2025: {rmse_feb:.3f}")
print(f"RMSE Mar 2025: {rmse_mar:.3f}")
print(f"RMSE Overall (Jan–Mar): {rmse_overall:.3f}")

def grid_to_hotspots_with_index(grid, percentile=90):
    """
    Returns list of dicts: {lat, lon, gx, gy, value}
    for cells above given percentile of non-zero values.
    """
    flat = grid.flatten()
    flat_pos = flat[flat > 0]
    if flat_pos.size == 0:
        return []

    thr = np.percentile(flat_pos, percentile)
    hotspots = []
    for gx in range(GRID_H):
        for gy in range(GRID_W):
            v = float(grid[gx, gy])
            if v >= thr and v > 0:
                lat_c, lon_c = cell_center(gx, gy)
                hotspots.append({
                    "lat": lat_c,
                    "lon": lon_c,
                    "gx": gx,
                    "gy": gy,
                    "value": v
                })
    return hotspots

# Predicted hotspots (Jan–Mar)
pred_hs_jan = grid_to_hotspots_with_index(pred_jan_grid, percentile=90)
pred_hs_feb = grid_to_hotspots_with_index(pred_feb_grid, percentile=90)
pred_hs_mar = grid_to_hotspots_with_index(pred_mar_grid, percentile=90)

# Actual hotspots (Jan–Mar)
act_hs_jan = grid_to_hotspots_with_index(actual_jan_grid, percentile=90)
act_hs_feb = grid_to_hotspots_with_index(actual_feb_grid, percentile=90)
act_hs_mar = grid_to_hotspots_with_index(actual_mar_grid, percentile=90)

# Hotspot accuracy: pred vs actual (all three months combined)
pred_hotspots_all = [[h["lat"], h["lon"]] for h in (pred_hs_jan + pred_hs_feb + pred_hs_mar)]
act_hotspots_all = [[h["lat"], h["lon"]] for h in (act_hs_jan + act_hs_feb + act_hs_mar)]

hit_rate = None
avg_dist = None

if pred_hotspots_all and act_hotspots_all:
    kms_per_radian = 6371.0088
    act_tree = BallTree(
        np.radians(np.array(act_hotspots_all)),
        metric="haversine"
    )
    dists, _ = act_tree.query(
        np.radians(np.array(pred_hotspots_all)),
        k=1
    )
    dists_km = dists[:, 0] * kms_per_radian

    hits = (dists_km <= 0.5).sum()  # <= 0.5 km considered a hit
    hit_rate = hits / len(pred_hotspots_all)
    avg_dist = dists_km.mean()

    print("\n==============================")
    print("ConvLSTM Hotspot Accuracy (Jan–Mar 2025)")
    print("==============================")
    print(f"Hotspot Hit-Rate (<=0.5 km): {hit_rate:.2f}")
    print(f"Avg Distance Pred→Actual:    {avg_dist:.2f} km")
else:
    print("\n[INFO] Not enough predicted or actual hotspots for hit-rate evaluation.")

# ======================================================
# 8. BUILD FOLIUM MAP: PREDICTED + ACTUAL HEATMAPS & HOTSPOTS
# ======================================================

center_lat = float(df["Latitude"].median())
center_lon = float(df["Longitude"].median())

m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=12,
    tiles="cartodbpositron"
)

def estimate_peak_hour(month_num, gx, gy):
    """
    Historical typical hour in this grid cell and month (2020–2024).
    """
    sub = df_hist[
        (df_hist["Month"] == month_num) &
        (df_hist["grid_x"] == gx) &
        (df_hist["grid_y"] == gy)
    ]
    if sub.empty:
        return None
    return int(round(sub["Hour"].mean()))

def add_predicted_layers(grid_pred, month_num, month_name, hotspots):
    # Heatmap layer
    layer_heat = folium.FeatureGroup(
        name=f"🔮 Predicted Heatmap – {month_name} 2025",
        show=False
    )
    heat_points = []
    for gx in range(GRID_H):
        for gy in range(GRID_W):
            v = float(grid_pred[gx, gy])
            if v <= 0:
                continue
            lat_c, lon_c = cell_center(gx, gy)
            heat_points.append([lat_c, lon_c, v])
    if heat_points:
        HeatMap(heat_points, radius=22, blur=28, max_zoom=13).add_to(layer_heat)
        layer_heat.add_to(m)

    # Hotspot markers
    layer_hot = folium.FeatureGroup(
        name=f"📍 Predicted Hotspots – {month_name} 2025",
        show=False
    )
    for h in hotspots:
        lat_c = h["lat"]
        lon_c = h["lon"]
        gx = h["gx"]
        gy = h["gy"]
        v = h["value"]

        peak_hour = estimate_peak_hour(month_num, gx, gy)
        if peak_hour is not None:
            hour_str = f"{peak_hour:02d}:00"
        else:
            hour_str = "N/A"

        popup = f"""
        <b>Predicted Hotspot – {month_name} 2025</b><br>
        Grid Value (relative count): {v:.2f}<br>
        Typical Hour (2020–2024): {hour_str}<br>
        Grid Cell: ({gx}, {gy})
        """

        folium.CircleMarker(
            [lat_c, lon_c],
            radius=9,
            color="darkred",
            fill=True,
            fill_color="darkred",
            fill_opacity=0.95,
            tooltip=f"Predicted hotspot – {month_name} 2025",
            popup=popup
        ).add_to(layer_hot)
    layer_hot.add_to(m)

def add_actual_layers(grid_actual, month_num, month_name):
    # Actual 2025 subset for this month
    df_m = df_2025_jfm[df_2025_jfm["Month"] == month_num].copy()
    if df_m.empty:
        print(f"[INFO] No actual data for {month_name} 2025.")
        return

    # Heatmap of real crashes
    layer_heat = folium.FeatureGroup(
        name=f"🔥 Actual Heatmap – {month_name} 2025",
        show=(month_num == 1)
    )
    heat_points = df_m[["Latitude", "Longitude"]].values.tolist()
    HeatMap(heat_points, radius=18, blur=25).add_to(layer_heat)
    layer_heat.add_to(m)

    # Hotspots from grid
    act_hotspots = grid_to_hotspots_with_index(grid_actual, percentile=90)
    layer_hot = folium.FeatureGroup(
        name=f"📍 Actual Hotspots – {month_name} 2025",
        show=False
    )

    for h in act_hotspots:
        lat_c = h["lat"]
        lon_c = h["lon"]
        gx = h["gx"]
        gy = h["gy"]
        v = h["value"]

        # All crashes inside this grid cell for that month
        sub = df_m[(df_m["grid_x"] == gx) & (df_m["grid_y"] == gy)]
        count = len(sub)
        if count > 0:
            # show up to 3 example date/time strings
            examples = []
            for _, r in sub.head(3).iterrows():
                dt_str = f"{r['Crash_Date'].date()} {str(r['Crash_Time'])}"
                examples.append(dt_str)
            examples_str = "<br>".join(examples)
        else:
            examples_str = "N/A"

        popup = f"""
        <b>Actual Hotspot – {month_name} 2025</b><br>
        Crash Count in Cell: {count}<br>
        Grid Value (count): {v:.0f}<br>
        Grid Cell: ({gx}, {gy})<br>
        <b>Example crash times:</b><br>{examples_str}
        """

        folium.CircleMarker(
            [lat_c, lon_c],
            radius=9,
            color="orange",
            fill=True,
            fill_color="orange",
            fill_opacity=0.95,
            tooltip=f"Actual hotspot – {month_name} 2025",
            popup=popup
        ).add_to(layer_hot)

    layer_hot.add_to(m)

# Predicted layers
add_predicted_layers(pred_jan_grid, 1, "Jan", pred_hs_jan)
add_predicted_layers(pred_feb_grid, 2, "Feb", pred_hs_feb)
add_predicted_layers(pred_mar_grid, 3, "Mar", pred_hs_mar)

# Actual layers
add_actual_layers(actual_jan_grid, 1, "Jan")
add_actual_layers(actual_feb_grid, 2, "Feb")
add_actual_layers(actual_mar_grid, 3, "Mar")

folium.LayerControl(collapsed=False).add_to(m)

out_file = "richardson_optionC2_convLSTM_2025.html"
m.save(out_file)
print(f"\n🚀 Map created: {out_file}")
