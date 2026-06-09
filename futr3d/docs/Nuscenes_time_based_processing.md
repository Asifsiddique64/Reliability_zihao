# Code Explanation: `build_atlas_env_dataset.py`

This document explains how the Atlas environment dataset builder works.

## Overview

The script converts nuScenes dataset samples into paired LiDAR BEV (Bird's Eye View) images and camera RGB images, categorized by lighting conditions (daylight, dawn/dusk, night).

---

## 1. Configuration & Constants (Lines 30-49)

```python
BEV_RANGE_M = 100.0  # Range: ±100 meters from ego vehicle
BEV_SIZE = 512       # Output image: 512×512 pixels
```

- **BEV_RANGE_M**: Physical range covered by the BEV image (±100m = 200m total)
- **BEV_SIZE**: Output image resolution (512×512 pixels)
- **Time ranges**: Define when each lighting category applies (e.g., daylight = 08:00-17:00)

---

## 2. Time & Category Classification

### `_parse_tz_from_logfile()` (Lines 57-64)
**Purpose**: Extract timezone offset from nuScenes log filename.

**How it works**:
- nuScenes logfiles contain timezone info: `"n015-2018-07-18-11-07-57+0800"`
- Regex extracts `+0800` or `-0400` → converts to hours (e.g., +8.0 or -4.0)

**Example**:
```python
logfile = "n015-2018-07-18-11-07-57+0800"
# Returns: 8.0 (Singapore timezone)
```

### `_timestamp_to_local_hour_min()` (Lines 67-72)
**Purpose**: Convert Unix timestamp (microseconds) to local time (hour, minute).

**How it works**:
1. Convert microseconds → seconds
2. Create UTC datetime
3. Add timezone offset → local time
4. Return (hour, minute)

**Example**:
```python
timestamp_us = 1531883530449377  # Unix timestamp in microseconds
tz_offset = 8.0  # Singapore timezone
# Returns: (11, 7)  # 11:07 AM local time
```

### `get_lighting_category()` (Lines 82-95)
**Purpose**: Classify sample into daylight/dawn_or_dusk/night based on local time.

**Logic**:
- **Daylight**: 08:00 - 17:00
- **Dawn/Dusk**: 04:30-06:00 OR 17:00-19:00
- **Night**: After 21:00 OR before 04:30

**Why this matters**: nuScenes timestamps are in UTC, but lighting depends on local time (Singapore vs Boston).

---

## 3. LiDAR BEV Projection (The Core Algorithm)

### `points_to_bev()` (Lines 98-170)
**Purpose**: Convert 3D LiDAR point cloud → 2D top-down image.

### Step-by-Step Process:

#### **Step 1: Coordinate Transformation** (Lines 105-113)
```python
res = (2 * BEV_RANGE_M) / BEV_SIZE  # = 200m / 512px = 0.39m per pixel
center = BEV_SIZE // 2  # = 256 (image center)

col = (x / res) + center  # Convert x (forward) → column
row = (-y / res) + center  # Convert y (left) → row (negate for image coords)
```

**Coordinate System**:
- nuScenes: x=forward, y=left, z=up
- Image: row=vertical (top to bottom), col=horizontal (left to right)
- Ego vehicle at image center (256, 256)

**Example**:
```python
Point at (10m forward, 5m left) → pixel (256 + 10/0.39, 256 - 5/0.39) ≈ (282, 243)
```

#### **Step 2: Filter Valid Points** (Line 115)
```python
valid = (row >= 0) & (row < BEV_SIZE) & (col >= 0) & (col < BEV_SIZE)
```
Only keep points within the 512×512 image bounds.

#### **Step 3: Accumulate Intensity** (Lines 122-127)
```python
np.maximum.at(bev, (row_valid, col_valid), intensity_valid)
np.add.at(density, (row_valid, col_valid), 1.0)
```

- **`np.maximum.at`**: For each pixel, keep the **maximum** intensity value
  - Multiple points can map to same pixel → take brightest one
- **`np.add.at`**: Count how many points fall in each pixel (density)

**Why max?** LiDAR points can overlap. Max preserves the strongest reflection.

#### **Step 4: Enhanced Intensity Mapping** (Lines 129-162)

**Problem**: Raw intensity values are often dim (mean ~17 out of 255).

**Solution**: Multi-step enhancement:

1. **Percentile Clipping** (Lines 134-135):
   ```python
   p95 = np.percentile(bev[non_zero_mask], 95)  # 95th percentile
   bev_clipped = np.clip(bev, 0, p95)
   ```
   - Removes outliers that would dim the image
   - Example: If max=255 but 95% are <50, clip to 50

2. **Normalization** (Lines 138-141):
   ```python
   bev_norm = bev_clipped / p95  # Scale to 0-1
   ```

3. **Gamma Correction** (Lines 143-145):
   ```python
   gamma = 0.6
   bev_norm = np.power(bev_norm, gamma)
   ```
   - **Gamma < 1**: Brightens mid-tones (makes dim areas more visible)
   - Formula: `output = input^gamma`
   - Example: `0.5^0.6 ≈ 0.66` (darker → brighter)

4. **Density Boost** (Lines 147-150):
   ```python
   density_boost = 1.0 + 0.2 * density_norm  # Up to 20% boost
   bev_norm = bev_norm * density_boost
   ```
   - Areas with more points (dense objects) get slight brightness boost
   - Helps distinguish solid objects from sparse noise

5. **Scale to 0-255** (Line 153):
   ```python
   bev = (bev_norm * 255).astype(np.uint8)
   ```

6. **Histogram Stretching** (Lines 157-162):
   ```python
   min_val = np.percentile(bev[non_zero_mask], 2)   # 2nd percentile
   max_val = np.percentile(bev[non_zero_mask], 98)   # 98th percentile
   bev_stretched = (bev - min_val) / (max_val - min_val) * 255
   ```
   - Stretches contrast: uses full 0-255 range
   - Ignores extreme outliers (2nd-98th percentile)

**Result**: Bright, clear BEV images with good contrast!

---

## 4. Data Loading & Processing

### `load_lidar_pcd_bin()` (Lines 173-177)
**Purpose**: Load nuScenes LiDAR binary file.

**Format**: Binary file with 5 floats per point:
- `[x, y, z, intensity, ring_index]`
- Reads as raw bytes → reshape to (N, 5)

### `_get_lidar_and_cam_paths()` (Lines 226-239)
**Purpose**: Find LiDAR and camera file paths for a sample.

**How it works**:
1. Search `sample_data.json` for entries matching the sample token
2. Filter for `is_key_frame=True` (only key frames, not intermediate sweeps)
3. Find filename containing `"LIDAR_TOP"` and `".pcd.bin"`
4. Find filename containing `"/CAM_FRONT/"` (but not `CAM_FRONT_LEFT` or `CAM_FRONT_RIGHT`)

**Returns**: `(lidar_filename, camera_filename)` or `(None, None)` if not found

---

## 5. Sample Building

### `build_sample()` (Lines 180-223)
**Purpose**: Process one sample → create LiDAR BEV + camera image + metadata.

**Process**:
1. **Get file paths** (Line 193)
2. **Load LiDAR** (Line 202): Read `.pcd.bin` → extract (x, y) and intensity
3. **Create BEV** (Line 205): Call `points_to_bev()`
4. **Save LiDAR BEV** (Lines 206-208):
   - Filename: `{category}__{index:04d}.png` (e.g., `daylight__0001.png`)
   - **Two underscores** for LiDAR
5. **Load & save camera** (Lines 211-215):
   - Load RGB image
   - Filename: `{category}_{index:04d}.png` (e.g., `daylight_0001.png`)
   - **One underscore** for camera
6. **Return metadata** (Lines 217-223): CSV row with filenames, category, timestamp, token

---

## 6. Dataset Iteration

### `iterate_samples_with_category()` (Lines 242-264)
**Purpose**: Generator that yields samples with their lighting category.

**Process**:
1. Load all JSON files (samples, sample_data, scenes, logs)
2. Build lookup dictionaries (by token)
3. For each sample:
   - Get scene → get log → extract logfile
   - Calculate lighting category from timestamp + timezone
   - Yield `(sample, category, aux_data)`

**Why generator?** Memory efficient - doesn't load everything at once.

---

## 7. Main Functions

### `run_one_example()` (Lines 267-337)
**Purpose**: Generate N samples per category for verification.

**Logic**:
1. Initialize counters: `{"daylight": 0, "dawn_or_dusk": 0, "night": 0}`
2. Iterate through samples:
   - Skip if category already has enough samples
   - Build sample → save files → increment counter
   - Stop when all categories have enough (or max iterations reached)
3. Write CSV with all metadata
4. Print summary

**Special handling**: If no night samples found after 10,000 iterations, stop and report.

### `run_full()` (Lines 340-379)
**Purpose**: Build full 6,000-sample dataset (2,000 per category).

**Similar to `run_one_example()` but**:
- Targets 2,000 per category
- Progress updates every 500 samples
- Outputs to `atlas_env_6000.csv`

---

## 8. Command-Line Interface

### `main()` (Lines 382-392)
**Purpose**: Parse arguments and call appropriate function.

**Arguments**:
- `--one_example`: Generate examples (default: 10 per category)
- `--num_per_category`: Number per category (default: 10)
- `--dataroot`: nuScenes root directory
- `--out`: Output directory

**Usage**:
```bash
# Generate 10 examples per category
python build_atlas_env_dataset.py --one_example --num_per_category 10

# Generate full 6,000-sample dataset
python build_atlas_env_dataset.py
```

---

## Key Design Decisions

1. **Two underscores for LiDAR, one for camera**: Easy to distinguish file types
2. **Max intensity per pixel**: Preserves strongest LiDAR reflection
3. **Enhanced intensity mapping**: Makes sparse LiDAR data visible
4. **Percentile-based normalization**: Avoids outlier dimming
5. **Generator pattern**: Memory efficient for large datasets
6. **Timezone-aware categorization**: Accurate lighting classification

---

## Data Flow Summary

```
nuScenes JSON files
    ↓
[iterate_samples_with_category]
    ↓
For each sample:
    ↓
[get_lighting_category] → daylight/dawn_or_dusk/night
    ↓
[build_sample]
    ↓
    ├─ Load LiDAR .pcd.bin
    ├─ [points_to_bev] → 512×512 grayscale image
    ├─ Load camera .jpg
    └─ Save both with correct naming
    ↓
CSV row with metadata
    ↓
Write CSV file
```

---

## Example Output

**Files created**:
- `lidar_bev/daylight__0001.png` (512×512 grayscale)
- `camera/daylight_0001.png` (RGB image)
- `atlas_example.csv` (metadata)

**CSV format**:
```csv
file_name,camera_file_name,category,timestamp,sample_token
daylight__0001.png,daylight_0001.png,daylight,1531883530449377,e93e98b63d3b40209056d129dc53ceee
```

---

This code efficiently processes nuScenes data to create a clean, categorized dataset for training environment encoders!
