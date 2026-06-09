#!/usr/bin/env python3
"""
Analyze confidence vs. distance for a trained BEVFusion model on NuScenes.
Usage:
    python tools/analysis_tools/analyze_confidence_vs_distance.py \
        --results runs/run-XXXXXX/eval/results_nuscenes.pkl \
        --class car
"""

import argparse
import numpy as np
import pandas as pd
import pickle
from mmdet3d.core.bbox import Box3DMode
import matplotlib.pyplot as plt

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', required=True,
                        help='Path to results_nuscenes.pkl produced by evaluation.')
    parser.add_argument('--class', dest='cls_name', default='car',
                        help='Class to analyze (default: car)')
    parser.add_argument('--bins', nargs='+', type=float,
                        default=[0, 5, 10, 15, 20, 25, 30, 40, 50],
                        help='Distance bin edges in meters.')
    parser.add_argument('--heatmap', action='store_true',
                        help='If set, generate a heatmap plot by distance and location')
    return parser.parse_args()

def load_results(path):
    print(f"Loading predictions from {path} ...")
    with open(path, 'rb') as f:
        data = pickle.load(f)
    #print(type(data))
    #print(data)
    return data

def extract_detections(data, cls_name, class_names):
    """Return x,y,z,confidence,class for selected class."""
    records = []
    target_id = class_names.index(cls_name) if cls_name in class_names else None
    if target_id is None:
        raise ValueError(f"Class '{cls_name}' not found in dataset class list {class_names}")

    for sample in data:
        boxes = sample['boxes_3d'].tensor.numpy()  # (N, 7): x, y, z, dx, dy, dz, yaw
        scores = sample['scores_3d']
        labels = sample['labels_3d']
        for b, s, l in zip(boxes, scores, labels):
            if l == target_id:
                x, y, z, dx, dy, dz, yaw = b[:7]
                records.append([x, y, z, dx, dy, dz, yaw, s])
    df = pd.DataFrame(records, columns=['x', 'y', 'z', 'length', 'width', 'height' 'confidence'])
    return df

def plot_heatmap(df):
    length_bins = [0,2,4,6]
    height_bins = [0,1.5,3,4.5]
    x_bins = np.arrange(0, 100 + 10, 10)
    y_bins = np.arrange(-50, 50 + 10, 10)

    df['length_bin'] = pd.cut(df['length'], bins=length_bins, labels=['0-2','2-4', '4-6'], right=False)
    df['height_bin'] = pd.cut(df['height'], bins=height_bins, labels=['0-1.5','1.5-3', '3-4.5'], right=False)

    for l_bin in df['length_bin'].unique():
        for h_bin in df['height_bin'].unique():
            subset = df[(df['length_bin'] == l_bin) & (df['height_bin'] == h_bin)]
            if subset.empty:
                continue
            heatmap, _, _ = np.histogram2d(
                subset['x'], subset['y'], bins=[x_bins, y_bins], weights=subset['confidence']
            )
            counts, _, _ = np.histogram2d(
                subset['x'], subset['y'], bins=[x_bins, y_bins]
            )
            avg_conf = np.divide(heatmap, counts, out=np.zeros_like(heatmap), where=counts > 0)

            plt.figure(figsize=(6,4))
            plt.imshow(avg_conf.T, origin='lower', 
                       extent=[x_bins[0], x_bins[-1], y_bins[0], y_bins[-1]], 
                       aspect='auto', cmap='viridis')
            plt.colorbar(label='Mean Confidence')
            plt.title(f'Heatmap of Mean Confidence\nLength Bin: {l_bin}, Height Bin: {h_bin}')
            plt.xlabel('Forward distance (m)')
            plt.ylabel('Lateral distance (m)')
            plt.tight_layout()
            plt.show()



def main():
    args = parse_args()

    # NuScenes classes from BEVFusion/MMDet3D
    class_names = [
        'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
        'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
    ]

    data = load_results(args.results)
    df = extract_detections(data, args.cls_name, class_names)

    if df.empty:
        print(f"No detections found for class '{args.cls_name}'. Exiting.")
        return

    # Compute ground-plane distance
    df['distance'] = np.sqrt(df['x']**2 + df['y']**2)

    # Bin distances
    bins = args.bins
    labels = [f"{bins[i]}-{bins[i+1]}" for i in range(len(bins)-1)]
    df['bin'] = pd.cut(df['distance'], bins=bins, labels=labels, right=False)

    # Mean confidence per bin
    summary = df.groupby('bin')['confidence'].mean().reset_index()
    summary.rename(columns={'confidence': 'mean_confidence'}, inplace=True)

    print("\n=== Mean Confidence per Distance Bin ===")
    print(summary.to_string(index=False))

    if args.heatmap:
        plot_heatmap(df)

    # Optional: save CSV
 #   out_csv = args.results.replace('.pkl', f'_{args.cls_name}_confidence_bins.csv')
 #   summary.to_csv(out_csv, index=False)
#    print(f"\nSaved summary to {out_csv}")

if __name__ == "__main__":
    main()

