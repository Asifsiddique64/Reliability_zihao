# Use nuScenes from /scratch/Nuscenes instead of data/nuscenes/
_base_ = ['./lidar_0075v_900q.py']

data_root = '/scratch/Nuscenes/'

# Override val/test to use scratch paths (test_pipeline, class_names from base)
data = dict(
    val=dict(pipeline=test_pipeline, classes=class_names, data_root=data_root, ann_file=data_root + 'nuscenes_infos_val.pkl'),
    test=dict(pipeline=test_pipeline, classes=class_names, data_root=data_root, ann_file=data_root + 'nuscenes_infos_val.pkl'))
