_base_ = ['./detr3d_vovnet_gridmask_det_final_trainval_cbgs.py']

plugin = True
plugin_dir = 'projects/mmdet3d_plugin/'

# tools/train.py + mmcv runner expect these; base default_runtime is MMEngine-style
# and does not set dist_params / workflow / hooks for this training entrypoint.
workflow = [('train', 1)]
dist_params = dict(backend='nccl')
checkpoint_config = dict(interval=1)
log_config = dict(
    interval=50,
    hooks=[dict(type='TextLoggerHook')],
)
resume_from = None
auto_resume = False

# Must be defined here: MMCV merges dicts from base but does not expose base
# Python names to this file when building pipelines.
point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
img_norm_cfg = dict(
    mean=[103.530, 116.280, 123.675], std=[57.375, 57.120, 58.395], to_rgb=False)

# Applied in test_pipeline only: resize all views by this factor and fix lidar2img
# (matches training RandomScale when set to the same value). ``1.0`` = full-res.
test_img_scale = 1

# Experiment: "input pruning" by keeping only 4 camera views and downscaling
# images during training.
#
# Camera order assumption:
# - Select the first 4 cameras in the dataset order (idx 0..3).
# - The cross-attention code now slices attention weights to match the
#   effective camera count when fewer views are provided.

cam_indices = [0,1,2,3,4]

train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='SelectCamerasMultiViewImage', cam_indices=cam_indices),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=False),
    dict(type='RandomScaleImageMultiViewImage', scales=[0.5]),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['gt_bboxes_3d', 'gt_labels_3d', 'img'])
]

test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='SelectCamerasMultiViewImage', cam_indices=cam_indices),
    dict(type='FixedScaleImageMultiViewImage', scale=test_img_scale),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(
        type='MultiScaleFlipAug3D',
        # Not applied as a resize here (no Resize inside transforms); H/W come
        # from FixedScaleImageMultiViewImage + Pad. Kept for API compatibility.
        img_scale=(800, 450),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='DefaultFormatBundle3D',
                class_names=class_names,
                with_label=False),
            dict(type='Collect3D', keys=['img'])
        ])
]

# Ensure the base config uses our overridden pipelines.
data = dict(
    train=dict(
        dataset=dict(pipeline=train_pipeline),
    ),
    val=dict(pipeline=test_pipeline),
    test=dict(pipeline=test_pipeline),
)

evaluation = dict(interval=2, pipeline=test_pipeline)

