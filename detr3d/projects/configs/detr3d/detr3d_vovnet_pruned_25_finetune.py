_base_ = ['./detr3d_vovnet_gridmask_det_final_trainval_cbgs.py']

plugin = True
plugin_dir = 'projects/mmdet3d_plugin/'
workflow = [('train', 1)]
dist_params = dict(backend='nccl')
checkpoint_config = dict(interval=1)
log_config = dict(
    interval=50,
    hooks=[dict(type='TextLoggerHook')],
)
resume_from = None
auto_resume = False

model = dict(
    pts_bbox_head=dict(
        transformer=dict(
            decoder=dict(
                num_layers=4,
                transformerlayers=dict(
                    feedforward_channels=384,
                ),
            ),
        ),
    ),
)
