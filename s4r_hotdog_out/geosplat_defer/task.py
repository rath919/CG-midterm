from pathlib import PosixPath
from rfstudio.engine.train import TrainTask
from rfstudio.data.dataset import RelightDataset
from rfstudio.data.dataparser.syn4relight_dataparser import Syn4RelightDataparser
from rfstudio.model.geosplat_defer import GeoSplatterDefer
from rfstudio.model.components.encoding import HashEncoding
from rfstudio.nn.mlp import MLP
from rfstudio.engine.experiment import Experiment
from rfstudio.trainer.geosplat_defer_trainer import GeoSplatDeferTrainer
from rfstudio.loss.photometric_loss import SSIML1Loss
from rfstudio.visualization._optimization_visualizer import OptimizationVisualizer

dumped = TrainTask(
    seed = 1,
    cuda = 0,
    traceback_pretty = True,
    traceback_frames = 8,
    profiling = None,
    auto_breakpoint = False,
    dataset = RelightDataset(
        path = PosixPath('data/Synthetic4Relight/hotdog'),
        dataparser = Syn4RelightDataparser(
            scale_factor = None
        ),
        selector = None
    ),
    model = GeoSplatterDefer(
        load = PosixPath('exports/s4r_hotdog.mc.pkl'),
        background_color = 'white',
        gt_envmap = None,
        ks_enc = HashEncoding(
            mlp = MLP(
                layers = [-1, 32, 2],
                skip_connections = [],
                activation = 'none',
                bias = False,
                initialization = 'kaiming-uniform',
                weight_norm = False
            ),
            num_levels = 16,
            min_res = 16,
            max_res = 4096,
            log2_hashmap_size = 18,
            features_per_level = 2,
            hash_init_scale = 0.001,
            backend = 'tcnn',
            interpolation = 'linear',
            grad_scaling = 16.0
        )
    ),
    experiment = Experiment(
        name = 'geosplat_defer',
        output_dir = PosixPath('outputs'),
        timestamp = 's4r_hotdog'
    ),
    trainer = GeoSplatDeferTrainer(
        num_steps = 100,
        num_steps_per_vis = None,
        num_steps_per_val = 10,
        num_steps_per_save = None,
        full_test_after_train = False,
        hold_after_train = False,
        batch_size = 2,
        mixed_precision = False,
        detect_anomaly = False,
        num_accums_per_batch = 1,
        base_lr = 0.001,
        light_lr = 0.001,
        base_decay = 500,
        base_eps = 1e-15,
        loss = SSIML1Loss(
            data_range = 1.0,
            ssim_lambda = 0.2
        ),
        fix_material = False,
        kd_reg = 0.2,
        ks_reg = 0.05,
        normal_reg = 0.0,
        use_mask_loss = False
    ),
    viser = OptimizationVisualizer(
        center = (0, 0, 0),
        up = 'disable',
        spin_resolution = 4096,
        hfov_degree = 40,
        resolution = (800, 800),
        pitch_degree = 30,
        radius = 3.2,
        num_ease_in_step = 300,
        ease_exponent = 0.25,
        frame_begin = None,
        frame_end = None,
        num_spins = 3.0,
        num_frames_per_spin = 80
    )
)

if __name__ == '__main__':
    dumped.run()
