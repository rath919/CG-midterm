from pathlib import PosixPath
from rfstudio.engine.train import TrainTask
from rfstudio.data.dataset import RelightDataset
from rfstudio.data.dataparser.syn4relight_dataparser import Syn4RelightDataparser
from rfstudio.model.geosplat_mc import GeoSplatterMC
from rfstudio.model.geosplat import GaussianField
from rfstudio.model.components.encoding import HashEncoding
from rfstudio.nn.mlp import MLP
from rfstudio.engine.experiment import Experiment
from rfstudio.trainer.geosplat_mc_trainer import GeoSplatMCTrainer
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
    model = GeoSplatterMC(
        load = PosixPath('exports/s4r_hotdog.pkl'),
        background_color = 'white',
        smooth_type = 'jitter',
        field = GaussianField(
            kd_enc = HashEncoding(
                mlp = MLP(
                    layers = [-1, 32, 32, 3],
                    skip_connections = [],
                    activation = 'sigmoid',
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
            ),
            occ_enc = HashEncoding(
                mlp = MLP(
                    layers = [-1, 32, 32, 6],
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
            ),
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
            ),
            z_enc = HashEncoding(
                mlp = MLP(
                    layers = [-1, 32, 1],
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
        )
    ),
    experiment = Experiment(
        name = 'geosplat_mc',
        output_dir = PosixPath('outputs'),
        timestamp = 's4r_hotdog'
    ),
    trainer = GeoSplatMCTrainer(
        num_steps = 500,
        num_steps_per_vis = None,
        num_steps_per_val = 25,
        num_steps_per_save = None,
        full_test_after_train = False,
        hold_after_train = False,
        batch_size = 2,
        mixed_precision = False,
        detect_anomaly = False,
        num_accums_per_batch = 1,
        cov3d_lr = 0.003,
        geometry_lr = 0.003,
        appearance_lr = 0.01,
        light_lr = 0.01,
        base_decay = 800,
        base_eps = 1e-15,
        sdf_reg_begin = 0.2,
        sdf_reg_end = 0.01,
        sdf_reg_decay = 500,
        kd_grad_reg_begin = 0.03,
        kd_grad_reg_end = 0.03,
        kd_grad_reg_decay = 250,
        kd_regualr_perturb_std = 0.01,
        ks_grad_reg_begin = 0.03,
        ks_grad_reg_end = 0.03,
        ks_grad_reg_decay = 250,
        ks_regualr_perturb_std = 0.01,
        normal_grad_reg_begin = 0.03,
        normal_grad_reg_end = 0.03,
        normal_grad_reg_decay = 0,
        use_mask_loss = True,
        visual_mode = 'default'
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
