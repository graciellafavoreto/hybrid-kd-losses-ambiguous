# Shared configuration and constants for teachers and students
EXPERIMENT = 'ambiguous'  # 'strict' or 'ambiguous'

EXPERIMENTS = {
    'strict': {'benign': ('<=', 2.5), 'malign': ('>=', 3.5)},  # 2.5 < x < 3.5
    'ambiguous': {'benign': ('<=', 3),   'malign': ('>',  3)},   
}

_b, _m = EXPERIMENTS[EXPERIMENT]['benign'], EXPERIMENTS[EXPERIMENT]['malign']
EXPERIMENT_DESC = (f"EXPERIMENT = {EXPERIMENT} | "
                   f"benign: median {_b[0]} {_b[1]} | malignant: median {_m[0]} {_m[1]}")

BASE_PATH = 'preprocessing_crop_3slices128'
SHARED_SPLIT_PATH = f'{BASE_PATH}/split_shared.json' #fixed for all experiments
TEACHER_DIR = f'checkpoints_teachers_{EXPERIMENT}_AUC'
CKPT_DIR    = f'checkpoints_students_{EXPERIMENT}_AUC'

SEED = 42

# Student Training Configuration
EPOCHS = 100
LR = 1e-4
PATIENCE = 12
BATCH = 16

TEMPERATURES = [4, 10, 30]
ALPHA = [0.25, 0.5, 0.8]
FOCAL_GAMMA = 2.0

TEACHERS = {
    'resnet50': 'resnet50',
    'densenet121': 'densenet121',
    'vit_small': 'vit_small_patch16_224',
    'swin_transformer': 'swin_base_patch4_window7_224',
    'maxvit_tiny': 'maxvit_tiny_tf_224',
}

STUDENTS = {
    'mobilenetv2': 'mobilenetv2_100',
}

LOSS_VARIANTS = ['classic', 'kl_mse', 'kl_focal', 'kl_mse_focal']
VARIANT_LABEL = {
    'classic': 'D_L (KL)',
    'kl_mse': 'D_L1 (KL+MSE)',
    'kl_focal': 'D_L2 (KL+Focal)',
    'kl_mse_focal': 'D_L3 (KL+MSE+Focal)',
}