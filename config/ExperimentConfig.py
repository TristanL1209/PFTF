import datetime
from dataclasses import asdict, dataclass


CLASS_NAMES = {
    "IP": [
        "Alfalfa", "Corn-notill", "Corn-mintill", "Corn",
        "Grass-pasture", "Grass-trees", "Grass-pasture-mowed",
        "Hay-windrowed", "Oats", "Soybean-notill", "Soybean-mintill",
        "Soybean-clean", "Wheat", "Woods",
        "Buildings-Grass-Trees-Drives", "Stone-Steel-Towers",
    ],
    "PU": [
        "Asphalt", "Meadows", "Gravel", "Trees",
        "Painted metal sheets", "Bare Soil", "Bitumen",
        "Self-Blocking Bricks", "Shadows",
    ],
    "KSC": [str(index) for index in range(1, 14)],
    "LK": [
        "Corn", "Cotton", "Sesame", "Broad-leaf soybean",
        "Narrow-leaf soybean", "Rice", "Water", "Roads and houses",
        "Mixed weed",
    ],
    "HC": [
        "Strawberry", "Grass", "Cowpea", "Red roof", "Soybean",
        "Gray roof", "Sorghum", "Plastic", "Water spinach",
        "Bare soil", "Watermelon", "Road", "Greens", "Bright",
        "Trees", "Water",
    ],
    "HH": [
        "Red roof", "Brassica chinensis", "Road",
        "Small Brassica chinensis", "Bare soil", "Lactuca sativa",
        "Cotton", "Celtuce", "Cotton firewood",
        "Film covered lettuce", "Rape", "Romaine lettuce",
        "Chinese cabbage", "Carrot", "Pakchoi", "White radish",
        "Cabbage", "Garlic sprout", "Tuber mustard", "Broad bean",
        "Brassica parachinensis", "Tree",
    ],
}


DATASETS = {
    "IP": ("Indian_pines_corrected.mat", "Indian_pines_gt.mat"),
    "PU": ("PaviaU.mat", "PaviaU_gt.mat"),
    "KSC": ("KSC.mat", "KSC_gt.mat"),
    "LK": ("WHU_Hi_LongKou.mat", "WHU_Hi_LongKou_gt.mat"),
    "HC": ("WHU_Hi_HanChuan.mat", "WHU_Hi_HanChuan_gt.mat"),
    "HH": ("WHU_Hi_HongHu.mat", "WHU_Hi_HongHu_gt.mat"),
}


@dataclass
class ExperimentConfig:
    root: str = "data"
    exp_data_path: str = "outputs"
    dataset_name: str = "IP"
    remark: str = "PFTF"
    is_save_maps: bool = True
    is_add_noise: bool = False
    is_apply_DyT: bool = False
    num_class: int = 0
    epochs: int = 100
    batch_size_train: int = 64
    bands: int = 0
    H: int = 0
    W: int = 0
    patch_size: int = 15
    learning_rate: float = 0.001
    T_max: int = 150
    pca_components: int = 0
    test_ratio: float = 0.90
    index: int = 1
    model_name: str = "PFTF"
    device: str = "cuda:0"
    mid_dim: int = 32
    svd_threshold: float = 0.99
    grid_size: int = 5

    @property
    def margin(self):
        return (self.patch_size - 1) // 2

    @property
    def class_names(self):
        return CLASS_NAMES[self.dataset_name]

    @property
    def data_files(self):
        return DATASETS[self.dataset_name]

    def to_dict(self):
        values = asdict(self)
        values["margin"] = self.margin
        values["Date time"] = datetime.datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        return values


config_list = {
    "IP": ExperimentConfig(
        dataset_name="IP", patch_size=9, is_apply_DyT=True,
        learning_rate=0.002, test_ratio=0.9, mid_dim=32,
        svd_threshold=0.995, grid_size=25,
    ),
    "PU": ExperimentConfig(
        dataset_name="PU", patch_size=15, is_apply_DyT=True,
        learning_rate=0.0009, test_ratio=0.99, mid_dim=48,
        svd_threshold=0.9995, grid_size=15,
    ),
    "KSC": ExperimentConfig(
        dataset_name="KSC", patch_size=15, is_apply_DyT=True,
        learning_rate=0.001, test_ratio=0.9, mid_dim=32,
        svd_threshold=0.999, grid_size=15,
    ),
    "LK": ExperimentConfig(
        dataset_name="LK", patch_size=15, learning_rate=0.0005,
        test_ratio=0.99, mid_dim=32, svd_threshold=0.9995,
        grid_size=40,
    ),
    "HC": ExperimentConfig(
        dataset_name="HC", patch_size=19, learning_rate=0.0009,
        test_ratio=0.99, mid_dim=48, svd_threshold=0.999,
        grid_size=40,
    ),
    "HH": ExperimentConfig(
        dataset_name="HH", patch_size=19, learning_rate=0.001,
        test_ratio=0.99, mid_dim=64, svd_threshold=0.995,
        grid_size=40,
    ),
}
