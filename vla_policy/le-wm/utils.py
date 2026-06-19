import numpy as np
import torch
from pathlib import Path
from stable_pretraining import data as dt
from lightning.pytorch.callbacks import Callback

def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    imagenet_stats = dt.dataset_stats.ImageNet
    # 仅保留图像标准化（减均值除方差），直接返回！
    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    
    # 删掉了充满 Bug 且多余的 Resize 和 Compose
    return to_image


def get_column_normalizer(dataset, source: str, target: str, save_dir: str = None):
    """
    计算数据集的统计量。
    针对 action 字段，将其计算得到的原始均值和方差序列化保存，供下游 VLA 模型显式数值桥接使用。
    """
    col_data = dataset.get_col_data(source)
    data = torch.from_numpy(np.array(col_data))
    data = data[~torch.isnan(data).any(dim=1)]
    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clone()

    # 🌟 持久化 LeWM 的动作归一化统计量
    if source == "action" and save_dir is not None:
        save_path = Path(save_dir) / "lewm_action_norm_stats.pt"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"mean": mean, "std": std}, save_path)
        print(f"💾 [Normalization] Saved LeWM Action Norm Stats to {save_path}")

    def norm_fn(x):
        return ((x - mean) / (std + 1e-6)).float()

    return dt.transforms.WrapTorchTransform(norm_fn, source=source, target=target)

class ModelObjectCallBack(Callback):
    """Callback to pickle model object after each epoch."""

    def __init__(self, dirpath, filename="model_object", epoch_interval: int = 1):
        super().__init__()
        self.dirpath = Path(dirpath)
        self.filename = filename
        self.epoch_interval = epoch_interval

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        output_path = (
            self.dirpath
            / f"{self.filename}_epoch_{trainer.current_epoch + 1}_object.ckpt"
        )

        if trainer.is_global_zero:
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._dump_model(pl_module.model, output_path)

            # save final epoch
            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._dump_model(pl_module.model, output_path)

    def _dump_model(self, model, path):
        try:
            torch.save(model, path)
        except Exception as e:
            print(f"Error saving model object: {e}")