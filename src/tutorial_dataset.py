import json
import cv2
import numpy as np
import os
from torch.utils.data import Dataset


class MyDataset(Dataset):
    def __init__(
        self,
        split="train",
        base_path="/content/drive/MyDrive/ControlNet-main/training/fill50k",
        train_ratio=0.9,
        val_ratio=0.05,
        seed=42,
        max_items=None
    ):
        """
        Fill50K Dataset for ControlNet training / validation / testing.

        split:
            "train"：用來訓練 ControlNet
            "val"：用來給最佳化演算法搜尋推論參數
            "test"：用來做最後公平評估

        base_path:
            fill50k 資料夾位置，裡面應包含：
            - prompt.json
            - source/
            - target/

        train_ratio:
            訓練集比例，預設 90%

        val_ratio:
            驗證集比例，預設 5%

        剩下的資料會自動作為 test set。
        """

        assert split in ["train", "val", "test"], "split must be 'train', 'val', or 'test'"

        self.base_path = base_path
        self.split = split

        prompt_path = os.path.join(self.base_path, "prompt.json")

        if not os.path.exists(prompt_path):
            raise FileNotFoundError(f"找不到 prompt.json：{prompt_path}")

        all_data = []

        with open(prompt_path, "rt", encoding="utf-8") as f:
            for line in f:
                all_data.append(json.loads(line))

        if len(all_data) == 0:
            raise RuntimeError("prompt.json 裡面沒有讀到任何資料。")

        # 固定 seed，確保每次 train / val / test 切分完全一致
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(all_data))

        n_total = len(all_data)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]

        if split == "train":
            selected_indices = train_indices
        elif split == "val":
            selected_indices = val_indices
        else:
            selected_indices = test_indices

        if max_items is not None:
            selected_indices = selected_indices[:max_items]

        self.data = [all_data[i] for i in selected_indices]

        print(f">>> 已載入 {split} set，共 {len(self.data)} 筆資料。")
        print(f">>> fill50k total={n_total}, train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        source_filename = item["source"]
        target_filename = item["target"]
        prompt = item["prompt"]

        source_path = os.path.join(self.base_path, source_filename)
        target_path = os.path.join(self.base_path, target_filename)

        source = cv2.imread(source_path)
        target = cv2.imread(target_path)

        # 重新訓練時不建議用黑圖替代，否則會污染訓練資料
        if source is None:
            raise FileNotFoundError(f"讀取 source image 失敗：{source_path}")

        if target is None:
            raise FileNotFoundError(f"讀取 target image 失敗：{target_path}")

        # OpenCV 讀進來是 BGR，ControlNet 使用 RGB
        source = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
        target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)

        # 保險處理：確保大小為 512 x 512
        if source.shape[:2] != (512, 512):
            source = cv2.resize(source, (512, 512), interpolation=cv2.INTER_AREA)

        if target.shape[:2] != (512, 512):
            target = cv2.resize(target, (512, 512), interpolation=cv2.INTER_AREA)

        # hint / source image 給 ControlNet control branch
        # 數值範圍：0 ~ 1
        source = source.astype(np.float32) / 255.0

        # jpg / target image 給 diffusion model
        # 數值範圍：-1 ~ 1
        target = (target.astype(np.float32) / 127.5) - 1.0

        return dict(
            jpg=target,
            txt=prompt,
            hint=source
        )