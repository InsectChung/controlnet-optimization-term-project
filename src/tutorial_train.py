import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from tutorial_dataset import MyDataset
from cldm.logger import ImageLogger
from cldm.model import create_model, load_state_dict
from pytorch_lightning.callbacks import ModelCheckpoint
import os
import shutil


# =========================
# 參數配置
# =========================

# 初始 ControlNet 權重
drive_resume_path = "./models/control_sd15_ini.ckpt"
local_resume_path = "/content/control_sd15_ini.ckpt"

# 資料路徑
target_data_path = "/content/fill50k"

# 訓練超參數
batch_size = 4
logger_freq = 300
learning_rate = 1e-5

# ControlNet 設定
sd_locked = True
only_mid_control = False

# 訓練步數
# 第一次建議先設 1000 測試
# 確認正常後再改成 12500
max_steps = 12500

# checkpoint 設定
local_checkpoint_dir = "/content/checkpoints"
final_drive_ckpt_path = "/content/drive/MyDrive/controlnet-fill50k-train90-final.ckpt"


def main():
    # =========================
    # 0. 路徑檢查
    # =========================

    if not os.path.exists(target_data_path):
        print(f"❌ 錯誤：找不到資料夾 {target_data_path}")
        print("請確認 fill50k 已解壓縮到 /content/fill50k")
        return

    prompt_path = os.path.join(target_data_path, "prompt.json")
    if not os.path.exists(prompt_path):
        print(f"❌ 錯誤：找不到 {prompt_path}")
        return

    os.makedirs(local_checkpoint_dir, exist_ok=True)

    # =========================
    # 1. 環境設定
    # =========================

    torch.set_float32_matmul_precision("high")
    torch.cuda.empty_cache()

    # =========================
    # 2. 將初始模型複製到 Colab 本機
    # =========================

    if not os.path.exists(local_resume_path):
        print(">>> 正在將初始模型複製到 Colab 本機空間，避免 Google Drive I/O 問題...")

        try:
            shutil.copy(drive_resume_path, local_resume_path)
            print(f"✅ 初始模型複製完成：{local_resume_path}")

        except Exception as e:
            print(f"❌ 複製模型失敗，請確認 {drive_resume_path} 是否存在。")
            print(f"錯誤：{e}")
            return
    else:
        print(f"✅ 已找到本機初始模型：{local_resume_path}")

    # =========================
    # 3. 載入 ControlNet 模型
    # =========================

    print(">>> 正在建立 ControlNet 模型...")

    model = create_model("./models/cldm_v15.yaml").cpu()

    model.load_state_dict(
        load_state_dict(local_resume_path, location="cpu"),
        strict=False
    )

    model.learning_rate = learning_rate
    model.sd_locked = sd_locked
    model.only_mid_control = only_mid_control

    # 解凍 ControlNet 分支
    for param in model.control_model.parameters():
        param.requires_grad = True

    print("✅ 模型載入完成。")
    print(f">>> sd_locked = {sd_locked}")
    print(f">>> only_mid_control = {only_mid_control}")
    print(">>> ControlNet 分支已解凍。")

    # =========================
    # 4. 資料讀取
    # =========================

    try:
        train_dataset = MyDataset(split="train")
        val_dataset = MyDataset(split="val")
        test_dataset = MyDataset(split="test")

        train_loader = DataLoader(
            train_dataset,
            num_workers=4,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True
        )

        print(f"✅ train set：{len(train_dataset)} 張")
        print(f"✅ val set：{len(val_dataset)} 張")
        print(f"✅ test set：{len(test_dataset)} 張")
        print(">>> 注意：訓練時只會使用 train set。val/test 保留給後續最佳化與最終評估。")

    except Exception as e:
        print(f"❌ 初始化 Dataset 失敗，請檢查 tutorial_dataset.py。")
        print(f"錯誤：{e}")
        return

    # =========================
    # 5. Logger 與 Checkpoint
    # =========================

    logger = ImageLogger(batch_frequency=logger_freq)

    checkpoint_callback = ModelCheckpoint(
        dirpath=local_checkpoint_dir,
        filename="controlnet-fill50k-train90-latest",
        save_top_k=1,
        monitor="global_step",
        mode="max",
        save_weights_only=True,
        every_n_train_steps=1000
    )

    # =========================
    # 6. Trainer 設定
    # =========================

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        precision="bf16",
        accumulate_grad_batches=4,
        callbacks=[logger, checkpoint_callback],
        max_steps=max_steps,
        log_every_n_steps=10
    )

    # =========================
    # 7. 開始訓練
    # =========================

    try:
        print(">>> 訓練開始！")
        print(f">>> max_steps = {max_steps}")
        print(f">>> batch_size = {batch_size}")
        print(f">>> accumulate_grad_batches = 4")
        print(f">>> effective batch size = {batch_size * 4}")

        trainer.fit(
            model=model,
            train_dataloaders=train_loader
        )

        print(">>> 🎉 訓練結束，準備將 checkpoint 複製到 Google Drive...")

        source_file = os.path.join(
            local_checkpoint_dir,
            "controlnet-fill50k-train90-latest.ckpt"
        )

        if os.path.exists(source_file):
            shutil.copy(source_file, final_drive_ckpt_path)
            print(f"✅ 最終模型已複製到 Google Drive：{final_drive_ckpt_path}")
        else:
            print(f"⚠️ 找不到本機 checkpoint：{source_file}")
            print("請手動檢查 /content/checkpoints/ 資料夾。")

    except Exception as e:
        print(f">>> 訓練中斷，錯誤原因：{e}")


if __name__ == "__main__":
    main()