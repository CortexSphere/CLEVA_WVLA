import logging
import os
import torch
import jax
import numpy as np

# 导入 OpenPI 组件
import openpi.training.config as _config
import openpi.training.data_loader as _data
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models import tokenizer as _tokenizer

def main():
    logging.basicConfig(level=logging.INFO)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 1. 强制加载目标配置 (pi05_fr_gripper)
    config_name = "pi05_fr_gripper"
    logging.info(f"🚀 Loading config: {config_name}")
    config = _config.get_config(config_name)
    
    # 调大 batch_size 以便覆盖 30% Dropout 的随机情况，确保能同时看到保留和丢弃的样本
    config = _config.TrainConfig(
        **{**config.__dict__, "batch_size": 8, "num_workers": 0}
    )

    # 2. 构建 DataLoader 并抓取 1 个 Batch
    logging.info("📦 Initializing DataLoader...")
    loader = _data.create_data_loader(config, framework="pytorch", shuffle=True)
    observation, actions = next(iter(loader))
    
    observation = jax.tree.map(lambda x: torch.tensor(np.array(x)).detach().clone().to(device), observation)
    actions = torch.tensor(np.array(actions), dtype=torch.float32, device=device).detach().clone()
    bsize = actions.shape[0]
    
    logging.info(f"✅ Batch loaded! Batch size: {bsize}")

    # 3. 初始化模型与 Tokenizer
    logging.info("🧠 Initializing PI0Pytorch Model Architecture...")
    model = PI0Pytorch(config.model).to(device)
    model.eval()

    logging.info("📖 Initializing PaliGemma Tokenizer for Decoding...")
    tokenizer = _tokenizer.PaligemmaTokenizer()

    # 4. 手动执行 Forward 的预处理阶段以获取 Tokens
    with torch.no_grad():
        logging.info("🔍 Running Preprocessing (Tokenization & Padding)...")
        # 这一步内部会将字典中的 tokenized_prompt 转换为模型可读的张量
        images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=True)

    # 5. 遍历 Batch 解码语言 Tokens
    decoded_texts = []
    for i in range(bsize):
        raw_token_list = lang_tokens[i].cpu().tolist()
        # 过滤掉 padding token (PaliGemma/Gemma 默认 pad_token_id 通常为 0)
        valid_token_list = [t for t in raw_token_list if t != 0]
        decoded_text = tokenizer._tokenizer.decode(valid_token_list)
        decoded_texts.append(decoded_text)

    # =================================================================
    # 6. 打印终极验证报告
    # =================================================================
    print("\n" + "="*80)
    print("🎯 RECAP ADVANTAGE PROMPT INJECTION VERIFICATION REPORT")
    print("="*80)
    
    print(f"\n🗣️ [lang_tokens] (Language Inputs for Batch Size {bsize})")
    print(f"  Shape: {lang_tokens.shape}\n")

    advantage_count = 0
    dropout_count = 0

    for i, text in enumerate(decoded_texts):
        # 探测是否包含 Advantage 关键字
        has_adv = "Advantage:" in text
        
        if has_adv:
            advantage_count += 1
            status = "✅ INJECTED"
        else:
            dropout_count += 1
            status = "⚠️ DROPPED (Expected ~30% chance)"

        print(f"  [Sample {i}] {status}")
        print(f"  Decoded Text: \"{text}\"\n")

    print("-" * 80)
    print(f"📊 Dropout Distribution Summary:")
    print(f"  Total Samples Tested  : {bsize}")
    print(f"  Advantage Retained    : {advantage_count} (Expected ~70%)")
    print(f"  Advantage Dropped out : {dropout_count} (Expected ~30%)")
    
    if advantage_count > 0:
        print("\n🎉 SUCCESS! The RECAP Advantage prompt logic is fully functional in the DataLoader pipeline!")
    else:
        print("\n⚠️ WARNING: No Advantage prompts found. Please check if your parquet files have the 'advantage_indicator' column.")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()