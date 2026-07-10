import logging
import os
import torch
import jax
import numpy as np


import openpi.training.config as _config
import openpi.training.data_loader as _data
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models import tokenizer as _tokenizer

def main():
    logging.basicConfig(level=logging.INFO)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    

    config_name = "pi05_fr_gripper"
    logging.info(f"🚀 Loading config: {config_name}")
    config = _config.get_config(config_name)
    
    # Drop prompts to train unconditional behavior.
    config = _config.TrainConfig(
        **{**config.__dict__, "batch_size": 8, "num_workers": 0}
    )


    logging.info("📦 Initializing DataLoader...")
    loader = _data.create_data_loader(config, framework="pytorch", shuffle=True)
    observation, actions = next(iter(loader))
    
    observation = jax.tree.map(lambda x: torch.tensor(np.array(x)).detach().clone().to(device), observation)
    actions = torch.tensor(np.array(actions), dtype=torch.float32, device=device).detach().clone()
    bsize = actions.shape[0]
    
    logging.info(f"✅ Batch loaded! Batch size: {bsize}")


    logging.info("🧠 Initializing PI0Pytorch Model Architecture...")
    model = PI0Pytorch(config.model).to(device)
    model.eval()

    logging.info("📖 Initializing PaliGemma Tokenizer for Decoding...")
    tokenizer = _tokenizer.PaligemmaTokenizer()


    with torch.no_grad():
        logging.info("🔍 Running Preprocessing (Tokenization & Padding)...")

        images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=True)


    decoded_texts = []
    for i in range(bsize):
        raw_token_list = lang_tokens[i].cpu().tolist()
        # Filter padding tokens.
        valid_token_list = [t for t in raw_token_list if t != 0]
        decoded_text = tokenizer._tokenizer.decode(valid_token_list)
        decoded_texts.append(decoded_text)

    # =================================================================

    # =================================================================
    print("\n" + "="*80)
    print("🎯 RECAP ADVANTAGE PROMPT INJECTION VERIFICATION REPORT")
    print("="*80)
    
    print(f"\n🗣️ [lang_tokens] (Language Inputs for Batch Size {bsize})")
    print(f"  Shape: {lang_tokens.shape}\n")

    advantage_count = 0
    dropout_count = 0

    for i, text in enumerate(decoded_texts):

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