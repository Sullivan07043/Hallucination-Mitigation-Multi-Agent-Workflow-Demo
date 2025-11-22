#!/usr/bin/env python3
"""Quick test script to verify Llama-3 model loading"""

import os
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def test_model_loading():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Try the correct model name
    model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
    local_path = "./models/Meta-Llama-3-8B-Instruct"
    
    print(f"\nTesting model: {model_name}")
    print(f"Local path: {local_path}")
    
    # Check if local model exists
    if os.path.exists(local_path) and os.path.exists(os.path.join(local_path, "config.json")):
        print(f"✓ Found local model at {local_path}")
        actual_path = local_path
    else:
        print(f"→ Model not found locally, trying to load from HuggingFace...")
        print(f"→ Make sure you've run 'huggingface-cli login'")
        actual_path = model_name
    
    try:
        print(f"\n→ Loading tokenizer from {actual_path}...")
        use_token = not os.path.exists(actual_path)
        tokenizer = AutoTokenizer.from_pretrained(actual_path, token=use_token)
        print(f"✓ Tokenizer loaded successfully")
        
        print(f"\n→ Loading model from {actual_path}...")
        print(f"  (This may take a while if downloading...)")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            actual_path,
            torch_dtype=dtype,
            device_map="auto" if device.type == "cuda" else None,
            low_cpu_mem_usage=True,
            token=use_token,
        )
        if device.type != "cuda":
            model = model.to(device)
        print(f"✓ Model loaded successfully")
        
        # Test generation
        print(f"\n→ Testing generation...")
        prompt = "What is 2+2? Answer:"
        inputs = tokenizer([prompt], return_tensors="pt").to(device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
        )
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"✓ Generation test successful")
        print(f"  Input: {prompt}")
        print(f"  Output: {text}")
        
        print(f"\n✓ All tests passed! Model is working correctly.")
        return True
        
    except Exception as e:
        print(f"\n✗ Error: {type(e).__name__}: {str(e)}")
        print(f"\nPossible solutions:")
        print(f"1. Run 'huggingface-cli login' and authenticate")
        print(f"2. Request access at https://huggingface.co/{model_name}")
        print(f"3. Check your internet connection")
        return False

if __name__ == "__main__":
    success = test_model_loading()
    sys.exit(0 if success else 1)

