import os
import sys
import time

# Add the current directory to the path
sys.path.append('.')

# Set cache directory
os.environ['HF_HOME'] = './hf_cache'

from models import load_generation_model

def test_generation_model():
    print("\n=== Testing Generation Model Loading Only ===")
    print(f"HF_HOME: {os.environ['HF_HOME']}")
    
    start_time = time.time()
    
    try:
        print("Starting to load generation model...")
        generation_model, tokenizer = load_generation_model()
        
        end_time = time.time()
        print(f"Model loading completed in {end_time - start_time:.2f} seconds")
        
        if generation_model and tokenizer:
            print("✅ Generation model loaded successfully!")
            return True
        else:
            print("❌ Generation model failed to load!")
            return False
    except Exception as e:
        end_time = time.time()
        print(f"❌ Error loading generation model: {e}")
        print(f"Error occurred after {end_time - start_time:.2f} seconds")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_generation_model()