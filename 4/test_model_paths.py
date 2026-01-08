import os
import sys

# Add the current directory to the path
sys.path.append('.')

# Import the find_hf_local_path function
from models import find_hf_local_path

# Test with the actual model names
embedding_model_name = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
generation_model_name = 'Qwen/Qwen2.5-0.5B'
cache_dir = './hf_cache'

def test_model_path(model_name, description):
    print(f"\n=== Testing {description} Path ===")
    print(f"Model Name: {model_name}")
    print(f"Cache Dir: {cache_dir}")
    
    try:
        path = find_hf_local_path(model_name, cache_dir)
        if path:
            print(f"✅ Found path: {path}")
            # Check if the path exists and has files
            if os.path.exists(path) and os.listdir(path):
                print(f"✅ Path exists and contains {len(os.listdir(path))} files")
                # List some key files
                files = os.listdir(path)
                key_files = ['model.safetensors', 'tokenizer.json', 'config.json']
                for key_file in key_files:
                    if key_file in files:
                        print(f"   ✅ Found: {key_file}")
                    else:
                        print(f"   ❌ Missing: {key_file}")
                return True
            else:
                print(f"❌ Path exists but is empty: {path}")
                return False
        else:
            print("❌ Could not find model path")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("Testing model path detection functionality...")
    
    # Test both models
    embedding_success = test_model_path(embedding_model_name, "Embedding Model")
    generation_success = test_model_path(generation_model_name, "Generation Model")
    
    print("\n=== Summary ===")
    print(f"Embedding Model Path: {'✅ Valid' if embedding_success else '❌ Invalid'}")
    print(f"Generation Model Path: {'✅ Valid' if generation_success else '❌ Invalid'}")