import os
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Add import for config to access model paths
import config


def find_hf_local_path(model_name, cache_dir):
    """Finds the local path of a Hugging Face model in the default cache directory structure."""
    try:
        # Convert model name to Hugging Face cache directory format
        model_dir_name = f"models--{model_name.replace('/', '--')}"
        
        # Check both direct cache directory and hub subdirectory (different models may use different paths)
        possible_cache_paths = [
            os.path.join(cache_dir, model_dir_name),  # Direct in cache dir (like embedding models)
            os.path.join(cache_dir, 'hub', model_dir_name)  # Inside hub subdir (like generation models)
        ]
        
        for model_dir in possible_cache_paths:
            if os.path.exists(model_dir):
                # Look for snapshots directory
                snapshots_dir = os.path.join(model_dir, 'snapshots')
                if os.path.exists(snapshots_dir):
                    # Get all snapshot directories
                    snapshots = os.listdir(snapshots_dir)
                    if snapshots:
                        # Use the first snapshot (usually there's only one)
                        snapshot_dir = os.path.join(snapshots_dir, snapshots[0])
                        if os.path.exists(snapshot_dir) and os.listdir(snapshot_dir):
                            return snapshot_dir
        return None
    except Exception as e:
        print(f"Error finding local Hugging Face path: {e}")
        return None


def load_embedding_model():
    """Loads the sentence transformer model from local cache if available, otherwise downloads from Hugging Face."""
    
    # Set HF_HOME environment variable
    os.environ['HF_HOME'] = config.HF_CACHE_DIR
    print(f"HF_HOME set to: {os.environ['HF_HOME']}")
    
    # Try local cache first
    model_name = config.EMBEDDING_MODEL_NAME
    
    # First check the custom local path
    custom_local_path = config.EMBEDDING_LOCAL_PATH
    print(f"Checking custom local cache at: {custom_local_path}...")
    
    try:
        # Check custom local path first
        if os.path.exists(custom_local_path) and os.listdir(custom_local_path):
            print(f"Loading embedding model from custom local cache: {custom_local_path}...")
            model = SentenceTransformer(custom_local_path)
            print("✅ Embedding model loaded from custom local cache.")
            return model
        else:
            # Check Hugging Face default cache structure
            print(f"Custom local cache not found or empty at: {custom_local_path}")
            hf_local_path = find_hf_local_path(model_name, config.HF_CACHE_DIR)
            
            if hf_local_path:
                print(f"Found Hugging Face default cache at: {hf_local_path}...")
                print(f"Loading embedding model from Hugging Face default cache...")
                model = SentenceTransformer(hf_local_path)
                print("✅ Embedding model loaded from Hugging Face default cache.")
                return model
            else:
                print(f"No local cache found for model: {model_name}")
                print(f"Downloading and loading embedding model from Hugging Face: {model_name}...")
                
                # Download and cache the model
                model = SentenceTransformer(model_name, cache_folder=config.HF_CACHE_DIR)
                
                print("✅ Embedding model downloaded and cached successfully.")
                return model
                
    except Exception as e:
        print(f"❌ Failed to load embedding model: {e}")
        print(f"❌ Full error details: {type(e).__name__}: {str(e)}")
        print("⚠️ Ensure the model path is correct and contains all necessary files.")
        return None


def load_generation_model():
    """Loads the Hugging Face generative model and tokenizer from local cache if available, otherwise downloads from Hugging Face."""
    
    # Set HF_HOME environment variable
    os.environ['HF_HOME'] = config.HF_CACHE_DIR
    print(f"HF_HOME set to: {os.environ['HF_HOME']}")
    
    # Try local cache first
    model_name = config.GENERATION_MODEL_NAME
    
    # First check the custom local path
    custom_local_path = config.GENERATION_LOCAL_PATH
    print(f"Checking custom local cache at: {custom_local_path}...")
    
    try:
        # Check custom local path first
        if os.path.exists(custom_local_path) and os.listdir(custom_local_path):
            print(f"Loading generation model from custom local cache: {custom_local_path}...")
            
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(custom_local_path, trust_remote_code=True)
            print("✅ Tokenizer loaded from custom local cache.")
            
            # Load model
            model = AutoModelForCausalLM.from_pretrained(
                custom_local_path,
                trust_remote_code=True,
                device_map="cpu",  # Force CPU to ensure compatibility
                dtype=torch.float32,  # Use float32 for CPU compatibility
            )
            print("✅ Generation model loaded from custom local cache.")
            
        else:
            # Check Hugging Face default cache structure
            print(f"Custom local cache not found or empty at: {custom_local_path}")
            hf_local_path = find_hf_local_path(model_name, config.HF_CACHE_DIR)
            
            if hf_local_path:
                print(f"Found Hugging Face default cache at: {hf_local_path}...")
                print(f"Loading generation model from Hugging Face default cache...")
                
                # Load tokenizer
                tokenizer = AutoTokenizer.from_pretrained(hf_local_path, trust_remote_code=True)
                print("✅ Tokenizer loaded from Hugging Face default cache.")
                
                # Load model
                model = AutoModelForCausalLM.from_pretrained(
                    hf_local_path,
                    trust_remote_code=True,
                    device_map="cpu",  # Force CPU to ensure compatibility
                    dtype=torch.float32,  # Use float32 for CPU compatibility
                )
                print("✅ Generation model loaded from Hugging Face default cache.")
                
            else:
                print(f"No local cache found for model: {model_name}")
                print(f"Downloading and loading generation model from Hugging Face: {model_name}...")
                
                # Download and cache the model
                tokenizer = AutoTokenizer.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                    cache_dir=config.HF_CACHE_DIR
                )
                print("✅ Tokenizer downloaded and cached.")
                
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                    device_map="cpu",  # Force CPU to ensure compatibility
                    dtype=torch.float32,  # Use float32 for CPU compatibility
                    cache_dir=config.HF_CACHE_DIR
                )
                print("✅ Generation model downloaded and cached.")
                
                # Save to local path for future use
                print(f"Saving model and tokenizer to custom local cache at: {custom_local_path}...")
                tokenizer.save_pretrained(custom_local_path)
                model.save_pretrained(custom_local_path)
                print("✅ Model and tokenizer saved to custom local cache.")
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print("✅ Generation model and tokenizer loaded successfully.")
        return model, tokenizer
        
    except Exception as e:
        print(f"❌ Failed to load generation model: {e}")
        print(f"❌ Full error details: {type(e).__name__}: {str(e)}")
        print("⚠️ Ensure the model path is correct and contains all necessary files.")
        return None, None 