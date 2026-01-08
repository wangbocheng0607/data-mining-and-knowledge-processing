import os
import sys

# Add the current directory to the path so we can import our modules
sys.path.append('.')

# Import the modified model loading functions
from models import load_embedding_model, load_generation_model

def test_embedding_model():
    """Test the embedding model loading."""
    print("\n=== Testing Embedding Model Loading ===")
    
    embedding_model = load_embedding_model()
    
    if embedding_model:
        print("✅ Embedding model test passed!")
        # Test a simple embedding
        sample_text = "这是一个测试句子"
        embedding = embedding_model.encode([sample_text])
        print(f"Embedding shape: {embedding.shape}")
        return True
    else:
        print("❌ Embedding model test failed!")
        return False

def test_generation_model():
    """Test the generation model loading."""
    print("\n=== Testing Generation Model Loading ===")
    
    generation_model, tokenizer = load_generation_model()
    
    if generation_model and tokenizer:
        print("✅ Generation model test passed!")
        return True
    else:
        print("❌ Generation model test failed!")
        return False

if __name__ == "__main__":
    print("Testing model loading functionality...")
    
    # Test embedding model first
    embedding_success = test_embedding_model()
    
    # Test generation model only if embedding model worked
    if embedding_success:
        generation_success = test_generation_model()
    else:
        generation_success = False
    
    print("\n=== Test Results ===")
    print(f"Embedding Model: {'✅ PASS' if embedding_success else '❌ FAIL'}")
    print(f"Generation Model: {'✅ PASS' if generation_success else '❌ FAIL'}")
    
    if embedding_success and generation_success:
        print("\n🎉 All tests passed! Model loading functionality is working correctly.")
    else:
        print("\n❌ Some tests failed. Please check the logs for more information.")
