import os

# Milvus Lite Configuration
MILVUS_LITE_DATA_PATH = "./milvus_lite_data.db" # Path to store Milvus Lite data

# ChromaDB Configuration
CHROMA_PERSIST_DIRECTORY = "./chroma_data" # Path to store ChromaDB data
COLLECTION_NAME = "medical_rag_lite" # Shared collection name for both databases

# Vector Store Type: "milvus" or "chromadb"
VECTOR_STORE_TYPE = "chromadb"

# Data Configuration
DATA_FILE = "./data/processed_data_cleaned.json"

# Model Configuration with multilingual support
# 使用支持中文的多语言模型替代英文模型

# Local cache directory
HF_CACHE_DIR = './hf_cache'  # Local cache directory for Hugging Face models

# Model names (Hugging Face or local path)

# Embedding Model Configuration
# 实际存在的本地模型是paraphrase-multilingual-MiniLM-L12-v2，而不是all-MiniLM-L6-v2
EMBEDDING_MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'  # 与本地缓存匹配的模型名称
EMBEDDING_LOCAL_PATH = os.path.join(HF_CACHE_DIR, 'models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2', 'snapshots', '86741b4e3f5cb7765a600d3a3d55a0f6a6cb443d')  # 实际本地缓存路径

# Generation Model Configuration
GENERATION_MODEL_NAME = 'Qwen/Qwen2.5-0.5B'  # Hugging Face official model name
GENERATION_LOCAL_PATH = os.path.join(HF_CACHE_DIR, 'models--Qwen--Qwen2.5-0.5B')  # Hugging Face默认缓存路径格式

EMBEDDING_DIM = 384 # 对于multilingual-MiniLM-L12-v2，嵌入维度实际是384

# Indexing and Search Parameters
MAX_ARTICLES_TO_INDEX = 500
TOP_K = 3
# Milvus index parameters (adjust based on data size and needs)
INDEX_METRIC_TYPE = "L2" # Or "IP"
INDEX_TYPE = "IVF_FLAT"  # Milvus Lite 支持的索引类型
# HNSW index params (adjust as needed)
INDEX_PARAMS = {"nlist": 128}
# HNSW search params (adjust as needed)
SEARCH_PARAMS = {"nprobe": 16}

# Generation Parameters
MAX_NEW_TOKENS_GEN = 512
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.1

# Global map to store document content (populated during indexing)
# Key: document ID (int), Value: dict {'title': str, 'abstract': str, 'content': str}
id_to_doc_map = {} 