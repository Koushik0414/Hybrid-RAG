# config.py

# General
VERBOSE = True

# Chunking
CHUNK_SIZE = 150
CHUNK_OVERLAP = 20

# Dense Retriever
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
FAISS_INDEX_TYPE = "flat"   # "flat" or "ivf"
FAISS_NLIST = 100

# Retrieval
TOP_K_RETRIEVE = 5
TOP_K_RERANK = 3
RRF_K = 60

# LLM
LLM_PROVIDER = "mock"   # use "mock" for now
LLM_MODEL = "gpt-3.5-turbo"
OPENAI_API_KEY = ""
MAX_TOKENS = 256
TEMPERATURE = 0.2

# Evaluation
EVAL_K = 5