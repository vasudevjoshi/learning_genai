from dotenv import load_dotenv
load_dotenv()
import os

from langchain_community.document_loaders import CSVLoader
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_chroma import Chroma

loader = CSVLoader(file_path='cosmetic_p.csv', encoding='utf-8')
documents = loader.load()

# Using Hugging Face Inference API
embeddings = HuggingFaceEndpointEmbeddings(
    huggingfacehub_api_token=os.environ.get("HUGGINGFACEHUB_API_TOKEN"),
    model="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma.from_documents(
    documents,
    embeddings,
    collection_name="cosmetics",
    persist_directory="./chroma_db"
)
print("Vector store created successfully using Hugging Face embeddings.")

# 1. Show an example embedding vector
sample_text = "Moisturizer for dry skin"
vector = embeddings.embed_query(sample_text)
print(f"\nSample embedding vector for '{sample_text}' (first 5 dimensions):")
print(vector[:5])
print(f"Total dimensions: {len(vector)}")

# 2. Show an example retrieval
print(f"\nPerforming similarity search for: '{sample_text}'")
results = vector_store.similarity_search(sample_text, k=2)
for i, res in enumerate(results):
    print(f"\nResult {i+1}:")
    print(res.page_content)