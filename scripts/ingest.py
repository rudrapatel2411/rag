import json
import sys
import os
# Adjusting python path so we can run this from root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.chunking import chunk_document
from app.vectorstore import insert_chunks

def ingest(input_file="data/knowledge_base.json", strategy="recursive"):
    print(f"Loading data from {input_file}...")
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Please run load_dataset.py first.")
        return
        
    with open(input_file, "r", encoding="utf-8") as f:
        samples = json.load(f)
        
    all_chunks = []
    print(f"Chunking {len(samples)} documents using {strategy} strategy...")
    for doc in samples:
        content = doc.get("content", "")
        source = doc.get("source", "unknown")
        
        chunks = chunk_document(content, source, strategy=strategy)
        all_chunks.extend(chunks)
        
    print(f"Generated {len(all_chunks)} chunks total.")
    
    # Insert in batches to avoid payload too large errors
    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i+batch_size]
        print(f"Inserting batch {i//batch_size + 1}/{(len(all_chunks)-1)//batch_size + 1}...")
        insert_chunks(batch)
        
    print("Ingestion complete!")

if __name__ == "__main__":
    # You can change the strategy to 'fixed' or 'semantic' here
    ingest(strategy="recursive")
