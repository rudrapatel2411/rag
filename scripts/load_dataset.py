import os
from datasets import load_dataset
import json

def load_msmarco_sample(num_samples=1000, output_path="data/knowledge_base.json"):
    print(f"Loading MSMARCO-XI dataset from HuggingFace...")
    # Loading the English split or specific subset (ai4bharat/MSMARCO-XI usually has multiple languages)
    # Using the train split of english by default if available, or just the default config
    try:
        # Note: the dataset might require specific config name like 'en' or similar depending on the exact dataset structure.
        # For prototype, we'll try to load the default and pick the first 'text' or 'passage' column
        dataset = load_dataset('ai4bharat/MSMARCO-XI', split=f'train[:{num_samples}]', trust_remote_code=True)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Fallback to raw text file for testing...")
        with open("data/knowledge_base.txt", "w", encoding="utf-8") as f:
            f.write("The quick brown fox jumps over the lazy dog. MSMARCO is a large dataset. We are building a RAG pipeline.")
        return

    samples = []
    print(f"Loaded {len(dataset)} records. Processing...")
    
    # MSMARCO usually has 'passage' or 'text' column, let's just inspect what's available
    cols = dataset.column_names
    content_col = 'passage' if 'passage' in cols else ('text' if 'text' in cols else cols[0])
    
    for row in dataset:
        samples.append({
            "source": f"msmarco_{row.get('id', 'unknown')}",
            "content": str(row[content_col])
        })
        
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
        
    print(f"Saved {len(samples)} samples to {output_path}")

if __name__ == "__main__":
    load_msmarco_sample(100) # load a small subset for initial testing
