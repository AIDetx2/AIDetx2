import json
import requests
import time
from pathlib import Path
from datetime import datetime

OLLAMA_URL = "http://localhost:11434/api/generate"

def generate_chunk_api(prompt: str, model: str = "llama3.2", max_tokens: int = 2048) -> str:
    """
    Generates a single chunk of text using Ollama's local API.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.8,
            "num_predict": max_tokens,
            "top_p": 0.9,
            "repeat_penalty": 1.15
        }
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=300)
        response.raise_for_status()
        
        # Handle response
        data = response.json()
        return data.get("response", "").strip()
    
    except Exception as e:
        print(f"⚠️ API Error: {e}")
        return ""

def expand_text_api(seed_text: str, text_type: str, theme: str, 
                   target_words: int = 10000, model: str = "llama3.2"):
    """
    Expand seed text to target word count using Ollama API.
    Uses continuous expansion without predefined section themes.
    """
    total_words = len(seed_text.split())
    full_text = seed_text
    
    print(f"  🧠 Expanding {total_words} words → {target_words} words using {model}...")
    
    # Calculate how many chunks we need(change this number to increase chunks/more words)
    words_per_chunk = 700
    chunks_needed = (target_words - total_words) // words_per_chunk
    
    if chunks_needed <= 0:
        print(f"  ✓ Seed already has {total_words} words, no expansion needed")
        return full_text
    
    print(f"  📝 Generating {chunks_needed} chunks of ~{words_per_chunk} words each\n")
    
    # Generate chunks by continuing the text naturally
    for chunk_num in range(chunks_needed):
        print(f"    Chunk {chunk_num + 1}/{chunks_needed}: Continuing the {text_type}...")
        
        # Get recent context (last 600 words to maintain coherence)
        context_words = full_text.split()[-600:]
        context = " ".join(context_words)
        
        # Simple continuation prompt that adapts to any content
        continuation_prompt = f"""Continue writing this {text_type} naturally and coherently. Expand on the ideas, add more depth, details, and examples. Keep the same style and tone.

Current text (last part):
{context}

Continue writing approximately {words_per_chunk} more words. Make it flow naturally from what came before:"""
        
        chunk = generate_chunk_api(continuation_prompt, model=model, max_tokens=int(words_per_chunk * 1.8))
        
        if chunk:
            full_text += "\n\n" + chunk
            chunk_words = len(chunk.split())
            total_words += chunk_words
            print(f"      ✓ Generated {chunk_words} words (Total: {total_words}/{target_words})")
        else:
            print(f"      ✗ Failed to generate chunk")
        
        time.sleep(1)
        
        # Check if we've reached target
        if total_words >= target_words:
            print(f"      🎯 Target reached!")
            break
    
    final_words = len(full_text.split())
    print(f"\n    📝 Final: {final_words}/{target_words} words")
    
    if final_words >= target_words * 0.8:
        print(f"    ✅ SUCCESS: Target reached!")
    else:
        print(f"    ⚠️  SHORT: {target_words - final_words} words missing")
    
    return full_text

def process_json_file(input_file: str, output_dir: str = "expanded_texts", 
                     target_words: int = 10000, model: str = "llama3.2"):
    """
    Read seed texts from JSON and expand each one.
    """
    input_path = Path(input_file)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Load seed texts
    print(f"📂 Loading seed texts from {input_file}...\n")
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle different JSON structures
    if isinstance(data, dict) and 'texts' in data:
        texts = data['texts']
    elif isinstance(data, list):
        texts = data
    else:
        print("❌ Invalid JSON format. Expected {'texts': [...]} or [...]")
        return
    
    print(f"Found {len(texts)} seed texts to expand\n")
    print("="*70)
    
    stats = {
        "total_processed": 0,
        "total_words": 0,
        "total_size_mb": 0
    }
    
    # Process each text
    for i, entry in enumerate(texts):
        text_type = entry.get('text_type', 'text')
        theme = entry.get('theme', 'general topic')
        seed_content = entry.get('content', '')
        text_id = entry.get('id', i + 1)
        
        if not seed_content:
            print(f"⚠️ Skipping entry {text_id}: No content found")
            continue
        
        print(f"\n[{i+1}/{len(texts)}] Expanding {text_type} about '{theme}'")
        print(f"  Seed: {len(seed_content.split())} words")
        print("="*70)
        
        # Expand the text
        expanded_text = expand_text_api(
            seed_text=seed_content,
            text_type=text_type,
            theme=theme,
            target_words=target_words,
            model=model
        )
        
        # Save expanded text
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{text_type}_{text_id}_{timestamp}.json"
        filepath = output_path / filename
        
        output_data = {
            "id": text_id,
            "text_type": text_type,
            "theme": theme,
            "seed_metadata": {
                "model": entry.get('model', 'unknown'),
                "seed_word_count": len(seed_content.split())
            },
            "expansion_metadata": {
                "model": model,
                "target_words": target_words,
                "expanded_at": datetime.now().isoformat()
            },
            "seed_text": seed_content,
            "expanded_text": expanded_text,
            "word_count": len(expanded_text.split()),
            "char_count": len(expanded_text)
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        # Update stats
        size_mb = len(expanded_text.encode('utf-8')) / (1024 * 1024)
        stats['total_processed'] += 1
        stats['total_words'] += len(expanded_text.split())
        stats['total_size_mb'] += size_mb
        
        print(f"\n  ✓ Saved to {filename}")
        print(f"  📊 Progress: {stats['total_size_mb']:.2f} MB / 1000 MB ({(stats['total_size_mb']/1000)*100:.1f}%)")
        print("="*70)
    
    # Print final statistics
    print("\n" + "="*70)
    print("EXPANSION STATISTICS")
    print("="*70)
    print(f"Total texts processed: {stats['total_processed']}")
    print(f"Total words generated: {stats['total_words']:,}")
    print(f"Total size: {stats['total_size_mb']:.2f} MB")
    print(f"Average per text: {stats['total_size_mb']/stats['total_processed']:.2f} MB")
    print(f"Progress to 1GB: {(stats['total_size_mb']/1000)*100:.1f}%")
    
    if stats['total_size_mb'] > 0:
        texts_for_1gb = int(1000 / (stats['total_size_mb'] / stats['total_processed']))
        print(f"\nEstimated texts needed for 1GB: {texts_for_1gb:,}")
        if texts_for_1gb > stats['total_processed']:
            print(f"Still need to expand: {texts_for_1gb - stats['total_processed']:,} more texts")
    print("="*70)

if __name__ == "__main__":
    # Configuration
    INPUT_JSON = "seed_texts.json"  # or "groq_seed_texts.json"
    OUTPUT_DIR = "expanded_dataset"
    TARGET_WORDS = 10000
    OLLAMA_MODEL = "llama3.2"  # or "qwen2.5:7b", "mistral", etc.
    
    # Process the JSON file
    process_json_file(
        input_file=INPUT_JSON,
        output_dir=OUTPUT_DIR,
        target_words=TARGET_WORDS,
        model=OLLAMA_MODEL
    )