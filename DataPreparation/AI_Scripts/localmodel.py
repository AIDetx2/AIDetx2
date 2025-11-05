import requests
import json
from datetime import datetime
from pathlib import Path

class BaseTextGenerator:
    def __init__(self, model_name="llama3.2", output_file="seed_texts.json"):
        self.model_name = model_name
        self.output_file = Path(output_file)
        self.ollama_url = "http://localhost:11434/api/generate"

        self.text_types = {
            "story": "Write a short story about {}.",
            "article": "Write a short informative article about {}.",
            "essay": "Write a short essay discussing {}.",
            "poem": "Write a short poem about {}."
        }

        self.themes = [
            "artificial intelligence",
            "climate change",
            "space exploration",
            "wildlife conservation",
            "digital art"
        ]

        self.seed_texts = []

    def generate_seed(self, text_type, theme, max_tokens=300):
        prompt = self.text_types[text_type].format(theme)
        print("Model:", self.model_name)
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.7
        }
        try:
            response = requests.post(self.ollama_url, json=payload, timeout=60)
            response.raise_for_status()
            # Line-by-line JSON parsing
            text_output = ""
            for line in response.text.splitlines():
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    text_output += data.get("response", "")
                except json.JSONDecodeError:
                    continue
            return text_output.strip()
        except Exception as e:
            print(f"✗ Error generating seed text: {e}")
            return None


    def generate_batch(self, num_texts=5):
        for i in range(num_texts):
            text_type = list(self.text_types.keys())[i % len(self.text_types)]
            theme = self.themes[i % len(self.themes)]
            text = self.generate_seed(text_type, theme)
            if text:
                entry = {
                    "id": len(self.seed_texts)+1,
                    "text_type": text_type,
                    "theme": theme,
                    "content": text,
                    "word_count": len(text.split()),
                    "generated_at": datetime.now().isoformat()
                }
                self.seed_texts.append(entry)
                print(f"✓ Generated seed {entry['id']} ({entry['word_count']} words)")
        
        self.save_to_json()

    def save_to_json(self):
        with open(self.output_file, "w", encoding="utf-8") as f:
            json.dump({
                "metadata": {
                    "total_seeds": len(self.seed_texts),
                    "generated_at": datetime.now().isoformat(),
                    "model": self.model_name
                },
                "texts": self.seed_texts
            }, f, indent=2, ensure_ascii=False)
        print(f"\n✓ Saved {len(self.seed_texts)} seeds to {self.output_file}")

# Example usage
if __name__ == "__main__":
    generator = BaseTextGenerator(model_name="llama3.2")
    generator = BaseTextGenerator(model_name="gpt-oss:120b-cloud") #works, fast wtf gg(o que mais gera palabras, pode ser alternativa ao ollama3.2 para a expansão, tenho que testar)
    #generator = BaseTextGenerator(model_name="deepseek-r1:8b") #takes too long, maybe i can run it in kagle
    #generator = BaseTextGenerator(model_name="mistral") # mistral is to low, maybe i can run it in kagle 
    generator.generate_batch(num_texts=2)
