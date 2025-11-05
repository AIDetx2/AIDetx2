import json
import time
from datetime import datetime
from pathlib import Path
import google.genai as genai

class GeminiTextGenerator:
    def __init__(self, api_key, output_file="generated_texts.json"):
        """Initialize the generator with Gemini API key"""
        self.api_key = api_key
        self.output_file = Path(output_file)
        self.client = genai.Client(api_key=api_key)
        
        # Define text types with their prompts
        self.text_types = {
            "story": "Write a creative short story about {}. Make it engaging and vivid.",
            "article": "Write an informative article about {}. Include facts and insights.",
            "tutorial": "Write a step-by-step tutorial on how to {}. Be clear and practical.",
            "essay": "Write an analytical essay discussing {}. Explore different perspectives.",
            "dialogue": "Write a natural dialogue between two people discussing {}.",
            "review": "Write a detailed review of {}. Include pros, cons, and recommendations.",
            "blog_post": "Write a personal blog post about {}. Make it relatable and conversational.",
            "technical": "Write technical documentation explaining {}. Be precise and comprehensive.",
            "poem": "Write a creative poem about {}. Use vivid imagery and emotion.",
            "recipe": "Write a detailed recipe for {}. Include ingredients and instructions."
        }
        
        # Define diverse themes/topics
        self.themes = [
            "artificial intelligence in healthcare",
            "sustainable living practices",
            "learning a new language",
            "meditation and mindfulness",
            "urban gardening",
            "vintage photography",
            "classical music",
            "mountain climbing adventures",
            "homemade pasta",
            "renewable energy",
            "ancient civilizations",
            "wildlife conservation",
            "space exploration",
            "digital art techniques",
            "coffee brewing methods",
            "yoga for beginners",
            "cybersecurity basics",
            "minimalist lifestyle",
            "tropical rainforests",
            "jazz music history"
        ]
        
        self.generated_texts = []
    
    def generate_text(self, text_type, theme, max_tokens=800, temperature=0.9, max_retries=3):
        """Generate a single text using Gemini API with retry logic"""
        prompt_template = self.text_types[text_type]
        prompt = prompt_template.format(theme)
        
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model="gemini-2.0-flash-exp",
                    contents=prompt,
                    config={
                        "max_output_tokens": max_tokens,
                        "temperature": temperature
                    }
                )
                return response.text
            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                    wait_time = (attempt + 1) * 15  # 15, 30, 45 seconds
                    print(f"  ⚠ Rate limit hit. Waiting {wait_time}s... (attempt {attempt+1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"  ✗ Error generating text: {e}")
                    return None
        
        print(f"  ✗ Failed after {max_retries} retries")
        return None
    
    def generate_batch(self, num_texts=20, max_tokens=800, temperature=0.9, delay=5):
        """Generate multiple texts with different types and themes"""
        print(f"Starting generation of {num_texts} texts...")
        print(f"Output file: {self.output_file}")
        print(f"Rate limit: ~12 requests/minute (5s delay)")
        print(f"Estimated time: {(num_texts * delay / 60):.1f} minutes\n")
        
        for i in range(num_texts):
            # Cycle through text types and themes
            text_type = list(self.text_types.keys())[i % len(self.text_types)]
            theme = self.themes[i % len(self.themes)]
            
            print(f"[{i+1}/{num_texts}] Generating {text_type} about '{theme}'...")
            
            # Generate text
            text_content = self.generate_text(text_type, theme, max_tokens, temperature)
            
            if text_content:
                # Create entry with metadata
                entry = {
                    "id": len(self.generated_texts) + 1,
                    "text_type": text_type,
                    "theme": theme,
                    "content": text_content,
                    "word_count": len(text_content.split()),
                    "char_count": len(text_content),
                    "generated_at": datetime.now().isoformat(),
                    "model": "gemini-2.0-flash-exp",
                    "temperature": temperature,
                    "max_tokens": max_tokens
                }
                
                self.generated_texts.append(entry)
                print(f"  ✓ Generated {entry['word_count']} words")
                
                # Save periodically (every 10 texts)
                if len(self.generated_texts) % 10 == 0:
                    self.save_to_json()
                    print(f"  💾 Progress saved ({len(self.generated_texts)} texts)")
                print()
            else:
                print(f"  ✗ Failed to generate\n")
            
            # Delay to respect rate limits (5s = ~12 requests/min, safely under 15 RPM)
            if i < num_texts - 1:
                time.sleep(delay)
        
        # Save all texts to JSON file
        self.save_to_json()
        self.print_statistics()
    
    def save_to_json(self):
        """Save all generated texts to a JSON file"""
        output_data = {
            "metadata": {
                "total_texts": len(self.generated_texts),
                "generated_at": datetime.now().isoformat(),
                "generator": "Gemini API (gemini-2.0-flash-exp)"
            },
            "texts": self.generated_texts
        }
        
        with open(self.output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Saved {len(self.generated_texts)} texts to {self.output_file}")
    
    def print_statistics(self):
        """Print generation statistics"""
        if not self.generated_texts:
            print("No texts generated yet.")
            return
        
        total_words = sum(entry['word_count'] for entry in self.generated_texts)
        total_chars = sum(entry['char_count'] for entry in self.generated_texts)
        avg_words = total_words / len(self.generated_texts)
        
        # Count by type
        type_counts = {}
        for entry in self.generated_texts:
            text_type = entry['text_type']
            type_counts[text_type] = type_counts.get(text_type, 0) + 1
        
        print("\n" + "="*60)
        print("GENERATION STATISTICS")
        print("="*60)
        print(f"Total texts generated: {len(self.generated_texts)}")
        print(f"Total words: {total_words:,}")
        print(f"Total characters: {total_chars:,}")
        print(f"Average words per text: {avg_words:.1f}")
        print(f"File size: {self.output_file.stat().st_size / 1024:.2f} KB")
        
        print(f"\nTexts by type:")
        for text_type, count in sorted(type_counts.items()):
            print(f"  {text_type}: {count}")
        print("="*60)


# Example usage
if __name__ == "__main__":
    # Set your Gemini API key
    API_KEY = "AIzaSyADhw3ErrOZxZ422JR1Olb-eDkKKlq_KT8"
    
    # Initialize generator
    generator = GeminiTextGenerator(
        api_key=API_KEY,
        output_file="gemini_generated_texts.json"
    )
    
    # Generate 20 texts with various types and themes
    generator.generate_batch(
        num_texts=20,        # Number of texts to generate
        max_tokens=800,      # Maximum tokens per text
        temperature=0.9,     # Creativity level (0.0-1.0)
        delay=5              # Delay between requests (5s = ~12 req/min)
    )