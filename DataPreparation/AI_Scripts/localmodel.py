import requests
import json
from datetime import datetime
from pathlib import Path

class BaseTextGenerator:
    def __init__(self, model_name="llama3.2", output_file="seed_texts_mistral.jsonl"):
        self.model_name = model_name
        self.output_file = Path(output_file)
        self.ollama_url = "http://localhost:11434/api/generate"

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

            "summary": "Write a clear and concise summary of {}. Highlight the key points.",
            "explanation": "Explain {} in simple and understandable terms.",
            "case_study": "Write a case study analyzing {}. Include context, challenges, and outcomes.",
            "report": "Write a formal report about {}. Structure it with sections and data.",
            "script": "Write a scene script involving {}. Include dialogue and stage directions.",
            "email": "Write a professional email regarding {}. Keep the tone appropriate.",
            "letter": "Write a formal letter about {}. Maintain a respectful tone.",
            "news_article": "Write a news-style article reporting on {}. Keep it objective and factual.",
            "pitch": "Write a startup pitch about {}. Highlight value, problem, and solution.",
            "proposal": "Write a project proposal outlining {}. Include goals and methodology.",
            "analysis": "Write an in-depth analysis of {}. Evaluate causes, implications, and conclusions.",
            "opinion_piece": "Write an opinion piece debating {}. Present a strong viewpoint.",
            "question_list": "Generate a list of insightful questions someone might ask about {}.",
            "definition": "Provide a precise definition of {} with context and examples.",
            "motivational_speech": "Write a motivational speech about {}.",
            "research_outline": "Write an academic research outline focused on {}.",
            "lesson_plan": "Create a lesson plan for teaching {}.",
            "test_questions": "Generate exam-style questions based on {}.",
            "interview": "Write an interview between two people discussing {}.",
        }


        self.themes = [
            # Technology & AI
            "artificial intelligence in healthcare",
            "machine learning ethics",
            "future of automation",
            "robotics in daily life",
            "quantum computing basics",
            "cybersecurity threats",
            "blockchain applications",
            "augmented reality in education",
            "history of video game consoles",
            "evolution of social media",

            # Science & Space
            "space exploration missions",
            "life on Mars possibilities",
            "black holes and spacetime",
            "astronomy for beginners",
            "climate change effects",
            "renewable energy sources",
            "marine biology discoveries",
            "genetic engineering potential",
            "volcanoes and tectonic plates",
            "deep-sea exploration",

            # Academic Themes
            "ancient Greek philosophy",
            "modern economic theories",
            "history of the Roman Empire",
            "psychology of decision making",
            "cognitive biases in humans",
            "linguistics and language evolution",
            "sociology of urban development",
            "cultural anthropology",
            "introduction to political science",
            "ethics in scientific research",

            # Art & Creativity
            "digital art techniques",
            "history of classical music",
            "Renaissance art",
            "contemporary architecture",
            "film analysis techniques",
            "creative writing tips",
            "the world of graphic novels",
            "photography composition rules",
            "minimalist interior design",
            "the evolution of fashion",

            # Literature & Humanities
            "Shakespearean tragedies",
            "mythology across cultures",
            "postmodernist literature",
            "literary symbolism",
            "historical fiction trends",
            "the hero’s journey narrative",
            "utopian and dystopian worlds",
            "translation challenges",
            "oral storytelling traditions",
            "science fiction classics",

            # Psychology & Self-Development
            "meditation and mindfulness",
            "behavioral psychology",
            "the science of happiness",
            "coping with stress",
            "motivation and habit building",
            "emotional intelligence skills",
            "personality psychology",
            "dream interpretation theories",
            "social anxiety coping strategies",
            "creative problem solving",

            # History & World Cultures
            "ancient civilizations",
            "medieval Europe",
            "samurai culture of Japan",
            "indigenous traditions worldwide",
            "ancient Egypt society",
            "the Industrial Revolution",
            "Cold War politics",
            "history of human migration",
            "historical inventions",
            "global trade routes",

            # Geography & Nature
            "tropical rainforests",
            "desert ecosystems",
            "mountain biodiversity",
            "Arctic wildlife",
            "oceans and coral reefs",
            "natural disaster formation",
            "geographical wonders",
            "river systems of the world",
            "volcanic islands",
            "endangered species",

            # Food & Cooking
            "homemade pasta recipes",
            "coffee brewing methods",
            "traditional Indian cuisine",
            "baking artisan bread",
            "sushi preparation basics",
            "street food around the world",
            "vegan cooking ideas",
            "Mediterranean diet principles",
            "BBQ grilling techniques",
            "chocolate making",

            # Travel & Adventure
            "backpacking across Europe",
            "mountain climbing adventures",
            "historical landmarks to visit",
            "solo travel tips",
            "tropical island destinations",
            "train travel experiences",
            "road trips across America",
            "cultural festivals worldwide",
            "traveling on a budget",
            "wildlife safari experiences",

            # Lifestyle & Hobbies
            "urban gardening",
            "vintage photography",
            "minimalist lifestyle",
            "learning a new language",
            "DIY home projects",
            "collecting vinyl records",
            "journaling techniques",
            "stargazing hobby",
            "board game culture",
            "origami for beginners",

            # Health & Fitness
            "yoga for beginners",
            "strength training fundamentals",
            "healthy meal planning",
            "running tips for amateurs",
            "mental health awareness",
            "sleep science",
            "sports injury prevention",
            "hydration and nutrition",
            "cardio workout planning",
            "stretching routines",

            # Business & Economics
            "entrepreneurship challenges",
            "startup fundraising strategies",
            "e-commerce trends",
            "personal finance basics",
            "cryptocurrency markets",
            "global supply chain issues",
            "marketing psychology",
            "remote work future",
            "leadership and management skills",
            "sustainable business practices",

            # Random / Fun / Misc
            "history of toys",
            "urban legends and myths",
            "the science behind luck",
            "the psychology of humor",
            "why humans procrastinate",
            "history of sports",
            "famous conspiracy theories",
            "unusual world records",
            "the future of transportation",
            "pet care essentials"
        ]


        self.current_id = self.load_last_id()

    def load_last_id(self):
        """Loads the last ID from an existing JSONL file, if it exists."""
        if not self.output_file.exists():
            return 1  # fresh file

        try:
            with open(self.output_file, "r", encoding="utf-8") as f:
                last_line = None
                for last_line in f:
                    pass  # read until the final line

                if last_line:
                    data = json.loads(last_line)
                    return data.get("id", 0) + 1

            return 1

        except Exception as e:
            print(f"Warning: Could not read last ID, starting from 1. Error: {e}")
            return 1


    def generate_seed(self, text_type, theme, max_tokens=300):
        prompt = self.text_types[text_type].format(theme)
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.7
        }

        try:
            response = requests.post(self.ollama_url, json=payload, timeout=60)
            response.raise_for_status()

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

    def append_to_disk(self, entry):
        """Write each entry to disk immediately (JSONL format)."""
        with open(self.output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def generate_batch(self, num_texts=5):
        for i in range(num_texts):
            text_type = list(self.text_types.keys())[i % len(self.text_types)]
            theme = self.themes[i % len(self.themes)]

            text = self.generate_seed(text_type, theme)

            if text:
                entry = {
                    "id": self.current_id,
                    "text_type": text_type,
                    "theme": theme,
                    "content": text,
                    "word_count": len(text.split()),
                    "generated_at": datetime.now().isoformat(),
                    "model": self.model_name
                }

                self.append_to_disk(entry)

                print(f"✓ Saved text {self.current_id} to file ({entry['word_count']} words)")
                self.current_id += 1


# Example usage
if __name__ == "__main__":
    generator = BaseTextGenerator(model_name="llama3.2")
    #generator = BaseTextGenerator(model_name="gpt-oss:120b-cloud") #works, fast wtf gg(o que mais gera palabras, pode ser alternativa ao ollama3.2 para a expansão, tenho que testar)
    #generator = BaseTextGenerator(model_name="deepseek-r1:8b") #takes too long, maybe i can run it in kagle
    #generator = BaseTextGenerator(model_name="deepseek-v3.1:671b-cloud") #takes too long, maybe i can run it in kagle
    #generator = BaseTextGenerator(model_name="mistral") # mistral is to low, maybe i can run it in kagle 
    generator.generate_batch(num_texts=10000)