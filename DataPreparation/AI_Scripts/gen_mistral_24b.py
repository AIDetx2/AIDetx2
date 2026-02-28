import json
import time
import os
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


class BatchTextGenerator:
    def __init__(
        self,
        model_name="mistralai/Mistral-Small-Instruct-2409",
        batch_size=16,
        cache_dir="/data/home/diogo.manuel/model_cache",
    ):
        self.model_name = model_name
        self.batch_size = batch_size

        TOKEN = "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"
        Path(cache_dir).mkdir(parents=True, exist_ok=True)

        print(f"Loading model: {model_name}")
        print(f"Batch size: {batch_size}")

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            token=TOKEN,
            use_fast=False,  # avoids TokenizersBackend error
        )

        # IMPORTANT for decoder-only models
        self.tokenizer.padding_side = "left"

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quantization_config = BitsAndBytesConfig(load_in_4bit=True)
        # Model (FP16 is optimal for RTX A6000)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            quantization_config=quantization_config,
            device_map="auto",
        )

        self.model.eval()
        print("Model loaded on CUDA")

        # Prompt templates organized by length
        self.text_types = {
            # Long-form content (1000+ words)
            "story": {
                "prompt": "Write a comprehensive and detailed creative story about {}. The story should be at least 1000 words long. Make it engaging, vivid, and include detailed descriptions, character development, plot progression, and a satisfying conclusion. Expand on scenes, dialogue, and emotions.",
                "min_tokens": 900,
                "max_tokens": 1500,
            },
            "article": {
                "prompt": "Write a comprehensive, in-depth informative article about {} that is at least 1000 words long. Include detailed facts, insights, multiple perspectives, examples, expert opinions, historical context, current implications, and future outlook. Break it into clear sections with thorough explanations.",
                "min_tokens": 900,
                "max_tokens": 1500,
            },
            "essay": {
                "prompt": "Write a comprehensive analytical essay of at least 1000 words discussing {}. Explore multiple perspectives in depth, provide detailed arguments, counterarguments, examples, evidence, historical context, and thorough analysis. Include an introduction, multiple body paragraphs, and a conclusion.",
                "min_tokens": 900,
                "max_tokens": 1500,
            },
            "review": {
                "prompt": "Write a comprehensive, detailed review of {} that is at least 1000 words long. Include extensive analysis of pros and cons, detailed descriptions, comparisons with alternatives, personal experience, technical details, value assessment, recommendations for different use cases, and final verdict.",
                "min_tokens": 900,
                "max_tokens": 1500,
            },
            "explanation": {
                "prompt": "Provide a comprehensive, detailed explanation of {} that is at least 1000 words long. Break it down into simple, understandable terms with multiple examples, analogies, step-by-step reasoning, and thorough coverage of all aspects.",
                "min_tokens": 900,
                "max_tokens": 1500,
            },
            "case_study": {
                "prompt": "Write a comprehensive case study of at least 1000 words analyzing {}. Include detailed background context, thorough problem description, multiple challenges, detailed solutions, implementation process, results with data, lessons learned, and implications.",
                "min_tokens": 900,
                "max_tokens": 1500,
            },
            "report": {
                "prompt": "Write a comprehensive formal report about {} that is at least 1000 words long. Structure it with an executive summary, introduction, methodology, detailed findings in multiple sections, comprehensive analysis, data interpretation, and thorough conclusions with recommendations.",
                "min_tokens": 900,
                "max_tokens": 1500,
            },
            "news_article": {
                "prompt": "Write a comprehensive news-style article of at least 1000 words reporting on {}. Keep it objective and factual. Include the lead, detailed background, multiple quotes, different perspectives, context, implications, and thorough coverage of all aspects.",
                "min_tokens": 900,
                "max_tokens": 1500,
            },
            "analysis": {
                "prompt": "Write a comprehensive in-depth analysis of at least 1000 words about {}. Evaluate causes in detail, explore multiple implications, provide thorough evidence, consider different perspectives, and reach well-supported conclusions.",
                "min_tokens": 900,
                "max_tokens": 1500,
            },
            "opinion_piece": {
                "prompt": "Write a comprehensive opinion piece of at least 1000 words debating {}. Present a strong, well-supported viewpoint with detailed arguments, evidence, counterarguments, rebuttals, examples, and persuasive conclusion.",
                "min_tokens": 900,
                "max_tokens": 1500,
            },
            "motivational_speech": {
                "prompt": "Write a comprehensive, powerful motivational speech about {} that is at least 1000 words long. Include inspiring stories, personal anecdotes, emotional appeals, practical advice, call-to-action, and uplifting conclusion.",
                "min_tokens": 900,
                "max_tokens": 1500,
            },
            "research_outline": {
                "prompt": "Write a comprehensive academic research outline of at least 1000 words focused on {}. Include detailed introduction, literature review, research questions, comprehensive methodology, expected findings, implications, and thorough bibliography structure.",
                "min_tokens": 900,
                "max_tokens": 1500,
            },

            # Medium-form content (600-900 words)
            "summary": {
                "prompt": "Write a detailed summary of {} that is at least 600 words long. Highlight all key points comprehensively, provide context, explain implications, and ensure completeness.",
                "min_tokens": 600,
                "max_tokens": 900,
            },
            "pitch": {
                "prompt": "Write a comprehensive startup pitch about {} that is at least 800 words long. Include detailed problem description, thorough solution explanation, market analysis, competitive landscape, business model, go-to-market strategy, team, traction, and funding ask.",
                "min_tokens": 600,
                "max_tokens": 900,
            },
            "definition": {
                "prompt": "Provide a comprehensive, detailed definition of {} that is at least 800 words long. Include precise definition, extensive context, historical background, multiple examples, applications, related concepts, and implications.",
                "min_tokens": 600,
                "max_tokens": 900,
            },
            "blog_post": {
                "prompt": "Write an engaging blog post about {} that is at least 600 words long. Use a conversational yet informative tone. Include personal insights, practical tips, relevant examples, and a clear structure with introduction, main points, and conclusion. Make it relatable and valuable to readers.",
                "min_tokens": 600,
                "max_tokens": 800,
            },
            "tutorial": {
                "prompt": "Write a detailed tutorial about {} that is at least 700 words long. Provide step-by-step instructions, explain why each step matters, include tips and common mistakes to avoid, and add troubleshooting advice.",
                "min_tokens": 600,
                "max_tokens": 800,
            },

            # Short-form content (200-400 words)
            "twitter_thread": {
                "prompt": "Write a Twitter/X thread about {} that is between 200-300 words total. Start with a hook tweet, then break down key insights across 5-7 connected tweets. Make it informative, engaging, and easy to read. Use short punchy sentences and include practical takeaways.",
                "min_tokens": 180,
                "max_tokens": 450,
            },
            "social_media_post": {
                "prompt": "Write an engaging social media post about {} that is between 200-350 words. Make it attention-grabbing, include a hook, provide value or insight, and encourage engagement. Use a conversational tone and structure it for easy reading.",
                "min_tokens": 180,
                "max_tokens": 500,
            },
        }

        self.themes = [
            # ── Technology & AI (original 10) ──────────────────────────────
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

            # ── Science & Space (original 10) ──────────────────────────────
            "space exploration missions",
            "life on Mars possibilities",
            "black holes and spacetime",
            "astronomy for beginners",
            "climate change effects",
            "renewable energy sources",
            "marine biology discoveries",
            "genetic engineering potential",
            "volcanoes and tectonic plates",
            "deep‑sea exploration",

            # ── Academic Themes (original 10) ──────────────────────────────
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

            # ── Art & Creativity (original 10) ─────────────────────────────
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

            # ── Extended Technology & Computing ────────────────────────────
            "the rise of large language models",
            "edge computing and IoT",
            "5G networks and their impact",
            "open‑source software culture",
            "history of the internet",
            "cloud computing fundamentals",
            "natural language processing advances",
            "computer vision applications",
            "autonomous vehicles technology",
            "smart cities and urban tech",
            "wearable technology trends",
            "digital twins in manufacturing",
            "no‑code and low‑code platforms",
            "DevOps and continuous integration",
            "API economy and microservices",
            "the metaverse concept",
            "digital privacy and data rights",
            "tech startup ecosystem",
            "semiconductor industry overview",
            "human‑computer interaction design",

            # ── Health & Medicine ──────────────────────────────────────────
            "mental health awareness",
            "nutrition science basics",
            "sleep science and its importance",
            "history of vaccines",
            "CRISPR gene editing",
            "personalized medicine",
            "telemedicine and remote healthcare",
            "antibiotic resistance crisis",
            "the gut microbiome",
            "mindfulness and meditation benefits",
            "aging and longevity research",
            "addiction and recovery",
            "childhood development milestones",
            "occupational health and wellness",
            "rare diseases and orphan drugs",
            "global pandemic preparedness",
            "physical therapy and rehabilitation",
            "impact of exercise on the brain",
            "plant‑based diets and health",
            "mental resilience and stress management",

            # ── Environment & Sustainability ───────────────────────────────
            "circular economy principles",
            "deforestation and its consequences",
            "ocean plastic pollution",
            "sustainable agriculture methods",
            "urban farming and vertical gardens",
            "electric vehicles and infrastructure",
            "carbon capture technologies",
            "biodiversity loss and conservation",
            "water scarcity solutions",
            "fast fashion's environmental cost",
            "green building and architecture",
            "rewilding ecosystems",
            "soil health and regenerative farming",
            "nuclear energy as a clean option",
            "wind and solar energy scaling",
            "eco‑tourism and conservation",
            "environmental policy and law",
            "corporate sustainability reporting",
            "the economics of going green",
            "climate justice and equity",

            # ── History & Culture ──────────────────────────────────────────
            "the Ottoman Empire",
            "the Silk Road trade routes",
            "colonialism and its legacy",
            "the French Revolution",
            "World War I causes and consequences",
            "the Cold War era",
            "the civil rights movement",
            "ancient Egyptian civilization",
            "the Mongol Empire",
            "Indigenous cultures of the Americas",
            "the Industrial Revolution",
            "the history of democracy",
            "Japanese feudal society",
            "the age of exploration",
            "history of printing and publishing",
            "the Viking age",
            "African kingdoms and empires",
            "the history of money and banking",
            "the Black Death and its impact",
            "the history of human migration",

            # ── Society & Psychology ───────────────────────────────────────
            "social media and mental health",
            "the psychology of persuasion",
            "gender roles and society",
            "income inequality causes",
            "the science of happiness",
            "tribalism in modern politics",
            "cancel culture debate",
            "the gig economy and workers",
            "intergenerational trauma",
            "the psychology of cults",
            "social identity theory",
            "the impact of poverty on development",
            "community building in the digital age",
            "the sociology of religion",
            "body image and media influence",
            "loneliness epidemic",
            "emotional intelligence at work",
            "the psychology of creativity",
            "implicit bias and unconscious prejudice",
            "the science of habit formation",

            # ── Business & Economics ───────────────────────────────────────
            "principles of behavioural economics",
            "supply chain management",
            "the future of remote work",
            "venture capital and startup funding",
            "cryptocurrency and decentralized finance",
            "global trade and tariffs",
            "corporate social responsibility",
            "marketing in the digital age",
            "product‑led growth strategies",
            "the sharing economy",
            "leadership styles and effectiveness",
            "economic impact of tourism",
            "real estate market dynamics",
            "intellectual property and patents",
            "financial literacy for young adults",
            "the economics of healthcare",
            "mergers and acquisitions strategy",
            "personal finance and investing basics",
            "labour market trends post‑pandemic",
            "the rise of social entrepreneurship",

            # ── Education & Learning ───────────────────────────────────────
            "gamification in education",
            "online learning vs traditional schooling",
            "Montessori education philosophy",
            "STEM vs liberal arts debate",
            "the future of higher education",
            "learning disabilities and support systems",
            "multilingual education benefits",
            "project‑based learning",
            "the role of play in child development",
            "adult education and lifelong learning",
            "AI tutors and personalized learning",
            "standardized testing controversy",
            "coding education for kids",
            "emotional and social learning in schools",
            "dropout rates and interventions",

            # ── Food & Culture ─────────────────────────────────────────────
            "history of the spice trade",
            "fermentation and food science",
            "street food cultures around the world",
            "the science of taste and flavor",
            "food security and global hunger",
            "plant‑based protein alternatives",
            "coffee culture and its global spread",
            "wine production and terroir",
            "the art of baking sourdough bread",
            "culinary tourism",
            "food waste reduction strategies",
            "traditional healing foods",
            "molecular gastronomy",
            "the history of chocolate",
            "aquaculture and sustainable seafood",

            # ── Sports & Fitness ───────────────────────────────────────────
            "sports psychology and peak performance",
            "history of the Olympic Games",
            "e‑sports as a professional career",
            "data analytics in professional sports",
            "yoga philosophy and practice",
            "marathon training for beginners",
            "nutrition for athletes",
            "extreme sports and risk‑taking",
            "women in sports history",
            "the business of professional football",

            # ── Philosophy & Ethics ────────────────────────────────────────
            "existentialism and modern life",
            "stoicism as a practical philosophy",
            "ethics of artificial intelligence",
            "the trolley problem and moral dilemmas",
            "free will vs determinism",
            "philosophy of mind and consciousness",
            "Confucian ethics in the modern world",
            "bioethics and medical decisions",
            "philosophy of language",
            "the ethics of surveillance",

            # ── Travel & Geography ─────────────────────────────────────────
            "solo travel safety and benefits",
            "nomadic cultures of the world",
            "the geography of island nations",
            "Antarctica exploration and research",
            "cultural etiquette across countries",
            "sustainable travel practices",
            "the Amazon rainforest ecosystem",
            "mountain ecosystems and altitude",
            "urban vs rural living trade‑offs",
            "the influence of geography on history",

            # ── Language & Communication ───────────────────────────────────
            "the world's most spoken languages",
            "sign languages and deaf culture",
            "the art of public speaking",
            "persuasive writing techniques",
            "body language and non‑verbal communication",
            "translation challenges and nuance",
            "endangered languages preservation",
            "slang and generational language change",
            "the history of the English language",
            "cross‑cultural communication in business",

            # ── Law & Governance ───────────────────────────────────────────
            "international human rights law",
            "democracy vs authoritarianism",
            "criminal justice reform",
            "immigration policy debates",
            "the role of the United Nations",
            "whistleblower protections",
            "corporate governance and accountability",
            "data protection regulations",
            "the future of policing",
            "constitutionalism and rule of law",

            # ── Media & Journalism ─────────────────────────────────────────
            "the rise of podcasting",
            "misinformation and fact‑checking",
            "history of investigative journalism",
            "streaming services disrupting television",
            "the business model of newspapers",
            "citizen journalism in the digital age",
            "documentary filmmaking techniques",
            "advertising psychology",
            "media literacy education",
            "censorship and freedom of the press",

            # ── Personal Development ───────────────────────────────────────
            "goal‑setting frameworks",
            "time management strategies",
            "building a personal brand",
            "overcoming imposter syndrome",
            "the power of journaling",
            "developing empathy and compassion",
            "financial independence and early retirement",
            "networking skills for introverts",
            "decision fatigue and simplicity",
            "the psychology of procrastination",
      ]


    @torch.no_grad()
    def generate_batch(self, prompts, text_type_configs):
        """
        Generate a batch of texts with variable token limits based on text type.

        Args:
            prompts: List of formatted prompts
            text_type_configs: List of config dicts with min_tokens and max_tokens
        """
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to("cuda")

        # Use the maximum values from the batch for generation
        max_new_tokens = max(cfg["max_tokens"] for cfg in text_type_configs)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.92,
            repetition_penalty=1.15,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        decoded = self.tokenizer.batch_decode(
            outputs, skip_special_tokens=True
        )

        results = []
        for prompt, text in zip(prompts, decoded):
            if text.startswith(prompt):
                text = text[len(prompt):].strip()
                # Post-process to detect and truncate repetitive endings

            text = self._clean_repetitive_text(text)
            results.append(text)

        return results

    def _clean_repetitive_text(self, text, window_size=50, threshold=3):
        """
        Detect and truncate text with repetitive endings.
        This handles line-level and phrase-level repetitions that no_repeat_ngram_size misses.

        Args:
            text: Generated text
            window_size: Size of text window to check for repetition (in words)
            threshold: Number of repetitions to trigger truncation
        """
        if len(text) < window_size * 2:
            return text

        words = text.split()
        if len(words) < window_size:
            return text

        # Check 1: Large chunk repetition (50-word windows)
        last_chunk = ' '.join(words[-window_size:])
        preceding_text = ' '.join(words[:-window_size])
        count = preceding_text.count(last_chunk)

        if count >= threshold:
            # Find where repetition starts and truncate
            for i in range(len(words) - window_size, 0, -window_size):
                chunk = ' '.join(words[i:i+window_size])
                if chunk == last_chunk:
                    return ' '.join(words[:i])

        # Check 2: Line-level repetition (common in your example)
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        if len(lines) > 5:
            # Check if last 3 lines are identical
            if len(lines) >= 3:
                last_three = lines[-3:]
                if len(set(last_three)) == 1:  # All three are the same
                    # Find where this line first started repeating
                    repeated_line = last_three[0]
                    for i in range(len(lines) - 4, -1, -1):
                        if lines[i] != repeated_line:
                            # Found where repetition starts
                            return '\n'.join(lines[:i+1])

        # Check 3: Short phrase repetition (e.g., "Best regards, [Your Name]")
        # Look at last 20% of text for short repeating patterns
        check_length = max(50, len(words) // 5)
        tail_words = words[-check_length:]

        # Check for patterns of 2-10 words repeating
        for pattern_len in range(2, 11):
            if len(tail_words) < pattern_len * 3:
                continue

            pattern = ' '.join(tail_words[-pattern_len:])
            # Count occurrences in the tail
            tail_text = ' '.join(tail_words)
            occurrences = tail_text.count(pattern)

            # If pattern repeats 3+ times in tail, it's likely bad
            if occurrences >= 3:
                # Find first occurrence of this pattern in tail
                pattern_words = pattern.split()
                for i in range(len(tail_words) - pattern_len + 1):
                    if tail_words[i:i+pattern_len] == pattern_words:
                        # Truncate at this point
                        truncate_at = len(words) - check_length + i
                        return ' '.join(words[:truncate_at])

        return text

def append_to_disk(path, entry):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def generate_texts(
    num_texts=10_000,
    batch_size=16,
    output_file="seed_texts_mistral_1.jsonl",
):
    output_file = Path(output_file)

    generator = BatchTextGenerator(batch_size=batch_size)

    text_types = list(generator.text_types.keys())
    themes = generator.themes

    tasks = [
        (
            i + 1,
            text_types[i % len(text_types)],
            themes[i % len(themes)],
        )
        for i in range(num_texts)
    ]

    start = time.time()
    completed = 0

    for i in range(0, len(tasks), batch_size):
        batch = tasks[i:i + batch_size]

        prompts = []
        configs = []
        for _, tt, theme in batch:
            text_config = generator.text_types[tt]
            prompts.append(text_config["prompt"].format(theme))
            configs.append({
                "min_tokens": text_config["min_tokens"],
                "max_tokens": text_config["max_tokens"],
            })

        batch_start = time.time()
        outputs = generator.generate_batch(prompts, configs)
        batch_time = time.time() - batch_start

        for (task_id, tt, theme), text, config in zip(batch, outputs, configs):
            append_to_disk(output_file, {
                "id": task_id,
                "text_type": tt,
                "theme": theme,
                "content": text,
                "word_count": len(text.split()),
                "generated_at": datetime.now().isoformat(),
                "model": generator.model_name,
                "batch_size": batch_size,
                "min_tokens": config["min_tokens"],
                "max_tokens": config["max_tokens"],
            })
            completed += 1

        avg = batch_time / len(batch)
        elapsed = time.time() - start
        rate = completed / elapsed

        print(
            f"Batch {i//batch_size + 1} | "
            f"{batch_time:.1f}s | "
            f"{avg:.2f}s/text | "
            f"{rate:.2f} texts/s | "
            f"{completed}/{num_texts}"
        )

    total = time.time() - start
    print("\nDONE")
    print(f"Total time: {total/3600:.2f} hours")
    print(f"Average: {total/num_texts:.2f} s/text")


if __name__ == "__main__":
    generate_texts(
        num_texts=70000,
        batch_size=16,
    )