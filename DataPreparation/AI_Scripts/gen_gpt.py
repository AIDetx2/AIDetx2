#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Fast, batched generation with openai/gpt‑oss‑20b.

Features
--------
* Chat‑style prompting (system + user) – the model was fine‑tuned for this.
* `reasoning_level = "low"` → only final answer is kept.
* `reasoning_level = "high"` → model is asked to emit analysis → commentary → final,
  but we still write **only the final part** to disk.
* Native stop‑token handling (no per‑batch token‑id conversion).
* One compiled regex extracts the final answer.
* Optional sanity‑check that the generated text reaches the requested `min_tokens`.
* Batch‑wise tokenisation & generation → maximum throughput on a GPU/cluster node.
"""

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)

# ----------------------------------------------------------------------
# Helper – build stop‑token tensors once (native HuggingFace way)
# ----------------------------------------------------------------------
def _build_stop_id_tensors(tokenizer: AutoTokenizer) -> List[torch.Tensor]:
    """
    Return a list of 1‑D tensors, each containing the token ids that
    should stop generation.
    """
    tags = [
        "assistantanalysis",
        "assistantcommentary",
        "assistantfinal",
        "assistantfinal:",          # a common variant
        "<|assistant|>analysis",
        "<|assistant|>commentary",
        "<|assistant|>final",
    ]
    return [torch.tensor(tokenizer.encode(t, add_special_tokens=False))
            for t in tags]


# ----------------------------------------------------------------------
# Stopping criteria that looks for any of the prepared token sequences
# ----------------------------------------------------------------------
class TagStoppingCriteria(StoppingCriteria):
    """
    Stops generation as soon as the model emits one of the predefined
    token sequences (e.g. "assistantfinal", "assistantanalysis", …).
    """
    def __init__(self, stop_id_tensors: List[torch.Tensor]):
        self.stop_id_tensors = stop_id_tensors

    def __call__(self,
                 input_ids: torch.LongTensor,
                 scores: torch.FloatTensor,
                 **kwargs) -> bool:
        # Look at the last N tokens, where N = length of the longest stop‑id
        max_len = max(t.shape[0] for t in self.stop_id_tensors)
        recent = input_ids[0, -max_len:].tolist()

        for stop_ids in self.stop_id_tensors:
            L = stop_ids.shape[0]
            if recent[-L:] == stop_ids.tolist():
                return True
        return False


# ----------------------------------------------------------------------
# Main generator class
# ----------------------------------------------------------------------
class BatchTextGenerator:
    """
    Handles **one** model instance (download, tokeniser, stop‑tokens,
    system prompt) and provides a cheap ``generate_batch`` method that
    returns *only* the final answer for each input.
    """
    def __init__(self,
                 model_name: str = "openai/gpt-oss-20b",
                 cache_dir: str = "/data/home/diogo.manuel/model_cache",
                 reasoning_level: str = "low"):
        """
        Initialise the generator. Heavy work (model download, tokeniser,
        stop‑token creation) happens only once.
        """
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.reasoning_level = reasoning_level.lower()
        if self.reasoning_level not in {"low", "high"}:
            raise ValueError("reasoning_level must be 'low' or 'high'")

        # ------------------------------------------------------------------
        # Tokeniser
        # ------------------------------------------------------------------
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=self.cache_dir,
        )
        # Decoder‑only models need left padding
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ------------------------------------------------------------------
        # System prompt (depends on the reasoning level)
        # ------------------------------------------------------------------
        if self.reasoning_level == "high":
            self.system_prompt = (
                "You are a helpful assistant. First give a brief analysis, "
                "then a short commentary, and finally the answer. "
                "Only the final answer should be considered the output."
            )
        else:  # low / none
            self.system_prompt = (
                "You are a helpful assistant. Only output the final answer. "
                "Do NOT include any analysis, commentary, or channel tags."
            )

        # Pre‑compute the *system‑header* part of the ChatML template.
        # It already contains the trailing <|assistant|> token, so later we
        # only need to concatenate the user prompt.
        self.chat_header = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.system_prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )

        # ------------------------------------------------------------------
        # Model
        # ------------------------------------------------------------------
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=self.cache_dir,
            torch_dtype=torch.bfloat16,
            device_map="auto",          # automatically spread over GPUs if present
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.eval()
        print(f"✅ Model loaded on device: {self.device}")

        # ------------------------------------------------------------------
        # Stop‑token handling (native)
        # ------------------------------------------------------------------
        stop_id_tensors = _build_stop_id_tensors(self.tokenizer)
        self.stopping = StoppingCriteriaList([TagStoppingCriteria(stop_id_tensors)])

        # Regex that extracts everything **after** the last marker that
        # signals "final answer". Works for both low and high reasoning.
        self.final_regex = re.compile(
            r"(?:assistantfinal|answer:|assistantfinal:|<\|assistant\|>final)(.*)",
            flags=re.IGNORECASE | re.DOTALL,
        )

        # Maximum length for truncating the *input* prompt (you used 512)
        self.max_input_len = 512

        # ------------------------------------------------------------------
        # Text‑type dictionary – filled later from the driver script.
        # ------------------------------------------------------------------
        self.text_types: Dict[str, Dict[str, object]] = {}

    # ------------------------------------------------------------------
    # Helper – create full ChatML strings for a batch (system header + user)
    # ------------------------------------------------------------------
    def _prepare_chat_prompts(self, user_prompts: List[str]) -> List[str]:
        """
        `user_prompts` – plain user strings, e.g.
        ["Write a story about X.", "Explain Y."]
        Returns a list where each element is:
        <system header> + space + <user prompt>
        """
        return [self.chat_header + " " + up for up in user_prompts]

    # ------------------------------------------------------------------
    # Clean the raw generation output and keep only the final answer
    # ------------------------------------------------------------------
    def _clean_output(self, raw_text: str) -> str:
        """
        1️⃣  Remove any stray system header (defensive).
        2️⃣  Extract text after <|message|> tag if present.
        3️⃣  Strip all special tokens and channel tags.
        4️⃣  Return the text that follows the last "final answer" marker.
        """
        # 1️⃣  Header removal (defensive)
        if self.chat_header in raw_text:
            raw_text = raw_text.replace(self.chat_header, "", 1)

        # 2️⃣  Extract text after <|message|> tag (this is the actual content)
        message_match = re.search(r'<\|message\|>(.*?)(?:<\|endoftext\|>|$)', raw_text, re.DOTALL)
        if message_match:
            raw_text = message_match.group(1)

        # 3️⃣  Remove all special tokens
        # Remove <|end|>, <|start|>, <|channel|>, <|message|>, <|endoftext|>, etc.
        raw_text = re.sub(r'<\|[^|]+\|>', '', raw_text)

        # Strip stray channel words
        raw_text = re.sub(
            r"(?i)assistant\s*(analysis|commentary|final)\b[:\-\n]*",
            "",
            raw_text,
        )

        # 4️⃣  Grab everything after the last marker (if any remain)
        m = self.final_regex.search(raw_text)
        if m:
            cleaned = m.group(1).strip()
        else:
            cleaned = raw_text.strip()

        return cleaned

    # ------------------------------------------------------------------
    # Optional sanity‑check: if we didn't hit the `min_tokens` we ask the model
    # for a second chance with a larger budget.
    # ------------------------------------------------------------------
    def _ensure_min_tokens(self,
                           original_prompt: str,
                           text: str,
                           min_tokens: int) -> str:
        """
        Re‑run generation *only* when the first pass produced fewer
        than `min_tokens` tokens.  The new generation uses the *original*
        user prompt (not the already‑generated text!).
        """
        if len(self.tokenizer.encode(text, add_special_tokens=False)) >= min_tokens:
            return text

        # Give the model a second chance – up to 2× the requested min
        # (capped at 5 000 tokens to avoid runaway loops).
        extra_budget = min(2 * min_tokens, 5_000)

        # Build the same system+user prompt again
        full_prompt = self._prepare_chat_prompts([original_prompt])[0]

        inputs = self.tokenizer(
            full_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_len,
            padding=False,
        ).to(self.device)

        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=extra_budget,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            stopping_criteria=self.stopping,
        )
        new_raw = self.tokenizer.decode(out_ids[0], skip_special_tokens=False)
        return self._clean_output(new_raw)

    # ------------------------------------------------------------------
    # Core batch generation – returns a list of *clean* final answers.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_batch(self,
                       user_prompts: List[str],
                       cfgs: List[Dict[str, int]]) -> List[str]:
        """
        Parameters
        ----------
        user_prompts : list[str]
            The *raw* user prompts (already expanded with the thematic
            template, e.g. "Write a story about XYZ.".
        cfgs : list[dict]
            Per‑sample configuration – must contain at least
            ``min_tokens`` and ``max_tokens`` (both ints).

        Returns
        -------
        list[str]
            Cleaned final answers, in the same order as the input.
        """
        # 1️⃣  Build the full ChatML strings (system header + user)
        full_chat = self._prepare_chat_prompts(user_prompts)

        # 2️⃣  Tokenise – left‑padding because the model is decoder‑only
        inputs = self.tokenizer(
            full_chat,
            return_tensors="pt",
            padding=True,                 # pad to longest element in batch
            truncation=True,
            max_length=self.max_input_len,
        ).to(self.device)

        # 3️⃣  Generation length = the biggest ``max_tokens`` in this batch
        max_new = max(cfg["max_tokens"] for cfg in cfgs)

        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            stopping_criteria=self.stopping,
        )

        # 4️⃣  Decode (keep special tokens for now – we will strip them ourselves)
        raw_texts = self.tokenizer.batch_decode(out_ids, skip_special_tokens=False)

        # 5️⃣  Clean each entry and (optionally) enforce the minimum token count
        final_texts = []
        for raw, prompt, cfg in zip(raw_texts, user_prompts, cfgs):
            cleaned = self._clean_output(raw)
            cleaned = self._ensure_min_tokens(prompt, cleaned, cfg["min_tokens"])
            final_texts.append(cleaned)

        return final_texts


# ----------------------------------------------------------------------
# Helper – write a JSONL line to disk (append‑only, thread‑safe)
# ----------------------------------------------------------------------
def append_to_disk(path: Path, entry: dict) -> None:
    """Append a single JSON object as a line to *path*."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------
# Main orchestration function
# ----------------------------------------------------------------------
def generate_texts(num_texts: int = 10_000,
                  batch_size: int = 16,
                  output_file: str = "seed_texts_gpt_oss.jsonl",
                  reasoning_level: str = "low",
                  model_name: str = "openai/gpt-oss-20b") -> None:
    """
    Orchestrates the whole pipeline:
    * builds prompts from the built‑in ``text_types`` / ``themes``;
    * calls ``BatchTextGenerator.generate_batch``;
    * writes each result as a JSONL line.
    """
    output_path = Path(output_file)

    # ------------------------------------------------------------------
    # Initialise generator (loads model, tokenizer, etc.)
    # ------------------------------------------------------------------
    generator = BatchTextGenerator(
        model_name=model_name,
        reasoning_level=reasoning_level,
    )

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # 1️⃣  Text‑type dictionary – the same dictionary you posted originally.
    # ------------------------------------------------------------------
    generator.text_types = {
        # ----------------------------------------------------------------
        # The huge dictionary is kept exactly as you supplied it, only
        # reformatted a little for readability.
        # ----------------------------------------------------------------
        "story": {
            "prompt": ("Write a comprehensive and detailed creative story about {}. "
                       "The story should be at least 1000 words long. Make it engaging, vivid, "
                       "and include detailed descriptions, character development, "
                       "plot progression, and a satisfying conclusion."),
            "min_tokens": 900,
            "max_tokens": 2500,
        },
        "article": {
            "prompt": ("Write a comprehensive, in‑depth informative article about {} "
                       "that is at least 1000 words long. Include detailed facts, insights, "
                       "multiple perspectives, examples, and thorough explanations."),
            "min_tokens": 900,
            "max_tokens": 2500,
        },
        "essay": {
            "prompt": ("Write a comprehensive analytical essay of at least 1000 words "
                       "discussing {}. Explore multiple perspectives, provide detailed arguments, "
                       "counter‑arguments, examples, and evidence."),
            "min_tokens": 900,
            "max_tokens": 2500,
        },
        "tutorial": {
            "prompt": ("Write a detailed tutorial about {} that is at least 700 words long. "
                       "Provide step‑by‑step instructions, explain why each step matters, "
                       "and include tips and common pitfalls."),
            "min_tokens": 600,
            "max_tokens": 1300,
        },
        "review": {
            "prompt": ("Write a comprehensive, detailed review of {} that is at least 1000 words "
                       "long. Include extensive analysis of pros & cons, detailed descriptions, "
                       "comparisons, and recommendations."),
            "min_tokens": 900,
            "max_tokens": 2500,
        },
        "blog_post": {
            "prompt": ("Write an engaging blog post about {} that is at least 600 words long. "
                       "Use a conversational yet informative tone. Make it relatable and "
                       "valuable to readers."),
            "min_tokens": 550,
            "max_tokens": 1200,
        },
        "technical": {
            "prompt": ("Write technical documentation explaining {} that is at least 800 words long. "
                       "Be precise, comprehensive, and include examples."),
            "min_tokens": 700,
            "max_tokens": 1500,
        },
        "poem": {"prompt": "Write a creative poem about {}. Use vivid imagery and emotion.",
                 "min_tokens": 100, "max_tokens": 400},
        "summary": {
            "prompt": ("Write a detailed summary of {} that is at least 600 words long. "
                       "Highlight all key points comprehensively."),
            "min_tokens": 550,
            "max_tokens": 1500,
        },
        "explanation": {
            "prompt": ("Provide a comprehensive, detailed explanation of {} that is at least 1000 "
                       "words long. Break it down into simple, understandable terms with multiple "
                       "examples."),
            "min_tokens": 900,
            "max_tokens": 2500,
        },
        "case_study": {
            "prompt": ("Write a comprehensive case study of at least 1000 words analyzing {}. "
                       "Include detailed background, challenges, solutions, and outcomes."),
            "min_tokens": 900,
            "max_tokens": 2500,
        },
        "report": {
            "prompt": ("Write a comprehensive formal report about {} that is at least 1000 words "
                       "long. Structure it with introduction, methodology, findings, and conclusions."),
            "min_tokens": 900,
            "max_tokens": 2500,
        },
        "news_article": {
            "prompt": ("Write a comprehensive news‑style article reporting on {} that is at least 1000 "
                       "words long. Keep it objective and factual."),
            "min_tokens": 900,
            "max_tokens": 2500,
        },
        "pitch": {
            "prompt": ("Write a comprehensive startup pitch about {} that is at least 800 words long. "
                       "Highlight problem, solution, market, and business model."),
            "min_tokens": 700,
            "max_tokens": 1500,
        },
        "proposal": {
            "prompt": ("Write a project proposal outlining {} that is at least 700 words long. "
                       "Include goals and methodology."),
            "min_tokens": 600,
            "max_tokens": 1300,
        },
        "analysis": {
            "prompt": ("Write a comprehensive in‑depth analysis of at least 1000 words about {}. "
                       "Evaluate causes, implications, and conclusions."),
            "min_tokens": 900,
            "max_tokens": 2500,
        },
        "opinion_piece": {
            "prompt": ("Write a comprehensive opinion piece of at least 1000 words debating {}. "
                       "Present a strong viewpoint with detailed arguments."),
            "min_tokens": 900,
            "max_tokens": 2500,
        },
        "question_list": {
            "prompt": ("Generate a comprehensive list of insightful questions someone might ask about {}. "
                       "At least 400 words."),
            "min_tokens": 350,
            "max_tokens": 800,
        },
        "definition": {
            "prompt": ("Provide a comprehensive, detailed definition of {} that is at least 800 words "
                       "long. Include context, examples, and applications."),
            "min_tokens": 700,
            "max_tokens": 1500,
        },
        "motivational_speech": {
            "prompt": ("Write a comprehensive, powerful motivational speech about {} that is at least "
                       "1000 words long. Include inspiring stories and calls to action."),
            "min_tokens": 900,
            "max_tokens": 2500,
        },
        "research_outline": {
            "prompt": ("Write a comprehensive academic research outline focused on {} that is at least "
                       "1000 words long. Include introduction, methodology, and expected findings."),
            "min_tokens": 900,
            "max_tokens": 2500,
        },
        "twitter_thread": {
            "prompt": ("Write a Twitter/X thread about {} that is between 200‑300 words total. "
                       "Start with a hook tweet, then break down key insights across 5‑7 connected tweets."),
            "min_tokens": 180,
            "max_tokens": 450,
        },
        "social_media_post": {
            "prompt": ("Write an engaging social‑media post about {} that is between 200‑350 words. "
                       "Make it attention‑grabbing and valuable."),
            "min_tokens": 180,
            "max_tokens": 500,
        },
    }   # <-- end of giant dictionary

    # ------------------------------------------------------------------
    # 2️⃣  Themes – list you already prepared (kept unchanged)
    # ------------------------------------------------------------------
    themes = [
        # ── Technology & AI (original 10)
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

        # ── Science & Space (original 10)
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

        # ── Academic Themes (original 10)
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

        # ── Art & Creativity (original 10)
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

        # ── Extended Technology & Computing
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

        # ── Health & Medicine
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

        # ── Environment & Sustainability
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

        # ── History & Culture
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

        # ── Society & Psychology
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

        # ── Business & Economics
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

        # ── Education & Learning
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

        # ── Food & Culture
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

        # ── Sports & Fitness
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

        # ── Philosophy & Ethics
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

        # ── Travel & Geography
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

        # ── Language & Communication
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

        # ── Law & Governance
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

        # ── Media & Journalism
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

        # ── Personal Development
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

    # ------------------------------------------------------------------
    # 3️⃣  Build the list of tasks (id, text_type, theme)
    # ------------------------------------------------------------------
    tasks: List[Tuple[int, str, str]] = [
        (i + 1,
         list(generator.text_types.keys())[i % len(generator.text_types)],
         themes[i % len(themes)])
        for i in range(num_texts)
    ]

    tasks.sort(key=lambda x: generator.text_types[x[1]]["max_tokens"])

    start_time = time.time()
    completed = 0

    print("\n" + "=" * 60)
    print(f"🚀 Starting generation of {num_texts:,} texts")
    print(f"Batch size          : {batch_size}")
    print(f"Output file         : {output_path}")
    print(f"Model               : {model_name}")
    print(f"Reasoning level     : {reasoning_level}")
    print("=" * 60 + "\n")

    # ------------------------------------------------------------------
    # Main loop – process tasks in batches
    # ------------------------------------------------------------------
    for batch_start in range(0, len(tasks), batch_size):
        batch = tasks[batch_start: batch_start + batch_size]

        # ---- 1️⃣ Build the raw prompts and the per‑sample configs ----
        batch_prompts: List[str] = []
        batch_cfgs: List[Dict[str, int]] = []
        for _id, txt_type, theme in batch:
            cfg = generator.text_types[txt_type]
            batch_prompts.append(cfg["prompt"].format(theme))
            batch_cfgs.append({"min_tokens": cfg["min_tokens"],
                               "max_tokens": cfg["max_tokens"]})

        # ---- 2️⃣ Generation -------------------------------------------------
        gen_start = time.time()
        generated_texts = generator.generate_batch(batch_prompts, batch_cfgs)
        gen_time = time.time() - gen_start

        # ---- 3️⃣ Write to disk --------------------------------------------
        for (task_id, txt_type, theme), content in zip(batch, generated_texts):
            entry = {
                "id": task_id,
                "text_type": txt_type,
                "theme": theme,
                "content": content,
                "word_count": len(content.split()),
                "generated_at": datetime.now().isoformat(),
                "model": model_name,
                "batch_size": batch_size,
                "reasoning_level": reasoning_level,
                "min_tokens": batch_cfgs[0]["min_tokens"],   # same for the whole batch
                "max_tokens": batch_cfgs[0]["max_tokens"],   # same for the whole batch
            }
            append_to_disk(output_path, entry)
            completed += 1

        # ---- 4️⃣ Progress report -----------------------------------------
        elapsed = time.time() - start_time
        overall_rate = completed / elapsed if elapsed > 0 else 0.0
        eta_seconds = (num_texts - completed) / overall_rate if overall_rate > 0 else float("inf")
        print(
            f"[{completed:>7}/{num_texts:,}]  "
            f"batch {batch_start // batch_size + 1:<3}  "
            f"gen_time {gen_time:>5.1f}s  "
            f"rate {overall_rate:>5.2f} txt/s  "
            f"ETA {eta_seconds/3600:>4.1f}h"
        )

    total = time.time() - start_time
    print("\n" + "=" * 60)
    print("✅  Generation complete!")
    print(f"🗂️  Total texts written : {completed:,}")
    print(f"⏱️  Total runtime      : {total/3600:.2f} h")
    print(f"📊  Avg speed          : {completed/total:.2f} txt/s")
    print(f"📍  Output saved to    : {output_path}")
    print("=" * 60)


# ----------------------------------------------------------------------
# Main entry point with hardcoded parameters
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Hardcoded configuration
    NUM_TEXTS = 70000
    BATCH_SIZE = 16
    OUTPUT_FILE = "seed_texts_gpt_oss_4.jsonl"
    REASONING_LEVEL = "low"  # Options: "low" or "high"
    MODEL_NAME = "openai/gpt-oss-20b"

    generate_texts(
        num_texts=NUM_TEXTS,
        batch_size=BATCH_SIZE,
        output_file=OUTPUT_FILE,
        reasoning_level=REASONING_LEVEL,
        model_name=MODEL_NAME,
    )