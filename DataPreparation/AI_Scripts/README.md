# AI-Text Detection Dataset
## AI Text Corpus Generation

To construct the AI-generated portion of the dataset, multiple large language models (LLMs) were used to generate synthetic text samples. Using several models helps ensure diversity in writing styles, generation patterns, and linguistic characteristics, reducing the risk that the dataset reflects artifacts from a single model.

A set of scripts was developed to automate the generation pipeline. These scripts handle prompt creation, interaction with the different models, collection of generated responses, and storage of the outputs in a structured format suitable for dataset construction.

Each generated sample is stored in JSONL format, where every entry corresponds to a single text instance. The format used across the dataset is:

```json
{
  "label": "ai",
  "model":"<model name>",
  "text": "<generated text>"
}
```

The following table lists the main models used to generate the AI text corpus.

| Model | Provider | Parameters | Context Size |
|:------:|:---------:|:-----------:|:--------------:|
| GPT-OSS | OpenAI | Unknown | 128k |
| LLaMA 3 | Meta | 70B | 8k |
| Mistral | Mistral AI | 7B | 8k |