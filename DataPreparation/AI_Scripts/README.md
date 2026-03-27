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
| GPT-OSS | OpenAI | 21B | 128k |
| LLaMA 3.1 | Meta | 8B | missing|
| Deepseek-R1-Distill-Qwen | Deepseek | 14B | 128k |
| Mistral Instruct | Mistral AI | 7B | 32k |
| Mistral Small | Mistral AI | 14B | missing |

The following sections describe the scripts developed to generate AI text samples using the models listed in the table above.

## AI Text Generation Scripts

All scripts implement a common pipeline for generating AI-written documents using large language models. Each script loads a model from the Hugging Face ecosystem, performs batched text generation using GPU acceleration, and saves the outputs to a structured JSONL dataset. The system is designed for high-throughput execution on GPU clusters and supports a wide range of text styles, topics, and target length ranges to produce a diverse corpus.

---

### Model Initialization

The `BatchTextGenerator` class is responsible for loading and configuring the language model.

- The tokenizer and model are loaded from Hugging Face using `AutoTokenizer` and `AutoModelForCausalLM`.
- The model runs on **CUDA** with **FP16 precision**, which significantly reduces memory usage and improves inference speed on GPUs(can be adapted depending on model used)
- A local `cache_dir` is used to store downloaded model weights.

Important tokenizer settings:

- `padding_side="left"` ensures correct batching for decoder-only models.
- If the tokenizer does not define a padding token, the `eos_token` is used instead.

This configuration allows efficient **batched generation of multiple prompts simultaneously**.

---

### Text Types and Prompt Templates

The script defines a large set of **text generation templates** stored in `self.text_types`.

Each template contains:
- a **prompt structure**
- a **minimum token length**
- a **maximum token length**

The templates are designed to produce **diverse writing styles**, including:

- long-form content (stories, essays, reports)
- medium-length writing (tutorials, blog posts, summaries)
- short-form formats (social media posts, threads)

This diversity helps create a dataset with **varied linguistic patterns and structures**, which is important for training or evaluating AI text detection systems.

---

### Themes

The script includes a large list of **themes** covering many subject areas, such as:

- technology and artificial intelligence
- science and space
- history and culture
- business and economics
- psychology and society
- health and medicine
- philosophy and ethics
- among many others

The combination of the different text types and themes ensures that the dataset covers **many domains and writing contexts**.

---

### Batch Generation

Text generation is performed in batches using the `generate_batch()` function.

Steps:

1. Prompts are tokenized and padded to the same length.
2. Inputs are moved to the GPU.
3. The model generates outputs using sampling.

For each model, the generation paremeters were adjusted so that they encourage **diverse but coherent outputs**, avoiding overly deterministic responses.

The maximum token length for each batch is determined by the largest `max_tokens` value among the prompts in that batch.

---

### Post-Processing

The generated texts undergo a post-processing step to remove common generation artifacts and improve overall data quality. The specific post-processing procedures vary depending on the model used and its typical output patterns. These model-specific adjustments are described in detail in the following sections dedicated to each generation script.

---

### Dataset Creation

The `generate_texts()` function orchestrates the full generation process.

The pipeline:

1. Create a list of tasks combining text types and themes
2. Process tasks in batches
3. Generate text outputs
4. Append each result to disk in JSONL format

Each dataset entry contains:

```json
{
  "id": integer,
  "text_type": "string",
  "theme": "string",
  "content": "generated text",
  "word_count": integer,
  "generated_at": timestamp,
  "model": "model_name",
  "batch_size": integer,
  "min_tokens": integer,
  "max_tokens": integer
}
```

The JSONL format allows efficient storage and streaming of large datasets.

### Output

The script writes results incrementally to disk using `append_to_disk()` to avoid memory issues during long runs and be faul tolerant.

Example output file:
```txt
seed_texts_<model_name>.jsonl

```
Each line corresponds to a single generated document.

### Execution

The script allows to customize some paremeters:

- `num_texts` - the number of texts that are going to be generated
- `batch_size` - size of each batch

Generation speed depends on the GPU used. The script prints runtime statistics including:

- batch time
- average time per text
- generation rate


### GPT-OSS Generation Script

This script extends the base generation pipeline with several optimizations and **[GPT-OSS](https://huggingface.co/openai/gpt-oss-20b)** specific features aimed at improving output quality, robustness, and throughput.

#### Chat-Based Prompting (ChatML)
Instead of using raw text prompts, this version adopts a **ChatML-style format** (system + user roles), which aligns with how the model was fine-tuned.

- A **system prompt** defines global behavior (e.g., whether reasoning is expected).
- A **chat header** is precomputed once and reused across all batches.
- This avoids recomputing formatting overhead and ensures consistent structure across generations.

#### Reasoning-Level Control
A `reasoning_level` parameter allows switching between two behaviors:

- **low**  
  The model is instructed to output only the final answer.
- **high**  
  The model is prompted to produce structured output:
  `analysis → commentary → final`

To keep outputs consistent, the pipeline **always extracts only the final answer**, regardless of the reasoning mode. This allows experimentation with reasoning without changing downstream data format.

#### Native Stop-Token Handling
Instead of relying on string-based stopping, this script implements a **token-level stopping mechanism** using Hugging Face’s `StoppingCriteria`.

- Stop sequences (e.g., `assistantfinal`, `<|assistant|>analysis`) are pre-tokenized once.
- During generation, only the **most recent tokens** are checked against these sequences.
- This avoids repeated encoding and reduces overhead in long generations.

This approach is more efficient and reliable, especially in batched GPU settings.

#### Structured Output Extraction

A compiled regex is used to reliably extract the **final answer segment** from model outputs, handling both:
- explicit channel tags (`assistantfinal`)
- fallback patterns (`answer:`)

#### Output Cleaning Pipeline
Generated outputs are normalized through a multi-step cleaning process:

1. Remove any residual **system/chat headers** (defensive step)
2. Extract the content following the `<|message|>` tag (if present), as this represents the model’s actual response, excluding any intermediate reasoning or internal formatting
3. Strip all **special tokens** (`<|...|>`)
4. Remove leftover channel markers (e.g., `assistant analysis`, `assistant final`)
5. Extract only the final answer segment

This ensures:
- clean, human-readable text  
- no leakage of internal formatting or reasoning traces  

#### Minimum Token Enforcement
To maintain consistency in long-form outputs, a **post-generation validation step** is applied:

- If the generated text is shorter than `min_tokens`, the model is **re-invoked**
- The second pass uses:
  - the original prompt (not partial output)
  - an increased token budget (up to 2×, capped)

This reduces variance in output length and avoids under-generated samples.

#### Batch Optimization
Compared to the base version, batching is more efficient and GPU-friendly:

- **Left-padding** is used (required for decoder-only models)
- Inputs are tokenized **once per batch**
- A single `max_new_tokens` value is used per batch (max of all samples)
- Generation runs fully vectorized across the batch

This significantly improves throughput, especially for large-scale generation (tens of thousands of samples).

### DeepSeek Generation Script

This script adapts the base pipeline to better suit **[Deepseek-R1-Distill-Qwen](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B)**, focusing on efficient long-form generation.

#### Model & Precision Configuration
Unlike the base version:
- Uses **FP16 (`torch.float16`)**
- Explicitly places the model on **CUDA (`.to("cuda")`)**

This is optimized for GPUs like the RTX A6000, improving memory usage and throughput.

#### Sampling Strategy Adjustments
Generation parameters are tuned differently from the base:

- `temperature = 0.6` (lower → more stable, less randomness)
- `top_p = 0.92` (balanced diversity)
- `repetition_penalty = 1.15` (stronger repetition control)

These settings reflect the tendency of DeepSeek-style models to over-generate or loop in long outputs.

#### Prompt-Driven Structure

Instead of relying on structured output formats, this script uses **highly explicit prompts** to guide generation.

Prompts:
- enforce minimum length expectations  
- encourage structured writing (introductions, sections, conclusions)  
- request depth (examples, arguments, explanations)  

This shifts control from post-processing to **prompt design**.

#### Output Cleaning

After decoding, outputs are minimally processed:

- The original prompt is removed from the generated text  
- Whitespace is normalized  
- Further cleaning is handled in separated scripts  

This keeps the pipeline simple while ensuring usable outputs.

#### Batch Processing
The generation pipeline is fully batched:

- Inputs are tokenized with **left-padding** (for decoder-only models)  
- A single `max_new_tokens` value is used per batch  
- Inference runs entirely on GPU  

This enables efficient large-scale text generation.

### Llama Generation Script

This script adapts the base generation pipeline to better leverage **[Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)**, with a particular focus on efficient and reliable long-form text generation. As an instruction-tuned model, it demonstrates stronger adherence to prompt guidelines, improved coherence across extended outputs, and greater consistency in producing well-structured content.

#### Model & Precision Configuration
Unlike the base version:
- Uses **FP16 (`torch.float16`)**
- Explicitly places the model on **CUDA (`.to("cuda")`)**
- Tokenizer configred specifically for decoder-only architectures: **Left padding** ensures correct alignment during batched inference

This is optimized for GPUs like the RTX A6000, improving memory usage and throughput.


#### Prompt-Driven Structure

Instead of strictly enforcing output length through generation parameters, this script uses a **hybrid control strategy**:

- Prompts encourage length (soft constraint)  
- `max_new_tokens` provides an upper bound (hard cap)  
- Length metadata is stored for each sample  

This approach:
- Preserves **natural generation behavior**  
- Avoids abrupt truncation artifacts  
- Enables **post-generation filtering and analysis**

---

#### Batch-Aware Generation Strategy

Unlike the base version, this script introduces a **dynamic batching strategy** where each batch may contain different text types with different length requirements.

Instead of generating each sample independently:
- A batch shares a single `max_new_tokens` (the maximum across all samples in the batch)
- This improves **GPU utilization and throughput**
- While still allowing **per-sample variability** via post-processing and metadata

This design balances **efficiency vs flexibility**, which is critical at large scale generation.

---

### Mistral Generation Script

Two models from the Mistral family were used: **[Mistral Instruct 7B](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)** and **[Mistral Nemo Instruct](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407)**. The goal was to analyze how models within the same architectural family behave when scaling in size, particularly in terms of text quality, coherence, and generation consistency.

#### Mistral Instruct 7B

This script follows the same overall structure as the base generation pipeline, so only the most relevant differences and model-specific aspects are highlighted here.

- **Model Choice**
  - Uses **Mistral-7B-Instruct** instead of Llama.
  - Although smaller than Llama 8B, it is known for strong efficiency and competitive performance, making it a good baseline for comparison within the Mistral family.

- **Balanced Text Type Selection**
  - Compared to the Llama version, this script uses a **more focused subset of text types**, still covering long-, medium-, and short-form content.
  - The emphasis remains on **high-quality structured generation**, but with slightly less diversity, helping maintain consistency across outputs.

- **Theme Distribution**
  - The themes are still broad and diverse, but their ordering and grouping are slightly reorganized.
  - This helps ensure **better mixing of domains during generation**, avoiding clusters of overly similar texts in sequence.

- **Generation Behavior**
  - Keeps the same sampling strategy (`temperature`, `top_p`, `repetition_penalty`), ensuring:
    - Controlled randomness  
    - Reduced repetition  
    - Consistent output quality across batches  

- **Efficiency Considerations**
  - Like the Llama script, it uses:
    - **FP16 precision**
    - **CUDA execution**
  - However, due to the smaller model size, it is generally:
    - Faster per batch  
    - Less memory-intensive  
    - Easier to scale to larger dataset generation  

- **Post-processing Stability**
  - Retains the same **custom repetition cleaning mechanism**, which is particularly important for Mistral models, as they can occasionally produce:
    - Looping endings  
    - Repeated phrases in long-form text  


##### Mistral Nemo



### Bash Script for Cluster Execution

Since the generation process requires substantial computational resources, experiments were executed on the IEETA Pleiades cluster, a High-Performance Computing (HPC) environment where jobs are scheduled and managed using **SLURM**. To automate and standardize execution, a submission script named **`gen_text.sh`** was developed, based on the official cluster examples and adapted to the specific requirements of the project.

The script begins with a set of **SLURM directives (`#SBATCH`)**, which define how the job should be scheduled and what resources it requires. A descriptive job name (`text_generation`) is assigned, and the output is redirected to a file (`results-%j.out`), where `%j` is automatically replaced by the job ID. The job is configured to run on a single node with one task and one CPU core, which is sufficient since the workload is primarily GPU-bound. The `gpu` partition is selected, and one **NVIDIA RTX A6000 GPU** is requested via `--gres`. Additionally, 40 GB of RAM is allocated to ensure that large models and intermediate data can be handled without memory issues. The job is also associated with the appropriate project account (`tier2`). These resources could be adjusted depending on the resources available or user needs.

After resource allocation, the script prepares the execution environment. A Python virtual environment is activated to ensure consistent dependencies. To avoid excessive CPU thread usage—which can negatively impact shared cluster performance—environment variables such as `OMP_NUM_THREADS` and `MKL_NUM_THREADS` are set to 1.

The script then configures caching for Hugging Face models by defining the `HF_HOME` and `TRANSFORMERS_CACHE` directories. This ensures that downloaded models are stored persistently on the cluster filesystem, avoiding repeated downloads across runs. The cache directory is created if it does not already exist.

For debugging and reproducibility purposes, the script prints useful system information. If a GPU is available, `nvidia-smi` is executed to display GPU status and utilization. It also logs the Python version, PyTorch version, and whether CUDA is available, helping verify that the environment is correctly configured for GPU acceleration.

The main task is then executed by running the any of the scripts that actually perform the text generation. The exit status of this script is captured to allow proper job status reporting.

Finally, the script logs the job completion time, deactivates the virtual environment, and exits with the same status code as the Python script. This ensures that any errors during execution are correctly propagated to SLURM, facilitating monitoring and debugging.





