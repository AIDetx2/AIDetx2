# AI-Text Detection Dataset
## Human Text Corpus Generation

To construct the human-written portion of the dataset, it was necessary to collect texts from multiple reliable sources where authorship by humans could be confidently verified.

This document describes the scripts developed to retrieve, process, and prepare textual data from the various sources used in the generation of the human component of the dataset.


### Data Sources
---

The human-written dataset was compiled from several reliable sources, including:

- **ArXiv**  
- **Project Gutenberg**  
- **Open Library**  
- **BBC News dataset**  
- **Web Crawl News**  

The following sections provide a detailed explanation of the scripts developed to collect and process texts from each of these sources.

## BBC & Web News Dataset Processing Script

The **[news_data.py](news_data.py)** script processes multiple news sources in order to construct part of the human-written portion of the dataset. It reads raw textual data obtained from various news crawls covering publications up to 2017, applies a series of cleaning and validation procedures, removes duplicate entries, and exports the resulting high-quality text samples into a structured JSONL file.

The main components of the script are:

1. `bbc_news()` – Processes the BBC News dataset provided in CSV format.
2. `other_news()` – Processes JSON-based news datasets (politics, finance, sports, technology, travel, and world news).  
   Separate functions are implemented because the BBC dataset and the remaining news datasets follow different structural formats.
3. `clean_text()` – Performs text normalization and removes unwanted artifacts.
4. `is_valid_text()` – Filters out low-quality, corrupted, or template-based content.
5. `main()` – Coordinates the execution of all processing functions and generates the final JSONL dataset.

As input, the script receives directories containing JSON files for each respective news source (as well as the BBC CSV file). It then produces a consolidated JSONL file containing all processed news articles.

## Scientific Data Processing Script

### Scientific Data – arXiv Categories Collection
---

To collect scientific papers written by humans for the dataset, arXiv was used as a primary source. Since arXiv provides an API that allows querying papers by subject category, it was first necessary to obtain a complete list of available categories. For this purpose, the auxiliary script **[get_subjects.py](get_subjects.py)** was developed. This script scrapes the official arXiv taxonomy page, extracts all category codes and their corresponding descriptions, and stores them in a structured format (optionally exporting them to a JSON file). These categories are then used to systematically query the arXiv API when retrieving scientific articles for the human-written portion of the dataset.

### Scientific Data – arXiv Paper Collection

To construct the scientific portion of the human-written dataset, a dedicated script was developed to automatically retrieve, download, and process papers from arXiv. The script **[scientific_data.py](scientific_data.py)** interacts directly with the arXiv API, downloads the corresponding PDF files, extracts their textual content, and converts them into a structured JSONL dataset suitable for training.

The script performs the following main steps:

1. Queries the arXiv API using subject categories.
2. Filters papers by publication year (≤ 2017).
3. Removes duplicate entries based on paper ID and normalized title.
4. Downloads the corresponding PDF files.
5. Extracts the main body text (excluding references and initial text(title, authors,...)).
6. Cleans and normalizes the extracted text.
7. Writes each processed paper to a JSONL file

The script uses the official arXiv API:

- https://export.arxiv.org/api/query

Since the API imposes limits on the number of results per request, the script implements the following strategies:

#### Query Strategy

- **Category Chunking**  
  Splits categories into small chunks (2 categories per chunk) to avoid overly long queries.

- **Pagination (Batch Retrieval)**  
  Retrieves results in batches, since the arXiv API has a maximum limit of **2000 results per query response**.

- **Year Filtering**  
  Applies a year filter to ensure that only papers published **up to 2017** are included.

- **Rate Limiting Compliance**  
  Introduces a mandatory delay of **3 seconds between requests**, as recommended in the [arXiv API User’s Manual](https://info.arxiv.org/help/api/user-manual.html#api_response)

---

#### Duplicate Detection Strategy

Duplicate detection is performed using:

- **Base arXiv Identifier**  
  Uses the core arXiv ID while ignoring version suffixes (e.g., `v1`, `v2`).

- **Normalized Paper Title**  
  Compares a normalized version of the paper title to detect potential duplicates.


#### PDF Download and Rate Limiting

After retrieving metadata, the script downloads each paper’s PDF file. To avoid rate limiting and CAPTCHA blocks:

- A delay is enforced before each download.
- Retries with exponential backoff are implemented.
- Files are validated to ensure they are actual PDFs (not HTML error pages).
- Corrupted or incomplete files are removed automatically.

#### Text Extraction and Cleaning

Text is extracted from the PDF files using [PyMuPDF](https://pymupdf.readthedocs.io/en/latest/). The script attempts to:

- Remove front matter before the main content (e.g., text before “Abstract” or “Introduction”).
- Remove trailing sections such as “References” or “Bibliography”.
- Extract only the main body of the paper.

The extracted text is then normalized by:
- Removing line breaks and control characters.
- Normalizing Unicode characters.
- Transliteration to ASCII using unidecode.
- Fixing broken hyphenation.
- Compressing multiple spaces.

This ensures a clean and consistent textual format suitable for training.

#### Dataset construction and Resumability 

The dataset is built incrementally and written directly to disk in JSONL format. The script includes:

- A configurable dataset size limit (in bytes).
- Since the execution of the script can be time-consuming, the `START_FROM_PAPER` parameter was introduced to enable resumability. This parameter allows the script to continue from a specific paper index in case of interruption, avoiding the need to restart the entire collection procedure. For consistency and correctness, this resumption mechanism requires that the main configuration parameters (such as `year`, `max_results_per_category`, and `category_chunk_size`) remain unchanged between executions.
- Continuous flushing to disk to prevent data loss in case of interruption.

#### Data Cleaning and Block Creation

To further filter any inconsistencies in the dataset, the script **[arxiv_dataset_cleaner.py](arxiv_dataset_cleaner.py)** was created. This complementary script performs a final validation and normalization step over the previously collected arXiv data. It removes malformed or empty entries, normalizes whitespace, filters out texts below a minimum character threshold, and discards non-English documents using automatic language detection, ensuring that only fully English texts are retained, since some entries contained mixed languages which were excluded from the final dataset.
Additionally, long documents are split into fixed-size blocks to ensure uniformity across samples, while very small residual fragments are ignored. The resulting cleaned and standardized text blocks are then exported into a new JSONL file, preserving the original label structure and improving the overall quality and consistency of the dataset.



## Literary Data – Project Gutenberg Collection

### Project Gutenberg Download Script
---

To obtain literary texts from Project Gutenberg, a dedicated script was developed to automate the large-scale download of English-language books. The script **[getTextsProjectGutenberg.py](getTextsProjectGutenberg.py)** uses the Project Gutenberg harvest interface, which provides HTML pages containing links to downloadable book archives.

The process begins by retrieving these HTML pages using the `wget` utility through a subprocess call. The harvest interface is configured to return only English-language texts available in plain text format. The downloaded HTML files are stored locally and then processed to extract links pointing to ZIP archives that contain the book texts.

Each HTML page is parsed using an HTML parser to identify links ending in `.zip`. These links correspond to compressed archives hosted on Project Gutenberg mirrors. In order to ensure reliable downloads, deprecated domains are automatically replaced with active mirror domains before the files are retrieved.

Once a ZIP archive is downloaded, it is processed directly in memory. The script extracts only the `.txt` files from the archive, ignoring other file types such as metadata or auxiliary formats. The extracted text files are then stored in a designated output directory, forming a local collection of raw literary texts.

By automating the discovery, download, and extraction of books, this script enables the efficient collection of a large number of public-domain literary works. The resulting files serve as the raw input for subsequent preprocessing steps, where the texts are cleaned, segmented, and incorporated into the final dataset.

### Project Gutenberg Text Preprocessing
---

After downloading the raw texts from Project Gutenberg, additional scripts were used to clean and standardize the files before incorporating them into the dataset. These scripts remove metadata inserted by Project Gutenberg, normalize the text format, and convert the files into a structured format suitable for machine learning experiments.

#### Header and Footer Removal

The script **[header_footer_trimmer.py](header_footer_trimmer.py)** processes all downloaded `.txt` files and removes the standard headers and footers automatically included in Project Gutenberg books. These sections typically contain licensing information, metadata, and other non-content text that is not part of the original work.

The script uses regular expressions to detect the markers indicating the beginning and end of the book content. Everything appearing before the **“START OF THE PROJECT GUTENBERG EBOOK”** marker and after the **“END OF THE PROJECT GUTENBERG EBOOK”** marker is removed, leaving only the actual text of the book.

The script also handles files with different encodings. The encoding is inferred from the filename suffix (for example `-0` for UTF-8 and `-8` for ISO-8859-1). If a file cannot be decoded using the initial encoding, the script automatically retries with a fallback encoding to ensure that the text can still be processed.

#### Parallel Processing

Since the dataset may contain thousands of books, the script uses parallel processing to improve performance. A thread pool is created based on the number of available CPU cores, allowing multiple files to be processed simultaneously.

Before processing, all files are sorted by size and processed in batches. This approach improves efficiency and avoids large files blocking the pipeline. The script also checks whether a cleaned version of a file already exists in the output directory, allowing the execution to resume without reprocessing previously completed files.


#### Block Creation

The script **[block_creator.py](block_creator.py)** processes the Project Gutenberg books by splitting large texts into fixed-size blocks. It first loads metadata from a CSV file to associate each book with its publication year and scans the dataset folders to locate the text files. The files are then processed in chronological order, and their contents are progressively read to generate blocks of a predefined number of characters. For each block, metadata such as a unique identifier, the corresponding decade (derived from the publication years), and the first and last characters of the block are recorded. The generated blocks are saved as individual text files, and their metadata is stored in a CSV file for later use in dataset construction and analysis.

#### Conversion to JSONL Format

After the texts have been cleaned, the script **[gutenberg_dataset_clean.py](gutenberg_dataset_clean.py)**  converts the processed `.txt` files into a structured dataset format. Each file is read and newline characters are replaced with spaces to produce a continuous text block. Consecutive spaces are normalized to ensure consistent formatting. Each cleaned text file is stored as a JSON object in the respective file.

## Open Library

To complemente the dataset even more, literary works were collected from Open Library. The script **[books_internet_archive.py](books_internet_archive.py)** was developed to automatically search, filter, and download Enlgish-language public domain books through the Open Library API and the Internet Archive infrastructure.

The script retrieves metadata from Open Library and downloads plain text versions of books hosted on the Internet Archive. Its primary objective is to construct a balanced literary corpus while ensuring:

- Only English-language texts are included,
- Only publicly accessible and unrestricted items are downloaded,
- Duplicate or overlapping sources (e.g., Project Gutenberg) are excluded,
- A maximum number of books per publication year is enforced.

This ensures temporal balance and avoids over-representation of specific historical periods.

### Controlled Year-Based Sampling
---

To guarantee diversity across time, the script supports downloading books within a specified year range (e.g., 1800–2017). A configurable parameter (`max_books_per_year`) limits the number of books collected per year (e.g., 8 books per year).

This design prevents dataset skewness toward years with high availability and ensures a more uniform temporal distribution of literary material.

The script also supports resumability by:

- Tracking previously downloaded files,
- Storing metadata in a CSV file,
- Maintaining per-year counters to avoid exceeding yearly caps during resumed executions.


### Filtering and Validation
---

Several filtering steps are applied before downloading a book:

1. Exclusion of Project Gutenberg sources to avoid duplication with previously collected data.
2. Verification that the work has full-text availability.
3. Removal of restricted-access items.
4. Language validation using Internet Archive metadata.
5. Exclusion of special collections (e.g., print-disabled items).
6. Validation of OCR-detected language where available.

Only items that pass all filtering criteria are considered eligible for download.

### Download Strategy and Robustness
---

The script is designed for large-scale collection and therefore includes:

- Multi-threaded downloading (ThreadPoolExecutor) to improve efficiency.
- Automatic handling of rate limits (HTTP 429/403) with exponential backoff.
- Retry mechanisms for temporary server errors (HTTP 500/503).
- Metadata validation before file storage.

Downloaded texts are saved in plain `.txt` format, and associated metadata (filename and publication year) is recorded in a structured CSV file.

### Data Cleaning and Block Creation
---

To further clean the text data obtained from Open Library, the script **[openlibrary_dataset_clean.py](openlibrary_dataset_clean.py)** was created. This script processes the downloaded `.txt` book files, removes non-content sections such as introductions, acknowledgements, bibliographies, and other front or back matter, and performs basic text normalization.

After cleaning, each book is split into fixed-size blocks of a around 1000 words, which are used as independent text samples. Blocks that do not meet basic quality criteria (e.g., too many digits, excessive uppercase characters, or too few sentences) are discarded.

A deduplication step is then applied to remove repeated blocks using hashing. Finally, all valid blocks are exported to a JSONL dataset, where each entry contains a human-written text sample.

## Merging Human Text Sources

Since the human-written dataset is collected from multiple sources, several JSONL files are generated during preprocessing. To combine these files into a single dataset, the script **[merge_human.py](merge_human.py)** was developed.

This script recursively scans a directory for JSONL files and merges them into a single output file while ensuring that each entry follows the standardized format:

```json
{
  "label": "human",
  "text": "<human text>"
}
```

During the merging process, the script performs deduplication based on the text field, preventing identical samples from appearing multiple times in the final dataset. It also allows limiting the size of the resulting dataset by specifying a target output size in gigabytes.

Additionally, the script reports useful statistics during execution, including the number of processed files, written samples, duplicates skipped, and the final size of the merged dataset.


