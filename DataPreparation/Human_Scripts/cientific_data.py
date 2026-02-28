import os
import json
import time
import requests
import feedparser
import fitz  # PyMuPDF
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import re
import unicodedata
from unidecode import unidecode


def normalize_text_for_training(text: str) -> str:
    text = text.replace('\n', ' ')
    text = text.replace('\r', ' ')
    
    # Normalize Unicode
    text = unicodedata.normalize("NFKC", text)
    
    text = unidecode(text)
    
    text = re.sub(r"[\x00-\x08\x0B-\x0C\x0E-\x1F\x7F]", "", text)
    
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    
    text = re.sub(r" {2,}", " ", text)
    
    text = text.strip()
    return text
    

def extract_base_id(arxiv_id: str) -> str:
    """
    Extract base ID without version suffix.
    """
    return re.sub(r'v\d+$', '', arxiv_id)


def normalize_title(title: str) -> str:
    """
    Normalize title for comparison by:
    - Converting to lowercase
    - Removing punctuation and special chars
    - Removing extra whitespace
    - Removing common LaTeX artifacts
    """
    title = title.lower()
    
    title = re.sub(r'\$.*?\$', '', title)
    title = re.sub(r'\\[a-zA-Z]+\{.*?\}', '', title)
    title = re.sub(r'\\[a-zA-Z]+', '', title)
    
    title = re.sub(r'[^\w\s]', '', title)
    
    title = re.sub(r'\s+', ' ', title)
    
    return title.strip()


def chunk_list(lst, chunk_size):
    """Split a list into chunks of specified size."""
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]


# -------------------------------
# Fetch paper metadata from arXiv
# -------------------------------
def get_arxiv_papers_single_query(query, max_results=2000, year_filter=None, seen_base_ids=None, seen_titles=None):
    """
    Fetch papers from arXiv for a single query with pagination support.
    """
    if seen_base_ids is None:
        seen_base_ids = set()
    if seen_titles is None:
        seen_titles = set()
        
    base_url = "https://export.arxiv.org/api/query"
    papers = []
    
    # Enforce arXiv API limits
    if max_results > 30000:
        max_results = 30000
    
    # arXiv API max slice size is 2000
    batch_size = 2000
    start = 0
    
    # Counters for debugging
    total_fetched = 0
    total_duplicates = 0
    total_filtered_by_year = 0
    
    while start < max_results:
        # Calculate how many results to fetch in this batch
        remaining = max_results - start
        current_batch_size = min(batch_size, remaining)
        
        params = f"search_query={query}&start={start}&max_results={current_batch_size}&sortBy=submittedDate&sortOrder=ascending"
        
        try:
            print(f"   🔄 Batch: start={start}, requesting={current_batch_size}")
            response = requests.get(f"{base_url}?{params}", timeout=30)
            response.raise_for_status()
            feed = feedparser.parse(response.text)
            
            # If no entries returned, we've reached the end
            if not feed.entries:
                print(f"   📭 No more papers at start={start}")
                break
            
            total_fetched += len(feed.entries)
            print(f"   📥 Got {len(feed.entries)} papers")
            
            batch_added = 0
            batch_duplicates = 0
            batch_filtered = 0
            
            for entry in feed.entries:
                try:
                    year = datetime.strptime(entry.published, "%Y-%m-%dT%H:%M:%SZ").year
                except Exception as e:
                    continue
                
                # Extract full ID and base ID
                full_id = entry.id.split("/")[-1]
                arxiv_id_from_url = entry.id.split("/abs/")[-1]
                base_id = extract_base_id(full_id)

                pdf_id = extract_base_id(arxiv_id_from_url)
                
                # Normalize title for comparison
                title = entry.title
                normalized_title = normalize_title(title)
                
                # Check year filter
                if year_filter is not None and year > year_filter:
                    batch_filtered += 1
                    total_filtered_by_year += 1
                    continue
                
                # Skip duplicates
                if base_id in seen_base_ids:
                    batch_duplicates += 1
                    total_duplicates += 1
                    continue
                
                if normalized_title in seen_titles:
                    batch_duplicates += 1
                    total_duplicates += 1
                    continue
                
                # Add paper
                seen_base_ids.add(base_id)
                seen_titles.add(normalized_title)
                
                # Construct proper PDF URL using base_id (without version)
                # Format: http://arxiv.org/pdf/1234.5678.pdf
                pdf_url = f"https://arxiv.org/pdf/{pdf_id}.pdf"
                
                papers.append({
                    "id": base_id,
                    "full_id": full_id,
                    "title": title,
                    "pdf_url": pdf_url,
                    "year": year
                })
                batch_added += 1
            
            print(f"      ✅ Added: {batch_added} | ⏭️ Dup: {batch_duplicates} | 🚫 Year: {batch_filtered}")
            
            # Move to next batch
            start += current_batch_size
            
            # REQUIRED: 3 second delay between API calls
            if start < max_results and feed.entries:
                time.sleep(3)
            
        except Exception as e:
            print(f"   ❌ Error at start={start}: {e}")
            break
    
    print(f"   📊 Query summary: {len(papers)} papers added (fetched: {total_fetched}, dup: {total_duplicates}, filtered: {total_filtered_by_year})")
    return papers, seen_base_ids, seen_titles


def get_arxiv_papers(categories, max_results_per_category=500, year_filter=None, category_chunk_size=10):
    """
    Fetch papers from arXiv by querying categories in chunks.
    This avoids URL length issues with too many categories.
    
    Args:
        categories: List of arXiv category codes
        max_results_per_category: Max results per category group
        year_filter: Maximum year (inclusive)
        category_chunk_size: Number of categories to query at once
    """
    all_papers = []
    seen_base_ids = set()
    seen_titles = set()
    
    # Split categories into chunks
    category_chunks = list(chunk_list(categories, category_chunk_size))
    
    print(f"📚 Querying {len(categories)} categories in {len(category_chunks)} chunks of {category_chunk_size}")
    print(f"📅 Year filter: <= {year_filter if year_filter else 'None'}")
    print(f"📊 Max results per chunk: {max_results_per_category}\n")
    
    for chunk_idx, cat_chunk in enumerate(category_chunks, 1):
        print(f"\n{'='*60}")
        print(f"🔍 Chunk {chunk_idx}/{len(category_chunks)}: {cat_chunk[0]} to {cat_chunk[-1]}")
        print('='*60)
        
        # Build query for this chunk
        cat_query = "+OR+".join([f"cat:{c}" for c in cat_chunk])
        query = f"({cat_query})"
        
        # Fetch papers for this chunk
        chunk_papers, seen_base_ids, seen_titles = get_arxiv_papers_single_query(
            query, 
            max_results=max_results_per_category,
            year_filter=year_filter,
            seen_base_ids=seen_base_ids,
            seen_titles=seen_titles
        )
        
        all_papers.extend(chunk_papers)
        print(f"   💾 Total unique papers collected so far: {len(all_papers)}")
        
        # Delay between chunks
        if chunk_idx < len(category_chunks):
            print(f"   ⏳ Waiting 3 seconds before next chunk...")
            time.sleep(3)
    
    print(f"\n{'='*60}")
    print(f"✅ FINAL: Collected {len(all_papers)} unique papers across all categories")
    print(f"{'='*60}\n")
    
    return all_papers


# -------------------------------
# Download PDF
# -------------------------------
def download_pdf(pdf_url, out_dir="../pdfs", max_retries=3):
    os.makedirs(out_dir, exist_ok=True)
    
    # Extract ID from URL
    pdf_id = pdf_url.split("/")[-1].replace(".pdf", "")
    base_pdf_id = extract_base_id(pdf_id)
    path = os.path.join(out_dir, base_pdf_id + ".pdf")

    if os.path.exists(path):
        # Check if file is valid (not empty, not HTML error page)
        if os.path.getsize(path) > 1000:  # At least 1KB
            return path
        else:
            print(f"⚠️  Removing corrupted file: {base_pdf_id}")
            os.remove(path)
    
    # Add headers
    headers = {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'application/pdf',
    }
    
    for attempt in range(max_retries):
        try:
            # Add delay before download to respect rate limits
            time.sleep(2)  # 2 second delay before each download
            
            print(f"🔽 Downloading {base_pdf_id} (attempt {attempt + 1}/{max_retries})...")
            r = requests.get(pdf_url, headers=headers, timeout=60, allow_redirects=True)
            r.raise_for_status()
            
            # Check if we got HTML instead of PDF
            content_type = r.headers.get('content-type', '')
            if 'text/html' in content_type or b'<!DOCTYPE' in r.content[:100]:
                print(f"⚠️  Got HTML instead of PDF for {base_pdf_id}. Likely rate limited.")
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 10  # Exponential backoff: 10s, 20s, 30s
                    print(f"   ⏳ Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"❌ Failed after {max_retries} attempts: {base_pdf_id}")
                    return None
            
            # Save PDF
            with open(path, "wb") as f:
                f.write(r.content)
            
            # Verify it's a valid PDF
            if os.path.getsize(path) < 1000:
                print(f"⚠️  Downloaded file too small for {base_pdf_id}")
                os.remove(path)
                if attempt < max_retries - 1:
                    time.sleep(5)
                    continue
                return None
            
            print(f"✅ Downloaded {base_pdf_id} ({os.path.getsize(path) / 1024:.1f} KB)")
            return path
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Error downloading {base_pdf_id} (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 5
                print(f"   ⏳ Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                return None
    
    return None


def extract_text_from_pdf(pdf_path):
    full_text = ""
    try:
        with fitz.open(pdf_path) as doc:
            for page in doc:
                full_text += page.get_text()

        # --- Define possible start patterns ---
        start_patterns = [
            r"\babstract\b",
            r"\bintroduction\b",
            r"\n\d+\s+\S+",
            r"\n\d+\.\s+\S+",
            r"\n\d+\.\d+\s+\S+",
            r"\n[I|V|X]+\.\s+\S+",
        ]

        start_idx = 0
        for pattern in start_patterns:
            match = re.search(pattern, full_text, re.IGNORECASE)
            if match:
                start_idx = match.end()
                break

        main_text = full_text[start_idx:]

        # --- Define possible end patterns ---
        end_patterns = [
            r"\bReferences\b",
            r"\bBibliography\b",
            r"\bWorks Cited\b",
            r"\n\d+\s+References",
            r"\n\d+\.\s+References",
            r"\nReferences\s*\n",
        ]

        end_idx = len(main_text)
        for pattern in end_patterns:
            match = re.search(pattern, main_text, re.IGNORECASE)
            if match:
                end_idx = match.start()
                break

        main_text = main_text[:end_idx]
        return main_text.strip()

    except Exception as e:
        print(f"❌ Error extracting text from {pdf_path}: {e}")
        return ""


# ============================================
# SET THIS TO RESUME FROM A SPECIFIC PAPER
# ============================================
START_FROM_PAPER = 31999  # Change this number to resume (e.g., 500 to start from paper 500)
# ============================================


def build_dataset(categories, year=None, max_results_per_category=500, target_size_bytes=1_500_000_000, category_chunk_size=10):
    """
    Build dataset from arXiv papers.
    
    Args:
        categories: List of arXiv category codes
        year: Maximum year for papers (inclusive, gets papers <= this year)
        max_results_per_category: Max results per category chunk
        target_size_bytes: Stop when dataset reaches this size
        category_chunk_size: Number of categories to query together
    """
    papers = get_arxiv_papers(
        categories, 
        max_results_per_category=max_results_per_category,
        year_filter=year,
        category_chunk_size=category_chunk_size
    )
    
    if not papers:
        print("⚠️  No papers found! Check your query and year filter.")
        return

    os.makedirs("datasets", exist_ok=True)
    output_path = os.path.join("Human_Scripts/datasets", "arxiv_dataset.jsonl")
    
    # Calculate current dataset size if resuming
    total_bytes = 0
    papers_in_dataset = 0
    if START_FROM_PAPER > 0 and os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                total_bytes += len(line.encode("utf-8"))
                papers_in_dataset += 1
        print(f"📊 Resuming from paper {START_FROM_PAPER}")
        print(f"📊 Current dataset: {papers_in_dataset} papers, {total_bytes/1_000_000:.2f} MB\n")
        file_mode = "a"  # Append mode
    else:
        print(f"📊 Starting fresh build\n")
        file_mode = "w"  # Write mode (overwrite)

    print(f"\n📥 Processing {len(papers)} papers (starting from index {START_FROM_PAPER})...\n")
    print(f"⚠️  Note: Downloads are rate-limited to avoid captcha. This will take time.\n")
    
    papers_processed = 0
    papers_added = 0
    
    # Open file in appropriate mode
    with open(output_path, file_mode, encoding="utf-8") as outfile:
        for idx, paper in enumerate(papers, 1):
            # Skip papers before START_FROM_PAPER
            if idx <= START_FROM_PAPER:
                continue
                
            if total_bytes >= target_size_bytes:
                print(f"\n🛑 Target of {target_size_bytes/1_000_000_000:.1f} GB reached. Stopping early.")
                break
            
            papers_processed += 1
            print(f"\n[{idx}/{len(papers)}] Processing {paper['id']}...")
            
            pdf_path = download_pdf(paper["pdf_url"])
            if pdf_path:
                text = extract_text_from_pdf(pdf_path)
                text = normalize_text_for_training(text)
                if text.strip():
                    entry = {
                        "label": "human",
                        "text": text
                    }
                    
                    # Write immediately to file
                    outfile.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    outfile.flush()  # Force write to disk
                    
                    text_bytes = len(text.encode("utf-8"))
                    total_bytes += text_bytes
                    papers_added += 1
                    
                    print(f"   ✅ Added | {text_bytes/1024:.1f} KB | Total: {total_bytes/1_000_000:.2f} MB | Papers: {papers_in_dataset + papers_added}")
                else:
                    print(f"   ⚠️  No text extracted")
            else:
                print(f"   ❌ Download failed")

    print(f"\n{'='*80}")
    print(f"✅ DATASET BUILD COMPLETE")
    print(f"{'='*80}")
    print(f"Papers processed this run: {papers_processed}")
    print(f"Papers added this run: {papers_added}")
    print(f"Total papers in dataset: {papers_in_dataset + papers_added}")
    print(f"Final size: {total_bytes/1_000_000_000:.2f} GB")
    print(f"💡 To resume, set START_FROM_PAPER = {START_FROM_PAPER + papers_processed}")


# -------------------------------
# Run it
# -------------------------------
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    categories_file = os.path.join(script_dir, "arxiv_categories.json")
    
    with open(categories_file) as json_data:
        categories = []
        data = json.load(json_data)
        for key, value in data.items():
            categories.append(key)
    
    print(f"📚 Total categories loaded: {len(categories)}\n")
    
    build_dataset(
        categories, 
        year=2017, 
        max_results_per_category=1000,
        category_chunk_size=2
    )