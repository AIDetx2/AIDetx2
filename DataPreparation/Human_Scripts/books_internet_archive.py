import math
import os
import csv
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import requests
import time
from tqdm import tqdm


class OpenLibraryDownloader:
    def __init__(self, output_dir="openlibrary_english_texts", existing_csv="files_original_release_date.csv",
                 output_csv="openlibrary_downloaded_texts.csv", max_books_per_year=8):
        self.lock = threading.Lock()
        self.output_dir = output_dir
        self.existing_csv = existing_csv
        self.output_csv = output_csv
        self.max_books_per_year = max_books_per_year  # NEW
        self.base_url = "https://openlibrary.org/search.json"
        self.download_url_template = "https://archive.org/download/{}/{}.txt"

        os.makedirs(self.output_dir, exist_ok=True)
        self.existing_ids = self.load_existing_gutenberg_ids()
        self.downloaded = 0
        self.books_per_year = {}  # NEW: {year_str: count}

    def load_existing_gutenberg_ids(self):
        existing_ids = set()
        if not os.path.exists(self.existing_csv):
            return existing_ids
        with open(self.existing_csv, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    existing_ids.add(int(row["Filename"].replace(".txt", "")))
                except ValueError:
                    continue
        return existing_ids

    def search_books(self, page=1, year=None):
        if year:
            params = {
                "q": "language:eng",
                "lang": "eng",
                "has_fulltext": "true",
                "mode": "ebooks",
                'public_scan_b': "true",
                "page": page,
                "limit": 100,
                "first_publish_year": year
            }
        else:
            params = {
                "q": "language:eng",
                "lang": "eng",
                "has_fulltext": "true",
                "mode": "ebooks",
                'public_scan_b': "true",
                "page": page,
                "limit": 100,
            }

        while True:
            try:
                with self.lock:
                    response = requests.get(self.base_url, params=params)
                    if response.status_code == 200:
                        return response.json()
                    elif response.status_code in {429, 403}:
                        print("Rate limit hit. Sleeping for 5 minutes...", flush=True)
                        time.sleep(300)
                    elif response.status_code in {500, 503}:
                        print("Server problem, trying again in 1 minute...", flush=True)
                        time.sleep(60)
                    else:
                        print(f"Error: Status {response.status_code}", flush=True)
                        return None
            except requests.exceptions.RequestException as e:
                print(f"Network error: {e}. Retrying in 5 minutes...", flush=True)
                time.sleep(300)

    def load_existing_downloads(self):
        existing = set()
        if not os.path.exists(self.output_csv):
            return existing
        with open(self.output_csv, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing.add(row["Filename"])
        return existing

    def load_existing_books_per_year(self):  # NEW: for resuming correctly
        counts = {}
        if not os.path.exists(self.output_csv):
            return counts
        with open(self.output_csv, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                year = row.get("Year", "")
                if year:
                    counts[year] = counts.get(year, 0) + 1
        return counts

    def download_books(self):
        print("Fetching first page to determine total pages...", flush=True)
        first_data = self.search_books(page=1)
        if not first_data or "docs" not in first_data:
            print("Failed to fetch initial page.", flush=True)
            return

        num_found = first_data.get("numFound", 0)
        limit = 100
        total_pages = math.ceil(num_found / limit)
        print(f"Total results found: {num_found}. Total pages to fetch: {total_pages}", flush=True)

        # Shared data and synchronization
        existing_downloads = self.load_existing_downloads()

        # Create file if needed
        if not os.path.exists(self.output_csv):
            with open(self.output_csv, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Filename", "Year"])

        def process_page(page):
            data = self.search_books(page=page)
            if not data or "docs" not in data:
                return []

            docs = data["docs"]
            page_results = []

            for doc in docs:
                result = self.process_doc(doc)
                if result and result[0] not in existing_downloads:
                    with self.lock:
                        existing_downloads.add(result[0])
                    page_results.append(result)

            # Write results with lock
            if page_results:
                with self.lock:
                    with open(self.output_csv, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerows(page_results)
                    self.downloaded += len(page_results)

        print("Starting threaded download...")
        with ThreadPoolExecutor(max_workers=16) as executor:
            list(tqdm(executor.map(process_page, range(1, total_pages + 1)), total=total_pages , desc="Pages"))

        print(f"\nFinished. {self.downloaded} new books saved to {self.output_dir}", flush=True)
        print(f"Metadata saved to {self.output_csv}", flush=True)

    def download_books_in_range(self, start_year, end_year):
        print(f"Downloading books from {start_year} to {end_year}...", flush=True)
        print(f"Cap: {self.max_books_per_year} books per year", flush=True)  # NEW

        existing_downloads = self.load_existing_downloads()

        if not os.path.exists(self.output_csv):
            with open(self.output_csv, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Filename", "Year"])

        self.books_per_year = self.load_existing_books_per_year()  # NEW: load resume state

        # Step 1: Get all (year, page) pairs to process
        year_page_pairs = []
        for year in range(start_year, end_year + 1):
            # NEW: skip years already at cap
            if self.books_per_year.get(str(year), 0) >= self.max_books_per_year:
                continue

            first_data = self.search_books(page=1, year=year)
            if not first_data or "docs" not in first_data:
                continue
            num_found = first_data.get("numFound", 0)
            total_pages = math.ceil(num_found / 100)
            #print(f"  {year}: {num_found} results across {total_pages} pages.")
            year_page_pairs.extend([(year, page) for page in range(1, total_pages + 1)])

        print(f"\nTotal {len(year_page_pairs)} (year, page) tasks to process with threads.")

        # Step 2: Multithreaded processing
        def process_year_page(year_page):
            year, page = year_page
            year_str = str(year)

            # NEW: skip if already at cap
            with self.lock:
                if self.books_per_year.get(year_str, 0) >= self.max_books_per_year:
                    return 0

            data = self.search_books(page=page, year=year)
            if not data or "docs" not in data:
                return 0

            docs = data["docs"]
            page_results = []
            for doc in docs:
                # NEW: stop processing docs once cap is hit for this year
                with self.lock:
                    if self.books_per_year.get(year_str, 0) >= self.max_books_per_year:
                        break

                result = self.process_doc(doc)
                if result and result[0] not in existing_downloads:
                    with self.lock:
                        # NEW: final check inside lock before accepting result
                        if self.books_per_year.get(year_str, 0) >= self.max_books_per_year:
                            # remove file written by process_doc
                            filepath = os.path.join(self.output_dir, result[0])
                            if os.path.exists(filepath):
                                os.remove(filepath)
                            break
                        existing_downloads.add(result[0])
                        self.books_per_year[year_str] = self.books_per_year.get(year_str, 0) + 1
                    page_results.append(result)

            if page_results:
                with self.lock:
                    with open(self.output_csv, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerows(page_results)
                    self.downloaded += len(page_results)

            return len(page_results)

        with ThreadPoolExecutor(max_workers=16) as executor:
            list(tqdm(executor.map(process_year_page, year_page_pairs), total=len(year_page_pairs), desc="Downloading"))

        print(f"\nFinished. {self.downloaded} new books saved.", flush=True)

    def process_doc(self, doc):
        try:
            if "gutenberg" in doc.get("source", []):
                return None
            if "id_gutenberg" in doc:
                return None
            ia_ids:list = doc.get("ia", [])
            if not ia_ids:
                print(f"[FILTERED OUT] all ia_ids removed for doc {doc.get('key')}, original ids: {doc.get('ia', [])[:3]}", flush=True)
                return None
            if any("gutenberg" in ia.lower() or "pg" in ia.lower() for ia in ia_ids):
                return None
            year = doc.get("first_publish_year", None)
            if not year:
                return None

            ia_ids = [
                archive_id for archive_id in ia_ids
                if not (
                        archive_id.startswith("isbn_") or
                        archive_id.startswith("bwb_") or
                        "unse" in archive_id
                )
            ]
            #for archive_id in tqdm(ia_ids, desc=f"Checking for metadata", unit="file", leave=False):
            for archive_id in ia_ids:
                meta_url = f"https://archive.org/metadata/{archive_id}"

                try:
                    meta_resp = requests.get(meta_url, timeout=20)
                    if meta_resp.status_code != 200:
                        print(f"Could not download {meta_url}", flush=True)
                        ia_ids.remove(archive_id)
                        continue
                    metadata = meta_resp.json().get("metadata", {})

                    if metadata.get("access-restricted-item") == "true" or metadata.get("language") != "eng":
                        ia_ids.remove(archive_id)
                        continue

                    collections = metadata.get("collection", [])

                    if isinstance(collections, str):
                        collections = collections.split(";")

                    if "printdisabled" in collections:
                        ia_ids.remove(archive_id)
                        continue

                    if metadata.get("ocr_detected_lang") and metadata["ocr_detected_lang"] != "en":
                        ia_ids.remove(archive_id)
                        continue

                except Exception as e:
                    #print(f"Error fetching metadata for {archive_id}: {e}", flush=True)
                    continue

            ia_ids = sorted(ia_ids, key=len)

            #for archive_id_1 in tqdm(ia_ids, desc=f"Trying IDs", unit="file", leave=False):
            for archive_id_1 in ia_ids:
                if archive_id_1.isdigit() and int(archive_id_1) in self.existing_ids:
                    continue

                filename = f"{archive_id_1}.txt"

                #for archive_id_2 in tqdm(ia_ids, desc=f"Trying IDs for {archive_id_1}", unit="file", leave=False ):
                for archive_id_2 in ia_ids:
                    filepath = os.path.join(self.output_dir, filename)
                    if os.path.exists(filepath):
                        continue
                    try:
                        if not archive_id_2.endswith("_djvu"):
                            archive_id_2 += "_djvu"
                        response = requests.get(self.download_url_template.format(archive_id_1, archive_id_2), timeout=30)
                        if response.status_code == 200:
                            with open(filepath, "w", encoding="utf-8", errors="ignore") as f:
                                f.write(response.text)
                            return [filename, year]
                    except Exception as e:
                        print(f"Error downloading {archive_id_2}: {e}", flush=True)
            return None

        except Exception as e:
            print(f"Error processing doc {doc.get('key')}: {e}", flush=True)
        return None

    def update_missing_years(self):
        print("Checking for missing years in existing files...", flush=True)
        filenames_in_dir = {f for f in os.listdir(self.output_dir) if f.endswith(".txt")}
        existing_metadata = {}
        updated_rows = []

        if os.path.exists(self.output_csv):
            with open(self.output_csv, newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    existing_metadata[row["Filename"]] = row["Year"]

        for filename in tqdm(filenames_in_dir, desc="Checking files"):
            if filename not in existing_metadata or not existing_metadata[filename].strip():
                archive_id = filename.replace(".txt", "")
                meta_url = f"https://archive.org/metadata/{archive_id}"
                try:
                    response = requests.get(meta_url, timeout=20)
                    if response.status_code == 200:
                        metadata = response.json().get("metadata", {})
                        #print(metadata)
                        year = metadata.get("first_publish_year") or metadata.get("date") or metadata.get("year")
                        if year:
                            iso_match = re.match(r"^(\d{4})-\d{2}-\d{2}", year)
                            if iso_match:
                                year = iso_match.group(1)

                            year_matches = re.findall(r"\d{4}", str(year))
                            if len(year_matches) >= 1:
                                nums = list(map(int, year_matches))
                                if len(nums) == 1:
                                    year = str(nums[0])
                                elif len(nums) >= 2:
                                    span = max(nums) - min(nums)
                                    if span <= 20:
                                        year = str((min(nums) + max(nums)) // 2)
                                    else:
                                       #print(f"Too wide range for {filename}: {year}", flush=True)
                                        updated_rows.append([filename, ""])
                                        continue
                            else:
                                updated_rows.append([filename, ""])
                                continue

                            year = str(year).replace("c", "").replace("[", "").replace("]", "").replace("?", "") if year else ""

                            if re.match(r"^\d{3}-$", year):
                                year = year.replace("-", "0")

                            if re.match(r"^\d{2}--$", year):
                                updated_rows.append([filename, ""])
                                continue

                            if '-' in year:
                                parts = year.split('-')
                                try:
                                    # Handle the short end like '1919-67'
                                    if len(parts) == 2 and parts[0].isdigit():
                                        start = int(parts[0])
                                        end_part = parts[1]

                                        if len(end_part) == 2:
                                            end = int(str(start)[:2] + end_part)
                                        elif len(end_part) == 4:
                                            end = int(end_part)
                                        else:
                                            raise ValueError("Invalid end year")

                                        if end < start:
                                            raise ValueError("End year before start year")

                                        span = end - start
                                        if span <= 15:
                                            return str((start + end) // 2)
                                        else:
                                            print(f"Too wide year range for {filename}: {year}", flush=True)
                                            updated_rows.append([filename, ""])
                                            continue
                                except Exception as e:
                                    print(f"Invalid year range for {filename}: {year} ({e})", flush=True)
                                    updated_rows.append([filename, ""])
                                    continue

                            if year.isdigit():
                                updated_rows.append([filename, year])
                            else:
                                print(f"Invalid year for {filename}: {year}", flush=True)
                                updated_rows.append([filename, ""])
                        else:
                            print(f"Could not find release year for {archive_id}", flush=True)
                            updated_rows.append([filename, ""])

                    else:
                        updated_rows.append([filename, ""])
                except Exception as e:
                    print(f"Error fetching metadata for {filename}: {e}", flush=True)
                    updated_rows.append([filename, ""])
            else:
                updated_rows.append([filename, existing_metadata[filename]])

        # Save full updated metadata
        with open(self.output_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Filename", "Year"])
            writer.writerows(updated_rows)

        print(f"Updated year information saved to {self.output_csv}", flush=True)


if __name__ == "__main__":
    downloader = OpenLibraryDownloader(
        output_dir="../../Dataset/Openlibrary_texts",
        existing_csv="../../Dataset/files_original_release_date.csv",
        output_csv="../../Dataset/openlibrary_new_texts.csv",
        max_books_per_year=8
    )
    #downloader.update_missing_years()
    #downloader.download_books()

    downloader.download_books_in_range(start_year=1800, end_year=2017)