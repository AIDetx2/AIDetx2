import requests
import time
import json
from pathlib import Path
import re


# falta limpar chapters e parte inicial de cada livro(ou retiro só algumas partes)
#vai deixar de ser usado

class GutenbergDownloader:
    def __init__(self, output_dir="gutenberg_dataset"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.gutendex_api = "https://gutendex.com/books"
        self.base_url = "https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"
        self.alt_url = "https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
        self.json_path = self.output_dir / "books_dataset.json"
    
    def clean_gutenberg_text(self, text):
        """Remove cabeçalhos e rodapés padrão do Project Gutenberg"""
        start = re.search(r"\*\*\* START OF (THE|THIS) PROJECT GUTENBERG EBOOK .* \*\*\*", text)
        end = re.search(r"\*\*\* END OF (THE|THIS) PROJECT GUTENBERG EBOOK .* \*\*\*", text)
        if start and end:
            text = text[start.end():end.start()]
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def get_english_books(self, limit=2000):
        print(f"Fetching {limit} English books from Gutendex API...")
        print("=" * 50)
        english_books = []
        page = 1

        while len(english_books) < limit:
            try:
                response = requests.get(
                    self.gutendex_api,
                    params={'languages': 'en', 'page': page},
                    timeout=15
                )

                if response.status_code != 200:
                    print(f"API error: {response.status_code}")
                    break

                data = response.json()
                for book in data.get('results', []):
                    book_id = book.get('id')
                    title = book.get('title', 'Unknown')
                    author = (
                        book.get('authors', [{}])[0].get('name', 'Unknown')
                        if book.get('authors') else 'Unknown'
                    )
                    formats = book.get('formats', {})
                    has_text = any('text/plain' in fmt for fmt in formats.keys())

                    if has_text and book_id:
                        english_books.append({
                            'id': book_id,
                            'title': title,
                            'author': author
                        })
                        if len(english_books) >= limit:
                            break

                print(f"Fetched {len(english_books)} books (page {page})...")
                if not data.get('next') or len(english_books) >= limit:
                    break

                page += 1
                time.sleep(0.5)

            except Exception as e:
                print(f"Error fetching from Gutendex: {e}")
                break

        print(f"\n✓ Found {len(english_books)} English books with text format")
        return english_books

    """ def strip_gutenberg_headers(self, text):
        start_markers = [
            "*** START OF THIS PROJECT GUTENBERG",
            "*** START OF THE PROJECT GUTENBERG",
            "*END*THE SMALL PRINT",
        ]
        end_markers = [
            "*** END OF THIS PROJECT GUTENBERG",
            "*** END OF THE PROJECT GUTENBERG",
            "End of the Project Gutenberg",
            "End of Project Gutenberg",
        ]

        start_idx = 0
        for marker in start_markers:
            idx = text.find(marker)
            if idx != -1:
                start_idx = text.find('\n', idx) + 1
                break

        end_idx = len(text)
        for marker in end_markers:
            idx = text.find(marker)
            if idx != -1:
                end_idx = idx
                break

        return text[start_idx:end_idx].strip()
 """
    def download_book(self, book_id):
        try:
            response = requests.get(self.base_url.format(book_id=book_id), timeout=30)
            if response.status_code == 200:
                return response.text
        except:
            pass

        try:
            response = requests.get(self.alt_url.format(book_id=book_id), timeout=30)
            if response.status_code == 200:
                return response.text
        except:
            pass

        return None

    def download_books(self, books_info, delay=2):
        successful = 0
        failed = []

        print(f"\nDownloading {len(books_info)} English books...")
        print("=" * 50)

        with open(self.json_path, 'w', encoding='utf-8') as json_file:
            for i, book in enumerate(books_info, 1):
                book_id = book['id']
                title = book.get('title', 'Unknown')[:50]
                author = book.get('author', 'Unknown')
                print(f"[{i}/{len(books_info)}] {book_id}: {title}...", end=" ")

                text = self.download_book(book_id)
                if text:
                    clean_text = self.clean_gutenberg_text(text)
                    if len(clean_text) < 1000:
                        print("✗ Too short")
                        failed.append(book_id)
                        continue

                    # Write JSONL entry
                    entry = {
                        "label": f"{title} - {author}",
                        "text": clean_text
                    }
                    json_file.write(json.dumps(entry, ensure_ascii=False) + "\n")

                    print(f"✓ ({len(clean_text):,} chars)")
                    successful += 1
                else:
                    print("✗ Failed")
                    failed.append(book_id)

                time.sleep(delay)

        print(f"\n{'=' * 50}")
        print(f"Download complete!")
        print(f"Successfully downloaded: {successful}/{len(books_info)}")
        if failed:
            print(f"Failed: {len(failed)} books")
        print(f"\nJSONL file saved at: {self.json_path}")

        return successful, failed


if __name__ == "__main__":
    downloader = GutenbergDownloader(output_dir="gutenberg_dataset")

    print("Project Gutenberg English Book Downloader (JSONL Output)")
    print("=" * 50)

    english_books = downloader.get_english_books(limit=500)
    if not english_books:
        print("Failed to fetch books from Gutendex API")
        exit(1)

    successful, failed = downloader.download_books(english_books, delay=2)

    print(f"\n{'=' * 50}")
    print(f"All done!")
    print(f"Books saved to: {downloader.json_path.absolute()}")
    print(f"Total English books downloaded: {successful}")