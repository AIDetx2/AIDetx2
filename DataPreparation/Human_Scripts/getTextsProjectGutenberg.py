"""Project Gutenberg text downloader module.

This module provides functionality to download and extract text files
from Project Gutenberg's repository.
"""

import os
import subprocess
from io import BytesIO
from typing import List, Optional
from zipfile import ZipFile

import requests
from bs4 import BeautifulSoup


class GutenbergDownloader:
    """Downloads and processes text files from Project Gutenberg.

    This class provides methods to download HTML files containing links to
    Project Gutenberg books and extract text files from zip archives.

    Args:
        url: The Project Gutenberg harvest URL for downloading books.
        output_dir: Directory where downloaded files will be stored.
    """

    def __init__(
        self,
        url: str = "http://www.gutenberg.org/robot/harvest?filetypes[]=txt&langs[]=en",
        output_dir: str = "gutenberg_english_texts"
    ) -> None:
        self.url = url
        self.output_dir = output_dir
        self.wget_command = (
            f'wget -w 2 -m -H '
            f'--exclude-domains=aleph.gutenberg.org '
            f'"{self.url}" -P {self.output_dir}'
        )

        # Ensure the output directory exists
        os.makedirs(self.output_dir, exist_ok=True)

    def download_books_htmls(self) -> None:
        """Downloads the HTML files containing links to Project Gutenberg's books.

        Raises:
            subprocess.CalledProcessError: If the wget command fails.
        """
        try:
            print(f"Downloading English text files from Project Gutenberg to '{self.output_dir}'...")
            # Use subprocess to run the wget command
            subprocess.run(self.wget_command, shell=True, check=True)
            print("Download completed successfully.")
        except subprocess.CalledProcessError as e:
            print(f"Error occurred during download: {e}")

    def process_html_files(self, html_dir: Optional[str] = None) -> None:
        """Processes downloaded HTML files to extract and download zip links.

        Args:
            html_dir: Directory containing HTML files. If None, uses default path.
        """
        if not html_dir:
            html_dir = os.path.join(self.output_dir, "www.gutenberg.org", "robot")

        for root, dirs, files in os.walk(html_dir):
            for file in files:
                html_file = os.path.join(root, file)
                print(f"Processing {html_file}...")
                zip_links = self.extract_zip_links_from_html(html_file)

                # Download and extract each zip file
                for zip_link in zip_links:
                    self.download_and_extract_zip(zip_link)

    def extract_zip_links_from_html(self, html_file: str) -> List[str]:
        with open(html_file, 'r', encoding='utf-8') as file:
            soup = BeautifulSoup(file, 'html.parser')

        zip_links = []
        for link in soup.find_all('a', href=True):
            if link['href'].endswith(".zip"):
                fixed_url = link['href'].replace(
                    "aleph.gutenberg.org",
                    "gutenberg.pglaf.org"
                )
                zip_links.append(fixed_url)

        return zip_links

    def download_and_extract_zip(self, zip_url: str) -> None:
        """Downloads a ZIP file from Project Gutenberg and extracts text files.

        Args:
            zip_url: URL of the ZIP file to download.
        """
        print(f"Downloading {zip_url}...")
        response = requests.get(zip_url)
        if response.status_code == 200:
            with ZipFile(BytesIO(response.content)) as zip_file:
                # Extract only the .txt files
                for file_name in zip_file.namelist():
                    if file_name.endswith(".txt"):
                        print(f"Extracting {file_name} to {self.output_dir}")
                        zip_file.extract(file_name, self.output_dir)
        else:
            print(f"Failed to download {zip_url}. Status code: {response.status_code}")


def main() -> None:
    """Main function to run the Gutenberg downloader."""
    downloader = GutenbergDownloader()
    downloader.download_books_htmls()
    downloader.process_html_files()


if __name__ == "__main__":
    main()
