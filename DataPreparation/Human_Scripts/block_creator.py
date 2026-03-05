import os
import csv
from tqdm import tqdm


class BlockCreator:
    def __init__(self, folder_path, metadata_csv, block_size, output_csv_path, blocks_folder="blocks_10k", selected_centuries=None):
        self.folder_path = folder_path
        self.metadata_csv = metadata_csv
        self.selected_centuries = selected_centuries
        self.block_size = block_size
        self.file_info = []
        self.blocks = []
        self.output_csv_path = output_csv_path
        self.blocks_folder = blocks_folder

    def process_files(self):
        # Load filename->year from the metadata CSV
        filename_to_year = {}
        with open(self.metadata_csv, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                filename = row.get("Filename", "").strip()
                year = row.get("Year", "").strip()
                if filename and year:
                    try:
                        filename_to_year[filename] = int(year)
                    except ValueError:
                        continue

        for century in self.selected_centuries:
            century_folder = os.path.join(self.folder_path, f"{century}_century")
            if not os.path.isdir(century_folder):
                print(f"Warning: {century}_century folder does not exist.", flush=True)
                continue

            for decade_folder in os.listdir(century_folder):
                if not decade_folder.endswith("_decade"):
                    continue
                decade_path = os.path.join(century_folder, decade_folder)
                for file in os.listdir(decade_path):
                    if not file.endswith(".txt"):
                        continue
                    year = filename_to_year.get(file)
                    if year:
                        self.file_info.append((os.path.join(decade_path, file), year))

        self.file_info.sort(key=lambda x: x[1])
        print(f"Processed {len(self.file_info)} files", flush=True)
                                
    def process_balanced_folder(self, metadata_csv):
        if not os.path.exists(metadata_csv):
            print(f"Metadata file not found: {metadata_csv}", flush=True)
            return

        filename_to_year = {}
        with open(metadata_csv, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                filename = row.get("Filename", "").strip()
                year = row.get("Year", "").strip()
                if filename and year:
                    try:
                        filename_to_year[filename] = int(year)
                    except ValueError:
                        continue

        # DEBUG
        print(f"CSV columns: {reader.fieldnames}")
        print(f"Sample CSV filenames: {list(filename_to_year.keys())[:5]}")

        found_files = []
        for decade_folder in os.listdir(self.folder_path):
            decade_path = os.path.join(self.folder_path, decade_folder)
            if not os.path.isdir(decade_path):
                continue
            for file in os.listdir(decade_path):
                if not file.endswith(".txt"):
                    continue
                found_files.append(file)

        # DEBUG
        print(f"Sample disk filenames: {found_files[:5]}")
        print(f"Total .txt files on disk: {len(found_files)}")

    def split_into_blocks(self):
        """Progressively read files, extract `block_size` characters per block, determine associated decade."""
        os.makedirs(self.blocks_folder, exist_ok=True)

        current_text = ""
        years_in_block = []  
        block_number = 1
        file_index = 0 

        with tqdm(total=None, desc="Splitting into blocks", unit="block") as pbar:
            while file_index < len(self.file_info):
                # Read next file if current text is empty
                while len(current_text) < self.block_size and file_index < len(self.file_info):
                    file_path, year = self.file_info[file_index]
                    with open(file_path, 'r', encoding='utf-8') as file:
                        file_content = file.read()
                        current_text += file_content
                        years_in_block.append(year)

                    file_index += 1 

                if len(current_text) == 0:
                    break  
                
                block_content = current_text[:self.block_size]
                current_text = current_text[self.block_size:]

                if years_in_block:
                    mean_year = sum(years_in_block) / len(years_in_block)
                    associated_decade = (int(mean_year) // 10) * 10 
                else:
                    associated_decade = "unknown"

                initial_letter = block_content[0] if block_content else ""
                last_letter = block_content[-1] if block_content else ""

                block_filename = f"block_{block_number}.txt"
                self.blocks.append({
                    "block_number": block_number,
                    "file_name": block_filename, 
                    "initial_letter": initial_letter,
                    "last_letter": last_letter,
                    "decade": associated_decade,
                })

                block_file_path = os.path.join(self.blocks_folder, block_filename)
                with open(block_file_path, 'w', encoding='utf-8') as block_file:
                    block_file.write(block_content)

                last_year_used = years_in_block[-1] if years_in_block else None
                years_in_block = [last_year_used] if last_year_used else []

                block_number += 1
                pbar.update(1)

    def save_results(self):
        """Save block metadata to CSV file."""
        os.makedirs(os.path.dirname(self.output_csv_path), exist_ok=True)

        with open(self.output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ["block_number", "file_name", "start_pos", "end_pos", "initial_letter", "last_letter",
                          "decade"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            writer.writerows(self.blocks)

    def run(self):
        """Execute the full process."""
        print("Processing files by release date...")
        if self.selected_centuries:
            self.process_files()
        else:
            self.process_balanced_folder(self.metadata_csv)
        print("Splitting text into blocks...")
        self.split_into_blocks()
        print("Saving results...")
        self.save_results()
        print("Process completed!")
