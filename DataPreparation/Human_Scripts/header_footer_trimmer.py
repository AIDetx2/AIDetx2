import multiprocessing
import re
import os
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


# Function to determine encoding based on filename suffix
def get_encoding_from_filename(filename):
    if "-0" in filename:
        return 'utf-8'
    elif "-8" in filename:
        return 'iso-8859-1'
    else:
        return 'ascii'  # Attempt 'ascii' first for files without suffix


# Function to trim header and footer
def trim_gutenberg_text(file_path, output_path, encoding):
    try:
        with open(file_path, 'r', encoding=encoding) as file:
            content = file.read()
        print("Opened file:", file_path)

        # Trim the header
        content = re.sub(
            r"(?s).*?(?:\*\*\* START OF THIS PROJECT GUTENBERG EBOOK|\bSTART OF THE PROJECT GUTENBERG EBOOK\b).*?\n",
            "", content, 1)

        # Trim the footer
        content = re.sub(
            r"(?s)(?:\*\*\* END OF THIS PROJECT GUTENBERG EBOOK|\bEND OF THE PROJECT GUTENBERG EBOOK\b).*",
            "", content, 1)

        # Write the trimmed content to the output file
        print("here")
        with open(output_path, 'w', encoding='utf-8') as output_file:
            output_file.write(content)
            print("Wrote")

    except UnicodeDecodeError as e:
        # Fallback to ISO-8859-1 if ascii fails
        if encoding == 'ascii':
            trim_gutenberg_text(file_path, output_path, 'iso-8859-1')
    except IOError as e:
        print(f"Error processing {file_path}: {e}")
    except Exception as e:
        print(f"Error processing {file_path}: {e}")


# Function to get the sizes of files and return them sorted from smallest to largest
def get_sorted_files_by_size(input_dir):
    files = [(f, os.path.getsize(os.path.join(input_dir, f))) for f in os.listdir(input_dir) if f.endswith(".txt")]
    return sorted(files, key=lambda x: x[1])


# Function to check if the base file (ignoring encoding) already exists in the output directory
def get_existing_files(output_dir):
    """Return a set of filenames that already exist in the output directory (without encoding suffix)."""
    return {re.sub(r'(-0|-8)?\.txt$', '.txt', f) for f in os.listdir(output_dir) if f.endswith(".txt")}


# Process directory and trim texts using parallel processing in batches (from smallest to largest files)
def process_directory(input_dir, output_dir, batch_size=100):
    os.makedirs(output_dir, exist_ok=True)
    sorted_files = get_sorted_files_by_size(input_dir)

    # Get the set of already processed files to skip them
    processed_files = get_existing_files(output_dir)

    # Filter out files that are already processed
    files_to_process = [
        (filename, size) for filename, size in sorted_files
        if re.sub(r'(-0|-8)?\.txt$', '.txt', filename) not in processed_files
    ]

    print(f"Found {len(files_to_process)} files to process out of {len(sorted_files)}.")

    num_threads = multiprocessing.cpu_count()  # Get number of CPU cores
    print(f"Processing {len(files_to_process)} files using {num_threads} threads")

    # Process files in batches
    for i in range(0, len(files_to_process), batch_size):
        batch = files_to_process[i:i + batch_size]
        total_batch_size = sum(size for _, size in batch) / (1024 * 1024)  # Convert size to MB

        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [
                executor.submit(process_file, input_dir, output_dir, filename)
                for filename, _ in batch
            ]

            # Create tqdm progress bar and update for each completed future
            with tqdm(total=len(futures), desc=f"Processing batch {i // batch_size + 1}, total_size: {total_batch_size:.2F} MB") as pbar:
                for future in as_completed(futures):
                    future.result()  # Wait for completion of each task
                    pbar.update(1)  # Update progress bar for each completed task

    print(f"Processed {len(files_to_process)} files in total.")


# Individual file processing function
def process_file(input_dir, output_dir, filename):
    input_file = os.path.join(input_dir, filename)

    # Create a base filename (without encoding suffix)
    output_file_base = re.sub(r'(-0|-8)?\.txt$', '.txt', filename)
    output_file = os.path.join(output_dir, output_file_base)

    # Skip if the base file already exists in the output directory
    if os.path.exists(output_file):
        return

    encoding = get_encoding_from_filename(filename)

    if encoding == "ascii" or encoding == 'iso-8859-1':
        pass
    else:
        # Trim the text and handle the different encodings
        trim_gutenberg_text(input_file, output_file, encoding)


# Example usage
input_directory = "/home/diogo/Dataset/Openlibrary_texts"
output_directory = "trimmed_texts_open_library"
process_directory(input_directory, output_directory)
