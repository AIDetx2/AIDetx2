import json
import os
import glob
import re

input_folder = "/home/diogo/Documentos/File-Managers/dataset_blocks"
output_file = "output.jsonl"

with open(output_file, "w", encoding="utf-8") as out_f:
    for txt_file in glob.glob(os.path.join(input_folder, "*.txt")):
        with open(txt_file, "r", encoding="utf-8") as f:
            text = f.read().replace("\n", " ")
            text = re.sub(r" +", " ", text).strip()
        record = {"label": "human", "text": text}
        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Done!")