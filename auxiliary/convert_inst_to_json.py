import re
import json
import argparse

def convert_inst_to_json(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as f:
        text = f.read()

    pattern = r"<s>\[INST\] (.*?) \[/INST\] (.*?) </s>"
    pairs = re.findall(pattern, text, re.DOTALL)

    records = [{"instruction": q.strip(), "output": a.strip()} for q, a in pairs]

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"[✓] Converted {len(records)} pairs → {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert <s>[INST]…[/INST]…</s> txt to JSON for Tilabot training")
    parser.add_argument("input_file", help="Path ke file txt input")
    parser.add_argument("output_file", help="Path ke file JSON output")
    args = parser.parse_args()

    convert_inst_to_json(args.input_file, args.output_file)