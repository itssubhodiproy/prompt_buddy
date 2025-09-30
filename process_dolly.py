import json
import os
import sys

# --- Configuration ---
INPUT_FILE = 'databricks-dolly-15k.jsonl'
OUTPUT_FILE = 'voice_data_output.jsonl'
PROGRESS_FILE = 'progress.txt'

def read_progress():
    """Reads the last processed line number from the progress file."""
    if not os.path.exists(PROGRESS_FILE):
        return 0
    with open(PROGRESS_FILE, 'r') as f:
        try:
            return int(f.read().strip())
        except ValueError:
            return 0

def save_progress(line_number):
    """Saves the last processed line number to the progress file."""
    with open(PROGRESS_FILE, 'w') as f:
        f.write(str(line_number))

def main():
    """Main interactive loop to process the dataset."""
    print("--- Dolly Dataset Processor for Voice AI (v3 - Robust Parser) ---")

    if not os.path.exists(INPUT_FILE):
        print(f"\n❌ ERROR: Input file '{INPUT_FILE}' not found.")
        print("Please make sure the script is in the same folder as the dataset file.")
        return

    start_line = read_progress()
    print(f"\n🔄 Resuming from record #{start_line + 1}")

    try:
        while True:
            try:
                batch_size_str = input("\nHow many records would you like to process in this batch? (e.g., 5, or 'q' to quit): ")
                if batch_size_str.lower() == 'q':
                    break
                batch_size = int(batch_size_str)
                if not 1 <= batch_size <= 20:
                    print("Please enter a number between 1 and 20.")
                    continue
            except ValueError:
                print("Invalid input. Please enter a number.")
                continue

            prompts_to_copy = []
            records_in_batch = []
            
            with open(INPUT_FILE, 'r', encoding='utf-8') as f:
                for _ in range(start_line):
                    next(f, None)
                for i in range(batch_size):
                    line = next(f, None)
                    if line is None:
                        break
                    records_in_batch.append(line)

            if not records_in_batch:
                print("\n🎉 You have reached the end of the dataset! Congratulations!")
                break
            
            prompt_header = f"Excellent. Please process the following {len(records_in_batch)} data points."
            prompts_to_copy.append(prompt_header)
            
            for i, line in enumerate(records_in_batch):
                record_num = start_line + i + 1
                data = json.loads(line)
                prompt = (
                    f"---\n"
                    f"[DATAPOINT {record_num}]\n"
                    f"Category: {data.get('category', 'N/A')}\n"
                    f"Instruction: {data.get('instruction', 'N/A')}\n"
                    f"Response: {data.get('response', 'N/A')}\n"
                    f"Context: {data.get('context', 'N/A')}\n"
                    f"---"
                )
                prompts_to_copy.append(prompt)
            
            full_prompt_text = "\n\n".join(prompts_to_copy)
            print("\n" + "="*80)
            print("👇 1. COPY the entire text block below and paste it into Gemini:")
            print("="*80)
            print(full_prompt_text)
            print("="*80)
            
            print("\n📋 2. PASTE the entire JSON output from Gemini here.")
            print("   (On a new line, press Ctrl+D on Linux/macOS or Ctrl+Z then Enter on Windows to submit)")
            print("="*80)
            
            gemini_output = sys.stdin.read()

            # --- ✨ FINAL UPGRADED PARSER ✨ ---
            # Use a robust JSON decoder to find and parse all valid objects in the text
            decoder = json.JSONDecoder()
            pos = 0
            json_objects = []
            while pos < len(gemini_output):
                # Skip whitespace and other non-JSON characters
                char = gemini_output[pos]
                if char.isspace() or char not in '{[':
                    pos += 1
                    continue
                try:
                    obj, pos = decoder.raw_decode(gemini_output, pos)
                    json_objects.append(obj)
                except json.JSONDecodeError:
                    # Could not decode at this position, move to the next character
                    pos += 1
            
            saved_count = 0
            if json_objects:
                with open(OUTPUT_FILE, 'a', encoding='utf-8') as f_out:
                    for obj in json_objects:
                        f_out.write(json.dumps(obj) + '\n')
                        saved_count += 1
            # --- END OF UPGRADED PARSER ---

            if saved_count == 0:
                 print(f"\n⚠️  Warning: No valid JSON objects were found in the pasted text.")
                 continue # Don't update progress if nothing was saved

            new_progress = start_line + len(records_in_batch)
            save_progress(new_progress)
            start_line = new_progress
            
            print(f"\n✅ Success! Saved {saved_count} new records to '{OUTPUT_FILE}'. No warnings!")
            print(f"📈 Progress saved. You are now at record #{start_line + 1}.")


    except KeyboardInterrupt:
        print("\n\nExiting script. Your progress has been saved. See you next time!")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")
        print("Your progress has been saved up to the last successful batch.")

if __name__ == '__main__':
    main()