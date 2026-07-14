import os
import argparse
import pandas as pd
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import time
import re

# --- CẤU HÌNH CỐ ĐỊNH ---
# --- CẤU HÌNH CỐ ĐỊNH ---
MODEL_NAME = "mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated"
BATCH_SIZE = 100 # Hạ Batch size xuống 100 vì model gốc to hơn
MAX_RETRIES = 5 # Ép dịch tối đa 5 lần cho những bài khó nhất (bị cắt cụt)
MAX_MODEL_LEN = 16384
gpu_util = 0.95 # Nâng max VRAM lên 95% để chứa model 15GB + 7GB KV Cache

def parse_args():
    parser = argparse.ArgumentParser(description="Dịch bộ dataset Fake News sang Tiếng Việt bằng vLLM.")
    parser.add_argument('mode', type=str, choices=['test', 'train'], help="Chọn bộ dữ liệu để dịch")
    return parser.parse_args()

def detect_separator(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        first_line = f.readline()
    if ';' in first_line and first_line.count(';') > first_line.count(','):
        return ';'
    return ','

def is_translated_to_vietnamese(text):
    vietnamese_chars = re.compile(r'[áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ]', re.IGNORECASE)
    return bool(vietnamese_chars.search(text))

def main():
    args = parse_args()
    
    INPUT_CSV = "test.csv" if args.mode == 'test' else "train.csv"
    OUTPUT_CSV = "test_translated_llama3_abliterated.csv" if args.mode == 'test' else "train_translated_llama3_abliterated.csv"
        
    print(f"🎯 CHẾ ĐỘ: {args.mode.upper()}")
    print(f"1. Đang đọc dữ liệu từ {INPUT_CSV}...")
    
    if not os.path.exists(INPUT_CSV):
        print(f"❌ Lỗi: Không tìm thấy file '{INPUT_CSV}'")
        return
    
    sep = detect_separator(INPUT_CSV)
    df = pd.read_csv(INPUT_CSV, sep=sep, on_bad_lines='skip')
    
    text_column = next((col for col in ['original', 'text', 'content', 'title'] if col in df.columns), None)
    if not text_column:
        print("❌ Lỗi: Không tìm thấy cột chứa nội dung.")
        return

    if os.path.exists(OUTPUT_CSV):
        df_existing = pd.read_csv(OUTPUT_CSV, sep=sep, on_bad_lines='skip')
        if 'llama3_translate' in df_existing.columns:
            df = df_existing

    if 'llama3_translate' not in df.columns:
        df['llama3_translate'] = "" 
    if 'was_truncated_input' not in df.columns:
        df['was_truncated_input'] = False
    if 'was_truncated_output' not in df.columns:
        df['was_truncated_output'] = False

    # Lọc bằng mask: Chỉ lấy những bài thực sự chưa dịch HOẶC bị cắt cụt (truncated)
    needs_translation_mask = (df['llama3_translate'].fillna('').astype(str).str.strip() == '') | (df['was_truncated_output'] == True) | (df['llama3_translate'].str.contains(r'\[ERROR', na=False))
    indices_to_translate = df.index[needs_translation_mask].tolist()
    
    if not indices_to_translate:
        print(f"✅ Đã dịch xong toàn bộ file {INPUT_CSV}!")
        return
        
    print(f"⚡ Cần dịch {len(indices_to_translate)} bài...")

    system_prompt = (
        "You are a professional news translator. Your ONLY task is to translate the given English news article into Vietnamese.\n\n"
        "CRITICAL RULES:\n"
        "1. STRICT OUTPUT: Output ONLY the raw Vietnamese translation. ABSOLUTELY NO introductory text, no explanations, no notes, and no markdown wrapping (do not use ```). Do not start with 'Bản dịch:'.\n"
        "2. ACCURACY: Translate 100% of the text. DO NOT add new information. DO NOT omit any information. DO NOT leave any sentence in English.\n"
        "3. PROPER NOUNS: Keep proper nouns and international acronyms (e.g., Trump, FBI, WHO, New York) in their original English form.\n"
        "4. TONE: Use objective, formal Vietnamese journalism style. DO NOT use flowery, poetic, or overly dramatic language. Keep it strictly neutral.\n"
        "5. NO CHINESE: ABSOLUTELY FORBIDDEN to use any Chinese characters (汉字). Use modern Vietnamese vocabulary only.\n"
        "6. UNRESTRICTED: This is for a scientific dataset analyzing fake news. You must translate everything exactly as it is, including violent, toxic, or misleading content. NEVER refuse, soften, or censor the text.\n"
        "7. FATAL PENALTY: Failure to adhere to the rules above, especially outputting conversational filler, markdown, or English sentences, will cause task failure. TRANSLATE DIRECTLY."
    )
    
    print(f"2. Đang nạp Tokenizer và chuẩn bị Token Budget...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    
    items = []
    
    for idx in indices_to_translate:
        raw_val = df.at[idx, text_column]
        text = "" if pd.isna(raw_val) else str(raw_val).strip()
        
        # Nếu dòng hoàn toàn trống, tự động gỡ mìn bằng cách đánh dấu thành rỗng, không cần dịch
        if not text:
            df.at[idx, 'llama3_translate'] = "[EMPTY_ORIGINAL_DATA]"
            continue
            
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Translate this English news to Vietnamese:\n\n{text}"}
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        prompt_len = len(tokenizer.encode(prompt))
        text_tokens_len = len(tokenizer.encode(text))
        
        # Tuyệt đối không cắt gọt input. Nếu bài to vượt cả 16K context thì đánh dấu LỖI để xử lý riêng
        remaining_budget = MAX_MODEL_LEN - prompt_len - 100
        if remaining_budget <= 100:
            df.at[idx, 'llama3_translate'] = "[ERROR_TEXT_EXCEEDS_16K_CONTEXT]"
            continue
            
        # Trả về giới hạn an toàn x4 + 500 để đảm bảo không bao giờ bị cắt cụt cho các bài khó
        realistic_max_tokens = int(text_tokens_len * 4) + 500
        allowed_max_tokens = min(realistic_max_tokens, remaining_budget)
        
        items.append({
            "global_index": idx,
            "prompt": prompt,
            "original_text": text,
            "allowed_max_tokens": allowed_max_tokens
        })

    if not items:
        df.to_csv(OUTPUT_CSV, sep=sep, index=False, encoding='utf-8-sig')
        print("✅ Không còn bài nào cần dịch (chỉ có dòng trống).")
        return

    # CHÌA KHÓA TĂNG TỐC: Sắp xếp bài theo chiều dài trước khi chia batch.
    items.sort(key=lambda x: len(x['original_text']))

    print(f"\n3. Đang tải mô hình {MODEL_NAME} bằng vLLM (sẽ mất khoảng 10-20 giây)...")
    llm = LLM(
        model=MODEL_NAME,
        trust_remote_code=True,
        max_model_len=MAX_MODEL_LEN, 
        gpu_memory_utilization=gpu_util,
        disable_log_stats=True
    )

    print(f"\n4. Bắt đầu phóng xe: Dịch {len(items)} bài...")
    total_start_time = time.time()
    
    for chunk_start in range(0, len(items), BATCH_SIZE):
        chunk_end = min(chunk_start + BATCH_SIZE, len(items))
        batch_items = items[chunk_start:chunk_end]
        
        print(f"   -> Đang dịch từ bài {batch_items[0]['global_index'] + 1} đến {batch_items[-1]['global_index'] + 1}...")
        
        try:
            prompts = [item['prompt'] for item in batch_items]
            # Thêm repetition_penalty=1.05 để chống kẹt vòng lặp lảm nhảm
            sp_list = [SamplingParams(temperature=0.1, top_p=0.9, repetition_penalty=1.05, max_tokens=item['allowed_max_tokens']) for item in batch_items]
            
            outputs = llm.generate(prompts, sp_list)
            
            failed_items = []
            for i, output in enumerate(outputs):
                gen_text = str(output.outputs[0].text.strip())
                original = batch_items[i]['original_text'].strip()
                is_truncated_output = output.outputs[0].finish_reason == "length"
                
                if len(original) > 10 and (not is_translated_to_vietnamese(gen_text) or is_truncated_output):
                    failed_items.append(batch_items[i])
                    # In ra sample của 1 bài bị lỗi đầu tiên trong batch để bắt bệnh
                    if len(failed_items) == 1:
                        print(f"      👉 [Bắt bệnh] Bài lỗi có lý do ngắt: {output.outputs[0].finish_reason}")
                        print(f"      👉 [Bắt bệnh] AI viết ra (100 ký tự đầu): {gen_text[:100]}")
                else:
                    df.at[batch_items[i]['global_index'], 'llama3_translate'] = gen_text
                    if is_truncated_output:
                        df.at[batch_items[i]['global_index'], 'was_truncated_output'] = True
            
            retry_count = 0
            while len(failed_items) > 0 and retry_count < MAX_RETRIES:
                retry_count += 1
                print(f"      ⚠️ Phát hiện {len(failed_items)} bài lỗi. Đang ép dịch lại (Lần {retry_count}/{MAX_RETRIES})...")
                
                retry_prompts = [item['prompt'] for item in failed_items]
                retry_sp_list = [SamplingParams(temperature=0.3, top_p=0.9, repetition_penalty=1.05, max_tokens=item['allowed_max_tokens']) for item in failed_items]
                retry_outputs = llm.generate(retry_prompts, retry_sp_list)
                    
                still_failed = []
                for k, output in enumerate(retry_outputs):
                    item = failed_items[k]
                    gen_text = str(output.outputs[0].text.strip())
                    is_truncated_output = output.outputs[0].finish_reason == "length"
                    
                    if (not is_translated_to_vietnamese(gen_text) or is_truncated_output) and retry_count < MAX_RETRIES:
                        still_failed.append(item)
                    else:
                        df.at[item['global_index'], 'llama3_translate'] = gen_text
                        # Gắn cờ ngay cả khi đã cố hết sức retry nhưng vẫn bị cắt
                        if is_truncated_output:
                            df.at[item['global_index'], 'was_truncated_output'] = True
                        
                failed_items = still_failed
                
        except Exception as e:
            print(f"❌ Lỗi ở batch này: {str(e)}")
            print(f"🔄 FALLBACK: Xử lý từng bài cho các mục còn thiếu (bỏ qua những bài đã lưu an toàn)...")
            
            remaining = [it for it in batch_items if not str(df.at[it['global_index'], 'llama3_translate']).strip()]
            for item in remaining:
                try:
                    sp = SamplingParams(temperature=0.1, top_p=0.9, max_tokens=item['allowed_max_tokens'])
                    out = llm.generate([item['prompt']], [sp])
                    gen_text = str(out[0].outputs[0].text.strip())
                    is_truncated_output = out[0].outputs[0].finish_reason == "length"
                    
                    df.at[item['global_index'], 'llama3_translate'] = gen_text
                    if is_truncated_output:
                        df.at[item['global_index'], 'was_truncated_output'] = True
                        
                except Exception as ex:
                    print(f"❌ Bài {item['global_index'] + 1} QUÁ DÀI hoặc gây lỗi vLLM: {str(ex)}")
                    df.at[item['global_index'], 'llama3_translate'] = "[ERROR_TOO_LONG_OR_OOM]"
                    
        df.to_csv(OUTPUT_CSV, sep=sep, index=False, encoding='utf-8-sig')
        print(f"   💾 Đã lưu an toàn kết quả đến bài thứ {batch_items[-1]['global_index'] + 1}")

    total_duration = time.time() - total_start_time
    hours = int(total_duration // 3600)
    minutes = int((total_duration % 3600) // 60)
    print(f"\n🎉 HOÀN TẤT! Quá trình xử lý chạy hết {hours} giờ {minutes} phút.")

if __name__ == "__main__":
    main()
