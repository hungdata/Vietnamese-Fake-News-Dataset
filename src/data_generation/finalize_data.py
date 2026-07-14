import pandas as pd
import os

def finalize_and_check(filename, output_filename):
    print(f"\n======================================")
    print(f" ĐANG XỬ LÝ: {filename}")
    print(f"======================================")
    
    if not os.path.exists(filename):
        print(f"❌ Không tìm thấy file {filename}")
        return

    # Đọc file (dấu phân cách ;)
    df = pd.read_csv(filename, sep=';', on_bad_lines='skip', engine='python')
    
    # 1. Các cột cần giữ lại
    columns_to_keep = ['text', 'label', 'llama3_translate']
    
    # 2. Xóa các cột thừa (was_truncated_input, was_truncated_output, v.v.)
    columns_to_drop = [col for col in df.columns if col not in columns_to_keep]
    if columns_to_drop:
        df = df.drop(columns=columns_to_drop)
        print(f"🗑️ Đã xóa các cột thừa: {columns_to_drop}")
    else:
        print("✅ Không có cột thừa nào cần xóa.")

    # 3. Đổi tên cột cho đẹp và dễ code train model sau này (Tùy chọn)
    df = df.rename(columns={
        'text': 'english_original',
        'llama3_translate': 'vietnamese_text'
    })

    # 4. Lưu lại file final
    df.to_csv(output_filename, sep=';', index=False)
    print(f"💾 Đã lưu file chuẩn chỉnh tại: {output_filename}")
    
    # --- CHECK NHANH DỮ LIỆU ---
    print("\n📊 THÔNG TIN FILE SAU KHI LÀM SẠCH:")
    print(f" - Tổng số dòng: {len(df):,}")
    print(f" - Các cột hiện tại: {list(df.columns)}")
    
    if 'label' in df.columns:
        print(f" - Cân bằng nhãn: {df['label'].value_counts().to_dict()}")
        
    print("\n🔍 XEM THỬ 1 BÀI ĐẦU TIÊN:")
    first_row = df.iloc[0]
    for col in df.columns:
        val = str(first_row[col])
        print(f" 👉 {col.upper()}: {val[:150]}..." if len(val) > 150 else f" 👉 {col.upper()}: {val}")

if __name__ == "__main__":
    base_dir = "/Users/vyna/Desktop/Fake News Dataset"
    
    test_in = os.path.join(base_dir, "test_cleaned.csv")
    test_out = os.path.join(base_dir, "test_final.csv")
    finalize_and_check(test_in, test_out)
    
    train_in = os.path.join(base_dir, "train_cleaned.csv")
    train_out = os.path.join(base_dir, "train_final.csv")
    finalize_and_check(train_in, train_out)
