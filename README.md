# ♻️ Đồ Án Kém Nhận Diện Rác Thải (Waste Classification AI)

Dự án này sử dụng mô hình học máy (TensorFlow/Keras) để phân loại rác thải. Giao diện trực quan được xây dựng bằng Streamlit. Dưới đây là hướng dẫn từ A-Z để cài đặt và chạy hoàn chỉnh dự án này trên bất kỳ máy tính Windows nào.

---

## 1. Yêu cầu hệ thống
- Tải và cài đặt **Python** (khuyên dùng Python 3.9 - 3.11). *Lưu ý: Khi cài đặt phải tick vào ô "Add Python to PATH"*
- Đã cài đặt **Git** (nếu cần clone từ Github).

---

## 2. Các bước cài đặt dự án

### Bước 1: Trích xuất / Clone Source Code
Mở Terminal / PowerShell và tải source code về máy:
```bash
git clone <đường_dẫn_git_của_bạn>
cd Waste_Classification
```
*(Nếu bạn copy bằng Google Drive hay USB, chỉ cần giải nén thư mục và mở nó bằng VS Code)*

### Bước 2: Tạo môi trường ảo (Virtual Environment)
Môi trường ảo giúp cài đặt thư viện một cách độc lập, không ảnh hưởng đến máy tính của bạn:
```bash
python -m venv myenv
```

### Bước 3: Cấp quyền chạy mã lệnh trên Windows (Nếu gặp lỗi)
Khi sử dụng PowerShell trên Windows, mặc định máy sẽ khóa tính năng chạy script của môi trường ảo. Nếu gặp lỗi thư mục màu đỏ (`cannot be loaded because running scripts is disabled...`), hãy chạy lệnh sau:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
*(Bấm `Y` sau đó `Enter` nếu hệ thống hỏi xác nhận).*

### Bước 4: Kích hoạt môi trường ảo
Chạy lệnh sau để kích hoạt:
```powershell
myenv\Scripts\activate
```
**Lưu ý quan trọng**: Bạn phải thấy chữ `(myenv)` xuất hiện ngay đầu dòng nhập lệnh thì mới là thành công. Cứ mỗi lần mở lại VS Code hay máy tính, bạn đều phải chạy lại lệnh `activate` này trước khi làm việc!

### Bước 5: Cài đặt thư viện AI
Sau khi chữ `(myenv)` hiển thị, tiến hành cài đặt các công cụ AI (TensorFlow, Streamlit,...):
```powershell
pip install -r requirements.txt
```

---

## 3. Khởi chạy ứng dụng Web

Khi môi trường `(myenv)` đã bật và thư viện đã được cài đủ, hãy chạy ứng dụng bằng lệnh:
```powershell
streamlit run app.py
```
Trình duyệt sẽ tự động bật lên giao diện đồ án của bạn với địa chỉ `http://localhost:8501`.

---

## 4. Xử lý lỗi thường gặp

### Lỗi chạy App "The term 'streamlit' is not recognized"
- **Nguyên nhân:** Do bạn chưa kích hoạt môi trường ảo. 
- **Khắc phục:** Chạy lại lệnh bước 4 (`myenv\Scripts\activate`) rồi hẳn chạy Streamlit.

### Lỗi file rác bị đưa lên Git dù đã có `.gitignore`
Nếu bạn vô tình đẩy cả các thư mục nặng như `myenv/` lên Git, hãy chạy 3 lệnh sau để sửa lỗi lưu bộ nhớ đệm (phải đứng ở thư mục dự án):
```bash
git rm -r --cached .
git add .
git commit -m "Fix .gitignore and clear cache"
```
*(Lệnh này chỉ xóa bộ nhớ ảo trên Git, không xóa file thật trên máy bạn).*
