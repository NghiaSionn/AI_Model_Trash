import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

st.set_page_config(page_title="Đồ Án: Phân loại Rác", page_icon="♻️", layout="centered")

st.title("♻️ Phân loại Rác thải bằng Trí Tuệ Nhân Tạo (CNN)")

# Hàm Load danh sách chữ (Nhãn tên các loại rác)
@st.cache_resource
def load_labels():
    if os.path.exists("classes.txt"):
        with open("classes.txt", "r", encoding="utf-8") as f:
            return f.read().splitlines()
    return ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

class_names = load_labels()

# Hàm Load Não bộ (Mô hình AI Offline)
@st.cache_resource
def load_local_model():
    model_path = "waste_model.model.keras"
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    return None

model = load_local_model()

if model is None:
    st.error("🚀 Hệ thống chưa tìm thấy file trí tuệ 'waste_model.model.keras' local!")
    st.info("Vui lòng mở Terminal và chạy lệnh `python train.py` để Trí tuệ AI tự học và sinh ra Não bộ trước khi dùng App web.")
else:
    st.success("✅ Đã kết nối thành công mô hình - Trạng thái: Sẵn sàng!")

    uploaded_file = st.file_uploader("Tải lên một bức ảnh rác bạn muốn nhận diện (JPG, PNG)", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        # User vừa tải ảnh lên
        image = Image.open(uploaded_file)
        
        # SỬA LỖI ĐỘ SÂU KÊNH (DEPTH): Ép mọi loại ảnh (Có nền trong suốt RGBA, hoặc Đen trắng Grayscale) về chuẩn 3 hệ màu RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')
            
        st.image(image, caption='Hình ảnh đưa vào hệ thống', use_container_width=True)
        
        st.write("⏳ Đang sử dụng Toán học nội bộ để dự đoán...")
        
        # 1. Thu nhỏ ảnh về đúng y chang kích thước lúc nó học (128x128)
        img = image.resize((128, 128))
        img_array = tf.keras.utils.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0) # Gom lại thành 1 lô (batch size = 1) để feed vào AI

        # 2. Xử lý chuẩn hóa màu y như lúc học bằng cách cho thang điểm từ 255 xuống max=1
        img_array = img_array / 255.0

        # 3. Chạy ma trận lấy phần trăm
        predictions = model.predict(img_array)
        score = tf.nn.softmax(predictions[0])
        
        # Xuất tên có tỷ lệ lớn nhất
        predicted_class = class_names[np.argmax(predictions[0])]
        confidence = 100 * np.max(predictions[0])
        
        # Từ điển dịch sang tiếng Việt
        VIETNAMESE_LABELS = {
            'cardboard': 'Bìa Các-tông',
            'glass': 'Thủy tinh',
            'metal': 'Kim loại',
            'paper': 'Giấy vụn / Giấy lộn',
            'plastic': 'Nhựa',
            'trash': 'Rác hỗn hợp'
        }
        
        vn_class = VIETNAMESE_LABELS.get(predicted_class.lower(), predicted_class)
        
        st.markdown("---")
        st.markdown(f"## 🎯 Kết luận: Tấm ảnh này là rác **{vn_class.upper()}**")
        st.progress(float(np.max(predictions[0])))
        st.write(f"Độ tự tin chính xác của AI: **{confidence:.2f}%**")
