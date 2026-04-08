import tensorflow as tf
from tensorflow.keras import layers, models
import os

# Cấu hình siêu tham số (Hyperparameters)
BATCH_SIZE = 32
IMG_SIZE = (128, 128)
DATA_DIR = "dataset"
EPOCHS = 15

def main():
    print("1. Đang kiểm tra dữ liệu từ thư mục local...")
    if not os.path.exists(DATA_DIR):
        print(f"LỖI: Chưa có thư mục '{DATA_DIR}'! Hãy tạo thư mục này và bỏ các thư mục ảnh rác vào trong nhé.")
        return

    # Tự động nạp bộ ảnh và gán nhãn dựa vào tên thư mục
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2, # Dành 20% dữ liệu để làm bài kiểm tra trong quá trình học
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    class_names = train_dataset.class_names
    print(f"Sẽ dạy AI phân loại {len(class_names)} nhóm rác là: {class_names}")
    
    # Chuẩn hóa dữ liệu (Pixels gốc từ 0-255 sẽ được đưa về hệ số 0-1 để AI học tốt hơn)
    normalization_layer = layers.Rescaling(1./255)
    train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y)).cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
    validation_dataset = validation_dataset.map(lambda x, y: (normalization_layer(x), y)).cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    print("2. Đang xếp gạch xây dựng kiến trúc mô hình Mạng Nơ-ron (CNN)...")
    
    print("2. Đang nạp Lõi Trí Tuệ (MobileNetV2) để áp dụng Học chuyển giao...")
    
    # Ứng dụng Học Chuyển Giao (Transfer Learning) - KHÔNG PHẢI LÀ API GỌI RA NGOÀI CẮM MẠNG
    # Nó chỉ tải 1 tệp thuật toán toán học nén sẵn nặng vài MB vào máy bạn, rồi chạy nội bộ hoàn toàn
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False, 
        weights='imagenet' # Mang kiến thức phân biệt 1.4 triệu vật vể ứng dụng vào Rác
    )
    base_model.trainable = False # KHÓA Não bộ lõi lại, chỉ dạy thêm lớp phụ ở ngoài
    
    # KHỐI TỰ ĐỘNG TĂNG CƯỜNG DỮ LIỆU
    data_augmentation = models.Sequential([
        layers.RandomFlip("horizontal_and_vertical", input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])

    model = models.Sequential([
        data_augmentation,
        base_model, # Lắp não bộ khổng lồ vào
        
        # Phần não bộ tư duy ra kết quả cuối (Lớp đệm sinh viên tự dạy)
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(len(class_names), activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
                  metrics=['accuracy'])

    print("3. Bắt đầu quá trình AI Huấn luyện (Train) bằng Máy Tính Cá Nhân...")
    model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS
    )

    # Quan trọng: Kết thúc thì phải lưu "Não" của AI lại dưới dạng file Offline
    model.save('waste_model.model.keras')
    print("✅ Đã học xong và Trí tuệ được cất vào file 'waste_model.model.keras'")

    # Viết tên của các nhóm rác ra giấy để tý nữa Đưa ảnh nó còn biết đọc tên
    with open("classes.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(class_names))

if __name__ == '__main__':
    main()
