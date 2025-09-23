import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler

# ===============================
# 1. Hàm trích xuất HOG features
# ===============================
def extract_hog(img, img_size=(64, 64)):
    """
    Trích xuất đặc trưng HOG từ ảnh
    """
    img = img.resize(img_size).convert("L")  # grayscale
    img_np = np.array(img)
    features = hog(
        img_np, 
        pixels_per_cell=(8, 8), 
        cells_per_block=(2, 2), 
        block_norm="L2-Hys"
    )
    return features

# ===============================
# 2. Load ảnh trong 1 folder
# ===============================
def load_images_from_folder(folder, label):
    data, labels = [], []
    for filename in os.listdir(folder):
        filepath = os.path.join(folder, filename)
        try:
            img = Image.open(filepath)
            features = extract_hog(img)   # vector HOG
            data.append(features)
            labels.append(label)
        except Exception as e:
            print(f"Không đọc được ảnh {filepath}: {e}")
    return data, labels

# ===============================
# 3. Load toàn bộ dataset
# ===============================
data, labels = [], []
d1, l1 = load_images_from_folder("dataset/images_big", 0)
d2, l2 = load_images_from_folder("dataset/images_small", 1)

data.extend(d1); labels.extend(l1)
data.extend(d2); labels.extend(l2)

data = np.array(data)
labels = np.array(labels)

print("Tổng số ảnh:", len(labels))
print("Số chiều đặc trưng HOG:", data.shape[1])

# ===============================
# 4. Train/test split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42, stratify=labels
)

# Chuẩn hoá dữ liệu (quan trọng cho KNN)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===============================
# 5. Tìm k tốt nhất (Cross-validation)
# ===============================
k_values = list(range(1, 31, 2))   # chỉ thử k lẻ 1..29
cv_scores = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean")
    scores = cross_val_score(knn, X_train, y_train, cv=5, scoring="accuracy")
    cv_scores.append(scores.mean())

# Vẽ đồ thị Accuracy vs k
plt.plot(k_values, cv_scores, marker="o")
plt.xlabel("k (n_neighbors)")
plt.ylabel("Cross-val Accuracy")
plt.title("Tìm k tối ưu cho KNN")
plt.grid(True)
plt.show()

best_k = k_values[int(np.argmax(cv_scores))]
print("Best k:", best_k, "Accuracy CV:", max(cv_scores))

# ===============================
# 6. Train model với best_k
# ===============================
knn = KNeighborsClassifier(n_neighbors=best_k, weights="distance", metric="euclidean")
knn.fit(X_train, y_train)

# ===============================
# 7. Đánh giá
# ===============================
y_pred = knn.predict(X_test)
print("Accuracy (test):", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ===============================
# 8. Hàm dự đoán ảnh mới
# ===============================
def predict_image(filepath):
    img = Image.open(filepath)
    features = extract_hog(img).reshape(1, -1)
    features = scaler.transform(features)  # scale trước khi predict
    pred = knn.predict(features)[0]
    return "Xe cỡ lớn" if pred == 0 else "Xe nhỏ"
