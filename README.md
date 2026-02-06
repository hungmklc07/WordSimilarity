# BÁO CÁO BÀI TẬP LẬP TRÌNH 1
## Đo Độ Tương Tự Từ và Phân Lớp Đồng Nghĩa - Trái Nghĩa

**Môn học:** Xử lý Ngôn ngữ Tự nhiên (NLP)  
**Ngày:** Tháng 2, 2026

---

## Mục lục
1. [Giới thiệu](#1-giới-thiệu)
2. [Cơ sở lý thuyết](#2-cơ-sở-lý-thuyết)
3. [Phương pháp thực hiện](#3-phương-pháp-thực-hiện)
4. [Kết quả thực nghiệm](#4-kết-quả-thực-nghiệm)
5. [Phân tích và thảo luận](#5-phân-tích-và-thảo-luận)
6. [Kết luận](#6-kết-luận)

---

## 1. Giới thiệu

### 1.1 Mục tiêu bài tập

Bài tập này nhằm thực hiện các nhiệm vụ sau:

1. **Đo độ tương tự từ (Word Similarity):** Sử dụng pre-trained Word2Vec embeddings để tính cosine similarity và các độ đo khác giữa các cặp từ tiếng Việt.

2. **Tìm K từ gần nhất (K-Nearest Words):** Cho từ w, tìm k từ có độ tương tự cao nhất với w trong không gian embedding.

3. **Phân lớp Đồng nghĩa - Trái nghĩa:** Xây dựng classifier (Logistic Regression, MLP) để phân biệt cặp từ đồng nghĩa (synonym) và trái nghĩa (antonym).

### 1.2 Bộ dữ liệu

| Bộ dữ liệu | Mô tả | Kích thước |
|------------|-------|------------|
| Word2Vec (W2V_150.txt) | Pre-trained Vietnamese word embeddings | 77,021 từ, 150 chiều |
| ViSim-400 | Cặp từ với điểm tương tự do người đánh giá | 400 cặp |
| ViCon-400 | Cặp từ đồng nghĩa/trái nghĩa (test set) | 1,400 cặp |
| Antonym-Synonym Set | Tập huấn luyện | 13,558 cặp |

---

## 2. Cơ sở lý thuyết

### 2.1 Word Embedding (Word2Vec)

Word2Vec là kỹ thuật biểu diễn từ dưới dạng vector trong không gian nhiều chiều. Mỗi từ được ánh xạ thành một vector số thực, sao cho các từ có ngữ nghĩa tương tự nằm gần nhau trong không gian này.

**Ý nghĩa hình học:**
- Các từ đồng nghĩa có vector gần nhau (góc nhỏ, khoảng cách Euclidean nhỏ)
- Các từ trái nghĩa thường cũng nằm gần nhau (do xuất hiện trong ngữ cảnh tương tự)

### 2.2 Cosine Similarity

Cosine similarity đo độ tương tự giữa hai vector bằng cách tính cosine của góc giữa chúng:

$$\text{cosine}(\vec{A}, \vec{B}) = \frac{\vec{A} \cdot \vec{B}}{||\vec{A}|| \times ||\vec{B}||}$$

**Ý nghĩa hình học:**
- Giá trị = 1: Hai vector cùng hướng (hoàn toàn giống nhau)
- Giá trị = 0: Hai vector vuông góc (không liên quan)
- Giá trị = -1: Hai vector ngược hướng

### 2.3 Các độ đo khác

| Độ đo | Công thức | Đặc điểm |
|-------|-----------|----------|
| **Dot Product** | $\vec{A} \cdot \vec{B}$ | Nhạy cảm với độ lớn vector |
| **Euclidean Distance** | $\|\|\vec{A} - \vec{B}\|\|$ | Khoảng cách thực trong không gian |
| **Dice Coefficient** | $\frac{2(\vec{A} \cdot \vec{B})}{\|\|\vec{A}\|\|^2 + \|\|\vec{B}\|\|^2}$ | Chuẩn hóa dot product |
| **Jaccard Coefficient** | $\frac{\vec{A} \cdot \vec{B}}{\|\|\vec{A}\|\|^2 + \|\|\vec{B}\|\|^2 - \vec{A} \cdot \vec{B}}$ | Tanimoto similarity |

### 2.4 K-Nearest Neighbors (KNN)

Trong không gian embedding, KNN tìm k vector (từ) gần nhất với vector query dựa trên độ đo similarity.

**Thuật toán:**
1. Tính similarity giữa từ query và tất cả các từ trong vocabulary
2. Sắp xếp theo thứ tự giảm dần
3. Trả về k từ có similarity cao nhất

### 2.5 Đánh giá Correlation

- **Pearson Correlation (r):** Đo mối quan hệ tuyến tính giữa hai biến
- **Spearman Correlation (ρ):** Đo mối quan hệ đơn điệu (monotonic), dựa trên thứ hạng

### 2.6 Metrics đánh giá Classification

| Metric | Công thức | Ý nghĩa |
|--------|-----------|---------|
| **Precision** | $\frac{TP}{TP + FP}$ | Tỷ lệ dự đoán đúng trong số positive predictions |
| **Recall** | $\frac{TP}{TP + FN}$ | Tỷ lệ phát hiện đúng trong số actual positives |
| **F1-Score** | $\frac{2 \times P \times R}{P + R}$ | Trung bình điều hòa của Precision và Recall |

---

## 3. Phương pháp thực hiện

### 3.1 Task 1: Đo Word Similarity

**Input:** Cặp từ (word1, word2)  
**Output:** Điểm similarity

```python
def cosine_similarity(word1, word2):
    vec1 = get_vector(word1)
    vec2 = get_vector(word2)
    dot = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot / (norm1 * norm2)
```

**Quy trình đánh giá:**
1. Load Word2Vec embeddings
2. Với mỗi cặp từ trong ViSim-400, tính similarity
3. So sánh với human scores bằng Pearson và Spearman correlation

### 3.2 Task 2: K-Nearest Words

```python
def find_k_nearest(model, query_word, k=10):
    query_vec = model.get_vector(query_word)
    similarities = []
    for word, vec in model.word_vectors.items():
        if word != query_word:
            sim = cosine_similarity(query_vec, vec)
            similarities.append((word, sim))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:k]
```

### 3.3 Task 3: Synonym-Antonym Classification

#### Feature Engineering

Sử dụng **combined features** (601 chiều):

| Feature | Số chiều | Mô tả |
|---------|----------|-------|
| Concatenation | 300 | [vec1; vec2] - Bảo toàn ngữ nghĩa từng từ |
| Difference | 150 | vec1 - vec2 - Hướng quan hệ ngữ nghĩa |
| Hadamard Product | 150 | vec1 * vec2 - Tương tác element-wise |
| Cosine Similarity | 1 | Độ đo scalar |

#### Classifiers

1. **Logistic Regression:** Mô hình tuyến tính, đơn giản, dễ giải thích
2. **MLP (Multi-layer Perceptron):** 
   - Kiến trúc: Input(601) → Hidden(256) → Hidden(128) → Output(2)
   - Học được decision boundaries phi tuyến

---

## 4. Kết quả thực nghiệm

### 4.1 Task 1: Word Similarity

**Thống kê dữ liệu:**
- Tổng số cặp từ: 400
- Cặp được đánh giá: 344 (86%)
- Cặp OOV (Out-of-Vocabulary): 56 (14%)

**Kết quả correlation:**

| Độ đo | Pearson r | p-value | Spearman ρ | p-value |
|-------|-----------|---------|------------|---------|
| **Cosine Similarity** | **0.4468** | 2.8e-18 | **0.4078** | 3.3e-15 |
| Dot Product | 0.3922 | 4.3e-14 | 0.3807 | 2.6e-13 |
| Euclidean Distance | -0.3578 | 7.9e-12 | -0.3374 | 1.3e-10 |
| Dice Coefficient | 0.4403 | 9.5e-18 | 0.4035 | 6.7e-15 |
| Jaccard Coefficient | 0.4343 | 2.9e-17 | 0.4035 | 6.7e-15 |

> **Nhận xét:** Cosine Similarity cho kết quả tốt nhất với Pearson r = 0.4468

### 4.2 Task 2: K-Nearest Words

**Ví dụ: Top 10 từ gần nhất với "sinh_viên"**

| Rank | Từ | Similarity |
|------|-----|------------|
| 1 | sv | 0.7982 |
| 2 | du_học_sinh | 0.6784 |
| 3 | hs-sv | 0.6703 |
| 4 | học_viên | 0.6617 |
| 5 | lưu_học_sinh | 0.6282 |
| 6 | giảng_viên | 0.6037 |
| 7 | học_sinh | 0.5899 |
| 8 | nghiên_cứu_sinh | 0.5816 |
| 9 | giáo_viên | 0.5688 |
| 10 | nam_sinh | 0.5621 |

**Ví dụ: Top 10 từ gần nhất với "yêu"**

| Rank | Từ | Similarity |
|------|-----|------------|
| 1 | không_yêu | 0.6064 |
| 2 | được_yêu | 0.5941 |
| 3 | yêu_tha_thiết | 0.5437 |
| 4 | ghét | 0.5292 |
| 5 | nồng_thắm | 0.5291 |
| 6 | si_mê | 0.5269 |
| 7 | say_đắm | 0.5070 |
| 8 | hôn_nhau | 0.5035 |
| 9 | mặn_nồng | 0.5017 |
| 10 | đắm_đuối | 0.5007 |

> **Nhận xét:** Từ "ghét" (trái nghĩa của "yêu") xuất hiện trong top 10, cho thấy Word2Vec không phân biệt synonym/antonym chỉ dựa vào similarity.

### 4.3 Task 3: Synonym-Antonym Classification

**Thống kê dữ liệu:**

| Tập dữ liệu | Tổng | Synonyms | Antonyms |
|-------------|------|----------|----------|
| Training | 13,558 | 11,558 (85%) | 2,000 (15%) |
| Test (ViCon-400) | 1,400 | 700 (50%) | 700 (50%) |
| Training (sau OOV filtering) | 8,004 | - | - |
| Test (sau OOV filtering) | 1,173 | - | - |

**Kết quả Logistic Regression:**

| Metric | Antonym | Synonym | Weighted Avg |
|--------|---------|---------|--------------|
| Precision | 0.9298 | 0.7127 | 0.8309 |
| Recall | 0.6839 | 0.9382 | 0.7997 |
| F1-Score | 0.7881 | 0.8100 | **0.7981** |
| Support | 639 | 534 | 1,173 |

**Kết quả MLP (2 hidden layers):**

| Metric | Antonym | Synonym | Weighted Avg |
|--------|---------|---------|--------------|
| Precision | 0.9968 | 0.9744 | 0.9866 |
| Recall | 0.9781 | 0.9963 | 0.9864 |
| F1-Score | 0.9874 | 0.9852 | **0.9864** |
| Support | 639 | 534 | 1,173 |

---

## 5. Phân tích và thảo luận

### 5.1 So sánh các độ đo Similarity

```
Cosine Similarity  ████████████████████████  0.4468
Dice Coefficient   ███████████████████████   0.4403
Jaccard Coefficient████████████████████████  0.4343
Dot Product        ████████████████████      0.3922
Euclidean Distance ██████████████████       -0.3578 (nghịch đảo)
```

**Phân tích:**
- Cosine similarity cho kết quả tốt nhất do không phụ thuộc vào độ lớn vector
- Euclidean distance có tương quan âm (khoảng cách nhỏ = similarity cao)
- Dice và Jaccard tương đương với Cosine (đều là chuẩn hóa của dot product)

### 5.2 MLP vs Logistic Regression

| Classifier | F1-Score | Ưu điểm | Nhược điểm |
|------------|----------|---------|------------|
| Logistic Regression | 0.7981 | Nhanh, interpretable | Linear decision boundary |
| MLP | **0.9864** | Non-linear, cao hơn 23.5% | Cần nhiều dữ liệu, "black box" |

**Lý do MLP vượt trội:**
1. Có thể học **non-linear decision boundaries**
2. Xử lý tốt **high-dimensional features** (601 dims)
3. Nắm bắt được **complex interactions** giữa các features

### 5.3 Vấn đề OOV (Out-of-Vocabulary)

- 14% cặp từ trong ViSim-400 bị loại do OOV
- 16% test samples bị loại trong Task 3
- Ảnh hưởng đến độ tin cậy của evaluation

### 5.4 Hạn chế của Word2Vec

Từ "yêu" có "ghét" trong top 10 nearest neighbors cho thấy:
- Word2Vec dựa trên **distributional hypothesis** (từ xuất hiện trong ngữ cảnh tương tự có nghĩa tương tự)
- Synonyms và Antonyms thường xuất hiện trong **cùng ngữ cảnh**
- Cần thêm **supervised learning** để phân biệt

---

## 6. Kết luận

### 6.1 Tóm tắt kết quả

| Task | Phương pháp | Kết quả chính |
|------|-------------|---------------|
| Word Similarity | Cosine Similarity | Pearson r = 0.4468 |
| K-Nearest Words | Cosine-based KNN | Semantic neighbors hợp lý |
| Syn/Ant Classification | MLP Classifier | F1 = 0.9864 |

### 6.2 Bài học rút ra

1. **Word embeddings** capture semantic similarity hiệu quả nhưng không phân biệt được synonym/antonym
2. **Feature engineering** đóng vai trò quan trọng (combined features 601 dims)
3. **Deep learning** (MLP) vượt trội so với linear models khi có đủ dữ liệu
4. **OOV handling** là thách thức cần giải quyết trong thực tế

### 6.3 Hướng phát triển

- Sử dụng **contextual embeddings** (BERT, PhoBERT) để giảm OOV
- Thử nghiệm với **attention mechanisms**
- Áp dụng **data augmentation** để cân bằng training data

---

## Tham khảo

1. Mikolov, T., et al. (2013). "Efficient Estimation of Word Representations in Vector Space"
2. ViSim-400 & ViCon-400 Vietnamese Datasets
3. Scikit-learn Documentation

---

*Báo cáo được hoàn thành vào tháng 2/2026*
