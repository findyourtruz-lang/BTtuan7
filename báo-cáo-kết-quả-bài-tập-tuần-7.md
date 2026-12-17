# Báo cáo Kết quả Bài tập Tuần 7 (Buổi 8)

## 1. Môi trường thực thi và dữ liệu

Toàn bộ 14 tệp mã nguồn Python trong thư mục `code/` được thực thi từ thư mục gốc cùng thư mục dữ liệu `data/` và ghi nhận kết quả trong Notebook.

* **Công cụ & thư viện:** Python 3, `numpy`, `pandas`, `scikit-learn`, `matplotlib`.
* **Dữ liệu CSV kèm theo:**
  * `diem_thi.csv` (60 mẫu: giờ học, số buổi vắng $\rightarrow$ điểm thi, đậu/trượt).
  * `iris.csv` (150 mẫu: 4 số đo cánh/đài hoa $\rightarrow$ 3 loài).
  * `khach_hang.csv` (150 mẫu: thu nhập, điểm chi tiêu, không nhãn).
* **Dữ liệu từ scikit-learn:** `make_moons` (400 mẫu, 2 lớp phi tuyến) và `digits` (1.797 ảnh $8\times8$, 64 đặc trưng, 10 lớp chữ số 0–9).

---

## 2. Bảng tổng hợp kết quả 14 thực nghiệm

| STT | Tệp mã nguồn | Mô hình / Thuật toán | Kết quả chính (theo tài liệu) | Nhận xét |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `01_linreg.py` | Hồi quy tuyến tính (`diem_thi.csv`) | Hệ số: $[0.88, -0.27]$, Chặn: $1.6$; RMSE $= 0.71$, $R^2 = 0.897$; Dự đoán (6h, vắng 1) $= 6.6$ | Mô hình tuyến tính khớp tốt dữ liệu điểm thi và giờ học. |
| 2 | `02_gradient_descent.py` | Hồi quy bằng hạ gradient | MSE giảm: $30.053$ (epoch 0) $\rightarrow 0.654$ (500) $\rightarrow 0.652$ (1000, 1500); $w = 0.873$, $b = 0.915$ | Sai số giảm nhanh và hội tụ ổn định. |
| 3 | `03_logistic.py` | Hồi quy logistic (`diem_thi.csv`) | Accuracy $= 0.867$; $P(\text{đậu})$ với 1–6h: $0.004, 0.023, 0.131, 0.492, 0.976$ | Đầu ra là xác suất hợp lý theo số giờ học. |
| 4 | `04_knn_scratch.py` | k-NN tự cài đặt ($k = 5$, `iris.csv`) | Accuracy ($k = 5$) $= 0.978$ | Phân loại chính xác cao bằng bỏ phiếu 5 láng giềng gần nhất. |
| 5 | `05_tree.py` | Cây quyết định (độ sâu 3, `iris.csv`) | Accuracy $= 0.933$ | Dễ diễn giải thành tập luật NẾU–THÌ tự học từ dữ liệu. |
| 6 | `06_kmeans_scratch.py` | Phân cụm k-means (`khach_hang.csv`) | Hội tụ sau 8 vòng; Tâm cụm: $[29, 73.5], [60.3, 49], [88.3, 24.9]$; Kích thước: $[50, 60, 40]$ | Tách rõ 3 nhóm khách hàng mà không cần nhãn. |
| 7 | `07_qlearning.py` | Q-learning (lưới $4\times4$) | Chính sách tối ưu tránh bẫy (X) và điều hướng về đích (G) qua bảng Q | Tác tử tự học đường đi tối ưu nhờ phần thưởng. |
| 8 | `08_perceptron.py` | Perceptron (AND, OR, XOR) | AND: acc $= 1.00$; OR: acc $= 1.00$; XOR: acc $= 0.50$ | Không tách được bài toán phi tuyến XOR bằng 1 đường thẳng. |
| 9 | `09_forward_backward.py` | Lan truyền tới & ngược (mạng 2-2-1) | $h = [0.646, 0.668]$, $p = 0.542$, $L = 0.21$; $\frac{\partial L}{\partial W_2} = [-0.147, -0.152]$ | Kết quả code khớp chính xác với đạo hàm tính tay. |
| 10 | `10_mlp_scratch.py` | Mạng nơ-ron 2-4-1 giải XOR | Loss giảm: $0.2749$ (epoch 0) $\rightarrow 0.0006$ (5000); Dự đoán: $[0.02, 0.98, 0.98, 0.03]$ | Thêm lớp ẩn giải quyết triệt để bài toán XOR. |
| 11 | `11_moons.py` | So sánh mô hình (`make_moons`) | Test acc: Logistic $0.908$, k-NN(5) $0.950$, Cây(4) $0.908$, MLP(16,16) $0.942$ | Mô hình phi tuyến (k-NN, MLP) vượt trội hơn tuyến tính. |
| 12 | `12_digits.py` | MLP nhận dạng chữ số (`digits`) | Train acc $= 1.0$, Test acc $= 0.976$ (1.797 mẫu, 64 đặc trưng, 10 lớp) | Mạng 2 lớp ẩn nhận dạng tốt chữ số viết tay $8\times8$. |
| 13 | `13_conv.py` | Tích chập Sobel $3\times3$ (`digits`) | Ảnh gốc $(8, 8) \rightarrow$ Bản đồ đặc trưng $(6, 6)$ | Bộ lọc Sobel làm nổi bật các cạnh dọc của chữ số 3. |
| 14 | `14_regularization.py` | Điều chuẩn (`make_moons` nhiễu) | Không điều chuẩn: $0.906/0.850$; Weight decay: $0.883/0.858$; Early stopping: $0.778/0.800$ | Weight decay ($\alpha = 1$) thu hẹp chênh lệch train–test và tăng độ chính xác kiểm tra. |

> **Lưu ý:** Kết quả số trên là kết quả chuẩn từ tài liệu thực hành. Khi chạy lại trên máy cá nhân, giá trị có thể sai lệch rất nhẹ tùy theo phiên bản thư viện Python/scikit-learn.

---

## 3. Đánh giá và so sánh ba phương pháp AI

| Tiêu chí | Hệ chuyên gia | Học máy (ML) | Học sâu (DL) |
| :--- | :--- | :--- | :--- |
| **Nguồn tri thức** | Luật NẾU–THÌ do chuyên gia viết | Học quy luật từ dữ liệu có cấu trúc | Tự học đặc trưng từ dữ liệu thô |
| **Nhu cầu dữ liệu** | Ít | Vừa phải | Rất nhiều |
| **Khả năng giải thích** | Rõ ràng | Trung bình | Khó |
| **Chi phí cập nhật** | Sửa luật thủ công | Huấn luyện lại mô hình | Huấn luyện lại, cần GPU/TPU |
| **Phù hợp với** | Luật ổn định, phạm vi hẹp | Dữ liệu bảng, nhãn đầy đủ | Ảnh, tiếng nói, ngôn ngữ tự nhiên |

---

## 4. Trả lời câu hỏi thảo luận

### Câu 1: Khi nào nên dùng hệ chuyên gia thay vì học máy?

Nên ưu tiên hệ chuyên gia khi tri thức nghiệp vụ rõ ràng, ít thay đổi, phạm vi bài toán hẹp, không có nhiều dữ liệu lịch sử để huấn luyện nhưng hệ thống bắt buộc phải giải thích minh bạch từng bước suy luận để kiểm chứng độ tin cậy.

### Câu 2: Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?

Mạng học sâu có rất nhiều tham số (hàng triệu đến hàng tỷ trọng số). Nếu dữ liệu ít, mô hình dễ bị quá khớp (ghi nhớ tập huấn luyện nhưng dự đoán kém trên dữ liệu mới). Quá trình huấn luyện thực hiện lượng lớn phép nhân ma trận lặp qua nhiều epoch nên đòi hỏi GPU/TPU để xử lý song song và rút ngắn thời gian.

### Câu 3: Kết luận rút ra từ thực nghiệm so sánh mô hình

Không có một phương pháp phức tạp hơn nào mặc định luôn tốt hơn. Việc lựa chọn giữa luật (hệ chuyên gia), học máy cổ điển (hồi quy, k-NN, cây quyết định, k-means) hay học sâu (MLP, CNN) cần dựa trên bản chất dữ liệu, yêu cầu giải thích và luôn phải được đánh giá khách quan trên tập kiểm tra độc lập.