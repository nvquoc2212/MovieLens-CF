# Thiết kế thực nghiệm

## Dữ liệu

610 người dùng, 9.742 phim danh mục, 9.724 phim có điểm, 100.836 đánh giá. Độ thưa 98,303% tính trên danh mục. Đánh giá 0,5–5, số 0 chỉ ô trống. Tách thời gian riêng từng người theo timestamp rồi movieId. Phần đầu tới floor(0,70n) dùng huấn luyện, tới floor(0,85n) dùng chọn cấu hình, còn lại dùng Test. Chia theo từng người vẫn có thể dùng đánh giá của người khác ở thời điểm muộn hơn. Dữ liệu không đo được hiệu quả trên người hoàn toàn mới.

## Mã giả và công thức

Với User, X có hàng là người dùng và cột là phim. Với Item, chuyển vị X. Gọi μ là trung bình của mỗi hàng trên các ô quan sát được.

1. Với Cosine, trừ μ trên ô có điểm, để ô thiếu bằng 0, chia mỗi vector cho chuẩn L2 rồi lấy tích vô hướng.
2. Với Pearson, chỉ lấy cột cả hai hàng cùng có điểm. Tính lại trung bình từng hàng trên giao, sau đó lấy tương quan. Trả 0 nếu phương sai bằng 0. Tính theo khối 256 hàng để hạn chế RAM. Ma trận tương tự kết quả vẫn là ma trận đặc float32.
3. Cả hai phương pháp bỏ đường chéo, cặp có dưới 2 đánh giá chung và độ tương tự không dương. Đây là điều chỉnh so với ví dụ Lab 2 có dùng láng giềng âm. Có thể mất thông tin tương quan nghịch.
4. Với ô (a,b), tìm các hàng j có điểm tại b, lấy tối đa K láng giềng dương có s cao nhất. Hòa thì ưu tiên chỉ số nhỏ. Dự đoán bằng μ_a + Σ s_aj (X_jb − μ_j) / Σ s_aj, giới hạn trong [0,5, 5].
5. Nếu cả hai nhánh dự đoán được, Hybrid = α User + (1 − α) Item. Nếu chỉ còn một nhánh, dùng nhánh đó kể cả tại hai đầu α. Không có nhánh nào thì dự phòng bằng trung bình phim, tiếp theo là trung bình chung. Các mô hình đơn cũng dùng quy tắc dự phòng này.
6. Với mỗi nhánh và mỗi độ tương tự, thử K thuộc {5,10,20,30,40,50,75,100}. Chọn RMSE Validation thấp nhất, hòa thì chọn K nhỏ hơn. Chọn nhánh User và Item tốt nhất, thử α từ 0 đến 1 bước 0,1. Đây là tìm kiếm tuần tự nên chưa chắc tối ưu đồng thời.
7. Cố định cấu hình, tính lại trung bình và độ tương tự trên Train + Validation, dự đoán Test.

## Đọc kết quả

- MAE = trung bình |sai số|. RMSE = căn bậc hai trung bình sai số bình phương. Tính trên 15.422 lượt, gồm cả dự phòng. Coverage là tỷ lệ có hỗ trợ trực tiếp trước khi dự phòng. Thời gian seconds đo xây dựng tương tự và dự đoán cho mỗi nhánh, không gồm đọc dữ liệu hay tính chỉ số. Cột grid_seconds dùng chung cho 8 K, không cộng 8 lần.
- Với mỗi user, dùng tất cả phim Test và 100 phim ngẫu nhiên chưa từng được user đánh giá, không hoàn lại, NumPy seed 42. Giữ nguyên ứng viên giữa các phương pháp. Sắp điểm giảm dần, hòa ưu tiên movieId nhỏ. Popularity xếp theo số đánh giá trong Train + Validation. Xem phim Test đạt ít nhất 4 sao là phù hợp. Phim chưa quan sát được gán 0 khi đo mức phù hợp dù sở thích thật chưa biết.
- Chỉ 586 người có ít nhất một phim phù hợp trong Test. Tính trung bình theo người trên nhóm này. P@10 = số trúng / 10. R@10 = số trúng / số phim phù hợp. DCG@10 = tổng hit tại vị trí j chia log₂(j+1) cho j=1…10. NDCG = DCG chia DCG lý tưởng. Trong sampled_top10.csv, rating trống là phim lấy mẫu.
- Phim Test thường đã được chú ý nhiều hơn phim lấy ngẫu nhiên. Giao thức có thể ưu ái Popularity. Demo xét toàn bộ phim ngoài lịch sử và cho phép chỉnh chung K, nên danh sách có thể khác bảng đánh giá. Không coi phim chưa đánh giá là phim bị ghét.
- by_activity.csv chia theo số lượt trong Train + Validation, dưới 50, 50–199 và từ 200. n là số đánh giá Test, không phải số người.
- Kết quả là một lần chia dữ liệu. Chưa đo ý nghĩa thống kê, độ ổn định qua nhiều mốc thời gian hay tác động trên người dùng thật.
