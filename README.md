# MovieLens · Lọc cộng tác kết hợp

Khám phá tri thức & Khai thác dữ liệu • Bài 1.2 • Nhóm 4

- Nguyễn Văn Quốc – MIT26208
- Phan Anh Đô – MIT26202

Mục tiêu là dự đoán điểm và xếp hạng phim bằng láng giềng người dùng, láng giềng phim và trung bình có trọng số của hai nhánh. Dự án dùng MovieLens Latest Small ngày 26/09/2018. Kết quả mẫu được chạy bằng Python 3.12 trên CPU.

## Đưa dự án lên GitHub

1. Giải nén gói dự án **một lần**. Giữ nguyên data/ml-latest-small.zip.
2. Tạo kho tại [github.com/new](https://github.com/new). Đặt tên MovieLens-CF, chọn Public nếu muốn Colab tự sao chép. Không tạo README trống.
3. Chọn **uploading an existing file**. Mở thư mục đã giải nén và kéo toàn bộ nội dung bên trong lên trang. Chọn **Commit changes**. Kiểm tra ngay trang đầu kho có README.md, src, data, tests, results, notebooks và main.py. Kiểm tra cả data/ml-latest-small.zip.
4. Nếu muốn dùng Git tại thư mục đã giải nén, thay TEN_GITHUB và chạy các lệnh sau thay cho bước 3.

```bash
git init
git add .
git commit -m "MovieLens neighborhood CF experiments"
git branch -M main
git remote add origin https://github.com/TEN_GITHUB/MovieLens-CF.git
git push -u origin main
```

## Chạy trên Google Colab

1. Mở [Colab](https://colab.research.google.com/), chọn File → Open notebook → GitHub. Dán URL kho, chọn notebooks/00_Setup.ipynb. Cũng có thể thay github.com trong URL của từng notebook bằng colab.research.google.com/github.
2. Chọn CPU và Runtime → Run all (Ctrl+F9). Chỉ cho phép mã bạn đã kiểm tra. Kết nối đúng tài khoản Drive. Khi được hỏi, dán URL **gốc** của kho công khai, ví dụ https://github.com/TEN_GITHUB/MovieLens-CF. Không nhập token. Notebook 00 sao chép một lần vào My Drive/MovieLens-CF. Nếu kho riêng tư, hãy tải thư mục MovieLens-CF đã giải nén lên My Drive trước và mở từng notebook qua File → Upload notebook.
3. Đợi thấy 100836 ratings và 4 kiểm thử OK. Sau đó mở lần lượt từng notebook còn lại, chọn Run all. Dùng cùng tài khoản Drive. Có thể ngắt phiên cũ khi đã lưu xong.
4. Dữ liệu và kết quả ghi trong Drive. Những thay đổi ở Drive không tự đẩy lên GitHub. Khi sửa mã trên GitHub, cập nhật cả thư mục src trên Drive và khởi động lại phiên. Muốn giữ kết quả cũ, sao lưu results trước khi chạy lại.
5. Muốn chạy nhanh toàn quy trình sau bước 00, thêm một ô trong notebook 00 và chạy `%run main.py`. Sau đó mở 08. Cách này bỏ qua phần giải thích trong các notebook trung gian.

| Bước | Mở tệp | Kiểm tra sau khi chạy |
|---|---|---|
|00|[Khởi tạo](notebooks/00_Setup.ipynb)|CSV trong data và kiểm thử|
|01|[Khám phá](notebooks/01_EDA.ipynb)|7 biểu đồ 01–07|
|02|[Tiền xử lý](notebooks/02_Preprocessing.ipynb)|split.csv, train 70.316, validation 15.098, test 15.422|
|03|[Mốc so sánh](notebooks/03_Baseline.ipynb)|baseline.csv trên Validation|
|04|[User](notebooks/04_User_Based_CF.ipynb)|grid_U.csv gồm 16 dòng|
|05|[Item](notebooks/05_Item_Based_CF.ipynb)|grid_I.csv gồm 16 dòng|
|06|[Kết hợp](notebooks/06_Hybrid_CF.ipynb)|alpha.csv, best.json và hình 08–09|
|07|[Đánh giá](notebooks/07_Evaluation.ipynb)|test_metrics.csv, test_predictions.csv, sampled_top10.csv, by_activity.csv và hình 10–11|
|08|[Demo](notebooks/08_Demo.ipynb)|Chọn tham số rồi bấm Run Interact. Ô cuối chạy trực tiếp nếu thiếu widget.|

### Sự cố thường gặp

- Thiếu src/run.py hoặc data/ml-latest-small.zip → kiểm tra thư mục lồng nhau, đúng chữ hoa và dấu gạch ngang. Thư mục nên là My Drive/MovieLens-CF/src.
- Thiếu clean.csv → chạy 02 sau 00. Thiếu best.json → chạy 06. Thư mục results đã có kết quả tham khảo nên vẫn cần chạy theo thứ tự để tự tái lập.
- Mất phiên → chạy lại notebook đang làm từ ô đầu. Bộ nhớ đệm lưu sau mỗi cặp nhánh–độ tương tự, tính chung 8 K trong một lượt. Nếu ngắt giữa lượt thì chạy lại lượt đó. Tên cache phụ thuộc ma trận, truy vấn, K và mã nguồn. Đổi phiên bản thư viện thì đổi tên thư mục cache để tính mới.
- Tệp có sẵn trong GitHub là kết quả tham khảo. Thời gian thay đổi theo máy. Giới hạn thực tế là RAM và tốc độ Drive. Chỉ chạy một notebook tại một thời điểm.

## Kết quả Test tham khảo

| Phương pháp | MAE ↓ | RMSE ↓ | Coverage | P@10 ↑ | R@10 ↑ | NDCG@10 ↑ |
|---|---:|---:|---:|---:|---:|---:|
|User Mean|0.7476|0.9617|100%|—|—|—|
|User Cosine|0.7166|0.9432|91.02%|0.0853|0.0893|0.0935|
|User Pearson|0.7246|0.9523|90.94%|0.0713|0.0730|0.0795|
|Item Cosine|0.7062|0.9333|85.70%|0.0995|0.1112|0.1032|
|Item Pearson|0.7201|0.9481|85.63%|0.0956|0.1095|0.1007|
|Hybrid|0.6962|0.9186|91.23%|0.0763|0.0800|0.0756|
|Popularity|—|—|—|0.3406|0.4703|0.4913|

![Sai số](results/10_error.png)
![Xếp hạng](results/11_rank.png)

Hybrid đạt RMSE thấp nhất khi kết hợp User Cosine K=20 với Item Cosine K=50, trọng số User 0,4. Item Cosine dẫn đầu các nhánh CF về NDCG@10. Popularity xếp hạng tốt nhất trên tập ứng viên lấy mẫu. Kết quả này chưa đủ để kết luận cho toàn danh mục. Xem [phương pháp và giới hạn](METHOD.md) và [bảng đầy đủ](results/test_metrics.csv).

## Chạy cục bộ tùy chọn

Dùng Python 3.12, tại thư mục gốc chạy lần lượt `python -m pip install -r requirements.txt`, `python -m unittest discover -s tests -v` và `python main.py`.

## Nguồn và điều kiện sử dụng

- PGS. TS. Trần Mạnh Hà, Bài thực hành #2, IT252KLDD. Mã trong dự án triển khai theo ý tưởng lọc cộng tác láng giềng của bài học.
- [GroupLens MovieLens](https://grouplens.org/datasets/movielens/latest/). F. Maxwell Harper và Joseph A. Konstan (2015). [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).
- Dữ liệu và các bản chuyển đổi được phân phối theo [điều kiện gốc](data/README.txt). Ghi nguồn, giữ điều kiện khi chia sẻ, không ngụ ý GroupLens bảo trợ và cần xin phép trước khi dùng cho thương mại. Đây là bản dữ liệu phát triển, dùng cho thực hành. Kiểm tra quy định môn học trước khi công khai bài nộp.
