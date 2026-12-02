# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202604056
Link fork GitHub: https://github.com/Duong122702/K5-L2-Lab-Day18-2A202604056-CaoVanDuong-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU NVIDIA T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | Box cuối (car / person) | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---|---:|---:|---:|---:|
| test_real (24 ảnh) | 93 / 19 | 110 | 1 | 1 | 32 |
| real_train (30 ảnh) | 127 / 7 | 125 | 3 | 6 | 49 |

Nhãn gán sẵn của YOLO26x có bốn loại lỗi chính. Lỗi nhiều nhất nằm ở tập train: nắp capo của chính xe quay hình ở đáy ảnh bị gán thành `car` với box dài khoảng 266×31 pixel, xuất hiện ở hầu hết ảnh train như r047, r050, r064, nên phần lớn 49 box bị xóa thuộc loại này. Lỗi thứ hai là người đang đi xe đạp bị gán `person`, ví dụ r029, r031, r033 và r034 ở tập test; tôi xóa vì quy tắc chỉ tính người đi bộ hoặc đứng. Lỗi thứ ba là vật không phải xe bị gán `car`, như tấm biển xanh bên phải trong r031. Lỗi thứ tư là model bỏ sót người hoặc gán box cho vật quá nhỏ: tôi thêm người ở r053 và r058, và xóa các xe ở xa chỉ cao khoảng 9–11 pixel như trong r019, r057.

Trường hợp khó quyết định nhất là r015: ở vỉa hè bên trái có ba người nhỏ đứng sát nhau, cao chỉ khoảng 25–29 pixel và che lẫn nhau, nên khó biết đó là hai hay ba người và mỗi box nên ôm đến đâu. Tôi giữ lại hai box mà tôi nhìn rõ được người, thay vì ba box chồng lên nhau của model. Sau khi rà, tập train chỉ còn 7 `person`, rất ít so với 127 `car`, nên tôi dự đoán lớp person sẽ là điểm yếu.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 61.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 41.4 | 65.5 | 17.3 | 87.8 |
| synth_only | 34.4 | 42.3 | 26.5 | 95.5 |

Model `synth_only` đạt 95.5 AP50 trên ảnh mô phỏng nhưng chỉ 34.4 trên ảnh thật, nên domain gap là 95.5 − 34.4 = 61.1 điểm. Trong `results/synth_only_misses.jpg`, model bỏ sót hầu hết xe, kể cả xe to ở gần: ở r028 chiếc bán tải trắng đỗ ngay sát camera vẫn bị khung đỏ, ở r015 hai chiếc xe trắng lớn bên phải cũng bị sót, recall chỉ còn 29.5. Điều này cho thấy model không học được hình dạng chung của xe mà học theo vẻ ngoài riêng của xe trong CARLA. Hai khác biệt rõ nhất tôi thấy là kết cấu và màu sắc: xe trong ảnh mô phỏng có bề mặt mịn, ít chi tiết và cạnh sắc, còn ảnh thật có phản chiếu, nhiễu và vệt trên kính chắn gió; ảnh mô phỏng sáng đều và màu tươi, còn ảnh thật có bóng râm, ngược sáng và tương phản mạnh. Ngược lại, `synth_only` có AP50 person trên ảnh thật (26.5) cao hơn `real_only` (17.3), vì 448 ảnh mô phỏng có nhiều người hơn hẳn 7 người trong tập train thật, và dáng người đứng thẳng ít phụ thuộc vào phong cách ảnh hơn hình dạng xe.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả lượt dùng 30 ảnh thật lặp 1 lần, 400 bước, `imgsz` 480, `freeze` 10, seed 0. Ảnh mô phỏng được lấy ngẫu nhiên theo `synth.count`, không lọc theo điều kiện ngày/đêm hay thời tiết và không dùng tệp loại ảnh. Tôi không sửa `scripts/augment.py`.

| Lượt | Thay đổi so với lượt trước | Thật+Synth+Aug | AP50 thật | car | person |
|---|---|---|---:|---:|---:|
| thu1 | Thêm 200 ảnh synth vào real_only | 30+200+0 | 49.5 | 70.5 | 28.6 |
| thu2 | synth 200 → 100 | 30+100+0 | 46.0 | 65.6 | 26.5 |
| thu3 | Thêm `fliplr` 0.5 | 30+100+0 | 46.9 | 70.8 | 23.0 |
| thu4 | Thêm `mosaic` 1.0 | 30+100+0 | 52.1 | 72.5 | 31.8 |
| thu5 | Thêm dán vật: `copies` 1, `paste_person` 3, `paste_car` 2, `apply_to` real | 30+100+30 | 55.8 | 68.4 | 43.2 |

**thu1.** Giả thuyết: thêm 200 ảnh mô phỏng sẽ cho model thêm nhiều ví dụ car và person nên AP50 trên ảnh thật tăng. Kết quả AP50 thật tăng từ 41.4 lên 49.5, person tăng từ 17.3 lên 28.6, cho thấy ảnh mô phỏng bù được phần thiếu người của tập train thật. So `results/thu1_misses.jpg` với `results/real_only_misses.jpg`: thu1 tìm được một trong hai người đang qua vạch ở r024 (real_only sót cả hai) và người đứng xa trên vỉa hè phải ở r026, nhưng dãy xe nhỏ đỗ liền nhau ở xa trong r028 và r020 vẫn bị sót ở cả hai lượt. Quyết định: thử giảm số ảnh mô phỏng để xem tỉ lệ thật/synth ảnh hưởng thế nào.

**thu2.** Giả thuyết: giảm còn 100 ảnh mô phỏng để ảnh thật chiếm tỉ lệ lớn hơn thì model ít bị lệch sang phong cách mô phỏng. Kết quả AP50 thật 46.0, thấp hơn thu1 3.5 điểm. Vì tập so sánh chỉ có 24 ảnh, tôi coi mức chênh này gần với dao động do lấy mẫu và huấn luyện, nên giữ 100 ảnh mô phỏng làm nền cho các lượt augmentation để ảnh thật chiếm tỉ lệ lớn hơn. Nhìn lại, đây là quyết định chưa chắc chắn vì thu1 vẫn cao hơn.

**thu3 (augmentation đơn giản).** Giả thuyết: lật ngang hợp lệ với cảnh đường phố nên giúp model thấy dữ liệu đa dạng hơn mà không làm sai box. Trong `results/thu3_batch.jpg` một số ảnh bị lật (chữ và vạch đường ngược chiều), xe và người vẫn trông tự nhiên và box vẫn ôm đúng vật. Kết quả AP50 thật 46.9, chỉ hơn thu2 0.9 điểm; car tăng 5.2 điểm nhưng person giảm 3.5 điểm. Quyết định: coi fliplr là trung tính, vẫn giữ vì không làm hỏng box, và chuyển sang augmentation nâng cao để cải thiện person.

**thu4 (augmentation nâng cao, ghép ảnh).** Giả thuyết: mosaic ghép 4 ảnh làm vật nhỏ đi và tăng số vật mỗi ảnh nên model tìm vật ở xa tốt hơn. Trong `results/thu4_batch.jpg` mỗi ô ghép từ 4 ảnh, ảnh thật và ảnh mô phỏng nằm chung một ô (ví dụ r046, r059); một số xe ở mép ô bị cắt thành dải hẹp gần như không nhận ra được nhưng vẫn mang box; nhiều ảnh mô phỏng (train-s-01, train-s-03, train-s-04, val-s-02) lặp lại cùng một cảnh xe buýt và người đi qua, nên độ đa dạng của ảnh mô phỏng thấp; ngoài ra ảnh mô phỏng có cả cảnh đêm và mưa (train-s-01-0056) trong khi toàn bộ ảnh thật là ban ngày. Kết quả AP50 thật tăng lên 52.1 (+5.2 so với thu3), cả car (72.5) và person (31.8) đều tăng. Quyết định: giữ mosaic, và tiếp tục nhắm vào person vì tập train thật chỉ có 7 người.

**thu5 (augmentation nâng cao, dán vật thể).** Giả thuyết: dán người và xe cắt từ simulator vào bản sao của 30 ảnh thật sẽ tăng số ví dụ person trên nền ảnh thật. Trong `results/thu5_augmented.jpg`, mỗi ảnh đều có thêm người, nhưng màu vật dán lệch rõ so với ảnh thật (người màu cam ở hàng 1, xe nhạt như bóng mờ ở hàng 3) nên nhìn ra là đồ dán, và có chỗ vật dán đè lên vật thật. Dù vậy, AP50 thật tăng lên 55.8 (+3.7 so với thu4), person tăng mạnh từ 31.8 lên 43.2, còn car giảm từ 72.5 xuống 68.4 và precision giảm từ 77.1 xuống 69.6. Trong `results/thu5_misses.jpg` model vẫn sót dãy xe nhỏ đỗ sát nhau ở xa (r028, r020) và người đứng chồng lên người khác khi hai người qua đường sát nhau. Quyết định: chọn thu5 làm cấu hình nộp; nếu có thêm thời gian sẽ chỉnh màu vật dán cho khớp ảnh thật và tránh dán đè lên vật có sẵn.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 41.4 | 65.5 | 17.3 | 53.6 | 76.9 | 87.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.4 | 42.3 | 26.5 | 29.5 | 78.6 | 95.5 |
| thu5 | 30+100+30 | 400 | 480 | 10 | 55.8 | 68.4 | 43.2 | 57.1 | 69.6 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 52.1 | 72.5 | 31.8 | 57.1 | 77.1 | 99.3 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 49.5 | 70.5 | 28.6 | 56.2 | 81.8 | 99.3 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 46.9 | 70.8 | 23.0 | 58.9 | 75.0 | 96.2 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 46.0 | 65.6 | 26.5 | 50.9 | 74.0 | 99.8 |

Cấu hình đã chọn: **thu5**.

thu5 đạt AP50 thật 55.8, cao hơn `real_only` 14.4 điểm. Phần cải thiện chủ yếu đến từ lớp person, tăng từ 17.3 lên 43.2, trong khi car chỉ tăng từ 65.5 lên 68.4. Kết quả cho thấy với tập ảnh thật rất nhỏ và gần như không có người, trộn ảnh mô phỏng giúp ích (mọi lượt trộn đều hơn `real_only`), còn mosaic và dán vật thể là hai bước làm tăng điểm rõ nhất. Đổi lại, thu5 có precision thấp hơn (69.6 so với 76.9 của `real_only`), tức là báo nhầm nhiều hơn: được thấy nhiều người hơn nên model đoán `person` nhiều hơn, vừa tìm đúng thêm người vừa báo nhầm cả những vật không phải người.

Bằng chứng này có ba giới hạn. Thứ nhất, cả bảy lượt được so và chọn trên cùng 24 ảnh test, nên cấu hình được chọn có thể chỉ tình cờ hợp với 24 ảnh này và điểm trên tập chấm riêng có thể thấp hơn. Thứ hai, tập test chỉ có 19 person, nên AP50 person thay đổi vài điểm chỉ vì tìm được hay sót thêm 1–2 người, và mức tăng person của thu5 cần được kiểm tra trên tập lớn hơn. Thứ ba, các thay đổi được cộng dồn (thu5 có cả fliplr, mosaic và dán vật), tôi chưa thử dán vật khi không có mosaic hay dùng 200 ảnh mô phỏng kèm augmentation, nên chưa tách được đóng góp riêng của từng kỹ thuật.
