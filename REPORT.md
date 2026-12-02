# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603311
Link fork GitHub: https://github.com/dqhuy11/K5-L2B-Day18-DuongQuocHuy-2A202603311-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab. Hai baseline và thu1–thu4 chạy trên GPU T4 (68–120 giây mỗi lượt); thu5–thu7 chạy trên CPU vì hết hạn mức GPU (khoảng 16 phút mỗi lượt). Không sửa `scripts/augment.py`.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 108 | 35 | 137 | 0 | 6 | 6 |
| real_train (30 ảnh) | 142 | 14 | 146 | 0 | 10 | 31 |

Lỗi gán nhãn phổ biến nhất của YOLO26x là gán `car` cho nắp capo và táp-lô của chính xe quay phim ở đáy ảnh: tập train có 28 box như vậy và tập test có 2 box (r019, r030), tôi đã xóa hết. Ở r031, model gán `person` cho một người đang đạp xe đạp ở lề phải và gán `car` cho một biển hiệu màu xanh trên bãi cỏ; cả hai đều bị xóa theo quy tắc nhãn. Tôi cũng bỏ vài box nhỏ hơn khoảng 12×12 pixel và thêm các xe, người nhỏ ở xa mà model bỏ sót. Số box "chỉnh" bằng 0 vì box của YOLO26x với các vật được giữ lại đã ôm khá sát phần nhìn thấy, nên tôi chỉ thêm và xóa.

Trường hợp khó quyết định là xe bị mép ảnh cắt ở test r014 (box 10×37) và r027 (box 7×26), nằm sát mép trái: phần nhìn thấy rất hẹp nhưng chiều cao lớn hơn 12 pixel và vẫn nhận ra là ô tô, nên tôi giữ lại. Tương tự, ở train r062 chỉ thấy nóc một chiếc xe sau hàng rào cây (box 62×9); tôi giữ box này vì nhận ra rõ là xe dù phần nhìn thấy chỉ cao 9 pixel.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 54.8 | 65.0 | 44.6 | 90.5 |
| synth_only | 30.9 | 38.8 | 23.0 | 95.5 |

Model chỉ train trên 448 ảnh mô phỏng đạt 95.5 AP50 trên ảnh mô phỏng nhưng chỉ 30.9 trên ảnh thật, nên domain gap là 95.5 − 30.9 = 64.6 điểm. Trên ảnh thật, `synth_only` có precision 81.0% nhưng recall chỉ 23.8%: model ít khi đoán sai nhưng bỏ sót phần lớn vật thể. Trong `results/synth_only_misses.jpg`, ở r028 và r015 model bỏ sót gần như toàn bộ các ô tô trắng đỗ sát lề, ở gần camera, bị che một phần hoặc bị mép ảnh cắt. Nó cũng bỏ sót hầu hết xe nhỏ ở xa (r011, r020) và người đứng bên đường (r026).

Khác biệt lớn giữa hai miền nằm ở bối cảnh và điều kiện chụp. Theo `data/synth.csv`, 224/448 ảnh mô phỏng là ảnh đêm, 224 ảnh có mưa, 112 ảnh có sương, và 217 ảnh không có ô tô nào. Đường trong CARLA thường vắng, chỉ có một người đứng giữa khung hình và một xe buýt chắn ngang. Ảnh thật thì toàn ban ngày nắng, phố có hàng xe đỗ dày ở hai bên, nhiều xe rất nhỏ ở xa, và kính lái có vệt lóa. Mô phỏng hầu như không có xe đỗ nhìn nghiêng ở cự ly gần, đúng loại vật mà `synth_only` bỏ sót nhiều nhất.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng 30 ảnh thật lặp 1 lần, 400 bước, imgsz 480, freeze 10, seed 0, và cùng bộ nhãn đã rà (mã nhãn `961580631aaa`). Mỗi lượt chỉ đổi một yếu tố so với lượt làm mốc.

| Lượt | Mốc | Thay đổi | Ảnh mô phỏng | AP50 thật | car | person | Δ so với mốc |
|---|---|---|---:|---:|---:|---:|---:|
| thu1 | real_only | thêm synth ngẫu nhiên | 200 | 59.1 | 68.0 | 50.3 | +4.3 |
| thu2 | thu1 | giảm synth | 100 | 57.4 | 65.7 | 49.0 | −1.7 |
| thu3 | thu2 | `fliplr: 0.5` | 100 | 60.5 | 66.0 | 54.9 | +3.1 |
| thu4 | thu2 | lọc `night: 0`, `min_car: 1` | 100 (trong 116 ảnh đạt điều kiện lọc) | 47.8 | 62.1 | 33.5 | −9.6 |
| thu5 | thu3 | thêm `mosaic: 1.0` | 100 | 64.8 | 67.9 | 61.7 | +4.3 |
| thu6 | thu3 | offline dán vật vào ảnh thật (`paste_car: 4`, `paste_person: 2`, 30 bản sao) | 100 | 62.5 | 66.1 | 58.9 | +2.0 |
| thu7 | thu3 | offline `style: "fda"` cho ảnh mô phỏng (100 bản sao) | 100 | 55.8 | 62.2 | 49.4 | −4.7 |

thu1: giả thuyết là thêm 200 ảnh mô phỏng chọn ngẫu nhiên giúp model thấy nhiều xe và người hơn. AP50 thật tăng từ 54.8 lên 59.1, chủ yếu nhờ person (+5.7). Tôi giữ hướng trộn synthetic và thử đổi số lượng.

thu2: giả thuyết là ít ảnh mô phỏng hơn sẽ giảm lệch miền mà vẫn giữ lợi ích. AP50 giảm nhẹ xuống 57.4, nên 200 ảnh tốt hơn 100 ảnh khoảng 1.7 điểm. Mức chênh này nhỏ và có thể chỉ do lấy mẫu. Tôi giữ 100 ảnh làm mốc cho các lượt augmentation vì train nhanh hơn và dễ thấy tác động riêng của từng phép biến đổi.

thu3 (augmentation đơn giản): giả thuyết là lật ngang hợp lý vì xe và người xuất hiện ở cả hai bên đường. AP50 tăng 3.1 điểm so với thu2, person tăng 5.9 và precision tăng lên 79.6%. Trong `results/thu3_batch.jpg`, ảnh r046 bị lật mà các box xe vẫn ôm đúng vật, không lệch. Tôi giữ `fliplr` cho các lượt sau.

thu4 (lọc synthetic): giả thuyết là chỉ lấy ảnh ban ngày có ít nhất một xe sẽ giống ảnh thật hơn. Kết quả ngược lại: AP50 giảm còn 47.8, person giảm mạnh xuống 33.5. Xem `results/thu4_batch.jpg` thì thấy simulator gán nhãn car cả cho xe gần như bị xe buýt che khuất, ví dụ train-s-04-0004 có box dẹt dưới gầm xe buýt và train-s-03-0027 có box mỏng ở mép xe buýt. Cách gán này trái với quy tắc "box sát phần nhìn thấy" của ảnh thật, mà bộ lọc `min_car` lại ưu tiên đúng loại ảnh như vậy. Bỏ ảnh đêm cũng làm mất ảnh tối, trong khi tập test có vài ảnh thiếu sáng như r012, r031. Tôi quyết định không dùng bộ lọc này mà quay lại chọn ngẫu nhiên.

thu5 (augmentation nâng cao): giả thuyết là mosaic cho model thấy nhiều vật nhỏ và bối cảnh trộn giữa ảnh thật với mô phỏng trong cùng một ảnh. Đây là lượt tốt nhất: AP50 64.8, person 61.7, recall tăng từ 51.7% lên 58.7% và precision tăng lên 82.4%. Trong `results/thu5_batch.jpg`, các ô ghép giữ đúng box, ví dụ xe nhỏ của r059 nằm cạnh cảnh CARLA. Mặt khác, một số người bị cắt ở mép ô ghép (val-s-02-0004) và vẫn còn box xe bị che sau xe buýt (train-s-01-0056).

thu6: giả thuyết là dán xe và người nhỏ cắt từ simulator vào ảnh thật sẽ giúp phát hiện vật nhỏ ở xa. AP50 tăng 2.0 so với thu3 nhờ person (+4.0), nhưng car giảm nhẹ và precision tụt xuống 72.0%. Trong `results/thu6_augmented.jpg`, người dán vào có màu cam bóng như nhựa và một chiếc xe dán trên vạch qua đường trông lạc so với ánh sáng thật, nên model có thể học cả dấu hiệu "dán". Lượt này có ích nhưng kém mosaic.

thu7: giả thuyết là FDA đổi màu ảnh mô phỏng theo ảnh thật sẽ thu hẹp khác biệt màu sắc giữa hai miền. AP50 giảm còn 55.8. Trong `results/thu7_augmented.jpg`, FDA tạo các mảng màu loang, quầng sáng cầu vồng và vùng chói rất lớn ở ảnh đêm và ảnh có sương, nên ảnh trông kém thật hơn bản gốc. Tôi không dùng FDA.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 54.8 | 65.0 | 44.6 | 52.4 | 75.8 | 90.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.9 | 38.8 | 23.0 | 23.8 | 81.0 | 95.5 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 64.8 | 67.9 | 61.7 | 58.7 | 82.4 | 99.8 |
| thu6 | 30+100+30 | 400 | 480 | 10 | 62.5 | 66.1 | 58.9 | 53.8 | 72.0 | 98.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 60.5 | 66.0 | 54.9 | 51.7 | 79.6 | 99.7 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 59.1 | 68.0 | 50.3 | 52.4 | 75.8 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 57.4 | 65.7 | 49.0 | 50.3 | 78.3 | 99.8 |
| thu7 | 30+100+100 | 400 | 480 | 10 | 55.8 | 62.2 | 49.4 | 51.0 | 76.0 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 47.8 | 62.1 | 33.5 | 49.0 | 75.3 | 99.7 |

Cấu hình đã chọn: thu5 (30 ảnh thật, 100 ảnh mô phỏng chọn ngẫu nhiên, `fliplr: 0.5`, `mosaic: 1.0`, 400 bước, imgsz 480, freeze 10). thu5 đạt 64.8 AP50 trên 24 ảnh thật, cao hơn `real_only` 10.0 điểm. Phần tăng chủ yếu đến từ person (44.6 lên 61.7, số người tìm đúng tăng từ 12 lên 18 trên 35), còn car chỉ tăng 2.9 điểm. Recall tăng từ 52.4% lên 58.7% và precision tăng từ 75.8% lên 82.4%. Kết luận: trộn ảnh mô phỏng có ích khi đi cùng augmentation hình học (lật, ghép ảnh). Ngược lại, lọc synthetic theo metadata và đổi phong cách bằng FDA đều làm kết quả xấu đi. Trong `results/thu5_misses.jpg`, lỗi còn lại chủ yếu là xe và người rất nhỏ ở xa (r028, r019, r032) và người đi sát nhau che lẫn nhau (r024).

Giới hạn của bằng chứng: tôi chọn thu5 bằng chính 24 ảnh `test_real` sau khi so 9 lượt, nên con số 64.8 có thiên lệch lạc quan, vì cấu hình được chọn một phần do hợp với 24 ảnh này. Tập này chỉ có 143 box, trong đó 35 người, nên tìm thêm hay sót một người đã làm person AP thay đổi khoảng 3 điểm. Mỗi lượt chỉ chạy một seed (seed 0), và đổi seed còn đổi cả nhóm ảnh mô phỏng được chọn, nên các chênh lệch 1–3 điểm như thu1 so với thu2 chưa đủ tin cậy. Nhãn test cũng do chính tôi rà. Cần một tập chấm riêng (như tập của Coach) và chạy nhiều seed thì mới khẳng định được mức cải thiện 10 điểm.
