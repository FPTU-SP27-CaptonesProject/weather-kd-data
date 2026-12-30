# Weather Labeler

App cắt và gán nhãn video thời tiết cho macOS (chip Apple) và Windows. Chạy hoàn toàn trên máy, không gửi dữ liệu đi đâu.
Quy trình: **thêm video rồi cắt, hoặc kéo ảnh có sẵn vào → duyệt ảnh → chạy model → duyệt nhãn → lưu và xem kết quả**.

## Cài app

Tải bản cho máy của bạn ở trang [Releases](https://github.com/FPTU-SP27-CaptonesProject/weather-kd-data/releases) (tên bắt đầu bằng
"Weather Labeler"), giải nén, rồi làm theo `HUONG-DAN.txt`. Không cần cài Python. App chưa có chữ ký của Apple và Microsoft nên lần đầu
mở sẽ có cảnh báo; `HUONG-DAN.txt` chỉ cách mở. Để phát hành bản mới, đẩy tag `weather-labeler-v<số>`.

Mọi dữ liệu nằm trong `WeatherLabeler-data/` cạnh app: `results/` (kết quả), `models/`, `videos/`, `frames/`, `labels.db`, `backups/`
(sao lưu nhãn mỗi lần mở app, giữ 10 bản). Khi cập nhật app, giữ lại thư mục này.

### Chạy từ mã nguồn

Dùng cho Mac chip Intel, Linux, hoặc khi sửa code. Cần Python 3.9 trở lên.

```bash
cd tools/video_labeler
pip install imageio-ffmpeg pillow && python3 labeler.py          # chạy trong trình duyệt, đủ mọi phần trừ chạy model
pip install -r requirements-app.txt && python3 app.py     # cửa sổ riêng, có chạy model (cần Python 3.10 trở lên)
```

## Các bước

1. **Video.** Bấm "Chọn video". App dùng file tại chỗ, không sao chép. Nếu tải bằng `yt-dlp --write-info-json`, app tự điền tên,
   kênh, link và giấy phép. App không tự tải video từ YouTube; chỉ dùng video được phép.
   Ảnh có sẵn: kéo ảnh hoặc cả thư mục vào cửa sổ app (JPG, PNG, WebP, BMP, TIFF). App chép ảnh vào, xoay đúng chiều, bỏ EXIF và bỏ
   qua ảnh trùng. Mỗi lần kéo là một nguồn riêng, có kênh và tập riêng như video.
   **Cắt ảnh** từ video có hai cách, dùng chung được cho một video và cắt lại không làm mất nhãn cũ:
   - **Tự động:** chọn khoảng từ lúc nào đến lúc nào (mặc định cả video), rồi cứ N giây cắt một ảnh. Các chỗ sẽ cắt hiện sẵn trên
     thanh thời gian. Video có đoạn ngày, đoạn đêm thì cắt từng khoảng, mỗi khoảng ghi thời tiết và thời điểm riêng.
   - **Tự đánh dấu:** xem video, bấm `M` ở mỗi chỗ muốn lấy ảnh, rồi bấm cắt. Mỗi dấu giữ thời tiết và thời điểm đang chọn
     lúc bấm; đổi lựa chọn chỉ ảnh hưởng các dấu sau. Dấu được lưu lại nếu đóng tool giữa chừng.
2. **Duyệt ảnh.** Giữ ảnh dùng được, bỏ ảnh hỏng: bấm ngay trên từng ảnh, chọn nhiều ảnh, hoặc xem lớn rồi dùng `Enter` và `X`.
3. **Chạy model (tuỳ chọn).** Chỉ chạy trên ảnh đã giữ. Thêm file `.pt` của Ultralytics (teacher của nhóm) hoặc tải model mẫu COCO. App tự ghép lớp về
   4 nhãn của app, sửa được bằng tay. Teacher v4 (10 lớp BDD100K) vẽ được cả đèn và biển báo; teacher v6 chỉ biết xe; YOLO mẫu biết
   đèn và biển Stop. Chạy lần lượt hai model thì mỗi model chỉ thay các lớp nó biết. Bấm vào ảnh để chọn, hoặc không chọn gì để chạy mọi ảnh model chưa chạy, rồi bấm "Chạy model". Ảnh đã có người sửa không bao giờ bị
   ghi đè. App chạy model bằng CPU. Muốn dùng GPU, chép cả thư mục dữ liệu sang máy đó rồi chạy
   `python3 labeler.py prelabel --workspace <thư mục> --weights <file.pt>`, làm **trước** khi bắt đầu sửa nhãn.
4. **Duyệt nhãn.** Tự lưu sau mỗi thay đổi. `Enter` duyệt và sang ảnh sau, `X` bỏ ảnh, `1` Car, `2` LargeVehicle, `3` TrafficLight, `4` TrafficSign, `5` vùng bỏ qua,
   `K` box khó. Nút "Hoàn tác" cạnh một box lùi riêng box đó; `Ctrl/⌘ Z` lùi thay đổi gần nhất của cả ảnh. Danh sách phím đầy đủ nằm ở cuối cột bên phải.
5. **Kết quả.** Lưu các ảnh đã duyệt nhãn, có thời tiết và video đã chọn tập, rồi xem lại ngay trong app theo tập và thời tiết.

## File kết quả

`WeatherLabeler-data/results/<thời điểm>/` gồm `images/<tập>/`, `labels/<tập>/` (YOLO, `0` Car, `1` LargeVehicle, `2` TrafficLight, `3` TrafficSign), `data.yaml`, `sources.csv` và `manifest.jsonl`.

- `data.yaml` chỉ ghi những tập có ảnh. Ultralytics cần cả `train` và `val`.
- `manifest.jsonl` dùng tên trường của data-v6, thêm `difficult`, `ignore_boxes`. Đây **chưa phải** dòng
  `wkd-manifest-v6` hợp lệ: `source_dataset` là `selfvideo`, và chưa có `source_partition`, `role_branch`. Hai trường đó do bước dựng
  release quyết định.
- `reviewed_classes` là số nhãn người duyệt đã soát trong ảnh. Ảnh duyệt bằng bản 1.0 có giá trị 2, tức là chưa soát đèn và biển báo.
- data-v6 chỉ có nhãn xe. Không trộn thẳng với dữ liệu 4 nhãn này để train: đèn và biển báo trong ảnh data-v6 sẽ bị học là nền.
- Box cạnh dưới 2 px bị bỏ, giống data-v6.
- Vùng bỏ qua được tô xám theo mặc định; xe đã có box nằm trong vùng đó vẫn giữ nguyên. Có thể chọn bỏ cả ảnh (cách data-v6 làm với STF).

## Lưu ý khi làm dữ liệu

- Mọi video cùng kênh luôn chung một tập, để cảnh và camera của test không xuất hiện trong train. Vì vậy hãy ghi tên kênh cho mọi video.
- Box vẽ sẵn làm nhãn nghiêng về model đã vẽ. Với tập test, cần soát từng xe, kể cả xe model bỏ sót.
- Nhiều người cùng làm: mỗi người nhận các video khác nhau trên máy mình, rồi gộp các thư mục kết quả. App chỉ giữ một kênh trong
  một tập trên từng máy, nên cần thống nhất trước kênh nào vào tập nào.
