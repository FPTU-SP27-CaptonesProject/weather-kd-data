# Tool cắt và gán nhãn video thời tiết

Chạy ngay trên máy, dữ liệu không gửi đi đâu. Quy trình: **thêm video → cắt ảnh → vẽ box sẵn (tuỳ chọn) → duyệt và sửa → xuất YOLO**.

## Cài và chạy

Cần Python 3.9 trở lên và ffmpeg.

```bash
cd tools/video_labeler
pip install imageio-ffmpeg      # bỏ qua nếu máy đã có lệnh ffmpeg
python3 labeler.py              # tự mở http://127.0.0.1:8765
```

Dữ liệu nằm ở `~/weather-labels`. Đổi chỗ, ví dụ sang ổ ngoài, bằng `--workspace /Volumes/USB/weather-labels`.
Mỗi lần mở, tool tự sao lưu nhãn vào `backups/` (giữ 10 bản gần nhất).

## Các bước

1. **Video.** Dán đường dẫn file để dùng tại chỗ, không tốn thêm ổ. Nếu tải bằng `yt-dlp --write-info-json`, tool tự điền tên,
   kênh, link và giấy phép. Tool không tự tải video từ YouTube; chỉ dùng video được phép.
2. **Cắt ảnh.** Có hai cách, dùng chung được cho một video và cắt lại không làm mất nhãn cũ:
   - **Tự động:** từ đầu video, cứ N giây cắt một ảnh. Các chỗ sẽ cắt hiện sẵn trên thanh thời gian.
   - **Tự đánh dấu:** xem video, bấm `M` ở mỗi chỗ muốn lấy ảnh, rồi bấm cắt. Dấu được lưu lại nếu đóng tool giữa chừng.
3. **Vẽ box sẵn (tuỳ chọn).** `pip install ultralytics` (khá nặng), rồi bấm nút ở tab Ảnh và nhập đường dẫn file `.pt`.
   Nhận teacher 2 lớp của nhóm hoặc model COCO như `yolo26l.pt`. Ảnh đã có người sửa không bao giờ bị ghi đè. Để chạy trên máy có GPU,
   chép cả thư mục dữ liệu sang rồi chạy `python3 labeler.py prelabel --workspace <thư mục> --weights <file.pt>`; làm việc này
   **trước** khi bắt đầu sửa nhãn.
4. **Sửa nhãn.** Tự lưu sau mỗi thay đổi. `Enter` duyệt và sang ảnh sau, `X` bỏ ảnh, `1` Car, `2` LargeVehicle, `3` vùng bỏ qua,
   `K` box khó. Danh sách phím đầy đủ nằm ở cuối cột bên phải.
5. **Xuất.** Chỉ xuất ảnh đã duyệt, có thời tiết và video đã chọn tập train/val/test.

## File xuất ra

`exports/<thời điểm>/` gồm `images/<tập>/`, `labels/<tập>/` (YOLO, `0` Car, `1` LargeVehicle), `data.yaml`, `sources.csv` và `manifest.jsonl`.

- `data.yaml` chỉ ghi những tập có ảnh. Ultralytics cần cả `train` và `val`.
- `manifest.jsonl` dùng tên trường của data-v6, thêm `weather_severity`, `difficult`, `ignore_boxes`. Đây **chưa phải** dòng
  `wkd-manifest-v6` hợp lệ: `source_dataset` là `selfvideo`, và chưa có `source_partition`, `role_branch`. Hai trường đó do bước dựng
  release quyết định.
- Box cạnh dưới 2 px bị bỏ, giống data-v6.
- Vùng bỏ qua được tô xám theo mặc định; xe đã có box nằm trong vùng đó vẫn giữ nguyên. Có thể chọn bỏ cả ảnh (cách data-v6 làm với STF).

## Lưu ý khi làm dữ liệu

- Mọi video cùng kênh luôn chung một tập, để cảnh và camera của test không xuất hiện trong train. Vì vậy hãy ghi tên kênh cho mọi video.
- Box vẽ sẵn làm nhãn nghiêng về model đã vẽ. Với tập test, cần soát từng xe, kể cả xe model bỏ sót.
- Nhiều người cùng làm: mỗi người nhận các video khác nhau trên máy mình, rồi gộp các thư mục đã xuất. Tool chỉ giữ một kênh trong
  một tập trên từng máy, nên cần thống nhất trước kênh nào vào tập nào.
