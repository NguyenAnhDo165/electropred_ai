# ElectroPred AI - Dự đoán tiền điện sinh viên

## Chạy local bằng Flask

```powershell
cd electropred_ai
py -m ensurepip --upgrade
py -m pip install -r requirements.txt
py train_model.py
py app.py
```

Mở trình duyệt tại: `http://127.0.0.1:5000`

## Lỗi Chart.js kéo dài vô hạn

Bản này đã tắt cơ chế responsive auto-resize của Chart.js. Canvas được khóa kích thước trong `.chart-wrap`, chart chỉ được render khi tab đang mở để tránh resize loop.

## Deploy lên Flask hosting
Dễ nhất là dùng Render hoặc Railway:

1. Đẩy thư mục `electropred_ai` lên GitHub.
2. Tạo file `Procfile` nếu chưa có:

```txt
web: gunicorn app:app
```

3. Cài thêm `gunicorn` trong `requirements.txt`.
4. Trên Render/Railway, chọn Python Web Service.
5. Build command:

```bash
pip install -r requirements.txt
```

6. Start command:

```bash
gunicorn app:app
```

## Deploy lên Firebase

Firebase Hosting chỉ chạy frontend tĩnh, không chạy trực tiếp model Python Flask. Nếu muốn dùng Firebase, có 2 cách:

### Cách 1: Firebase Hosting + Flask API riêng

- Frontend deploy lên Firebase Hosting.
- Backend Flask deploy lên Render/Railway.
- Trong frontend đổi URL `/api/predict` thành URL API Flask thật, ví dụ `https://ten-app.onrender.com/api/predict`.

### Cách 2: Firebase Functions

Cách này phức tạp hơn vì phải viết lại backend sang Node.js hoặc dùng Cloud Run cho Python.

Khuyến nghị cho project này: deploy Flask lên Render/Railway trước, vì model đang là Python `.joblib`.


## Cập nhật đơn giá điện

Frontend đã có mục **Đơn giá điện phòng trọ** cho người dùng chọn 3.200 / 3.500 / 3.800 / 4.000đ/kWh. Backend không còn lấy trực tiếp tiền điện dự đoán làm kết quả cuối, mà ưu tiên dự đoán `sokWh`, sau đó tính:

```text
Tiền điện dự kiến = kWh dự kiến × đơn giá điện người dùng chọn
```

API `/api/predict` nhận thêm trường `price_per_kwh`.
