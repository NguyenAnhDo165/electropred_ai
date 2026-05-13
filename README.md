# ElectroPred AI - Linear Regression Only

Bản này đã được sửa theo yêu cầu: **chỉ sử dụng Linear Regression**, không dùng Random Forest, Gradient Boosting, Extra Trees, Ridge hay Huber Regression.

## Logic dự đoán

Ứng dụng dự đoán số điện tiêu thụ trước:

```text
sokWh = Linear Regression(input features)
```

Sau đó tính tiền điện theo đơn giá người dùng chọn:

```text
Tiền điện dự kiến = kWh dự kiến × đơn giá điện
```

Các đơn giá mặc định trên giao diện:

- 3.200đ/kWh
- 3.500đ/kWh
- 3.800đ/kWh
- 4.000đ/kWh

## Mô hình Machine Learning

File `train_model.py` hiện chỉ import và huấn luyện:

```python
from sklearn.linear_model import LinearRegression
```

Pipeline sử dụng:

```python
StandardScaler() + LinearRegression()
```

Dữ liệu vẫn được chia ngẫu nhiên theo tỷ lệ 80:20 với `random_state=42`.

## Xử lý dữ liệu

Trước khi train, hệ thống vẫn giữ các bước thống kê để giảm sai số:

- Kiểm tra miền hợp lý của input.
- Kiểm tra quan hệ `tiendien ≈ sokWh × tien/kWh`.
- Loại outlier bằng IQR và robust MAD z-score.
- Winsorize nhẹ nhãn `sokWh` ở mức 1%-99%.
- Đánh giá bằng R², MAE, RMSE và 5-fold cross-validation.

## Chạy local bằng Flask

Trên Windows, không dùng `gunicorn` để chạy local.

```powershell
cd electropred_ai
py -m ensurepip --upgrade
py -m pip install -r requirements.txt
py train_model.py
py app.py
```

Mở trình duyệt tại:

```text
http://127.0.0.1:5000
```

## Lưu ý lỗi gunicorn trên Windows

Nếu chạy:

```powershell
gunicorn app:app
```

và bị lỗi `No module named fcntl`, đó là lỗi bình thường vì `gunicorn` chỉ dùng cho Linux/server deploy. Trên Windows hãy dùng:

```powershell
py app.py
```

## Deploy lên Render/Railway/Floak

Khi deploy trên môi trường Linux, có thể dùng `gunicorn`.

Build command:

```bash
pip install -r requirements.txt
python train_model.py
```

Start command:

```bash
gunicorn app:app
```

`Procfile`:

```txt
web: gunicorn app:app
```

## Deploy với Firebase

Firebase Hosting chỉ phù hợp với frontend tĩnh. Vì project này dùng Flask + model `.joblib`, nên nên triển khai theo hướng:

- Frontend trên Firebase Hosting.
- Backend Flask trên Render/Railway/Floak/Cloud Run.
- Frontend gọi API Flask public, ví dụ `/api/predict` đổi thành URL backend thật.

Đối với bài nộp môn học, cách đơn giản nhất là chạy Flask local hoặc deploy Flask lên Render/Railway/Floak.
