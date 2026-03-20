#!/bin/bash
# ============================================================================
# Octopus Ray Serve — Operational Runbook
# ============================================================================
# Copy/paste các lệnh bên dưới. KHÔNG chạy file này trực tiếp.
# DO NOT run this file directly. Copy commands as needed.
# ============================================================================

# ============================================================================
# 1. FIRST TIME SETUP | Cài đặt lần đầu
# ============================================================================

# 1a. Clone/copy repo về máy
cd /opt/octopus-serve          # hoặc bất kỳ đâu trên host

# 1b. Đặt model ONNX vào thư mục models/
mkdir -p models
cp /path/to/your_model.onnx models/octopus_api_1.onnx
# cp /path/to/embed_model.onnx models/octopus_api_2.onnx
# cp /path/to/score_model.onnx models/octopus_api_3.onnx

# 1c. Sửa config.yaml theo nhu cầu (batch size, rate limits, etc.)
vi config.yaml

# 1d. Sửa tokens.txt — thêm API keys cho users
vi tokens.txt

# 1e. Build image (chỉ cần 1 lần, hoặc khi code thay đổi)
docker compose build

# ============================================================================
# 2. START / STOP / RESTART | Khởi động / Dừng / Khởi động lại
# ============================================================================

# --- Start toàn bộ (head + 1 worker) ---
docker compose up -d

# --- Start chỉ head (single node, GPU trên head) ---
docker compose up -d head

# --- Start head + N workers trên CÙNG MÁY ---
docker compose up -d --scale worker=3

# --- Stop toàn bộ ---
docker compose down

# --- Stop nhưng giữ volumes (logs) ---
docker compose stop

# --- Restart head (sau khi đổi deployment/autoscaling config) ---
docker compose restart head

# --- Restart worker ---
docker compose restart worker

# ============================================================================
# 3. MULTI-MACHINE | Nhiều máy
# ============================================================================

# --- Máy 1: Head node ---
# Copy repo + config.yaml + tokens.txt + models/ sang máy 1
docker compose up -d head

# --- Máy 2+: Worker nodes ---
# Copy repo + config.yaml + models/ sang mỗi máy worker
# (tokens.txt không cần trên worker — chỉ head chạy FastAPI)
OCTOPUS_HEAD_ADDRESS=192.168.1.100:6379 docker compose up -d worker

# --- Máy 3: Thêm 1 worker nữa ---
OCTOPUS_HEAD_ADDRESS=192.168.1.100:6379 docker compose up -d worker

# HEALTH CHECK:
# 1. Health
curl -s http://localhost:8000/health | python3 -m json.tool

# 2. Config status
curl -s http://localhost:8000/config/status | python3 -m json.tool

# 3. Token status
curl -s http://localhost:8000/tokens/status | python3 -m json.tool

# 4. API với valid key (dummy response vì chưa có model)
curl -s -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: T2_client_acme_corp" \
  -d '{"data": [1,2,3]}' | python3 -m json.tool

# 5. API không key (expect 401)
curl -s -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"data": [1]}' | python3 -m json.tool

# 6. API key sai (expect 401)
curl -s -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: T3_fake_hacker_key" \
  -d '{"data": [1]}' | python3 -m json.tool

# 7. Ray Dashboard (mở browser)
echo "http://<your_ip>:8265"

# ============================================================================
# 4. GPU SCALING | Thêm/bớt GPU
# ============================================================================

# --- Thêm GPU: start thêm worker (Ray tự detect GPU) ---
docker compose up -d --scale worker=4    # cùng máy
# hoặc trên máy khác:
OCTOPUS_HEAD_ADDRESS=<head_ip>:6379 docker compose up -d worker

# --- Bớt GPU: stop worker ---
docker compose stop worker              # stop tất cả workers
# hoặc giảm số lượng:
docker compose up -d --scale worker=2   # từ 4 xuống 2

# --- Kiểm tra cluster thấy bao nhiêu GPU ---
curl -s http://localhost:8000/health | python3 -m json.tool
# → "cluster_gpus": 4, "cluster_nodes": 5

# ============================================================================
# 5. CONFIG HOT-RELOAD | Đổi config không restart
# ============================================================================

# --- Đổi rate limits (hot-reload, không restart) ---
vi config.yaml                  # sửa rate_limit section
# Chờ 5 giây hoặc force reload:
curl -X POST http://localhost:8000/config/reload
# Verify:
curl -s http://localhost:8000/config/status | python3 -m json.tool

# --- Đổi deployment/autoscaling (cần restart) ---
vi config.yaml                  # sửa deployments hoặc autoscaling
docker compose restart head     # chỉ restart head

# ============================================================================
# 6. TOKEN MANAGEMENT | Quản lý API keys
# ============================================================================

# --- Thêm user mới (hot-reload, không restart) ---
echo "T2_new_client_abc123" >> tokens.txt
# Chờ 5 giây hoặc:
curl -X POST http://localhost:8000/tokens/reload

# --- Xóa user (hot-reload) ---
# Xóa dòng chứa token trong tokens.txt
sed -i '/T2_bad_client/d' tokens.txt
curl -X POST http://localhost:8000/tokens/reload

# --- Kiểm tra tokens ---
curl -s http://localhost:8000/tokens/status | python3 -m json.tool
# → {"auth_enabled": true, "token_count": 9, "token_version": 2}

curl -s http://localhost:8000/tokens/list | python3 -m json.tool
# → hiện prefix 8 ký tự + tier, KHÔNG hiện full token

# ============================================================================
# 7. HEALTH CHECK & MONITORING | Kiểm tra sức khỏe
# ============================================================================

# --- Health check ---
curl -s http://localhost:8000/health | python3 -m json.tool

# --- Config status ---
curl -s http://localhost:8000/config/status | python3 -m json.tool

# --- Ray Dashboard (browser) ---
# http://<head_ip>:8265

# --- Xem logs real-time ---
docker compose logs -f head
docker compose logs -f worker
docker compose logs -f          # tất cả

# --- Xem logs có filter ---
docker compose logs head | grep ERROR
docker compose logs head | grep "HOT-RELOAD"
docker compose logs head | grep "batch_size"

# ============================================================================
# 8. TEST API | Gọi thử API
# ============================================================================

# --- Test predict (GPU) ---
curl -s -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: T2_client_acme_corp" \
  -d '{"data": [[0.1, 0.2, 0.3]]}' | python3 -m json.tool

# --- Test embed (GPU) ---
curl -s -X POST http://localhost:8000/api/v1/embed \
  -H "Content-Type: application/json" \
  -H "X-API-Key: T3_bank_vietcombank_prod" \
  -d '{"data": [[0.1, 0.2, 0.3]]}' | python3 -m json.tool

# --- Test pipeline (preprocess → GPU → postprocess) ---
curl -s -X POST http://localhost:8000/api/v1/pipeline \
  -H "Content-Type: application/json" \
  -H "X-API-Key: T2_client_acme_corp" \
  -d '{"audio": "base64_encoded_data"}' | python3 -m json.tool

# --- Test không có key (expect 401) ---
curl -s -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"data": [1]}' | python3 -m json.tool
# → {"error": "Unauthorized", ...}

# --- Test key sai (expect 401) ---
curl -s -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: T3_fake_key_not_in_file" \
  -d '{"data": [1]}' | python3 -m json.tool
# → {"error": "Unauthorized", ...}

# --- Load test nhanh (cần httpx hoặc hey) ---
# pip install httpx
python3 -c "
import httpx, time, concurrent.futures
URL = 'http://localhost:8000/api/v1/predict'
HEADERS = {'Content-Type': 'application/json', 'X-API-Key': 'T3_bank_vietcombank_prod'}
DATA = {'data': [[0.1]*80]}
N = 100

def call(_):
    r = httpx.post(URL, json=DATA, headers=HEADERS, timeout=10)
    return r.status_code

start = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    results = list(ex.map(call, range(N)))
elapsed = time.time() - start
ok = results.count(200)
print(f'{N} requests in {elapsed:.1f}s = {N/elapsed:.0f} req/s, {ok}/{N} success')
"

# ============================================================================
# 9. TROUBLESHOOTING | Xử lý sự cố
# ============================================================================

# --- Container không start ---
docker compose logs head | tail -50
# Tìm "FATAL: Config file not found" → thiếu mount config.yaml
# Tìm "Ray failed to start" → NVIDIA driver issue

# --- Worker không kết nối head ---
docker compose logs worker | grep "Retry"
# Kiểm tra: head có healthy không?
curl http://<head_ip>:8000/health
# Kiểm tra port 6379 mở:
nc -zv <head_ip> 6379

# --- 401 Unauthorized bất ngờ ---
curl -s http://localhost:8000/tokens/status
# auth_enabled=true nhưng token_count=0 → tokens.txt rỗng hoặc không mount
# Kiểm tra mount:
docker compose exec head cat /config/tokens.txt

# --- 429 Too Many Requests ---
# Xem tier hiện tại:
curl -s http://localhost:8000/config/status
# Nâng tier hoặc tăng limits:
vi config.yaml    # sửa rate_limit
curl -X POST http://localhost:8000/config/reload

# --- CUDA OOM ---
docker compose logs head | grep "CUDA"
# Giảm max_batch_size trong config.yaml → restart head

# --- Kiểm tra GPU allocation ---
docker compose exec head python3 -c "import ray; ray.init('auto'); print(ray.cluster_resources())"

# ============================================================================
# 10. UPDATE CODE | Cập nhật code
# ============================================================================

# --- Update code (rebuild image, restart) ---
git pull                        # hoặc copy code mới
docker compose build            # rebuild image
docker compose up -d            # restart với image mới
# Config + tokens + models giữ nguyên (mount từ host)

# --- Update chỉ head (zero-downtime cho workers) ---
docker compose build head
docker compose up -d head

# --- Rolling update workers ---
docker compose build worker
docker compose up -d --scale worker=3   # tạo workers mới
# Workers cũ tự drain, mới tự join
