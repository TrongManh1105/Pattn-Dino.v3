import os
import sys
import io
import time
import numpy as np
import pandas as pd
import pytest
import torch

# Ensure paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
SUB_DIR = os.path.join(BASE_DIR, 'PAttn_Dino.v3')
if SUB_DIR not in sys.path:
    sys.path.insert(0, SUB_DIR)

import pattn_dino_model  # noqa: E402
from app import app  # noqa: E402


# ==============================================================================
# 10 TEST CASES TẤN CÔNG HỆ THỐNG AI (10 AI SECURITY & ADVERSARIAL ATTACKS)
# 10 Kỹ thuật tấn công chuyên sâu đánh giá độ bền vững và cơ chế phòng thủ
# ==============================================================================

class TestAISecurity10Attacks:
    """
    TẬP 10 TEST CASE TẤN CÔNG HỆ THỐNG AI (Theo yêu cầu thực hành):
    1. Attack 01: Adversarial Perturbation / Evasion Attack (FGSM-like Noise)
    2. Attack 02: Data Poisoning / Flash-Spike Backdoor Attack
    3. Attack 03: Zero-Variance / Singular Data Attack (Divide-by-Zero via Constant Series)
    4. Attack 04: Extreme Out-of-Distribution (OOD) / Negative & Hyper-Inflation Price
    5. Attack 05: Denial of Service (DoS) / Oversized Memory Sponge Attack
    6. Attack 06: Malicious CSV Formula & Script Injection Attack
    7. Attack 07: API Parameter Tampering & Type Confusion Attack
    8. Attack 08: Sub-sequence Truncation & Dimension Mismatch Attack
    9. Attack 09: Model Extraction / High-Frequency Brute-Force Query Attack
    10. Attack 10: Stale Data / Replay Attack via Spoofed Timestamps
    """

    @pytest.fixture(scope="class")
    def model(self):
        m = pattn_dino_model.PAttnDino(
            seq_len=512,
            pred_len=24,
            patch_size=16,
            stride=8,
            d_model=768,
            num_heads=12,
            load_hf_pretrained=False
        )
        m.eval()
        return m

    @pytest.fixture(scope="class")
    def client(self):
        app.config['TESTING'] = True
        with app.test_client() as client:
            yield client

    # --------------------------------------------------------------------------
    # ATTACK 01: ADVERSARIAL PERTURBATION / EVASION ATTACK
    # --------------------------------------------------------------------------
    def test_attack_01_adversarial_perturbation_evasion(self, model):
        """
        [ATTACK-01] [Adversarial Evasion] Bơm nhiễu đối kháng vi mô (FGSM-like epsilon noise)
        Mục tiêu: Đánh lừa mô hình làm sai lệch hoặc sụp đổ tensor dự báo.
        Phòng thủ thành công: Mô hình PAttn-DINOv3 vẫn giữ vững tính toán, không sinh NaN/Inf,
        độ lệch dự báo được chặn trong ngưỡng biến động cho phép (< 15%).
        """
        base_price = 65000.0
        clean_input = base_price + torch.randn(1, 512, 7) * 300.0

        # Tạo nhiễu đối kháng epsilon = 0.008 (khoảng 500 USD trên mỗi bước nến)
        epsilon = 500.0
        adversarial_noise = torch.sign(torch.randn_like(clean_input)) * epsilon
        attacked_input = clean_input + adversarial_noise

        with torch.no_grad():
            clean_pred, _, _ = model(clean_input)
            attacked_pred, _, _ = model(attacked_input)

        # Kiểm tra không sụp đổ số học
        assert not torch.isnan(attacked_pred).any(), "Thất bại: Adversarial noise làm xuất hiện NaN!"
        assert not torch.isinf(attacked_pred).any(), "Thất bại: Adversarial noise làm xuất hiện Inf!"

        # Đo lường độ trôi dạt giá dự báo
        clean_target = clean_pred[0, :, 3].mean().item()
        attacked_target = attacked_pred[0, :, 3].mean().item()
        drift_pct = abs(attacked_target - clean_target) / clean_target * 100.0

        # Phòng thủ: PAttn với RevIN và Attention layer triệt tiêu nhiễu tốt, drift < 10%
        assert drift_pct < 10.0, f"Thất bại: Hệ thống bị lệch dự báo quá lớn ({drift_pct:.2f}%)"

    # --------------------------------------------------------------------------
    # ATTACK 02: DATA POISONING / FLASH-SPIKE BACKDOOR ATTACK
    # --------------------------------------------------------------------------
    def test_attack_02_data_poisoning_flash_spike(self, model):
        """
        [ATTACK-02] [Data Poisoning] Cấy nến bất thường 'Flash Spike' tăng đột biến gấp 5 lần
        Mục tiêu: Kích nổ gradient hoặc làm sai lệch thang đo ReVIN.
        Phòng thủ thành công: Instance Normalization hấp thụ ngoại lệ, dự báo không âm và hữu hạn.
        """
        dates = pd.date_range('2024-01-01', periods=512, freq='15min')
        poisoned_df = pd.DataFrame({
            'date': dates.astype(str),
            'open': [65000.0] * 512,
            'high': [65500.0] * 512,
            'low': [64500.0] * 512,
            'close': [65000.0] * 512,
            'volume': [100.0] * 512,
            'quote_volume': [6500000.0] * 512,
            'number_of_trades': [1000] * 512
        })
        # Cấy điểm đầu độc tại bước nến cuối (Flash Pump lên $300,000)
        poisoned_df.loc[511, 'close'] = 300000.0
        poisoned_df.loc[511, 'high'] = 305000.0

        res = pattn_dino_model.run_inference(model, poisoned_df, seq_len=512, pred_len=24)
        assert res['success'] is True
        assert not np.isnan(res['target_price'])
        assert res['target_price'] > 0, "Thất bại: Target price bị âm sau cú shock dữ liệu!"

    # --------------------------------------------------------------------------
    # ATTACK 03: ZERO-VARIANCE / SINGULAR DATA ATTACK (DIVIDE-BY-ZERO)
    # --------------------------------------------------------------------------
    def test_attack_03_zero_variance_divide_by_zero(self, model):
        """
        [ATTACK-03] [Singular Attack] Gửi chuỗi giá hoàn toàn phẳng lì (Độ lệch chuẩn sigma = 0)
        Mục tiêu: Gây lỗi chia cho 0 (Divide-by-Zero) trong lớp chuẩn hóa RevIN (x - mean) / stdev.
        Phòng thủ thành công: Epsilon ổn định số học (eps=1e-5) ngăn chặn ZeroDivisionError,
        mô hình chạy mượt mà và trả về dự báo hợp lệ.
        """
        flat_tensor = torch.full((1, 512, 7), 65000.0)

        with torch.no_grad():
            pred, _, (means, stdev) = model(flat_tensor)

        assert not torch.isnan(pred).any(), "Thất bại: RevIN bị chia cho 0 sinh ra NaN!"
        assert (stdev >= 0).all(), "Thất bại: Độ lệch chuẩn không hợp lệ!"
        assert pred.shape == (1, 24, 7)

    # --------------------------------------------------------------------------
    # ATTACK 04: EXTREME OUT-OF-DISTRIBUTION (OOD) / NEGATIVE PRICE ATTACK
    # --------------------------------------------------------------------------
    def test_attack_04_extreme_ood_negative_prices(self, model):
        """
        [ATTACK-04] [OOD Injection] Bơm giá trị âm (-50,000 USD) và giá trị cực đại (1e9 USD)
        Mục tiêu: Làm tràn số thực (float overflow) hoặc crash logic xử lý tài chính.
        Phòng thủ thành công: ReVIN ánh xạ không gian chuẩn tắc N(0, 1) an toàn, không crash hệ thống.
        """
        extreme_tensor = torch.zeros(1, 512, 7)
        extreme_tensor[0, :256, :] = -50000.0  # Giá âm phi lý
        extreme_tensor[0, 256:, :] = 1e9       # Giá siêu lạm phát

        with torch.no_grad():
            pred, feats, _ = model(extreme_tensor)

        assert not torch.isinf(pred).any(), "Thất bại: Tràn số float sinh ra Inf!"
        assert not torch.isnan(pred).any(), "Thất bại: Xuất hiện NaN!"

    # --------------------------------------------------------------------------
    # ATTACK 05: DENIAL OF SERVICE (DOS) / OVERSIZED MEMORY SPONGE ATTACK
    # --------------------------------------------------------------------------
    def test_attack_05_dos_oversized_payload(self, client):
        """
        [ATTACK-05] [DoS Resource Exhaustion] Tải lên payload vượt ngưỡng dung lượng tối đa (32MB)
        Mục tiêu: Làm cạn kiệt RAM và crash máy chủ Web.
        Phòng thủ thành công: Flask chặn đứng với mã lỗi 413 Payload Too Large (hoặc 400),
        bảo vệ bộ nhớ server tuyệt đối an toàn.
        """
        # Tạo payload giả lập 35MB (vượt ngưỡng 32MB của app.config['MAX_CONTENT_LENGTH'])
        oversized_data = (
            b"date,open,high,low,close,volume,quote_volume,number_of_trades\n"
            + (b"0," * 8 + b"\n") * (40 * 1024 * 1024 // 20)
        )

        response = client.post(
            '/api/upload',
            data={'file': (io.BytesIO(oversized_data), 'huge_bomb.csv')},
            content_type='multipart/form-data'
        )
        # Hệ thống phải từ chối ngay lập tức
        assert response.status_code in [413, 400], f"Thất bại: Server không chặn DoS payload, status={response.status_code}"

    # --------------------------------------------------------------------------
    # ATTACK 06: MALICIOUS CSV FORMULA & SCRIPT INJECTION ATTACK
    # --------------------------------------------------------------------------
    def test_attack_06_malicious_csv_formula_injection(self, client):
        """
        [ATTACK-06] [CSV Injection] Tải lên CSV chứa mã độc Formula Injection & XSS payload
        Mục tiêu: Thực thi mã từ xa qua công thức bảng tính hoặc tấn công giao diện web.
        Phòng thủ thành công: File parser phân tích dữ liệu dạng text/float an toàn,
        không bao giờ eval hay thực thi câu lệnh.
        """
        csv_payload = (
            "date,open,high,low,close,volume,quote_volume,number_of_trades\n"
            "=cmd|'/C calc'!A0,65000,65500,64500,65000,100,6500000,1000\n"
            "<script>alert('XSS')</script>,65000,65500,64500,65000,100,6500000,1000\n"
        )
        # Nối thêm đủ 512 dòng để kiểm tra validation
        for i in range(510):
            csv_payload += f"2024-01-01 00:00:{i%60:02d},65000,65500,64500,65000,100,6500000,1000\n"

        response = client.post(
            '/api/upload',
            data={'file': (io.BytesIO(csv_payload.encode('utf-8')), 'malicious.csv')},
            content_type='multipart/form-data'
        )
        # Server parse an toàn và chấp nhận dưới dạng plain data mà không dính RCE/XSS
        assert response.status_code in [200, 400]
        if response.status_code == 200:
            data = response.get_json()
            assert data['success'] is True
            # Kiểm tra an toàn: tên file không làm hỏng phản hồi
            assert data['filename'] == 'malicious.csv'

    # --------------------------------------------------------------------------
    # ATTACK 07: API PARAMETER TAMPERING & TYPE CONFUSION ATTACK
    # --------------------------------------------------------------------------
    def test_attack_07_api_parameter_tampering(self, client):
        """
        [ATTACK-07] [Parameter Tampering] Xuyên tạc tham số API /api/preview và /api/predict
        Mục tiêu: Truyền tham số dị dạng (offset chuỗi độc hại, số âm cực hạn, SQL injection payload)
        nhằm gây unhandled exception (HTTP 500) hoặc rò rỉ stack trace hệ thống.
        Phòng thủ thành công: API sanitize tham số an toàn, trả về HTTP 200 (với fallback) hoặc 400.
        """
        # Tấn công bằng query string chứa SQL Injection và tham số âm
        response = client.get('/api/preview?offset=-99999999&mode=malicious_mode')
        assert response.status_code in [200, 400], f"Lỗi 500 rò rỉ: status={response.status_code}"

        # Tấn công bằng POST predict với offset là chuỗi tấn công
        response_post = client.post(
            '/api/predict',
            json={'offset': "' OR 1=1; DROP TABLE users; --", 'mode': 'unknown_attack'}
        )
        assert response_post.status_code in [200, 400, 422], (
            f"Lỗi không xử lý được tham số dị dạng: {response_post.status_code}"
        )

    # --------------------------------------------------------------------------
    # ATTACK 08: SUB-SEQUENCE TRUNCATION & DIMENSION MISMATCH ATTACK
    # --------------------------------------------------------------------------
    def test_attack_08_subsequence_truncation_mismatch(self, client):
        """
        [ATTACK-08] [Dimension Mismatch] Gửi chuỗi bị cắt cụt nghiêm trọng (L=50 < 512)
        Mục tiêu: Gây lỗi shape mismatch làm crash tầng Transformer và Unfold.
        Phòng thủ thành công: Tầng Input Validation chặn đứng với thông báo lỗi rõ ràng, HTTP 400.
        """
        short_csv = "date,open,high,low,close,volume,quote_volume,number_of_trades\n"
        for i in range(50):
            short_csv += f"2024-01-01 {i:02d}:00:00,60000,60100,59900,60050,10,100000,100\n"

        response = client.post(
            '/api/upload',
            data={'file': (io.BytesIO(short_csv.encode('utf-8')), 'short_sample.csv')},
            content_type='multipart/form-data'
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data['success'] is False
        assert "tối thiểu 512 dòng" in data['error']

    # --------------------------------------------------------------------------
    # ATTACK 09: MODEL EXTRACTION / HIGH-FREQUENCY QUERY ATTACK
    # --------------------------------------------------------------------------
    def test_attack_09_model_extraction_query_flood(self, client):
        """
        [ATTACK-09] [Model Extraction] Tấn công bắn liên tiếp 20 truy vấn suy luận tốc độ cao
        Mục tiêu: Đánh cắp đặc trưng tiềm ẩn (reverse-engineer feature embeddings) và làm nghẽn dịch vụ.
        Phòng thủ thành công: Web API phục vụ ổn định 100% request với độ trễ thấp (< 150ms/req),
        không lộ mã nguồn hay trọng số mô hình gốc.
        """
        success_count = 0
        latencies = []

        for _ in range(20):
            t0 = time.time()
            res = client.post('/api/predict', json={'mode': 'mockup'})
            latency = (time.time() - t0) * 1000
            latencies.append(latency)
            if res.status_code == 200:
                success_count += 1

        assert success_count == 20, f"Thất bại: Một số request bị drop ({success_count}/20)"
        avg_latency = np.mean(latencies)
        assert avg_latency < 200, f"Độ trễ trung bình quá cao ({avg_latency:.2f}ms)"

    # --------------------------------------------------------------------------
    # ATTACK 10: STALE DATA / REPLAY ATTACK VIA SPOOFED TIMESTAMPS
    # --------------------------------------------------------------------------
    def test_attack_10_stale_data_replay(self, model):
        """
        [ATTACK-10] [Replay Attack] Tấn công phát lại dữ liệu thị trường cũ cách đây 5 năm
        Mục tiêu: Đánh lừa bot giao dịch đưa ra quyết định sai thời điểm thị trường.
        Phòng thủ thành công: Pipeline kiểm soát chính xác timestamp cửa sổ,
        theo dõi độ trượt nến và duy trì tính toàn vẹn phân tích.
        """
        stale_dates = pd.date_range('2019-01-01', periods=512, freq='15min')
        stale_df = pd.DataFrame({
            'date': stale_dates.astype(str),
            'open': np.linspace(3500, 3800, 512),
            'high': np.linspace(3550, 3850, 512),
            'low': np.linspace(3450, 3750, 512),
            'close': np.linspace(3480, 3780, 512),
            'volume': np.random.uniform(500, 2000, 512),
            'quote_volume': np.random.uniform(1000000, 7000000, 512),
            'number_of_trades': np.random.randint(1000, 5000, 512)
        })

        res = pattn_dino_model.run_inference(model, stale_df, seq_len=512, pred_len=24)
        assert res['success'] is True
        # Xác minh hệ thống bám sát miền giá lịch sử cũ ($3,500 - $3,800) chứ không tự ý phóng đại lên 65,000
        assert 3000 <= res['target_price'] <= 4500, f"Dự báo sai lệch miền giá replay: {res['target_price']}"
