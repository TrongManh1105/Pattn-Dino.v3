import os
import sys
import time
import numpy as np
import pandas as pd
import pytest
import torch

# Ensure both root and PAttn_Dino.v3 directories are in python search path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
SUB_DIR = os.path.join(BASE_DIR, 'PAttn_Dino.v3')
if SUB_DIR not in sys.path:
    sys.path.insert(0, SUB_DIR)

import pattn_dino_model  # noqa: E402
import app as app_module  # noqa: E402
from app import app  # noqa: E402


# ==============================================================================
# 10 TEST CASES KIỂM THỬ HỆ THỐNG AI (AI SYSTEM TESTING: AUTOMATION, AI, MOCK)
# Bao phủ toàn diện cả tầng System/Model và tầng API Endpoints
# ==============================================================================

class TestAISystem10Cases:
    """
    TẬP 10 TEST CASE KIỂM THỬ HỆ THỐNG AI (Theo yêu cầu thực hành):
    1. AI Test: Cấu trúc & Công thức Patching N = (L - P) / S + 1
    2. AI Test: Kích thước Tensor In/Out & Kiểm tra không chứa NaN/Inf
    3. AI Test: Cơ chế ReVIN Denormalization giữ scale giá Bitcoin thực tế
    4. AI Test: Phân bố xác suất và độ tin cậy dự báo thị trường
    5. Automation Test: Hợp đồng dữ liệu Metadata API /api/info
    6. Automation Test: Pipeline tự động hóa trích xuất Patch Preview /api/preview
    7. Automation Test: E2E Pipeline dự báo hoàn chỉnh 24 nến /api/predict
    8. Mock Test: Mô phỏng chuỗi giá BTC/USDT độc lập (Synthetic Stream)
    9. Mock Test: Chế độ chạy ngoại tuyến không GPU / HuggingFace Offline Fallback
    10. Mock Test: Xử lý dữ liệu nạp vào bị khuyết thiếu kênh (Auto-Imputation)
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
        # Tạo dữ liệu mock nếu chưa có
        if app_module.default_df is None and 'active' not in app_module.uploaded_data:
            dates = pd.date_range('2024-01-01', periods=600, freq='15min')
            mock_df = pd.DataFrame({
                'date': dates.astype(str),
                'open': np.linspace(60000, 65000, 600),
                'high': np.linspace(60500, 65500, 600),
                'low': np.linspace(59500, 64500, 600),
                'close': np.linspace(60200, 65200, 600),
                'volume': np.random.uniform(100, 500, 600),
                'quote_volume': np.random.uniform(6000000, 30000000, 600),
                'number_of_trades': np.random.randint(1000, 5000, 600)
            })
            app_module.uploaded_data['active'] = mock_df

        with app.test_client() as client:
            yield client

    # --------------------------------------------------------------------------
    # NHÓM 1: AI TESTS (KIỂM THỬ MÔ HÌNH VÀ KIẾN TRÚC HỌC SÂU)
    # --------------------------------------------------------------------------

    def test_tc01_ai_patch_calculation_formula(self, model):
        """[TC-AI-01] [System] Xác minh công thức Patching N = (L - P) / S + 1"""
        L, P, S = 512, 16, 8
        expected_patch_count = int((L - P) / S + 1)
        assert expected_patch_count == 63, f"Công thức sai: mong muốn 63, nhận {expected_patch_count}"
        assert model.patch_num == 63, f"Số patch trong model không khớp: {model.patch_num}"
        assert model.patch_size == 16
        assert model.stride == 8

    def test_tc02_ai_tensor_shape_and_numerical_integrity(self, model):
        """[TC-AI-02] [System] Kiểm tra Tensor In/Out Shape và tính toàn vẹn số học (Không NaN/Inf)"""
        batch_size = 2
        seq_len = 512
        channels = 7
        dummy_tensor = torch.randn(batch_size, seq_len, channels)

        with torch.no_grad():
            preds, latent_feats, (means, stdev) = model(dummy_tensor)

        # Kiểm tra shape
        assert preds.shape == (batch_size, 24, channels), f"Output shape sai: {preds.shape}"
        assert latent_feats.shape == (batch_size * channels, 63, 768), f"Latent shape sai: {latent_feats.shape}"
        # Kiểm tra số học
        assert not torch.isnan(preds).any(), "LỖI: Tensor dự báo chứa giá trị NaN!"
        assert not torch.isinf(preds).any(), "LỖI: Tensor dự báo chứa giá trị Inf!"
        assert not torch.isnan(latent_feats).any(), "LỖI: Latent features chứa NaN!"

    def test_tc03_ai_revin_instance_denormalization(self, model):
        """[TC-AI-03] [System] Kiểm tra lớp ReVIN hồi phục đúng scale giá BTC thực tế"""
        base_btc_price = 68000.0
        # Giả lập biến động giá xung quanh $68,000 USD
        input_data = base_btc_price + torch.randn(1, 512, 7) * 450.0

        with torch.no_grad():
            preds, _, (means, stdev) = model(input_data)

        # Cột close nằm ở chỉ số 3
        pred_close_mean = preds[0, :, 3].mean().item()
        assert 55000.0 <= pred_close_mean <= 85000.0, (
            f"Giá trị dự báo {pred_close_mean} bị trôi khỏi miền thực tế của BTC (~68,000)"
        )

    def test_tc04_ai_confidence_and_probability_distribution(self, model):
        """[TC-AI-04] [System] Kiểm tra hàm suy luận run_inference và tính hợp lệ của phân bố xác suất"""
        dates = pd.date_range('2024-01-01', periods=512, freq='15min')
        btc_sim = pd.DataFrame({
            'date': dates.astype(str),
            'open': np.linspace(62000, 64000, 512),
            'high': np.linspace(62200, 64200, 512),
            'low': np.linspace(61800, 63800, 512),
            'close': np.linspace(62100, 64100, 512),
            'volume': np.random.uniform(50, 200, 512),
            'quote_volume': np.random.uniform(3000000, 10000000, 512),
            'number_of_trades': np.random.randint(500, 2000, 512)
        })

        result = pattn_dino_model.run_inference(model, btc_sim, seq_len=512, pred_len=24)
        probs = result['probabilities']
        prob_sum = round(probs['bullish'] + probs['sideway'] + probs['bearish'], 1)

        assert abs(prob_sum - 100.0) < 0.2, f"Tổng xác suất không bằng 100%: {prob_sum}"
        assert 0 <= result['confidence'] <= 100, f"Độ tin cậy ngoài khoảng [0, 100]: {result['confidence']}"
        assert result['action_type'] in ['bullish', 'bearish', 'sideway']
        assert len(result['forecast_series']) == 24

    # --------------------------------------------------------------------------
    # NHÓM 2: AUTOMATION TESTS (KIỂM THỬ TỰ ĐỘNG HÓA API & PIPELINE)
    # --------------------------------------------------------------------------

    def test_tc05_automation_api_info_contract(self, client):
        """[TC-AUTO-01] [API] Tự động kiểm tra API contract endpoint /api/info"""
        response = client.get('/api/info')
        assert response.status_code == 200
        data = response.get_json()
        assert data is not None
        assert data['seq_len'] == 512
        assert data['pred_horizon'] == 24
        assert data['patch_num'] == 63
        assert data['d_model'] == 768
        assert 'features' in data and len(data['features']) == 7

    def test_tc06_automation_api_preview_patches(self, client):
        """[TC-AUTO-02] [API] Tự động kiểm tra endpoint xem trước chuỗi nến & 63 Patches"""
        t0 = time.time()
        response = client.get('/api/preview?mode=mockup')
        latency_ms = (time.time() - t0) * 1000

        assert response.status_code == 200
        data = response.get_json()
        assert data['success'] is True
        assert data['patches_summary']['count'] == 63
        assert 'time_series' in data
        assert latency_ms < 1000, f"Độ trễ preview quá cao: {latency_ms:.2f}ms"

    def test_tc07_automation_api_predict_pipeline(self, client):
        """[TC-AUTO-03] [API & System] Tự động hóa gọi E2E Pipeline dự báo /api/predict"""
        t0 = time.time()
        response = client.post('/api/predict', json={'mode': 'mockup'})
        latency_ms = (time.time() - t0) * 1000

        assert response.status_code == 200
        data = response.get_json()
        assert data['success'] is True
        assert 'forecast_series' in data
        assert len(data['forecast_series']) == 24
        assert 'target_price' in data
        assert 'stop_loss' in data
        assert latency_ms < 800, f"Độ trễ API predict quá cao: {latency_ms:.2f}ms"

    # --------------------------------------------------------------------------
    # NHÓM 3: MOCK TESTS (KIỂM THỬ MÔ PHỎNG & CÔ LẬP PHỤ THUỘC)
    # --------------------------------------------------------------------------

    def test_tc08_mock_synthetic_btc_market_stream(self, model):
        """[TC-MOCK-01] [System] Giả lập luồng nến BTC/USDT bằng hàm hình sin (Không phụ thuộc CSV)"""
        # Tạo chuỗi sóng dao động nến giả lập
        t = np.linspace(0, 4 * np.pi, 512)
        base_sine = 65000 + 1500 * np.sin(t) + np.random.normal(0, 100, 512)

        synthetic_data = pd.DataFrame({
            'open': base_sine - 20,
            'high': base_sine + 100,
            'low': base_sine - 100,
            'close': base_sine,
            'volume': np.random.uniform(50, 300, 512),
            'quote_volume': np.random.uniform(1000000, 5000000, 512),
            'number_of_trades': np.random.randint(500, 2000, 512)
        })

        res = pattn_dino_model.run_inference(model, synthetic_data, seq_len=512, pred_len=24)
        assert res['success'] is True
        assert len(res['forecast_series']) == 24
        assert res['target_price'] > 0

    def test_tc09_mock_offline_cpu_execution_fallback(self):
        """[TC-MOCK-02] [System] Giả lập môi trường offline không tải HF, kiểm tra Native ViT trên CPU"""
        # Khởi tạo mô hình ở chế độ offline cô lập hoàn toàn
        offline_model = pattn_dino_model.PAttnDino(
            seq_len=512,
            pred_len=24,
            patch_size=16,
            stride=8,
            d_model=768,
            num_heads=12,
            load_hf_pretrained=False
        )
        assert "Native ViT" in offline_model.dino_backbone.backend_type

        # Test inference trên CPU
        x = torch.randn(1, 512, 7)
        pred, feats, _ = offline_model(x)
        assert pred.device.type == 'cpu'
        assert pred.shape == (1, 24, 7)

    def test_tc10_mock_missing_features_graceful_handling(self, model):
        """[TC-MOCK-03] [API & System] Giả lập nạp CSV khuyết thiếu 6 cột, tự động bù đắp an toàn"""
        # Dữ liệu chỉ có duy nhất cột 'close'
        sparse_df = pd.DataFrame({
            'close': np.linspace(60000, 65000, 512)
        })

        # Pipeline tự động gán các cột còn lại mà không throw exception
        res = pattn_dino_model.run_inference(model, sparse_df, seq_len=512, pred_len=24)
        assert res['success'] is True
        assert len(res['forecast_series']) == 24
        assert res['current_price'] == 65000.0
