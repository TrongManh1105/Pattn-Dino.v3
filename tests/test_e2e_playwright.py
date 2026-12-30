import os
import re
import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
Page = playwright_sync.Page
expect = playwright_sync.expect

BASE_URL = os.environ.get("PATTN_URL", "http://3.104.63.231:8000").rstrip("/")
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CSV_CANDIDATES = [
    os.path.join(ROOT_DIR, "BTCUSDT_15m_private.csv"),
    os.path.join(os.path.dirname(ROOT_DIR), "BTCUSDT_15m_private.csv"),
    os.path.join(ROOT_DIR, "BTCUSDT_1m_5M_rows.csv"),
    os.path.join(os.path.dirname(ROOT_DIR), "BTCUSDT_1m_5M_rows.csv"),
]
CSV_PATH = next((p for p in _CSV_CANDIDATES if os.path.exists(p)), _CSV_CANDIDATES[0])
SCREENSHOT_DIR = os.path.join(ROOT_DIR, "tests", "e2e_screenshots")
os.makedirs(SCREENSHOT_DIR, exist_ok=True)


def attach_error_listeners(page: Page):
    """Captures console errors, uncaught JS exceptions, and HTTP >= 400 responses."""
    errors = {"console": [], "pageerror": [], "http_errors": []}
    page.on("console", lambda msg: errors["console"].append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda exc: errors["pageerror"].append(str(exc)))
    page.on(
        "response",
        lambda resp: errors["http_errors"].append(f"{resp.status} {resp.url}")
        if resp.status >= 400
        else None,
    )
    return errors


def trigger_forecast_and_capture(page: Page, timeout_ms: int = 30000):
    """Clicks Run Forecast and returns the real POST /predict HTTP response + JSON body."""
    with page.expect_response(
        lambda r: r.url.endswith("/predict") and r.request.method == "POST",
        timeout=timeout_ms,
    ) as resp_info:
        page.locator("button.btn-primary").first.click()
    resp = resp_info.value
    assert resp.status == 200, f"POST /predict returned HTTP {resp.status}: {resp.text()[:300]}"
    data = resp.json()
    return resp, data


def test_e2e_01_initial_load_dom_health_and_duplicates(page: Page):
    """Check HTTP 200 load, 4 tabs present, 0 JS errors, and audit duplicate HTML/IDs."""
    errors = attach_error_listeners(page)
    resp = page.goto(BASE_URL, wait_until="networkidle", timeout=30000)
    assert resp is not None and resp.status == 200, f"Home page failed: {resp.status if resp else None}"
    assert "PAttn Studio" in page.title(), f"Unexpected title: {page.title()}"

    # Check raw HTML for duplicated <!DOCTYPE html> bug
    raw_html = resp.text()
    doctype_count = len(re.findall(r"<!DOCTYPE\s+html>", raw_html, re.IGNORECASE))

    # Check duplicate DOM IDs
    dup_ids = page.evaluate("""() => {
        const counts = {};
        document.querySelectorAll('[id]').forEach(el => {
            counts[el.id] = (counts[el.id] || 0) + 1;
        });
        return Object.entries(counts).filter(([_, c]) => c > 1);
    }""")

    # Verify all 4 core tabs are visible
    tabs = page.locator(".tab-btn")
    assert tabs.count() >= 4, f"Expected at least 4 tabs, found {tabs.count()}"
    for label in ["Forecast Visualizer", "Time & Patch Domain", "Step-by-Step Table", "Multi-Horizons"]:
        expect(page.locator(".tab-btn", has_text=label).first).to_be_visible()

    assert not errors["pageerror"], f"Uncaught JS page errors: {errors['pageerror']}"
    assert not errors["console"], f"Console errors on load: {errors['console']}"
    assert not errors["http_errors"], f"HTTP errors on load: {errors['http_errors']}"

    # Strict pre-demo audit assertions for structural HTML hygiene
    assert doctype_count == 1, (
        f"[AUDIT BUG] Phát hiện {doctype_count} thẻ <!DOCTYPE html> bị lặp trong HTML trả về từ server!"
    )
    assert not dup_ids, f"[AUDIT BUG] Phát hiện {len(dup_ids)} DOM ID bị trùng lặp: {dup_ids[:10]}"


def test_e2e_02_run_forecast_tab1_real_api_metrics_and_signal(page: Page):
    """Verify real POST /predict payload, Sidebar metrics accuracy (including MSE vs MAE bug), and Signal card."""
    errors = attach_error_listeners(page)
    page.goto(BASE_URL, wait_until="networkidle", timeout=30000)

    _, data = trigger_forecast_and_capture(page)
    page.wait_for_timeout(400)

    # Validate essential JSON fields from real backend
    required_keys = [
        "history", "ground_truth", "prediction", "patchtst_prediction",
        "ci_upper", "ci_lower", "mae", "rmse", "mape", "signal", "forecast_steps", "target_price"
    ]
    missing = [k for k in required_keys if k not in data]
    assert not missing, f"POST /predict JSON missing keys: {missing}"

    # Verify Sidebar metrics match JSON and contain valid numbers (no NaN/undefined)
    mae_txt = page.locator("#maeVal").first.inner_text().strip()
    rmse_txt = page.locator("#rmseVal").first.inner_text().strip()
    mape_txt = page.locator("#mapeVal").first.inner_text().strip()
    mse_txt = page.locator("#mseValSidebar").first.inner_text().strip()

    for name, val in [("MAE", mae_txt), ("RMSE", rmse_txt), ("MAPE", mape_txt), ("MSE", mse_txt)]:
        assert val and "--" not in val and "NaN" not in val and "undefined" not in val, (
            f"Sidebar metric {name} invalid: '{val}'"
        )

    # Verify probabilities sum to exactly 100%
    bull = int(re.sub(r"[^0-9]", "", page.locator("#bullVal").first.inner_text()))
    side = int(re.sub(r"[^0-9]", "", page.locator("#sideVal").first.inner_text()))
    bear = int(re.sub(r"[^0-9]", "", page.locator("#bearVal").first.inner_text()))
    assert bull + side + bear == 100, f"Probabilities must sum to 100%, got {bull}+{side}+{bear}={bull+side+bear}"

    # Verify Target Price rendered
    tp_txt = page.locator("#targetPriceHeader").first.inner_text()
    assert "$" in tp_txt and "--" not in tp_txt, f"Target price not populated: {tp_txt}"

    # Verify Chart.js forecastChart actually rendered with real dimensions
    box = page.locator("#forecastChart").first.bounding_box()
    assert box and box["width"] > 300 and box["height"] > 150, f"Forecast chart box invalid: {box}"

    page.screenshot(path=os.path.join(SCREENSHOT_DIR, "e2e_tab1_forecast.png"))

    assert not errors["pageerror"], f"JS pageerror: {errors['pageerror']}"
    assert not errors["console"], f"Console errors: {errors['console']}"

    # Audit check: detect if MSE Score box wrongly displays MAE (known BUG-02)
    mae_num = float(mae_txt)
    mse_num = float(mse_txt)
    rmse_num = float(rmse_txt)
    assert abs(mse_num - mae_num) > 1e-4 or abs(rmse_num ** 2 - mae_num) < 1e-2, (
        f"[AUDIT BUG-02] Ô 'MSE Score' đang hiển thị nhầm giá trị MAE ({mse_num} == MAE {mae_num}, "
        f"trong khi RMSE^2 = {rmse_num**2:.2f})!"
    )


def test_e2e_03_toggle_ci_and_patchtst_client_side(page: Page):
    """Toggling 95% CI and PatchTST checkboxes must update Chart.js datasets without extra API calls."""
    errors = attach_error_listeners(page)
    page.goto(BASE_URL, wait_until="networkidle", timeout=30000)
    trigger_forecast_and_capture(page)
    page.wait_for_timeout(300)

    extra_predicts = []
    page.on("request", lambda req: extra_predicts.append(req.url) if req.url.endswith("/predict") else None)

    ci_cb = page.locator("#toggleCiBand").first
    pt_cb = page.locator("#togglePatchTST").first

    # Uncheck both
    ci_cb.uncheck()
    pt_cb.uncheck()
    hidden_state = page.evaluate(
        "() => [myChart.data.datasets[2].hidden, myChart.data.datasets[3].hidden, myChart.data.datasets[4].hidden]"
    )
    assert hidden_state == [True, True, True], f"Datasets did not hide on uncheck: {hidden_state}"

    # Re-check both
    ci_cb.check()
    pt_cb.check()
    visible_state = page.evaluate(
        "() => [myChart.data.datasets[2].hidden, myChart.data.datasets[3].hidden, myChart.data.datasets[4].hidden]"
    )
    assert visible_state == [False, False, False], f"Datasets did not reappear on check: {visible_state}"

    assert not extra_predicts, f"Checkboxes should NOT re-call /predict, got: {extra_predicts}"
    assert not errors["pageerror"] and not errors["console"], f"Errors during toggles: {errors}"


def test_e2e_04_tab2_time_and_patch_domain_charts(page: Page):
    """Verify Tab 2 renders both Time Domain and Patch Domain charts with non-empty data."""
    errors = attach_error_listeners(page)
    page.goto(BASE_URL, wait_until="networkidle", timeout=30000)
    trigger_forecast_and_capture(page)

    page.locator(".tab-btn", has_text="Time & Patch Domain").first.click()
    page.wait_for_timeout(350)

    time_box = page.locator("#timeDomainChart").first.bounding_box()
    patch_box = page.locator("#patchDomainChart").first.bounding_box()
    assert time_box and time_box["width"] > 300 and time_box["height"] > 100, f"Time chart invalid: {time_box}"
    assert patch_box and patch_box["width"] > 300 and patch_box["height"] > 100, f"Patch chart invalid: {patch_box}"

    counts = page.evaluate("""() => ({
        time_points: timeChart ? timeChart.data.datasets[0].data.length : 0,
        patch_series: patchChart ? patchChart.data.datasets.length : 0
    })""")
    assert counts["time_points"] >= 96, f"Time domain chart missing points: {counts}"
    assert counts["patch_series"] >= 1, f"Patch domain chart missing patch lines: {counts}"

    page.screenshot(path=os.path.join(SCREENSHOT_DIR, "e2e_tab2_domain.png"))
    assert not errors["pageerror"] and not errors["console"], f"Errors on Tab 2: {errors}"


def test_e2e_05_horizon_192_tab3_rows_and_tab4_sync(page: Page):
    """Changing Horizon to 192 & Lookback to 336 must populate 192 rows in Tab 3 and highlight 192 in Tab 4."""
    errors = attach_error_listeners(page)
    page.goto(BASE_URL, wait_until="networkidle", timeout=30000)

    page.locator("#inputLen").first.select_option("336")
    page.locator("#horizonLen").first.select_option("192")
    _, data = trigger_forecast_and_capture(page)
    assert len(data["forecast_steps"]) == 192, f"Expected 192 forecast_steps from API, got {len(data['forecast_steps'])}"

    # Verify Tab 3 row count and badge rendering
    page.locator(".tab-btn", has_text="Step-by-Step Table").first.click()
    page.wait_for_timeout(250)
    rows = page.locator("#valuesBody tr")
    assert rows.count() == 192, f"Expected 192 rows in Tab 3, found {rows.count()}"
    first_row_txt = rows.first.inner_text()
    assert "#1" in first_row_txt and "$" in first_row_txt and "%" in first_row_txt, f"Malformed Tab 3 row: {first_row_txt}"
    page.screenshot(path=os.path.join(SCREENSHOT_DIR, "e2e_tab3_table.png"))

    # Verify Tab 4 highlights row_m192 and populates all 4 horizons
    page.locator(".tab-btn", has_text="Multi-Horizons").first.click()
    page.wait_for_timeout(250)
    assert page.locator("#badge_m192").first.inner_text().strip() == "Đang chọn", "Tab 4 did not highlight H=192"
    assert page.locator("#badge_m96").first.inner_text().strip() == "", "Tab 4 left stale badge on H=96"
    for h in ["96", "192", "336", "720"]:
        mae_cell = page.locator(f"#m{h}_mae").first.inner_text()
        mape_cell = page.locator(f"#m{h}_mape").first.inner_text()
        assert "USDT" in mae_cell and "--" not in mae_cell, f"Tab 4 m{h}_mae invalid: {mae_cell}"
        assert "%" in mape_cell and "--" not in mape_cell, f"Tab 4 m{h}_mape invalid: {mape_cell}"
    page.screenshot(path=os.path.join(SCREENSHOT_DIR, "e2e_tab4_horizons.png"))

    assert not errors["pageerror"] and not errors["console"], f"Errors on Tab 3/4: {errors}"


def test_e2e_06_variable_and_stride_switching(page: Page):
    """Switching Target Variable to 'volume' and Stride to '4' must run cleanly without NaN or errors."""
    errors = attach_error_listeners(page)
    page.goto(BASE_URL, wait_until="networkidle", timeout=30000)

    page.locator("#varSelect").first.select_option("volume")
    page.locator("#strideVal").first.select_option("4")
    _, data = trigger_forecast_and_capture(page)

    assert data["mae"] >= 0 and data["rmse"] >= 0, f"Negative metrics on volume: {data['mae']}, {data['rmse']}"
    assert len(data["prediction"]) == 96, f"Expected 96 predictions, got {len(data['prediction'])}"
    assert not errors["pageerror"] and not errors["console"], f"Errors switching variable/stride: {errors}"


def test_e2e_07_real_csv_upload_and_parse_columns(page: Page):
    """Uploading real BTCUSDT_15m_private.csv must call POST /parse_columns and run /predict cleanly."""
    assert os.path.exists(CSV_PATH), f"Test CSV not found at {CSV_PATH}"
    errors = attach_error_listeners(page)
    page.goto(BASE_URL, wait_until="networkidle", timeout=30000)

    with page.expect_response(
        lambda r: r.url.endswith("/parse_columns") and r.request.method == "POST",
        timeout=30000,
    ) as parse_info:
        page.locator("#fileInput").first.set_input_files(CSV_PATH)
    parse_resp = parse_info.value
    assert parse_resp.status == 200, f"POST /parse_columns failed with HTTP {parse_resp.status}"
    parse_json = parse_resp.json()
    assert "columns" in parse_json and len(parse_json["columns"]) >= 5, f"Unexpected columns: {parse_json}"

    # Ensure dropdown received parsed columns
    options = page.locator("#varSelect option").all_inner_texts()
    assert "close" in [o.lower() for o in options], f"'close' missing in #varSelect options: {options}"

    # Run forecast on uploaded CSV
    _, data = trigger_forecast_and_capture(page, timeout_ms=45000)
    assert len(data["prediction"]) == 96
    assert not errors["pageerror"] and not errors["console"], f"Errors during CSV upload workflow: {errors}"


def test_e2e_08_api_info_and_edge_parameter_resilience(page: Page):
    """Check /api/info health endpoint and verify invalid parameters don't crash the live server."""
    api = page.context.request

    # Check if /api/info is exposed on live server
    info_resp = api.get(f"{BASE_URL}/api/info", timeout=15000)
    info_status = info_resp.status

    # Send malformed horizon to /predict and ensure server does NOT return 500 or hang
    bad_resp = api.post(
        f"{BASE_URL}/predict",
        multipart={"input_len": "192", "horizon": "96; DROP TABLE users;", "stride": "8", "variable": "close"},
        timeout=15000,
    )
    bad_status = bad_resp.status

    # Verify home page still responds 200 after malformed request
    after_resp = api.get(BASE_URL, timeout=15000)
    assert after_resp.status == 200, f"Server became unhealthy after malformed payload: HTTP {after_resp.status}"

    # Strict audit check on live server API endpoints & hardening
    issues = []
    if info_status != 200:
        issues.append(f"GET /api/info trả HTTP {info_status} (không phải 200 OK)")
    if bad_status == 500:
        issues.append("POST /predict với horizon SQLi trả HTTP 500 (Internal Server Error) thay vì HTTP 400")
    assert not issues, "[AUDIT BACKEND] " + " | ".join(issues)


def test_e2e_09_backbone_switching_produces_distinct_results(page: Page):
    """Switching across all 3 Backbones must send 'backbone' and produce distinct MAE/predictions."""
    errors = attach_error_listeners(page)
    page.goto(BASE_URL, wait_until="networkidle", timeout=30000)

    results = {}
    for bb in ["dino_v3", "standard_pattn", "patchtst_encoder"]:
        page.locator("#backboneSelect").first.select_option(bb)
        _, data = trigger_forecast_and_capture(page)
        results[bb] = data

    assert results["dino_v3"].get("backbone") == "dino_v3"
    assert results["standard_pattn"].get("backbone") == "standard_pattn"
    assert results["patchtst_encoder"].get("backbone") == "patchtst_encoder"
    assert results["dino_v3"]["prediction"] != results["patchtst_encoder"]["prediction"], (
        "DINO-v3 and PatchTST returned identical predictions!"
    )
    assert results["dino_v3"]["mae"] < results["patchtst_encoder"]["mae"], (
        f"Expected DINO-v3 MAE ({results['dino_v3']['mae']}) < PatchTST MAE ({results['patchtst_encoder']['mae']})"
    )
    assert not errors["pageerror"] and not errors["console"], f"Errors switching backbones: {errors}"
