#两号end_time2出现bug的问题（改为time-1h)
# 额外位置的增加
#refresh出现bug的补丁
#预约完成打印北京时间
from runtime_config import BASE_DIR, initialize_script

CONFIG = initialize_script(1, __name__ == "__main__")

import base64
from io import BytesIO
from PIL import Image
import ddddocr
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.common.exceptions import NoSuchElementException
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.chrome.options import Options as ChromeOptions
from seat_browser import (
    LOGIN_URL, click_element, click_seat, read_seat_numbers,
    report_login_page, wait_login_fields,
)
import sys
import os
import time
from datetime import datetime, timedelta, timezone

# ================= 依赖 =================
import numpy as np

# ========================================
'''your_account1,your_password1,start_time1,end_time1,
your_account2,your_password2,start_time2,end_time2,your_preferroom,your_prefersit,'''
# 账号密码字典


print("欢迎使用Howie_Sui,本项目专注带动行业内卷，个人微信：870636819，QQ：870636819，承接C语言、C++、python、爬虫、Java、小程序、官网建设、SEO优化等等。")
ocr = ddddocr.DdddOcr(det=False, use_gpu=False, show_ad=False)
# ================= 全局初始化自定义 PaddleOCR 模型 =================
# 模型现在直接放在 GitHub 仓库里，不再需要下载链接
_MODEL_DIR = str(BASE_DIR / "ocr_model")

# ================= 全局：直接用 Paddle 原生 API 加载推理模型 =================
def _load_config(cfg_path):
    import yaml as _yaml

    with open(cfg_path, 'r', encoding='utf-8') as f:
        return _yaml.safe_load(f)


def _build_rec_model_native(model_dir):
    """
    使用 Paddle 工业级 Inference 引擎加载模型，
    彻底绕过 jit.load 的环境兼容性 Bug。
    """
    import paddle.inference as paddle_infer
    abs_model_dir = os.path.abspath(model_dir)

    # 明确指定 model 和 params 文件的绝对路径
    model_file = os.path.join(abs_model_dir, "inference.pdmodel")
    params_file = os.path.join(abs_model_dir, "inference.pdiparams")

    # 初始化推理配置
    config = paddle_infer.Config(model_file, params_file)
    config.disable_gpu()  # GitHub Actions 只有 CPU
    config.enable_mkldnn()  # 开启 CPU 硬件加速
    config.switch_ir_optim()  # 开启计算图优化
    config.disable_glog_info()
    # 创建终极预测器
    predictor = paddle_infer.create_predictor(config)

    # 读取字符表
    dict_path = os.path.join(abs_model_dir, "ppocr_keys_v1.txt")
    with open(dict_path, 'r', encoding='utf-8') as f:
        char_list = [line.strip() for line in f if line.strip()]

    # CTCLabelDecode 字符表：blank + 字符 + space
    char_dict = ['blank'] + char_list + [' ']
    return predictor, char_dict


def _preprocess_crop(pil_img, target_h=48, target_w=320):
    """和训练时一致：保持宽高比缩放 + 右侧补0"""
    import numpy as np
    img = pil_img.convert('RGB')
    orig_w, orig_h = img.size
    scale = target_h / orig_h
    new_w = min(int(orig_w * scale), target_w)
    img = img.resize((new_w, target_h), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    arr = (arr - 0.5) / 0.5
    canvas = np.zeros((3, target_h, target_w), dtype=np.float32)
    canvas[:, :, :new_w] = arr
    return paddle.to_tensor(canvas[np.newaxis, :])


print("正在初始化环境...")
import os

abs_model_dir = os.path.abspath(_MODEL_DIR)
print(f"🔍 [侦探模式] 当前寻找的绝对路径: {abs_model_dir}")
print(f"🔍 [侦探模式] 该目录是否存在? {os.path.exists(abs_model_dir)}")

if os.path.exists(abs_model_dir):
    print("🔍 [侦探模式] 目录下到底有什么:")
    for f in os.listdir(abs_model_dir):
        fpath = os.path.join(abs_model_dir, f)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"    - {f} (大小: {size_kb:.2f} KB)")
else:
    print("❌ [破案了] GitHub Actions 的运行环境中根本没有 ocr_model 这个文件夹！")

_rec_model, _char_dict = None, []
try:
    # 导入也可能失败，放在降级处理内才能使用备用识别器。
    import paddle

    _rec_model, _char_dict = _build_rec_model_native(_MODEL_DIR)
    print(f"✓ 自定义模型加载成功！字符表大小：{len(_char_dict)}")
    CUSTOM_MODEL_LOADED = True
except Exception as e:
    print(f"✗ 自定义模型加载失败: {e}。将降级全部使用 ddddocr。")
    print(f"当前 Python：{sys.executable}；如需自定义模型，请使用项目 .venv-run 中的 Python。")
    CUSTOM_MODEL_LOADED = False


# ============================================================================
# ====================================================================

# 全天可约性检查，通用版

def idtf_imf(account, password, options):
    """等待登录页加载，页面异常和表单重试共用五次机会。"""
    max_attempts = 5
    attempt = 0
    wait_until_625()
    while attempt < max_attempts:
        driver = None
        attempt += 1
        try:
            print(f"尝试登录 (第{attempt}/{max_attempts}次)...", flush=True)
            driver = webdriver.Chrome(options=options)
            driver.set_page_load_timeout(30)
            try:
                driver.get(LOGIN_URL)
                username_input, password_input = wait_login_fields(driver)
            except Exception:
                report_login_page(driver, attempt)
                raise

            print("登录表单已就绪")
            driver.implicitly_wait(10)
            first_submit = True
            while True:
                if not first_submit:
                    if attempt >= max_attempts:
                        raise RuntimeError("登录表单重试次数已用尽")
                    attempt += 1
                    print(f"重试登录表单 (第{attempt}/{max_attempts}次)...", flush=True)
                    driver.implicitly_wait(0)
                    username_input, password_input = wait_login_fields(driver)
                    driver.implicitly_wait(10)
                first_submit = False
                if username_input.get_attribute("value") != account:
                    username_input.clear()
                    username_input.send_keys(account)

                # 检查密码框是否已填写
                if password_input.get_attribute("value") != password:
                    password_input.clear()
                    password_input.send_keys(password)

                # 定位验证码图片
                img_element = driver.find_element(By.CSS_SELECTOR, '.captcha-wrap img')
                img_src = img_element.get_attribute("src")

                # 提取 base64 内容
                if img_src.startswith("data:image"):
                    base64_data = img_src.split(",")[1]

                    # 解码并读取为图像
                    img_bytes = base64.b64decode(base64_data)
                    image = Image.open(BytesIO(img_bytes))

                    # OCR 识别验证码
                    code = ocr.classification(image)
                    print(f"账号 {account} 识别到的验证码:", code)

                    if len(code) != 4:
                        img_element.click()  # 点击刷新验证码
                        continue

                    # 自动填写验证码
                    captcha_input = driver.find_element(By.CSS_SELECTOR, 'input[placeholder="请输入验证码"]')
                    captcha_input.clear()
                    captcha_input.send_keys(code)

                    # 提交表单
                    driver.find_element(By.XPATH, "//button[contains(@class, 'login-btn')]").click()
                    time.sleep(2)

                    try:
                        # 检查是否登录成功（判断 header-username 是否出现）
                        driver.find_element(By.CLASS_NAME, "header-username")
                        print(f"账号 {account} 登录成功！")
                        return driver  # 成功后返回driver
                    except NoSuchElementException:
                        print("验证码错误或未登录成功，重试...")
                        time.sleep(1)
                        continue
                else:
                    print("未找到有效的 base64 图片。")
                    time.sleep(1)

        except Exception as exc:
            print(f"登录失败（第 {attempt} 次）：{type(exc).__name__} {exc}", flush=True)
            if driver is not None:
                try:
                    driver.quit()
                except Exception as close_error:
                    print(f"关闭浏览器失败：{close_error}")
            if attempt >= max_attempts:
                raise RuntimeError(f"尝试 {attempt} 次后仍未登录，已停止") from exc
            time.sleep(3)


def solve_click_captcha(driver):
    hint_img_elem = driver.find_element(By.CSS_SELECTOR, "img.captcha-text")
    bg_img_elem = driver.find_element(By.CSS_SELECTOR, ".captcha-modal-content img")

    # ---- 提示图：用 ddddocr 识别目标汉字（单字/多字均用此方式） ----
    hint_bytes = base64.b64decode(hint_img_elem.get_attribute("src").split(",")[1])
    ocr_cls = ddddocr.DdddOcr(det=False, use_gpu=False, show_ad=False)
    raw = ocr_cls.classification(hint_bytes)
    chars_to_click = [c for c in raw if '\u4e00' <= c <= '\u9fff']
    print(f"OCR原始: '{raw}' → 目标字: {chars_to_click} (共{len(chars_to_click)}个)")

    # ---- 背景图：用 ddddocr det 定位所有字框 ----
    bg_bytes = base64.b64decode(bg_img_elem.get_attribute("src").split(",")[1])
    det = ddddocr.DdddOcr(det=True, show_ad=False)
    bboxes = det.detection(bg_bytes)
    bg_image = Image.open(BytesIO(bg_bytes)).convert("RGB")

    click_coords = []
    used_bboxes = set()

    # 多字验证码（艺术字）：用训练模型的 softmax 概率匹配，准确率远高于字符串匹配
    use_custom_model = CUSTOM_MODEL_LOADED and len(chars_to_click) > 1
    if use_custom_model:
        print("检测到多字验证码，启用自定义模型 softmax 概率匹配...")

        # 对每个候选框跑模型，保存完整概率矩阵
        crop_features = []
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            cropped = bg_image.crop((max(0, x1 - 4), max(0, y1 - 4), x2 + 4, y2 + 4))
            tensor = _preprocess_crop(cropped)
            input_data = tensor.numpy()  # Inference 引擎需要 numpy 格式

            # 喂入数据
            input_names = _rec_model.get_input_names()
            input_handle = _rec_model.get_input_handle(input_names[0])
            input_handle.copy_from_cpu(input_data)

            # 执行推理
            _rec_model.run()

            # 获取结果
            output_names = _rec_model.get_output_names()
            output_handle = _rec_model.get_output_handle(output_names[0])
            preds_ndarray = output_handle.copy_to_cpu()

            # 计算 softmax 概率
            # preds_ndarray 可能是 [B,T,C] 或 [T,C]，统一压成 [T,C] 再 softmax
            if preds_ndarray.ndim == 3:
                logits = preds_ndarray[0]  # [T, C]
            else:
                logits = preds_ndarray  # [T, C]
            import scipy.special
            prob_matrix = scipy.special.softmax(logits, axis=1)  # axis=1 对应字符维度C
            crop_features.append({"idx": i, "bbox": bbox, "prob_matrix": prob_matrix})

        # 按目标字顺序，逐个找概率最高的候选框（每框只用一次）
        for char in chars_to_click:
            try:
                dict_idx = _char_dict.index(char)
            except ValueError:
                print(f"✗ '{char}' 不在字符表中，跳过")
                continue

            best_score, best_idx, best_bbox = -1.0, -1, None
            for feat in crop_features:
                if feat["idx"] in used_bboxes:
                    continue
                # 取该字在所有时间步上的最大概率作为得分
                score = float(np.max(feat["prob_matrix"][:, dict_idx]))
                if score > best_score:
                    best_score, best_idx, best_bbox = score, feat["idx"], feat["bbox"]

            if best_idx != -1:
                used_bboxes.add(best_idx)
                x1, y1, x2, y2 = best_bbox
                coord = ((x1 + x2) // 2, (y1 + y2) // 2)
                click_coords.append(coord)
                print(f"✓ '{char}' → 坐标 {coord}  得分: {best_score:.4f}")
            else:
                print(f"✗ 未找到 '{char}'")

    else:
        # 单字验证码或模型未加载：沿用 ddddocr 字符串匹配
        print("单字验证码或模型未加载，使用 ddddocr 识别背景字...")
        candidate_preds = []
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            cropped = bg_image.crop((max(0, x1 - 4), max(0, y1 - 4), x2 + 4, y2 + 4))
            recognized = ocr_cls.classification(cropped).strip()
            candidate_preds.append((i, bbox, recognized))
            print(f"  候选框{i}: bbox={bbox}, 识别='{recognized}'")

        for char in chars_to_click:
            best_match = None
            for i, bbox, recognized in candidate_preds:
                if i in used_bboxes:
                    continue
                if char in recognized:
                    best_match = (i, bbox)
                    break
            if best_match:
                i, (x1, y1, x2, y2) = best_match
                used_bboxes.add(i)
                coord = ((x1 + x2) // 2, (y1 + y2) // 2)
                click_coords.append(coord)
                print(f"✓ '{char}' 在坐标 {coord}")
            else:
                print(f"✗ 未找到 '{char}'")

    return click_coords, bg_img_elem, chars_to_click


def handle_captcha_modal(driver):
    from selenium.webdriver.common.action_chains import ActionChains

    for attempt in range(8):
        if attempt > 0:
            try:
                busy_msg = driver.find_element(By.XPATH, "//*[contains(text(), '系统繁忙')]")
                wait_seconds = 2 + attempt * 1.5  # 递增退避
                print(f"检测到系统繁忙，等待{wait_seconds:.1f}秒后重试")
                time.sleep(wait_seconds)
            except NoSuchElementException:
                time.sleep(1.2)  # 正常情况也稍微多等一点
            driver.find_element(By.CSS_SELECTOR, "img.refresh").click()
            time.sleep(1.0)

        print(f"验证码第{attempt + 1}次尝试")
        click_coords, bg_elem, chars = solve_click_captcha(driver)

        if len(click_coords) < len(chars):
            print(f"未找到目标字，刷新重试")
            continue

        # 坐标缩放（原图尺寸 vs 渲染尺寸）
        bg_src = bg_elem.get_attribute("src")
        bg_bytes = base64.b64decode(bg_src.split(",")[1])
        orig_w, orig_h = Image.open(BytesIO(bg_bytes)).size
        render_w = bg_elem.size['width']
        render_h = bg_elem.size['height']
        scale_x = render_w / orig_w
        scale_y = render_h / orig_h

        actions = ActionChains(driver)
        for cx, cy in click_coords:
            offset_x = cx * scale_x - render_w / 2
            offset_y = cy * scale_y - render_h / 2
            actions.move_to_element_with_offset(bg_elem, offset_x, offset_y)
            actions.click()
            actions.pause(0.4)
        actions.perform()
        driver.save_screenshot(f"screenshots/captcha_click_{attempt}.png")
        time.sleep(0.5)

        try:
            confirm_btn = WebDriverWait(driver, 8).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, "button.confirm-btn:not([disabled])"))
            )
        except TimeoutException:
            print(f"第{attempt + 1}次：确认按钮未变为可点击，可能系统繁忙，继续重试")
            continue
        if attempt == 0:
            wait_until_630()
        driver.execute_script("arguments[0].click();", confirm_btn)
        print("已点击确定")
        time.sleep(1.0)

        # 检测点击确认后是否弹出"验证码错误"提示
        try:
            err_elem = WebDriverWait(driver, 3).until(
                EC.presence_of_element_located(
                    (By.XPATH, "//*[contains(text(),'验证码错误') or contains(text(),'请重试')]")
                )
            )
            print(f"验证码点击错误：{err_elem.text}，刷新重试...")
            # 继续下一轮 attempt（不 return True）
            continue
        except TimeoutException:
            # 没有错误提示，说明验证码通过了
            print("验证码通过")
            return True

    print("验证码多次失败")
    return False


def date_if(prefer_sit, driver):
    full_day_times = ["08:00", "09:00", "10:00", "11:00", "12:00", "13:00", "14:00", "15:00", "16:00", "17:00", "18:00",
                      "19:00", "20:00", "21:00"]
    # 检查是否出现 reserve-box div
    WebDriverWait(driver, 1).until(
        EC.presence_of_element_located((By.CLASS_NAME, "reserve-box"))
    )
    # 如果找到了reserve-box，检查是否全天可预约
    times_roll = driver.find_elements(By.CLASS_NAME, "times-roll")
    end_time_str = CONFIG["end_time"]
    adjusted_end_time = (datetime.strptime(end_time_str, "%H:%M") - timedelta(hours=1)).strftime("%H:%M")
    if times_roll and len(times_roll) > 0:
        time_labels = times_roll[0].find_elements(By.TAG_NAME, "label")
        time_texts = [label.text for label in time_labels]
        if all(time in time_texts for time in get_time_range(full_day_times, CONFIG["start_time"], adjusted_end_time)):
            day_type = 3
            return prefer_sit, day_type, driver  # 改进点  # 找到全天可预约的座位，直接返回座位号
        # 检查是否全天可预约
        else:
            print(f'座位{prefer_sit}被抢了，开始随机选座')
            try:
                close_button = driver.find_element(By.CLASS_NAME, "close-icon")
                if close_button:
                    close_button.click()
            except:
                pass
            # driver.quit()。
            return None, 3, driver  # 改进点
    return None, None, driver


import re
from zoneinfo import ZoneInfo


def wait_until_open(opentime_text):
    # 从文本中提取时和分
    match = re.search(r"(\d{1,2}):(\d{1,2})", opentime_text)
    hour, minute = map(int, match.groups())

    # 以北京时间为准
    beijing = ZoneInfo("Asia/Shanghai")
    now = datetime.now(beijing)

    # 开放时间（设为北京时间）
    opentime = now.replace(hour=hour, minute=minute, second=0, microsecond=0)

    # 提前 2 秒
    target_time = opentime - timedelta(seconds=2)

    while True:
        now = datetime.now(beijing)
        if now >= target_time:
            print(f"已到目标时间（北京时间）：{now.strftime('%H:%M:%S')}")
            break
        # print(f"未到预定时间，北京时间 {now.strftime('%H:%M:%S')}")
        time.sleep(0.1)  # 每 0.1 秒检查一次


def choose_it(driver, sit_avilable, idx, reading_room, day_type, max_attempts=500):
    """
    选择座位并预约时间，支持失败重试

    参数:
    driver: WebDriver实例
    sit_avilable: 座位号
    idx: 时间段索引
    reading_room: 自习室名称
    day_type: 日期类型，决定可选时间段
    max_attempts: 最大重试次数

    返回:
    bool: 预约是否成功
    """
    dir_time = {3: [[CONFIG["start_time"], CONFIG["end_time"]], [CONFIG["start_time"], CONFIG["end_time"]]],
                2: [['14:00', '18:00'], ['18:00', '22:00']]}
    start_time = dir_time[day_type][idx][0]
    end_time = dir_time[day_type][idx][1]

    attempt = 0
    opentime_text = '系统可预约时间为06:30~21:30'
    while attempt < max_attempts:
        attempt += 1
        print(f"尝试第{attempt}次预约...")
        skip = False
        if attempt >= 2:
            try:
                close_btn = driver.find_element(By.CSS_SELECTOR, "p.close-icon")
                close_btn.click()
                time.sleep(0.5)
            except:
                pass
            try:
                sit_elem = WebDriverWait(driver, 10).until(
                    EC.presence_of_element_located(
                        (By.XPATH, '//div[contains(@class, "seat-name") and text()="{}"]'.format(sit_avilable))
                    )
                )
                driver.execute_script("arguments[0].click();", sit_elem)
            except Exception as e:
                print("点击座位失败:", e)
        try:
            # 检查位置是否还可约全天
            if (day_type == 3) and (idx == 0):
                sit_avilable, day_type, driver = date_if(sit_avilable, driver)
                if sit_avilable == None:
                    return False
            # 选择开始时间
            WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((
                    By.XPATH, '(//div[@class="times-roll"])[1]//label[normalize-space(text())="{}"]'.format(start_time)
                ))
            ).click()
            print(f"选择开始时间为{start_time}")

            # 等待页面响应
            time.sleep(2)

            # 选择结束时间
            second_roll_sections = driver.find_elements(By.CLASS_NAME, "times-roll")
            if len(second_roll_sections) >= 2:
                second_section = second_roll_sections[1]
                labels = second_section.find_elements(By.TAG_NAME, "label")

                skip = False
                end_time_found = False
                for label in labels:
                    if label.text.strip() == end_time:
                        end_time_found = True
                        label.click()
                        print(f"选择结束时间为{end_time}")

                        # 点击提交按钮
                        submit_button = WebDriverWait(driver, 10).until(
                            EC.element_to_be_clickable((By.CSS_SELECTOR, ".el-button.submit-btn.el-button--default"))
                        )
                        #
                        submit_button.click()
                        try:
                            WebDriverWait(driver, 3).until(
                                EC.presence_of_element_located((By.CSS_SELECTOR, "img.captcha-text"))
                            )
                            print("检测到点选验证码...")
                            captcha_ok = handle_captcha_modal(driver)
                            if not captcha_ok:
                                print("验证码失败，重试本次预约")
                                break  # 跳出end_time循环，进入下一次attempt
                        except TimeoutException:
                            print("无验证码弹窗，正常继续")
                        # 检查是否出现"正在玩命预约中"的元素，并等待其消失
                        try:
                            # 尝试检测"正在玩命预约中"元素
                            loading_element = WebDriverWait(driver, 3).until(
                                EC.presence_of_element_located((By.XPATH, "//*[contains(text(), '正在玩命预约中')]"))
                            )
                            print("检测到'正在玩命预约中'提示，等待其消失...")

                            # 等待该元素消失
                            WebDriverWait(driver, 10).until(
                                EC.staleness_of(loading_element)
                            )
                            '''# 元素消失后等待1秒再截图，确保界面稳定
                            time.sleep(1)

                            timestamp = time.strftime("%Y%m%d_%H%M%S")
                            screenshot_path = f"screenshots/screenshot_after_loading_{timestamp}.png"
                            os.makedirs("screenshots", exist_ok=True)
                            driver.save_screenshot(screenshot_path)
                            print(f"已截图：{screenshot_path}")'''

                            # 关键修改：同时等待多种可能的结果
                            try:
                                '''try:
                                    # 等待错误提示框出现（最长等5秒）
                                    message_element = WebDriverWait(driver, 5).until(
                                        EC.visibility_of_element_located((By.CLASS_NAME, "el-message__content"))
                                    )
                                    # 获取文本内容
                                    error_message = message_element.text
                                    print("错误信息:", error_message)
                                    result_final=error_message
                                except:
                                    try:
                                        success_element = driver.find_element(By.CLASS_NAME, "el-message__content")
                                        success_text = success_element.text
                                        if "预约成功" in success_text:
                                            result_final = "预约成功"
                                            print("提示信息:", success_text)
                                        else:
                                            result_final = "未出现明确提示"
                                    except:
                                        result_final = "没有找到任何提示信息"'''
                                # 等待任意一种结果出现
                                message_element = WebDriverWait(driver, 8).until(
                                    EC.any_of(
                                        EC.visibility_of_element_located((By.CLASS_NAME, "el-message__content")),
                                        EC.presence_of_element_located((By.XPATH, "//*[contains(text(), '预约成功')]"))
                                    )
                                )

                                # result_final =
                                # 检查是哪种情况
                                result_text = message_element.text
                                if "预约成功" in result_text:
                                    print(f"{reading_room}{sit_avilable}号座位时间段{start_time}-{end_time}预约成功")
                                    print(get_beijing_time().strftime("%Y-%m-%d %H:%M:%S"))
                                    # 预约成功时再次截图
                                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                                    screenshot_path = f"screenshots/screenshot_success_{timestamp}.png"
                                    os.makedirs("screenshots", exist_ok=True)
                                    driver.save_screenshot(screenshot_path)
                                    # 获取当前 UTC 时间
                                    utc_now = datetime.now(timezone.utc)
                                    # 转换为北京时间（UTC+8）
                                    beijing_time = utc_now + timedelta(hours=8)
                                    # 格式化输出
                                    print("当前北京时间:", beijing_time.strftime("%Y-%m-%d %H:%M:%S"))
                                    return True
                                elif "已有1个有效预约" in result_text:
                                    print(result_text)
                                    return True
                                elif "系统可预约时间" in result_text:
                                    opentime_text = result_text
                                    print(result_text)
                                    break
                            except TimeoutException:
                                print('不该出现的')
                                # 如果上述两种情况都没出现，再检查其他错误提示
                                try:
                                    error_elem = WebDriverWait(driver, 3).until(
                                        EC.presence_of_element_located((By.CLASS_NAME, "el-message__content"))
                                    )
                                    error_text = error_elem.text

                                    if "系统可预约时间为" in error_text:
                                        print("未到预约时间，请重新尝试")
                                        # skip = True
                                    else:
                                        print("未检测到预期提示，错误信息为：", error_text)

                                except TimeoutException:
                                    print("未检测到任何提示，可能预约失败")

                        except TimeoutException:
                            # 如果没有出现"正在玩命预约中"元素，则直接检查结果
                            print("未检测到'正在玩命预约中'提示，直接检查预约结果")
                            time.sleep(1)
                            timestamp = time.strftime("%Y%m%d_%H%M%S")
                            screenshot_path = f"screenshots/screenshot_immediate_{timestamp}.png"
                            os.makedirs("screenshots", exist_ok=True)
                            driver.save_screenshot(screenshot_path)
                            print(f"已截图：{screenshot_path}")

                            # 同样使用 any_of 同时等待多种结果
                            try:
                                result_element = WebDriverWait(driver, 10).until(
                                    EC.any_of(
                                        EC.presence_of_element_located((By.XPATH, "//*[contains(text(), '预约成功')]")),
                                        EC.presence_of_element_located((By.XPATH, "//*[contains(text(), '已有1个有效预约')]"))
                                    )
                                )

                                page_source = driver.page_source
                                if "预约成功" in page_source:
                                    print(f"{reading_room}{sit_avilable}号座位时间段{start_time}-{end_time}预约成功")
                                    print(get_beijing_time().strftime("%Y-%m-%d %H:%M:%S"))
                                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                                    screenshot_path = f"screenshots/screenshot_success_{timestamp}.png"
                                    os.makedirs("screenshots", exist_ok=True)
                                    driver.save_screenshot(screenshot_path)
                                    return True

                                elif "已有1个有效预约" in page_source:
                                    print("已有1个有效预约，请在使用结束后再次进行选择")
                                    return True

                            except TimeoutException:
                                try:
                                    error_elem = WebDriverWait(driver, 3).until(
                                        EC.presence_of_element_located((By.CLASS_NAME, "el-message__content"))
                                    )
                                    error_text = error_elem.text

                                    if "系统可预约时间为" in error_text:
                                        print("未到预约时间，请重新尝试")
                                        skip = True
                                    else:
                                        print("未检测到预期提示，错误信息为：", error_text)

                                except TimeoutException:
                                    print("未检测到任何提示，可能预约失败")

                            '''# 预约失败时截图
                            timestamp = time.strftime("%Y%m%d_%H%M%S")
                            screenshot_path = f"screenshots/screenshot_failure_{timestamp}.png"
                            os.makedirs("screenshots", exist_ok=True)
                            driver.save_screenshot(screenshot_path)'''
                if not end_time_found:
                    print(f"结束时间{end_time}已被抢，执行随机座位程序")
                    return False

            else:
                print("未找到足够的'times-roll'元素")

            '''# 如果执行到这里，说明当前尝试未成功，需要刷新页面重试
            if attempt < max_attempts:
                print("本次尝试未成功，刷新页面重试...")
                driver.refresh()
                time.sleep(3)  # 等待页面刷新完成'''

        except Exception as e:
            print(f"尝试过程中出错: {str(e)}")
            if attempt < max_attempts:
                print("发生错误，刷新页面重试...")
                try:
                    driver.refresh()
                    WebDriverWait(driver, 10).until(
                        EC.presence_of_element_located(
                            (By.CSS_SELECTOR, ".el-select__caret.el-input__icon.el-icon-arrow-up"))
                    )
                    choose_sit(driver, reading_room)
                except:
                    print("刷新页面失败")
                    break

    print(f"已尝试{max_attempts}次，预约失败")
    return False


# 进入自习室获取座位信息
def choose_sit(driver, reading_room):
    click_element(driver, (
        By.CSS_SELECTOR, ".el-select__caret.el-input__icon.el-icon-arrow-up"
    ))
    click_element(driver, (
        By.XPATH, f"//li/span[text()='{CONFIG['campus']}图书馆']"
    ))
    room_xpath = f'//*[contains(@class, "room-name") and contains(text(), "{reading_room}")]'
    click_element(driver, (By.XPATH, room_xpath), use_script=True)

    seat_numbers = read_seat_numbers(driver)
    if reading_room == "四楼南自习室":
        usable_sit = {"196", "280", "278", "254", "266", "242"}
        seat_numbers = [number for number in seat_numbers if number in usable_sit]
    # 只保留编号，后续点击时重新定位，不把元素引用带入下一次页面刷新。
    return dict.fromkeys(seat_numbers), driver


# 检查位置的可约性，要么全天可约，要么半天，否则直接放弃
import random


def get_time_range(full_day_times, start_time, end_time):
    try:
        start_index = full_day_times.index(start_time)
        end_index = full_day_times.index(end_time)
        if start_index > end_index:
            raise ValueError("预约开始时间晚于结束时间")
        # 因为切片是左闭右开的，所以end_index要+1
        return full_day_times[start_index:end_index + 1]
    except ValueError as exc:
        raise ValueError("预约时间不在可选时间范围内") from exc


def date_whether(seat_dict, driver):
    import time
    prefer_sit = '102'
    found_full_day = False
    found_half_day = False
    # print(seat_dict)
    random.seed(int(CONFIG["account"]) if CONFIG["account"].isdecimal() else CONFIG["account"])
    shuffled_keys = list(seat_dict.keys())
    random.shuffle(shuffled_keys)
    prefer_sits = ["126", "118", "108","105","110","119"]
    # 把偏好座位插到列表最前面（过滤掉不在seat_dict里的）
    priority = [s for s in prefer_sits if s in seat_dict]
    others = [s for s in shuffled_keys if s not in prefer_sits]
    shuffled_keys = priority + others
    # 定义需要检查的时间段
    full_day_times = ["08:00", "09:00", "10:00", "11:00", "12:00", "13:00", "14:00", "15:00", "16:00", "17:00", "18:00",
                      "19:00", "20:00", "21:00"]
    half_day_times = ["14:00", "15:00", "16:00", "17:00", "18:00", "19:00", "20:00", "21:00"]
    # print(seat_dict)
    # 首先寻找全天可预约的座位
    end_time_str = CONFIG["end_time"]
    adjusted_end_time = (datetime.strptime(end_time_str, "%H:%M") - timedelta(hours=1)).strftime("%H:%M")
    for i in shuffled_keys:
        try:
            click_seat(driver, i)
            time.sleep(0.2)
            # 用非阻塞方式检查是否弹出预约框
            reserve_box = driver.find_elements(By.CLASS_NAME, "reserve-box")

            if reserve_box:
                print(f'座位{i}有预约时间段')
                # 检查是否全天可预约
                times_roll = driver.find_elements(By.CLASS_NAME, "times-roll")
                if times_roll:
                    time_labels = times_roll[0].find_elements(By.TAG_NAME, "label")
                    time_texts = [label.text for label in time_labels]

                    if all(time in time_texts for time in
                           get_time_range(full_day_times, CONFIG["start_time"], adjusted_end_time)):
                        print(f"找到全天可预约座位: {i}")
                        found_full_day = True
                        day_type = 3
                        return i, day_type, driver

                # 关闭弹窗
                close_button = driver.find_elements(By.CLASS_NAME, "close-icon")
                if close_button:
                    close_button[0].click()

            else:
                print(f"座位{i}无预约时间段")
                # 尝试关闭任何可能的弹窗
                close_button = driver.find_elements(By.CLASS_NAME, "close-icon")
                if close_button:
                    close_button[0].click()

        except Exception as e:
            print(f"处理座位{i}时出现错误: {str(e)}")
            try:
                close_button = driver.find_elements(By.CLASS_NAME, "close-icon")
                if close_button:
                    close_button[0].click()
            except:
                pass

    # 如果没有找到全天可预约的座位，再寻找半天可预约的座位
    '''if not found_full_day:
        print("未找到全天可预约座位，正在寻找半天可预约座位...")
        for i in shuffled_keys:
            try:
                click_seat(driver, i)

                # 点击后稍微等一下，给页面一点反应时间
                time.sleep(0.2)  # 可调小一点，如 0.1-0.3 秒之间

                # 非阻塞检测是否出现预约框
                reserve_box = driver.find_elements(By.CLASS_NAME, "reserve-box")

                if reserve_box:
                    print(f'座位{i}有预约时间段')

                    times_roll = driver.find_elements(By.CLASS_NAME, "times-roll")
                    if times_roll:
                        time_labels = times_roll[0].find_elements(By.TAG_NAME, "label")
                        time_texts = [label.text for label in time_labels]

                        if all(time in time_texts for time in half_day_times):
                            print(f"找到半天可预约座位: {i}")
                            found_half_day = True
                            day_type = 2
                            return i, day_type, driver
                        else:
                            print(f"座位{i}半天不可约")

                    # 关闭弹窗继续
                    close_button = driver.find_elements(By.CLASS_NAME, "close-icon")
                    if close_button:
                        close_button[0].click()

                else:
                    print(f"座位{i}无预约时间段")
                    close_button = driver.find_elements(By.CLASS_NAME, "close-icon")
                    if close_button:
                        close_button[0].click()

            except Exception as e:
                print(f"处理座位{i}时出现错误: {str(e)}")
                try:
                    close_button = driver.find_elements(By.CLASS_NAME, "close-icon")
                    if close_button:
                        close_button[0].click()
                except:
                    pass
    wait = WebDriverWait(driver, 10)
    # 返回首页
    button = wait.until(EC.element_to_be_clickable((
        By.CSS_SELECTOR, "button.el-button.btn.btn-back.custom.el-button--default"
    )))
    button.click()
    return None, None, driver'''
    return None, None, driver


# 检查偏好位置全天可约性并预约
def prefer_whether(account, password, prefer_sit, reading_room, options, driver=None):
    full_day_times = ["08:00", "09:00", "10:00", "11:00", "12:00", "13:00", "14:00",
                      "15:00", "16:00", "17:00", "18:00", "19:00", "20:00", "21:00"]
    if driver is None:
        driver = idtf_imf(account, password, options)
    try:
        # 等待下拉框元素完全加载并且可以交互
        wait = WebDriverWait(driver, 20)
        element = wait.until(
            EC.element_to_be_clickable((By.CSS_SELECTOR, ".el-select__caret.el-input__icon.el-icon-arrow-up"))
        )

        # 使用 JavaScript 执行点击，避免可能的遮挡问题
        driver.execute_script("arguments[0].click();", element)

        # 确保下拉选项完全展开
        time.sleep(1)

        # 等待目标选项出现并确保可以点击
        target_option = wait.until(
            EC.element_to_be_clickable((By.XPATH, f"//li/span[text()='{CONFIG['campus']}图书馆']"))
        )

        # 使用 JavaScript 执行点击
        driver.execute_script("arguments[0].click();", target_option)

        # 等待页面响应
        time.sleep(2)

    except Exception as e:
        print(f"选择校区时发生错误: {str(e)}")
        # 如果出错，尝试刷新页面重试
        driver.refresh()
        time.sleep(2)
        try:
            # 重试一次
            element = wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, ".el-select__caret.el-input__icon.el-icon-arrow-up"))
            )
            driver.execute_script("arguments[0].click();", element)
            time.sleep(1)
            target_option = wait.until(
                EC.element_to_be_clickable((By.XPATH, f"//li/span[text()='{CONFIG['campus']}图书馆']"))
            )
            driver.execute_script("arguments[0].click();", target_option)
            time.sleep(2)
        except Exception as retry_error:
            print(f"重试选择校区失败: {str(retry_error)}")
            raise RuntimeError("无法选择校区，结束本次账号任务") from retry_error
    # 确认自习室
    room_xpath = f'//*[contains(@class, "room-name") and contains(text(), "{reading_room}")]'
    element = WebDriverWait(driver, 10).until(
        EC.presence_of_element_located((By.XPATH, room_xpath))
    )

    # 滚动 + 强制点击
    driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
    time.sleep(0.5)
    driver.execute_script("arguments[0].click();", element)
    # 检查是否全天可预约
    found_full_day = False
    end_time_str = CONFIG["end_time"]
    adjusted_end_time = (datetime.strptime(end_time_str, "%H:%M") - timedelta(hours=1)).strftime("%H:%M")
    try:
        # 使用更精确的XPath，包含data-v属性
        selected_div = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located(
                (By.XPATH, '//div[contains(@class, "seat-name") and text()="{}"]'.format(prefer_sit)))
        )
        selected_div.click()
        try:
            # 检查是否出现 reserve-box div
            WebDriverWait(driver, 1).until(
                EC.presence_of_element_located((By.CLASS_NAME, "reserve-box"))
            )
            print(f'座位{prefer_sit}有预约时间段')
            # 如果找到了reserve-box，检查是否全天可预约
            times_roll = driver.find_elements(By.CLASS_NAME, "times-roll")
            if times_roll and len(times_roll) > 0:
                time_labels = times_roll[0].find_elements(By.TAG_NAME, "label")
                time_texts = [label.text for label in time_labels]
                if all(time in time_texts for time in
                       get_time_range(full_day_times, CONFIG["start_time"], adjusted_end_time)):
                    print(f"偏好座位{prefer_sit}全天可约")
                    found_full_day = True
                    # driver.quit()。
                    day_type = 3
                    return prefer_sit, day_type, driver  # 改进点  # 找到全天可预约的座位，直接返回座位号
                # 检查是否全天可预约
                else:

                    print(f'偏好座位{prefer_sit}非全天可约，开始随机选座')
                    try:
                        close_button = driver.find_element(By.CLASS_NAME, "close-icon")
                        if close_button:
                            close_button.click()
                    except:
                        pass
                    # driver.quit()。
                    return None, None, driver  # 改进点
        except TimeoutException:
            # 如果没有找到reserve-box，继续下一个座位
            print(f"座位{prefer_sit}无预约时间段")
            # 尝试关闭任何可能的弹窗
            try:
                close_button = driver.find_element(By.CLASS_NAME, "close-icon")
                if close_button:
                    close_button.click()
            except:
                pass
    except Exception as e:
        print(f"处理座位{prefer_sit}时出现错误: {str(e)}")
        # 尝试关闭任何可能打开的弹窗
        try:
            close_button = driver.find_element(By.CLASS_NAME, "close-icon")
            if close_button:
                close_button.click()
        except:
            pass

    return None, None, driver


def perform_operations(driver, sit_avilable, idx, reading_room, day_type, account, password, options):
    # 选择它，并确保如果选座期间位置没了就换座
    if idx == 1:
        driver = idtf_imf(account, password, options)
        # 切换崇山校区
        element = WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable((By.CSS_SELECTOR, ".el-select__caret.el-input__icon.el-icon-arrow-up"))
        )
        element.click()

        # 等待包含目标文本的 <span> 出现并点击
        target_option = WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable((By.XPATH, f"//li/span[text()='{CONFIG['campus']}图书馆']"))
        )
        target_option.click()
        time.sleep(2)

        # 确认自习室
        room_xpath = f'//*[contains(@class, "room-name") and contains(text(), "{reading_room}")]'
        element = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.XPATH, room_xpath))
        )

        # 滚动 + 强制点击
        driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
        time.sleep(0.5)
        driver.execute_script("arguments[0].click();", element)

        # 定位到闲置位置
        sit_elem = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located(
                (By.XPATH, '//div[contains(@class, "seat-name") and text()="{}"]'.format(sit_avilable)))
        )
        sit_elem.click()
    get_it = choose_it(driver, sit_avilable, idx, reading_room, day_type)
    if get_it == False:
        print(f'{reading_room}的{sit_avilable}号位置被抢了,重新开始随机预约...')
        return False, driver
    return bool(get_it), driver


import tempfile


# 获取北京时间（东八区时间）
def get_beijing_time():
    return datetime.utcnow().replace(tzinfo=timezone.utc).astimezone(timezone(timedelta(hours=8)))


def wait_until_630():
    while True:
        now = get_beijing_time()
        target = now.replace(hour=6, minute=30, second=1, microsecond=0)
        if now >= target:
            break
        remaining = (target - now).total_seconds()
        if remaining > 1:
            time.sleep(0.5)
        else:
            time.sleep(0.05)  # 最后1秒内高频检查


# 等待直到早上 6:25（北京时间）
def wait_until_625():
    target = get_beijing_time().replace(hour=6, minute=25, second=0, microsecond=0)
    while True:
        now = get_beijing_time()
        remaining = (target - now).total_seconds()
        if remaining <= 0:
            print(f"当前北京时间 {now:%H:%M:%S}，开始登录。", flush=True)
            return
        print(f"当前北京时间 {now:%H:%M:%S}，等待 06:25 登录，剩余 {remaining / 60:.1f} 分钟。", flush=True)
        time.sleep(min(remaining, 60))


def random_choose(driver):
    if driver is None:
        raise RuntimeError("浏览器未创建，无法继续选座")
    rooms = list(dict.fromkeys([
        CONFIG["room"], "三楼智慧研修空间", "四楼南自习室", "四楼北自习室"
    ]))
    driver.refresh()
    time.sleep(1)
    for room_index, reading_room in enumerate(rooms):
        back_selector = "button.el-button.btn.btn-back.custom.el-button--default"
        if room_index:
            click_element(driver, (By.CSS_SELECTOR, back_selector))
        else:
            back_buttons = driver.find_elements(By.CSS_SELECTOR, back_selector)
            if back_buttons:
                click_element(driver, (By.CSS_SELECTOR, back_selector))
        print(f"进入{reading_room}寻找可预约座位……")
        seat_dict, driver = choose_sit(driver, reading_room)
        if seat_dict:
            sit_avilable, day_type, driver = date_whether(seat_dict, driver)
            if sit_avilable is not None:
                return sit_avilable, day_type, reading_room, driver
        print(f"{reading_room}没有符合预约时间的座位，继续检查下一间。")
    print("所有候选自习室均无可预约座位，本次任务结束。")
    return None, None, rooms[-1], driver


import shutil


def main():
    """使用本次配置中的账号完成选座，并返回明确的执行结果。"""
    account, password = CONFIG["account"], CONFIG["password"]
    reading_room, prefer_sit = CONFIG["room"], CONFIG["seat"]
    if account == "0":
        print("当前账号未启用，请先修改 configs/config.json。")
        return True
    driver = None
    profile_dir = None
    try:
        profile_dir = tempfile.mkdtemp(prefix="library_profile_1_")
        options = ChromeOptions()
        options.use_chromium = True
        options.add_argument('--disable-blink-features=AutomationControlled')
        options.add_argument('--disable-extensions')
        options.add_argument('--disable-plugins')
        options.add_argument('--disable-images')  # 禁用图片加载，提高速度
        options.add_argument('--window-size=1920,1080')
        options.add_argument('--headless=new')
        options.add_argument('--disable-gpu')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        options.add_argument(f'--user-data-dir={profile_dir}')
        options.add_argument("--lang=zh-CN")  # 加强中文显示支持

        print(f"开始处理账号: {account}")
        driver = idtf_imf(account, password, options)
        sit_avilable, day_type, driver = prefer_whether(
            account, password, prefer_sit, reading_room, options, driver=driver
        )
        if sit_avilable is None:
            sit_avilable, day_type, reading_room, driver = random_choose(driver)

        for attempt in range(2):
            if sit_avilable is None:
                print(f"账号 {account} 未找到可预约座位。")
                return False
            over, driver = perform_operations(
                driver, sit_avilable, 0, reading_room, day_type, account, password, options
            )
            if over:
                print(f"账号 {account} 预约完成。")
                return True
            if attempt == 0:
                sit_avilable, day_type, reading_room, driver = random_choose(driver)
        print(f"账号 {account} 重试后仍未预约成功。")
        return False
    except Exception as exc:
        print(f"账号 {account} 处理出错: {exc}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        try:
            if driver is not None:
                driver.quit()
        except Exception as exc:
            print(f"关闭浏览器时出错: {exc}")
        finally:
            if profile_dir is not None:
                shutil.rmtree(profile_dir, ignore_errors=True)
            print(f"账号 {account} 本次运行结束。", flush=True)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
