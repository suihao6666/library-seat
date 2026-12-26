"""在动态刷新的页面上重新定位元素，避免复用失效的座位引用。"""

from pathlib import Path
from urllib.parse import urlsplit

from selenium.common.exceptions import (
    ElementClickInterceptedException,
    StaleElementReferenceException,
)
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait


LOGIN_URL = "http://libseat.lnu.edu.cn/libseat/#/login"


def wait_login_fields(driver, timeout=20):
    def find_fields(browser):
        url = urlsplit(browser.current_url)
        if url.scheme not in ("http", "https") or url.hostname != urlsplit(LOGIN_URL).hostname:
            return False

        def visible(selector):
            return next((element for element in browser.find_elements(By.CSS_SELECTOR, selector)
                         if element.is_displayed() and element.is_enabled()), None)

        username = visible('input[placeholder*="账号"], input[placeholder*="学号"], '
                           'input[autocomplete="username"], input[name="username"]')
        password = visible('input[type="password"], input[placeholder="请输入密码"]')
        if username and password and username != password:
            return username, password
        return False

    return WebDriverWait(
        driver, timeout, ignored_exceptions=(StaleElementReferenceException,),
    ).until(find_fields, message=f"{timeout} 秒内未找到可用的账号和密码框")


def report_login_page(driver, attempt):
    # 仅在填写账号前调用，避免将凭据或 URL 查询参数写入诊断信息。
    try:
        url = urlsplit(driver.current_url)
        location = f"{url.scheme}://{url.hostname}{url.path}"
        if url.fragment == "/login":
            location += "#/login"
        counts = driver.execute_script(
            "return [document.readyState, document.querySelectorAll('input').length,"
            "document.querySelectorAll('iframe').length]"
        )
        print(f"登录页诊断：地址={location}，标题={driver.title!r}，"
              f"状态={counts[0]}，输入框={counts[1]}，iframe={counts[2]}", flush=True)
    except Exception as exc:
        print(f"读取登录页信息失败：{type(exc).__name__}")
    try:
        path = Path("screenshots") / f"screenshot_login_{attempt}.png"
        path.parent.mkdir(exist_ok=True)
        if driver.save_screenshot(str(path)):
            print(f"登录页截图已保存到 {path}", flush=True)
        else:
            print("浏览器未能保存登录页截图")
    except Exception as exc:
        print(f"登录页截图失败：{type(exc).__name__}")


def read_seat_numbers(driver, timeout=10):
    def read_current_seats(current_driver):
        elements = current_driver.find_elements(By.CLASS_NAME, "seat-name")
        numbers = [element.text.strip() for element in elements]
        return [number for number in numbers if number] or False

    # 任一元素失效时丢弃整次读取结果，下一轮从当前页面重新获取。
    return WebDriverWait(
        driver, timeout, poll_frequency=0.2,
        ignored_exceptions=(StaleElementReferenceException,),
    ).until(read_current_seats, message="座位列表未在限定时间内加载完成")


def click_element(driver, locator, timeout=10, use_script=False):
    def click_current_element(current_driver):
        element = current_driver.find_element(*locator)
        if not element.is_displayed() or not element.is_enabled():
            return False
        if use_script:
            current_driver.execute_script(
                "arguments[0].scrollIntoView({block: 'center'}); arguments[0].click();",
                element,
            )
        else:
            element.click()
        return True

    return WebDriverWait(
        driver, timeout, poll_frequency=0.2,
        ignored_exceptions=(StaleElementReferenceException, ElementClickInterceptedException),
    ).until(click_current_element, message=f"页面元素未在限定时间内恢复可点击状态：{locator}")


def click_seat(driver, seat_number, timeout=10):
    value = str(seat_number)
    if "'" not in value:
        literal = "'" + value + "'"
    elif '"' not in value:
        literal = '"' + value + '"'
    else:
        literal = "concat(" + ', "\'", '.join("'" + part + "'" for part in value.split("'")) + ")"
    locator = (
        By.XPATH,
        f"//div[contains(concat(' ', normalize-space(@class), ' '), ' seat-name ') "
        f"and normalize-space(.)={literal}]",
    )
    return click_element(driver, locator, timeout=timeout)
