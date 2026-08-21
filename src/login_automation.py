from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

DEFAULT_APP_URL = "https://account.bitdeer.com/en/sign_in?method=3&service=https%3A%2F%2Fwww.bitdeer.ai%2Fauth"
DEFAULT_USERNAME_SELECTORS = "input[type='email'], input[name*='email'], input[name*='username'], input[placeholder*='mail']"
DEFAULT_PASSWORD_SELECTORS = "input[type='password']"
DEFAULT_SUBMIT_SELECTORS = "button[type='submit'], button:has-text('Sign in'), button:has-text('Log in')"


@dataclass(frozen=True)
class LoginConfig:
    app_url: str
    email: str
    password: str
    username_selector: str
    password_selector: str
    submit_selector: str
    success_url_contains: str
    timeout_ms: int
    headless: bool
    manual_verification: bool
    storage_state_path: str


def validate_config(config: LoginConfig) -> None:
    if not config.app_url.startswith(("http://", "https://")):
        raise ValueError("APP_URL harus URL http/https yang valid")

    hostname = urlparse(config.app_url).netloc.lower()
    if "bitdeer" not in hostname:
        raise ValueError("APP_URL harus mengarah ke domain bitdeer")

    if not config.email.strip():
        raise ValueError("email wajib diisi")
    if not config.password.strip():
        raise ValueError("password wajib diisi")
    if config.timeout_ms <= 0:
        raise ValueError("timeout_ms harus lebih besar dari 0")

    for field_name, value in {
        "username_selector": config.username_selector,
        "password_selector": config.password_selector,
        "submit_selector": config.submit_selector,
        "success_url_contains": config.success_url_contains,
    }.items():
        if not value.strip():
            raise ValueError(f"{field_name} wajib diisi")


def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values

    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def load_config(
    env_file: str | os.PathLike[str] = ".env",
    environ: Mapping[str, str] | None = None,
) -> LoginConfig:
    environ = environ or dict(os.environ)
    file_values = _read_env_file(Path(env_file))

    def get(key: str, default: str = "") -> str:
        return environ.get(key, file_values.get(key, default))

    timeout_raw = get("TIMEOUT_MS", "30000")
    try:
        timeout_ms = int(timeout_raw)
    except ValueError as exc:
        raise ValueError("TIMEOUT_MS harus berupa angka") from exc

    config = LoginConfig(
        app_url=get("APP_URL", DEFAULT_APP_URL),
        email=get("LOGIN_EMAIL"),
        password=get("LOGIN_PASSWORD"),
        username_selector=get("USERNAME_SELECTORS", DEFAULT_USERNAME_SELECTORS),
        password_selector=get("PASSWORD_SELECTORS", DEFAULT_PASSWORD_SELECTORS),
        submit_selector=get("SUBMIT_SELECTORS", DEFAULT_SUBMIT_SELECTORS),
        success_url_contains=get("SUCCESS_URL_CONTAINS", "bitdeer.ai"),
        timeout_ms=timeout_ms,
        headless=_as_bool(get("HEADLESS"), default=False),
        manual_verification=_as_bool(get("MANUAL_VERIFICATION"), default=True),
        storage_state_path=get("STORAGE_STATE_PATH", "storage_state.json"),
    )
    validate_config(config)
    return config


def _split_selectors(selectors: str) -> list[str]:
    return [selector.strip() for selector in selectors.split(",") if selector.strip()]


async def _fill_first_visible(page, selectors: str, value: str, label: str) -> None:
    for selector in _split_selectors(selectors):
        try:
            locator = page.locator(selector).first
            await locator.wait_for(state="visible", timeout=3000)
            await locator.fill(value)
            return
        except Exception:
            continue
    raise RuntimeError(f"Field {label} tidak ketemu setelah menunggu element render. Update selector di file .env.")


async def _click_first_visible(page, selectors: str, label: str) -> None:
    for selector in _split_selectors(selectors):
        try:
            locator = page.locator(selector).first
            await locator.wait_for(state="visible", timeout=3000)
            await locator.click()
            return
        except Exception:
            continue
    raise RuntimeError(f"Tombol {label} tidak ketemu setelah menunggu element render. Update selector di file .env.")



async def _login_async(config: LoginConfig) -> str:
    validate_config(config)
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError
    from playwright.async_api import async_playwright

    storage_path = Path(config.storage_state_path)

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            headless=config.headless,
            args=["--disable-blink-features=AutomationControlled"],
        )
        context_options = {
            "user_agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "viewport": {"width": 1280, "height": 720},
        }
        if storage_path.exists():
            context_options["storage_state"] = str(storage_path)

        context = await browser.new_context(**context_options)
        await context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', {
                get: () => undefined
            });
        """)
        page = await context.new_page()


        try:
            await page.goto(config.app_url, wait_until="domcontentloaded", timeout=config.timeout_ms)

            if config.success_url_contains not in page.url:
                await _fill_first_visible(page, config.username_selector, config.email, "email/username")
                await _fill_first_visible(page, config.password_selector, config.password, "password")
                await _click_first_visible(page, config.submit_selector, "login")

            if config.manual_verification:
                print("\nJika Bitdeer meminta kode verifikasi email, selesaikan manual di browser yang terbuka.")
                await asyncio.to_thread(input, "Setelah halaman tujuan/dashboard terlihat, tekan Enter untuk lanjut... ")

            try:
                await page.wait_for_url(f"**{config.success_url_contains}**", timeout=config.timeout_ms)
            except PlaywrightTimeoutError as exc:
                raise RuntimeError(
                    "Login belum terdeteksi berhasil. Kalau halaman minta verifikasi, gunakan MANUAL_VERIFICATION=true "
                    "dan selesaikan kode manual; kalau selector berubah, sesuaikan di .env."
                ) from exc

            await context.storage_state(path=str(storage_path))
            print(f"Login berhasil: {page.url}")
            return page.url
        finally:
            await browser.close()


def login(config: LoginConfig) -> str:
    return asyncio.run(_login_async(config))


def main() -> None:
    config = load_config()
    login(config)


if __name__ == "__main__":
    main()
