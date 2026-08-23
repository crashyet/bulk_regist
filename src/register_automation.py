from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import parse_qs, urlparse

from src.email_provider import AutoTempMailProvider, EmailProvider, ManualEmailProvider

DEFAULT_REGISTER_URL = "https://account.bitdeer.com/en/sign_up?service=https%3A%2F%2Fwww.bitdeer.ai%2Fauth"
DEFAULT_EMAIL_SELECTORS = "input[type='email'], input[name*='email'], input[name*='username'], input[placeholder*='mail'], input[placeholder*='Email'], input[placeholder*='email'], input[id*='email']"
DEFAULT_PASSWORD_SELECTORS = "input[type='password']"
DEFAULT_SEND_CODE_SELECTORS = "button.form-button-green, button:has-text('Send'), button:has-text('Get code'), button:has-text('Send Code'), button:has-text('Get Code'), div:has-text('Send')"
DEFAULT_OTP_SELECTORS = "input[placeholder*='code'], input[placeholder*='Code'], input[name*='code'], input[maxlength='6']"
DEFAULT_REGISTER_SUBMIT_SELECTORS = "button[type='submit'], button:has-text('Create my account'), button:has-text('Sign up'), button:has-text('Register'), button:has-text('Sign Up')"



@dataclass(frozen=True)
class RegisterConfig:
    app_url: str
    email_mode: str  # 'temp_mail' or 'manual'
    custom_email: str
    password: str
    email_selector: str
    password_selector: str
    send_code_selector: str
    otp_selector: str
    submit_selector: str
    success_url_contains: str
    timeout_ms: int
    headless: bool
    manual_verification: bool
    storage_state_path: str


def validate_register_config(config: RegisterConfig) -> None:
    if not config.app_url.startswith(("http://", "https://")):
        raise ValueError("APP_URL harus URL http/https yang valid")

    hostname = urlparse(config.app_url).netloc.lower()
    if "bitdeer" not in hostname:
        raise ValueError("APP_URL harus mengarah ke domain bitdeer")

    if config.email_mode not in {"temp_mail", "manual"}:
        raise ValueError("EMAIL_MODE harus 'temp_mail' atau 'manual'")

    if config.email_mode == "manual" and not config.custom_email.strip():
        raise ValueError("REGISTER_EMAIL wajib diisi jika EMAIL_MODE=manual")

    if not config.password.strip():
        raise ValueError("REGISTER_PASSWORD wajib diisi")

    if config.timeout_ms <= 0:
        raise ValueError("timeout_ms harus lebih besar dari 0")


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


def load_register_config(
    env_file: str | os.PathLike[str] = ".env",
    environ: Mapping[str, str] | None = None,
) -> RegisterConfig:
    environ = environ or dict(os.environ)
    file_values = _read_env_file(Path(env_file))

    def get(key: str, default: str = "") -> str:
        return environ.get(key, file_values.get(key, default))

    timeout_raw = get("TIMEOUT_MS", "30000")
    try:
        timeout_ms = int(timeout_raw)
    except ValueError as exc:
        raise ValueError("TIMEOUT_MS harus berupa angka") from exc

    config = RegisterConfig(
        app_url=get("REGISTER_URL", DEFAULT_REGISTER_URL),
        email_mode=get("EMAIL_MODE", "temp_mail").lower(),
        custom_email=get("REGISTER_EMAIL", ""),
        password=get("REGISTER_PASSWORD", "BitdeerPassword123!"),
        email_selector=get("USERNAME_SELECTORS", DEFAULT_EMAIL_SELECTORS),
        password_selector=get("PASSWORD_SELECTORS", DEFAULT_PASSWORD_SELECTORS),
        send_code_selector=get("SEND_CODE_SELECTORS", DEFAULT_SEND_CODE_SELECTORS),
        otp_selector=get("OTP_SELECTORS", DEFAULT_OTP_SELECTORS),
        submit_selector=get("REGISTER_SUBMIT_SELECTORS", DEFAULT_REGISTER_SUBMIT_SELECTORS),
        success_url_contains=get("SUCCESS_URL_CONTAINS", "bitdeer.ai"),
        timeout_ms=timeout_ms,
        headless=_as_bool(get("HEADLESS"), default=False),
        manual_verification=_as_bool(get("MANUAL_VERIFICATION"), default=True),
        storage_state_path=get("STORAGE_STATE_PATH", "storage_state.json"),
    )
    validate_register_config(config)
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


async def _handle_captcha_verification(page, timeout_seconds: int = 60) -> None:
    """Auto-detect keberadaan CAPTCHA dan tunggu pengguna menyelesaikan slider puzzle."""
    captcha_selectors = [
        "div:has-text('Select in this order')",
        "div:has-text('Select in order')",
        "div:has-text('Please click')",
        "div[class*='geetest']",
        "div[class*='geetest4']",
        "div[class*='gcaptcha']",
        ".geetest_holder",
        ".geetest_popup",
        ".geetest_panel",
        ".geetest_wrap",
        ".geetest_window",
        ".geetest_box",
        ".gcaptcha4_container",
        "iframe[src*='geetest']",
        "iframe[src*='captcha']",
    ]


    has_captcha = False
    for _ in range(16):  # Cek selama max 8 detik (16 x 0.5s)
        for sel in captcha_selectors:
            try:
                loc = page.locator(sel).first
                if await loc.count() and await loc.is_visible():
                    has_captcha = True
                    break
            except Exception:
                continue
        if has_captcha:
            break
        await asyncio.sleep(0.5)


    if has_captcha:
        print("\n[CAPTCHA] CAPTCHA terdeteksi di browser!")
        print("[CAPTCHA] Silakan klik 4 ikon puzzle di browser untuk menyelesaikan verifikasi...")
        start_time = asyncio.get_event_loop().time()



        while (asyncio.get_event_loop().time() - start_time) < timeout_seconds:
            await asyncio.sleep(1)
            still_visible = False
            for sel in captcha_selectors:
                try:
                    loc = page.locator(sel).first
                    if await loc.count() and await loc.is_visible():
                        still_visible = True
                        break
                except Exception:
                    continue

            if not still_visible:
                print("[CAPTCHA] Verifikasi CAPTCHA selesai! Melanjutkan proses OTP secara otomatis...\n")
                return

        print("[CAPTCHA Warning] Timeout menunggu CAPTCHA. Melanjutkan alur...")
    else:
        print("\n[CAPTCHA] Tidak ada slider terdeteksi atau verifikasi sudah lewat.")
        await asyncio.sleep(1)




async def _register_async(config: RegisterConfig) -> str:
    validate_register_config(config)
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError
    from playwright.async_api import async_playwright

    # Inisialisasi Email Provider (Smart Auto Fallback)
    provider: EmailProvider
    if config.email_mode == "temp_mail":
        provider = AutoTempMailProvider()
    else:
        provider = ManualEmailProvider(config.custom_email)

    reg_email = provider.get_email_address()
    print(f"\n[Register] Menggunakan email: {reg_email}")

    storage_path = Path(config.storage_state_path)

    async with async_playwright() as playwright:
        brightdata_ws = os.environ.get("BRIGHTDATA_WS_URL") or os.environ.get("BRIGHTDATA_WSS")
        extension_path = os.environ.get("EXTENSION_PATH")

        launch_args = ["--disable-blink-features=AutomationControlled"]
        if extension_path and Path(extension_path).exists():
            abs_ext = str(Path(extension_path).resolve())
            launch_args.extend([
                f"--disable-extensions-except={abs_ext}",
                f"--load-extension={abs_ext}",
            ])
            print(f"[Extension] Loading CAPTCHA Solver Extension dari: {abs_ext}")

            user_data_dir = Path("user_data_dir")
            user_data_dir.mkdir(exist_ok=True)
            context = await playwright.chromium.launch_persistent_context(
                user_data_dir=str(user_data_dir.resolve()),
                headless=config.headless,
                args=launch_args,
                viewport={"width": 1280, "height": 720},
                user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            )
            page = context.pages[0] if context.pages else await context.new_page()
        elif brightdata_ws:
            print(f"[BrightData] Menghubungkan ke Remote Scraping Browser: {brightdata_ws[:35]}...")
            browser = await playwright.chromium.connect_over_cdp(brightdata_ws)
            context = await browser.new_context(
                user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                viewport={"width": 1280, "height": 720},
            )
            page = await context.new_page()
        else:
            browser = await playwright.chromium.launch(
                headless=config.headless,
                args=launch_args,
            )
            context = await browser.new_context(
                user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                viewport={"width": 1280, "height": 720},
            )
            page = await context.new_page()

        await context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', {
                get: () => undefined
            });
        """)


        try:
            print(f"[Register] Buka halaman register: {config.app_url}")
            await page.goto(config.app_url, wait_until="domcontentloaded", timeout=config.timeout_ms)

            # 1. Isi email & password
            await _fill_first_visible(page, config.email_selector, reg_email, "email")
            await _fill_first_visible(page, config.password_selector, config.password, "password")

            # 2. Klik Send Code
            print("[Register] Mengeklik tombol Send Code...")
            await _click_first_visible(page, config.send_code_selector, "Send Code")

            # 3. Penanganan CAPTCHA otomatis via Pure CV (OpenCV + Playwright)
            from src.captcha_solver import auto_solve_geetest
            await asyncio.sleep(1)
            captcha_solved = await auto_solve_geetest(page)
            if captcha_solved:
                print("[CAPTCHA] GeeTest v4 berhasil diselesaikan secara otomatis!")
            elif config.manual_verification:
                await _handle_captcha_verification(page)
            else:
                raise RuntimeError("CAPTCHA tidak berhasil diselesaikan secara otomatis dalam 4 attempt")

            # 4. Ambil kode OTP dari email (timeout 120 detik)
            otp_code = await provider.fetch_otp_code(timeout_seconds=120)


            print(f"[Register] Mengisikan OTP {otp_code} ke form register...")

            # 5. Isi kode OTP
            await _fill_first_visible(page, config.otp_selector, otp_code, "OTP")

            # 6. Centang persetujuan Terms and Conditions (jika ada)
            try:
                checkbox_selectors = "input[type='checkbox'], .ant-checkbox-input, label:has-text('Terms'), label:has-text('agree')"
                for sel in _split_selectors(checkbox_selectors):
                    cb = page.locator(sel).first
                    if await cb.count() and await cb.is_visible():
                        if not await cb.is_checked():
                            await cb.check(force=True)
                        break
            except Exception:
                pass

            # 7. Klik Submit Sign Up ("Create my account")
            print("[Register] Mengeklik Submit Register...")
            await _click_first_visible(page, config.submit_selector, "Register")


            # 7. Tunggu konfirmasi berhasil
            try:
                await page.wait_for_url(f"**{config.success_url_contains}**", timeout=config.timeout_ms)
            except PlaywrightTimeoutError as exc:
                print(f"[Warning] Timeout menunggu URL sukses. URL saat ini: {page.url}")

            await context.storage_state(path=str(storage_path))
            print(f"[Register] Registrasi selesai! URL: {page.url}")
            print(f"[Register] Session tersimpan di {storage_path}")

            # Simpan reg_email & password ke environment untuk digunakan modul generate_api_key
            os.environ["REGISTER_EMAIL"] = reg_email
            os.environ["REGISTER_PASSWORD"] = config.password
            return page.url

        finally:
            if 'context' in locals() and context:
                await context.close()
            if 'browser' in locals() and browser:
                await browser.close()



def register(config: RegisterConfig) -> str:
    return asyncio.run(_register_async(config))


def main() -> None:
    from src.generate_api_key import generate_api_key

    config = load_register_config()
    print("=== START AUTOMATION: BITDEER ACCOUNT REGISTRATION ===")
    register(config)

    print("\n=== START AUTOMATION: GENERATE MODEL STUDIO API KEY ===")
    asyncio.run(generate_api_key(storage_state_path=config.storage_state_path))
    print("\n=== PIPELINE SELESAI: Registrasi & Generate API Key Berhasil! ===")



if __name__ == "__main__":
    main()
