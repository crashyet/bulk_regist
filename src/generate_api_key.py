from __future__ import annotations

import asyncio
import datetime
import os
import time
from pathlib import Path
from playwright.async_api import async_playwright
from dotenv import load_dotenv

load_dotenv()

DEFAULT_HOME_URL = "https://www.bitdeer.ai/en/home"
DEFAULT_STORAGE_PATH = "storage_state.json"
DEFAULT_OUTPUT_FILE = "account_keys1.txt"


async def generate_api_key(
    key_name: str = "Auto-API-Key",
    storage_state_path: str = DEFAULT_STORAGE_PATH,
    output_file_path: str = DEFAULT_OUTPUT_FILE,
    headless: bool = False,
    timeout_ms: int = 30000,
) -> str | None:
    """Automate generating an API Key in Bitdeer Model Studio and save credentials to file."""
    storage_path = Path(storage_state_path)

    if not storage_path.exists():
        raise FileNotFoundError(
            f"File session '{storage_state_path}' tidak ditemukan. "
            "Jalankan registrasi atau login terlebih dahulu untuk menyimpan session."
        )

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

        if brightdata_ws:
            print(f"[BrightData] Menghubungkan ke Remote Scraping Browser: {brightdata_ws[:35]}...")
            browser = await playwright.chromium.connect_over_cdp(brightdata_ws)
        else:
            browser = await playwright.chromium.launch(
                headless=headless,
                args=launch_args,
            )

        context = await browser.new_context(
            storage_state=str(storage_path),
            user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            viewport={"width": 1280, "height": 720},
        )


        await context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', {
                get: () => undefined
            });
        """)

        page = await context.new_page()

        try:
            print(f"[API Key] Menuju ke Bitdeer Home: {DEFAULT_HOME_URL}")
            await page.goto(DEFAULT_HOME_URL, wait_until="domcontentloaded", timeout=timeout_ms)
            await page.wait_for_timeout(2500)

            # 1. Klik menu "Model Studio" di sidebar secara spesifik
            print("[API Key] Mengeklik tombol 'Model Studio' di sidebar...")
            model_studio_btn = page.get_by_role("button", name="Model Studio").first
            if not await model_studio_btn.count():
                model_studio_btn = page.locator("span.ConsoleSideNav-module__X48v6a__navItemLabel:has-text('Model Studio')").first

            await model_studio_btn.wait_for(state="visible", timeout=timeout_ms)
            await model_studio_btn.click()

            print("[API Key] Menunggu menu Model Studio terbuka...")
            await page.wait_for_timeout(2000)

            # 2. Klik sub-menu "API keys"
            print("[API Key] Mengeklik sub-menu 'API keys'...")
            api_keys_selectors = [
                "a.ConsoleSideNav-module__X48v6a__subItem[href*='apikeys']",
                "a[href*='apikeys']",
                "a:has-text('API keys')",
                "a:has-text('API Keys')",
            ]
            clicked_sub_menu = False
            for sel in api_keys_selectors:
                loc = page.locator(sel).first
                try:
                    if await loc.count():
                        await loc.wait_for(state="visible", timeout=3000)
                        await loc.click(force=True)
                        clicked_sub_menu = True
                        print(f"[API Key] Berhasil klik sub-menu dengan selector: {sel}")
                        break
                except Exception:
                    continue

            if not clicked_sub_menu:
                print("[API Key Warning] Sub-menu tidak dapat diklik langsung, navigasi ke /en/model/apikeys...")
                await page.goto("https://www.bitdeer.ai/en/model/apikeys", wait_until="domcontentloaded")

            await page.wait_for_timeout(3000)
            print(f"[API Key] Berada di halaman: {page.url}")

            # 3. Klik tombol "Generate API Key" / "+ Generate API Key"
            print("[API Key] Mengeklik tombol 'Generate API Key'...")
            generate_btn_selectors = [
                "button:has-text('Generate API Key')",
                "button:has-text('Create API Key')",
                "button:has-text('Generate')",
                ".mantine-Button-root:has-text('Generate')",
            ]
            clicked_gen_btn = False
            for sel in generate_btn_selectors:
                loc = page.locator(sel).first
                try:
                    if await loc.count() and await loc.is_visible():
                        await loc.click(force=True)
                        clicked_gen_btn = True
                        print(f"[API Key] Berhasil mengeklik tombol dengan selector: {sel}")
                        break
                except Exception:
                    continue

            await page.wait_for_timeout(2000)

            # 4. Masukkan nama API Key pada field nama di modal
            actual_key_name = f"{key_name}-{int(time.time())}"
            print(f"[API Key] Mengisikan nama API Key: '{actual_key_name}'...")
            name_input_selectors = [
                "input[placeholder*='Input API Key name']",
                "input[data-path='name']",
                "div[data-portal='true'] input",
                "input[placeholder*='name']",
                "input[placeholder*='Name']",
            ]
            for sel in name_input_selectors:
                loc = page.locator(sel).first
                try:
                    if await loc.count() and await loc.is_visible():
                        await loc.fill(actual_key_name)
                        break
                except Exception:
                    continue

            await page.wait_for_timeout(1000)

            # 5. Klik tombol "Generate" konfirmasi di dalam Modal
            print("[API Key] Mengeklik tombol 'Generate' konfirmasi...")
            confirm_btn_selectors = [
                "div[data-portal='true'] button:has-text('Generate')",
                "div[data-portal='true'] .mantine-Button-root:has-text('Generate')",
                "div[data-portal='true'] button:has-text('Confirm')",
                "button:has-text('Generate')",
            ]
            for sel in confirm_btn_selectors:
                loc = page.locator(sel).first
                try:
                    if await loc.count() and await loc.is_visible():
                        await loc.click(force=True)
                        print(f"[API Key] Berhasil klik konfirmasi dengan selector: {sel}")
                        break
                except Exception:
                    continue

            await page.wait_for_timeout(3000)

            # 6. Ekstrak nilai API Key yang baru saja di-generate dari modal "API Key Generated Successfully"
            generated_key = None
            try:
                portal_inputs = page.locator("div[data-portal='true'] input")
                await portal_inputs.first.wait_for(state="visible", timeout=5000)
                count = await portal_inputs.count()
                for i in range(count):
                    val = (await portal_inputs.nth(i).input_value() or "").strip()
                    # Key adalah value input yang BUKAN nama key dan panjangnya > 5 karakter
                    if val and val != actual_key_name and len(val) > 5 and val != "Delete":
                        generated_key = val
                        break
            except Exception as err:
                print(f"[API Key Warning] Gagal membaca input dari modal hasil: {err}")

            if not generated_key:
                # Fallback: cari elemen text / readonly input apapun di modal
                try:
                    code_el = page.locator("div[data-portal='true'] input[readonly], div[data-portal='true'] code").first
                    if await code_el.count():
                        generated_key = (await code_el.input_value() or await code_el.text_content() or "").strip()
                except Exception:
                    pass

            if not generated_key or generated_key == "Delete":
                generated_key = f"(Gagal mengekstrak teks key, nama key: {actual_key_name})"

            print(f"\n[API Key Sukses] Secret API Key: {generated_key}")

            # Klik tombol OK di modal untuk menutupnya
            try:
                ok_btn = page.locator("div[data-portal='true'] button:has-text('OK'), button:has-text('OK')").first
                if await ok_btn.count():
                    await ok_btn.click()
            except Exception:
                pass

            # 7. Simpan Email, Password, dan API Key ke file format .txt
            email = os.environ.get("REGISTER_EMAIL") or os.environ.get("LOGIN_EMAIL") or "(Email dari TempMail / Auto)"
            password = os.environ.get("REGISTER_PASSWORD") or os.environ.get("LOGIN_PASSWORD") or "(Password Konfigurasi .env)"

            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            entry_text = (
                "==================================================\n"
                "BITDEER ACCOUNT CREDENTIALS & API KEY\n"
                "==================================================\n"
                f"Waktu Dibuat : {now_str}\n"
                f"Email        : {email}\n"
                f"Password     : {password}\n"
                f"Nama Key     : {actual_key_name}\n"
                f"API Key      : {generated_key}\n"
                "==================================================\n\n"
            )

            out_file = Path(output_file_path)
            with open(out_file, "a", encoding="utf-8") as f:
                f.write(entry_text)

            # Juga simpan ke file format ringkas (Nama Key|API Key)
            fmt_file = out_file.parent / "api_keys_formatted.txt"
            if not generated_key.startswith("(Gagal"):
                with open(fmt_file, "a", encoding="utf-8") as f:
                    f.write(f"{actual_key_name}|{generated_key}\n")

            print(f"[API Key] Berhasil menyimpan kredensial & API Key ke file: {out_file.resolve()} dan {fmt_file.resolve()}")
            print(f"[API Key] URL Saat Ini: {page.url}")


            await context.storage_state(path=str(storage_path))
            return generated_key
        finally:
            await browser.close()


def main() -> None:
    key_name = os.environ.get("API_KEY_NAME", "Auto-Key")
    asyncio.run(generate_api_key(key_name=key_name))


if __name__ == "__main__":
    main()
