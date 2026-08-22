import asyncio
from playwright.async_api import async_playwright
from geetest_cv_solver import solve_geetest_cv_playwright


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        page = await browser.new_page()

        print("Navigating to target page...")
        await page.goto("https://account.bitdeer.com/en/sign_up")

        # Trigger captcha by filling email & clicking send code
        await page.fill("input[type='email']", "demo_user@example.com")
        await page.click("button:has-text('Send'), button:has-text('Send Code')")

        print("Solving GeeTest v4 Icon CAPTCHA with pure OpenCV...")
        success = await solve_geetest_cv_playwright(page, timeout_seconds=30)
        
        if success:
            print("✓ GeeTest CAPTCHA bypassed successfully!")
        else:
            print("✗ Failed to solve CAPTCHA.")

        await browser.close()

if __name__ == "__main__":
    asyncio.run(main())
