from __future__ import annotations

import argparse
import asyncio
import os
import time
from pathlib import Path

from src.generate_api_key import generate_api_key
from src.register_automation import _register_async, load_register_config, validate_register_config


async def run_single_registration(index: int, total: int) -> bool:
    print(f"\n==================================================")
    print(f"  [BULK RUNNER] ACCOUN {index}/{total} - MEMULAI REGISTRASI")
    print(f"==================================================")
    
    config = load_register_config()
    storage_state_path = f"storage_state_{index}.json"
    
    from dataclasses import replace
    # Custom config for this loop iteration (non-blocking in bulk mode)
    base_cfg = load_register_config()
    iter_config = replace(base_cfg, manual_verification=False)
    
    try:
        # 1. Run Registration & OTP
        await _register_async(iter_config)
        
        # 2. Run API Key Generation
        print(f"\n[BULK RUNNER] Account {index}/{total}: Memulai Generate API Key...")
        key = await generate_api_key(
            key_name=f"Auto-Key-{index}",
            storage_state_path=iter_config.storage_state_path,
            headless=iter_config.headless,
        )
        print(f"[BULK RUNNER] ✓ Account {index}/{total} BERHASIL Selesai! (API Key: {key})")
        return True
    except Exception as e:
        print(f"[BULK RUNNER Error] Account {index}/{total} Gagal: {e}")
        return False


async def run_loop(target_count: int, delay_between: float = 3.0) -> None:
    print(f"🚀 [BULK RUNNER] MEMULAI BOT OTOMATIS BERKELANJUTAN ({target_count} AKUN)")
    success_count = 0

    for i in range(1, target_count + 1):
        success = await run_single_registration(i, target_count)
        if success:
            success_count += 1
            
        if i < target_count:
            print(f"\n[BULK RUNNER] Menunggu {delay_between} detik sebelum lanjut ke akun berikutnya...")
            await asyncio.sleep(delay_between)

    print(f"\n==================================================")
    print(f"  [BULK RUNNER SUMMARY] Selesai!")
    print(f"  Berhasil: {success_count}/{target_count} akun")
    print(f"==================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bitdeer Auto Bulk Registration & API Key Generator")
    parser.add_argument("--count", "-c", type=int, default=5, help="Jumlah akun yang ingin dibuat (default: 5)")
    parser.add_argument("--delay", "-d", type=float, default=3.0, help="Delay antarakun dalam detik (default: 3.0)")
    args = parser.parse_args()

    asyncio.run(run_loop(target_count=args.count, delay_between=args.delay))


if __name__ == "__main__":
    main()
