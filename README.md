# Bitdeer Login & Register Automation

Otomasi Login dan Registrasi (Sign Up) untuk web Bitdeer menggunakan Python + Playwright.

---

## 🛠️ Setup

```bash
cd ~/Desktop/Ngulik/automation/bitdeer
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/playwright install chromium
cp .env.example .env
```

---

## 🔑 1. Jalankan Otomasi Login

Edit `.env`:
- `LOGIN_EMAIL` = email akun Bitdeer yang terverifikasi
- `LOGIN_PASSWORD` = password akun tersebut

Jalankan script login:
```bash
./.venv/bin/python -m src.login_automation
```

---

## 📝 2. Jalankan Otomasi Registrasi (Sign Up)

Edit `.env`:
- `EMAIL_MODE` = `temp_mail` (otomatis pakai Temp-Mail 1secmail) atau `manual` (pakai email tersendiri & input OTP di konsol).
- `REGISTER_PASSWORD` = password untuk akun baru.

Jalankan script registrasi:
```bash
./.venv/bin/python -m src.register_automation
```

Setelah registrasi berhasil, session cookie akan disimpan di `storage_state.json`.

---

## ⚡ 3. Jalankan Otomasi Generate API Key (Model Studio)

Pastikan file session `storage_state.json` sudah ada (setelah Login/Register), lalu jalankan:

```bash
./.venv/bin/python -m src.generate_api_key
```

Script akan:
1. Membuka `https://www.bitdeer.ai/en/home` menggunakan session yang tersimpan.
2. Mengeklik menu **Model Studio** di sidebar kiri.
3. Membuka tab **API Keys**.
4. Mengeklik **Generate API Key**.
5. Mengisikan nama API Key acak/custom.
6. Mengeklik tombol **Generate** untuk membuat API Key baru.

---

## 🧪 Test Suite

Menjalankan pengujian otomatis:
```bash
./.venv/bin/python -m pytest tests/ -v
```

