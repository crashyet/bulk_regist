from __future__ import annotations

import asyncio
import json
import re
import urllib.request
import urllib.parse
import uuid
from abc import ABC, abstractmethod
from typing import Optional

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}


def extract_otp_code(text: str) -> Optional[str]:
    """Extract a 6-digit verification code from email text or subject."""
    if not text:
        return None
    matches = re.findall(r"\b(\d{6})\b", text)
    if matches:
        return matches[0]
    return None


class EmailProvider(ABC):
    @abstractmethod
    def get_email_address(self) -> str:
        """Return the email address to use for registration."""
        pass

    @abstractmethod
    async def fetch_otp_code(self, timeout_seconds: int = 60) -> str:
        """Fetch or wait for the 6-digit OTP code."""
        pass


class ManualEmailProvider(EmailProvider):
    def __init__(self, email_address: str):
        self.email_address = email_address

    def get_email_address(self) -> str:
        return self.email_address

    async def fetch_otp_code(self, timeout_seconds: int = 60) -> str:
        print(f"\n[Manual OTP] Kode verifikasi dikirim ke: {self.email_address}")
        loop = asyncio.get_event_loop()
        otp = await loop.run_in_executor(
            None, input, "Masukkan 6-digit kode OTP dari email Bitdeer: "
        )
        cleaned = otp.strip()
        if not re.fullmatch(r"\d{6}", cleaned):
            raise ValueError(f"Kode OTP harus 6 digit angka, diterima: '{cleaned}'")
        return cleaned


class DropMailTempProvider(EmailProvider):
    """Temporary email provider using DropMail GraphQL API."""

    def __init__(self):
        self._email: Optional[str] = None
        self._session_id: Optional[str] = None
        self._auth_token = str(uuid.uuid4())[:8]
        self._init_email()

    def _init_email(self) -> None:
        url = f"https://dropmail.me/api/graphql/{self._auth_token}"
        query = "mutation { introduceSession { id expiresAt addresses { address } } }"
        req = urllib.request.Request(
            url,
            data=json.dumps({"query": query}).encode("utf-8"),
            headers={**DEFAULT_HEADERS, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            session = res.get("data", {}).get("introduceSession", {})
            self._session_id = session.get("id")
            addresses = session.get("addresses", [])
            if addresses:
                self._email = addresses[0].get("address")
                return
        raise RuntimeError("DropMail tidak memberikan alamat email.")

    def get_email_address(self) -> str:
        if not self._email:
            raise ValueError("Email DropMail belum terinisialisasi.")
        return self._email

    async def fetch_otp_code(self, timeout_seconds: int = 60) -> str:
        print(f"\n[DropMail] Menunggu OTP di inbox: {self._email}...")
        url = f"https://dropmail.me/api/graphql/{self._auth_token}"
        query = f'query {{ session(id: "{self._session_id}") {{ mails {{ id headerSubject text html }} }} }}'
        start_time = asyncio.get_event_loop().time()

        while (asyncio.get_event_loop().time() - start_time) < timeout_seconds:
            await asyncio.sleep(4)
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps({"query": query}).encode("utf-8"),
                    headers={**DEFAULT_HEADERS, "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    mails = res.get("data", {}).get("session", {}).get("mails", [])
                    for mail in mails:
                        subject = mail.get("headerSubject", "")
                        body = mail.get("text", "") or mail.get("html", "")
                        otp = extract_otp_code(subject) or extract_otp_code(body)
                        if otp:
                            print(f"[DropMail] Kode OTP ditemukan: {otp}")
                            return otp
            except Exception as e:
                print(f"[DropMail] Polling warning: {e}")

        raise TimeoutError(f"OTP tidak diterima dalam {timeout_seconds} detik di DropMail ({self._email})")


class GuerrillaMailTempProvider(EmailProvider):
    """Temporary email provider using Guerrilla Mail API."""

    def __init__(self):
        self._email: Optional[str] = None
        self._sid_token: Optional[str] = None
        self._init_email()

    def _init_email(self) -> None:
        url = "https://api.guerrillamail.com/ajax.php?f=get_email_address"
        req = urllib.request.Request(url, headers=DEFAULT_HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            self._email = data.get("email_addr")
            self._sid_token = data.get("sid_token")
            if self._email and self._sid_token:
                return
        raise RuntimeError("GuerrillaMail tidak memberikan alamat email.")

    def get_email_address(self) -> str:
        if not self._email:
            raise ValueError("Email GuerrillaMail belum terinisialisasi.")
        return self._email

    async def fetch_otp_code(self, timeout_seconds: int = 60) -> str:
        print(f"\n[GuerrillaMail] Menunggu OTP di inbox: {self._email}...")
        start_time = asyncio.get_event_loop().time()

        while (asyncio.get_event_loop().time() - start_time) < timeout_seconds:
            await asyncio.sleep(4)
            try:
                url = f"https://api.guerrillamail.com/ajax.php?f=check_email&sid_token={self._sid_token}&seq=0"
                req = urllib.request.Request(url, headers=DEFAULT_HEADERS)
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    emails = data.get("list", [])
                    for item in emails:
                        subject = item.get("mail_subject", "")
                        excerpt = item.get("mail_excerpt", "")
                        otp = extract_otp_code(subject) or extract_otp_code(excerpt)
                        if otp:
                            print(f"[GuerrillaMail] Kode OTP ditemukan: {otp}")
                            return otp
            except Exception as e:
                print(f"[GuerrillaMail] Polling warning: {e}")

        raise TimeoutError(f"OTP tidak diterima dalam {timeout_seconds} detik di GuerrillaMail ({self._email})")


class SecMailTempProvider(EmailProvider):
    """Temporary email provider using public 1secmail API."""

    def __init__(self):
        self._email: Optional[str] = None
        self._login: Optional[str] = None
        self._domain: Optional[str] = None
        self._init_email()

    def _init_email(self) -> None:
        url = "https://www.1secmail.com/api/v1/?action=genRandomMailbox&count=1"
        req = urllib.request.Request(url, headers=DEFAULT_HEADERS)
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
            if data and isinstance(data, list):
                self._email = data[0]
                self._login, self._domain = self._email.split("@", 1)
                return
        raise RuntimeError("Gagal mendapatkan email sementara dari 1secmail.")

    def get_email_address(self) -> str:
        if not self._email:
            raise ValueError("Email sementara belum terinisialisasi.")
        return self._email

    async def fetch_otp_code(self, timeout_seconds: int = 60) -> str:
        print(f"\n[1secmail] Menunggu OTP di inbox: {self._email}...")
        start_time = asyncio.get_event_loop().time()

        while (asyncio.get_event_loop().time() - start_time) < timeout_seconds:
            await asyncio.sleep(4)
            try:
                list_url = f"https://www.1secmail.com/api/v1/?action=getMessages&login={self._login}&domain={self._domain}"
                req = urllib.request.Request(list_url, headers=DEFAULT_HEADERS)
                with urllib.request.urlopen(req, timeout=10) as resp:
                    messages = json.loads(resp.read().decode("utf-8"))

                for msg in messages:
                    msg_id = msg.get("id")
                    detail_url = f"https://www.1secmail.com/api/v1/?action=readMessage&login={self._login}&domain={self._domain}&id={msg_id}"
                    detail_req = urllib.request.Request(detail_url, headers=DEFAULT_HEADERS)
                    with urllib.request.urlopen(detail_req, timeout=10) as detail_resp:
                        detail = json.loads(detail_resp.read().decode("utf-8"))

                    subject = detail.get("subject", "")
                    body = detail.get("textBody", "") or detail.get("htmlBody", "") or detail.get("body", "")

                    otp = extract_otp_code(subject) or extract_otp_code(body)
                    if otp:
                        print(f"[1secmail] Kode OTP ditemukan: {otp}")
                        return otp
            except Exception as e:
                print(f"[1secmail] Polling warning: {e}")

        raise TimeoutError(f"OTP tidak diterima dalam {timeout_seconds} detik di 1secmail ({self._email})")


class MailTmTempProvider(EmailProvider):
    """Temporary email provider using Mail.tm API."""

    def __init__(self):
        self._email: Optional[str] = None
        self._token: Optional[str] = None
        self._password = str(uuid.uuid4())
        self._init_email()

    def _init_email(self) -> None:
        try:
            # 1. Get available domain
            domain_req = urllib.request.Request("https://api.mail.tm/domains", headers=DEFAULT_HEADERS)
            with urllib.request.urlopen(domain_req, timeout=10) as resp:
                domains_data = json.loads(resp.read().decode("utf-8"))
                members = domains_data.get("hydra:member", [])
                if not members:
                    raise RuntimeError("Tidak ada domain publik di Mail.tm")
                domain = members[0].get("domain")

            # 2. Create random account
            random_username = f"user_{str(uuid.uuid4())[:8]}"
            self._email = f"{random_username}@{domain}"

            acc_payload = json.dumps({"address": self._email, "password": self._password}).encode("utf-8")
            acc_req = urllib.request.Request(
                "https://api.mail.tm/accounts",
                data=acc_payload,
                headers={**DEFAULT_HEADERS, "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(acc_req, timeout=10) as resp:
                pass

            # 3. Get JWT token
            token_req = urllib.request.Request(
                "https://api.mail.tm/token",
                data=acc_payload,
                headers={**DEFAULT_HEADERS, "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(token_req, timeout=10) as resp:
                token_data = json.loads(resp.read().decode("utf-8"))
                self._token = token_data.get("token")
                if self._token:
                    return
        except Exception as e:
            raise RuntimeError(f"Mail.tm init gagal: {e}")

        raise RuntimeError("Gagal membuat akun di Mail.tm")

    def get_email_address(self) -> str:
        if not self._email:
            raise ValueError("Email Mail.tm belum terinisialisasi.")
        return self._email

    async def fetch_otp_code(self, timeout_seconds: int = 120) -> str:
        print(f"\n[Mail.tm] Menunggu OTP di inbox: {self._email}...")
        start_time = asyncio.get_event_loop().time()
        headers = {**DEFAULT_HEADERS, "Authorization": f"Bearer {self._token}"}

        while (asyncio.get_event_loop().time() - start_time) < timeout_seconds:
            await asyncio.sleep(4)
            try:
                msg_req = urllib.request.Request("https://api.mail.tm/messages", headers=headers)
                with urllib.request.urlopen(msg_req, timeout=10) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    messages = data.get("hydra:member", [])

                for msg in messages:
                    msg_id = msg.get("id")
                    detail_req = urllib.request.Request(f"https://api.mail.tm/messages/{msg_id}", headers=headers)
                    with urllib.request.urlopen(detail_req, timeout=10) as detail_resp:
                        detail = json.loads(detail_resp.read().decode("utf-8"))

                    subject = detail.get("subject", "")
                    text_body = detail.get("text", "") or ""
                    html_body = "".join(detail.get("html", [])) if isinstance(detail.get("html"), list) else str(detail.get("html", ""))
                    body = text_body or html_body

                    otp = extract_otp_code(subject) or extract_otp_code(body)
                    if otp:
                        print(f"[Mail.tm] Kode OTP ditemukan: {otp}")
                        return otp
            except Exception as e:
                print(f"[Mail.tm] Polling warning: {e}")

        raise TimeoutError(f"OTP tidak diterima dalam {timeout_seconds} detik di Mail.tm ({self._email})")


class AutoTempMailProvider(EmailProvider):
    """Smart Temp-Mail Provider with multi-service fallback chain."""

    def __init__(self):
        self._active_provider: Optional[EmailProvider] = None
        self._init_best_provider()

    def _init_best_provider(self) -> None:
        providers = [
            ("Mail.tm", MailTmTempProvider),
            ("DropMail", DropMailTempProvider),
            ("GuerrillaMail", GuerrillaMailTempProvider),
            ("1secmail", SecMailTempProvider),
        ]
        for name, provider_cls in providers:
            try:
                provider = provider_cls()
                self._active_provider = provider
                print(f"[TempMail] Berhasil terhubung ke provider: {name} ({provider.get_email_address()})")
                return
            except Exception as err:
                print(f"[TempMail Warning] Provider {name} gagal: {err}")

        print("[TempMail Warning] Semua API temp-mail publik gagal/terblokir. Mengalihkan ke mode manual.")


    def get_email_address(self) -> str:
        if self._active_provider:
            return self._active_provider.get_email_address()
        # Fallback prompt email manual jika semua temp-mail API diblokir
        loop = asyncio.get_event_loop()
        email = input("Masukkan alamat email untuk registrasi Bitdeer: ").strip()
        self._active_provider = ManualEmailProvider(email)
        return self._active_provider.get_email_address()

    async def fetch_otp_code(self, timeout_seconds: int = 60) -> str:
        if self._active_provider:
            return await self._active_provider.fetch_otp_code(timeout_seconds)
        raise RuntimeError("Belum ada email provider yang aktif.")
