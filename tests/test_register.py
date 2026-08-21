import pytest
from src.email_provider import extract_otp_code
from src.register_automation import RegisterConfig, validate_register_config


def test_extract_otp_code():
    assert extract_otp_code("Your Bitdeer verification code is 849201. Valid for 10 mins.") == "849201"
    assert extract_otp_code("[Bitdeer] 123456 is your registration OTP") == "123456"
    assert extract_otp_code("No code here") is None


def valid_register_config(**overrides):
    data = {
        "app_url": "https://account.bitdeer.com/en/sign_up?service=https%3A%2F%2Fwww.bitdeer.ai%2Fauth",
        "email_mode": "temp_mail",
        "custom_email": "",
        "password": "SecretPassword123!",
        "email_selector": "input[type='email']",
        "password_selector": "input[type='password']",
        "send_code_selector": "button:has-text('Send')",
        "otp_selector": "input[placeholder*='code']",
        "submit_selector": "button[type='submit']",
        "success_url_contains": "bitdeer.ai",
        "timeout_ms": 30_000,
        "headless": False,
        "manual_verification": True,
        "storage_state_path": "storage_state.json",
    }
    data.update(overrides)
    return RegisterConfig(**data)


def test_validate_register_config_accepts_valid_config():
    validate_register_config(valid_register_config())


def test_validate_register_config_requires_email_if_manual():
    config = valid_register_config(email_mode="manual", custom_email="")
    with pytest.raises(ValueError, match="REGISTER_EMAIL"):
        validate_register_config(config)


def test_validate_register_config_rejects_invalid_mode():
    config = valid_register_config(email_mode="invalid_mode")
    with pytest.raises(ValueError, match="EMAIL_MODE"):
        validate_register_config(config)
