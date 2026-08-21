import pytest

from src.login_automation import LoginConfig, validate_config


def valid_config(**overrides):
    data = {
        "app_url": "https://account.bitdeer.com/en/sign_in?method=3&service=https%3A%2F%2Fwww.bitdeer.ai%2Fauth",
        "email": "tester@example.com",
        "password": "secret-password",
        "username_selector": "input[type='email']",
        "password_selector": "input[type='password']",
        "submit_selector": "button[type='submit']",
        "success_url_contains": "bitdeer.ai",
        "timeout_ms": 30_000,
        "headless": False,
        "manual_verification": True,
        "storage_state_path": "storage_state.json",
    }
    data.update(overrides)
    return LoginConfig(**data)


def test_validate_config_accepts_valid_bitdeer_config():
    validate_config(valid_config())


@pytest.mark.parametrize("field", ["email", "password"])
def test_validate_config_requires_credentials(field):
    config = valid_config(**{field: ""})

    with pytest.raises(ValueError, match=field):
        validate_config(config)


def test_validate_config_rejects_non_bitdeer_url():
    config = valid_config(app_url="https://example.com/login")

    with pytest.raises(ValueError, match="bitdeer"):
        validate_config(config)
