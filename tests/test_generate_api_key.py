import asyncio
import pytest
from src.generate_api_key import generate_api_key


def test_generate_api_key_raises_when_no_storage_state(tmp_path):
    non_existent_path = tmp_path / "non_existent_storage.json"
    with pytest.raises(FileNotFoundError, match="tidak ditemukan"):
        asyncio.run(generate_api_key(storage_state_path=str(non_existent_path)))
