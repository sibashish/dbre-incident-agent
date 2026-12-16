"""Fast unit tests for the Gemini helper's retry rule: no API calls."""
import os

from dotenv import load_dotenv

load_dotenv()  # a real key from .env must win, or the evals that run after these tests would get the fake key
os.environ.setdefault("GEMINI_API_KEY", "unused-in-unit-tests")  # the Gemini client is created at import time

import httpx2  # noqa: E402

from helper.gemini_helper import is_transient_error  # noqa: E402


class FakeApiError(Exception):
    """Stands in for google.genai's APIError, which carries the HTTP status as `code`."""

    def __init__(self, code: int):
        super().__init__(f"HTTP {code}")
        self.code = code


def test_rate_limits_server_errors_and_timeouts_are_transient():
    assert is_transient_error(FakeApiError(429))
    assert is_transient_error(FakeApiError(503))
    assert is_transient_error(httpx2.ReadTimeout("The read operation timed out"))


def test_client_errors_are_not_transient():
    assert not is_transient_error(FakeApiError(400))
    assert not is_transient_error(ValueError("invalid JSON for the response schema"))
