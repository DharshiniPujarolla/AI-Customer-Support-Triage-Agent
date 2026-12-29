
import os
import re
import time


import httpx
from google.genai import errors, types
from pydantic import ValidationError


from schemas import ClassificationResult
from logger_config import logger

MODEL_NAME = "gemini-3.5-flash-lite"
REQUEST_TIMEOUT_MS = 15000
MAX_RETRIES = 2
BASE_RETRY_DELAY_SECONDS = 0.5
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def redact_sensitive_text(text: str) -> str:
    """Mask API keys and bearer tokens so credentials never appear in output."""
    if not text:
        return ""

    sanitized = str(text)
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        secret = os.getenv(env_var)
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")

    sanitized = re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "[REDACTED]", sanitized)
    sanitized = re.sub(
        r"([?&](?:key|api_key)=)[^&\s'\"]+",
        r"\1[REDACTED]",
        sanitized,
        flags=re.IGNORECASE,
    )
    sanitized = re.sub(
        r"((?:x-goog-api-key|authorization)\s*[:=]\s*(?:Bearer\s+)?)[^\s,'\";]+",
        r"\1[REDACTED]",
        sanitized,
        flags=re.IGNORECASE,
    )
    sanitized = re.sub(
        r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*",
        r"\1[REDACTED]",
        sanitized,
        flags=re.IGNORECASE,
    )
    return sanitized


def is_retryable_gemini_error(exc: Exception) -> bool:
    """Return True only for transient network, timeout, rate-limit, or 5xx errors."""
    if isinstance(exc, errors.ServerError):
        return True

    if isinstance(exc, errors.ClientError):
        status_code = getattr(exc, "code", None)
        status_name = str(getattr(exc, "status", "") or "").upper()
        return status_code in RETRYABLE_STATUS_CODES or status_name == "RESOURCE_EXHAUSTED"

    if isinstance(exc, errors.APIError):
        status_code = getattr(exc, "code", None)
        return status_code in RETRYABLE_STATUS_CODES

    if isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True

    return False


def sanitize_error_message(exc: Exception) -> str:
    """Convert exceptions into clear user-safe messages without credential leaks."""
    if isinstance(exc, errors.ClientError):
        status_code = getattr(exc, "code", None)
        status_name = str(getattr(exc, "status", "") or "").upper()
        raw_message = str(getattr(exc, "message", "") or "").lower()

        if (
            status_code in (401, 403)
            or status_name in ("UNAUTHENTICATED", "PERMISSION_DENIED")
            or "api key" in raw_message
            or "api_key_invalid" in raw_message
        ):
            return "Gemini authentication failed. Please check your API key configuration."
        if status_code == 429 or status_name == "RESOURCE_EXHAUSTED":
            return "Gemini API rate limit exceeded. Please try again later."
        if status_code == 408:
            return "Gemini API request timed out. Please try again later."
        return f"Gemini API rejected the request (status {status_code})."

    if isinstance(exc, errors.ServerError):
        status_code = getattr(exc, "code", None)
        return (
            f"Gemini API is temporarily unavailable (server error {status_code}). "
            "Please try again later."
        )

    if isinstance(exc, errors.APIError):
        status_code = getattr(exc, "code", None)
        return f"Gemini API request failed (status {status_code})."

    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return "Gemini API request timed out. Please try again later."

    if isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError, ConnectionError)):
        return "Network error while contacting Gemini API. Please check your connection and try again."

    if isinstance(exc, httpx.HTTPError):
        return "HTTP error while contacting Gemini API."

    return redact_sensitive_text(str(exc)) or "An unexpected error occurred."



def call_gemini_with_retry(
    operation,
    max_retries: int = MAX_RETRIES,
    base_delay: float = BASE_RETRY_DELAY_SECONDS,
):
    """Execute a Gemini API call with bounded exponential backoff."""

    for attempt in range(max_retries + 1):
        try:
            result = operation()

            if attempt > 0:
                logger.info(
                    "Gemini request succeeded after %s retries.",
                    attempt
                )

            return result

        except Exception as exc:
            if not is_retryable_gemini_error(exc):
                logger.error(
                    "Gemini request failed with non-retryable error: %s",
                    type(exc).__name__
                )

                if isinstance(
                    exc,
                    (
                        errors.APIError,
                        httpx.HTTPError,
                        TimeoutError,
                        ConnectionError,
                    ),
                ):
                    raise RuntimeError(
                        sanitize_error_message(exc)
                    ) from exc

                raise

            if attempt >= max_retries:
                logger.error(
                    "Gemini request failed after %s retries: %s",
                    max_retries,
                    type(exc).__name__
                )
                raise RuntimeError(
                    sanitize_error_message(exc)
                ) from exc

            delay = base_delay * (2 ** attempt)

            logger.warning(
                "Retrying Gemini request. Attempt %s/%s. Delay: %s seconds. Error: %s",
                attempt + 1,
                max_retries,
                delay,
                type(exc).__name__
            )

            time.sleep(delay)



def validate_response_candidates(response, context: str) -> None:
    """Validate that a Gemini response contains candidates and candidate content."""
    if response is None:
        raise ValueError(f"Gemini did not return a response during {context}.")

    if hasattr(response, "candidates"):
        candidates = response.candidates
        if candidates is None:
            raise ValueError(f"Gemini did not return any candidates during {context}.")
        if isinstance(candidates, (list, tuple)):
            if len(candidates) == 0:
                raise ValueError(f"Gemini did not return any candidates during {context}.")
            first_candidate = candidates[0]
            if first_candidate is None or getattr(first_candidate, "content", None) is None:
                raise ValueError(
                    f"Gemini returned a candidate without content during {context}."
                )


def classify_message(client, message):
    if client is None:
        raise ValueError("Gemini client is not initialized.")

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Customer message cannot be empty.")

    prompt = f"""
    You are a customer support classification agent.

    Classify the customer message into exactly one category:

    URGENT:
    Hacked accounts, fraud, stolen payment details,
    unauthorized transactions.

    NORMAL:
    Order status, delivery, returns, refunds,
    replacements.

    LOW:
    Greetings, thank-you messages, positive feedback.

    SPAM:
    Irrelevant promotional or malicious messages.

    Classify according to the customer's intent.
    A genuine report of fraud or hacking is URGENT,
    not SPAM.

    Do not reveal passwords, API keys or payment details.

    Customer message:
    {message}
    """

    response = call_gemini_with_retry(
        lambda: client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ClassificationResult,
                http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
            ),
        )
    )

    validate_response_candidates(response, "classification")

    raw_text = getattr(response, "text", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Gemini returned an empty classification response.")

    try:
        result = ClassificationResult.model_validate_json(raw_text)
    except ValidationError as exc:
        raise ValueError("Gemini returned invalid classification data.") from exc

    return result
