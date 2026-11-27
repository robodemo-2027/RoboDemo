"""Portable HTTPS-only provider adapter; service-reported identity is not weight attestation."""

import os
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from .schema import StrictModel

MODEL = "gpt-6-astra"
CACHE_VERSION = "refreward-public-teacher-cache-v1"


class TeacherPolicy(StrictModel):
    policy_version: Literal["refreward-public-https-v1"] = "refreward-public-https-v1"
    logical_model: Literal["gpt-6-astra"] = MODEL
    user_model: Literal["gpt6-astra"] = "gpt6-astra"
    transport: Literal["https_provider"] = "https_provider"
    base_url: str = "https://api.openai.com/v1"
    authentication: Literal["remote_key"] = "remote_key"
    request_model: str = MODEL
    routed_model: str = MODEL
    expected_response_models: list[str] = Field(default_factory=lambda: [MODEL])
    user_accepted_http: Literal[False] = False
    upstream_tls_verified: Literal[True] = True

    @model_validator(mode="after")
    def validate_endpoint(self):
        url = urlsplit(self.base_url)
        if (url.scheme != "https" or not url.hostname or url.username or url.password
                or url.query or url.fragment or not self.request_model
                or self.expected_response_models != [MODEL]):
            raise ValueError("explicit HTTPS endpoint and exact expected teacher identity required")
        return self

    def validate_environment(self):
        inherited = os.environ.get("OPENAI_BASE_URL")
        if inherited and inherited != self.base_url:
            raise ValueError("inherited endpoint differs from explicit teacher configuration")

    def verify_route(self):
        self.validate_endpoint()
        return None


def make_client(policy, key, *, timeout=180):
    import httpx
    from openai import OpenAI
    if type(timeout) not in (int, float) or not 0 < timeout <= 600:
        raise ValueError("request timeout must be bounded to 600 seconds")
    return OpenAI(api_key=key, base_url=policy.base_url, max_retries=0, timeout=timeout,
                  http_client=httpx.Client(trust_env=False, follow_redirects=False, verify=True))
