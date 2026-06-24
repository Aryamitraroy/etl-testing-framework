"""API Extractor — pulls data from REST endpoints with retry logic."""

import logging
import time
from typing import Any, Optional
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import pandas as pd

logger = logging.getLogger(__name__)


class APIExtractor:
    """Extracts data from a paginated REST API."""

    DEFAULT_TIMEOUT = 30
    DEFAULT_RETRIES = 3
    DEFAULT_BACKOFF = 0.5

    def __init__(
        self,
        base_url: str,
        headers: Optional[dict] = None,
        timeout: int = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_RETRIES,
    ):
        self.base_url = base_url.rstrip("/")
        self.headers = headers or {}
        self.timeout = timeout
        self.session = self._build_session(max_retries)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self,
        endpoint: str,
        params: Optional[dict] = None,
        page_key: Optional[str] = None,
        data_key: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch data from `endpoint`, handling pagination via `page_key`."""
        url = urljoin(self.base_url + "/", endpoint.lstrip("/"))
        records: list[dict] = []
        page = 1

        while True:
            p = {**(params or {})}
            if page_key:
                p[page_key] = page

            logger.info("GET %s page=%d", url, page)
            response = self.session.get(url, headers=self.headers, params=p, timeout=self.timeout)
            response.raise_for_status()

            payload = response.json()
            batch = payload.get(data_key, payload) if data_key else payload

            if isinstance(batch, list):
                records.extend(batch)
            elif isinstance(batch, dict):
                records.append(batch)

            # Stop if no pagination key or no more pages
            if not page_key or not batch:
                break
            page += 1

        df = pd.DataFrame(records)
        logger.info("Extracted %d records from API", len(df))
        return df

    def health_check(self) -> bool:
        """Return True if the API base URL responds with 2xx."""
        try:
            resp = self.session.get(self.base_url, timeout=5)
            return resp.ok
        except requests.RequestException:
            return False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_session(self, max_retries: int) -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=max_retries,
            backoff_factor=self.DEFAULT_BACKOFF,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session
