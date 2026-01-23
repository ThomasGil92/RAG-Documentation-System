"""Small validation helpers.
 
 This module currently focuses on URL safety:
 - we only allow http/https,
 - we restrict crawling/indexing to an allow-list of domains.
 
 Students: allow-lists are important for security. Without them, a crawler can
 be abused to fetch internal resources or unexpected websites.
 """

from urllib.parse import urlparse
from typing import List
import logging

logger = logging.getLogger(__name__)


def validate_url(url: str, allowed_domains: List[str]) -> bool:
    """Return True if `url` is http(s) and its hostname ends with an allowed domain."""
    try:
        parsed = urlparse(url)
        is_valid = parsed.scheme in ["http", "https"] and any(
            parsed.netloc.endswith(domain) for domain in allowed_domains
        )
        if not is_valid:
            logger.warning(f"URL rejected: {url} (domain not in allowed list)")
        return is_valid
    except Exception as e:
        logger.error(f"Error validating URL {url}: {str(e)}")
        return False
