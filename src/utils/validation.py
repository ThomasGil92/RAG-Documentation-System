from urllib.parse import urlparse
from typing import List
import logging

logger = logging.getLogger(__name__)


def validate_url(url: str, allowed_domains: List[str]) -> bool:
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
