"""Web Crawler Module for Documentation Discovery

This module provides functionality to:
1. Discover all documentation pages starting from a base URL
2. Execute JavaScript to find dynamically loaded links
3. Fetch HTML content from discovered pages

The crawling process uses:
- Selenium: For JavaScript execution and dynamic link discovery
- BFS (Breadth-First Search): For systematic page exploration
- Requests: For efficient HTML content fetching
"""

# Selenium enables loading pages with JavaScript execution
# This is crucial for modern documentation sites that use client-side rendering
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager

# Standard tools for URL manipulation
from urllib.parse import urlparse, urljoin

# deque provides efficient BFS queue operations (O(1) append/pop from both ends)
from collections import deque

# requests will be used to fetch the final HTML content
import requests

# sleep allows time for JavaScript to execute and hydrate the page
import time


def discover_pages(start_url, wait_time=1, max_pages=500):
    """Discover all accessible pages whose URLs start with the given prefix.
    
    This function implements a BFS (Breadth-First Search) web crawler that:
    1. Uses Selenium to load pages and execute JavaScript
    2. Extracts all links from each page (including dynamically loaded ones)
    3. Filters links to only include pages within the same domain and prefix
    4. Avoids revisiting pages (cycle detection)
    5. Respects a maximum page limit to prevent infinite loops
    
    Why Selenium?
    - Modern documentation sites often use client-side rendering (React, Next.js, etc.)
    - Static HTML fetching would miss dynamically loaded links
    - Selenium executes JavaScript and waits for page hydration
    
    Args:
        start_url: Starting URL (e.g., https://example.com/docs)
        wait_time: Seconds to wait after page load for JS execution (default: 1)
        max_pages: Safety limit to prevent infinite crawling (default: 500)
        
    Returns:
        list: Sorted list of discovered URLs (deterministic output)
    """

    # Parse the starting URL to extract components
    parsed_start = urlparse(start_url)

    # Extract base domain (e.g., "nextjs.org") for filtering external links
    base_domain = parsed_start.netloc

    # Define strict prefix that all discovered URLs must match (remove trailing slash)
    # Example: "https://nextjs.org/docs" will only match URLs starting with this exact prefix
    base_prefix = start_url.rstrip("/")

    # Set to track visited pages (prevents duplicate processing and infinite loops)
    visited = set()

    # Queue for BFS traversal (FIFO: First In, First Out)
    # Start with the initial URL
    queue = deque([start_url])

    # Configure Chrome in headless mode (no GUI)
    # Headless mode runs the browser without a visible window, ideal for servers
    chrome_options = Options()
    chrome_options.add_argument("--headless")  # Run without GUI
    chrome_options.add_argument("--disable-gpu")  # Disable GPU acceleration (not needed for headless)
    chrome_options.add_argument("--no-sandbox")  # Bypass OS security model (required in some environments)

    # Initialize Chrome WebDriver
    # ChromeDriverManager automatically downloads the correct driver version
    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()), options=chrome_options
    )

    try:
        # BFS Loop: Continue while there are pages to explore
        # and we haven't exceeded the safety limit
        while queue and len(visited) < max_pages:
            # Dequeue the next URL to process (FIFO order)
            current_url = queue.popleft()

            # Skip if already visited (duplicate in queue)
            if current_url in visited:
                continue

            print(f"Discovering: {current_url}")

            # Mark page as visited before processing
            visited.add(current_url)

            try:
                # Load the page (Selenium executes all JavaScript)
                driver.get(current_url)

                # Wait for JavaScript hydration and dynamic content loading
                # This ensures all client-side rendered links are available
                time.sleep(wait_time)
            except Exception:
                # Skip page on network errors, timeouts, or JS errors
                # Continue crawling other pages
                continue

            # Extract all <a> anchor tags from the page
            links = driver.find_elements("tag name", "a")

            for link in links:
                # Get the href attribute value
                href = link.get_attribute("href")

                # Skip empty or invalid links
                if not href:
                    continue

                # Convert relative URLs to absolute URLs
                # Example: "../api" + "https://site.com/docs" -> "https://site.com/api"
                absolute = urljoin(current_url, href)
                parsed = urlparse(absolute)

                # Filter 1: Ignore external links (different domain)
                if parsed.netloc != base_domain:
                    continue

                # Clean the URL by removing:
                # - Query parameters (?key=value)
                # - Fragment identifiers (#section)
                # - Trailing slashes
                # This normalizes URLs to avoid duplicates
                clean_url = (f"{parsed.scheme}://{parsed.netloc}{parsed.path}").rstrip(
                    "/"
                )

                # Filter 2: Strict prefix matching
                # Only include URLs that start with the base prefix
                if not clean_url.startswith(base_prefix):
                    continue

                # Add to queue if not already visited
                # This URL will be processed in a future iteration
                if clean_url not in visited:
                    queue.append(clean_url)

    finally:
        # Clean shutdown of the browser (releases resources)
        # This runs even if an exception occurs
        driver.quit()

    # Return sorted list for deterministic output
    # Sorting ensures consistent results across runs
    return sorted(visited)


def fetch_html_pages(urls, timeout=10):
    """Fetch raw HTML content from a list of URLs using requests.
    
    Why not use Selenium here?
    - Selenium was only needed for link discovery (JavaScript execution)
    - For fetching final HTML, requests is much faster and more efficient
    - We fetch the server-rendered HTML, which is what we'll parse
    
    This function:
    1. Iterates through all discovered URLs
    2. Makes HTTP GET requests to fetch HTML content
    3. Handles network errors gracefully (continues on failure)
    4. Returns a dictionary mapping URLs to their HTML content
    
    Args:
        urls: List of URLs to fetch
        timeout: Request timeout in seconds (default: 10)
        
    Returns:
        dict: Mapping of {url: html_content} for successfully fetched pages
    """

    # Dictionary to store HTML content keyed by URL
    html_pages = {}

    for url in urls:
        print(f"Fetching HTML: {url}")

        try:
            # Make HTTP GET request with timeout
            response = requests.get(url, timeout=timeout)

            # Raise exception if HTTP status is not 2xx (success)
            # This catches 404, 500, etc.
            response.raise_for_status()

            # Store raw HTML content
            html_pages[url] = response.text

        except requests.RequestException as e:
            # Handle network errors, timeouts, HTTP errors
            # Log error but continue processing other URLs
            print(f"Error fetching {url}: {e}")

    return html_pages


if __name__ == "__main__":
    """Example usage demonstrating the two-step crawling process."""
    
    # Starting URL: All discovered pages must start with this prefix
    START_URL = "https://mon-site/doc"

    # Step 1: Discover all pages using Selenium (JavaScript execution)
    # This finds all documentation pages by following links
    pages = discover_pages(START_URL)

    print(f"\n{len(pages)} pages found")
    for p in pages:
        print(p)

    # Step 2: Fetch HTML content using requests (faster, no JS needed)
    # Now we have the URLs, we can efficiently fetch their content
    html_by_url = fetch_html_pages(pages)

    # Example: Display partial HTML content from the first page
    first_url = pages[0]
    print("\nHTML extracted for:", first_url)
    print(html_by_url[first_url][:500])  # First 500 characters
