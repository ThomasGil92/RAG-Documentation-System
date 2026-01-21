from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from urllib.parse import urlparse, urljoin
from collections import deque
import time


def discover_pages(start_url: str, wait_time: int = 1, max_pages: int = 500) -> list[str]:
    parsed_start = urlparse(start_url)
    base_domain = parsed_start.netloc
    base_prefix = start_url.rstrip("/")
    
    visited = set()
    queue = deque([start_url])
    
    chrome_options = Options()
    chrome_options.add_argument("--headless")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--no-sandbox")
    
    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()), options=chrome_options
    )
    
    try:
        while queue and len(visited) < max_pages:
            current_url = queue.popleft()
            
            if current_url in visited:
                continue
            
            print(f"Discovering: {current_url}")
            visited.add(current_url)
            
            try:
                driver.get(current_url)
                time.sleep(wait_time)
            except Exception:
                continue
            
            links = driver.find_elements("tag name", "a")
            
            for link in links:
                href = link.get_attribute("href")
                
                if not href:
                    continue
                
                absolute = urljoin(current_url, href)
                parsed = urlparse(absolute)
                
                if parsed.netloc != base_domain:
                    continue
                
                clean_url = (f"{parsed.scheme}://{parsed.netloc}{parsed.path}").rstrip("/")
                
                if not clean_url.startswith(base_prefix):
                    continue
                
                if clean_url not in visited:
                    queue.append(clean_url)
    
    finally:
        driver.quit()
    
    return sorted(visited)
