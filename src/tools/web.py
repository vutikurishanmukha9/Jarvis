"""
Deep Web Research & Encyclopedic Retrieval Tools for Jarvis.
Includes DuckDuckGo Search, Wikipedia Search, and Direct Web URL Scraper.

SECURITY: URL fetching validates schemes, blocks private/internal IPs,
limits response size, and restricts redirect chains.
"""

import ipaddress
import logging
import socket
import time
from contextlib import contextmanager
from typing import List
from urllib.parse import urljoin, urlsplit

import requests
import urllib3
from bs4 import BeautifulSoup
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import BaseTool, tool

from ..execution_context import ExecutionStopped, current_execution, remaining_timeout
from .cleaner import frame_external_text, sanitize_scraped_content, strip_hidden_elements, strip_html_comments

logger = logging.getLogger(__name__)

# Security constants
MAX_RESPONSE_BYTES = 500_000  # 500 KB
MAX_REDIRECTS = 3
ALLOWED_SCHEMES = {"http", "https"}

# Private/internal IP ranges that must be blocked (SSRF protection)
BLOCKED_IP_NETWORKS = [
    ipaddress.ip_network("127.0.0.0/8"),  # Loopback
    ipaddress.ip_network("10.0.0.0/8"),  # Private Class A
    ipaddress.ip_network("172.16.0.0/12"),  # Private Class B
    ipaddress.ip_network("192.168.0.0/16"),  # Private Class C
    ipaddress.ip_network("169.254.0.0/16"),  # Link-local
    ipaddress.ip_network("0.0.0.0/8"),  # Unspecified
    ipaddress.ip_network("::1/128"),  # IPv6 loopback
    ipaddress.ip_network("fc00::/7"),  # IPv6 private
    ipaddress.ip_network("fe80::/10"),  # IPv6 link-local
]


def _resolve_public_url(url: str):
    parsed = urlsplit(url)
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise ValueError(f"Blocked URL scheme '{parsed.scheme}://'. Only HTTP and HTTPS are allowed.")

    hostname = parsed.hostname
    if not hostname or parsed.username is not None or parsed.password is not None:
        raise ValueError("URL requires a hostname and must not contain credentials.")
    hostname = hostname.encode("idna").decode("ascii")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    try:
        addr_infos = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError(f"DNS resolution failed for hostname: '{hostname}'") from exc
    addresses = []
    for _, _, _, _, sockaddr in addr_infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if not ip.is_global or ip.is_multicast or any(ip in network for network in BLOCKED_IP_NETWORKS):
            raise ValueError(f"Blocked: URL '{hostname}' resolves to a private/internal IP or non-public address.")
        addresses.append(str(ip))
    if not addresses:
        raise ValueError("No public address was returned for the URL.")
    return parsed, hostname, port, list(dict.fromkeys(addresses))


def _validate_url(url: str) -> str:
    try:
        _resolve_public_url(url)
    except ValueError as exc:
        return str(exc)
    return ""


@contextmanager
def _public_response(parsed, hostname, port, addresses, headers, budget):
    host_header = f"[{hostname}]" if ":" in hostname else hostname
    if parsed.port is not None:
        host_header = f"{host_header}:{port}"
    request_headers = {**headers, "Host": host_header, "Accept-Encoding": "identity"}
    target = parsed.path or "/"
    if parsed.query:
        target += f"?{parsed.query}"
    response = None
    last_connection_error = None
    for address in addresses:
        # Connect to the checked address, while verifying the original certificate hostname.
        if parsed.scheme == "https":
            pool = urllib3.HTTPSConnectionPool(
                address,
                port,
                server_hostname=hostname,
                assert_hostname=hostname,
                cert_reqs="CERT_REQUIRED",
                ca_certs=requests.certs.where(),
            )
        else:
            pool = urllib3.HTTPConnectionPool(address, port)
        try:
            response = pool.urlopen(
                "GET",
                requests.utils.requote_uri(target),
                headers=request_headers,
                retries=False,
                redirect=False,
                preload_content=False,
                timeout=urllib3.Timeout(total=budget(), connect=3, read=3),
            )
        except (urllib3.exceptions.NewConnectionError, urllib3.exceptions.ConnectTimeoutError) as exc:
            last_connection_error = exc
            pool.close()
            continue
        except BaseException:
            pool.close()
            raise
        try:
            yield response
        finally:
            response.close()
            pool.close()
        return
    raise ValueError("Could not connect to a validated public address.") from last_connection_error


def fetch_public_page(url: str, headers: dict) -> tuple[str, str]:
    """Read a bounded public page with a shared redirect and response policy."""
    deadline = time.monotonic() + remaining_timeout(15)

    def budget() -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise requests.Timeout("Web request time limit exceeded.")
        return remaining_timeout(remaining)

    current_url = url
    for redirect_count in range(MAX_REDIRECTS + 1):
        budget()
        parsed, hostname, port, addresses = _resolve_public_url(current_url)
        with _public_response(parsed, hostname, port, addresses, headers, budget) as response:
            if response.status in {301, 302, 303, 307, 308} and response.headers.get("Location"):
                if redirect_count == MAX_REDIRECTS:
                    raise ValueError(f"Too many redirects. Maximum allowed: {MAX_REDIRECTS}.")
                current_url = urljoin(current_url, response.headers["Location"])
                continue
            if not 200 <= response.status < 300:
                raise ValueError(f"Website returned HTTP {response.status}.")
            try:
                content_length = int(response.headers.get("Content-Length") or 0)
            except ValueError:
                content_length = 0
            if content_length > MAX_RESPONSE_BYTES:
                raise ValueError(f"Response too large. Maximum allowed: {MAX_RESPONSE_BYTES // 1024}KB.")
            content = bytearray()
            for chunk in response.stream(16_384, decode_content=True):
                budget()
                content.extend(chunk)
                if len(content) > MAX_RESPONSE_BYTES:
                    raise ValueError(f"Response exceeded {MAX_RESPONSE_BYTES // 1024}KB.")
            encoding = requests.utils.get_encoding_from_headers(response.headers) or "utf-8"
            return content.decode(encoding, errors="replace"), current_url

    raise ValueError("Redirect handling failed unexpectedly.")


@tool
def wikipedia_lookup(query: str) -> str:
    """
    Search Wikipedia for encyclopedic knowledge, background summaries,
    historical facts, biographies, scientific concepts, and structured information.

    Args:
        query: The search term or subject.
    """
    try:
        import wikipedia

        # Search for page titles
        search_results = wikipedia.search(query, results=3)
        if not search_results:
            return f"No Wikipedia articles found for '{query}'."

        # Fetch summary of best match
        best_title = search_results[0]
        page = wikipedia.page(best_title, auto_suggest=False)
        summary = wikipedia.summary(best_title, sentences=5, auto_suggest=False)

        output = f"=== Wikipedia: {page.title} ===\nURL: {page.url}\n\n{summary}\n"
        if len(search_results) > 1:
            output += f"\nRelated Topics: {', '.join(search_results[1:])}"
        return frame_external_text(output)
    except ExecutionStopped:
        raise
    except Exception as e:
        logger.warning(f"Wikipedia lookup error: {str(e)}")
        return f"Wikipedia lookup error for '{query}': {str(e)}"


@tool
def read_webpage_content(url: str) -> str:
    """
    Fetch and read the full text content from a specific web URL or article link.
    Useful when a web search returns an interesting link and full details are required.

    Security: Only HTTP/HTTPS URLs are allowed. Private/internal IPs are blocked.
    Response size is capped at 500KB with a maximum of 3 redirects.

    Args:
        url: Complete HTTP or HTTPS web address.
    """
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        text, url = fetch_public_page(url, headers)

        soup = BeautifulSoup(text, "html.parser")
        title = soup.title.string.strip() if soup.title and soup.title.string else url
        sanitized_content = sanitize_scraped_content(text, max_length=4000)

        return frame_external_text(f"=== Web Page: {title} ===\nURL: {url}\n\n{sanitized_content}", 4500)
    except ExecutionStopped:
        raise
    except Exception as e:
        logger.error(f"Error fetching URL {url}: {str(e)}")
        return f"Failed to retrieve web page from '{url}': {str(e)}"


# ==============================================================================
# 3-TIER WEB INTELLIGENCE MATRIX (Scrapling, Crawl4AI, Firecrawl)
# ==============================================================================


@tool
def scrape_web_adaptive(url: str, css_selector: str = "body") -> str:
    """
    Tier 1 Web Intelligence: Adaptive, resilient web scraper powered by Scrapling.
    Survives subtle website HTML/CSS redesigns and extracts elements cleanly.
    Bypasses anti-bot challenges and extracts structured text.

    Security: Validates scheme (HTTP/HTTPS only) and blocks private/internal IPs.

    Args:
        url: Complete HTTP or HTTPS target webpage URL.
        css_selector: Target CSS selector to extract (default 'body', e.g. 'article', '.content', 'main').
    """
    validation_err = _validate_url(url)
    if validation_err:
        return f"[Security Blocked] {validation_err}"

    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        html_text, url = fetch_public_page(url, headers)
        soup = BeautifulSoup(html_text, "html.parser")
        page_title = soup.title.string.strip() if soup.title and soup.title.string else url

        # Attempt Scrapling adaptive parsing
        extracted_text = ""
        engine_used = "Scrapling Adaptive Parser"
        try:
            import sys
            from pathlib import Path

            project_root = Path(__file__).resolve().parent.parent.parent
            scrapling_path = project_root / "scrapling"
            if str(scrapling_path) not in sys.path:
                sys.path.insert(0, str(scrapling_path))

            from scrapling.parser import Adaptor

            strip_html_comments(soup)
            strip_hidden_elements(soup)
            doc = Adaptor(str(soup))
            elements = doc.css(css_selector)
            if elements:
                text_items = [element.get_all_text(strip=True) for element in elements[:25]]
                extracted_text = "\n\n".join(item for item in text_items if item)
        except ExecutionStopped:
            raise
        except Exception as e:
            logger.debug(f"Scrapling parser fallback: {e}")

        # Fallback to sanitized content if selector produced no text
        if not extracted_text:
            extracted_text = sanitize_scraped_content(html_text, max_length=4000)
            engine_used = "Standard Parser Fallback"

        return frame_external_text(
            f"=== Web Page: {page_title} ===\n"
            f"URL: {url}\n"
            f"Engine: {engine_used} (Selector: '{css_selector}')\n\n"
            f"{extracted_text}",
            4500,
        )
    except ExecutionStopped:
        raise
    except Exception as e:
        logger.error(f"scrape_web_adaptive error for {url}: {e}")
        return f"Failed to scrape webpage '{url}': {str(e)}"


@tool
def crawl_web_dynamic(url: str, css_selector: str = "") -> str:
    """
    Tier 2 Web Intelligence: Dynamic JS-hydrated web crawler powered by Crawl4AI.
    Renders client-side dynamic content (React, Vue, Next.js, Angular, SPAs)
    and extracts noise-pruned, LLM-optimized fit-markdown.

    Security: Validates scheme (HTTP/HTTPS only) and blocks private/internal IPs.

    Args:
        url: Complete HTTP or HTTPS web address.
        css_selector: Optional CSS selector to focus extraction on a specific container.
    """
    if current_execution().owner != "local" or current_execution().workspace is not None:
        return scrape_web_adaptive.func(url, css_selector or "body")
    validation_err = _validate_url(url)
    if validation_err:
        return f"[Security Blocked] {validation_err}"

    try:
        import asyncio
        import sys
        from pathlib import Path

        project_root = Path(__file__).resolve().parent.parent.parent
        crawl_path = project_root / "webcrawl"
        if str(crawl_path) not in sys.path:
            sys.path.insert(0, str(crawl_path))

        # Try Crawl4AI AsyncWebCrawler
        try:
            from crawl4ai import AsyncWebCrawler, CacheMode, CrawlerRunConfig

            async def _run_crawl():
                config = CrawlerRunConfig(
                    cache_mode=CacheMode.BYPASS,
                    word_count_threshold=15,
                    css_selector=css_selector if css_selector else None,
                    magic=True,
                    page_timeout=25000,
                )
                async with AsyncWebCrawler(verbose=False) as crawler:
                    res = await crawler.arun(url=url, config=config)
                    if res.success:
                        return res.markdown.fit_markdown or res.markdown.raw_markdown
                    return None

            try:
                loop = asyncio.get_event_loop()
            except ExecutionStopped:
                raise
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

            if loop.is_running():
                import nest_asyncio

                nest_asyncio.apply()

            markdown_res = loop.run_until_complete(_run_crawl())
            if markdown_res:
                return frame_external_text(
                    f"=== Dynamic Web Page: {url} ===\n"
                    f"Engine: Crawl4AI (JS Hydrated + Fit-Markdown)\n\n"
                    + sanitize_scraped_content(markdown_res, max_length=4500),
                    4750,
                )
        except ExecutionStopped:
            raise
        except Exception as c_err:
            logger.debug(f"Crawl4AI execution fallback: {c_err}")

        # Fallback to standard safe reader if Crawl4AI browser environment is not initialized
        return read_webpage_content.func(url)
    except ExecutionStopped:
        raise
    except Exception as e:
        logger.error(f"crawl_web_dynamic error for {url}: {e}")
        return f"Failed to crawl dynamic webpage '{url}': {str(e)}"


@tool
def map_website_urls(root_url: str, search_query: str = "") -> str:
    """
    Tier 3 Web Intelligence: Enterprise domain URL mapper powered by Firecrawl.
    Rapidly discovers all sitemap and internal page links on a target website in seconds,
    filtering for relevant pages so you can selectively read exact content without blind crawling.

    Security: Validates scheme (HTTP/HTTPS only) and blocks private/internal IPs.

    Args:
        root_url: The root domain or documentation home URL (e.g. 'https://docs.python.org').
        search_query: Optional keyword to filter discovered URLs (e.g. 'asyncio', 'distributed', 'pricing').
    """
    validation_err = _validate_url(root_url)
    if validation_err:
        return f"[Security Blocked] {validation_err}"

    try:
        import os
        from urllib.parse import urljoin, urlparse

        import httpx

        # 1. Check if Firecrawl API key is present
        api_key = os.environ.get("FIRECRAWL_API_KEY")
        if api_key and current_execution().owner == "local":
            try:
                endpoint = os.environ.get("FIRECRAWL_BASE_URL", "https://api.firecrawl.dev/v1/map")
                headers = {"Authorization": f"Bearer {api_key}"}
                payload = {"url": root_url, "search": search_query}
                with httpx.Client(timeout=remaining_timeout(20)) as client:
                    resp = client.post(endpoint, json=payload, headers=headers)
                    data = resp.json()
                if data.get("success"):
                    links = data.get("links", [])[:30]
                    formatted = "\n".join(f"- {link}" for link in links)
                    return frame_external_text(
                        f"=== Firecrawl Domain Map for {root_url} ===\n"
                        f"Search Filter: '{search_query}' | Discovered: {len(links)} URLs\n\n" + formatted
                    )
            except ExecutionStopped:
                raise
            except Exception as f_err:
                logger.debug(f"Firecrawl API error: {f_err}, using native sitemapper fallback")

        # 2. Resilient Native Sitemapper Engine
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        html_text, root_url = fetch_public_page(root_url, headers)
        soup = BeautifulSoup(html_text, "html.parser")
        parsed_root = urlparse(root_url)
        base_domain = parsed_root.netloc.lower()

        discovered_links = set()
        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"].strip()
            if href.startswith(("#", "javascript:", "mailto:", "tel:")):
                continue
            full_url = urljoin(root_url, href)
            parsed_full = urlparse(full_url)
            if parsed_full.netloc.lower() == base_domain and parsed_full.scheme in {"http", "https"}:
                if (
                    not search_query
                    or search_query.lower() in full_url.lower()
                    or search_query.lower() in a_tag.get_text(" ", strip=True).lower()
                ):
                    discovered_links.add(full_url)

        sorted_links = sorted(list(discovered_links))[:30]
        if not sorted_links:
            return f"No matching URLs found on '{root_url}' matching filter '{search_query}'."

        formatted_links = "\n".join(f"- {link}" for link in sorted_links)
        return frame_external_text(
            f"=== Firecrawl Sitemapper: {root_url} ===\n"
            f"Filter: '{search_query or 'All'}' | Discovered URLs ({len(sorted_links)}):\n\n"
            f"{formatted_links}\n\n"
            f"Tip: Use read_webpage_content or crawl_web_dynamic on any of the URLs above."
        )
    except ExecutionStopped:
        raise
    except Exception as e:
        logger.error(f"map_website_urls error for {root_url}: {e}")
        return f"Failed to map URLs for '{root_url}': {str(e)}"


@tool
def duckduckgo_search(query: str) -> str:
    """Search public web results for current information."""
    remaining_timeout(30)
    result = DuckDuckGoSearchRun().invoke({"query": query})
    return frame_external_text(str(result))


def get_web_tools() -> List[BaseTool]:
    """Retrieve the expanded 3-Tier suite of web research and intelligence tools."""
    return [
        duckduckgo_search,
        wikipedia_lookup,
        read_webpage_content,
        scrape_web_adaptive,
        crawl_web_dynamic,
        map_website_urls,
    ]
