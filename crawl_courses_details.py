import json
import re
import asyncio
from urllib.parse import urljoin, urlencode, urlparse, parse_qsl, urlunparse, quote
import aiohttp
import xml.etree.ElementTree as ET

from crawl4ai import (
    AsyncWebCrawler,
    CrawlerRunConfig,
    CacheMode,
    JsonCssExtractionStrategy,
    VirtualScrollConfig,
)
from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy

# ===== Deep crawling imports (crawl4ai >= 0.6/0.7.x) =====
from crawl4ai.deep_crawling import BestFirstCrawlingStrategy
from crawl4ai.deep_crawling.filters import FilterChain, DomainFilter, URLPatternFilter, ContentTypeFilter
from crawl4ai.deep_crawling.scorers import KeywordRelevanceScorer

# ============================ CONFIG ============================
SEARCH_BASE = "https://ocw.mit.edu/search/"
SITEMAP_COURSE_URLS: list[str] | None = None

# --- watchdogs/timeouts to prevent getting stuck ---
STREAM_WATCHDOG_SECS = 90        # cap for any arun_many(...) stream
COURSE_WATCHDOG_SECS = 240       # hard cap per course detail crawl
SESSION_WATCHDOG_SECS = 90       # cap per robust session upgrade (↑ from 45)

# Deep-crawl knobs (per course)
DEEP_MAX_DEPTH = 2
DEEP_MAX_PAGES = 60
SESSION_KEYWORDS = [
    "lecture", "video", "session", "recitation", "class",
    "notes", "slides", "readings", "materials", "lab"
]

# --- paging/scroll knobs ---
SCROLL_PASSES_PER_PAGE = 4        # multiple short scroll rounds per page
SCROLL_COUNT = 320                # steps per virtual scroll
NO_GROWTH_ROUNDS_LIMIT = 5
MANUAL_PAGE_MAX = 120             # hard cap for ?page=N guessing
STRICT_MATCH_COUNT = True         # try to reach the facet count for each dept

# ----------------------------- utils -----------------------------
def abs_url(href: str) -> str:
    if not href:
        return ""
    if href.startswith("http"):
        return href
    if href.startswith("/"):
        return urljoin("https://ocw.mit.edu", href)
    return urljoin("https://ocw.mit.edu/", href)

def parse_int(s: str) -> int:
    digits = "".join(ch for ch in (s or "") if ch.isdigit())
    try:
        return int(digits) if digits else 0
    except Exception:
        return 0

def _nav_error(msg: str) -> bool:
    m = (msg or "").lower()
    return ("page.content" in m and "navigating" in m) or ("changing the content" in m)

async def safe_arun(crawler: AsyncWebCrawler, url: str, cfg: CrawlerRunConfig, retries: int = 2):
    last = None
    for attempt in range(1, retries + 2):
        res = await crawler.arun(url, config=cfg)
        if res.success:
            return res
        last = res
        if _nav_error(getattr(res, "error_message", "") or ""):
            await asyncio.sleep(0.7 * attempt)
            continue
        break
    return last

# Hard timeout wrapper
async def with_timeout(coro, timeout_sec: int, default, label: str = ""):
    try:
        return await asyncio.wait_for(coro, timeout=timeout_sec)
    except asyncio.TimeoutError:
        if label:
            print(f"    ↪ watchdog: '{label}' exceeded {timeout_sec}s — skipping.")
        return default

def slugify_dept(name: str) -> str:
    s = (name or "").lower()
    s = s.replace("&", "and").replace("/", " ")
    s = "".join(ch if (ch.isalnum() or ch in " -_") else " " for ch in s)
    s = s.replace("_", " ")
    return "-".join(part for part in s.split() if part)

def to_course_root(u: str) -> str:
    """
    Convert any /courses/.../pages/... or /resources/... URL to its course ROOT.
    Handles:
      - /courses/<dept-slug>/<course-slug>/...
      - /courses/<course-slug>/...
    """
    try:
        p = urlparse(u)
        parts = [s for s in p.path.split('/') if s]
        if 'courses' not in parts:
            return u.split('#')[0].split('?')[0]
        i = parts.index('courses') + 1
        if i >= len(parts):
            return f"{p.scheme}://{p.netloc}/courses/"

        first = parts[i]
        # old-style: /courses/<course-slug>/... (course slug has digits)
        if any(ch.isdigit() for ch in first):
            root_parts = parts[:i+1]
        else:
            # dept-style: /courses/<dept-slug>/<course-slug>/...
            if i + 1 < len(parts):
                root_parts = parts[:i+2]
            else:
                root_parts = parts[:i+1]

        path = '/' + '/'.join(root_parts) + '/'
        return f"{p.scheme}://{p.netloc}{path}"
    except Exception:
        return u.split('#')[0].split('?')[0]

def prettify_syllabus_text(txt: str) -> str:
    """
    Keep original content but ensure it's readable:
      - normalize CRLF
      - trim trailing spaces
      - collapse 3+ blank lines -> 1 blank line
    """
    if not txt:
        return ""
    txt = txt.replace("\r", "")
    lines = [ln.rstrip() for ln in txt.split("\n")]
    out = []
    blank = False
    for ln in lines:
        if ln.strip() == "":
            if not blank:
                out.append("")   # keep a single blank line
                blank = True
        else:
            out.append(ln)
            blank = False
    return "\n".join(out)

# ----------------------------- selectors/schemas -----------------------------
WAIT_FOR_ARTICLE = "css:article[aria-labelledby^='search-result-']"

DEPT_SCHEMA = {
    "name": "Departments",
    "baseSelector": "div.facet-visible",
    "fields": [
        {"name": "name",  "selector": ".facet-label-div label.facet-key div", "type": "text"},
        {"name": "value", "selector": "input[name='department_name']", "type": "attribute", "attribute": "value"},
        {"name": "count", "selector": ".facet-label-div .facet-count", "type": "text"},
    ]
}

# Primary card selector
ARTICLE_CARD_SCHEMA = {
    "name": "Cards-Article",
    "baseSelector": "article[aria-labelledby^='search-result-'][aria-labelledby$='-title']",
    "fields": [
        {"name": "course_name", "selector": ".lr-row.course-title span[id^='search-result-'][id$='-title']", "type": "text"},
        {"name": "course_url",  "selector": ".lr-row.course-title a", "type": "attribute", "attribute": "href"},
        {"name": "level",       "selector": ".resource-type", "type": "text"},
    ],
}
# Fallback schemas for slightly different card markups
CARDS_FALLBACK_A = {
    "name": "Cards-FallbackA",
    "baseSelector": "[aria-label='OpenCourseWare Search Results'] .card-contents, article.card, section[role='feed'] article",
    "fields": [
        {"name": "course_name", "selector": ".lr-row.course-title span[id^='search-result-'][id$='-title'], h3 a, h2 a, h3, h2, a", "type": "text"},
        {"name": "course_url",  "selector": ".lr-row.course-title a, h3 a, h2 a, a", "type": "attribute", "attribute": "href"},
        {"name": "level",       "selector": ".resource-type, .course-level, .metadata .level, .course-info .level", "type": "text"},
    ],
}
CARDS_FALLBACK_B = {
    "name": "Cards-FallbackB",
    "baseSelector": "main, [role='main']",
    "fields": [
        {"name": "course_name", "selector": "article h3 a, article h2 a, .course-title a, .card-contents a, h3 a, h2 a", "type": "text"},
        {"name": "course_url",  "selector": "article h3 a, article h2 a, .course-title a, .card-contents a, h3 a, h2 a", "type": "attribute", "attribute": "href"},
        {"name": "level",       "selector": ".resource-type, .course-level, .metadata .level, .course-info .level", "type": "text"},
    ],
}
COURSE_CARD_SCHEMAS = [ARTICLE_CARD_SCHEMA, CARDS_FALLBACK_A, CARDS_FALLBACK_B]

NEXT_LINK_SCHEMA = {
    "name": "Pagination Next",
    "baseSelector": "html",
    "fields": [
        {"name": "next_rel",  "selector": "a[rel='next']", "type": "attribute", "attribute": "href"},
        {"name": "next_aria", "selector": "a[aria-label*='Next' i], a[aria-label*='next' i]", "type": "attribute", "attribute": "href"},
        {"name": "next_text", "selector": "nav a, a, button", "type": "text", "all": True},
        {"name": "next_href", "selector": "nav a, a", "type": "attribute", "attribute": "href", "all": True},
    ]
}

COURSE_PAGE_SCHEMA = {
    "name": "Course Page",
    "baseSelector": "html",
    "fields": [
        {"name": "page_title", "selector": "h1, header h1, .course-title, [data-testid='course-title']", "type": "text"},
        {"name": "syllabus_1", "selector": "a[href$='/syllabus']", "type": "attribute", "attribute": "href"},
        {"name": "syllabus_2", "selector": "a[href*='/pages/syllabus']", "type": "attribute", "attribute": "href"},
        {"name": "session_links",
         "selector": "a[href*='lecture'], a[href*='video'], a[href*='session'], a[href*='recitation'], a[href*='class']",
         "type": "nested_list",
         "fields": [{"name": "text", "type": "text"}, {"name": "href", "type": "attribute", "attribute": "href"}]},
        {"name": "notebooks",
         "selector": "a[href$='.ipynb']",
         "type": "nested_list",
         "fields": [{"name": "text", "type": "text"}, {"name": "href", "type": "attribute", "attribute": "href"}]},
    ]
}
COURSE_PAGE_STRATEGY = JsonCssExtractionStrategy(COURSE_PAGE_SCHEMA, verbose=False)

# --- Robust Session schema (videos) ---
SESSION_SCHEMA = {
    "name": "ocw.mit.edu Session (robust)",
    "baseSelector": "html",
    "fields": [
        {"name": "moduleNum",  "selector": "#course-title > div.course-content-parent-title, .course-content-parent-title", "type": "text"},
        {"name": "sessionNum", "selector": "#course-title > h2.pb-1.mb-1, #course-title h2, h2.session-title", "type": "text"},
        {"name": "title",      "selector": "#lecture-topics, #course-title > h2.pb-1.mb-1, h1, h2", "type": "text"},
        {"name": "content_list", "selector": "#course-content-section > ul:nth-of-type(1) li, .course-content-section ul li", "type": "list"},

        {"name": "iframe_src_all", "selector": "iframe", "type": "attribute", "attribute": "src", "all": True},
        {"name": "video_links_all",
         "selector": "a[href*='youtube.com/'], a[href*='youtu.be/'], a[href*='vimeo.com/'], a[href*='archive.org/'], a[href*='video.mit.edu/']",
         "type": "attribute", "attribute": "href", "all": True},
        {"name": "data_youtube_id", "selector": "[data-youtube-id]", "type": "attribute", "attribute": "data-youtube-id", "all": True},
        {"name": "og_video", "selector": "meta[property='og:video'], meta[property='og:video:url'], meta[name='og:video'], meta[name='og:video:url']",
         "type": "attribute", "attribute": "content", "all": True},
        {"name": "jsonld_blocks", "selector": "script[type='application/ld+json']", "type": "text", "all": True},

        {"name": "video_iframe_src_exact",
         "selector": "iframe#video-player-BY__sHZYi7Q-f15c89aa03e91a94cc45f03d64c299ff_youtube_api",
         "type": "attribute", "attribute": "src"},
        {"name": "video_iframe_src_generic",
         "selector": "iframe[src*='youtube.com/embed'], iframe[id$='youtube_api']",
         "type": "attribute", "attribute": "src", "all": True},

        {"name": "video_data_text", "selector": "#course-content-section p, .course-content-section p", "type": "text"},

        {"name": "links", "selector": "a", "type": "nested_list",
         "fields": [{"name": "text", "type": "text"}, {"name": "href", "type": "attribute", "attribute": "href"}]},
    ]
}
SESSION_STRATEGY = JsonCssExtractionStrategy(SESSION_SCHEMA, verbose=False)

# --- FULL SYLLABUS (card-body) ---
SYLLABUS_SCHEMA = {
    "name": "Syllabus Page",
    "baseSelector": "div.overflow-auto > #course-main-content",
    "fields": [
        {"name": "syllabus_html", "selector": "#main-course-section > div.card-body", "type": "html"},
        {"name": "syllabus_text", "selector": "#main-course-section > div.card-body", "type": "text"},
    ]
}
SYLLABUS_STRATEGY = JsonCssExtractionStrategy(SYLLABUS_SCHEMA, verbose=False)

# ----------------------------- dept mapping for prefixes -----------------------------
PREFIX_TO_DEPT = {
    "1":  "Civil and Environmental Engineering",
    "2":  "Mechanical Engineering",
    "3":  "Materials Science and Engineering",
    "4":  "Architecture",
    "5":  "Chemistry",
    "6":  "Electrical Engineering and Computer Science",
    "7":  "Biology",
    "8":  "Physics",
    "9":  "Brain and Cognitive Sciences",
    "10": "Chemical Engineering",
    "11": "Urban Studies and Planning",
    "12": "Earth, Atmospheric and Planetary Sciences",
    "14": "Economics",
    "15": "Sloan School of Management",
    "16": "Aeronautics and Astronautics",
    "17": "Political Science",
    "18": "Mathematics",
    "20": "Biological Engineering",
    "21a": "Anthropology",
    "21g": "Global Studies and Languages",
    "21h": "History",
    "21l": "Literature",
    "21m": "Music and Theater Arts",
    "21w": "Comparative Media Studies/Writing",
    "cms": "Comparative Media Studies/Writing",
    "wgs": "Women and Gender Studies",
    "sts": "Science, Technology, and Society",
    "esd": "Engineering Systems Division",
    "mas": "Media Arts and Sciences",
}

def _norm(s: str) -> str:
    return " ".join((s or "").lower().replace("&", "and").split())

def prefixes_for_dept(dep_name: str) -> list[str]:
    n = _norm(dep_name)
    return [p for p, d in PREFIX_TO_DEPT.items() if _norm(d) == n]

def extract_prefix_from_url(u: str) -> str:
    p = urlparse(u)
    parts = [s for s in p.path.split('/') if s]
    if 'courses' not in parts:
        return ""
    i = parts.index('courses') + 1
    seg = ""
    if i < len(parts):
        seg = parts[i]
    if i + 1 < len(parts) and any(ch.isdigit() for ch in parts[i+1]):
        seg = parts[i+1]
    seg = seg.lower()
    m = re.match(r'([a-z0-9]+)', seg)
    return m.group(1) if m else ""

def url_belongs_to_dept_fast(dep_name: str, u: str) -> bool:
    slug = slugify_dept(dep_name)
    if f"/courses/{slug}/" in u:
        return True
    pref = extract_prefix_from_url(u)
    if not pref:
        return False
    for k in prefixes_for_dept(dep_name):
        if pref == k or (k.isdigit() and pref.startswith(k)):
            return True
    return False

def _dept_match(haystack: str, dep_name: str) -> bool:
    if not haystack or not dep_name:
        return False
    slug = slugify_dept(dep_name)
    h_raw = haystack.lower()
    if slug in h_raw:
        return True
    if "/courses/" in h_raw and f"/courses/{slug}/" in h_raw:
        return True

    def norm(s: str) -> str:
        return " ".join(s.lower().replace("&", "and").replace("/", " ").split())

    h_norm = norm(haystack)
    d_norm = norm(dep_name)
    if d_norm and d_norm in h_norm:
        return True

    for pref in prefixes_for_dept(dep_name):
        if re.search(rf"\b{re.escape(pref)}\b", h_norm):
            return True
        if re.search(rf"/{re.escape(pref)}[-/]", h_raw):
            return True
    return False

# ----------------------------- sitemap backfill (helpers) -----------------------------
COURSE_DEPT_SCHEMA = {
    "name": "Course Depts",
    "baseSelector": "html",
    "fields": [
        {"name": "dept_text", "selector": ".course-info, [data-testid='course-info'], aside, .sidebar, .metadata, .course-metadata", "type": "text"},
        {"name": "dept_links", "selector": "a[href*='department_name='], a[href*='/search/?type=course&department_name='], a[href*='/departments/'], a[href*='/courses/']",
         "type": "nested_list",
         "fields": [{"name": "text", "type": "text"}, {"name": "href", "type": "attribute", "attribute": "href"}]}
    ]
}
COURSE_DEPT_CFG = CrawlerRunConfig(
    cache_mode=CacheMode.BYPASS,
    extraction_strategy=JsonCssExtractionStrategy(COURSE_DEPT_SCHEMA, verbose=False),
    wait_for="css:body",
    wait_for_timeout=15000,
    page_timeout=30000,
    stream=True,
)

# ----------------------------- configs -----------------------------
def _extract_cfg(schema) -> CrawlerRunConfig:
    return CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        extraction_strategy=JsonCssExtractionStrategy(schema, verbose=False),
        wait_for=WAIT_FOR_ARTICLE,
        wait_for_timeout=30000,
        page_timeout=45000,
    )

NEXT_EXTRACT_CFG = CrawlerRunConfig(
    cache_mode=CacheMode.BYPASS,
    extraction_strategy=JsonCssExtractionStrategy(NEXT_LINK_SCHEMA, verbose=False),
    wait_for="css:body",
    wait_for_timeout=15000,
    page_timeout=30000,
)

# ----------------------------- discovery -----------------------------
async def discover_departments():
    extraction = JsonCssExtractionStrategy(DEPT_SCHEMA, verbose=False)
    cfg = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        extraction_strategy=extraction,
        wait_for="css:input[name='department_name']",
        wait_for_timeout=240000,
        page_timeout=240000,
    )
    async with AsyncWebCrawler(verbose=True, max_concurrency=6) as crawler:
        res = await safe_arun(crawler, SEARCH_BASE + "?type=course", cfg, retries=2)

    if not res or not res.success:
        print("❌ Department discovery failed:", res.error_message if res else "Unknown error")
        return []

    try:
        raw = json.loads(res.extracted_content) or []
    except Exception:
        raw = []

    out, seen = [], set()
    for it in raw:
        name  = (it.get("name") or "").strip()
        value = (it.get("value") or "").strip()
        count = parse_int(it.get("count"))
        if not name or not value:
            continue
        key = (name.lower(), value.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": name, "value": value, "count": count})
    return out

# ----------------------------- helpers -----------------------------
def _normalize_cards(items):
    out, seen = [], set()
    for it in items or []:
        name  = (it.get("course_name") or "").strip()
        url   = abs_url(it.get("course_url") or "")
        level = (it.get("level") or "").strip()
        if not url or not name:
            continue
        if url in seen:
            continue
        seen.add(url)
        out.append({"Course name": name, "Level": level, "url": url})
    return out

async def _extract_cards_once(crawler, url) -> list[dict]:
    # Try primary then fallbacks
    for schema in COURSE_CARD_SCHEMAS:
        res = await safe_arun(crawler, url, _extract_cfg(schema), retries=1)
        if res and res.success and res.extracted_content:
            try:
                items = json.loads(res.extracted_content) or []
            except Exception:
                items = []
            cards = _normalize_cards(items)
            if cards:
                return cards
    return []

async def _selector_exists(crawler, url: str, sel: str, timeout_ms: int = 20000) -> bool:
    if not sel or not sel.strip():
        return False
    probe = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        extraction_strategy=JsonCssExtractionStrategy(
            {"name":"probe","baseSelector":sel,"fields":[{"name":"t","selector":"*","type":"text"}]},
            verbose=False),
        wait_for=f"css:{sel}",
        wait_for_timeout=timeout_ms,
        page_timeout=max(timeout_ms, 10000),
    )
    res = await safe_arun(crawler, url, probe, retries=0)
    return bool(res and res.success)

async def _detect_container(crawler, url: str) -> str:
    for sel in [
        '.search-results-area',
        '.search-results-area .infinite-scrollable',
        'main [aria-label="OpenCourseWare Search Results"]',
        '[role="region"][aria-label="OpenCourseWare Search Results"]',
        'div[aria-label="OpenCourseWare Search Results"]',
        'section[role="feed"]',
        'main',
        'body',
    ]:
        ok = await _selector_exists(crawler, url, sel)
        if ok:
            return sel
    return "body"

# ----------------------------- sitemap backfill utils -----------------------------
async def _fetch_xml_locs(crawler, url: str) -> list[str]:
    try:
        async with aiohttp.ClientSession() as sess:
            async with sess.get(url, timeout=60) as resp:
                if resp.status != 200:
                    return []
                text = await resp.text()
    except Exception:
        return []
    try:
        root = ET.fromstring(text)
    except Exception:
        return []
    locs = []
    for loc in root.findall(".//{*}loc"):
        if loc.text:
            locs.append(loc.text.strip())
    return list(dict.fromkeys(locs))

async def discover_all_course_urls_from_sitemaps(crawler) -> list[str]:
    global SITEMAP_COURSE_URLS
    if SITEMAP_COURSE_URLS is not None:
        return SITEMAP_COURSE_URLS

    base = "https://ocw.mit.edu/sitemap.xml"
    top = await _fetch_xml_locs(crawler, base)
    if not top:
        SITEMAP_COURSE_URLS = []
        return SITEMAP_COURSE_URLS

    roots = []
    for sm in top:
        if not sm.endswith(".xml"):
            continue
        locs = await _fetch_xml_locs(crawler, sm)
        if not locs:
            continue
        for u in locs:
            if "/courses/" in u:
                roots.append(to_course_root(u))

    SITEMAP_COURSE_URLS = list(dict.fromkeys(roots))
    print(f"    ↪ sitemap cache: {len(SITEMAP_COURSE_URLS)} course ROOT URLs discovered")
    return SITEMAP_COURSE_URLS

# ----------------------------- scrolling (search results) -----------------------------
def _with_query_param(u: str, key: str, value: int) -> str:
    p = urlparse(u)
    q = dict(parse_qsl(p.query, keep_blank_values=True))
    q[key] = str(value)
    nq = "&".join(f"{quote(k)}={quote(v)}" for k,v in q.items())
    return urlunparse((p.scheme, p.netloc, p.path, p.params, nq, p.fragment))

def _manual_page_variants(base_url: str, page_number: int) -> list[str]:
    keys = ["page", "pg", "p"]
    return [_with_query_param(base_url, k, page_number) for k in keys]

async def _scroll_page_collect(crawler, page_url: str, seen_urls: set, out: list) -> int:
    container = await _detect_container(crawler, page_url)
    total_added = 0
    no_growth_rounds = 0

    def _merge(cards: list[dict]) -> int:
        added = 0
        for c in cards or []:
            u = c["url"]
            if not u or u in seen_urls:
                continue
            seen_urls.add(u)
            out.append(c)
            added += 1
        return added

    # initial non-scroll pass
    total_added += _merge(await _extract_cards_once(crawler, page_url))

    # multiple scroll rounds
    for _ in range(SCROLL_PASSES_PER_PAGE):
        cfg = CrawlerRunConfig(
            cache_mode=CacheMode.BYPASS,
            extraction_strategy=JsonCssExtractionStrategy(ARTICLE_CARD_SCHEMA, verbose=False),
            wait_for=f"css:{container}",
            wait_for_timeout=30000,
            page_timeout=45000,
            virtual_scroll_config=VirtualScrollConfig(container_selector=container, scroll_count=SCROLL_COUNT),
        )
        res = await safe_arun(crawler, page_url, cfg, retries=1)
        round_gain = 0
        if res and res.success and res.extracted_content:
            try:
                items = json.loads(res.extracted_content) or []
            except Exception:
                items = []
            round_gain = _merge(_normalize_cards(items))
        total_added += round_gain

        if round_gain == 0:
            no_growth_rounds += 1
            if no_growth_rounds >= NO_GROWTH_ROUNDS_LIMIT:
                break
        else:
            no_growth_rounds = 0

        await asyncio.sleep(0)  # yield control

    return total_added

def _find_next_from_payload(payload: dict) -> str | None:
    nxt = payload.get("next_rel") or payload.get("next_aria")
    if nxt:
        return abs_url(nxt)
    texts = payload.get("next_text") or []
    hrefs = payload.get("next_href") or []
    if isinstance(texts, list) and isinstance(hrefs, list) and len(texts) == len(hrefs):
        for t, h in zip(texts, hrefs):
            if isinstance(t, str) and "next" in t.lower() and isinstance(h, str) and h:
                return abs_url(h)
    return None

async def collect_all_department_links(crawler: AsyncWebCrawler, dep_value: str, dep_count: int) -> list[dict]:
    """
    Collect course cards for a department until we hit dep_count:
      1) heavy scroll on page 1
      2) follow real <a rel="next"> when present
      3) manual ?page=N variants
    """
    target = dep_count if dep_count else 5000
    base_url = f"{SEARCH_BASE}?{urlencode({'type': 'course', 'department_name': dep_value})}"

    seen_urls: set[str] = set()
    out: list[dict] = []

    page_url = base_url
    page_idx = 1

    # 1) page 1 with scrolling
    gained = await _scroll_page_collect(crawler, page_url, seen_urls, out)
    print(f"    • Page {page_idx}: +{gained} (total {len(out)} / expected {target})")

    # 2) keep going while we have rel=next and need more
    while len(out) < target:
        res_next = await safe_arun(crawler, page_url, NEXT_EXTRACT_CFG, retries=1)
        next_url = None
        if res_next and res_next.success and res_next.extracted_content:
            try:
                payload = (json.loads(res_next.extracted_content) or [None])[0] or {}
            except Exception:
                payload = {}
            next_url = _find_next_from_payload(payload)

        if not next_url:
            break

        page_idx += 1
        page_url = next_url
        gained = await _scroll_page_collect(crawler, page_url, seen_urls, out)
        print(f"    • Page {page_idx}: +{gained} (total {len(out)} / expected {target})")
        if gained == 0:
            break

    # 3) manual page param variants if still short
    if len(out) < target:
        print("    ↪ No/ineffective rel=next. Trying ?page=N variants…")
        added_any = True
        manual_page = 2
        while len(out) < target and manual_page <= MANUAL_PAGE_MAX and added_any:
            added_any = False
            for u in _manual_page_variants(base_url, manual_page):
                gained = await _scroll_page_collect(crawler, u, seen_urls, out)
                if gained:
                    added_any = True
                    page_idx += 1
                    print(f"    • Page {page_idx} (via {u.split('?')[-1]}): +{gained} (total {len(out)} / expected {target})")
                if len(out) >= target:
                    break
            manual_page += 1

    return out

# ----------------------------- Deep crawl: session harvesting -----------------------------
def _same_course_url_filter(course_root: str) -> URLPatternFilter:
    root_glob = course_root.rstrip("/") + "/*"
    return URLPatternFilter(patterns=[root_glob])

def _session_url_candidate(url: str) -> bool:
    u = url.lower()
    return any(k in u for k in SESSION_KEYWORDS)

async def deep_crawl_course_sessions(crawler: AsyncWebCrawler, course_root_url: str, known_session_hrefs: list[str]) -> list[str]:
    scorer = KeywordRelevanceScorer(keywords=SESSION_KEYWORDS)
    filter_chain = FilterChain([
        DomainFilter(allowed_domains=["ocw.mit.edu"]),
        _same_course_url_filter(course_root_url),
        ContentTypeFilter(allowed_types=["text/html"]),
    ])

    strategy = BestFirstCrawlingStrategy(
        max_depth=DEEP_MAX_DEPTH,
        max_pages=DEEP_MAX_PAGES,
        include_external=False,
        filter_chain=filter_chain,
        url_scorer=scorer,
    )

    cfg = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        deep_crawl_strategy=strategy,
        wait_for="css:body",
        wait_for_timeout=20000,
        page_timeout=45000,
        stream=True,
    )

    seeds = [course_root_url]
    found = set(abs_url(h) for h in (known_session_hrefs or []))

    crawl = await crawler.arun_many(seeds, config=cfg)
    try:
        async with asyncio.timeout(STREAM_WATCHDOG_SECS):
            async for res in crawl:
                if not res or not res.url:
                    await asyncio.sleep(0); continue
                u = abs_url(res.url)
                if u.startswith(course_root_url) and _session_url_candidate(u):
                    found.add(u)

                if res.links:
                    for lk in res.links.get("internal", []):
                        href = abs_url(lk.get("href") or "")
                        if href and href.startswith(course_root_url) and _session_url_candidate(href):
                            found.add(href)
                await asyncio.sleep(0)
    except TimeoutError:
        print(f"    ↪ deep-crawl stream timeout for {course_root_url}")

    return list(found)

# ----------------------------- Session extraction (browser + static fallback) -----------------------------
async def extract_one_session_static_http(session_url: str) -> dict:
    import re as _re
    def _abs(u: str) -> str:
        if not u: return ""
        if u.startswith("http"): return u
        if u.startswith("/"): return urljoin("https://ocw.mit.edu", u)
        return urljoin(session_url, u)

    html = ""
    try:
        async with aiohttp.ClientSession() as s:
            async with s.get(session_url, timeout=45) as r:
                if r.status == 200:
                    html = await r.text()
    except Exception:
        pass

    links = []
    for m in _re.finditer(r'<a[^>]+href=["\']([^"\']+)["\']([^>]*)>(.*?)</a>', html, flags=_re.I|_re.S):
        href = _abs(m.group(1))
        text = _re.sub(r"\s+", " ", (m.group(3) or "").strip())
        if href:
            links.append({"text": text, "url": href})

    candidates = set()
    for m in _re.finditer(r'<iframe[^>]+src=["\']([^"\']+)["\']', html, flags=_re.I):
        candidates.add(_abs(m.group(1)))
    for m in _re.finditer(r'href=["\'](https?://[^"\']+)["\']', html, flags=_re.I):
        candidates.add(_abs(m.group(1)))

    VIDEO_HOSTS = ("youtube.com", "youtu.be", "vimeo.com", "archive.org", "video.mit.edu")
    videos, seen = [], set()
    for u in candidates:
        lu = u.lower()
        if any(h in lu for h in VIDEO_HOSTS) or lu.endswith((".mp4", ".m3u8", ".webm")):
            if u not in seen:
                seen.add(u)
                videos.append(u)

    return {
        "title": "", "url": session_url,
        "module": "", "session": "",
        "content_list": [],
        "links": links,
        "videos": videos,
        "video_note": "",
    }

async def extract_one_session_browser(crawler: AsyncWebCrawler, session_url: str) -> dict:
    cfg = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        extraction_strategy=SESSION_STRATEGY,
        wait_for="css:body",
        wait_for_timeout=45000,  # ↑ forgiving
        page_timeout=60000,      # ↑ forgiving
    )
    res = await safe_arun(crawler, session_url, cfg, retries=2)
    if not (res and res.success and res.extracted_content):
        return await extract_one_session_static_http(session_url)

    try:
        data_list = json.loads(res.extracted_content) or []
    except Exception:
        data_list = []
    data = data_list[0] if isinstance(data_list, list) and data_list else {}

    links_norm = []
    for a in (data.get("links") or []):
        txt = (a.get("text") or "").strip()
        href = abs_url(a.get("href") or "")
        if href:
            links_norm.append({"text": txt, "url": href})

    candidates = []
    if data.get("video_iframe_src_exact"):
        candidates.append(abs_url(data["video_iframe_src_exact"]))
    for src in (data.get("video_iframe_src_generic") or []):
        if src:
            candidates.append(abs_url(src))
    for src in (data.get("iframe_src_all") or []):
        if src:
            candidates.append(abs_url(src))
    for href in (data.get("video_links_all") or []):
        if href:
            candidates.append(abs_url(href))
    for vid in (data.get("data_youtube_id") or []):
        v = (vid or "").strip()
        if v:
            candidates.append(f"https://www.youtube.com/watch?v={v}")
            candidates.append(f"https://www.youtube.com/embed/{v}")
    for og in (data.get("og_video") or []):
        if og:
            candidates.append(abs_url(og))

    # JSON-LD VideoObject
    for blob in (data.get("jsonld_blocks") or []):
        try:
            obj = json.loads(blob)
        except Exception:
            obj = None
        objs = obj if isinstance(obj, list) else ([obj] if obj else []
        )
        for o in objs:
            if not isinstance(o, dict):
                continue
            if (o.get("@type") == "VideoObject") or ("VideoObject" in (o.get("@type") or [])):
                for k in ("embedUrl", "contentUrl", "url"):
                    if o.get(k):
                        candidates.append(abs_url(o[k]))
            v = o.get("video")
            if isinstance(v, dict) and v.get("@type") == "VideoObject":
                for k in ("embedUrl", "contentUrl", "url"):
                    if v.get(k):
                        candidates.append(abs_url(v[k]))

    VIDEO_HOSTS = ("youtube.com", "youtu.be", "vimeo.com", "archive.org", "video.mit.edu")
    videos, seen = [], set()
    for u in candidates:
        if not u:
            continue
        lu = u.lower()
        if any(h in lu for h in VIDEO_HOSTS) or lu.endswith((".mp4", ".m3u8", ".webm")):
            if u not in seen:
                seen.add(u)
                videos.append(u)

    return {
        "title": (data.get("title") or "").strip(),
        "url": session_url,
        "module": (data.get("moduleNum") or "").strip(),
        "session": (data.get("sessionNum") or "").strip(),
        "content_list": [c.strip() for c in (data.get("content_list") or []) if c and str(c).strip()],
        "links": links_norm,
        "videos": videos,
        "video_note": (data.get("video_data_text") or "").strip(),
    }

# ----------------------------- Syllabus extraction -----------------------------
async def extract_syllabus(crawler: AsyncWebCrawler, syllabus_url: str) -> dict:
    cfg = CrawlerRunConfig(
        scraping_strategy=LXMLWebScrapingStrategy(),  # static is fine
        cache_mode=CacheMode.BYPASS,
        extraction_strategy=SYLLABUS_STRATEGY,
        wait_for="css:#main-course-section",
        wait_for_timeout=15000,
        page_timeout=25000,
    )
    res = await safe_arun(crawler, syllabus_url, cfg, retries=1)
    if not (res and res.success and res.extracted_content):
        return {"SyllabusText": "", "SyllabusHTML": ""}

    try:
        data_list = json.loads(res.extracted_content) or []
    except Exception:
        data_list = []
    data = data_list[0] if isinstance(data_list, list) and data_list else {}

    return {
        "SyllabusText": prettify_syllabus_text((data.get("syllabus_text") or "").strip()),
        "SyllabusHTML": (data.get("syllabus_html") or "").strip(),
    }

# ----------------------------- Course details (deep) -----------------------------
async def extract_course_details_deep(crawler: AsyncWebCrawler, course_url: str):
    # Step 1: course page
    cfg_course = CrawlerRunConfig(
        scraping_strategy=LXMLWebScrapingStrategy(),
        cache_mode=CacheMode.BYPASS,
        extraction_strategy=COURSE_PAGE_STRATEGY,
        wait_for="css:h1",
        wait_for_timeout=15000,
        page_timeout=20000,
    )
    base = await safe_arun(crawler, course_url, cfg_course, retries=1)
    page_title, syllabus, notebooks = "", "", []
    session_hrefs = []

    if base and base.success and base.extracted_content:
        try:
            data_list = json.loads(base.extracted_content) or []
        except Exception:
            data_list = []
        data = data_list[0] if isinstance(data_list, list) and data_list else {}
        page_title = (data.get("page_title") or "").strip()
        syllabus = abs_url(data.get("syllabus_1") or data.get("syllabus_2") or "")
        for n in (data.get("notebooks") or []):
            u = abs_url(n.get("href") or "")
            if u:
                notebooks.append(u)
        for a in (data.get("session_links") or []):
            u = abs_url(a.get("href") or "")
            if u:
                session_hrefs.append(u)

    # Syllabus payload
    syllabus_text, syllabus_html = "", ""
    if syllabus:
        syn = await extract_syllabus(crawler, syllabus)
        syllabus_text = syn.get("SyllabusText", "")
        syllabus_html = syn.get("SyllabusHTML", "")

    # Step 2: deep crawl within course root to discover more sessions
    course_root = to_course_root(course_url)
    all_session_urls = await deep_crawl_course_sessions(crawler, course_root, session_hrefs)

    # Step 3: extract each session page (streamed, with robust upgrade)
    sessions = []
    if all_session_urls:
        cfg = CrawlerRunConfig(
            scraping_strategy=LXMLWebScrapingStrategy(),
            cache_mode=CacheMode.BYPASS,
            extraction_strategy=SESSION_STRATEGY,
            wait_for="css:body",
            wait_for_timeout=30000,
            page_timeout=60000,
            stream=True,
        )
        crawl = await crawler.arun_many(all_session_urls, config=cfg)
        try:
            async with asyncio.timeout(STREAM_WATCHDOG_SECS):
                async for res in crawl:
                    if not (res and res.url):
                        await asyncio.sleep(0); continue
                    if not (res.success and res.extracted_content):
                        sessions.append({"title": "", "url": res.url, "content_list": [], "links": [], "videos": [], "module": "", "session": "", "video_note": ""})
                        await asyncio.sleep(0); continue
                    try:
                        data_list = json.loads(res.extracted_content) or []
                    except Exception:
                        data_list = []
                    data = data_list[0] if isinstance(data_list, list) and data_list else {}

                    links_norm = []
                    for a in (data.get("links") or []):
                        txt = (a.get("text") or "").strip()
                        href = abs_url(a.get("href") or "")
                        if href:
                            links_norm.append({"text": txt, "url": href})

                    videos = []
                    if data.get("video_iframe_src_exact"):
                        videos.append(abs_url(data["video_iframe_src_exact"]))
                    for v in (data.get("video_iframe_src_generic") or []):
                        if v:
                            videos.append(abs_url(v))
                    videos = list(dict.fromkeys(videos))

                    sessions.append({
                        "title": (data.get("title") or "").strip(),
                        "url": res.url,
                        "module": (data.get("moduleNum") or "").strip(),
                        "session": (data.get("sessionNum") or "").strip(),
                        "content_list": [c.strip() for c in (data.get("content_list") or []) if c and str(c).strip()],
                        "links": links_norm,
                        "videos": videos,
                        "video_note": (data.get("video_data_text") or "").strip(),
                    })
                    await asyncio.sleep(0)
        except TimeoutError:
            print(f"    ↪ session extraction stream timeout for {course_url}")

    # Robust upgrade with browser schema + fallback
    if sessions:
        upgraded = []
        for s in sessions:
            robust = await with_timeout(
                extract_one_session_browser(crawler, s["url"]),
                SESSION_WATCHDOG_SECS,
                default=s,
                label=f"robust session {s['url']}"
            )
            if isinstance(robust, dict) and robust.get("videos"):
                upgraded.append(robust)
            else:
                upgraded.append(s)
        sessions = upgraded

    return {
        "page_title": page_title,
        "Syllabus": syllabus,                # keep original key (URL)
        "SyllabusURL": syllabus,             # also include as SyllabusURL
        "SyllabusText": syllabus_text,       # prettified
        "SyllabusHTML": syllabus_html,
        "Notebook": notebooks,
        "Sessions": sessions,
    }

# ----------------------------- backfill via sitemap (optional) -----------------------------
async def backfill_department_from_sitemap(
    crawler: AsyncWebCrawler,
    dep_name: str,
    needed: int,
    already_seen: set,
) -> list[dict]:
    if needed <= 0:
        return []

    print(f"    ↪ backfill via sitemaps… need {needed}")
    all_roots = await discover_all_course_urls_from_sitemaps(crawler)
    if not all_roots:
        print("    ↪ backfill: no sitemap URLs found.")
        return []

    results: list[dict] = []

    # Phase 1: path/prefix filter on course ROOTs (instant)
    fast_hits = [u for u in all_roots if u not in already_seen and url_belongs_to_dept_fast(dep_name, u)]
    for u in fast_hits:
        results.append({
            "Course name": u.rstrip("/").split("/")[-1].replace("-", " ").title(),
            "Level": "",
            "url": u,
        })
        already_seen.add(u)
        if len(results) >= needed:
            break

    if len(results) >= needed:
        print(f"    ↪ backfill (path/prefix) added {len(results)}")
        return results

    # Phase 2: bounded parallel page checks
    remaining = needed - len(results)
    candidates = [u for u in all_roots if u not in already_seen][: max(remaining * 2, 300)]
    cfg = COURSE_DEPT_CFG
    added = 0
    crawl = await crawler.arun_many(candidates, config=cfg)
    try:
        async with asyncio.timeout(STREAM_WATCHDOG_SECS):
            async for res in crawl:
                if added >= remaining:
                    await asyncio.sleep(0); continue
                if not res.success or not res.extracted_content:
                    await asyncio.sleep(0); continue
                try:
                    data_list = json.loads(res.extracted_content) or []
                except Exception:
                    data_list = []
                data = data_list[0] if isinstance(data_list, list) and data_list else {}
                ok = _dept_match(data.get("dept_text") or "", dep_name)
                if not ok:
                    for a in (data.get("dept_links") or []):
                        if _dept_match(a.get("text") or "", dep_name) or _dept_match(a.get("href") or "", dep_name):
                            ok = True
                            break
                if not ok:
                    await asyncio.sleep(0); continue
                u = res.url
                if u in already_seen:
                    await asyncio.sleep(0); continue
                results.append({
                    "Course name": u.rstrip("/").split("/")[-1].replace("-", " ").title(),
                    "Level": "",
                    "url": u
                })
                already_seen.add(u)
                added += 1
                await asyncio.sleep(0)
    except TimeoutError:
        print("    ↪ sitemap backfill stream timed out; continuing with partial results.")

    print(f"    ↪ backfill (path/prefix+parallel) added {len(results)}")
    return results

# ----------------------------- orchestration -----------------------------
async def main():
    # 1) discover depts
    depts = await discover_departments()
    print(f"✅ Departments discovered: {len(depts)}")
    if not depts:
        return

    grouped: dict[str, list[dict]] = {}

    # 2) crawl each department UNTIL count matches (or we exhaust all fallbacks)
    async with AsyncWebCrawler(verbose=True, max_concurrency=6) as crawler:
        for i, d in enumerate(depts, 1):
            dep_name, dep_value, dep_count = d["name"], d["value"], d["count"]
            print(f"\n[{i}/{len(depts)}] Dept: {dep_name} (count={dep_count})")
            if dep_count == 0:
                grouped[dep_name] = []
                continue

            # try multiple strategies until we match the facet count
            attempts = 0
            cards: list[dict] = []
            while True:
                attempts += 1
                if attempts > 1:
                    print(f"    ↪ retrying collection attempt #{attempts}…")
                # (re)collect via search page (scroll + next + manual ?page=N)
                cards = await collect_all_department_links(crawler, dep_value, dep_count)
                print(f"  → collected via search: {len(cards)}")

                if len(cards) >= dep_count or not STRICT_MATCH_COUNT:
                    break

                # backfill with sitemaps until we reach dep_count (if possible)
                need = max(dep_count - len(cards), 0)
                if need > 0:
                    seen_set = {c["url"] for c in cards}
                    extra = await backfill_department_from_sitemap(crawler, dep_name, need, seen_set)
                    if extra:
                        cards.extend(extra)
                        print(f"    ✅ after backfill: {len(cards)} / {dep_count}")

                # stop if we met target or no further growth after backfill
                if len(cards) >= dep_count or attempts >= 3:
                    break

            # 3) course details + deep sessions
            results = []
            if cards:
                for idx, card in enumerate(cards, 1):
                    fallback = {
                        "page_title": "",
                        "Syllabus": "",
                        "SyllabusURL": "",
                        "SyllabusText": "",
                        "SyllabusHTML": "",
                        "Notebook": [],
                        "Sessions": [],
                    }
                    details = await with_timeout(
                        extract_course_details_deep(crawler, card["url"]),
                        COURSE_WATCHDOG_SECS,
                        default=fallback,
                        label=f"course {card['url']}"
                    )
                    course_name = details.get("page_title") or card["Course name"]
                    results.append({
                        "Course name": course_name,
                        "Department": dep_name,
                        "Level": card["Level"],
                        "Syllabus": details.get("Syllabus") or "",
                        "SyllabusURL": details.get("SyllabusURL") or details.get("Syllabus") or "",
                        "SyllabusText": details.get("SyllabusText") or "",
                        "SyllabusHTML": details.get("SyllabusHTML") or "",
                        "Sessions": details.get("Sessions") or [],
                        "Notebook": details.get("Notebook") or [],
                        "url": card["url"],
                    })
                    print(f"    • [{idx}/{len(cards)}] {course_name}")
                    await asyncio.sleep(0)  # yield between courses

            grouped[dep_name] = results
            print(f"  ✅ Department done: {len(results)} courses collected (facet={dep_count}).")

    with open("courses_by_department.json", "w", encoding="utf-8") as f:
        json.dump(grouped, f, indent=2, ensure_ascii=False)
    print("\n🎉 Done.\n - Output: courses_by_department.json")

if __name__ == "__main__":
    asyncio.run(main())
