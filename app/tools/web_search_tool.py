"""联网搜索工具 - 为故障排查场景补充公开资料证据"""

from html import unescape
import re
from typing import List, Tuple, Dict, Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from langchain_core.tools import tool
from loguru import logger

from app.config import config


RESULT_LINK_PATTERN = re.compile(
    r'<a[^>]+href="(?P<href>[^"]+)"[^>]*class="result-link"[^>]*>(?P<title>.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
TAG_PATTERN = re.compile(r"<[^>]+>")


def _strip_html(raw: str) -> str:
    text = TAG_PATTERN.sub("", raw)
    return " ".join(unescape(text).split())


def _normalize_url(raw_href: str) -> str:
    if raw_href.startswith("//"):
        return f"https:{raw_href}"

    if raw_href.startswith("/l/?"):
        parsed = urlparse(raw_href)
        uddg = parse_qs(parsed.query).get("uddg")
        if uddg:
            return unquote(uddg[0])

    return unescape(raw_href)


def _infer_source_type(url: str) -> str:
    hostname = urlparse(url).netloc.lower()
    official_markers = [
        "docs.",
        "developer.",
        "kubernetes.io",
        "docker.com",
        "python.org",
        "fastapi.tiangolo.com",
        "milvus.io",
        "langchain.com",
        "openai.com",
        "aliyun.com",
        "github.com",
    ]
    return "official" if any(marker in hostname for marker in official_markers) else "community"


def _fetch_search_results(query: str, limit: int) -> List[Dict[str, Any]]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }
    with httpx.Client(timeout=config.web_search_timeout, headers=headers, follow_redirects=True) as client:
        response = client.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
        )
        response.raise_for_status()
        html = response.text

    matches = RESULT_LINK_PATTERN.finditer(html)
    results: List[Dict[str, Any]] = []
    for index, match in enumerate(matches, start=1):
        if len(results) >= limit:
            break

        url = _normalize_url(match.group("href"))
        title = _strip_html(match.group("title"))
        if not url or not title:
            continue

        start = match.end()
        next_anchor = html.find('<a ', start)
        snippet_block = html[start: next_anchor if next_anchor != -1 else start + 600]
        snippet = _strip_html(snippet_block)[:240]

        results.append(
            {
                "rank": index,
                "title": title,
                "url": url,
                "snippet": snippet,
                "source_type": _infer_source_type(url),
            }
        )

    return results


@tool(response_format="content_and_artifact")
def search_web_for_troubleshooting(query: str, max_results: int = 5) -> Tuple[str, List[Dict[str, Any]]]:
    """联网搜索公开资料，为故障排查补充官方文档或社区经验。

    适用场景：
    - 知识库证据不足，仍需要寻找公开资料补充判断
    - 查询报错关键词、组件名称、排障步骤、最佳实践

    使用约束：
    - 优先先查知识库，再在证据不足时使用本工具
    - 优先信任官方文档，其次再参考社区资料
    - 不要把联网搜索结果当作系统实时状态
    """
    limit = max(1, min(max_results, config.web_search_top_k))
    logger.info(f"联网搜索工具被调用: query='{query}', max_results={limit}")

    try:
        results = _fetch_search_results(query, limit)
        if not results:
            logger.warning("联网搜索未返回结果")
            return "联网搜索未找到相关公开资料。", []

        formatted_lines = []
        for result in results:
            logger.info(
                "联网搜索候选: "
                f"rank={result['rank']}, source_type={result['source_type']}, "
                f"title={result['title']}, url={result['url']}"
            )
            formatted_lines.append(
                "\n".join(
                    [
                        f"【联网资料 {result['rank']}】",
                        f"来源类型: {result['source_type']}",
                        f"标题: {result['title']}",
                        f"链接: {result['url']}",
                        f"摘要: {result['snippet'] or '无摘要'}",
                    ]
                )
            )

        summary = (
            "以下是联网搜索得到的补充资料。"
            "请优先采用官方文档结论，并明确说明这些信息来自公开资料而非系统实时观测。\n\n"
            + "\n\n".join(formatted_lines)
        )
        return summary, results

    except Exception as exc:
        logger.error(f"联网搜索工具调用失败: {exc}")
        return f"联网搜索失败: {exc}", []
