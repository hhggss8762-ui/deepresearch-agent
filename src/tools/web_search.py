"""
网页搜索工具 — 支持多后端：SerpAPI / Bing / 博查AI / 秘塔AI

设计理由：
  通过 .env 中的 SEARCH_BACKEND 切换后端，零源码修改。

后端对比：
  - serpapi: 每月 100 次免费，结果最全（Google 数据），国内可访问
  - bing:    微软搜索 API，国内稳定，需 Azure 订阅 Key
  - bocha:   博查AI搜索，国内索引最全，面向 AI Agent 优化
  - metaso:  秘塔AI搜索，中文语义强，有 research 多轮模式
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
from urllib.parse import quote
from abc import ABC, abstractmethod
from typing import Any

import aiohttp

from ..utils.env_config import get_env

__all__ = ["WebSearchTool", "MockWebSearchTool", "BaseWebSearchTool"]

logger = logging.getLogger(__name__)


class BaseWebSearchTool(ABC):
    """网页搜索工具抽象基类。"""

    name: str = "web_search"
    description: str = (
        "Search the web for information. "
        "Supports SerpAPI / Bing / 博查AI(bocha) / 秘塔AI(metaso) backends. "
        "Input: {'query': str, 'top_n': int(optional, default=5)}. "
        "Output: list of {'title': str, 'url': str, 'snippet': str}."
    )

    @abstractmethod
    async def execute(self, query: str, top_n: int = 5) -> dict[str, Any]:
        """执行搜索并返回结果。"""
        pass

    def get_openai_tool_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "搜索关键词"},
                        "top_n": {
                            "type": "integer",
                            "description": "返回结果数量",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            },
        }


class MockWebSearchTool(BaseWebSearchTool):
    """Mock 搜索工具：用于无网络环境的测试和演示。"""

    def __init__(self, delay_ms: tuple[int, int] = (50, 200)) -> None:
        self.delay_ms = delay_ms

    async def execute(self, query: str, top_n: int = 5) -> dict[str, Any]:
        await asyncio.sleep(random.randint(*self.delay_ms) / 1000.0)

        query_lower = query.lower()
        mock_db: dict[str, list[dict]] = {
            "transformer": [
                {
                    "title": "Attention Is All You Need",
                    "url": "https://arxiv.org/abs/1706.03762",
                    "snippet": "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms.",
                },
                {
                    "title": "BERT: Pre-training of Deep Bidirectional Transformers",
                    "url": "https://arxiv.org/abs/1810.04805",
                    "snippet": "BERT obtains new state-of-the-art results on eleven natural language processing tasks.",
                },
            ],
            "llm": [
                {
                    "title": "Large Language Models: A Survey",
                    "url": "https://arxiv.org/abs/2303.18223",
                    "snippet": "This survey reviews the recent advances in large language models, including pre-training, adaptation, and applications.",
                },
            ],
            "python": [
                {
                    "title": "Python Documentation",
                    "url": "https://docs.python.org/3/",
                    "snippet": "Official Python programming language documentation.",
                },
            ],
        }

        results: list[dict] = []
        for keyword, entries in mock_db.items():
            if keyword in query_lower:
                results.extend(entries)

        seen = set()
        unique = []
        for r in results:
            key = r["url"]
            if key not in seen:
                seen.add(key)
                unique.append(r)
        results = unique[:top_n]

        if not results:
            results = [
                {
                    "title": f"Mock result for '{query}'",
                    "url": "https://example.com/mock",
                    "snippet": "This is a mock search result for testing purposes.",
                }
            ]

        return {
            "query": query,
            "results": results,
            "total": len(results),
        }


class WebSearchTool(BaseWebSearchTool):
    """真实网页搜索工具：支持 SerpAPI 和 Bing Search API 双后端。

    配置优先从 .env / .env.local 读取：
      - SEARCH_BACKEND: 后端选择，可选 "serpapi" | "bing"（默认 serpapi）
      - SERPAPI_KEY / SERPAPI_ENDPOINT: SerpAPI 配置
      - BING_SEARCH_KEY / BING_SEARCH_ENDPOINT: Bing API 配置
    """

    _session: aiohttp.ClientSession | None = None

    def __init__(self, backend: str | None = None, api_key: str | None = None, api_endpoint: str | None = None) -> None:
        self.backend = (backend or get_env("SEARCH_BACKEND", "serpapi")).lower().strip()
        self.max_retries = int(get_env("WEB_SEARCH_MAX_RETRIES", "2") or 2)
        self.retry_backoff_sec = float(get_env("WEB_SEARCH_RETRY_BACKOFF", "0.8") or 0.8)

        # SerpAPI 配置
        self.serpapi_key = api_key or get_env("SERPAPI_KEY")
        self.serpapi_endpoint = api_endpoint or get_env("SERPAPI_ENDPOINT", "https://serpapi.com/search")

        # Bing API 配置
        self.bing_key = api_key or get_env("BING_SEARCH_KEY")
        self.bing_endpoint = api_endpoint or get_env("BING_SEARCH_ENDPOINT", "https://api.bing.microsoft.com/v7.0/search")

        # 博查AI 配置
        self.bocha_key = api_key or get_env("BOCHA_API_KEY")
        self.bocha_endpoint = api_endpoint or get_env("BOCHA_API_ENDPOINT", "https://api.bochaai.com/v1/web-search")

        # 秘塔AI 配置
        self.metaso_key = api_key or get_env("METASO_API_KEY")
        self.metaso_endpoint = api_endpoint or get_env("METASO_API_ENDPOINT", "https://metaso.cn/api/open/search/v2")
        self.jina_key = api_key or get_env("JINA_API_KEY")
        self.jina_endpoint = api_endpoint or get_env("JINA_SEARCH_ENDPOINT", "https://s.jina.ai/")

    def _get_session(self) -> aiohttp.ClientSession:
        """获取复用的 ClientSession，避免每次搜索新建连接。"""
        if WebSearchTool._session is None or WebSearchTool._session.closed:
            WebSearchTool._session = aiohttp.ClientSession(
                headers={"Accept-Encoding": "gzip, deflate"},
                trust_env=True,  # 读取 http_proxy/https_proxy/all_proxy 环境变量
            )
        return WebSearchTool._session

    @classmethod
    async def close_session(cls) -> None:
        """关闭类级别的共享 session。应在程序退出前调用。"""
        if cls._session is not None and not cls._session.closed:
            await cls._session.close()
            cls._session = None

    def __del__(self):
        """析构时尝试关闭 session（同步环境回退）。"""
        if WebSearchTool._session is not None and not WebSearchTool._session.closed:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self.close_session())
            except RuntimeError:
                # 无运行中的事件循环，忽略
                pass

    async def execute(self, query: str, top_n: int = 5) -> dict[str, Any]:
        attempts = max(1, self.max_retries + 1)
        last: dict[str, Any] | None = None
        for i in range(1, attempts + 1):
            try:
                if self.backend == "bing":
                    res = await self._bing_execute(query, top_n)
                elif self.backend == "bocha":
                    res = await self._bocha_execute(query, top_n)
                elif self.backend == "metaso":
                    res = await self._metaso_execute(query, top_n)
                elif self.backend == "jina":
                    res = await self._jina_execute(query, top_n)
                else:
                    res = await self._serpapi_execute(query, top_n)
            except Exception as e:
                res = {
                    "query": query,
                    "results": [],
                    "total": 0,
                    "source": self.backend,
                    "error": f"{type(e).__name__}: {e}",
                }

            norm = self._normalize_result(query, res)
            norm["attempt"] = i
            norm["max_attempts"] = attempts
            last = norm

            # success or non-retriable
            if norm.get("results"):
                return norm
            err_type = str(norm.get("error_type") or "")
            retriable = err_type in {"network_timeout", "network_error", "server_error", "rate_limit", "unknown_error"}
            if (not norm.get("error")) or (not retriable) or i == attempts:
                return norm
            await asyncio.sleep(self.retry_backoff_sec * i)
        return last or self._normalize_result(query, {"query": query, "results": [], "total": 0, "error": "unknown search failure"})

    def _normalize_result(self, query: str, result: dict[str, Any]) -> dict[str, Any]:
        result = dict(result or {})
        result.setdefault("query", query)
        result.setdefault("results", [])
        result.setdefault("total", len(result["results"]) if isinstance(result.get("results"), list) else 0)
        backend = result.get("source") or self.backend
        result["backend_used"] = backend
        err = result.get("error")
        if err:
            stage, etype = self._classify_error(err)
            result["error_stage"] = stage
            result["error_type"] = etype
        return result

    def _classify_error(self, msg: str) -> tuple[str, str]:
        t = (msg or "").lower()
        if "timeout" in t:
            return "fetch", "network_timeout"
        if re.search(r"\b401\b|\b403\b|api key|unauthorized|forbidden", t):
            return "backend", "auth_error"
        if re.search(r"\b429\b|rate limit", t):
            return "backend", "rate_limit"
        if re.search(r"\b500\b|\b502\b|\b503\b|\b504\b|service unavailable|bad gateway", t):
            return "backend", "server_error"
        if "json" in t or "parse" in t:
            return "parse", "parse_error"
        if "network" in t or "connection" in t or "dns" in t:
            return "fetch", "network_error"
        return "search", "unknown_error"

    async def _serpapi_execute(self, query: str, top_n: int) -> dict[str, Any]:
        if not self.serpapi_key:
            raise RuntimeError(
                "WebSearchTool (serpapi 后端) 需要 API Key。\n"
                "请在 .env 或 .env.local 中设置 SERPAPI_KEY，\n"
                "或构造函数传入: WebSearchTool(api_key='your_key')\n"
                "如需 Mock 模式，请显式使用 MockWebSearchTool()"
            )

        params = {
            "q": query,
            "num": top_n,
            "api_key": self.serpapi_key,
            "engine": "google",
            "gl": "us",
            "hl": "en",
        }

        try:
            session = self._get_session()
            async with session.get(
                self.serpapi_endpoint,
                params=params,
                timeout=aiohttp.ClientTimeout(total=20),
            ) as resp:
                    data = await resp.json()
                    if resp.status != 200:
                        error_msg = data.get("error", f"HTTP {resp.status}")
                        return {
                            "query": query,
                            "results": [],
                            "total": 0,
                            "error": f"SerpAPI 错误: {error_msg}",
                        }
        except Exception as e:
            return {
                "query": query,
                "results": [],
                "total": 0,
                "error": f"SerpAPI 网络错误: {e}",
            }

        # 解析 SerpAPI 响应
        organic = data.get("organic_results", [])
        results = []
        for item in organic[:top_n]:
            results.append({
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", ""),
            })

        return {
            "query": query,
            "results": results,
            "total": len(results),
            "source": "serpapi",
        }

    async def _bing_execute(self, query: str, top_n: int) -> dict[str, Any]:
        if not self.bing_key:
            raise RuntimeError(
                "WebSearchTool (bing 后端) 需要 API Key。\n"
                "请在 .env 或 .env.local 中设置 BING_SEARCH_KEY，\n"
                "或在 Azure Portal 创建 Bing Search v7 资源获取 Key。\n"
                "如需 Mock 模式，请显式使用 MockWebSearchTool()"
            )

        headers = {"Ocp-Apim-Subscription-Key": self.bing_key}
        params = {"q": query, "count": top_n, "mkt": "en-US"}

        try:
            session = self._get_session()
            async with session.get(
                self.bing_endpoint,
                params=params,
                timeout=aiohttp.ClientTimeout(total=20),
            ) as resp:
                    data = await resp.json()
                    if resp.status != 200:
                        error_msg = data.get("message", f"HTTP {resp.status}")
                        return {
                            "query": query,
                            "results": [],
                            "total": 0,
                            "error": f"Bing API 错误: {error_msg}",
                        }
        except Exception as e:
            return {
                "query": query,
                "results": [],
                "total": 0,
                "error": f"Bing API 网络错误: {e}",
            }

        # 解析 Bing 响应
        web_pages = data.get("webPages", {}).get("value", [])
        results = []
        for item in web_pages[:top_n]:
            results.append({
                "title": item.get("name", ""),
                "url": item.get("url", ""),
                "snippet": item.get("snippet", ""),
            })

        return {
            "query": query,
            "results": results,
            "total": len(results),
            "source": "bing",
        }

    async def _bocha_execute(self, query: str, top_n: int) -> dict[str, Any]:
        """博查AI搜索后端。

        文档: https://open.bochaai.com
        特点: 国内网页索引最全，面向 AI Agent 和 RAG 优化，返回结构化摘要。
        """
        if not self.bocha_key:
            raise RuntimeError(
                "WebSearchTool (bocha 后端) 需要 API Key。\n"
                "请在 .env 或 .env.local 中设置 BOCHA_API_KEY，\n"
                "或访问 https://open.bochaai.com 注册获取。\n"
                "如需 Mock 模式，请显式使用 MockWebSearchTool()"
            )

        # 兼容 Bocha 不同网关的请求参数命名：
        # - 一些网关使用 top_k
        # - 一些网关使用 count
        payload = {
            "query": query,
            "top_k": top_n,
            "count": top_n,
            "summary": True,
            "freshness": "noLimit",
        }
        # 兼容 Bocha 鉴权头：
        # - Authorization: Bearer <key>
        # - X-API-Key: <key>
        headers = {
            "Authorization": f"Bearer {self.bocha_key}",
            "X-API-Key": self.bocha_key,
            "Content-Type": "application/json",
        }

        try:
            session = self._get_session()
            async with session.post(
                self.bocha_endpoint,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=20),
            ) as resp:
                logger.info("Bocha Web Search response: HTTP %s", resp.status)
                try:
                    data = await resp.json()
                except Exception:
                    data = {"message": await resp.text()}
                if resp.status != 200:
                    error_msg = data.get("message", f"HTTP {resp.status}")
                    return {
                        "query": query,
                        "results": [],
                        "total": 0,
                        "error": f"博查AI 错误: {error_msg}",
                    }
        except Exception as e:
            return {
                "query": query,
                "results": [],
                "total": 0,
                "error": f"博查AI 网络错误: {e}",
            }

        # 解析博查响应 — 兼容 web-search 和 ai-search 两种端点返回结构
        results: list[dict] = []

        # 结构 A: /v1/web-search → data.webPages.value[]
        # Bocha 常见结构：
        # - {"code":200,"data":{"webPages":{"value":[...]}}}
        # - {"data":{"messages":[...]}}
        # 若 code 非 200，优先按错误返回
        if isinstance(data, dict) and data.get("code") not in (None, 200):
            return {
                "query": query,
                "results": [],
                "total": 0,
                "error": f"博查AI 错误: {data.get('msg') or data.get('message') or data.get('code')}",
            }

        web_pages = data.get("data", {}).get("webPages", {}).get("value", [])
        for item in web_pages[:top_n]:
            results.append({
                "title": item.get("name", ""),
                "url": item.get("url", ""),
                "snippet": item.get("snippet", ""),
            })

        # 结构 B: /v1/ai-search → data.messages[] content 里含引用
        if not results:
            messages = data.get("data", {}).get("messages", [])
            for msg in messages[:top_n]:
                content = msg.get("content", "")
                if content:
                    results.append({
                        "title": msg.get("role", "引用")[:30],
                        "url": "",
                        "snippet": content[:500],
                    })

        # 去重：同一篇文章的不同 URL（移动端/PC端/转发）会被当作多条结果
        results = self._deduplicate_results(results)

        return {
            "query": query,
            "results": results,
            "total": len(results),
            "source": "bocha",
        }

    def _deduplicate_results(self, results: list[dict]) -> list[dict]:
        """对搜索结果去重：基于规范化 URL 和清洗后的标题。"""
        from urllib.parse import urlparse
        import re

        seen_keys: set[str] = set()
        unique: list[dict] = []

        for r in results:
            raw_url = r.get("url", "")
            raw_title = r.get("title", "").strip()

            # --- URL 规范化 ---
            try:
                parsed = urlparse(raw_url)
                netloc = parsed.netloc.lower()
                path = parsed.path.lower().rstrip("/")

                # 去掉移动端前缀
                for prefix in ("m.", "wap.", "mobile.", "app."):
                    if netloc.startswith(prefix):
                        netloc = netloc[len(prefix):]
                        break
                # 去掉 www 前缀
                if netloc.startswith("www."):
                    netloc = netloc[4:]

                # 对常见新闻/博客站，只保留域名+路径（去掉查询参数）
                normalized_url = f"{netloc}{path}"
            except Exception:
                normalized_url = raw_url.lower().strip()

            # --- 标题清洗 ---
            # 去掉常见来源后缀，如 " - 虎嗅网"、"_CSDN博客"、"| 人人都是产品经理"
            cleaned_title = re.sub(
                r"[_\-\s|]*(CSDN博客|虎嗅网|人人都是产品经理|36氪|知乎|搜狐|新浪|网易|腾讯|今日头条|飞书云文档|简书|豆瓣|百度文库|原创力文档|道客巴巴|豆丁网|MBA智库文档|外唐智库|未来智库|中研网|中商产业研究院|三个皮匠报告|book118\.com|doc88\.com|docin\.com|mbalib\.com|askci\.com|chinairn\.com|vzkoo\.com|waitang\.com|sgpjbg\.com|toutiao\.com|sohu\.com|sina\.com|163\.com|qq\.com|ifeng\.com|huxiu\.com|36kr\.com|woshipm\.com|csdn\.net|zhihu\.com|juejin\.cn|segmentfault\.com|cnblogs\.com|简书|知乎专栏|百家号|大鱼号|企鹅号|新浪看点|一点资讯|趣头条|东方财富|雪球|同花顺|财联社|华尔街见闻|界面新闻|澎湃|新京报|南方周末|财新|第一财经|经济观察网|21世纪经济报道|新浪财经|腾讯财经|网易财经|凤凰财经|和讯网|中金在线|东方财富网|中国证券报|上海证券报|证券时报|证券日报|每日经济新闻|第一财经日报|经济参考报|人民日报|新华社|央视新闻|中央广播电视总台|中国日报|环球时报|参考消息|瞭望|半月谈|求是|学习强国|新华网|人民网|中国网|国际在线|中国新闻网|环球网等?)",
                "",
                raw_title,
                flags=re.IGNORECASE,
            ).strip()
            # 再去掉末尾的 " - "、" | "、"_"
            cleaned_title = re.sub(r"[_\-\s|]+$", "", cleaned_title).strip()

            # --- 去重键：优先用 URL，URL 为空时用清洗后的标题 ---
            key = normalized_url if normalized_url else cleaned_title.lower()
            if not key:
                unique.append(r)
                continue

            if key in seen_keys:
                continue
            seen_keys.add(key)
            unique.append(r)

        return unique

    async def _jina_execute(self, query: str, top_n: int) -> dict[str, Any]:
        if not self.jina_key:
            raise RuntimeError(
                "WebSearchTool (jina backend) requires JINA_API_KEY. "
                "Set JINA_API_KEY in .env or .env.local."
            )
        encoded_query = quote(query, safe="")
        endpoint = self.jina_endpoint.rstrip("/") + "/" + encoded_query
        headers = {
            "Accept": "text/plain",
            "X-Top-N": str(max(1, top_n)),
            "X-Respond-With": "text",
        }
        if self.jina_key:
            headers["Authorization"] = f"Bearer {self.jina_key}"

        try:
            session = self._get_session()
            async with session.get(
                endpoint,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                text = await resp.text()
                if resp.status != 200:
                    return {
                        "query": query,
                        "results": [],
                        "total": 0,
                        "error": f"Jina Search error: HTTP {resp.status}: {text[:300]}",
                    }
        except Exception as e:
            return {
                "query": query,
                "results": [],
                "total": 0,
                "error": f"Jina Search network error: {e}",
            }

        results = self._parse_jina_search_text(text, top_n)
        if not results:
            results = [{
                "title": "Jina Search Summary",
                "url": endpoint,
                "snippet": text[:1500],
            }]

        return {
            "query": query,
            "results": self._deduplicate_results(results),
            "total": len(results),
            "source": "jina",
        }

    @staticmethod
    def _parse_jina_search_text(text: str, top_n: int) -> list[dict[str, str]]:
        blocks = re.split(r"\n(?=Title:\s*)", text or "")
        results: list[dict[str, str]] = []
        for block in blocks:
            title_match = re.search(r"^Title:\s*(.+)$", block, flags=re.MULTILINE)
            url_match = re.search(r"^URL Source:\s*(.+)$", block, flags=re.MULTILINE)
            if not title_match and not url_match:
                continue
            title = title_match.group(1).strip() if title_match else "Jina Search Result"
            url = url_match.group(1).strip() if url_match else ""
            snippet = re.sub(r"^Title:\s*.+$", "", block, flags=re.MULTILINE)
            snippet = re.sub(r"^URL Source:\s*.+$", "", snippet, flags=re.MULTILINE)
            snippet = re.sub(r"^Markdown Content:\s*", "", snippet, flags=re.MULTILINE).strip()
            results.append({
                "title": title,
                "url": url,
                "snippet": snippet[:1200],
            })
            if len(results) >= top_n:
                break
        return results

    async def _metaso_execute(self, query: str, top_n: int) -> dict[str, Any]:
        """秘塔AI搜索后端。

        文档: https://metaso.cn/open
        特点: 中文语义搜索强，支持 detail / concise / research 模式。
        """
        if not self.metaso_key:
            raise RuntimeError(
                "WebSearchTool (metaso 后端) 需要 API Key。\n"
                "请在 .env 或 .env.local 中设置 METASO_API_KEY，\n"
                "或访问 https://metaso.cn/open 注册获取。\n"
                "如需 Mock 模式，请显式使用 MockWebSearchTool()"
            )

        payload = {
            "question": query,
            "lang": "zh",
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self.metaso_key}",
            "Content-Type": "application/json",
        }

        try:
            session = self._get_session()
            async with session.post(
                self.metaso_endpoint,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                data = await resp.json()
                if resp.status != 200 or data.get("errCode"):
                    error_msg = data.get("errMsg", f"HTTP {resp.status}")
                    return {
                        "query": query,
                        "results": [],
                        "total": 0,
                        "error": f"秘塔AI 错误: {error_msg}",
                    }
        except Exception as e:
            return {
                "query": query,
                "results": [],
                "total": 0,
                "error": f"秘塔AI 网络错误: {e}",
            }

        # 解析秘塔响应
        results: list[dict] = []
        result_data = data.get("data", {})

        # 1. 优先把 text 字段（秘塔 AI 整理的完整答案）作为高价值结果
        text = result_data.get("text", "")
        if text:
            results.append({
                "title": "秘塔AI搜索总结",
                "url": "",
                "snippet": text[:1500],  # 给足上下文，让 LLM 能直接总结
            })

        # 2. 附加参考文献列表（用于溯源）
        refs = result_data.get("references", [])
        for item in refs[:top_n]:
            snippet_parts = []
            if item.get("title"):
                snippet_parts.append(item["title"])
            if item.get("article_type"):
                snippet_parts.append(f"类型: {item['article_type']}")
            if item.get("date"):
                snippet_parts.append(f"日期: {item['date']}")
            results.append({
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": " | ".join(snippet_parts)[:500],
            })

        return {
            "query": query,
            "results": results,
            "total": len(results),
            "source": "metaso",
        }
