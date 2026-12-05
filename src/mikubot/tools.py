import json
import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

WEB_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "使用网络搜索获取最新网页信息、新闻、实时数据或你不确定的事实。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索关键词，建议简洁明确（1-128 个字符），支持 site: 等语法。",
                },
                "count": {
                    "type": "integer",
                    "description": "返回结果条数（1-20），不填则使用默认值。",
                    "minimum": 1,
                    "maximum": 20,
                },
            },
            "required": ["query"],
        },
    },
}


def _format_search_results(data: Any) -> str:
    """Format DeepSeek Search API JSON response into readable text for the LLM."""
    if not isinstance(data, dict):
        return json.dumps(data, ensure_ascii=False)

    # Support common result list keys returned by search endpoints
    items = (
        data.get("results")
        or data.get("data")
        or data.get("items")
        or data.get("web_pages")
    )
    if not isinstance(items, list) or not items:
        return json.dumps(data, ensure_ascii=False)

    lines: list[str] = []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            lines.append(f"[{idx}] {item}")
            continue
        title = item.get("title") or item.get("name") or "无标题"
        url = item.get("url") or item.get("link") or ""
        snippet = (
            item.get("content")
            or item.get("snippet")
            or item.get("summary")
            or item.get("description")
            or ""
        )
        # Keep individual page content bounded so context doesn't blow up
        if len(snippet) > 1200:
            snippet = snippet[:1200] + "..."
        lines.append(f"[{idx}] {title}\nURL: {url}\n内容: {snippet}")

    return "\n\n".join(lines)


async def deepseek_web_search(
    query: str,
    *,
    api_key: str,
    search_url: str = "https://api.deepseek.com/v1/tools/search",
    count: int = 5,
    ori_question: str | None = None,
    timeout: float = 20.0,
) -> str:
    """Call DeepSeek standalone Search API and return formatted results."""
    if not api_key:
        return "搜索失败：未配置 DEEPSEEK_API_KEY。"

    clean_query = query.strip()[:128]
    if not clean_query:
        return "搜索失败：搜索关键词不能为空。"

    payload: dict[str, Any] = {
        "query": clean_query,
        "count": max(1, min(int(count), 50)),
        "need_content": True,
    }
    if ori_question and ori_question.strip():
        payload["ori_question"] = ori_question.strip()[:128]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(search_url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return _format_search_results(data)
    except httpx.HTTPStatusError as exc:
        logger.warning("DeepSeek search HTTP %s: %s", exc.response.status_code, exc.response.text)
        return f"搜索接口返回错误（HTTP {exc.response.status_code}）：{exc.response.text[:300]}"
    except Exception as exc:
        logger.exception("DeepSeek search request failed")
        return f"搜索请求异常：{exc}"
