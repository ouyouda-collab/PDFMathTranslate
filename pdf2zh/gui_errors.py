"""User-facing validation and error descriptions for the translation UI."""

import re

import requests


class ScanNeedsOCR(ValueError):
    def __init__(self):
        super().__init__("所选页面没有可供翻译的文字。请先对原书做 OCR 文字识别，再提交识别后的 PDF。")


def parse_page_range(value: str, page_count: int) -> list[int]:
    """Validate one-based PDF page numbers before converting to zero-based indices."""
    if not value or not value.strip():
        raise ValueError("请填写页码，例如 12-17 或 1,3,6-10。")
    pages = set()
    for part in value.replace("，", ",").split(","):
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", part)
        if not match:
            raise ValueError("页码格式不正确。请使用 12-17 或 1,3,6-10。")
        start = int(match[1])
        end = int(match[2] or match[1])
        if not 1 <= start <= end <= page_count:
            raise ValueError(
                f"页码超出范围或起止顺序错误：{part.strip()}。"
                f"这份 PDF 共 {page_count} 页，允许范围为 1-{page_count}（包含封面）。"
            )
        pages.update(range(start - 1, end))
    return sorted(pages)


def _exception_chain(error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        yield error
        attempt = getattr(error, "last_attempt", None)
        nested = attempt.exception() if attempt is not None and attempt.failed else None
        error = nested or error.__cause__ or error.__context__


def describe_translation_error(error: Exception, service: str, secrets=()) -> str:
    """Classify wrapped provider errors without echoing credentials or request URLs."""
    chain = list(_exception_chain(error))
    details = " ".join(str(item) for item in chain).lower()
    names = " ".join(
        f"{type(item).__name__} {getattr(item, 'error_type', '')}" for item in chain
    ).lower()
    status = None
    for item in chain:
        response = getattr(item, "response", None)
        status = getattr(item, "status_code", None) or getattr(response, "status_code", None)
        if status:
            break
    prefix = f"翻译失败（服务：{service}）"
    google_error = re.search(r"Google HTTP [45]\d\d：[^\n]+", str(error))
    if isinstance(error, ScanNeedsOCR):
        reason = str(error)
    elif google_error:
        reason = google_error[0]
    elif status == 429 or "ratelimiterror" in names:
        if "insufficient_quota" in details or "exceeded your current quota" in details:
            reason = "API 额度不足（HTTP 429）。请检查对应 API 账户的余额和额度。"
        elif service == "Google":
            reason = "Google 请求被限流（HTTP 429）。本次翻译已停止，可随时点击 Translate 手动重试，程序不设置冷却等待。"
        else:
            reason = "接口请求过于频繁（HTTP 429）。请降低 number of threads，稍后重试，或检查 API 账户限额。"
    elif status == 401 or "authenticationerror" in names:
        reason = "API 密钥无效或缺失（HTTP 401）。请检查密钥及其对应的服务地址。"
    elif status == 403 or "permissiondeniederror" in names:
        reason = "接口拒绝访问（HTTP 403）。请检查账户、模型权限和服务访问限制。"
    elif "invalid model id" in details or "model_not_found" in details:
        reason = "模型 ID 无效或当前账户无权使用该模型。请修改 MODEL，填写接口支持的完整模型 ID（注意空格、连字符和大小写），再点击 Translate。"
    elif status == 404 or "notfounderror" in names:
        reason = "接口地址或模型不存在（HTTP 404）。请检查 BASE_URL 和 MODEL 是否匹配。"
    elif "没有进度" in details:
        reason = str(chain[-1])
    elif "subprocess" in details and ("exited unexpectedly" in details or "closed unexpectedly" in details or "crashed" in details):
        reason = "本地处理子进程异常退出，已停止等待并保留已保存批次。请点击 Translate 续译；若同一批次再次失败，可查看日志定位。不是翻译完成。 "
    elif "google 浏览器请求失败" in details:
        reason = "Google 浏览器请求失败（Failed to fetch），浏览器未提供 HTTP 状态，可能是网络异常或服务限制。已降低并发并重试，仍未恢复；已保存进度保留。请保持网页打开，检查网络后点击 Translate 续译，无需清除缓存。"
    elif "timeout" in names:
        reason = "请求超时。请检查网络、代理及服务可用性，或降低并发后重试。"
    elif "connection" in names or "proxyerror" in names or "sslerror" in names:
        reason = "无法连接翻译服务。请检查网络、代理、服务地址及证书配置。"
    elif "no space left on device" in details or "enospc" in details or "disk full" in details:
        reason = "磁盘空间不足，无法保存 PDF。请先释放磁盘空间；已保存的翻译批次会保留，释放空间后可继续。"
    elif "coreml" in details and ("saving" in details or "initialization" in details):
        reason = "本地 CoreML 版面模型初始化失败，可能是临时磁盘空间不足。请释放磁盘空间后点击 Translate 续译；已保存批次会保留。"
    elif "contains no paragraphs" in details:
        reason = "当前页面没有可翻译的文字段落，可能是纯图片或空白页。图片文字需要先做 OCR；已保存的翻译批次会保留。"
    elif "scanned pdf" in details:
        reason = "当前批次被识别为扫描页或图片页。图片中的文字需要先做 OCR；带文字图层的混合图文文件可使用 precise 扫描兼容处理。已保存的批次会保留。"
    elif "ocr" in details or "tessdata" in details or "pooch" in details:
        reason = "扫描页 OCR 失败。请确认已安装 OCR 扩展、语言数据可下载，并正确选择原文语言。"
    elif ("submodule" in details and ("not found" in details or "not initialized" in details)) or "kernel 'precise' is not available" in details:
        reason = "precise 内核尚未安装完整。请先选择 fast，或完成 precise 内核安装。"
    elif isinstance(error, FileNotFoundError):
        reason = "找不到输入文件或所需资源。请重新上传 PDF 后重试。"
    elif status and status >= 500:
        reason = f"翻译服务暂时异常（HTTP {status}）。请稍后重试或切换服务。"
    else:
        # Unexpected errors still need actionable detail, but never expose URLs/keys.
        detail = str(chain[-1])
        detail = re.sub(r"https?://\S+", "[服务地址]", detail)
        detail = re.sub(r"sk-[A-Za-z0-9_-]+", "[密钥已隐藏]", detail)
        detail = re.sub(
            r"(?i)((?:api[_-]?key|authorization|token|password)\s*[:=]\s*)[^\s,;]+",
            r"\1[已隐藏]", detail,
        )
        reason = f"{type(chain[-1]).__name__}：{detail[:400]}。请检查输入和配置；若仍失败，可查看启动终端的详细日志。"
    message = f"{prefix}\n\n{reason}"
    for secret in secrets:
        if secret:
            message = message.replace(str(secret), "[密钥已隐藏]")
    return message


def should_pause_translation_queue(error):
    """Stop a directory run on shared service failures, including worker wrappers."""
    for item in _exception_chain(error):
        response = getattr(item, "response", None)
        status = getattr(item, "status_code", None) or getattr(response, "status_code", None)
        kind = getattr(item, "error_type", "").lower()
        if (status in (401, 403, 404, 429) or (status and status >= 500)
                or isinstance(item, (requests.RequestException, TimeoutError))
                or kind in ("timeout", "connectionerror", "proxyerror", "sslerror")
                or "浏览器" in str(item)):
            return True
    return False


def account_failure(error):
    """Only terminal rate/credential errors block dispatch for this account."""
    for item in _exception_chain(error):
        response = getattr(item, "response", None)
        status = getattr(item, "status_code", None) or getattr(response, "status_code", None)
        if str(status) in {"401", "403", "429"}:
            return True
        if type(item).__name__ in {"AuthenticationError", "PermissionDeniedError", "RateLimitError"}:
            return True
    return False
