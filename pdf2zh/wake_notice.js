() => {
    if (window.pdf2zhWakeNoticeInstalled) return;
    window.pdf2zhWakeNoticeInstalled = true;
    let lastTick = Date.now();
    let wasOffline = !navigator.onLine;
    const notify = () => {
        const notice = document.getElementById("pdf2zh-wake-notice");
        if (notice) notice.textContent = "检测到页面长时间暂停或网络重新连接。合盖休眠可能中断翻译请求；刷新页面后会恢复上次文件及后台任务进度。若任务已停止，请在任务列表中选中书籍并点击「续译」。";
    };
    const check = () => {
        const now = Date.now();
        if (now - lastTick > 60000) notify();
        lastTick = now;
    };
    window.setInterval(check, 10000);
    document.addEventListener("visibilitychange", check);
    window.addEventListener("pageshow", check);
    window.addEventListener("offline", () => { wasOffline = true; });
    window.addEventListener("online", () => {
        if (wasOffline) notify();
        wasOffline = false;
    });
}
