() => {
  if (window.__pdf2zhGoogleBridge) window.__pdf2zhGoogleBridge.stop = true;
  const state = {stop: false};
  window.__pdf2zhGoogleBridge = state;
  const url = __BRIDGE_URL__;
  const token = __BRIDGE_TOKEN__;
  const local = async (path, payload) => {
    const response = await window.fetch(url + path, {
      method: 'POST', headers: {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token},
      body: JSON.stringify(payload), signal: AbortSignal.timeout(5000)
    });
    if (!response.ok) throw new Error('Browser bridge disconnected');
    return response.json();
  };
  const execute = async (job) => {
    let result;
    try {
      const endpoint = new URL('https://translate.googleapis.com/translate_a/single');
      for (const [k, v] of Object.entries({client:'gtx', dt:'t', sl:job.source, tl:job.target, q:job.text})) {
        endpoint.searchParams.set(k, v);
      }
      // Native browser fetch, with no spoofed UA or alternate endpoints.
      const response = await window.fetch(endpoint, {signal:AbortSignal.timeout(35000), redirect:'error'});
      result = {status:response.status, body:await response.text(), headers:{}};
      const retry = response.headers.get('Retry-After');
      if (retry) result.headers['Retry-After'] = retry;
    } catch (error) {
      result = {error:'Google 浏览器请求失败：' + error.message};
    }
    await local('/result', {id:job.id, result});
  };
  const run = async () => {
    while (!state.stop) {
      try {
        const job = await local('/poll', {});
        if (job && job.id) {
          // Python grants adaptive slots; dispatch each claimed job without
          // blocking the poll loop so the browser can fetch concurrently.
          execute(job).catch(() => {}); // Never replay a claimed job.

        }
      } catch (_) {
        // Back off only when disconnected. Successful polls already wait on
        // the server and wake immediately when the next paragraph is ready.
        await new Promise(resolve => setTimeout(resolve, 500));
      }
    }
  };
  run();
}
