// Offline test: four native fetches overlap; results retain their job IDs.
const fs = require('fs');
const vm = require('vm');
const assert = require('node:assert/strict');
const source = fs.readFileSync('pdf2zh/google_browser.js', 'utf8')
  .replace('__BRIDGE_URL__', JSON.stringify('http://127.0.0.1:1234'))
  .replace('__BRIDGE_TOKEN__', JSON.stringify('test'));
(async () => {
  let claimed = 0, active = 0, peak = 0, calls = 0;
  const results = new Map();
  const window = {fetch:async (url, options) => {
    if (String(url).startsWith('https://translate.googleapis.com/')) {
      calls++; active++; peak = Math.max(peak, active);
      const text = new URL(url).searchParams.get('q');
      assert.equal(options.redirect, 'error');
      await new Promise(r => setTimeout(r, 30));
      active--;
      return {status:429, text:async ()=>text, headers:{get:()=> '900'}};
    }
    if (url.endsWith('/poll')) {
      if (claimed >= 4) return new Promise(()=>{});
      const id = String(claimed++);
      return {ok:true,json:async()=>({id, text:'text-'+id, source:'en', target:'zh'})};
    }
    const {id,result} = JSON.parse(options.body);
    assert.equal(result.body, 'text-'+id);
    results.set(id,result);
    if (results.size === 4) window.__pdf2zhGoogleBridge.stop = true;
    return {ok:true,json:async()=>true};
  }};
  vm.runInNewContext('(' + source + ')()', {window,URL,AbortSignal,setTimeout});
  for (let i=0;i<100 && results.size<4;i++) await new Promise(r=>setTimeout(r,10));
  assert.equal(results.size,4);
  assert.equal(calls,4);
  assert.equal(peak,4);
  for (const result of results.values()) assert.equal(result.status,429);
  console.log('Passed: four overlapping native fetches, correct job mapping, no browser retry');
})().catch(e=>{console.error(e);process.exitCode=1});
