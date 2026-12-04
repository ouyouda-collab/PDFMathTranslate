"""Loopback integration test. No external service is contacted."""
import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import requests
from pdf2zh.google_browser import start_browser_bridge, browser_response


class TestBrowserBridgeHTTP(unittest.TestCase):
    def test_authenticated_relay_and_origin_restriction(self):
        with patch.dict(os.environ, {}, clear=False):
            script, server = start_browser_bridge(7860)
            try:
                url = os.environ['PDF2ZH_GOOGLE_BROWSER_URL']
                token = os.environ['PDF2ZH_GOOGLE_BROWSER_TOKEN']
                with requests.Session() as client:
                    client.trust_env = False
                    self.assertEqual(client.post(url+'/poll',json={}).status_code,403)
                    client.headers['Authorization'] = 'Bearer ' + token
                    self.assertEqual(client.post(url+'/poll',json={},headers={'Origin':'https://untrusted.example'}).status_code,403)
                    self.assertEqual(client.options(url+'/poll',headers={'Origin':'http://[::1]:7860'}).headers['Access-Control-Allow-Origin'],'http://[::1]:7860')
                    self.assertIsNone(client.post(url+'/poll',json={}).json())
                    with ThreadPoolExecutor() as pool:
                        pending = pool.submit(browser_response, 'Hello', 'en', 'zh')
                        job = None
                        for _ in range(100):
                            job = client.post(url+'/poll',json={}).json()
                            if job:
                                break
                            time.sleep(.01)
                        self.assertEqual(job['text'],'Hello')
                        client.post(url+'/result',json={'id':job['id'],'result':{'status':200,'body':'[[["你好"]]]'}}).raise_for_status()
                        self.assertEqual(pending.result(timeout=2).json(),[[['你好']]])
                self.assertNotIn('__BRIDGE_TOKEN__',script)
            finally:
                server.shutdown()
                server.server_close()
