"""The shared polite HTTP layer: what it retries, how long it waits, what it caches."""
import http.client
import json
import os
import tempfile
import unittest
import urllib.error
from unittest import mock


class _Reply:
    def __init__(self, body=b"{}", error=None):
        self.body, self.error = body, error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        if self.error:
            raise self.error
        return self.body


def _urlopen(*outcomes):
    """A fake urlopen: each outcome is an exception to raise or a _Reply to return."""
    calls = []

    def fake(request, timeout=None):
        outcome = outcomes[len(calls)]
        calls.append(request.full_url)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome
    return fake, calls


class TestPoliteGet(unittest.TestCase):
    def _get(self, *outcomes, **kw):
        from geochallenge import util
        fake, calls = _urlopen(*outcomes)
        slept = []
        with mock.patch.object(util.urllib.request, "urlopen", fake), \
                mock.patch.object(util, "_rate_limit"), \
                mock.patch.object(util.time, "sleep", side_effect=slept.append):
            body = util.polite_get("https://example.org/api", **kw)
        return body, calls, slept

    def test_a_connection_dropped_before_the_reply_is_retried(self):
        body, calls, _ = self._get(http.client.RemoteDisconnected("closed"), _Reply(b"ok"))
        self.assertEqual((body, len(calls)), (b"ok", 2))

    def test_a_reply_cut_off_while_reading_is_retried(self):
        body, calls, _ = self._get(_Reply(error=http.client.IncompleteRead(b"par")),
                                   _Reply(error=ConnectionResetError("reset")), _Reply(b"ok"))
        self.assertEqual((body, len(calls)), (b"ok", 3))

    def test_dropped_connections_every_time_end_in_one_runtime_error(self):
        from geochallenge import util
        with self.assertRaises(RuntimeError):
            self._get(*[http.client.RemoteDisconnected("closed")] * 5)
        self.assertTrue(issubclass(http.client.RemoteDisconnected, util.TRANSIENT_ERRORS))

    def test_a_huge_retry_after_is_capped(self):
        from geochallenge import util
        busy = urllib.error.HTTPError("https://example.org/api", 429, "Too Many Requests",
                                      {"Retry-After": "3600"}, None)
        body, _, slept = self._get(busy, busy, _Reply(b"ok"))
        self.assertEqual(body, b"ok")
        self.assertEqual(len(slept), 2)
        self.assertTrue(all(delay <= util.RETRY_AFTER_MAX for delay in slept), slept)

    def test_a_client_error_is_not_retried(self):
        missing = urllib.error.HTTPError("https://example.org/api", 404, "Not Found", {}, None)
        with self.assertRaises(urllib.error.HTTPError):
            self._get(missing, _Reply(b"never"))


class TestCachedJson(unittest.TestCase):
    def _call(self, tmp, replies):
        from geochallenge import util
        with mock.patch.object(util, "cache_dir", return_value=tmp), \
                mock.patch.object(util, "polite_get",
                                  side_effect=[json.dumps(r).encode() for r in replies]) as get:
            first = util.cached_json("https://example.org/w/api.php", {"q": "x"}, ("t",))
            second = util.cached_json("https://example.org/w/api.php", {"q": "x"}, ("t",))
        return first, second, get.call_count

    def test_an_answer_is_cached_and_a_cache_hit_makes_no_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second, calls = self._call(tmp, [{"query": {"pages": {}}}])
            self.assertEqual(first, second)
            self.assertEqual(calls, 1)
            self.assertEqual(len(os.listdir(tmp)), 1)

    def test_an_error_reply_is_returned_but_never_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second, calls = self._call(
                tmp, [{"error": {"code": "maxlag"}}, {"query": {"pages": {}}}])
            self.assertIn("error", first)
            self.assertEqual(second, {"query": {"pages": {}}})
            self.assertEqual(calls, 2)  # the error was not served from the cache


class TestReverseGeocoderCache(unittest.TestCase):
    def test_a_failed_lookup_is_not_cached(self):
        from geochallenge.agent import loop
        replies = [RuntimeError("request failed after 5 tries"), {"display_name": "Somewhere"}]

        def reverse(lat, lon):
            outcome = replies.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("geochallenge.sites.CACHE_ROOT", tmp), \
                mock.patch("geochallenge.providers.nominatim.reverse", side_effect=reverse):
            self.assertIsNone(loop.reverse_geocoder_cached(10.0, 20.0))
            self.assertEqual(loop.reverse_geocoder_cached(10.0, 20.0), "Somewhere")
            self.assertEqual(loop.reverse_geocoder_cached(10.0, 20.0), "Somewhere")  # cached now
            self.assertEqual(replies, [])


if __name__ == "__main__":
    unittest.main()
