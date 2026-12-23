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

    def test_a_busy_host_s_wait_is_capped_and_kept_by_the_next_request(self):
        # the wait also followed the last try: one refused lookup held up its command for
        # 60 s more, five tries for 300 s, and only then said that it had failed
        from geochallenge import util
        busy = urllib.error.HTTPError("https://example.org/api", 429, "Too Many Requests",
                                      {"Retry-After": "3600"}, None)
        clock = [1000.0]
        fake, calls = _urlopen(busy, busy, _Reply(b"ok"), _Reply(b"other"))
        with mock.patch.object(util.urllib.request, "urlopen", fake), \
                mock.patch.dict(util._next_slot, clear=True), \
                mock.patch.object(util.time, "time", side_effect=lambda: clock[0]), \
                mock.patch.object(util.time, "sleep", side_effect=lambda seconds:
                                  clock.__setitem__(0, clock[0] + seconds)):
            with self.assertRaises(RuntimeError):
                util.polite_get("https://example.org/api", tries=2)
            self.assertEqual(clock[0], 1000.0 + util.RETRY_AFTER_MAX)  # one wait, not two
            util._rest("example.org", 1)  # another thread's shorter wait does not cut it
            self.assertEqual(util.polite_get("https://example.org/b"), b"ok")
            self.assertEqual(clock[0], 1000.0 + 2 * util.RETRY_AFTER_MAX)
            self.assertEqual(util.polite_get("https://example.net/c"), b"other")
            self.assertEqual(clock[0], 1000.0 + 2 * util.RETRY_AFTER_MAX)  # another host
        self.assertEqual(len(calls), 4)

    def test_a_host_that_blocks_us_is_left_alone_for_a_while(self):
        # 2026-12-22: Nominatim answered 629 to everything, and each of a page's names
        # waited 31 s for five more refusals
        from geochallenge import util
        for code in (509, 629):
            blocked = urllib.error.HTTPError("https://example.org/api", code, "",
                                             {"Retry-After": "0"}, None)
            with mock.patch.dict(util._blocked_until, clear=True):
                with self.assertRaisesRegex(RuntimeError, f"example.org .*HTTP {code}"):
                    self._get(blocked)  # one request: a second would find no reply here
                with self.assertRaisesRegex(RuntimeError, "example.org"):
                    self._get()  # and then none at all
                until, why = util._blocked_until["example.org"]
                util._blocked_until["example.org"] = (until - util.BLOCKED_PAUSE_S, why)
                self.assertEqual(self._get(_Reply(b"ok"))[0], b"ok")
                util._blocked_until["example.org"] = (float("inf"), why)
                with mock.patch.object(util.urllib.request, "urlopen",
                                       return_value=_Reply(b"ok")):  # another host is asked
                    self.assertEqual(util.polite_get("https://example.net/a", min_interval=0),
                                     b"ok")

    def test_a_command_says_which_service_did_not_answer(self):
        # `geocode-name` answered "0 hits" for every place while Nominatim refused them all
        import contextlib
        import io
        from geochallenge import cli, util
        from geochallenge.agent.loop import Executor
        for code in (629, 403):
            refused = urllib.error.HTTPError("https://example.org/search", code, "", {}, None)
            with tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.dict(util._blocked_until, clear=True), \
                    mock.patch.object(util.time, "sleep"), \
                    mock.patch.object(util.urllib.request, "urlopen", side_effect=refused), \
                    mock.patch("geochallenge.sites.CACHE_ROOT", tmp):
                answers = [Executor().run(["geocode-name", name])
                           for name in ("Kelmora", "Fortville")]
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    cli.main(["--json", "geocode-name", "Glenmoor"])
                answers.append(json.loads(printed.getvalue()))
                args = cli.build_parser().parse_args(["geocode-name", "Glenmoor"])
                args.func = lambda _args: (util.no_answer("Photon") or {}, "a table")
                _obj, text = cli.call(args)
                self.assertRegex(text, r"\Awarning: no answer from Photon.*\na table\Z")
                quiet = Executor().run(["clues-to-countries", "--fact", "phone=+62"])
            for answer in answers:
                self.assertEqual((answer["count"], list(answer)[0]), (0, "warning"))
                self.assertIn("no answer from Nominatim, Photon, Wikidata", answer["warning"])
            self.assertNotIn("warning", str(quiet))  # it asked nobody

    def test_a_busy_host_is_asked_again(self):
        busy = urllib.error.HTTPError("https://example.org/api", 503, "Busy", {}, None)
        with self.assertRaises(RuntimeError):
            self._get(*[busy] * 5)
        self.assertEqual(self._get(busy, _Reply(b"ok"))[0], b"ok")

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

    def test_answers_are_kept_where_there_is_no_cache_folder(self):
        """A plugin has none: every repeated question went to Nominatim again."""
        from geochallenge import sites
        from geochallenge.agent import loop
        with tempfile.TemporaryDirectory() as tmp:
            own, checkout = os.path.join(tmp, "own"), os.path.join(tmp, "checkout", ".cache")
            with mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": own}), \
                    mock.patch.object(sites, "CACHE_ROOT", checkout), \
                    mock.patch("geochallenge.providers.nominatim.reverse",
                               return_value={"display_name": "Somewhere"}) as reverse, \
                    mock.patch("geochallenge.providers.nominatim.search",
                               return_value=[{"lat": "1", "lon": "2"}]) as search:
                for kept_in in (own, checkout):  # a benchmark's runs share the checkout's
                    for _call in range(2):
                        self.assertEqual(loop.reverse_geocoder_cached(10.0, 20.0), "Somewhere")
                        sites.geocode("Kelmora")
                    self.assertEqual(sorted(os.listdir(kept_in)),
                                     ["geocode_cache.json", "reverse_cache.json"])
                    self.assertEqual((reverse.call_count, search.call_count), (1, 1))
                    reverse.reset_mock(), search.reset_mock()
                    os.makedirs(checkout, exist_ok=True)


if __name__ == "__main__":
    unittest.main()
