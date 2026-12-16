"""providers.overpass politeness: server marks, back-off, pacing, per-host lock, counters.

Offline: urllib's urlopen is replaced by a scripted fake (unknown hosts fail the test),
the clock is fake and every cache goes to a temp dir. No request leaves the machine.
"""
import email.message
import io
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
from unittest import mock

from geochallenge.providers import overpass

TMP = os.environ.get("TMPDIR") or tempfile.gettempdir()
A = "https://a.example/api/interpreter"
B = "https://b.example/api/interpreter"
OK = '{"elements": []}'
BAN = ("<html><body><p>Error: Your queries are permanently banned. Please contact "
       "the server operator.</p></body></html>")
RATE = ("<p><strong>Error</strong>: runtime error: open64: 0 Success /osm3s_osm_base "
        "Dispatcher_Client::request_read_and_idx::rate_limited. Please check /api/status "
        "for the quota of your IP address.</p>")
BUSY = ("<p><strong>Error</strong>: runtime error: open64: 0 Success /osm3s_osm_base "
        "Dispatcher_Client::request_read_and_idx::timeout. The server is probably too busy "
        "to handle your request.</p>")


class FakeClock:
    def __init__(self, start):
        self.now = start
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(round(seconds, 3))
        self.now += max(0.0, seconds)


class Reply:
    def __init__(self, body):
        self.body = body.encode("utf-8")

    def read(self, size=-1):
        return self.body if size is None or size < 0 else self.body[:size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeNet:
    """urlopen stand-in. ``script[url]`` is a list of answers used in turn (the last one
    repeats): a body string (HTTP 200), (status, body[, retry_after]) for an HTTP error, or
    an exception instance to raise."""

    def __init__(self, script):
        self.script = {url: list(answers) for url, answers in script.items()}
        self.calls = []

    def __call__(self, request, timeout=None):
        url = request.full_url
        self.calls.append(url)
        if url not in self.script:
            raise AssertionError(f"unexpected request to {url}")
        answers = self.script[url]
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, tuple):
            status, body = answer[0], answer[1]
            headers = email.message.Message()
            if len(answer) > 2:
                headers["Retry-After"] = str(answer[2])
            raise urllib.error.HTTPError(url, status, "error", headers,
                                         io.BytesIO(body.encode("utf-8")))
        return Reply(answer)

    def count(self, url):
        return self.calls.count(url)


class PoliteCase(unittest.TestCase):
    servers = f"{A},{B}"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.addCleanup(self.tmp.cleanup)
        # noon UTC today: no test straddles midnight, and cache files written now are fresh
        self.clock = FakeClock(int(time.time()) // 86400 * 86400 + 12 * 3600.0)
        self.stderr = io.StringIO()
        self.net = FakeNet({})
        patches = [
            mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self.tmp.name,
                                         "GEOCHALLENGE_OVERPASS": self.servers}),
            mock.patch.object(overpass.time, "time", self.clock.time),
            mock.patch.object(overpass.time, "sleep", self.clock.sleep),
            mock.patch.object(overpass, "_sleep", self.clock.sleep),
            mock.patch.object(overpass, "_monotonic", self.clock.time),
            mock.patch.object(overpass.urllib.request, "urlopen",
                              side_effect=lambda request, timeout=None: self.net(request,
                                                                                 timeout)),
            mock.patch("sys.stderr", self.stderr),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        overpass._forget()
        self.addCleanup(overpass._forget)
        self.n = 0

    def script(self, **answers):
        self.net.script = {{"a": A, "b": B}[key]: list(value) for key, value in answers.items()}

    def ask(self, first=None, **kwargs):
        """A fresh query (never cached); ``first`` forces the server tried first."""
        if first is not None:
            overpass._RR[0] = overpass.endpoints().index(first)
        self.n += 1
        return overpass.query(f"[out:json];node({self.n});out;", **kwargs)

    def state(self):
        with open(overpass.state_path(), encoding="utf-8") as handle:
            return json.load(handle)

    def server(self, url):
        return self.state()["servers"].get(overpass._host(url), {})


class TestBan(PoliteCase):
    def test_ban_reply_marks_the_server_and_later_queries_skip_it(self):
        self.script(a=[(403, BAN)], b=[OK])
        self.assertEqual(self.ask(first=A), {"elements": []})
        record = self.server(A)
        self.assertEqual(record["kind"], "ban")
        self.assertAlmostEqual(record["until"], self.clock.now + overpass.BAN_TTL, places=3)
        self.assertIn("permanently banned", record["reason"])
        for _ in range(4):  # both rotation orders: never asked again
            self.ask()
        self.ask(first=A)
        self.assertEqual(self.net.count(A), 1)
        log = self.stderr.getvalue()
        self.assertEqual(log.count("a.example"), 1)  # logged once, with the reason
        self.assertIn("banned", log)

    def test_the_mark_survives_a_new_process_and_expires_after_the_ttl(self):
        self.script(a=[(403, BAN), OK], b=[OK])
        self.ask(first=A)
        overpass._forget()  # a new process: only the state file remembers
        self.ask(first=A)
        self.assertEqual(self.net.count(A), 1)
        self.assertIn("skipping a.example", self.stderr.getvalue())
        self.clock.now += overpass.BAN_TTL + 1
        self.ask(first=A)
        self.assertEqual(self.net.count(A), 2)
        self.assertEqual(self.net.calls[-1], A)
        self.assertNotIn("kind", self.server(A))

    def test_ban_text_in_a_200_page_or_a_remark_counts_too(self):
        self.script(a=[BAN], b=[OK])
        self.ask(first=A)
        self.assertEqual(self.server(A)["kind"], "ban")
        self.script(b=[json.dumps({"elements": [], "remark": "Your IP is banned"})])
        os.environ["GEOCHALLENGE_OVERPASS"] = B
        with self.assertRaises(RuntimeError):
            self.ask()
        self.assertEqual(self.server(B)["kind"], "ban")

    def test_every_server_banned_raises_without_a_request(self):
        self.script(a=[(403, BAN)], b=[(403, BAN)])
        with self.assertRaises(RuntimeError):
            self.ask(first=A)
        calls = len(self.net.calls)
        self.assertEqual(calls, 2)
        with self.assertRaises(RuntimeError) as caught:
            self.ask()
        self.assertEqual(len(self.net.calls), calls)
        self.assertIn("GEOCHALLENGE_OVERPASS", str(caught.exception))
        self.assertIn("ban", str(caught.exception))

    def test_a_server_whose_database_is_gone_rests_one_hour_then_is_last_resort(self):
        broken = ("OSM3S Response ... Error : runtime error: open64: 2 No such file or "
                  "directory /osm3s_osm_base Dispatcher_Client::1")
        self.script(a=[broken, (504, broken)], b=[OK, OK, OK])
        self.ask(first=A)  # a 200 page: answered by b, a marked broken
        record = self.server(A)
        self.assertEqual(record["kind"], "broken")
        self.assertAlmostEqual(record["until"] - self.clock.now, overpass.DOWN_TTL, places=3)
        self.ask(first=A)
        self.assertEqual(self.net.count(A), 1)  # skipped while another server answers
        self.assertIn("database is unavailable", self.stderr.getvalue())
        os.environ["GEOCHALLENGE_OVERPASS"] = A  # alone: tried anyway, as a last resort
        with self.assertRaises(RuntimeError):
            self.ask()
        self.assertGreater(self.net.count(A), 1)  # tried (each of the 3 rounds), never waited for
        self.assertEqual(overpass.classify(504, broken), "broken")  # not a 15 s back-off
        self.assertEqual(overpass.classify(200, "runtime error: open64: 2 No such file"),
                         "broken")
        self.assertEqual(overpass.classify(504, BUSY), "busy")  # errno 0 + timeout: crowded

    def test_a_plain_403_rests_the_server_one_hour(self):
        self.script(a=[(403, "Forbidden"), OK], b=[OK])
        self.ask(first=A)
        record = self.server(A)
        self.assertEqual(record["kind"], "forbidden")
        self.assertAlmostEqual(record["until"] - self.clock.now, overpass.DOWN_TTL, places=3)
        self.ask(first=A)
        self.assertEqual(self.net.count(A), 1)
        self.clock.now += overpass.DOWN_TTL + 1
        self.ask(first=A)
        self.assertEqual(self.net.count(A), 2)


class TestConnectionFailures(PoliteCase):
    def refused(self):
        return urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))

    def test_two_failures_in_a_row_mark_the_server_for_an_hour(self):
        self.script(a=[self.refused()], b=[OK])
        self.ask(first=A)
        self.assertEqual(self.server(A).get("fails"), 1)
        self.assertNotIn("kind", self.server(A))      # one failure is not "repeatedly"
        self.ask(first=A)
        record = self.server(A)
        self.assertEqual(record["kind"], "down")
        self.assertAlmostEqual(record["until"] - self.clock.now, overpass.DOWN_TTL, places=3)
        self.ask(first=A)
        self.ask(first=A)
        self.assertEqual(self.net.count(A), 2)
        self.assertIn("connections to it keep failing", self.stderr.getvalue())
        self.clock.now += overpass.DOWN_TTL + 1
        self.script(a=[OK], b=[OK])
        self.ask(first=A)
        self.assertEqual(self.net.calls[-1], A)
        self.assertEqual(self.server(A), {})          # a reply clears the failure count

    def test_a_reply_in_between_resets_the_count(self):
        self.script(a=[self.refused(), OK, self.refused()], b=[OK])
        for _ in range(3):
            self.ask(first=A)
        self.assertNotIn("kind", self.server(A))
        self.assertEqual(self.server(A).get("fails"), 1)

    def test_servers_marked_down_are_still_tried_when_nothing_else_is_left(self):
        self.script(a=[self.refused()], b=[self.refused()])
        with self.assertRaises(RuntimeError):
            self.ask(first=A)  # 3 rounds: both marked down after the second
        self.assertEqual(self.server(A)["kind"], "down")
        self.assertEqual(self.server(B)["kind"], "down")
        self.script(a=[OK], b=[OK])
        self.assertEqual(self.ask(first=A), {"elements": []})  # a local outage is over

    def test_reply_timeouts_count_only_past_the_query_own_limit(self):
        os.environ["GEOCHALLENGE_OVERPASS"] = A
        self.script(a=[TimeoutError("timed out")])
        with self.assertRaises(RuntimeError):  # each try cut short by the budget
            overpass.query("[out:json][timeout:30];node(1);out;", timeout=60, budget_s=20)
        self.assertEqual(self.server(A), {})
        with self.assertRaises(RuntimeError):  # 90 s wait, the server may work 120 s
            overpass.query("[out:json][timeout:120];node(2);out;", timeout=90)
        self.assertEqual(self.server(A), {})
        with self.assertRaises(RuntimeError):  # no reply past its own limit: counts
            overpass.query("[out:json][timeout:30];node(3);out;", timeout=60)
        self.assertEqual(self.server(A)["kind"], "down")

    def test_a_connect_timeout_counts_whatever_the_query_limit(self):
        self.script(a=[urllib.error.URLError(TimeoutError("timed out"))], b=[OK])
        for _ in range(2):
            self.ask(first=A)  # no [timeout:] in the query: 180 s, longer than the wait
        self.assertEqual(self.server(A)["kind"], "down")

    def test_cut_off_json_naming_something_banned_marks_nothing(self):
        self.script(a=['{"elements": [{"type": "node", "tags": {"name": "Banned Books'],
                    b=[OK])
        self.ask(first=A)
        self.assertEqual(self.net.calls, [A, B])
        self.assertEqual(self.server(A), {})


class TestBackOff(PoliteCase):
    STATUS_A = "https://a.example/api/status"

    def test_429_rests_that_server_until_the_status_slot_time(self):
        self.script(a=[(429, RATE), OK], b=[OK])
        self.net.script[self.STATUS_A] = [
            "Connected as: 1\nRate limit: 2\n"
            "Slot available after: 2026-12-10T10:00:37Z, in 37 seconds.\n"
            "Slot available after: 2026-12-10T10:01:10Z, in 70 seconds.\n"
            "Currently running queries (pid, space limit, time limit, start time):\n"]
        self.ask(first=A)
        record = self.server(A)
        self.assertAlmostEqual(record["backoff_until"] - self.clock.now, 38.0, places=3)
        self.assertEqual(self.net.count(self.STATUS_A), 1)
        self.ask(first=A)
        self.ask(first=A)
        self.assertEqual(self.net.count(A), 1)  # not hammered: the next queries went to B
        self.assertIn("rate-limits this machine", self.stderr.getvalue())
        self.clock.now += 39
        self.ask(first=A)
        self.assertEqual(self.net.count(A), 2)
        self.assertNotIn("streak", self.server(A))  # an answer ends the streak

    def test_without_a_status_page_the_back_off_doubles(self):
        self.script(a=[(429, "Too Many Requests")], b=[OK])
        self.net.script[self.STATUS_A] = [urllib.error.URLError("no status here")]
        self.ask(first=A)
        self.assertAlmostEqual(self.server(A)["backoff_until"] - self.clock.now,
                               overpass.BACKOFF_BASE, places=3)
        self.clock.now += overpass.BACKOFF_BASE + 1
        self.ask(first=A)
        self.assertAlmostEqual(self.server(A)["backoff_until"] - self.clock.now,
                               2 * overpass.BACKOFF_BASE, places=3)
        self.assertEqual(self.server(A)["streak"], 2)

    def test_repeated_push_back_grows_even_when_the_status_shows_free_slots(self):
        self.script(a=[(429, RATE)], b=[OK])
        self.net.script[self.STATUS_A] = ["Rate limit: 2\n2 slots available now.\n"]
        self.ask(first=A)
        first = self.server(A)["backoff_until"] - self.clock.now
        self.assertAlmostEqual(first, overpass.MIN_INTERVAL, places=3)
        self.clock.now += first + 1
        self.ask(first=A)
        second = self.server(A)["backoff_until"] - self.clock.now
        self.assertGreaterEqual(second, overpass.BACKOFF_BASE)  # not another 2 s
        self.clock.now += second + 1
        self.ask(first=A)
        self.assertGreaterEqual(self.server(A)["backoff_until"] - self.clock.now,
                                2 * overpass.BACKOFF_BASE)
        self.assertEqual(self.net.count(A), 3)

    def test_retry_after_is_honoured(self):
        self.script(a=[(429, "slow down", 20)], b=[OK])
        self.ask(first=A)
        self.assertAlmostEqual(self.server(A)["backoff_until"] - self.clock.now, 21.0, places=3)
        self.assertNotIn(self.STATUS_A, self.net.calls)

    def test_an_overcrowded_server_backs_off_without_asking_its_status(self):
        self.script(a=[(504, BUSY)], b=[OK])
        self.ask(first=A)
        self.assertAlmostEqual(self.server(A)["backoff_until"] - self.clock.now,
                               overpass.BACKOFF_BASE, places=3)
        self.assertNotIn(self.STATUS_A, self.net.calls)

    def test_the_only_server_is_waited_for(self):
        os.environ["GEOCHALLENGE_OVERPASS"] = A
        self.script(a=[(429, RATE), OK])
        self.net.script[self.STATUS_A] = ["Slot available after: x, in 5 seconds.\n"]
        self.assertEqual(self.ask(), {"elements": []})
        self.assertEqual(self.net.count(A), 2)
        # round pause 2 s, then the rest of the 6 s back-off
        self.assertEqual(self.clock.sleeps, [2, 4.05])

    def test_a_long_back_off_on_every_server_fails_fast(self):
        os.environ["GEOCHALLENGE_OVERPASS"] = A
        self.script(a=[(429, RATE)])
        self.net.script[self.STATUS_A] = ["Slot available after: x, in 600 seconds.\n"]
        with self.assertRaises(RuntimeError) as caught:
            self.ask()
        self.assertIn("backoff", str(caught.exception))
        self.assertEqual(self.net.count(A), 1)

    def test_parse_status(self):
        self.assertEqual(overpass.parse_status("Rate limit: 2\n2 slots available now.\n"), 0.0)
        self.assertEqual(overpass.parse_status(
            "Slot available after: 2026-12-10T10:00:12Z, in 12 seconds.\n"
            "Slot available after: 2026-12-10T10:00:40Z, in 40 seconds.\n"), 12.0)
        self.assertIsNone(overpass.parse_status("<html>Not found</html>"))
        self.assertEqual(overpass.status_url(A), "https://a.example/api/status")
        self.assertIsNone(overpass.status_url("https://c.example/query"))


class TestPacing(PoliteCase):
    def test_one_host_gets_a_query_every_min_interval_at_most(self):
        os.environ["GEOCHALLENGE_OVERPASS"] = A
        self.script(a=[OK])
        self.ask()
        self.ask()
        self.assertEqual(self.clock.sleeps, [overpass.MIN_INTERVAL])
        self.clock.now += 5
        self.ask()
        self.assertEqual(self.clock.sleeps, [overpass.MIN_INTERVAL])

    def test_different_hosts_do_not_wait_for_each_other(self):
        self.script(a=[OK], b=[OK])
        self.ask(first=A)
        self.ask(first=B)
        self.assertEqual(self.clock.sleeps, [])

    def test_at_most_one_query_per_host_at_a_time(self):
        os.environ["GEOCHALLENGE_OVERPASS"] = A
        active, peak, guard = [0], [0], threading.Lock()

        def slow(request, timeout=None):
            with guard:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            threading.Event().wait(0.02)  # a real pause: the threads overlap
            with guard:
                active[0] -= 1
            return Reply(OK)

        overpass.urllib.request.urlopen.side_effect = slow
        threads = [threading.Thread(target=overpass.query, args=(f"[out:json];way({i});",))
                   for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(peak[0], 1)
        self.assertEqual(sum(day.get("a.example", 0)
                             for day in self.state()["counts"].values()), 4)


class TestConfigAndState(PoliteCase):
    def test_env_overrides_the_endpoint_list(self):
        os.environ["GEOCHALLENGE_OVERPASS"] = f" {B} , ,{B},{A}"
        self.assertEqual(overpass.endpoints(), [B, A])
        self.script(b=[OK])
        os.environ["GEOCHALLENGE_OVERPASS"] = B
        for _ in range(3):
            self.ask()
        self.assertEqual(self.net.calls, [B, B, B])
        del os.environ["GEOCHALLENGE_OVERPASS"]
        self.assertEqual(overpass.endpoints(), overpass.ENDPOINTS)

    def test_a_corrupt_state_file_is_tolerated_and_rewritten(self):
        self.script(a=[OK], b=[OK])
        for broken in ("{not json", "[1, 2]", '{"servers": [1], "counts": "x"}',
                       '{"servers": {"a.example": {"kind": "ban", "until": "soon"}},'
                       ' "counts": {"2026-12-10": {"a.example": "many"}}}', "\xff\xfe"):
            with open(overpass.state_path(), "w", encoding="latin-1") as handle:
                handle.write(broken)
            self.assertEqual(self.ask(first=A), {"elements": []})
            self.assertEqual(self.net.calls[-1], A)  # a malformed mark marks nothing
            self.assertIsInstance(self.state()["counts"], dict)

    def test_the_daily_counter_warns_past_the_soft_limit(self):
        os.environ["GEOCHALLENGE_OVERPASS"] = A
        self.script(a=[OK])
        with mock.patch.object(overpass, "SOFT_DAILY_LIMIT", 3):
            for _ in range(3):
                self.ask()
            self.assertNotIn("soft limit", self.stderr.getvalue())
            self.ask()
            self.ask()
        day = time.strftime("%Y-%m-%d", time.gmtime(self.clock.now))
        self.assertEqual(self.state()["counts"][day]["a.example"], 5)
        log = self.stderr.getvalue()
        self.assertEqual(log.count("soft limit"), 1)  # once per server and day
        self.assertIn("4 queries to a.example", log)
        self.assertIn("GEOCHALLENGE_OVERPASS", log)

    def test_old_days_are_dropped_from_the_counts(self):
        os.environ["GEOCHALLENGE_OVERPASS"] = A
        self.script(a=[OK])
        for _ in range(overpass.COUNT_DAYS + 2):
            self.ask()
            self.clock.now += 24 * 3600
        self.assertEqual(len(self.state()["counts"]), overpass.COUNT_DAYS)

    def test_a_syntax_error_is_not_sent_to_every_server(self):
        self.script(a=[(400, "<p>Error: line 1: parse error: ';' expected</p>")], b=[OK])
        with self.assertRaises(overpass.QueryRejected):
            self.ask(first=A)
        self.assertEqual(self.net.calls, [A])
        self.assertEqual(self.server(A), {})

    def test_cached_answers_send_nothing(self):
        self.script(a=[OK], b=[OK])
        overpass.query("[out:json];node(1);out;")
        overpass.query("[out:json];node(1);out;")
        self.assertEqual(len(self.net.calls), 1)


if __name__ == "__main__":
    unittest.main()
