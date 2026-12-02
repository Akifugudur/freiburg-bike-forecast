import httpx
import pytest

from bikecast import http


def client_answering(*answers):
    """A client whose requests get the given answers in turn (a status or an exception)."""
    calls = []

    def handler(request):
        answer = answers[len(calls)]
        calls.append(request)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer)

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_retries_timeouts_and_server_errors():
    client, calls = client_answering(httpx.ReadTimeout("slow"), 503, 200)

    assert http.get(client, "https://example.org", pause=0).status_code == 200
    assert len(calls) == 3


def test_does_not_retry_a_missing_file():
    client, calls = client_answering(404)

    assert http.get(client, "https://example.org", pause=0).status_code == 404
    assert len(calls) == 1


def test_gives_up_after_the_last_attempt():
    client, calls = client_answering(*[httpx.ConnectError("down")] * 3)

    with pytest.raises(httpx.ConnectError):
        http.get(client, "https://example.org", attempts=3, pause=0)
    assert len(calls) == 3
