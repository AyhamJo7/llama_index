"""async_add behaviour, with the Vespa application replaced so no Docker is needed."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from llama_index.core.schema import TextNode
from llama_index.vector_stores.vespa import VespaVectorStore


class FakeAsyncApp:
    def __init__(self, error=None):
        self.error = error
        self.in_flight = 0
        self.max_in_flight = 0

    async def feed_data_point(self, data_id, **kwargs):
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0)
        self.in_flight -= 1
        if self.error:
            raise self.error
        return f"response-{data_id}"

    @asynccontextmanager
    async def asyncio(self, **kwargs):
        yield self


def make_store(monkeypatch, app):
    monkeypatch.setattr(VespaVectorStore, "_deploy", lambda self: app)
    return VespaVectorStore()


NODES = [TextNode(id_=str(i), text=f"text {i}") for i in range(3)]


@pytest.mark.asyncio
async def test_async_add_returns_ids_and_reports_each_response(monkeypatch):
    store = make_store(monkeypatch, FakeAsyncApp())
    reported = []

    ids = await store.async_add(NODES, callback=lambda r, i: reported.append((r, i)))

    assert ids == ["0", "1", "2"]
    assert sorted(reported) == [(f"response-{i}", i) for i in ids]


@pytest.mark.asyncio
async def test_async_add_limits_concurrent_requests(monkeypatch):
    app = FakeAsyncApp()
    store = make_store(monkeypatch, app)

    await store.async_add(NODES, callback=None, num_concurrent_requests=1)

    assert app.max_in_flight == 1


@pytest.mark.asyncio
async def test_async_add_raises_the_feed_error(monkeypatch):
    store = make_store(monkeypatch, FakeAsyncApp(error=ConnectionError("down")))

    with pytest.raises(ConnectionError, match="down"):
        await store.async_add(NODES)


@pytest.mark.asyncio
async def test_async_add_with_no_nodes(monkeypatch):
    store = make_store(monkeypatch, FakeAsyncApp())

    assert await store.async_add([]) == []


@pytest.mark.asyncio
async def test_async_add_finishes_the_batch_before_raising(monkeypatch):
    class OneFeedFails(FakeAsyncApp):
        completed = []
        completed_at_close = None

        async def feed_data_point(self, data_id, **kwargs):
            if data_id == "0":
                raise ConnectionError("down")
            for _ in range(5):
                await asyncio.sleep(0)
            self.completed.append(data_id)

        @asynccontextmanager
        async def asyncio(self, **kwargs):
            try:
                yield self
            finally:
                self.completed_at_close = sorted(self.completed)

    app = OneFeedFails()
    store = make_store(monkeypatch, app)

    with pytest.raises(ConnectionError, match="down"):
        await store.async_add(NODES, callback=None)

    assert app.completed_at_close == ["1", "2"]


@pytest.mark.asyncio
async def test_async_add_survives_a_failing_callback(monkeypatch):
    store = make_store(monkeypatch, FakeAsyncApp())

    def broken_callback(response, doc_id):
        raise RuntimeError("telemetry down")

    assert await store.async_add(NODES, callback=broken_callback) == ["0", "1", "2"]
