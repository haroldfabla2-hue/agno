"""Tests for add_media_ids_to_session_state (Agno issue #7306).

Verifies that, when enabled, media IDs from the user-provided run input are
written into the agent's session_state so the model/tools can reference them
even when send_media_to_model=False.
"""

from typing import Any, AsyncIterator, Iterator
from unittest.mock import AsyncMock, Mock

import pytest

from agno.agent.agent import Agent
from agno.media import Audio, File, Image, Video
from agno.models.base import Model
from agno.models.message import MessageMetrics
from agno.models.response import ModelResponse


class _PassthroughModel(Model):
    def __init__(self):
        super().__init__(id="test-model", name="test-model", provider="test")
        self.instructions = None

        self._mock_response = ModelResponse(
            content="OK",
            role="assistant",
            response_usage=MessageMetrics(),
        )

        self.response = Mock(return_value=self._mock_response)
        self.aresponse = AsyncMock(return_value=self._mock_response)

    def get_instructions_for_model(self, *args, **kwargs):
        return None

    def get_system_message_for_model(self, *args, **kwargs):
        return None

    async def aget_instructions_for_model(self, *args, **kwargs):
        return None

    async def aget_system_message_for_model(self, *args, **kwargs):
        return None

    def parse_args(self, *args, **kwargs):
        return {}

    def invoke(self, *args, **kwargs) -> ModelResponse:
        return self._mock_response

    async def ainvoke(self, *args, **kwargs) -> ModelResponse:
        return await self.aresponse(*args, **kwargs)

    def invoke_stream(self, *args, **kwargs) -> Iterator[ModelResponse]:
        yield self._mock_response

    async def ainvoke_stream(self, *args, **kwargs) -> AsyncIterator[ModelResponse]:
        yield self._mock_response
        yield  # pragma: no cover - makes this an async generator
        return

    def _parse_provider_response(self, response: Any, **kwargs) -> ModelResponse:
        return self._mock_response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return self._mock_response


def test_add_media_ids_to_session_state_disabled_by_default():
    """When the flag is False (default), uploaded media should not modify session_state."""
    agent = Agent(
        model=_PassthroughModel(),
        send_media_to_model=False,
        add_media_ids_to_session_state=False,
    )

    image = Image(url="https://example.com/cat.png", id="img-cat")
    agent.run("Hello", images=[image])

    state = agent.get_session_state()
    assert "images" not in state
    assert "videos" not in state
    assert "audios" not in state
    assert "files" not in state


def test_add_media_ids_to_session_state_records_image_ids():
    """Image IDs from the run input should land in session_state['images']."""
    agent = Agent(
        model=_PassthroughModel(),
        send_media_to_model=False,
        add_media_ids_to_session_state=True,
    )

    image = Image(url="https://example.com/cat.png", id="img-cat")
    agent.run("Hello", images=[image])

    state = agent.get_session_state()
    assert state.get("images") == ["img-cat"]


def test_add_media_ids_to_session_state_records_all_media_types():
    """All four media types should be recorded when provided together."""
    agent = Agent(
        model=_PassthroughModel(),
        send_media_to_model=False,
        add_media_ids_to_session_state=True,
    )

    image = Image(url="https://example.com/cat.png", id="img-1")
    video = Video(url="https://example.com/clip.mp4", id="vid-1")
    audio = Audio(url="https://example.com/sound.mp3", id="aud-1")
    file = File(url="https://example.com/data.csv", id="fil-1")

    agent.run("Hello", images=[image], videos=[video], audios=[audio], files=[file])

    state = agent.get_session_state()
    assert state.get("images") == ["img-1"]
    assert state.get("videos") == ["vid-1"]
    assert state.get("audios") == ["aud-1"]
    assert state.get("files") == ["fil-1"]


def test_add_media_ids_to_session_state_appends_across_runs():
    """IDs should accumulate across runs (not overwrite previous entries)."""
    agent = Agent(
        model=_PassthroughModel(),
        send_media_to_model=False,
        add_media_ids_to_session_state=True,
    )

    agent.run("First", images=[Image(url="https://example.com/a.png", id="img-a")])
    agent.run("Second", images=[Image(url="https://example.com/b.png", id="img-b")])

    state = agent.get_session_state()
    assert state.get("images") == ["img-a", "img-b"]


def test_add_media_ids_to_session_state_preserves_existing_keys():
    """Existing session_state keys must not be overwritten when media IDs are added."""
    agent = Agent(
        model=_PassthroughModel(),
        send_media_to_model=False,
        add_media_ids_to_session_state=True,
        session_state={"user_name": "alice", "shopping_list": ["milk"]},
    )

    agent.run("Hi", images=[Image(url="https://example.com/x.png", id="img-x")])

    state = agent.get_session_state()
    assert state.get("user_name") == "alice"
    assert state.get("shopping_list") == ["milk"]
    assert state.get("images") == ["img-x"]


def test_add_media_ids_to_session_state_skips_media_without_id():
    """Media objects with no id should be skipped (not written as None).

    In the real run flow, ``validate_media_object_id`` assigns a UUID to every
    media artifact before this helper runs, so this case only matters for direct
    helper invocations. We exercise it at the helper level to keep the contract.
    """
    from agno.agent._utils import add_media_ids_to_session_state as _helper

    state: dict = {}
    # No id set on the image -> the helper should leave session_state untouched.
    image = Image(url="https://example.com/no-id.png")
    _helper(state, images=[image])

    assert "images" not in state or state.get("images") == []


@pytest.mark.asyncio
async def test_add_media_ids_to_session_state_async():
    """Async path should also inject media IDs into session_state."""
    agent = Agent(
        model=_PassthroughModel(),
        send_media_to_model=False,
        add_media_ids_to_session_state=True,
    )

    image = Image(url="https://example.com/cat.png", id="img-async")
    await agent.arun("Hello", images=[image])

    state = agent.get_session_state()
    assert state.get("images") == ["img-async"]