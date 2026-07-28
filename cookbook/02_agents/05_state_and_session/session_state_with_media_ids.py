"""
Session State With Media IDs
=============================

This cookbook demonstrates how to use ``add_media_ids_to_session_state`` so the
agent is aware of uploaded media even when ``send_media_to_model=False``.

Without this flag, the agent has no way to know that an attachment was uploaded
alongside the user message — it can only see text. By enabling
``add_media_ids_to_session_state``, the IDs of every uploaded file/image/video
/audio are written to ``session_state`` under the keys ``images``, ``videos``,
``audios`` and ``files``. Subsequent tool calls in the same run can then look up
the media via the run input.

This is useful when, for example, you want a tool to operate on a user-uploaded
file (read it, transform it, upload it elsewhere, etc.) but do not want the
model to receive the raw bytes in its prompt.
"""

from pathlib import Path

from agno.agent import Agent
from agno.media import File, Image
from agno.models.openai import OpenAIResponses


def list_session_media(run_context) -> str:
    """Tool the agent can call to inspect media IDs in the current session state."""
    if run_context.session_state is None:
        return "No session state available."

    summary = []
    for key in ("images", "videos", "audios", "files"):
        ids = run_context.session_state.get(key) or []
        if ids:
            summary.append(f"{key}: {ids}")
    return "Available media IDs in session state -> " + " | ".join(summary) if summary else "No media in session state."


# Create an Agent that records uploaded media IDs into session_state
# ---------------------------------------------------------------------------
# Create Agent
# ---------------------------------------------------------------------------
agent = Agent(
    model=OpenAIResponses(id="gpt-5-mini"),
    # When False, media is not sent to the LLM but stays available to tools.
    send_media_to_model=False,
    # When True, the IDs of every uploaded media item are written to session_state.
    add_media_ids_to_session_state=True,
    tools=[list_session_media],
    # Show the session_state in the instructions so the model can reference it
    instructions=(
        "You can see which media has been uploaded to this conversation by calling "
        "the `list_session_media` tool. Available media IDs in the current session: "
        "{images} {videos} {audios} {files}"
    ),
    markdown=True,
)


# ---------------------------------------------------------------------------
# Run Agent
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Pretend we have a couple of attachments uploaded alongside the user message.
    sample_image = Image(url="https://example.com/sample.png")
    sample_file = File(filepath=Path("/tmp/example.csv"))

    response = agent.run(
        input="Please process the uploaded files.",
        images=[sample_image],
        files=[sample_file],
    )

    print("Final session state:")
    print(agent.get_session_state())
    print()
    print("Final response:")
    print(response.content)