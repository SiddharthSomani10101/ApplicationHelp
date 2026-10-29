from collections.abc import Callable

from langchain.tools import tool
from pydantic import BaseModel, Field


class PreferenceUpdate(BaseModel):
    """A free-text preference update supported by user feedback."""

    reason: str = Field(description="The user's stated reason for this change")
    preference_text: str = Field(
        description=(
            "The complete revised preference text, preserving existing preferences "
            "and incorporating only the durable change stated by the user"
        ),
    )


def create_preference_update_tool(
    updated_preferences: dict[str, bool],
    apply_updates: Callable[[str, str], tuple[str, bool]],
):
    """Create the tool that applies an explicit user preference update."""

    @tool(args_schema=PreferenceUpdate)
    def update_user_preferences(
        reason: str,
        preference_text: str,
    ) -> str:
        """Replace preference text only for a durable user-stated preference change."""
        result, changed = apply_updates(preference_text, reason)
        updated_preferences["value"] = changed
        return result

    return update_user_preferences
