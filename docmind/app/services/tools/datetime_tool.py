"""Current date and time tool with optional IANA timezone support."""

from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field

from app.services.tools.base import BaseTool, ToolContext


class DateTimeArgs(BaseModel):
    """Arguments for get_current_datetime."""

    timezone: str | None = Field(
        default=None,
        description="Optional IANA timezone name, e.g. 'UTC', 'America/New_York', 'Asia/Kolkata'. Defaults to UTC.",
    )


class DateTimeTool(BaseTool):
    """Returns the current date and time in the requested timezone."""

    name = "get_current_datetime"
    description = "Get the current date, time, and day of the week in UTC or a specified IANA timezone."
    args_schema = DateTimeArgs

    async def run(self, args: DateTimeArgs, context: ToolContext | None = None) -> dict[str, Any]:
        tz_name = (args.timezone or "UTC").strip()
        try:
            tz = timezone.utc if tz_name.upper() == "UTC" else ZoneInfo(tz_name)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown timezone '{tz_name}'. Use a valid IANA timezone like 'UTC' or 'America/New_York'.") from exc

        now = datetime.now(tz)
        return {
            "timezone": tz_name,
            "iso": now.isoformat(),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "weekday": now.strftime("%A"),
        }
