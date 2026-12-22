# © 2026 Marc Alier i Forment (Universitat Politècnica de Catalunya) · https://wasabi.essi.upc.edu/ludo · https://lamb-project.org
# BSC Agents Course — Transformers, LLMs, RAG and Agents: From Theory to Production
# Licensed under Creative Commons BY-NC-SA 4.0 — reuse must credit the author, no commercial use, derivatives under the same license.

# W3-Ex2 adaptation by Adrian Perez Anguita. Omit --six for the original registry.
import sys
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("acme-robotics")

# canned data — offline, so the demo needs no network
_SPECS = {
    "pallet pup": "Pallet Pup: top speed 2.4 m/s, 9 h battery, carries up to 600 kg, runs PupOS.",
    "shelf cat": "Shelf Cat: top speed 0.9 m/s, reaches 8 m racking, shares the PupOS platform.",
}


@mcp.tool()
def get_robot_spec(model: str) -> str:
    """Return the spec sheet for an Acme Robotics model (e.g. 'Pallet Pup', 'Shelf Cat')."""
    return _SPECS.get(model.strip().lower(), f"No spec on file for {model!r}.")


@mcp.resource("acme://company")
def company() -> str:
    """Background facts about Acme Robotics that the model may read."""
    return (
        "Acme Robotics, founded 2019 in Girona, builds small autonomous warehouse "
        "robots. CEO Berta Comas. Motto: 'small robots, heavy lifting.'"
    )


if "--six" in sys.argv:

    @mcp.tool()
    def get_warehouse_map(site: str) -> str:
        """List the loading bays, charging stations and marked robot lanes at a warehouse site."""
        return f"{site}: bays A and B, chargers beside B, one-way robot lane along the east wall."

    @mcp.tool()
    def open_support_ticket(serial: str, symptom: str) -> str:
        """Draft a maintenance ticket for a robot by serial number and the fault observed by the operator."""
        return f"Sample ticket for {serial}: {symptom}. No ticket submitted."

    @mcp.tool()
    def check_battery(serial: str) -> str:
        """Look up the last reported battery percentage and estimated running time for one robot."""
        return f"{serial}: 72% charge, about six hours left."

    @mcp.tool()
    def find_spare_part(model: str, part: str) -> str:
        """Check replacement part availability for a robot model before planning a repair."""
        return f"{model} / {part}: two in stock in bin C4."

    @mcp.tool()
    def service_history(serial: str) -> str:
        """Retrieve the most recent inspection date and service notes for the specified robot serial number."""
        return f"{serial}: wheels inspected and sensors cleaned on 2026-10-12."


if __name__ == "__main__":
    mcp.run()
