"""Start the MCP server (stdio):  python run_mcp_server.py"""
from app.mcp_server.server import mcp

if __name__ == "__main__":
    mcp.run()
