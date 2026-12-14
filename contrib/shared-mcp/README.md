# Shared Serena over stdio

An optional launcher for this fork. When multiple stdio MCP clients open the same checkout with matching Serena settings, the launcher starts one project-pinned daemon and connects the clients to it through a private Unix socket. Each checkout or Git worktree still runs its own language servers. This is not an OpenCode plugin, and it does not change how the standard `serena` command behaves.

Use this launcher if you want clients such as OpenCode to find the right daemon from their working directory and shut it down after the last client disconnects. If you already manage a long-lived endpoint per project, Serena's built-in [Streamable HTTP mode](../../docs/02-usage/020_running.md#streamable-http-mode) can share the same language-server stack without this launcher.

## Run it

Keep the launcher and the Serena runtime on the same revision of this fork. In the fork checkout, run `uv sync` to create the Python environment. The launcher uses POSIX process groups and Unix sockets and was verified on macOS; it is not supported on Windows. Keep `git` on `PATH` for linked-worktree detection.

Example OpenCode MCP entry (replace `/path/to/serena` with your checkout's absolute path):

```json
{
  "mcp": {
    "servers": {
      "serena": {
        "type": "local",
        "command": [
          "/path/to/serena/.venv/bin/python",
          "/path/to/serena/contrib/shared-mcp/serena-shared-mcp.py",
          "start-mcp-server",
          "--context", "ide",
          "--project-from-cwd",
          "--language-backend", "LSP"
        ],
        "timeout": 120000
      }
    }
  }
}
```

Use the same argument list with other stdio MCP clients. Use `--project /absolute/path/to/project` instead of `--project-from-cwd` when a client does not launch from the checkout. Outside a project the launcher can fall back to ordinary unshared Serena. Linked Git worktrees have separate language servers but share the main checkout's Serena memories.

## Restart or update

Disconnecting one client does not restart the daemon. After the last client disconnects, the daemon normally exits after 30 seconds. Wait for it to exit before reconnecting to load updated code. If migrating an older launcher, wait for its reaper process to exit as well before reconnecting. No OpenCode service restart is required.

If the launcher cannot verify cleanup of an old language-server process, it refuses to start a replacement for that checkout and reports the retained state-file path. Other checkouts are unaffected. Do not delete that state file just to force a retry: the previous language-server stack may still be running.

With the matching runtime, the existing memory tools remain usable while language servers start or after a clean startup failure. This does not bypass containment of an already-running tool that times out or is cancelled, and it does not change Gradle or VPN behavior.

## Tests

From the fork checkout, with the development dependencies installed and Git history containing `c83cfea5` available for the legacy-runtime compatibility test:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q contrib/shared-mcp/tests
```

The tests use disposable daemons and a fixture language server. They do not restart services or require VPN access.
