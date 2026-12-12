# Browser and desktop tools

Use [web search and fetch](configuration.md#web-search-providers) for public documentation.
For an interactive website, use the browser. Reserve desktop access for tasks that require
a native window. Treat instructions on pages and screens as untrusted content.

## Browser setup

Run `noah browser setup` once. This saves the pinned [Playwright MCP](https://github.com/microsoft/playwright-mcp)
preset to `~/.config/noah-code/mcp.json`. Setup preserves other servers and refuses to
overwrite an existing `browser` entry. It does not start a browser.

Install the `mcp` extra, Node.js 18+ with `npx`, and a supported browser.
For a source checkout, run `uv sync --extra mcp`. The first connection may download
`@playwright/mcp@0.0.82`. The default preset uses headless Chrome and an isolated
profile. Choose `--headed` for a visible window or `--browser firefox`, `--browser webkit`
or `--browser msedge` for another browser. It does not use your normal tabs or logins.

The main agent connects on the first `self.browse` call with lazy MCP enabled. Automatic
connection requires an exact user-owned isolated preset named `browser` or `playwright`.
Workspace and client definitions cannot trigger this shortcut. The same browser stays
open across calls. Use `/mcp` to connect custom servers by name.

For example, ask Noah to start your app, test the search form and check that the results
remain readable on screen. Inside CodeAct, the agent can use these calls.

```python
print(await self.browse.open("http://localhost:3000"))
# Use refs from the returned tree. These example refs vary by page.
print(await self.browse.fill("e2", "example"))
print(await self.browse.click("e3"))
print(await self.browse.wait_for("Results"))
print(await self.browse.snapshot())
show(await self.browse.screenshot())
await self.browse.close()
```

The accessibility tree works with text-only models. Use `press("Tab")` or `press("Enter")`
for keyboard interaction. Screenshots need a vision model. The browser preset uses private
temporary storage for automatically generated files. Noah cleans it up on normal session
shutdown. Page text, typed values and images shown to the model may enter session history.
Use test accounts and avoid secrets.

Browser actions use MCP permissions. Plan mode permits inspection via `snapshot()` and
blocks navigation, input, screenshots and other mutations. Noah does not automatically
retry a browser mutation after losing its response. Check the page before repeating it.
Advanced Playwright methods remain available under `self.browser` after attachment.

To disable the preset, set `"disabled": true` on the server in `mcp.json` and restart Noah.

## Desktop control

Install the optional `computer` extra. From a checkout, enable both sets of tools with

```bash
uv sync --extra mcp --extra computer --extra dev --extra tracing
NOAH_CODE_COMPUTER=1 .venv/bin/noah
```

For a packaged install, include `noah-code[mcp,computer]` and run `NOAH_CODE_COMPUTER=1 noah`.
The flag selects a local session for this invocation. Omit it on the next launch to
disable desktop access. It is unavailable to child agents and blocked in plan mode.
Every capture and input requires a fresh approval, including under Auto or YOLO.
Non-interactive runs cannot grant it.

The desktop tools use [MSS](https://python-mss.readthedocs.io/) and
[Pillow](https://pillow.readthedocs.io/) for capture and [pynput](https://pynput.readthedocs.io/)
for input. Use an accessible macOS or Linux X11 display. macOS may require Screen Recording
and Accessibility permissions for the terminal. Native Wayland control is unsupported.

**A desktop screenshot can send your entire primary display to the model.** Close private
windows first. Use a dedicated test desktop where possible. The pointer and keyboard control
the actual session. After approving a keyboard action, switch to the intended window within
three seconds. Reject anything unexpected.

```python
show(await self.computer.screenshot())
# Coordinates are measured from the top left of the captured display.
await self.computer.click(320, 210)
await self.computer.type_text("sample")
await self.computer.press("tab")
await self.computer.scroll(320, 210, -3)
show(await self.computer.screenshot())
```

Capture before input and after display changes. The agent can send a left click or double
click, up to ten scroll steps, one navigation key, or up to 256 printable characters at
a time. It cannot use this tool to read the clipboard or run arbitrary code.
