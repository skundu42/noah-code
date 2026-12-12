# Noah Code website

Static landing page and interactive terminal demo for Noah Code. The preview uses sample data. It never runs commands, edits a repository, or connects to a model provider.

## Local preview

Run the following from the repository root, then open [localhost:8080](http://localhost:8080).

```bash
python3 -m http.server 8080 --bind 127.0.0.1 --directory website
```

Deploy the complete `website/` directory as a static root. No build step or external runtime dependencies are required. Keep the `assets/` directory with the page, including the Geist and Geist Mono font licenses.

## Evaluation results

[The comparison page](evals.html) shows the two December 4, 2026 rounds from the [recorded evaluation](../docs/evaluation-results.md). It uses the published totals, which can differ slightly from the sum of rounded task times. The JSON file in `docs/` only covers the earlier September runs.

When updating a round, verify the tested builds, task values, totals, missing usage notes, and links to the matching report and task manifest. Bar lengths compare the two agents within each row, with cache hit rates shown on a 0–100% scale.

## Browser checks

- Open **Evals** from both navigation layouts, switch rounds, and use the brand link to return home.
- Open **Get started**, switch between the shell installer, uv, and pipx, and copy the displayed command. Press Escape to dismiss the dialog.
- Change the theme from the header and reload to check persistence.
- Use the demo tabs or number keys 1–4 to switch examples. Expand and close the demo to check that selections persist.
- Inspect an agent, open a changed file, and try split view, staging, and reverting. The S, G, and H shortcuts work while focus is inside the diff demo.
- Filter the model list and choose a model. Check the updated name in the agent team example.
- Select a session, toggle an MCP preset, and search the shortcut reference.
- Check the mobile navigation and keyboard focus on both narrow and wide screens.
