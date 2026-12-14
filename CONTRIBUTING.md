# Contributing

Issues and pull requests for the engine are welcome: the layouts, includes,
styles, plugins, scripts, checks, workflows and docs. A bug report helps most
with the page or command it shows on and what you expected.

The posts are the owner's writing, so pull requests that add or edit posts are
not accepted. To report an error in a post (a wrong number, a broken link, a
figure without credit), open an issue and name the post and the passage.

Before opening a pull request:

- Run every gate in [docs/operations.md](docs/operations.md#checks-before-pushing),
  in its order; CI runs the same ones.
- A change in `_plugins/` changes every page: add a test case in `test/` first.
- Keep `_data/post_conventions.yml` unchanged unless the change is the point,
  and list the keys you changed in the pull request: another tool keeps a copy
  of it.
- Code is MIT ([LICENSE](LICENSE)); by contributing you agree your change is
  under it. Writing and images follow [NOTICE.md](NOTICE.md).

To run your own blog on this engine, see [docs/setup.md](docs/setup.md).
