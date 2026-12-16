# Bloop launchers

Optional macOS launchers for the `feat/core-dictation` test build of [Bloop](https://github.com/robinber/bloop), a menu bar dictation app:

- [Bloop with Lexis.command](Bloop%20with%20Lexis.command) starts `.local/bloop-core` with `BLOOP_CORE_CORRECTION=0` and `BLOOP_CORE_PORT=8765` after calling `scripts/lexis start`.
- [Bloop with Lexis Proofreading.command](Bloop%20with%20Lexis%20Proofreading.command) delegates to `Bloop with Lexis.command --proofread`, starting `.local/bloop-proofread` with `BLOOP_CORE_CORRECTION=1` after verifying that the Lexis server reports a proofreader.

See [Use Bloop](../../docs/usage.md#use-bloop) for setup and usage details.
