# Optional runtime dependency security acceptance

Review the deployment lock and the separate CPU installation profiles for advisories reported against Pillow and Transformers. Audit the default container extra set and the complete project lock against the same public advisory service. Preserve optional installation, supported Python versions, and tenant-scoped authorization.

- Keep image decoding available in the default container. Validate the patched library with the existing real image, size-limit and provider tests.
- Resolve a compatible inference stack across the supported optional encoder, tokenizer and answerability extras. Verify local model and tokenizer execution where artifacts are available. A change to the scorer runtime must invalidate the old calibrated profile until it is recalibrated.
- Distinguish legacy pinned research environments from the application lock. Record exact outstanding advisories where upstream or a separately frozen model environment prevents closure. Record the tested platform, capability coverage and commands to reproduce the audit.
