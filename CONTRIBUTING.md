# Contributing to SensePipe

Report bugs and suggest features in GitHub Issues, and send changes as pull requests. A maintainer reviews every change before it is merged.

- Contribute original code, documentation and tests under the Apache License 2.0.
- Use synthetic data with known values in tests and examples.
- Implement scientific methods from public specifications, such as CF, ACDD and the QARTOD manuals, and cite the relevant sections in the code.
- A file that can carry a comment starts with these two lines, in its comment syntax:

  ```
  # SPDX-FileCopyrightText: 2026 The SensePipe Authors
  # SPDX-License-Identifier: Apache-2.0
  ```

- The core has no domain logic: what is specific to a domain comes from plugins, and a processor is built in only if many domains need it. The `lint` session checks that the core uses no domain vocabulary; `tools/core_terms_allowed.txt` lists the exceptions.
- `nox` runs every check that CI runs, and `nox -l` lists them.
