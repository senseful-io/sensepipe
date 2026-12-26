# Security

Report security vulnerabilities in SensePipe privately, not in public issues, as the [security policy of Senseful I/O](https://github.com/senseful-io/.github/blob/main/SECURITY.md) describes.

## Untrusted files and plugins

SensePipe's engine and its built-in processors follow these rules.

- Definition and pipeline files may come from untrusted sources. Reading them executes nothing: placeholders are substituted once and never evaluated, and the reader refuses YAML aliases, tags and deep nesting.
- Pipelines can select installed plugins. Loading a local Python file requires `--plugin` or `sensepipe.load_plugin`. Planning imports plugins, so use only trusted code.
- A file cannot make SensePipe remove a file, replace a file that is not SensePipe's own, use an output folder outside the pipeline file's folder, write outside the output folder, write one file twice in a run, or overwrite a file the run read. Paths are resolved, with links followed, before they are checked.
- A file cannot grant a permission. Only the caller can, for one run: `--out DIR` chooses any output folder, `--allow-write DIR` allows writing inside DIR too, and `--allow-delete` allows replacing other files and removing SensePipe's own files of earlier runs. The plan names the option a file would need, and the processing protocol records what was granted.
- A file can still ask for large or slow work, and SensePipe can read every file the process may read.
- Plugins are Python code. An installed plugin, or a file passed with `--plugin`, runs with the permissions of the process that runs SensePipe, and the rules above do not bind it.
- The processing protocol records paths and parameters as given, so secrets do not belong in pipeline files or in `--set`.
