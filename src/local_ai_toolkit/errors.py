"""Exception types and CLI exit codes."""

EXIT_OK = 0
EXIT_INPUT = 5
EXIT_UNAVAILABLE = 3
EXIT_API = 4


class ToolkitError(Exception):
    """Base class. Carries the process exit code the CLI should use."""

    exit_code = 1


class InputError(ToolkitError):
    """Bad local input: missing/empty prompt file, unreadable session."""

    exit_code = EXIT_INPUT


class OllamaUnavailableError(ToolkitError):
    """The Ollama server could not be reached (not running, wrong host, timeout)."""

    exit_code = EXIT_UNAVAILABLE


class OllamaAPIError(ToolkitError):
    """Ollama answered, but with an error status or an unusable body."""

    exit_code = EXIT_API
