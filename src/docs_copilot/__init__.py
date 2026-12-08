import time

# Taken when the package is first imported, before any of its modules and their dependencies,
# so the API can log how long its imports took on a cold start (service.start in api/main.py).
IMPORT_STARTED = time.perf_counter()


def main() -> None:
    print("Hello from docs-copilot!")
