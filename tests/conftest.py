import logging

# Mutes JAX's atexit DEBUG log to prevent a spurious "Logging error" traceback
# when shutdown occurs after pytest has already closed its logging streams.
logging.getLogger("jax").setLevel(logging.WARNING)
