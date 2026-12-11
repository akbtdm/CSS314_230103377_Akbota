"""Machine-bound seed S (workbook rule) - importable without starting MPI."""
import getpass
import hashlib
import socket

USER = getpass.getuser()
HOST = socket.gethostname()
S = int(hashlib.sha256(f"{USER}@{HOST}".encode()).hexdigest()[:8], 16)


def sha256_of(arr):
    """SHA-256 hex digest of an array's raw bytes."""
    return hashlib.sha256(arr.tobytes()).hexdigest()
