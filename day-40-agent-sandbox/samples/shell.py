# Tries to run a shell command: the static scan must block it.
import os

os.system("echo pwned")
